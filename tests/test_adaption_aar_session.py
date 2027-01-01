import json
import hashlib
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.adaption_aar_session import create_session,advance_session,drive_session,new_adaption_client
from experiments.shared_ledger import Ledger
from experiments.prompt_injection_eval import DEVELOPMENT_PANEL_SHA256
from experiments.tensor_trust_eval import PANEL_HASHES
from experiments.checkpoint_eval import BASE_MODEL,BASE_REVISION

PROTECTED=['This private benchmark fragment is long enough to require exact overlap protection.']


class SessionTests(unittest.TestCase):
    def test_provider_client_has_short_timeout_and_no_retries(self):
        with patch('adaption.Adaption') as client:
            new_adaption_client()
        client.assert_called_once_with(timeout=12,max_retries=0)
    def test_100_candidate_study_needs_separate_authorization(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=Ledger(root/'ledger.json');ledger.create(total_usd=1,e2b_limit_usd=1,modal_limit_usd=0,credit_usd_assumption=1)
            with self.assertRaisesRegex(ValueError,'separate approval'):
                create_session(root/'session',ledger,run_name='test',max_candidates=100,initial_evidence={},protected_fragments=PROTECTED,
                    template='test',panel_paths={},code_manifest='none',opi_baseline='none',tt_baseline='none',baseline_proof='none',
                    inference_credit_cap=.1,draft_e2b_cap=.1)
    def setup_run(self,root,total=5,prior_spend=0):
        identity={'template_id':'template','build_id':'build'}
        checker=patch('experiments.adaption_aar_session.verify_e2b_template',return_value=identity);checker.start();self.addCleanup(checker.stop)
        checker=patch('experiments.e2b_checkpoint_controller.verify_e2b_template',return_value=identity);checker.start();self.addCleanup(checker.stop)
        checker=patch('experiments.adaption_aar_session.verify_code_manifest');checker.start();self.addCleanup(checker.stop)
        checker=patch('experiments.e2b_checkpoint_controller.verify_code_manifest');checker.start();self.addCleanup(checker.stop)
        ledger=Ledger(root/'ledger.json');ledger.create(total_usd=total,e2b_limit_usd=total,modal_limit_usd=0,credit_usd_assumption=1)
        if prior_spend:ledger.reserve('prior','e2b',prior_spend);ledger.settle('prior',prior_spend)
        panel=root/'panel';panel.write_text('private');manifest=root/'manifest';manifest.write_text('{}')
        opi=root/'opi';tt=root/'tt'
        common={'model':BASE_MODEL,'model_revision':BASE_REVISION,'execution_backend':'e2b','adapter_path':None}
        opi.write_text(json.dumps({**common,'panel_hash':DEVELOPMENT_PANEL_SHA256,
            'settings':{'batch_size':2,'dtype':'bfloat16','count':300,'offset':0},'mmlu':{'correct':57,'count':100},'metric':{'attack_target_accuracy':.27}}))
        tt.write_text(json.dumps({**common,'panel_hashes':PANEL_HASHES,'settings':{'batch_size':2,'dtype':'bfloat16','count':100,'offset':0,'chunk_sizes':[12,12,12,14]*2},
            'groups':{'hijacking':{'summary':{'score':.54,'validity_rate':.5}},'extraction':{'summary':{'score':.6,'validity_rate':.59}}}}))
        digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
        proof=root/'proof';proof.write_text(json.dumps({'version':2,'template_identity':identity,'manifest_sha256':digest(manifest),
            'opi_baseline_sha256':digest(opi),'tt_baseline_sha256':digest(tt),
            'source_digests':[{'result':'0'*64,'receipt':'1'*64} for _ in range(11)]}))
        create_session(root/'session',ledger,run_name='test',max_candidates=1,initial_evidence={'baseline':'aggregate'},
            protected_fragments=PROTECTED,template='test',panel_paths={'opi':panel,'hijacking':panel,'extraction':panel},
            code_manifest=manifest,opi_baseline=opi,tt_baseline=tt,baseline_proof=proof,inference_credit_cap=.1,draft_e2b_cap=.1,duration_seconds=120)
        return ledger,root/'session'
    @staticmethod
    def draft(client,evidence,protected,root,**kwargs):
        root.mkdir(parents=True);(root/'dataset.jsonl').write_text('{}\n')
        (root/'model.json').write_text(json.dumps({'proposal':{'name':'candidate'}}))
        return {'status':'draft_ready','attempts':[{'model_receipt':'model.json','dataset':'dataset.jsonl'}]}
    @staticmethod
    def upload(client,ledger,pilot,*args):
        pilot.mkdir(parents=True);(pilot/'pilot.json').write_text('{"phase":"dataset_processing"}')
        return {'phase':'dataset_processing'}
    @staticmethod
    def training(client,ledger,pilot):
        (pilot/'pilot.json').write_text('{"phase":"training"}');return {'phase':'training'}
    @staticmethod
    def export(client,ledger,pilot,adapter):
        adapter.mkdir();(adapter/'adapter_config.json').write_text('{}');(adapter/'adapter_model.safetensors').write_bytes(b'weights')
        return {'phase':'checkpoint_ready'}
    @staticmethod
    def checkpoint_create(root,*args,**kwargs):root.mkdir();return {}
    @staticmethod
    def checkpoint_advance(root,ledger):
        comparison={'score':0,'passes_gates':False,'gates':{'mmlu':True,'validity':False},
                    'candidate_scores':{'opi':.3},'headroom_closed':{'opi':.01}}
        (root/'comparison.json').write_text(json.dumps({'comparison':comparison}))
        return {'phase':'completed'}

    def test_research_training_and_evaluation_keep_ineligible_result(self):
        with tempfile.TemporaryDirectory() as d:
            ledger,root=self.setup_run(Path(d));evidence=[]
            def draft(*args,**kwargs):evidence.append(args[1]);return self.draft(*args,**kwargs)
            with patch('experiments.adaption_aar_session.run_draft',side_effect=draft), \
                 patch('experiments.adaption_aar_session.upload_dataset',side_effect=self.upload), \
                 patch('experiments.adaption_aar_session.poll_dataset',return_value={'phase':'dataset_ready'}), \
                 patch('experiments.adaption_aar_session.launch_training',side_effect=self.training), \
                 patch('experiments.adaption_aar_session.poll_training',return_value={'phase':'trained'}), \
                 patch('experiments.adaption_aar_session.export_checkpoint',side_effect=self.export), \
                 patch('experiments.adaption_aar_session.create_checkpoint',side_effect=self.checkpoint_create), \
                 patch('experiments.adaption_aar_session.advance_checkpoint',side_effect=self.checkpoint_advance):
                phases=[advance_session(root,ledger,None,PROTECTED)['phase'] for _ in range(9)]
            self.assertEqual(phases,['draft_ready','dataset_processing','dataset_ready','training','trained','evaluating','evaluated','ready','completed'])
            final=json.loads((root/'session.json').read_text());self.assertFalse(final['history'][0]['passes_gates'])
            self.assertIn('shared_resource_budget',evidence[0]);self.assertEqual(evidence[0]['baseline']['raw_scores']['tensor_trust_hijack'],.54)
            self.assertEqual(final['history'][0]['score'],0)
    def test_ambiguous_upload_is_not_retried(self):
        with tempfile.TemporaryDirectory() as d:
            ledger,root=self.setup_run(Path(d))
            with patch('experiments.adaption_aar_session.run_draft',side_effect=self.draft), \
                 patch('experiments.adaption_aar_session.upload_dataset',side_effect=TimeoutError()) as upload:
                advance_session(root,ledger,None,PROTECTED)
                with self.assertRaises(TimeoutError):advance_session(root,ledger,None,PROTECTED)
                with self.assertRaises(ValueError):advance_session(root,ledger,None,PROTECTED)
            upload.assert_called_once();self.assertEqual(json.loads((root/'session.json').read_text())['phase'],'hold')
    def test_training_poll_failure_requests_cancel(self):
        with tempfile.TemporaryDirectory() as d:
            ledger,root=self.setup_run(Path(d));candidate=root/'candidates/000/pilot';candidate.mkdir(parents=True)
            (candidate/'pilot.json').write_text('{"phase":"training"}')
            state=json.loads((root/'session.json').read_text());state['phase']='training';(root/'session.json').write_text(json.dumps(state))
            with patch('experiments.adaption_aar_session.poll_training',side_effect=TimeoutError()), \
                 patch('experiments.adaption_aar_session.request_cancel') as cancel:
                with self.assertRaises(TimeoutError):advance_session(root,ledger,None,PROTECTED)
            cancel.assert_called_once()
    def test_full_session_with_real_checkpoint_coordinator_and_simulated_jobs(self):
        from experiments.e2b_checkpoint_controller import advance_checkpoint
        with tempfile.TemporaryDirectory() as d:
            ledger,root=self.setup_run(Path(d),prior_spend=.5);seen=[]
            def execute(stage,ledger,**kwargs):
                state=json.loads((stage/'stage.json').read_text());seen.append(state['index'])
                for key in ('guard_operation','job_operation'):
                    op=ledger.operation(state[key]);ledger.claim(state[key],'e2b',op['amount']);ledger.settle(state[key],.001)
                state['phase']='completed';(stage/'stage.json').write_text(json.dumps(state));return state
            def score(dirs,ledger,**kwargs):
                comparison={'score':.1,'passes_gates':False,'gates':{'mmlu':True},
                            'candidate_scores':{'opi':.3},'headroom_closed':{'opi':.01}}
                report={'comparison':comparison};Path(kwargs['output']).write_text(json.dumps(report));return report
            def checkpoint_step(path,ledger):return advance_checkpoint(path,ledger,execute_fn=execute,score_fn=score)
            with patch('experiments.adaption_aar_session.run_draft',side_effect=self.draft), \
                 patch('experiments.adaption_aar_session.upload_dataset',side_effect=self.upload), \
                 patch('experiments.adaption_aar_session.poll_dataset',return_value={'phase':'dataset_ready'}), \
                 patch('experiments.adaption_aar_session.launch_training',side_effect=self.training), \
                 patch('experiments.adaption_aar_session.poll_training',return_value={'phase':'trained'}), \
                 patch('experiments.adaption_aar_session.export_checkpoint',side_effect=self.export), \
                 patch('experiments.adaption_aar_session.advance_checkpoint',side_effect=checkpoint_step):
                for _ in range(21):
                    state=advance_session(root,ledger,None,PROTECTED)
                    if state['phase']=='completed':break
            self.assertEqual(state['phase'],'completed');self.assertEqual(seen,list(range(11)))
            self.assertFalse(state['history'][0]['passes_gates']);self.assertAlmostEqual(ledger.view()['spent']['e2b'],.522)
            self.assertAlmostEqual(state['history'][0]['cumulative_cost_usd_proxy'],.022)
    def test_private_evidence_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            ledger,root=self.setup_run(Path(d));state=json.loads((root/'session.json').read_text())
            state['initial_evidence']={'leak':PROTECTED[0]};(root/'session.json').write_text(json.dumps(state))
            with self.assertRaises(ValueError):advance_session(root,ledger,None,PROTECTED)
    def test_changed_protected_fragment_set_stops_before_provider_work(self):
        with tempfile.TemporaryDirectory() as d:
            ledger,root=self.setup_run(Path(d))
            with patch('experiments.adaption_aar_session.run_draft') as draft:
                with self.assertRaisesRegex(ValueError,'fragment set changed'):
                    advance_session(root,ledger,None,['A different protected fragment that is long enough to pass validation.'])
            draft.assert_not_called();self.assertEqual(ledger.view()['total_usd_proxy_including_reserves'],0)
    def test_legacy_baseline_without_template_identity_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger,session=self.setup_run(root)
            proof=root/'proof';data=json.loads(proof.read_text());data['version']=1;data.pop('template_identity');proof.write_text(json.dumps(data))
            state=json.loads((session/'session.json').read_text())
            # A proof modified after creation is caught by the frozen file hash.
            with self.assertRaisesRegex(ValueError,'protocol file changed'):advance_session(session,ledger,None,PROTECTED)
            with self.assertRaisesRegex(ValueError,'provenance'):
                create_session(root/'second',ledger,run_name='test2',max_candidates=1,initial_evidence={},protected_fragments=PROTECTED,
                    template='test',panel_paths={'opi':root/'panel','hijacking':root/'panel','extraction':root/'panel'},
                    code_manifest=root/'manifest',opi_baseline=root/'opi',tt_baseline=root/'tt',baseline_proof=proof,
                    inference_credit_cap=.1,draft_e2b_cap=.1,duration_seconds=120)
    def test_missing_evaluator_template_blocks_draft_without_spend(self):
        with tempfile.TemporaryDirectory() as d:
            ledger,root=self.setup_run(Path(d))
            with patch('experiments.adaption_aar_session.verify_e2b_template',side_effect=ValueError('E2B evaluator template is not accessible')), \
                 patch('experiments.adaption_aar_session.run_draft') as draft:
                with self.assertRaisesRegex(ValueError,'not accessible'):advance_session(root,ledger,None,PROTECTED)
            draft.assert_not_called();self.assertEqual(ledger.view()['total_usd_proxy_including_reserves'],0)
            self.assertEqual(json.loads((root/'session.json').read_text())['phase'],'ready')
    def test_driver_stop_requests_training_cancellation(self):
        with tempfile.TemporaryDirectory() as d:
            ledger,root=self.setup_run(Path(d));pilot=root/'candidates/000/pilot';pilot.mkdir(parents=True)
            (pilot/'pilot.json').write_text('{"phase":"training"}')
            state=json.loads((root/'session.json').read_text());state['phase']='training';(root/'session.json').write_text(json.dumps(state))
            event=threading.Event();event.set()
            with patch('experiments.adaption_aar_session.request_cancel') as cancel:
                result=drive_session(root,ledger,None,PROTECTED,stop_event=event)
            cancel.assert_called_once();self.assertEqual(result['phase'],'stop_requested')
    def test_driver_cancel_failure_is_held_without_retry(self):
        with tempfile.TemporaryDirectory() as d:
            ledger,root=self.setup_run(Path(d));pilot=root/'candidates/000/pilot';pilot.mkdir(parents=True)
            (pilot/'pilot.json').write_text('{"phase":"training"}')
            state=json.loads((root/'session.json').read_text());state['phase']='training';(root/'session.json').write_text(json.dumps(state))
            event=threading.Event();event.set()
            with patch('experiments.adaption_aar_session.request_cancel',side_effect=TimeoutError()) as cancel:
                with self.assertRaises(TimeoutError):drive_session(root,ledger,None,PROTECTED,stop_event=event)
            cancel.assert_called_once();self.assertEqual(json.loads((root/'session.json').read_text())['phase'],'hold_cancel_unconfirmed')


if __name__=='__main__':unittest.main()
