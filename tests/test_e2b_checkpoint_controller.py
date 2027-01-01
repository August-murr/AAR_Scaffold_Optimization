import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.e2b_checkpoint_controller import create_checkpoint, advance_checkpoint
from experiments.shared_ledger import Ledger


class CheckpointControllerTests(unittest.TestCase):
    def setUp(self):
        checker=patch('experiments.e2b_checkpoint_controller.verify_e2b_template',return_value={'template_id':'template','build_id':'build'});checker.start();self.addCleanup(checker.stop)
        checker=patch('experiments.e2b_checkpoint_controller.verify_code_manifest');checker.start();self.addCleanup(checker.stop)
    def setup_run(self,root,total=10):
        ledger=Ledger(root/'ledger.json');ledger.create(total_usd=total,e2b_limit_usd=total,modal_limit_usd=0,credit_usd_assumption=1)
        adapter=root/'adapter';adapter.mkdir();(adapter/'adapter_config.json').write_text('{}');(adapter/'adapter_model.safetensors').write_bytes(b'weights')
        manifest=root/'manifest.json';manifest.write_text('{"hashes":{}}');baseline=root/'baseline.json';baseline.write_text('{}')
        panel=root/'panel';panel.write_text('private')
        create_checkpoint(root/'checkpoint',ledger,run_name='candidate',template='test',
            panel_paths={'opi':panel,'hijacking':panel,'extraction':panel},adapter_dir=adapter,
            code_manifest=manifest,opi_baseline=baseline,tt_baseline=baseline,duration_seconds=120)
        return ledger,root/'checkpoint',baseline

    def test_eleven_stages_advance_and_ineligible_result_is_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger,checkpoint,_=self.setup_run(root);seen=[]
            def execute(stage,ledger,**kwargs):
                state=json.loads((stage/'stage.json').read_text());seen.append(state['index'])
                for name in ('guard_operation','job_operation'):
                    op=ledger.operation(state[name]);ledger.claim(state[name],'e2b',op['amount']);ledger.settle(state[name],.001)
                state['phase']='completed';(stage/'stage.json').write_text(json.dumps(state));return state
            def score(*args,**kwargs):return {'comparison':{'score':.2,'passes_gates':False}}
            for i in range(11):self.assertEqual(advance_checkpoint(checkpoint,ledger,execute_fn=execute,score_fn=score)['next_index'],i+1)
            result=advance_checkpoint(checkpoint,ledger,execute_fn=execute,score_fn=score)
            self.assertEqual(seen,list(range(11)));self.assertEqual(result['phase'],'completed')
            self.assertFalse(result['passes_gates']);self.assertEqual(result['score'],.2)
            self.assertAlmostEqual(ledger.view()['spent']['e2b'],.022)
    def test_budget_stop_does_not_dispatch(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger,checkpoint,_=self.setup_run(root,total=.1);calls=[]
            with self.assertRaises(ValueError):advance_checkpoint(checkpoint,ledger,execute_fn=lambda *a,**k:calls.append(1))
            self.assertFalse(calls);self.assertEqual(json.loads((checkpoint/'checkpoint.json').read_text())['phase'],'budget_stopped')
            self.assertEqual(ledger.view()['reserved_or_unmeasured']['e2b'],0)
    def test_interrupted_or_uncertain_stage_is_not_replayed(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger,checkpoint,_=self.setup_run(root);calls=[]
            def fail(stage,ledger,**kwargs):
                calls.append(1);state=json.loads((stage/'stage.json').read_text());op=ledger.operation(state['job_operation'])
                ledger.claim(state['job_operation'],'e2b',op['amount']);ledger.unmeasured(state['job_operation']);raise TimeoutError()
            with self.assertRaises(TimeoutError):advance_checkpoint(checkpoint,ledger,execute_fn=fail)
            with self.assertRaises(ValueError):advance_checkpoint(checkpoint,ledger,execute_fn=fail)
            self.assertEqual(len(calls),1);self.assertEqual(json.loads((checkpoint/'checkpoint.json').read_text())['phase'],'hold_stage')
    def test_changed_baseline_is_rejected_before_reservation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger,checkpoint,baseline=self.setup_run(root);baseline.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError,'changed'):advance_checkpoint(checkpoint,ledger)
            self.assertEqual(ledger.view()['reserved_or_unmeasured']['e2b'],0)


if __name__=='__main__':unittest.main()
