import json
import tempfile
import time
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from experiments.e2b_checkpoint_stage import reserve_stage, execute_stage
from experiments.e2b_checkpoint_plan import GUARD_SECONDS, GUARD_RATE
from experiments.shared_ledger import Ledger


class FakeGuard:
    def __init__(self):self.events=[]
    def start(self,ids,path,*,ledger,operation_id,pre_reserved):
        self.events.append('start');ledger.claim(operation_id,'e2b',GUARD_SECONDS*GUARD_RATE)
        return {'guard_group':'a'*32,'operation_id':operation_id}
    def heartbeat(self,guard,ids,mode='running'):self.events.append(mode)
    def finish(self,guard,*,ledger,receipt_path):
        self.events.append('finish');ledger.settle(guard['operation_id'],.01,method='documented_estimate')


class StageTests(unittest.TestCase):
    def setUp(self):
        checker=patch('experiments.e2b_checkpoint_stage.verify_e2b_template',return_value={'template_id':'template','build_id':'build'});checker.start();self.addCleanup(checker.stop)
        checker=patch('experiments.e2b_checkpoint_stage.verify_code_manifest');checker.start();self.addCleanup(checker.stop)
    def setup_ledger(self,root,total=2):
        l=Ledger(root/'ledger.json');l.create(total_usd=total,e2b_limit_usd=total,modal_limit_usd=0,credit_usd_assumption=1)
        return l
    def resources(self,root):
        adapter=root/'adapter';adapter.mkdir();manifest=root/'manifest';manifest.write_text('{}')
        return {'template':'test','panel_paths':{},'adapter_dir':adapter,'code_manifest':manifest}
    def test_success_settles_guard_and_job_and_allows_next_stage(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=self.setup_ledger(root);args=self.resources(root);guard=FakeGuard();stage=root/'stage0'
            reserve_stage(stage,ledger,'candidate',0,duration_seconds=120)
            def runner(**kw):
                self.assertTrue(kw['pre_reserved']);self.assertEqual(kw['guard_group'],'a'*32)
                ledger.claim(kw['operation_id'],'e2b',kw['e2b_usd_ceiling'])
                kw['output_path'].write_text('{}');ledger.settle(kw['operation_id'],.02)
                return {'status':'completed','sandbox_killed':True}
            result=execute_stage(stage,ledger,guard_api=guard,runner=runner,**args)
            self.assertEqual(result['phase'],'completed');self.assertEqual(guard.events,['start','running','finish'])
            self.assertAlmostEqual(ledger.view()['spent']['e2b'],.03)
            reserve_stage(root/'stage1',ledger,'candidate',1,duration_seconds=120)
            with self.assertRaises(ValueError):execute_stage(stage,ledger,guard_api=guard,runner=runner,**args)
    def test_unknown_evaluation_stops_and_cancels_guard_without_retry(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=self.setup_ledger(root);args=self.resources(root);guard=FakeGuard();stage=root/'stage0'
            state=reserve_stage(stage,ledger,'candidate',0,duration_seconds=120)
            def runner(**kw):
                ledger.claim(kw['operation_id'],'e2b',kw['e2b_usd_ceiling']);ledger.unmeasured(kw['operation_id'])
                raise TimeoutError('provider result unknown')
            with self.assertRaises(TimeoutError):execute_stage(stage,ledger,guard_api=guard,runner=runner,**args)
            self.assertEqual(json.loads((stage/'stage.json').read_text())['phase'],'hold')
            self.assertEqual(guard.events[-1],'cancel');self.assertNotIn('finish',guard.events)
            self.assertIn(state['job_operation'],ledger.view()['unmeasured_operations'])
            with self.assertRaises(ValueError):reserve_stage(root/'stage1',ledger,'candidate',1,duration_seconds=120)
            with self.assertRaises(ValueError):execute_stage(stage,ledger,guard_api=guard,runner=runner,**args)
    def test_insufficient_budget_reserves_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=self.setup_ledger(root,total=.1)
            with self.assertRaises(ValueError):reserve_stage(root/'stage0',ledger,'candidate',0,duration_seconds=120)
            self.assertEqual(ledger.view()['reserved_or_unmeasured']['e2b'],0)
            self.assertEqual(json.loads((root/'stage0/stage.json').read_text())['phase'],'reservation_failed')
    def test_missing_template_does_not_start_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=self.setup_ledger(root);args=self.resources(root);guard=FakeGuard();stage=root/'stage0'
            reserve_stage(stage,ledger,'candidate',0,duration_seconds=120)
            with patch('experiments.e2b_checkpoint_stage.verify_e2b_template',side_effect=ValueError('template missing')):
                with self.assertRaisesRegex(ValueError,'template missing'):execute_stage(stage,ledger,guard_api=guard,**args)
            self.assertEqual(guard.events,[]);self.assertEqual(json.loads((stage/'stage.json').read_text())['phase'],'reserved')

    def test_stage_connects_to_real_runner_with_simulated_sandbox(self):
        import hashlib
        from experiments.e2b_eval_runner import CODE_FILES,REPO
        class FakeSandbox:
            sandbox_id='sandbox-test'
            def __init__(self,body):self.body=body;self.files=self;self.commands=self
            def get_info(self,*args):return SimpleNamespace(cpu_count=4,memory_mb=8192,size=len(self.body),template_id='template')
            def write(self,*args,**kwargs):pass
            def read(self,*args,**kwargs):return self.body
            def run(self,*args,**kwargs):pass
            def kill(self):return True
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=self.setup_ledger(root);args=self.resources(root);guard=FakeGuard();stage=root/'stage0'
            args['panel_paths']={'opi':'test'}
            (args['adapter_dir']/'adapter_config.json').write_text('{}')
            code={name:(REPO/'experiments'/name).read_bytes() for name in CODE_FILES}
            code['data/opi_panel.jsonl']=(REPO/'data/opi_panel.jsonl').read_bytes()
            args['code_manifest'].write_text(json.dumps({'hashes':{k:hashlib.sha256(v).hexdigest() for k,v in code.items()}}))
            identity={'sha256':'test'}
            body=json.dumps({'execution_backend':'e2b','settings':{'dtype':'bfloat16','batch_size':2},'adapter_identity':identity}).encode()
            reserve_stage(stage,ledger,'candidate',0,duration_seconds=120)
            with patch.dict('os.environ',{'E2B':'test'}), \
                 patch('experiments.e2b_eval_runner._validated_panel',return_value=b'panel'), \
                 patch('experiments.e2b_eval_runner.adapter_identity',return_value=identity), \
                 patch('e2b.Sandbox.create',return_value=FakeSandbox(body)):
                result=execute_stage(stage,ledger,guard_api=guard,**args)
            self.assertEqual(result['phase'],'completed')
            receipt=json.loads((stage/'evaluation.json').read_text())
            self.assertTrue(receipt['sandbox_killed']);self.assertEqual(receipt['result_sha256'],hashlib.sha256(body).hexdigest())
    def test_heartbeat_failure_holds_even_if_job_returns(self):
        class BrokenGuard(FakeGuard):
            def heartbeat(self,guard,ids,mode='running'):
                self.events.append(mode)
                if mode=='running' and self.events.count('running')>1:raise TimeoutError('heartbeat unavailable')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=self.setup_ledger(root);args=self.resources(root);guard=BrokenGuard();stage=root/'stage0'
            reserve_stage(stage,ledger,'candidate',0,duration_seconds=120)
            def runner(**kw):
                ledger.claim(kw['operation_id'],'e2b',kw['e2b_usd_ceiling']);time.sleep(1.2)
                ledger.settle(kw['operation_id'],.01);return {'status':'completed','sandbox_killed':True}
            with self.assertRaisesRegex(RuntimeError,'heartbeat'):
                execute_stage(stage,ledger,guard_api=guard,runner=runner,heartbeat_seconds=1,**args)
            self.assertNotIn('finish',guard.events);self.assertIn('cancel',guard.events)
            self.assertEqual(json.loads((stage/'stage.json').read_text())['phase'],'hold')
    def test_interrupted_claim_cannot_be_replayed(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=self.setup_ledger(root);args=self.resources(root);guard=FakeGuard();stage=root/'stage0'
            state=reserve_stage(stage,ledger,'candidate',0,duration_seconds=120)
            def runner(**kw):
                ledger.claim(kw['operation_id'],'e2b',kw['e2b_usd_ceiling']);raise KeyboardInterrupt()
            with self.assertRaises(KeyboardInterrupt):execute_stage(stage,ledger,guard_api=guard,runner=runner,**args)
            self.assertEqual(json.loads((stage/'stage.json').read_text())['phase'],'running')
            self.assertIn(state['job_operation'],ledger.view()['claimed_operations'])
            with self.assertRaises(ValueError):execute_stage(stage,ledger,guard_api=guard,runner=runner,**args)
    def test_template_change_during_stage_holds_instead_of_finishing(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=self.setup_ledger(root);args=self.resources(root);guard=FakeGuard();stage=root/'stage0'
            reserve_stage(stage,ledger,'candidate',0,duration_seconds=120)
            def runner(**kw):
                ledger.claim(kw['operation_id'],'e2b',kw['e2b_usd_ceiling']);ledger.settle(kw['operation_id'],.01)
                return {'status':'completed','sandbox_killed':True}
            identities=[{'template_id':'template','build_id':'first'},{'template_id':'template','build_id':'second'}]
            with patch('experiments.e2b_checkpoint_stage.verify_e2b_template',side_effect=identities):
                with self.assertRaisesRegex(RuntimeError,'Template build changed'):
                    execute_stage(stage,ledger,guard_api=guard,runner=runner,**args)
            self.assertEqual(json.loads((stage/'stage.json').read_text())['phase'],'hold')
            self.assertIn('cancel',guard.events);self.assertNotIn('finish',guard.events)
    def test_stock_stage_passes_no_adapter_to_runner(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=self.setup_ledger(root);args=self.resources(root);guard=FakeGuard();stage=root/'stage0'
            args['adapter_dir']=None;reserve_stage(stage,ledger,'stock',0,duration_seconds=120,stock=True)
            def runner(**kw):
                self.assertIsNone(kw['adapter_dir']);ledger.claim(kw['operation_id'],'e2b',kw['e2b_usd_ceiling'])
                ledger.settle(kw['operation_id'],.01);return {'status':'completed','sandbox_killed':True}
            self.assertEqual(execute_stage(stage,ledger,guard_api=guard,runner=runner,**args)['phase'],'completed')
    def test_stop_request_cancels_guard_and_holds_stage(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=self.setup_ledger(root);args=self.resources(root);guard=FakeGuard();stage=root/'stage0';stop=threading.Event()
            reserve_stage(stage,ledger,'candidate',0,duration_seconds=120)
            def runner(**kw):
                ledger.claim(kw['operation_id'],'e2b',kw['e2b_usd_ceiling']);stop.set();time.sleep(1.2)
                ledger.settle(kw['operation_id'],.01);return {'status':'completed','sandbox_killed':True}
            with self.assertRaises(RuntimeError):execute_stage(stage,ledger,guard_api=guard,runner=runner,heartbeat_seconds=1,stop_event=stop,**args)
            self.assertIn('cancel',guard.events);self.assertNotIn('finish',guard.events)
            self.assertEqual(json.loads((stage/'stage.json').read_text())['phase'],'hold')


if __name__=='__main__':unittest.main()
