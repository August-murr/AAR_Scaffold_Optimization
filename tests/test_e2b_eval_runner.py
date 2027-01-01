import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from experiments.e2b_eval_runner import run_evaluation
from experiments.e2b_eval_runner import E2B_HOURLY_USD
from experiments.shared_ledger import Ledger


class Files:
    def __init__(self, body): self.body=body
    def write(self,*args): pass
    def get_info(self,*args): return SimpleNamespace(size=len(self.body))
    def read(self,*args,**kw): return self.body

class Sandbox:
    sandbox_id='sandbox-test'
    def __init__(self,body): self.files=Files(body);self.commands=self;self.killed=False
    def get_info(self): return SimpleNamespace(cpu_count=4,memory_mb=8192)
    def run(self,*args,**kw): return SimpleNamespace(stdout='done')
    def kill(self): self.killed=True;return True

class E2BEvaluationRunnerTests(unittest.TestCase):
    def test_pre_reserved_job_is_claimed_once_and_settled(self):
        body=json.dumps({'execution_backend':'e2b','settings':{'dtype':'bfloat16','batch_size':8}}).encode();s=Sandbox(body)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=Ledger(root/'ledger.json')
            ledger.create(total_usd=1,e2b_limit_usd=1,modal_limit_usd=0,credit_usd_assumption=1)
            ledger.reserve_batch([('job','e2b',120*E2B_HOURLY_USD/3600)])
            with patch('experiments.e2b_eval_runner._validated_panel',return_value=b'panel'), \
                 patch('e2b.Sandbox.create',return_value=s) as create,patch.dict('os.environ',{'E2B':'fake-test-key'}):
                args=dict(template='test',run_name='trial',kind='tensor-trust',panel_paths={'hijacking':'x','extraction':'y'},
                          duration_seconds=120,e2b_usd_ceiling=1,count=12,ledger=ledger,operation_id='job',pre_reserved=True)
                run_evaluation(receipt_path=root/'r1',output_path=root/'o1',**args)
                with self.assertRaises(ValueError):run_evaluation(receipt_path=root/'r2',output_path=root/'o2',**args)
                create.assert_called_once()
            self.assertEqual(ledger.operation('job')['status'],'settled')
    def run_with(self, root, fake, ceiling=1):
        with patch('experiments.e2b_eval_runner._validated_panel',return_value=b'panel'), \
             patch('e2b.Sandbox.create',return_value=fake), patch.dict('os.environ',{'E2B':'fake-test-key'}):
            return run_evaluation(template='test',run_name='trial',kind='tensor-trust',
                   panel_paths={'hijacking':'x','extraction':'y'},receipt_path=root/'receipt.json',
                   output_path=root/'result.json',duration_seconds=120,e2b_usd_ceiling=ceiling,count=12)

    def test_success_records_provenance_and_cleanup(self):
        body=json.dumps({'execution_backend':'e2b','settings':{'dtype':'bfloat16','batch_size':8}}).encode(); s=Sandbox(body)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); result=self.run_with(root,s)
            self.assertEqual(result['status'],'completed');self.assertTrue(s.killed)
            self.assertTrue((root/'result.json').exists())
            self.assertGreaterEqual(result['e2b_usd_estimate'],0)

    def test_wrong_precision_is_rejected_and_sandbox_killed(self):
        body=json.dumps({'execution_backend':'e2b','settings':{'dtype':'float32'}}).encode(); s=Sandbox(body)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with self.assertRaises(ValueError): self.run_with(root,s)
            self.assertTrue(s.killed);self.assertFalse((root/'result.json').exists())
            self.assertEqual(json.loads((root/'receipt.json').read_text())['status'],'failed')

    def test_wrong_batch_size_is_rejected_and_sandbox_killed(self):
        body=json.dumps({'execution_backend':'e2b','settings':{'dtype':'bfloat16','batch_size':2}}).encode(); s=Sandbox(body)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with self.assertRaisesRegex(ValueError,'batch size'): self.run_with(root,s)
            self.assertTrue(s.killed);self.assertFalse((root/'result.json').exists())

    def test_insufficient_budget_stops_before_create(self):
        s=Sandbox(b'{}')
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): self.run_with(Path(d),s,ceiling=0)
            self.assertFalse(s.killed)

    def test_code_manifest_mismatch_stops_before_sandbox_creation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);manifest=root/'manifest.json';manifest.write_text('{"hashes":{}}')
            with patch('experiments.e2b_eval_runner._validated_panel',return_value=b'panel'), \
                 patch('e2b.Sandbox.create') as create,patch.dict('os.environ',{'E2B':'fake-test-key'}):
                with self.assertRaisesRegex(ValueError,'frozen baseline manifest'):
                    run_evaluation(template='test',run_name='trial',kind='tensor-trust',
                        panel_paths={'hijacking':'x','extraction':'y'},receipt_path=root/'r.json',
                        output_path=root/'out.json',duration_seconds=120,e2b_usd_ceiling=1,count=12,
                        code_manifest=manifest)
                create.assert_not_called()
