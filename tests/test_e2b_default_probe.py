import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from experiments.e2b_default_probe import probe
from experiments.shared_ledger import Ledger


class DefaultProbeTests(unittest.TestCase):
    def test_default_sandbox_is_stopped_and_accounted(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=Ledger(root/'ledger');ledger.create(total_usd=1,e2b_limit_usd=1,modal_limit_usd=0,credit_usd_assumption=1)
            box=SimpleNamespace(sandbox_id='test',get_info=lambda **kw:SimpleNamespace(cpu_count=2,memory_mb=512),kill=lambda **kw:True)
            with patch.dict('os.environ',{'E2B':'test'}),patch('e2b.Sandbox.create',return_value=box) as create:
                result=probe(root/'probe',ledger,'probe-test')
            self.assertEqual(result['status'],'completed');self.assertEqual(result['resources']['cpu'],2)
            self.assertNotIn('cpu_count',create.call_args.kwargs);self.assertEqual(create.call_args.kwargs['retries'],0)
            self.assertEqual(ledger.operation('probe-test-sandbox')['status'],'settled')
    def test_ambiguous_creation_is_held(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=Ledger(root/'ledger');ledger.create(total_usd=1,e2b_limit_usd=1,modal_limit_usd=0,credit_usd_assumption=1)
            with patch.dict('os.environ',{'E2B':'test'}),patch('e2b.Sandbox.create',side_effect=TimeoutError()):
                with self.assertRaises(TimeoutError):probe(root/'probe',ledger,'probe-test')
            self.assertIn('probe-test-sandbox',ledger.view()['unmeasured_operations'])
