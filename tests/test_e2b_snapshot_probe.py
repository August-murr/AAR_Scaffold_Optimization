import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments.e2b_snapshot_probe import probe
from experiments.shared_ledger import Ledger


class FakeSandbox:
    def __init__(self,name,fail_snapshot=False,fail_info=False):
        self.sandbox_id=name;self.fail_snapshot=fail_snapshot;self.fail_info=fail_info;self.killed=False
    def get_info(self,**kwargs):
        if self.fail_info:raise TimeoutError()
        return SimpleNamespace(cpu_count=4,memory_mb=8192,template_id='snapshot')
    def create_snapshot(self,**kwargs):
        if self.fail_snapshot:raise TimeoutError()
        return SimpleNamespace(snapshot_id='snapshot')
    def kill(self,**kwargs):self.killed=True;return True


class SnapshotProbeTests(unittest.TestCase):
    def ledger(self,root):
        ledger=Ledger(root/'ledger');ledger.create(total_usd=1,e2b_limit_usd=1,modal_limit_usd=0,credit_usd_assumption=1);return ledger
    def test_probe_verifies_and_cleans_every_resource(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=self.ledger(root);source=FakeSandbox('source');clone=FakeSandbox('clone')
            detail=SimpleNamespace(template_id='snapshot',build_status='ready',default_build=SimpleNamespace(build_id='build',status='ready'))
            with patch.dict('os.environ',{'E2B':'test'}),patch('e2b.Sandbox.create',side_effect=[source,clone]) as create, \
                 patch('e2b.Template.get_info',return_value=detail),patch('e2b.Sandbox.delete_snapshot',return_value=True):
                result=probe(root/'probe',ledger,'probe-test')
            self.assertEqual(result['status'],'completed');self.assertTrue(source.killed and clone.killed)
            self.assertFalse(ledger.view()['unmeasured_operations']);self.assertEqual(ledger.operation('probe-test-snapshot')['method'],'operator_reserve')
            self.assertTrue(all('envs' not in call.kwargs and call.kwargs['retries']==0 for call in create.call_args_list))
    def test_ambiguous_snapshot_is_held_without_retry(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=self.ledger(root);source=FakeSandbox('source',fail_snapshot=True)
            with patch.dict('os.environ',{'E2B':'test'}),patch('e2b.Sandbox.create',return_value=source) as create:
                with self.assertRaises(TimeoutError):probe(root/'probe',ledger,'probe-test')
            self.assertTrue(source.killed);self.assertEqual(create.call_count,1)
            self.assertIn('probe-test-snapshot',ledger.view()['unmeasured_operations'])
            self.assertEqual(ledger.operation('probe-test-clone')['status'],'released')
    def test_created_sandbox_is_cleaned_if_info_fails(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=self.ledger(root);source=FakeSandbox('source',fail_info=True)
            with patch.dict('os.environ',{'E2B':'test'}),patch('e2b.Sandbox.create',return_value=source):
                with self.assertRaises(TimeoutError):probe(root/'probe',ledger,'probe-test')
            self.assertTrue(source.killed);self.assertEqual(ledger.operation('probe-test-source')['status'],'settled')


if __name__=='__main__':unittest.main()
