import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments.e2b_template_provision import provision
from experiments.shared_ledger import Ledger


class FakeGuard:
    def __init__(self,fail=False):self.events=[];self.fail=fail
    def start(self,root,ledger,operation,name,reserve):
        self.events.append('start');ledger.claim(operation,'e2b',reserve)
        if self.fail:ledger.unmeasured(operation);raise TimeoutError()
        return {'operation':operation}
    def heartbeat(self,guard):self.events.append('heartbeat')
    def finish(self,guard,ledger,root):self.events.append('finish');ledger.settle(guard['operation'],.001);return True
    def cancel(self,guard,ledger,root):self.events.append('cancel');ledger.settle(guard['operation'],.001);return True


class FakeTemplate:
    def __init__(self,fail=False):self.fail=fail;self.calls=0
    def exists(self,*args,**kwargs):return False
    def build_in_background(self,*args,**kwargs):
        self.calls+=1
        if self.fail:raise TimeoutError()
        return SimpleNamespace(template_id='template',build_id='build')
    def get_build_status(self,*args,**kwargs):return SimpleNamespace(status='ready')
    def get_info(self,*args,**kwargs):
        return SimpleNamespace(template_id='template',build_status='ready',default_build=SimpleNamespace(build_id='build',status='ready',cpu_count=4,memory_mb=8192))


class TemplateProvisionTests(unittest.TestCase):
    def ledger(self,root):
        ledger=Ledger(root/'ledger');ledger.create(total_usd=1,e2b_limit_usd=1,modal_limit_usd=0,credit_usd_assumption=1);return ledger
    def test_ready_build_and_watchdog_are_accounted(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=self.ledger(root);guard=FakeGuard();template=FakeTemplate()
            with patch.dict('os.environ',{'E2B':'test'}),patch('experiments.e2b_template_provision.evaluator_template_definition',return_value='recipe'):
                state=provision(root/'build',ledger,'test-template',guard_api=guard,template_api=template,sleep=lambda _:None)
            self.assertEqual(state['status'],'ready');self.assertEqual(state['template_identity'],{'template_id':'template','build_id':'build'})
            self.assertEqual(template.calls,1);self.assertIn('finish',guard.events)
            self.assertEqual(ledger.operation('test-template-build')['method'],'operator_reserve')
            self.assertFalse(ledger.view()['unmeasured_operations'])
    def test_ambiguous_build_submission_is_not_retried(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=self.ledger(root);guard=FakeGuard();template=FakeTemplate(fail=True)
            with patch.dict('os.environ',{'E2B':'test'}),patch('experiments.e2b_template_provision.evaluator_template_definition',return_value='recipe'):
                with self.assertRaises(TimeoutError):provision(root/'build',ledger,'test-template',guard_api=guard,template_api=template,sleep=lambda _:None)
            self.assertEqual(template.calls,1);self.assertIn('cancel',guard.events)
            self.assertIn('test-template-build',ledger.view()['unmeasured_operations'])
            with self.assertRaises(ValueError):ledger.reserve('other','e2b',.01)
    def test_failed_guard_never_submits_build(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=self.ledger(root);guard=FakeGuard(fail=True);template=FakeTemplate()
            with patch.dict('os.environ',{'E2B':'test'}):
                with self.assertRaises(TimeoutError):provision(root/'build',ledger,'test-template',guard_api=guard,template_api=template)
            self.assertEqual(template.calls,0);self.assertEqual(ledger.operation('test-template-build')['status'],'released')
            self.assertIn('test-template-guard',ledger.view()['unmeasured_operations'])


if __name__=='__main__':unittest.main()
