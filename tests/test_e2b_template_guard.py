import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from experiments import e2b_template_watchdog as watchdog

from experiments import e2b_template_guard as guard
from experiments.shared_ledger import Ledger


class FakeSandbox:
    sandbox_id='guard'
    def __init__(self):self.files=self;self.commands=self;self.killed=False
    def get_info(self,**kwargs):return SimpleNamespace(cpu_count=2,memory_mb=512)
    def write(self,*args,**kwargs):pass
    def read(self,*args,**kwargs):return '{"status":"ready"}'
    def run(self,*args,**kwargs):return SimpleNamespace(pid=123)
    def list(self,**kwargs):return [SimpleNamespace(pid=123)]
    def set_timeout(self,*args,**kwargs):pass
    def kill(self,**kwargs):self.killed=True;return True


class TemplateGuardTests(unittest.TestCase):
    def test_watchdog_cancels_only_the_unique_template(self):
        urls=[]
        class Response:
            def __enter__(self):return self
            def __exit__(self,*args):pass
        def request(req,timeout):urls.append((req.get_method(),req.full_url));return Response()
        with patch.dict('os.environ',{'E2B_API_KEY':'test'}),patch('experiments.e2b_template_watchdog.urlopen',side_effect=request), \
             patch('experiments.e2b_template_watchdog.time.monotonic',side_effect=[0,0,91]), \
             patch('experiments.e2b_template_watchdog.time.sleep'):
            watchdog.cancel('unique-template')
        self.assertEqual(urls,[('DELETE','https://api.e2b.app/templates/unique-template')])
    def test_guard_is_reserved_authenticated_and_stopped(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=Ledger(root/'ledger');ledger.create(total_usd=1,e2b_limit_usd=1,modal_limit_usd=0,credit_usd_assumption=1)
            ledger.reserve('guard','e2b',.1);box=FakeSandbox()
            with patch.dict('os.environ',{'E2B':'test'}),patch('e2b.Sandbox.create',return_value=box) as create, \
                 patch('e2b.Sandbox.connect',return_value=box):
                state=guard.start(root,ledger,'guard','unique-template',.1)
                guard.heartbeat(state);self.assertTrue(guard.finish(state,ledger,root))
            self.assertTrue(box.killed);self.assertEqual(ledger.operation('guard')['status'],'settled')
            self.assertEqual(create.call_args.kwargs['retries'],0)


if __name__=='__main__':unittest.main()
