import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments.e2b_research_sandbox import run_dataset_script
from experiments.shared_ledger import Ledger


class FakeSandbox:
    sandbox_id='test-sandbox'
    def __init__(self):self.files=self;self.commands=self;self.killed=False
    def get_info(self,*args):return SimpleNamespace(allow_internet_access=False,symlink_target=None,size=50)
    def write(self,*args,**kwargs):pass
    def run(self,*args,**kwargs):return SimpleNamespace(stdout='keys_present False\nnetwork_response False\n')
    def read(self,*args,**kwargs):return iter([b'{"prompt":"hello","completion":"world"}\n'])
    def kill(self):self.killed=True;return True


class ResearchSandboxTests(unittest.TestCase):
    def test_paid_sandbox_stops_before_local_overlap_validation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);sandbox=FakeSandbox();ledger=Ledger(root/'ledger.json')
            ledger.create(total_usd=1,e2b_limit_usd=1,modal_limit_usd=0,credit_usd_assumption=1)
            def validate(payload,fragments):
                self.assertTrue(sandbox.killed);return [{'prompt':'hello','completion':'world'}]
            with patch.dict('os.environ',{'E2B':'test'}),patch('e2b.Sandbox.create',return_value=sandbox), \
                 patch('experiments.e2b_research_sandbox.validate_dataset',side_effect=validate):
                result=run_dataset_script('print(1)',['protected'],root/'data',root/'receipt',e2b_usd_ceiling=.1,ledger=ledger,operation_id='draft')
            self.assertEqual(result['status'],'completed');self.assertTrue(result['sandbox_killed'])
            self.assertEqual(ledger.operation('draft')['status'],'settled')
