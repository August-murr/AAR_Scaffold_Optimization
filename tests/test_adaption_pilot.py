import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from experiments.adaption_pilot import upload_dataset,poll_dataset,launch_training,poll_training
from experiments.shared_ledger import Ledger
from experiments.basic_aar import atomic_json

PROTECTED=['A protected benchmark text that is longer than forty characters for this test.']
PROPOSAL={'name':'test','hypothesis':'test','training_script':'print(1)','lora_rank':8,'learning_rate':.0001}

class Datasets:
    def invent(self,**kwargs):return SimpleNamespace(estimate=True,id=None,available_credits=100)
    def upload_file(self,*args,**kwargs):return SimpleNamespace(dataset_id='dataset-1')
    def get_status(self,*args):return SimpleNamespace(status='succeeded')
class Training:
    def __init__(self,fail=False):self.fail=fail;self.calls=0
    def create(self,**kwargs):
        self.calls+=1
        if self.fail:raise TimeoutError('ambiguous')
        return SimpleNamespace(id='job-1')
    def get(self,*args):return SimpleNamespace(status='succeeded',download_available=True)
    def cancel(self,*args):return SimpleNamespace(status='cancelled')

def start_fake(dataset,path,*,ledger,operation_id):
    ledger.reserve(operation_id,'e2b',.1)
    state={'dataset_id':dataset,'operation_id':operation_id,'sandbox_id':'guard','pid':1}
    atomic_json(path,state);return state

def finish_fake(state,*,ledger,receipt_path):ledger.settle(state['operation_id'],.01,method='documented_estimate')

class PilotTests(unittest.TestCase):
    def prepare(self,root,client,ledger):
        source=root/'source.jsonl';source.write_text(json.dumps({'prompt':'hello','completion':'world'})+'\n')
        p=root/'pilot';upload_dataset(client,ledger,p,source,PROPOSAL,PROTECTED)
        state=poll_dataset(client,ledger,p);self.assertEqual(state['phase'],'dataset_ready')
        return p
    def ledger(self,root):
        l=Ledger(root/'ledger.json');l.create(total_usd=5,e2b_limit_usd=4,modal_limit_usd=0,credit_usd_assumption=1);return l
    def test_one_training_job_has_guard_and_accounted_reserves(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);l=self.ledger(root);c=SimpleNamespace(datasets=Datasets(),autoscientist=Training());p=self.prepare(root,c,l)
            with patch('experiments.adaption_pilot.start_guard',side_effect=start_fake), \
                 patch('experiments.adaption_pilot.heartbeat'),patch('experiments.adaption_pilot.finish_guard',side_effect=finish_fake):
                self.assertEqual(launch_training(c,l,p)['phase'],'training')
                self.assertEqual(poll_training(c,l,p)['phase'],'trained')
            self.assertEqual(c.autoscientist.calls,1)
            self.assertAlmostEqual(l.view()['spent']['adaption'],.2)
    def test_ambiguous_training_submission_is_not_retried(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);l=self.ledger(root);c=SimpleNamespace(datasets=Datasets(),autoscientist=Training(fail=True));p=self.prepare(root,c,l)
            with patch('experiments.adaption_pilot.start_guard',side_effect=start_fake), \
                 patch('experiments.adaption_pilot.heartbeat'):
                with self.assertRaises(TimeoutError):launch_training(c,l,p)
                with self.assertRaises(ValueError):launch_training(c,l,p)
            self.assertEqual(c.autoscientist.calls,1)
            self.assertEqual(json.loads((p/'pilot.json').read_text())['phase'],'training_unconfirmed')
            with self.assertRaisesRegex(ValueError,'Unmeasured'):l.reserve('next','e2b',.1)

    def test_unavailable_balance_during_training_requests_cancel(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);l=self.ledger(root);c=SimpleNamespace(datasets=Datasets(),autoscientist=Training());p=self.prepare(root,c,l)
            c.autoscientist.get=lambda *a:SimpleNamespace(status='running',download_available=False)
            c.autoscientist.cancel=lambda *a:setattr(c.autoscientist,'cancelled',True)
            with patch('experiments.adaption_pilot.start_guard',side_effect=start_fake), \
                 patch('experiments.adaption_pilot.heartbeat'),patch('experiments.adaption_pilot.finish_guard',side_effect=finish_fake):
                launch_training(c,l,p)
                c.datasets.invent=lambda **kw: (_ for _ in ()).throw(RuntimeError('unavailable'))
                with self.assertRaises(RuntimeError):poll_training(c,l,p)
            self.assertTrue(c.autoscientist.cancelled)
            self.assertEqual(json.loads((p/'pilot.json').read_text())['phase'],'cancellation_pending')
