import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from experiments.basic_aar import propose, reserve_credits
from experiments.shared_ledger import Ledger


class FakeResponses:
    def __init__(self, fail=False, cost=.001): self.fail=fail; self.cost=cost; self.called=0
    def create(self, **kwargs):
        self.called+=1
        if self.fail: raise TimeoutError('ambiguous')
        args={'name':'test', 'hypothesis':'test', 'training_script':'print(1)', 'lora_rank':8, 'learning_rate':.0001}
        call=SimpleNamespace(type='function',function=SimpleNamespace(name='submit_proposal',arguments=json.dumps(args)))
        return SimpleNamespace(id='r1', usage=SimpleNamespace(model_dump=lambda: {'prompt_tokens':100,'completion_tokens':10,'cost':self.cost}),
            choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[call]))])

class BasicAARTests(unittest.TestCase):
    def test_receipt_records_provider_cost(self):
        responses=FakeResponses()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'receipt.json'
            client=SimpleNamespace(chat=SimpleNamespace(completions=responses))
            result=propose(client, {'baseline':0}, p, credit_ceiling=1)
            self.assertEqual(result['cost']['method'],'provider_receipt')
            self.assertEqual(json.loads(p.read_text())['status'],'completed')
            with self.assertRaises(ValueError): propose(client, {}, p, credit_ceiling=1)
    def test_ambiguous_request_stays_pending_and_cannot_retry(self):
        responses=FakeResponses(fail=True)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'receipt.json'
            client=SimpleNamespace(chat=SimpleNamespace(completions=responses))
            with self.assertRaises(TimeoutError): propose(client, {}, p, credit_ceiling=1)
            self.assertEqual(json.loads(p.read_text())['status'],'pending')
            with self.assertRaises(ValueError): propose(client, {}, p, credit_ceiling=1)
            self.assertEqual(responses.called,1)
    def test_cap_stops_before_api_call(self):
        responses=FakeResponses()
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): propose(SimpleNamespace(chat=SimpleNamespace(completions=responses)), {}, Path(d)/'x', credit_ceiling=1e-12)
            self.assertEqual(responses.called,0)

    def test_shared_budget_records_measured_model_usage(self):
        responses=FakeResponses()
        with tempfile.TemporaryDirectory() as d:
            ledger=Ledger(Path(d)/'ledger.json')
            ledger.create(total_usd=1,e2b_limit_usd=.5,modal_limit_usd=0,credit_usd_assumption=1)
            client=SimpleNamespace(chat=SimpleNamespace(completions=responses))
            propose(client,{},Path(d)/'receipt.json',credit_ceiling=1,ledger=ledger,operation_id='model-1')
            self.assertAlmostEqual(ledger.view()['spent']['adaption'],.001)
