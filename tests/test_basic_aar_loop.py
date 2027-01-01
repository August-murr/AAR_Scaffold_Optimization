import json
import tempfile
import unittest
from pathlib import Path
from experiments.basic_aar_loop import run_draft


class LoopTests(unittest.TestCase):
    protected=['A long protected evaluation fragment that must never appear in researcher evidence.']
    def test_repairs_a_script_failure_and_accumulates_cost(self):
        calls=[]
        def proposer(client,evidence,path,*,credit_ceiling):
            calls.append(evidence)
            return {'cost':{'credits':.01},'proposal':{'training_script':'x'}}
        def runner(script,protected,out,receipt,*,e2b_usd_ceiling):
            if len(calls)==1:
                Path(receipt).write_text(json.dumps({'error':'CommandExitException','script_log_tail':'bad line',
                                                      'e2b_usd_estimate_upper_rate':.02}))
                raise RuntimeError('failed')
            return {'rows':3,'e2b_usd_estimate_upper_rate':.03}
        with tempfile.TemporaryDirectory() as d:
            r=run_draft(None,{},self.protected,Path(d)/'run',inference_credit_cap=1,e2b_usd_cap=1,
                        proposer=proposer,sandbox_runner=runner)
            self.assertEqual(r['status'],'draft_ready');self.assertEqual(len(calls),2)
            self.assertAlmostEqual(r['inference_credits'],.02);self.assertAlmostEqual(r['e2b_usd_estimate'],.05)
    def test_unknown_sandbox_cost_halts(self):
        def proposer(*a,**kw): return {'cost':{'credits':.01},'proposal':{'training_script':'x'}}
        def runner(*a,**kw): raise RuntimeError('ambiguous')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'run'
            with self.assertRaises(RuntimeError):run_draft(None,{},self.protected,root,inference_credit_cap=1,e2b_usd_cap=1,
                                                           proposer=proposer,sandbox_runner=runner)
            self.assertEqual(json.loads((root/'run.json').read_text())['status'],'hold_sandbox_unreconciled')

    def test_evidence_does_not_expose_protected_examples(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'overlaps'):
                run_draft(None,{'nested':[self.protected[0]]},self.protected,Path(d)/'run',
                          inference_credit_cap=1,e2b_usd_cap=1)
