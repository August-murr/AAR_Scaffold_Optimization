import tempfile
import unittest
from pathlib import Path

from experiments.e2b_template_plan import template_build_plan,evaluator_template_definition
from experiments.shared_ledger import Ledger


class TemplatePlanTests(unittest.TestCase):
    def test_plan_is_offline_and_reserves_build_and_guard(self):
        with tempfile.TemporaryDirectory() as d:
            ledger=Ledger(Path(d)/'ledger');ledger.create(total_usd=1,e2b_limit_usd=1,modal_limit_usd=0,credit_usd_assumption=1)
            plan=template_build_plan(ledger.view())
            self.assertEqual(plan['cpu'],4);self.assertGreater(plan['guard_reserve_usd_proxy'],0)
            self.assertGreater(plan['builder_reserve_usd_proxy'],0);self.assertEqual(ledger.view()['spent']['e2b'],0)
            self.assertIsNotNone(evaluator_template_definition())
    def test_insufficient_or_uncertain_budget_blocks_plan(self):
        with tempfile.TemporaryDirectory() as d:
            ledger=Ledger(Path(d)/'ledger');ledger.create(total_usd=.1,e2b_limit_usd=1,modal_limit_usd=0,credit_usd_assumption=1)
            with self.assertRaisesRegex(ValueError,'Shared budget'):template_build_plan(ledger.view())
            ledger.reserve('unknown','adaption',.01);ledger.unmeasured('unknown')
            with self.assertRaisesRegex(ValueError,'Outstanding'):template_build_plan(ledger.view())


if __name__=='__main__':unittest.main()
