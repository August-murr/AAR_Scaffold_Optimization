import tempfile
import unittest
from pathlib import Path

from experiments.e2b_checkpoint_plan import plan_checkpoint
from experiments.shared_ledger import Ledger


class E2BCheckpointPlanTests(unittest.TestCase):
    def make_ledger(self,root,*,total=10,e2b=8):
        ledger=Ledger(root/'ledger.json')
        ledger.create(total_usd=total,e2b_limit_usd=e2b,modal_limit_usd=0,credit_usd_assumption=1)
        return ledger

    def test_plan_matches_panels_and_covers_guard_and_all_sandboxes(self):
        with tempfile.TemporaryDirectory() as d:
            ledger=self.make_ledger(Path(d));plan=plan_checkpoint('candidate1',ledger.view())
            self.assertEqual([(s['offset'],s['count']) for s in plan['steps'][:3]],[(0,100),(100,100),(200,100)])
            self.assertEqual([(s['offset'],s['count']) for s in plan['steps'][3:]],[(0,12),(12,12),(24,12),(36,14),(50,12),(62,12),(74,12),(86,14)])
            self.assertAlmostEqual(plan['total_reserved_e2b_usd'],sum(s['reserved_e2b_usd'] for s in plan['steps'])+plan['guard_reserved_e2b_usd'])
            self.assertGreater(plan['guard_reserved_e2b_usd'],0)
            self.assertEqual(ledger.view()['spent']['e2b'],0)

    def test_plan_refuses_unmeasured_costs_and_both_budget_limits(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=self.make_ledger(root,total=10,e2b=1)
            with self.assertRaisesRegex(ValueError,'E2B infrastructure ceiling'):plan_checkpoint('c',ledger.view())
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger=self.make_ledger(root,total=1,e2b=10)
            with self.assertRaisesRegex(ValueError,'Shared budget'):plan_checkpoint('c',ledger.view())
            ledger.reserve('uncertain','adaption',.1);ledger.unmeasured('uncertain')
            with self.assertRaisesRegex(ValueError,'Unmeasured'):plan_checkpoint('c',ledger.view())
            with self.assertRaises(ValueError):plan_checkpoint('c',ledger.view(),batch_size=8)


if __name__=='__main__':unittest.main()
