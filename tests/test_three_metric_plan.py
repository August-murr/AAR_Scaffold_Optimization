import unittest
from experiments.research_budget import summary
from experiments.three_metric_plan import evaluation_plan


class PlanTests(unittest.TestCase):
    def test_plan_reserves_all_slices_before_launch(self):
        totals = summary(modal_usd=.2, codex_usd=0, adaption_inference_credits=0,
                         operation_reserves_credits=0, observed_balance_decrease_credits=0,
                         credit_usd_assumption=1)
        plan = evaluation_plan('trial1', 'runs/adapter', totals, total_usd_limit=4, modal_usd_limit=2)
        self.assertAlmostEqual(plan['modal_reserve_usd'], 1.708)
        self.assertEqual([x['args'][-1] for x in plan['steps']], ['diverse-development', 0, 50])
        with self.assertRaisesRegex(ValueError, 'Modal infrastructure ceiling'):
            evaluation_plan('trial1', 'runs/adapter', totals, total_usd_limit=4, modal_usd_limit=1)
        with self.assertRaises(ValueError):
            evaluation_plan('../bad', 'runs/adapter', totals, total_usd_limit=4, modal_usd_limit=4)
