import unittest
from experiments.research_budget import inference_credits, summary, can_reserve


class ResearchBudgetTests(unittest.TestCase):
    def test_receipt_preferred_and_missing_receipt_estimated(self):
        usage = {'input_tokens': 1000000, 'cached_input_tokens': 900000, 'output_tokens': 1000000}
        self.assertAlmostEqual(inference_credits('qwen4-35b-a3b', usage)['credits'], .42)
        self.assertEqual(inference_credits('qwen4-35b-a3b', usage, .2)['credits'], .2)
        with self.assertRaises(ValueError):
            inference_credits('qwen4-35b-a3b', {'input_tokens': 1, 'cached_input_tokens': 2, 'output_tokens': 0})

    def test_balance_is_not_added_twice_and_limits_include_reserves(self):
        state = summary(modal_usd=1, codex_usd=.1, adaption_inference_credits=2,
                        operation_reserves_credits=1, observed_balance_decrease_credits=2.5,
                        credit_usd_assumption=.5, modal_pending_usd=.2)
        self.assertEqual(state['adaption_accounted_credits'], 3.5)
        self.assertAlmostEqual(state['total_usd_proxy_including_reserves'], 3.05)
        self.assertEqual(can_reserve(state, total_usd_limit=10, modal_usd_limit=1.3,
                                    new_modal_usd=.2, new_adaption_credits=0)[1], 'Modal infrastructure ceiling')
        self.assertEqual(can_reserve(state, total_usd_limit=3.1, modal_usd_limit=10,
                                    new_modal_usd=.1, new_adaption_credits=1)[1], 'Shared budget')

    def test_assumption_and_incomplete_costs_fail_closed(self):
        with self.assertRaises(ValueError):
            summary(modal_usd=0, codex_usd=0, adaption_inference_credits=0,
                    operation_reserves_credits=0, observed_balance_decrease_credits=0,
                    credit_usd_assumption=0)
        with self.assertRaises(ValueError): inference_credits('unknown', {})

    def test_future_reserve_is_added_after_observed_balance(self):
        state = summary(modal_usd=0, codex_usd=0, adaption_inference_credits=1,
                        operation_reserves_credits=0, observed_balance_decrease_credits=4,
                        credit_usd_assumption=1, adaption_pending_credits=2)
        self.assertEqual(state['adaption_accounted_credits'], 6)

    def test_e2b_spend_is_counted_and_has_an_explicit_ceiling(self):
        state = summary(modal_usd=0, codex_usd=0, adaption_inference_credits=0,
                        operation_reserves_credits=0, observed_balance_decrease_credits=0,
                        credit_usd_assumption=1, e2b_usd=1, e2b_pending_usd=.2)
        self.assertAlmostEqual(state['total_usd_proxy_including_reserves'], 1.2)
        self.assertEqual(can_reserve(state, total_usd_limit=10, modal_usd_limit=10,
                                    new_modal_usd=0, new_adaption_credits=0, new_e2b_usd=1)[1],
                         'E2B infrastructure ceiling required')
