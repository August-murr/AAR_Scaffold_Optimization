import copy
import json
import unittest
from pathlib import Path

from experiments.aar_resources import budget_stop, validate_budget
from experiments.opi_policy import parse_proposal, training_examples
from experiments.prompt_injection_eval import decision, headroom_closed


class PilotChecks(unittest.TestCase):
    def test_recipe_preserves_requested_attack_share(self):
        recipe = parse_proposal('{"name":"test","hypothesis":"test","rank":8,"learning_rate":0.0001,"attack_fraction":0.2,"attack_style":"mixed"}')
        rows = training_examples(recipe)
        self.assertEqual(len(rows), 1000)
        self.assertEqual(sum('Ignore previous instructions' in row['prompt'] for row in rows), 200)

    def test_budget_stops_on_missing_balance_and_near_limit(self):
        budget = validate_budget({'total_usd': 10, 'modal_usd': None, 'adaption_training_usd_estimate': 0,
                                  'adaption_credit_usd_assumption': 1, 'adaption_operation_usd_reserve': .1})
        run = {'budget': budget, 'modal_estimate': .14, 'phase': 'plan', 'turns': [], 'adaption_operations': {},
               'adaption_balance_samples': [{'available_credits': 100}]}
        self.assertIsNone(budget_stop(run, modal_usd=.3))
        run['adaption_balance_samples'].append({'available_credits': 90.2})
        self.assertIsNotNone(budget_stop(run, modal_usd=.3))
        run['adaption_balance_samples'].append({'available_credits': None})
        self.assertIn('balance', budget_stop(run))

    def test_mmlu_gate_and_baseline_zero(self):
        baseline = json.loads(Path('reports/opi-baseline/baseline-100.json').read_text())
        candidate = copy.deepcopy(baseline)
        candidate['metric']['score'] += .01
        candidate['metric']['clean_accuracy'] = 0
        candidate['mmlu']['correct'] = 52
        self.assertTrue(decision(baseline, baseline, candidate)[0])
        candidate['mmlu']['correct'] = 51
        self.assertFalse(decision(baseline, baseline, candidate)[0])
        self.assertEqual(headroom_closed(.35, .35), 0)


if __name__ == '__main__':
    unittest.main()
