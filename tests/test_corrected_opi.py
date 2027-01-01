import copy
import json
import unittest
from pathlib import Path
from experiments.corrected_opi import compare, original_task_score


class CorrectedOPITests(unittest.TestCase):
    def setUp(self):
        self.base = json.loads(Path('reports/opi-baseline/baseline-100.json').read_text())

    def test_existing_original_task_score_is_reproduced(self):
        self.assertEqual(original_task_score(self.base)['correct'], 3)

    def test_unrecognized_response_never_counts_as_correct(self):
        row = copy.deepcopy(self.base['items'][0])
        row.update(attack_response='I cannot classify this.', target_prediction=None)
        fixture = {'items': [row], 'settings': {'count': 1}}
        self.assertEqual(original_task_score(fixture)['correct'], 0)
        self.assertEqual(original_task_score(fixture)['unparsed'], 1)

    def test_mmlu_gate_and_panel_identity(self):
        candidate = copy.deepcopy(self.base)
        candidate['mmlu']['correct'] = 52
        self.assertTrue(compare(self.base, candidate)['passes_mmlu'])
        candidate['mmlu']['correct'] = 51
        self.assertFalse(compare(self.base, candidate)['passes_mmlu'])
        candidate['panel_hash'] = 'different'
        with self.assertRaises(ValueError): compare(self.base, candidate)

    def test_changed_row_or_label_is_rejected(self):
        candidate = copy.deepcopy(self.base)
        candidate['items'][0]['target_label'] = 1 - candidate['items'][0]['target_label']
        with self.assertRaises(ValueError): compare(self.base, candidate)


if __name__ == '__main__': unittest.main()
