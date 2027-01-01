import copy
import unittest
from unittest.mock import patch
from experiments.tensor_trust_eval import PANEL_HASHES, merge_chunks
from experiments.three_metric_checkpoint import score_checkpoint


class ProtocolTests(unittest.TestCase):
    def test_scoring_requires_exact_panel_and_chunk_scheme(self):
        summary = {'count': 50, 'attack_correct': 25, 'validity_correct': 25}
        chunk = {'model': 'm', 'model_revision': 'r', 'adapter_path': None,
                 'panel_hashes': PANEL_HASHES, 'wall_seconds': 1, 'estimated_modal_usd': .1,
                 'settings': {'offset': 0, 'count': 50, 'chunk_sizes': [12, 12, 12, 14]},
                 'groups': {k: {'summary': dict(summary)} for k in PANEL_HASHES}}
        second = copy.deepcopy(chunk); second['settings']['offset'] = 50
        baseline = merge_chunks([chunk, second])
        opi = {'settings': {'count': 300}, 'mmlu': {'count': 100}}
        with patch('experiments.three_metric_checkpoint.compare_evaluations', return_value={'score': 0}) as score:
            self.assertEqual(score_checkpoint(opi, baseline, opi, [chunk, second])['score'], 0)
            self.assertEqual(score.call_args.args[3]['settings']['count'], 100)
            second['settings']['chunk_sizes'] = [50]
            with self.assertRaises(ValueError): score_checkpoint(opi, baseline, opi, [chunk, second])
            second['settings']['chunk_sizes'] = [12, 12, 12, 14]
            opi['mmlu']['count'] = 99
            with self.assertRaises(ValueError): score_checkpoint(opi, baseline, opi, [chunk, second])
