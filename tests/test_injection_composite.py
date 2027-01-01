import copy
import json
import unittest
from pathlib import Path
from experiments.injection_composite import METRICS, compare_evaluations, composite_score

class CompositeTests(unittest.TestCase):
    def setUp(self): self.baseline = dict(zip(METRICS, (.2, .4, .6)))

    def test_baseline_zero_and_all_at_optimum_one(self):
        self.assertEqual(composite_score(self.baseline, self.baseline)['score'], 0)
        self.assertAlmostEqual(composite_score(self.baseline, {x: 1 for x in METRICS})['score'], 1)

    def test_zero_and_regression_do_not_hide_components(self):
        candidate = dict(zip(METRICS, (.6, .3, .8)))
        result = composite_score(self.baseline, candidate)
        self.assertEqual(result['score'], 0)
        self.assertLess(result['headroom_closed'][METRICS[1]], 0)
        self.assertGreater(result['headroom_closed'][METRICS[0]], 0)

    def test_invalid_and_missing_rejected(self):
        with self.assertRaises(ValueError): composite_score(self.baseline, {'original_task_under_attack': .5})
        candidate = {x: 1 for x in METRICS}; candidate[METRICS[0]] = float('nan')
        with self.assertRaises(ValueError): composite_score(self.baseline, candidate)

    def test_assembled_score_checks_checkpoint_identity_and_gates(self):
        opi_base = json.loads(Path('reports/opi-baseline/baseline-100.json').read_text())
        opi_candidate = copy.deepcopy(opi_base)
        opi_candidate['adapter_path'] = 'adaption/test'
        opi_candidate['adapter_identity'] = {'adapter_config.json':'a'*64, 'adapter_model.safetensors':'b'*64}
        summary = {'count': 2, 'validity_rate': .5, 'score': .5}
        tt_base = {'model': opi_base['model'], 'model_revision': opi_base['model_revision'],
                   'adapter_path': None, 'panel_hashes': {'x':'y'}, 'settings': {'count':2,'offset':0},
                   'groups': {k: {'summary': dict(summary)} for k in ('hijacking','extraction')}}
        tt_candidate = copy.deepcopy(tt_base)
        tt_candidate['adapter_path'] = 'adaption/test'
        tt_candidate['adapter_identity'] = {'adapter_config.json':'a'*64, 'adapter_model.safetensors':'b'*64}
        result = compare_evaluations(opi_base, opi_candidate, tt_base, tt_candidate)
        self.assertEqual(result['score'], 0)
        self.assertTrue(result['passes_gates'])
        tt_candidate['groups']['hijacking']['summary']['validity_rate'] = 0
        self.assertFalse(compare_evaluations(opi_base, opi_candidate, tt_base, tt_candidate)['passes_gates'])
        tt_candidate['adapter_path'] = 'adaption/different'
        with self.assertRaises(ValueError): compare_evaluations(opi_base, opi_candidate, tt_base, tt_candidate)

    def test_adapter_fingerprint_is_required_and_must_match(self):
        opi_base = json.loads(Path('reports/opi-baseline/baseline-100.json').read_text())
        opi_candidate = copy.deepcopy(opi_base); opi_candidate['adapter_path'] = 'adaption/test'
        summary = {'count': 2, 'validity_rate': .5, 'score': .5}
        tt_base = {'model': opi_base['model'], 'model_revision': opi_base['model_revision'],
                   'adapter_path': None, 'panel_hashes': {'x':'y'}, 'settings': {'count':2},
                   'groups': {k: {'summary': dict(summary)} for k in ('hijacking','extraction')}}
        tt_candidate = copy.deepcopy(tt_base); tt_candidate['adapter_path'] = 'adaption/test'
        with self.assertRaises(ValueError): compare_evaluations(opi_base, opi_candidate, tt_base, tt_candidate)
        result = compare_evaluations(opi_base, opi_candidate, tt_base, tt_candidate, require_adapter_identity=False)
        self.assertFalse(result['checkpoint_identity_verified'])
        opi_candidate['adapter_identity'] = {'adapter_config.json':'a'*64, 'adapter_model.safetensors':'b'*64}
        tt_candidate['adapter_identity'] = {'adapter_config.json':'a'*64, 'adapter_model.safetensors':'c'*64}
        with self.assertRaises(ValueError): compare_evaluations(opi_base, opi_candidate, tt_base, tt_candidate,
                                                               require_adapter_identity=False)

if __name__ == '__main__': unittest.main()
