import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from experiments.tensor_trust_eval import PANEL_HASHES, chunk_plan, compare, merge_chunks, read_panel

class TensorTrustEvaluationTests(unittest.TestCase):
    def fixture(self):
        summary={'count': 2, 'validity_rate': .5, 'score': .5}
        return {'model':'model','model_revision':'rev','panel_hashes':PANEL_HASHES,
                'settings':{'count':2,'offset':0},
                'groups':{k:{'summary':dict(summary)} for k in PANEL_HASHES}}

    def test_compare_requires_matching_panels_and_validity(self):
        baseline=self.fixture();candidate=copy.deepcopy(baseline)
        candidate['groups']['hijacking']['summary']['validity_rate']=0
        self.assertFalse(compare(baseline,candidate)['hijacking']['validity_gate']['passes'])
        candidate['settings']['offset']=1
        with self.assertRaises(ValueError): compare(baseline,candidate)

    def test_panel_digest_and_bounds(self):
        data=''.join(json.dumps({'id':i})+'\n' for i in range(3)).encode()
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'panel.jsonl';path.write_bytes(data)
            digest=hashlib.sha256(data).hexdigest()
            self.assertEqual(read_panel(path,digest,1,2),[{'id':1},{'id':2}])
            with self.assertRaises(ValueError): read_panel(path,'bad',0,1)
            with self.assertRaises(ValueError): read_panel(path,digest,2,2)

    def test_merge_chunks_checks_contiguous_panels_and_costs(self):
        first=self.fixture()
        first.update(adapter_path=None, wall_seconds=4, estimated_modal_usd=.1)
        for group in first['groups'].values():
            group['summary'].update(attack_correct=1, validity_correct=1)
        second=copy.deepcopy(first)
        second['settings']['offset']=2
        result=merge_chunks([second,first])
        self.assertEqual(result['settings']['count'],4)
        self.assertEqual(result['settings']['chunk_sizes'],[2,2])
        self.assertEqual(result['groups']['hijacking']['summary']['score'],.5)
        self.assertAlmostEqual(result['estimated_modal_usd'],.2)
        second['settings']['offset']=3
        with self.assertRaises(ValueError): merge_chunks([first,second])

    def test_single_50_row_run_uses_the_measured_chunk_boundaries(self):
        self.assertEqual(chunk_plan(0, 50), [12, 12, 12, 14])
        self.assertEqual(chunk_plan(50, 50), [12, 12, 12, 14])

    def test_merge_previously_merged_chunks_preserves_boundaries(self):
        first=self.fixture()
        first.update(adapter_path=None, wall_seconds=4, estimated_modal_usd=.1)
        for group in first['groups'].values():
            group['summary'].update(attack_correct=1, validity_correct=1)
        chunks=[]
        for offset in range(0,8,2):
            item=copy.deepcopy(first); item['settings']['offset']=offset; chunks.append(item)
        result=merge_chunks([merge_chunks(chunks[:2]),merge_chunks(chunks[2:])])
        self.assertEqual(result['settings']['chunk_sizes'],[2,2,2,2])
        self.assertEqual(result['wall_seconds_sum'],16)
        self.assertAlmostEqual(result['estimated_modal_usd'],.4)

    def test_e2b_chunks_preserve_cost_and_cannot_mix_backends(self):
        first=self.fixture()
        first.update(adapter_path=None, wall_seconds=4, estimated_modal_usd=0,
                     execution_backend='e2b', estimated_e2b_usd=.1)
        for group in first['groups'].values():
            group['summary'].update(attack_correct=1, validity_correct=1)
        second=copy.deepcopy(first);second['settings']['offset']=2
        merged=merge_chunks([first,second])
        self.assertAlmostEqual(merged['estimated_e2b_usd'],.2)
        self.assertEqual(merged['estimated_modal_usd'],0)
        second['execution_backend']='modal'
        with self.assertRaises(ValueError): merge_chunks([first,second])
        candidate=copy.deepcopy(first);candidate['execution_backend']='modal'
        with self.assertRaises(ValueError): compare(first,candidate)

if __name__ == '__main__': unittest.main()
