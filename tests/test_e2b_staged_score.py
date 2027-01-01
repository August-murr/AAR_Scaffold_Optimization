import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.e2b_checkpoint_plan import checkpoint_steps
from experiments.e2b_staged_score import score_stages
from experiments.shared_ledger import Ledger


class StagedScoreTests(unittest.TestCase):
    def prepare(self,root):
        ledger=Ledger(root/'ledger.json');ledger.create(total_usd=10,e2b_limit_usd=10,modal_limit_usd=0,credit_usd_assumption=1)
        manifest=root/'manifest.json';manifest.write_text('{"hashes":{"worker":"sha"}}')
        base=root/'base.json';base.write_text('{}');dirs=[]
        for index,step in enumerate(checkpoint_steps('trial',duration_seconds=120)):
            directory=root/f'stage-{index:02d}';directory.mkdir();dirs.append(directory)
            guard=f'trial-stage-{index:02d}-guard';job=f'trial-stage-{index:02d}-job'
            ledger.reserve_batch([(guard,'e2b',.01),(job,'e2b',.01)])
            ledger.settle(guard,.005);ledger.settle(job,.005)
            state={'phase':'completed','index':index,'ledger':str(ledger.path.resolve()),'step':step,'guard_operation':guard,'job_operation':job,'stock':False,'template_identity':{'template_id':'template','build_id':'build'}}
            (directory/'stage.json').write_text(json.dumps(state))
            data=json.dumps({'index':index}).encode();(directory/'result.json').write_bytes(data)
            (directory/'evaluation.json').write_text(json.dumps({'status':'completed','sandbox_killed':True,
                'ledger_operation_id':job,'code_hashes':{'worker':'sha'},'result_sha256':hashlib.sha256(data).hexdigest(),
                'run_name':step['run_name'],'kind':step['kind'],'batch_size':step['batch_size'],'duration_seconds':step['duration_seconds'],
                'template_identity':{'template_id':'template','build_id':'build'}}))
        return ledger,manifest,base,dirs
    def test_scores_only_verified_complete_stages(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger,manifest,base,dirs=self.prepare(root)
            with patch('experiments.e2b_staged_score.merge_opi_blocks',return_value={'merged':'opi'}), \
                 patch('experiments.e2b_staged_score.merge_chunks',side_effect=[{'half':1},{'half':2}]), \
                 patch('experiments.e2b_staged_score.score_checkpoint',return_value={'score':.2,'passes_gates':True}) as score:
                result=score_stages(list(reversed(dirs)),ledger,run_name='trial',opi_baseline=base,tt_baseline=base,code_manifest=manifest,output=root/'score.json',expected_template_identity={'template_id':'template','build_id':'build'})
            self.assertEqual(result['comparison']['score'],.2);self.assertTrue((root/'score.json').exists())
            self.assertEqual(score.call_args.args[-1],[{'half':1},{'half':2}])
    def test_tampered_or_duplicate_results_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ledger,manifest,base,dirs=self.prepare(root);kwargs=dict(run_name='trial',opi_baseline=base,tt_baseline=base,code_manifest=manifest,output=root/'score.json',expected_template_identity={'template_id':'template','build_id':'build'})
            (dirs[4]/'result.json').write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError,'provenance'):score_stages(dirs,ledger,**kwargs)
            with self.assertRaises(ValueError):score_stages(dirs[:-1]+[dirs[0]],ledger,**kwargs)


if __name__=='__main__':unittest.main()
