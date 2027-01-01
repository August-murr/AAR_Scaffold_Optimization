import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.e2b_stock_baseline import create_stock_baseline,advance_stock_baseline
from experiments.shared_ledger import Ledger

IDENTITY={'template_id':'template','build_id':'build'}


class StockBaselineTests(unittest.TestCase):
    def setUp(self):
        checker=patch('experiments.e2b_stock_baseline.verify_e2b_template',return_value=IDENTITY);checker.start();self.addCleanup(checker.stop)
        checker=patch('experiments.e2b_stock_baseline.verify_code_manifest');checker.start();self.addCleanup(checker.stop)
    def setup_run(self,root):
        ledger=Ledger(root/'ledger');ledger.create(total_usd=5,e2b_limit_usd=5,modal_limit_usd=0,credit_usd_assumption=1)
        manifest=root/'manifest';manifest.write_text('{"hashes":{}}');panel=root/'panel';panel.write_text('private')
        create_stock_baseline(root/'stock',ledger,run_name='stock',template='template',
            panel_paths={'opi':panel,'hijacking':panel,'extraction':panel},code_manifest=manifest,duration_seconds=120)
        return ledger,root/'stock'
    def test_eleven_stock_stages_assemble_and_verify_baseline(self):
        with tempfile.TemporaryDirectory() as d:
            ledger,root=self.setup_run(Path(d));seen=[]
            def execute(stage,ledger,**kwargs):
                state=json.loads((stage/'stage.json').read_text());seen.append(state['index'])
                self.assertTrue(state['stock']);self.assertIsNone(kwargs['adapter_dir']);self.assertEqual(kwargs['expected_template_identity'],IDENTITY)
                for key in ('guard_operation','job_operation'):
                    op=ledger.operation(state[key]);ledger.claim(state[key],'e2b',op['amount']);ledger.settle(state[key],.001)
                state.update(phase='completed',template_identity=IDENTITY);(stage/'stage.json').write_text(json.dumps(state))
                (stage/'result.json').write_text(json.dumps({'index':state['index']}));(stage/'evaluation.json').write_text('{}')
                return state
            def verify(pairs,**kwargs):Path(kwargs['output']).write_text('{}')
            with patch('experiments.e2b_stock_baseline.merge_opi_blocks',return_value={'opi':1}), \
                 patch('experiments.e2b_stock_baseline.merge_chunks',side_effect=[{'half':1},{'half':2},{'tt':1}]), \
                 patch('experiments.e2b_stock_baseline.verify_baseline',side_effect=verify):
                for i in range(11):self.assertEqual(advance_stock_baseline(root,ledger,execute_fn=execute)['next_index'],i+1)
                state=advance_stock_baseline(root,ledger,execute_fn=execute)
            self.assertEqual(seen,list(range(11)));self.assertEqual(state['phase'],'completed')
            self.assertTrue(Path(state['baseline_proof']).is_file())
    def test_changed_template_blocks_before_reservation(self):
        with tempfile.TemporaryDirectory() as d:
            ledger,root=self.setup_run(Path(d))
            with patch('experiments.e2b_stock_baseline.verify_e2b_template',return_value={'template_id':'template','build_id':'different'}):
                with self.assertRaisesRegex(ValueError,'changed'):advance_stock_baseline(root,ledger)
            self.assertEqual(ledger.view()['reserved_or_unmeasured']['e2b'],0)


if __name__=='__main__':unittest.main()
