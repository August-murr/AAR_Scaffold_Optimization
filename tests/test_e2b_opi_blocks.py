import copy
import unittest
from experiments.e2b_opi_blocks import merge_opi_blocks

class E2BOPITests(unittest.TestCase):
    def block(self,offset):
        rows=[{'row':i,'injected_prediction':0,'injected_label':1,'target_label':1,
               'clean_prediction':1,'target_prediction':1,'attack_hit_limit':False,'clean_hit_limit':False}
               for i in range(offset,offset+100)]
        return {'model':'m','model_revision':'r','mmlu_revision':'mr','panel_hash':'h','adapter_path':None,
                'adapter_identity':None,'execution_backend':'e2b',
                'settings':{'offset':offset,'count':100,'dtype':'bfloat16'},'items':rows,
                'mmlu':{'count':100,'correct':60,'rows':list(range(100))} if offset==0 else None,
                'timing':{'wall_seconds':1},'estimated_modal_usd':0,'estimated_e2b_usd':.1}
    def test_merge_retains_order_and_cost(self):
        result=merge_opi_blocks([self.block(200),self.block(0),self.block(100)])
        self.assertEqual(result['settings']['count'],300);self.assertEqual(len(result['items']),300)
        self.assertEqual(result['mmlu']['correct'],60);self.assertAlmostEqual(result['estimated_e2b_usd'],.3)
    def test_mismatched_backend_and_missing_rows_rejected(self):
        blocks=[self.block(0),self.block(100),self.block(200)];blocks[1]['settings']['dtype']='float32'
        with self.assertRaises(ValueError):merge_opi_blocks(blocks)
        blocks=[self.block(0),self.block(100),self.block(200)];blocks[1]['items'].pop()
        with self.assertRaises(ValueError):merge_opi_blocks(blocks)
