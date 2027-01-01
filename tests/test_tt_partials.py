import copy
import unittest
from experiments.tt_partials import add_arm,validate_partial

class TensorTrustPartialTests(unittest.TestCase):
    def test_resume_requires_exact_identity_and_row_count(self):
        identity={'settings':{'count':1,'offset':12},'model':'m'}
        event={'identity':identity,'arm':'hijacking_attack','record':{'outputs':[{'text':'x','tokens':1,'hit_limit':False}],'seconds':2}}
        partial=add_arm(None,event)
        self.assertIn('hijacking_attack',validate_partial(partial,identity))
        other=copy.deepcopy(identity);other['settings']['offset']=24
        with self.assertRaises(ValueError):validate_partial(partial,other)
        bad=copy.deepcopy(event);bad['record']['outputs']=[]
        with self.assertRaises(ValueError):add_arm(partial,bad)
    def test_conflicting_arm_is_rejected(self):
        identity={'settings':{'count':1}}
        event={'identity':identity,'arm':'extraction_attack','record':{'outputs':[{'text':'x','tokens':1,'hit_limit':False}],'seconds':1}}
        partial=add_arm(None,event)
        other=copy.deepcopy(event);other['record']['outputs'][0]['text']='y'
        with self.assertRaises(ValueError):add_arm(partial,other)
