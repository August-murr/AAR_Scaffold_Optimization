import json
import tempfile
import unittest
from pathlib import Path
from experiments.tt_partial_stream import PartialStream
from experiments.tt_partials import PREFIX

class StreamTests(unittest.TestCase):
    def test_fragmented_private_event_is_saved_but_not_logged(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ident={'settings':{'offset':12,'count':1,'dtype':'bfloat16'},'adapter_identity':None}
            obj={'identity':ident,'arm':'extraction_attack','record':{'outputs':[{'text':'secret-output','tokens':1,'hit_limit':False}],'seconds':1}}
            stream=PartialStream(root/'partial.json',root/'progress',{'offset':12,'count':1,'dtype':'bfloat16','adapter_identity':None})
            msg=PREFIX+json.dumps(obj)+'\n';stream.feed(msg[:20]);stream.feed(msg[20:])
            self.assertIn('extraction_attack',json.loads((root/'partial.json').read_text())['arms'])
            self.assertNotIn('secret-output',(root/'progress').read_text())
    def test_wrong_offset_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ident={'settings':{'offset':13,'count':1,'dtype':'bfloat16'},'adapter_identity':None}
            obj={'identity':ident,'arm':'extraction_attack','record':{'outputs':[{'text':'x','tokens':1,'hit_limit':False}],'seconds':1}}
            stream=PartialStream(root/'partial.json',root/'progress',{'offset':12,'count':1,'dtype':'bfloat16','adapter_identity':None})
            with self.assertRaises(ValueError):stream.feed(PREFIX+json.dumps(obj)+'\n')
