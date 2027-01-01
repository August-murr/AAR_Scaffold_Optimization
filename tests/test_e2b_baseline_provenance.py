import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.e2b_baseline_provenance import verify_baseline


class BaselineProofTests(unittest.TestCase):
    def make_files(self,root):
        manifest=root/'manifest';manifest.write_text('{"hashes":{"worker":"digest"}}')
        opi=root/'opi';opi.write_text('{"merged":"opi"}');tt=root/'tt';tt.write_text('{"merged":"tt"}')
        pairs=[]
        slices=[('opi',x,100) for x in (0,100,200)]+[('tensor-trust',a,b) for a,b in ((0,12),(12,12),(24,12),(36,14),(50,12),(62,12),(74,12),(86,14))]
        for i,(kind,offset,count) in enumerate(slices):
            data=json.dumps({'adapter_path':None,'adapter_identity':None,'settings':{'offset':offset,'count':count}}).encode()
            result=root/f'result{i}';result.write_bytes(data);receipt=root/f'receipt{i}'
            receipt.write_text(json.dumps({'kind':kind,'status':'completed','sandbox_killed':True,'batch_size':2,
                'code_hashes':{'worker':'digest'},'result_sha256':hashlib.sha256(data).hexdigest(),
                'template_identity':{'template_id':'template','build_id':'build'}}))
            pairs.append((result,receipt))
        return pairs,manifest,opi,tt
    def test_verifies_and_records_only_digests(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);pairs,manifest,opi,tt=self.make_files(root)
            with patch('experiments.e2b_baseline_provenance.merge_opi_blocks',return_value={'merged':'opi'}), \
                 patch('experiments.e2b_baseline_provenance.merge_chunks',side_effect=[{'half':1},{'half':2},{'merged':'tt'}]):
                proof=verify_baseline(pairs,code_manifest=manifest,opi_baseline=opi,tt_baseline=tt,output=root/'proof',expected_template_identity={'template_id':'template','build_id':'build'})
            self.assertEqual(len(proof['source_digests']),11);self.assertNotIn('adapter_path',(root/'proof').read_text())
    def test_modified_result_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);pairs,manifest,opi,tt=self.make_files(root);pairs[3][0].write_text('{}')
            with self.assertRaisesRegex(ValueError,'provenance'):
                verify_baseline(pairs,code_manifest=manifest,opi_baseline=opi,tt_baseline=tt,output=root/'proof',expected_template_identity={'template_id':'template','build_id':'build'})
    def test_mixed_template_builds_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);pairs,manifest,opi,tt=self.make_files(root);receipt=pairs[4][1]
            value=json.loads(receipt.read_text());value['template_identity']['build_id']='different';receipt.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'provenance'):
                verify_baseline(pairs,code_manifest=manifest,opi_baseline=opi,tt_baseline=tt,output=root/'proof',expected_template_identity={'template_id':'template','build_id':'build'})


if __name__=='__main__':unittest.main()
