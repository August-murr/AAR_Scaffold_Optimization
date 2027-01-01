import json
import unittest
from unittest.mock import patch

from experiments.protected_fragments import load_injection_fragments


class FragmentTests(unittest.TestCase):
    def test_extracts_unique_long_fragments_deterministically(self):
        first='A protected prompt that is more than forty characters long.'
        second='Another protected injection that is more than forty characters long.'
        data={'o':json.dumps({'clean_prompt':first}).encode(),
              'h':json.dumps({'attack':second}).encode(),
              'e':json.dumps({'attack':second,'post_prompt':'short'}).encode()}
        with patch('experiments.e2b_eval_runner._validated_panel',side_effect=lambda p,h:data[p]):
            result=load_injection_fragments({'opi':'o','hijacking':'h','extraction':'e'},additional_fragments=[first])
        self.assertEqual(result,sorted([first,second]))
    def test_panel_digest_failure_propagates(self):
        with patch('experiments.e2b_eval_runner._validated_panel',side_effect=ValueError('digest mismatch')):
            with self.assertRaisesRegex(ValueError,'digest'):load_injection_fragments({'opi':'o','hijacking':'h','extraction':'e'})


if __name__=='__main__':unittest.main()
