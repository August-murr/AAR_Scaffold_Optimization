import io
import json
import unittest
from unittest.mock import patch
from experiments.e2b_job_watchdog import stop_sandboxes

class Response:
    def __init__(self,value):self.payload=io.BytesIO(json.dumps(value).encode())
    def __enter__(self):return self.payload
    def __exit__(self,*args):pass

class EvaluationGuardTests(unittest.TestCase):
    def test_only_explicit_or_matching_group_sandboxes_are_stopped(self):
        calls=[]
        def request(req,timeout):
            calls.append((req.get_method(),req.full_url))
            if req.get_method()=='GET':
                return Response([{'sandboxID':'ours','metadata':{'purpose':'aar-evaluation','guard_group':'group'}},
                                 {'sandboxID':'other','metadata':{'purpose':'aar-evaluation','guard_group':'other'}}])
            return Response({})
        with patch.dict('os.environ',{'E2B_API_KEY':'test'}), \
             patch('experiments.e2b_job_watchdog.urlopen',side_effect=request), \
             patch('experiments.e2b_job_watchdog.time.monotonic',side_effect=[0,0,31]), \
             patch('experiments.e2b_job_watchdog.time.sleep'):
            stop_sandboxes(['explicit'],'group',seconds=30)
        stopped={url.rsplit('/',1)[-1] for method,url in calls if method=='DELETE'}
        self.assertEqual(stopped,{'ours','explicit'})
