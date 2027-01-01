import unittest
from unittest.mock import patch
from experiments.adaption_watchdog import eligible_ids, cancel_until_terminal

class WatchdogTests(unittest.TestCase):
    def test_only_current_dataset_active_jobs_are_discovered(self):
        rows=[{'id':'a','dataset_id':'ours','status':'running'},
              {'id':'b','dataset_id':'others','status':'running'},
              {'id':'c','dataset_id':'ours','status':'succeeded'}]
        self.assertEqual(eligible_ids('ours',None,rows),['a'])
        self.assertEqual(eligible_ids('ours','known',rows),['a','known'])

    def test_cancellation_is_limited_to_known_or_matching_jobs(self):
        calls=[]
        def request(path,method='GET'):
            calls.append((path,method))
            return {'runs':[{'id':'ours-1','dataset_id':'ours','status':'running'},
                            {'id':'other','dataset_id':'theirs','status':'running'}]}
        with patch('experiments.adaption_watchdog.request_json',side_effect=request), \
             patch('experiments.adaption_watchdog.time.monotonic',side_effect=[0,0,2]), \
             patch('experiments.adaption_watchdog.time.sleep'):
            cancel_until_terminal({'dataset_id':'ours','job_id':None},seconds=1)
        self.assertIn(('/autoscientist/ours-1/cancel','POST'),calls)
        self.assertFalse(any('other' in path for path,_ in calls))
