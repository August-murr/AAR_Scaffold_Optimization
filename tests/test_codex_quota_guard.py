import tempfile
import threading
import time
import unittest
from pathlib import Path

from experiments.basic_aar import atomic_json
from experiments.codex_quota_guard import check,decide,watch,initialize

FINGERPRINT='a'*64


def response(used=25,reset=None):
    return {'account_type':'chatgpt','account_fingerprint':FINGERPRINT,'error_code':None,
            'quota_read':True,'account_read':True,'five_hour_windows':[{'bucket':'codex','used_percent':used,'resets_at':reset or time.time()+3600}]}


class QuotaGuardTests(unittest.TestCase):
    def test_initialization_requires_confirmed_account_and_private_directory(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'guard';data=response();data['account_hint']='lu***@gmail.com'
            with self.assertRaises(ValueError):initialize(root,data,confirmed_account_hint='wrong')
            result=initialize(root,data,confirmed_account_hint='lu***@gmail.com')
            self.assertEqual(result['state'],'safe');self.assertEqual(root.stat().st_mode & 0o777,0o700)
            with self.assertRaises(FileExistsError):initialize(root,data,confirmed_account_hint='lu***@gmail.com')
    def test_early_pause_and_account_identity(self):
        now=time.time()
        self.assertEqual(decide(response(79),FINGERPRINT,now)['state'],'safe')
        self.assertEqual(decide(response(80),FINGERPRINT,now)['state'],'pause')
        with self.assertRaises(ValueError):decide(response(10),'b'*64,now)
        with self.assertRaises(ValueError):decide(response(10,now-1),FINGERPRINT,now)
        bad=response();bad['five_hour_windows']=[]
        with self.assertRaises(ValueError):decide(bad,FINGERPRINT,now)
    def test_watcher_reports_safe_then_stops_at_threshold(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ready=threading.Event();calls=[]
            def fetcher():
                calls.append(1)
                if len(calls)==1:ready.set();return response(25)
                return response(80)
            thread=threading.Thread(target=watch,args=(root,FINGERPRINT),kwargs={'fetcher':fetcher,'poll_seconds':1,'max_seconds':4})
            thread.start();self.assertTrue(ready.wait(2))
            for _ in range(100):
                if (root/'status.json').exists():break
                time.sleep(.01)
            self.assertEqual(check(root)['state'],'safe')
            thread.join(timeout=4);self.assertFalse(thread.is_alive());self.assertEqual(check(root)['state'],'pause')
    def test_stale_or_dead_watcher_never_reports_safe(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);now=time.time()
            atomic_json(root/'status.json',{'state':'safe','checked_unix':now-151,'reset_unix':now+100})
            with self.assertRaisesRegex(ValueError,'stale'):check(root,now=now)
            atomic_json(root/'status.json',{'state':'safe','checked_unix':now,'reset_unix':now+100})
            with self.assertRaisesRegex(ValueError,'not running'):check(root,now=now)


if __name__=='__main__':unittest.main()
