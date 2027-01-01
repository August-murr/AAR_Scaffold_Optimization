import fcntl
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.approved_pilot_driver import drive
from experiments.shared_ledger import Ledger


class PilotDriverTests(unittest.TestCase):
    def setUp(self):
        checker=patch('experiments.approved_pilot_driver.check_quota',return_value={'state':'safe'});checker.start();self.addCleanup(checker.stop)
    def make_pilot(self,root,phase='ready'):
        ledger=Ledger(root/'ledger.json');ledger.create(total_usd=15,e2b_limit_usd=12,modal_limit_usd=0,credit_usd_assumption=1)
        baseline=root/'stock-baseline';baseline.mkdir();(baseline/'baseline.json').write_text(json.dumps({'phase':phase,'next_index':0}))
        pointer=root/'pointer.json';pointer.write_text(json.dumps({'root':str(root),'ledger':str(root/'ledger.json'),'authorized_candidates':1,'name':'test','quota_guard_root':str(root/'quota')}))
        return ledger,baseline,pointer
    def test_interrupted_stage_is_held_not_replayed(self):
        with tempfile.TemporaryDirectory(dir='/workspace/scratch') as d:
            root=Path(d);ledger,baseline,pointer=self.make_pilot(root,'executing_stage')
            with patch('experiments.approved_pilot_driver.advance_stock_baseline') as advance:
                state=drive(pointer,poll_seconds=1)
            self.assertEqual(state['phase'],'hold_baseline');advance.assert_not_called()
    def test_busy_existing_stage_is_not_reported_stopped(self):
        with tempfile.TemporaryDirectory(dir='/workspace/scratch') as d:
            root=Path(d);ledger,baseline,pointer=self.make_pilot(root,'executing_stage');stop=threading.Event();stop.set()
            with (baseline/'baseline.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);state=drive(pointer,poll_seconds=1,stop_event=stop)
            self.assertEqual(state['phase'],'stop_requested_existing_stage')
    def test_finished_baseline_starts_only_one_authorized_candidate(self):
        with tempfile.TemporaryDirectory(dir='/workspace/scratch') as d:
            root=Path(d);ledger,baseline,pointer=self.make_pilot(root,'completed')
            b={'phase':'completed','template_identity':{'template_id':'t','build_id':'b'},'panel_paths':{'opi':'o','hijacking':'h','extraction':'e'},
               'manifest':'manifest','opi_baseline':'opi','tt_baseline':'tt','baseline_proof':'proof'}
            (baseline/'baseline.json').write_text(json.dumps(b));(root/'template-build').mkdir()
            (root/'template-build/build.json').write_text(json.dumps({'status':'ready','template_identity':b['template_identity']}))
            with patch('experiments.approved_pilot_driver.load_injection_fragments',return_value=['fragment']), \
                 patch('experiments.approved_pilot_driver.create_session') as create, \
                 patch('experiments.approved_pilot_driver.new_adaption_client',return_value=None), \
                 patch('experiments.approved_pilot_driver.drive_session',return_value={'phase':'completed'}):
                state=drive(pointer,poll_seconds=1)
            self.assertEqual(state['phase'],'completed');self.assertEqual(create.call_args.kwargs['max_candidates'],1)
    def test_quota_pause_prevents_any_pilot_work(self):
        with tempfile.TemporaryDirectory(dir='/workspace/scratch') as d:
            root=Path(d);ledger,baseline,pointer=self.make_pilot(root)
            with patch('experiments.approved_pilot_driver.check_quota',return_value={'state':'pause'}), \
                 patch('experiments.approved_pilot_driver.advance_stock_baseline') as advance:
                with self.assertRaisesRegex(ValueError,'quota guard'):drive(pointer,poll_seconds=1)
            advance.assert_not_called()
    def test_quota_dropping_during_a_stage_signals_stop(self):
        with tempfile.TemporaryDirectory(dir='/workspace/scratch') as d:
            root=Path(d);ledger,baseline,pointer=self.make_pilot(root)
            def active_stage(*args,**kwargs):
                self.assertTrue(kwargs['stop_event'].wait(8));raise RuntimeError('stopped')
            with patch('experiments.approved_pilot_driver.check_quota',side_effect=[{'state':'safe'},{'state':'pause'}]), \
                 patch('experiments.approved_pilot_driver.advance_stock_baseline',side_effect=active_stage):
                result=drive(pointer,poll_seconds=1)
            self.assertEqual(result['phase'],'hold_baseline');self.assertEqual(result['stop_reason'],'codex_quota_pause')


if __name__=='__main__':unittest.main()
