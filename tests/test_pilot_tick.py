import tempfile
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from experiments.pilot_tick import tick

class PilotTickTests(unittest.TestCase):
    def test_over_budget_requests_pilot_stop(self):
        ledger=SimpleNamespace(view=lambda:{'total_usd_proxy_including_reserves':5.1,'remaining_usd_proxy':-.1,'unmeasured_operations':[]})
        with tempfile.TemporaryDirectory() as d, patch('experiments.pilot_tick.ROOT',Path(d)), \
             patch('experiments.pilot_tick.Ledger',return_value=ledger), \
             patch('experiments.pilot_stop.stop',return_value={'stopped':True}) as stop:
            result=tick()
            self.assertTrue(result['budget_stop_requested']);stop.assert_called_once()
    def test_unmeasured_cost_requests_pilot_stop(self):
        ledger=SimpleNamespace(view=lambda:{'total_usd_proxy_including_reserves':1,'remaining_usd_proxy':4,'unmeasured_operations':['x']})
        with tempfile.TemporaryDirectory() as d, patch('experiments.pilot_tick.ROOT',Path(d)), \
             patch('experiments.pilot_tick.Ledger',return_value=ledger), \
             patch('experiments.pilot_stop.stop',return_value={'stopped':True}) as stop:
            result=tick()
            self.assertTrue(result['budget_stop_requested']);stop.assert_called_once()

    def test_failed_current_evaluation_requests_stop(self):
        ledger=SimpleNamespace(view=lambda:{'total_usd_proxy_including_reserves':1,'remaining_usd_proxy':4,'unmeasured_operations':[]})
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'aar-active-pilot.json').write_text(json.dumps({'pilot_root':str(root/'pilot'),
                'eval_guard':str(root/'guard.json'),'eval_prefixes':['candidate-']}))
            (root/'e2b-candidate-tt0-receipt.json').write_text(json.dumps({'kind':'tensor-trust',
                'status':'failed','run_name':'candidate-tt0'}))
            with patch('experiments.pilot_tick.ROOT',root),patch('experiments.pilot_tick.Ledger',return_value=ledger), \
                 patch('experiments.pilot_stop.stop',return_value={'stopped':True}) as stop:
                result=tick();self.assertTrue(result['budget_stop_requested']);stop.assert_called_once()
