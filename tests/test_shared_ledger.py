import tempfile
import unittest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from experiments.shared_ledger import Ledger

class SharedLedgerTests(unittest.TestCase):
    def test_stage_reservation_is_atomic_and_claimed_operations_are_not_reused(self):
        with tempfile.TemporaryDirectory() as d:
            l=Ledger(Path(d)/'ledger.json');l.create(total_usd=1,e2b_limit_usd=1,modal_limit_usd=0,credit_usd_assumption=1)
            with self.assertRaises(ValueError):l.reserve_batch([('guard','e2b',.3),('worker','e2b',.8)])
            self.assertEqual(l.view()['reserved_or_unmeasured']['e2b'],0)
            l.reserve_batch([('guard','e2b',.3),('worker','e2b',.6)])
            l.claim('worker','e2b',.6)
            self.assertIn('worker',l.view()['claimed_operations'])
            with self.assertRaises(ValueError):l.claim('worker','e2b',.6)
            with self.assertRaises(ValueError):l.release_reserved('worker')
            l.release_reserved('guard');self.assertAlmostEqual(l.view()['reserved_or_unmeasured']['e2b'],.6)
            l.unmeasured('worker')
            with self.assertRaises(ValueError):l.reserve('again','e2b',.1)

    def test_concurrent_claim_only_one_owner(self):
        with tempfile.TemporaryDirectory() as d:
            l=Ledger(Path(d)/'ledger.json');l.create(total_usd=1,e2b_limit_usd=1,modal_limit_usd=0,credit_usd_assumption=1)
            l.reserve('worker','e2b',.2)
            def claim(_):
                try:l.claim('worker','e2b',.2);return True
                except ValueError:return False
            with ThreadPoolExecutor(max_workers=2) as pool:self.assertEqual(sum(pool.map(claim,range(2))),1)

    def test_overage_prevents_claim_of_existing_reservation(self):
        with tempfile.TemporaryDirectory() as d:
            l=Ledger(Path(d)/'ledger.json');l.create(total_usd=1,e2b_limit_usd=1,modal_limit_usd=0,credit_usd_assumption=1)
            l.reserve_batch([('a','e2b',.4),('b','e2b',.4)]);l.claim('a','e2b',.4);l.settle('a',.8)
            with self.assertRaises(ValueError):l.claim('b','e2b',.4)
    def test_idle_stage_check_and_reservation_are_atomic(self):
        with tempfile.TemporaryDirectory() as d:
            l=Ledger(Path(d)/'ledger.json');l.create(total_usd=2,e2b_limit_usd=2,modal_limit_usd=0,credit_usd_assumption=1)
            l.reserve('previous','e2b',.1)
            with self.assertRaisesRegex(ValueError,'Outstanding'):l.reserve_batch([('guard','e2b',.1),('job','e2b',.1)],require_idle=True)
            self.assertEqual(l.view()['reserved_or_unmeasured']['e2b'],.1)
    def test_pending_estimates_and_balance_do_not_double_count(self):
        with tempfile.TemporaryDirectory() as d:
            l=Ledger(Path(d)/'ledger.json');l.create(total_usd=10,e2b_limit_usd=2,modal_limit_usd=1,credit_usd_assumption=.5)
            l.observe_balance(100);l.reserve('inference','adaption',1);l.settle('inference',.5);l.observe_balance(99.5)
            self.assertEqual(l.view()['adaption_accounted_credits'],.5)
            l.reserve('train','adaption',1);l.unmeasured('train')
            self.assertEqual(l.view()['adaption_accounted_credits'],1.5)
            with self.assertRaises(ValueError):l.reserve('train','adaption',1)
            with self.assertRaisesRegex(ValueError,'Unmeasured'):l.reserve('next','e2b',.1)
            l.settle('train',.25)
            l.reserve('next','e2b',.1)
    def test_concurrent_reservations_cannot_overspend(self):
        with tempfile.TemporaryDirectory() as d:
            l=Ledger(Path(d)/'ledger.json');l.create(total_usd=1,e2b_limit_usd=1,modal_limit_usd=0,credit_usd_assumption=1)
            def reserve(i):
                try:l.reserve(str(i),'e2b',.6);return True
                except ValueError:return False
            with ThreadPoolExecutor(max_workers=2) as pool: result=list(pool.map(reserve,range(2)))
            self.assertEqual(sum(result),1)
    def test_settled_overage_blocks_following_work(self):
        with tempfile.TemporaryDirectory() as d:
            l=Ledger(Path(d)/'ledger.json');l.create(total_usd=1,e2b_limit_usd=2,modal_limit_usd=0,credit_usd_assumption=1)
            l.reserve('first','e2b',.5);l.settle('first',1.1)
            with self.assertRaises(ValueError):l.reserve('next','e2b',.01)

    def test_balance_first_observed_after_prior_model_spend(self):
        with tempfile.TemporaryDirectory() as d:
            l=Ledger(Path(d)/'ledger.json');l.create(total_usd=10,e2b_limit_usd=0,modal_limit_usd=0,credit_usd_assumption=1)
            l.reserve('model','adaption',1);l.settle('model',1)
            l.observe_balance(100);l.observe_balance(98)
            self.assertEqual(l.view()['adaption_accounted_credits'],3)
