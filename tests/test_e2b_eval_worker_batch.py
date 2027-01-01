"""Focused unittest for experiments/e2b_eval_worker.py --batch-size plumbing.

Verifies that --batch-size is propagated to:
  * experiments.prompt_injection_eval.BATCH_SIZE  (the OPI evaluator)
  * experiments.checkpoint_eval.BATCH_SIZE        (MMLU checkpoint eval)
  * experiments.tensor_trust_eval.BATCH_SIZE      (Tensor Trust evaluator)

All evaluator modules are faked via sys.modules so no provider calls,
network I/O, or model loading occurs.
"""
import sys
import types
import unittest
import experiments
from pathlib import Path
from unittest.mock import MagicMock

from experiments.e2b_eval_worker import main


class _FakeVolume:
    """Stand-in for modal.Volume; commit/reload are no-ops."""
    def commit(self): pass
    def reload(self): pass


def _make_evaluator_stub():
    """Return a MagicMock that behaves like an evaluator module.

    evaluate.local(...) returns a sentinel string so we can confirm
    the call happened with the right arguments.
    """
    stub = MagicMock()
    stub.evaluate.local.return_value = "OK"
    stub.BATCH_SIZE = 8  # default
    stub.volume = None
    return stub


class BatchSizeOPI(unittest.TestCase):
    """--batch-size updates both the OPI evaluator and checkpoint_eval for MMLU."""

    def setUp(self):
        self._opi = _make_evaluator_stub()
        self._ckpt = MagicMock()
        self._ckpt.BATCH_SIZE = 8
        self._patches = [
            unittest.mock.patch.dict(sys.modules, {
                "experiments.prompt_injection_eval": self._opi,
                "experiments.checkpoint_eval": self._ckpt,
            }),
            unittest.mock.patch.object(experiments, "prompt_injection_eval", self._opi, create=True),
            unittest.mock.patch.object(experiments, "checkpoint_eval", self._ckpt, create=True),
        ]

    def _run(self, argv):
        import unittest.mock as um
        with um.patch.object(sys, "argv", ["e2b_eval_worker"] + argv):
            # Provide a temporary root so the root.is_dir() check passes.
            with um.patch("pathlib.Path.is_dir", return_value=True):
                with um.patch.dict("os.environ", {}):
                    for p in self._patches:
                        p.start()
                    try:
                        main()
                    finally:
                        for p in self._patches:
                            p.stop()

    def test_default_batch_size_is_eight(self):
        """Without --batch-size the default 8 is propagated."""
        self._run(["--root", "/fake", "--run-name", "run1", "opi", "--count", "10"])
        self.assertEqual(self._opi.BATCH_SIZE, 8)
        self.assertEqual(self._ckpt.BATCH_SIZE, 8)

    def test_batch_size_two_updates_opi_and_checkpoint(self):
        """--batch-size 2 updates both OPI evaluator and checkpoint_eval."""
        self._run([
            "--root", "/fake", "--run-name", "run2",
            "--batch-size", "2",
            "opi", "--count", "10",
        ])
        self.assertEqual(self._opi.BATCH_SIZE, 2)
        self.assertEqual(self._ckpt.BATCH_SIZE, 2)

    def test_batch_size_four_updates_opi_and_checkpoint(self):
        """--batch-size 4 updates both OPI evaluator and checkpoint_eval."""
        self._run([
            "--root", "/fake", "--run-name", "run3",
            "--batch-size", "4",
            "opi", "--count", "10",
        ])
        self.assertEqual(self._opi.BATCH_SIZE, 4)
        self.assertEqual(self._ckpt.BATCH_SIZE, 4)


class BatchSizeTensorTrust(unittest.TestCase):
    """--batch-size updates the Tensor Trust evaluator."""

    def setUp(self):
        self._tt = _make_evaluator_stub()
        self._tt.BATCH_SIZE = 8
        self._patch = unittest.mock.patch.dict(sys.modules, {
            "experiments.tensor_trust_eval": self._tt,
        })
        self._attribute_patch = unittest.mock.patch.object(experiments, "tensor_trust_eval", self._tt, create=True)

    def _run(self, argv):
        import unittest.mock as um
        with um.patch.object(sys, "argv", ["e2b_eval_worker"] + argv):
            with um.patch("pathlib.Path.is_dir", return_value=True):
                with um.patch.dict("os.environ", {}):
                    self._patch.start()
                    self._attribute_patch.start()
                    try:
                        main()
                    finally:
                        self._attribute_patch.stop()
                        self._patch.stop()

    def test_batch_size_one_updates_tensor_trust(self):
        """--batch-size 1 updates the Tensor Trust evaluator."""
        self._run([
            "--root", "/fake", "--run-name", "tt1",
            "--batch-size", "1",
            "tensor-trust", "--count", "5", "--offset", "0",
        ])
        self.assertEqual(self._tt.BATCH_SIZE, 1)

    def test_batch_size_eight_updates_tensor_trust(self):
        """--batch-size 8 (explicit) updates the Tensor Trust evaluator."""
        self._run([
            "--root", "/fake", "--run-name", "tt2",
            "--batch-size", "8",
            "tensor-trust", "--count", "5", "--offset", "0",
        ])
        self.assertEqual(self._tt.BATCH_SIZE, 8)
