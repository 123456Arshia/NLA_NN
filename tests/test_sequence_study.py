import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eval.sequence_cases import CHECK, DEV, SEEDS, TEST, WORKLOADS, csr_hash, load_case, manufacture
from eval.sequence_study import ABLATIONS, check_block, collect, measure, plan, settings


class SequenceStudyTests(unittest.TestCase):
    def setUp(self):
        self.case = load_case(CHECK[0])

    def test_locked_population(self):
        self.assertEqual((len(TEST), len(SEEDS), len(WORKLOADS)), (12, 3, 4))
        self.assertFalse(set(CHECK + DEV) & set(TEST))
        cfg = plan("sequence_test")
        self.assertEqual(cfg["steps"] * len(TEST) * len(SEEDS) * len(WORKLOADS), 4608)
        self.assertEqual((cfg["repeats"], len(cfg["methods"]), len(ABLATIONS)), (3, 11, 9))

    def test_no_future_or_mutable_input(self):
        for kind in WORKLOADS:
            pairs = list(manufacture(self.case, kind, 7, 32))
            prefix = list(manufacture(self.case, kind, 7, 4))
            self.assertTrue(all(np.array_equal(b, other[1]) for (_, b), other in zip(prefix, pairs)))
            self.assertTrue(all(not b.flags.writeable for _, b in pairs))
            self.assertTrue(all(np.array_equal(self.case.A @ x, b) for x, b in pairs))
            x = np.column_stack([x for x, _ in pairs])
            if kind == "low_rank":
                self.assertEqual(np.linalg.matrix_rank(x, tol=1e-10), 4)
            if kind == "abrupt":
                self.assertGreater(np.linalg.norm(x[:, 8]-x[:, 7]), np.linalg.norm(x[:,7]-x[:,6]))
            self.assertFalse(np.array_equal(prefix[0][0], next(manufacture(self.case, kind, 8, 1))[0]))

    def test_setup_and_grid(self):
        cfg = dict(plan("sequence_check"), methods=["lu", "adaptive"], repeats=2, steps=8)
        rows = collect(self.case, cfg, "low_rank", 7, {}, 0)
        check_block(rows, cfg, self.case.name, "low_rank", 7)
        self.assertEqual(len(rows), 32)
        self.assertEqual([r["step"] for r in rows if r["setup_ms"]], [0]*4)
        self.assertEqual([r["method"] for r in rows if r["step"] == r["position"] == 0], ["lu","adaptive"])
        self.assertTrue(all(r["history_size"] == 0 for r in rows if r["step"] == 0))
        self.assertTrue(all(r["converged"] for r in rows))
        self.assertEqual(sum(r["accepted"] for r in rows), 8)
        for bad in (rows[:-1], rows[:-1]+rows[:1], [dict(rows[0], residual=.1)]+rows[1:]):
            with self.assertRaises(ValueError):
                check_block(bad, cfg, self.case.name, "low_rank", 7)

    def test_solver_vs_resource(self):
        pairs = list(manufacture(self.case, "smooth", 7, 2))
        for exc, status in [(MemoryError("OOM"), "resource_error"), (RuntimeError("singular"), "solver_error")]:
            with patch("eval.sequence_study.build", side_effect=exc):
                rows = list(measure(self.case, "lu", {}, pairs, 0, 0))
                self.assertEqual([r["status"] for r in rows], [status, status])
                self.assertFalse(any(r["converged"] for r in rows))

    def test_csr_digest_and_bad_checkpoint(self):
        A = self.case.A
        self.assertEqual(csr_hash(A), csr_hash(A.tocsc()))
        self.assertNotEqual(csr_hash(A), csr_hash(2*A))
        with tempfile.TemporaryDirectory() as folder:
            invalid = Path(folder) / "bad.pt"
            invalid.write_bytes(b"damaged")
            with patch("eval.sequence_study.MODEL", invalid), self.assertRaisesRegex(ValueError, "checkpoint"):
                settings("sequence_check", "cpu", "0"*64)
