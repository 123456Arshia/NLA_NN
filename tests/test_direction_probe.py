import json
import math
import unittest

import numpy as np
from scipy import sparse

from eval.direction_probe import example, probe


class DirectionProbeTests(unittest.TestCase):
    def setUp(self):
        self.A = sparse.csr_matrix([[2., 2.], [0., 1.]])
        self.b = np.array([0., 1.])
        self.truth = np.array([-1., 1.])
        self.candidate = np.array([-0.5, 0.5])

    def test_smaller_residual_can_take_more_iterations(self):
        rows = example()
        json.dumps(rows, allow_nan=False)
        by_method = {row["method"]: row for row in rows}
        self.assertEqual(len(by_method), 4)
        self.assertTrue(all(row["converged"] and row["residual"] <= 1e-8 for row in rows))
        self.assertTrue(all(row["relative_forward_error"] < 1e-12 for row in rows))
        baseline, neural = by_method["jacobi_warm"], by_method["rgs_raw"]
        self.assertEqual((baseline["initial_residual"], neural["initial_residual"]), (1., .5))
        self.assertEqual((baseline["iterations"], neural["iterations"]), (1, 2))
        self.assertEqual(neural["residual_cosine"], 0.)
        self.assertEqual(by_method["oracle_matched"]["iterations"], 1)

    def test_raw_norm_matching_does_not_force_preconditioned_norm_matching(self):
        rows = probe(self.A, self.b, self.truth, self.b, self.candidate, restarts=(1, 2))
        self.assertEqual([row["restart"] for row in rows], [1] * 4 + [2] * 4)
        for restart in (1, 2):
            by_method = {row["method"]: row for row in rows if row["restart"] == restart}
            neural, oracle = by_method["rgs_raw"], by_method["oracle_matched"]
            self.assertAlmostEqual(oracle["residual_cosine"], 1.)
            self.assertAlmostEqual(oracle["initial_residual"], neural["initial_residual"])
            self.assertAlmostEqual(oracle["preconditioned_initial_residual"], .25)
            self.assertAlmostEqual(neural["preconditioned_initial_residual"], .5)
            # alpha = 1/5 minimizes ||[-2 alpha, 1 - alpha]||.
            self.assertAlmostEqual(by_method["jacobi_minres"]["initial_residual"], math.sqrt(.8))

    def test_budget_failures_are_retained(self):
        rows = probe(self.A, self.b, self.truth, self.b, self.candidate, restarts=(2,), maxiter=1)
        raw = next(row for row in rows if row["method"] == "rgs_raw")
        self.assertFalse(raw["converged"])
        self.assertEqual(raw["iterations"], 1)
        self.assertEqual(raw["exit_code"], 1)
        self.assertGreater(raw["residual"], 1e-8)

    def test_exact_proposal_has_no_direction(self):
        rows = probe(self.A, self.b, self.truth, self.b, self.truth, restarts=(2,))
        for row in rows:
            if row["method"] in ("rgs_raw", "oracle_matched"):
                self.assertIsNone(row["residual_cosine"])
                self.assertEqual(row["iterations"], 0)
                self.assertTrue(row["converged"])

    def test_invalid_controls_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "no direction"):
            probe(sparse.eye(2), self.b, self.b, self.b, self.candidate)
        with self.assertRaisesRegex(ValueError, "manufactured"):
            probe(self.A, self.b, self.candidate, self.b, self.candidate)
        with self.assertRaisesRegex(ValueError, "Jacobi warm start"):
            probe(self.A, self.b, self.truth, self.candidate, self.candidate)
        with self.assertRaisesRegex(ValueError, "restart"):
            probe(self.A, self.b, self.truth, self.b, self.candidate, restarts=())


if __name__ == "__main__":
    unittest.main()
