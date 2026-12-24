"""Causality, accuracy, instrumentation and failure paths on tiny systems."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import linalg, sparse
from scipy.sparse import linalg as spla

from bench_solvers import solve_krylov
from eval.sequence_solvers import METHODS, SequenceSolver


def fake_model(guess):
    return SimpleNamespace(propose=lambda A, b: (guess, 0.01, 0.02))


class SequenceSolverTests(unittest.TestCase):
    def test_all_solvers_match_true_residual_and_serialize(self):
        for spd, data in [(True, [[4., 1.], [1., 2.]]), (False, [[2., 1.], [-1., 3.]])]:
            A = sparse.csr_matrix(data)
            for method in METHODS:
                with self.subTest(method=method, spd=spd):
                    solver = SequenceSolver(A, spd, method, model=fake_model(np.ones(2)))
                    for x in (np.ones(2), np.array([2., -1.]), np.zeros(2)):
                        b = A @ x
                        row = solver.solve(b)
                        result = row.pop("solution")
                        json.dumps(row, allow_nan=False)
                        self.assertTrue(row["converged"], row)
                        self.assertEqual(row["exit_code"], 0)
                        norm = np.linalg.norm(b)
                        actual = np.linalg.norm(A @ result - b) / (norm if norm else 1.)
                        self.assertAlmostEqual(row["residual"], actual)
                        self.assertLessEqual(actual, 1e-8 if norm else 0.)
                        self.assertGreaterEqual(row["proposal_ms"], 0.)
                        self.assertGreaterEqual(row["solver_ms"], 0.)
                        if method == "ilu" or (not spd and method not in ("adaptive", "lu")):
                            self.assertEqual(row["solver"], "gmres")

    def test_cache_and_direct_history_only(self):
        A = sparse.diags([2., 3., 4.])
        with patch("eval.sequence_solvers.spla.splu", wraps=spla.splu) as lu, \
                patch("eval.sequence_solvers.linalg.svd", wraps=linalg.svd) as svd:
            solver = SequenceSolver(A, True, "adaptive", history=2)
            b = np.array([1., 2., 3.])
            first = solver.solve(b)
            self.assertFalse(first["attempted"])
            self.assertTrue(first["fallback"])
            # Mutating objects retained by the caller cannot change cached data.
            b.fill(-100.)
            first["solution"].fill(-500.)
            for c in [2., -1., .5]:
                row = solver.solve(c * np.array([1., 2., 3.]))
                self.assertEqual(row["history_size"], 1)
                self.assertTrue(row["accepted"])
                self.assertEqual(row["solver"], "reuse")
                self.assertEqual(row["rank"], 1)
                self.assertLessEqual(row["residual"], 1e-8)
            self.assertEqual(svd.call_count, 1)
            self.assertTrue(solver.solve([1., 0., 0.])["fallback"])
            self.assertTrue(solver.solve([0., 1., 0.])["fallback"])
            # Oldest direct column is gone, so e3 cannot be represented.
            self.assertTrue(solver.solve([0., 0., 1.])["fallback"])
            self.assertEqual(lu.call_count, 1)
        independent = SequenceSolver(A, True, "adaptive")
        self.assertEqual(independent.solve([0., 0., 1.])["history_size"], 0)

    def test_rank_deficiency_and_zero_rank(self):
        solver = SequenceSolver(sparse.eye(3), True, "projection")
        solver.solve([0., 0., 0.])
        self.assertEqual(solver.solve([1., 2., 3.])["rank"], 0)
        solver.solve([2., 4., 6.])
        row = solver.solve([-1., -2., -3.])
        self.assertEqual(row["history_size"], 3)
        self.assertEqual(row["rank"], 1)
        self.assertEqual(row["iterations"], 0)
        self.assertTrue(row["converged"])

    def test_skip_exactly_eight_after_eight_actual_misses(self):
        eye = np.eye(17)
        for skip in (True, False):
            solver = SequenceSolver(eye, True, "adaptive", skip=skip)
            rows = [solver.solve(b) for b in eye]
            self.assertEqual([r["attempted"] for r in rows[:9]], [False] + [True] * 8)
            self.assertTrue(all(r["fallback"] for r in rows))
            self.assertEqual([r["skipped"] for r in rows[9:]], [skip] * 8)
            self.assertEqual([r["attempted"] for r in rows[9:]], [not skip] * 8)
            # The skip period still saves successful LU solutions.
            retry = solver.solve(eye[16])
            self.assertTrue(retry["attempted"] and retry["accepted"])

    def test_success_resets_misses(self):
        solver = SequenceSolver(np.eye(10), True, "adaptive")
        for b in np.eye(10)[:8]:
            solver.solve(b)
        self.assertTrue(solver.solve(np.eye(10)[7])["accepted"])
        self.assertTrue(solver.solve(np.eye(10)[8])["attempted"])
        self.assertTrue(solver.solve(np.eye(10)[9])["attempted"])

    def test_ablation_window_sizes_bound_direct_history(self):
        eye = np.eye(18)
        for capacity in [2, 4, 8, 16]:
            for skip in (True, False):
                solver = SequenceSolver(eye, True, "adaptive", history=capacity, skip=skip)
                for index, b in enumerate(eye):
                    row = solver.solve(b)
                    self.assertEqual(row["history_size"], min(index, capacity))
                    self.assertTrue(row["fallback"] and row["converged"])

    def test_nonfinite_or_failed_projection_cannot_be_accepted(self):
        solver = SequenceSolver(sparse.eye(2), True, "adaptive")
        solver.solve([1., 0.])
        for value, flag in [(np.array([np.inf, 0.]), "nonfinite_proposal"),
                            (np.array([0., 0.]), None)]:
            with patch.object(solver._history, "project", return_value=(value, 1)):
                row = solver.solve([1., 0.])
                self.assertTrue(row["fallback"] and row["converged"])
                self.assertFalse(row["accepted"])
                if flag:
                    self.assertTrue(row[flag])
        with patch.object(solver._history, "project", side_effect=np.linalg.LinAlgError):
            row = solver.solve([1., 0.])
            self.assertTrue(row["fallback"] and row["projection_failed"])

    def test_unverified_direct_answer_never_enters_history(self):
        solver = SequenceSolver(sparse.eye(2), True, "adaptive")
        for x in [np.array([1., 0.]), np.full(2, np.nan)]:
            with patch.object(solver, "_lu", SimpleNamespace(solve=lambda b: x)):
                row = solver.solve([0., 1.])
                self.assertFalse(row["converged"])
                row.pop("solution")
                json.dumps(row, allow_nan=False)
        self.assertEqual(solver.solve([0., 1.])["history_size"], 0)

    def test_original_guard_and_nonfinite_fallback(self):
        A = sparse.csr_matrix([[1., 1.], [0., 1.]])
        for guess, accepted in [([-.15, 1.], True), ([-.14, 1.], False), ([np.nan, 0.], False)]:
            solver = SequenceSolver(A, False, "rgs4", model=fake_model(np.array(guess)))
            row = solver.solve([0., 1.])
            self.assertEqual(row["accepted"], accepted)
            self.assertEqual(row["fallback"], not accepted)
            self.assertEqual(row["nonfinite_proposal"], not np.isfinite(guess).all())
            self.assertTrue(row["converged"])
            row.pop("solution")
            json.dumps(row, allow_nan=False)

    def test_previous_and_extrapolated_initial_guesses(self):
        A = np.array([[4., 1.], [1., 2.]])
        x0, x1 = np.array([1., 0.]), np.array([0., 1.])
        for method, expected in [("previous", x1), ("extrapolate", 2*x1-x0)]:
            solver = SequenceSolver(A, True, method)
            with patch("eval.sequence_solvers.solve_krylov", wraps=solve_krylov) as solve:
                solver.solve(A @ x0)
                np.testing.assert_allclose(solve.call_args.kwargs["init"], [1., .5])
                solver.solve(A @ x1)
                np.testing.assert_allclose(solve.call_args.kwargs["init"], x0, atol=1e-12)
                solver.solve(A @ expected)
                np.testing.assert_allclose(solve.call_args.kwargs["init"], expected, atol=1e-12)

    def test_invalid_inputs(self):
        A = sparse.eye(2)
        for method, kwargs in [("unknown", {}), ("adaptive", {"history": 0}), ("rgs4", {}),
                               ("rgs12", {"model": SimpleNamespace(model=SimpleNamespace(horizon=4))})]:
            with self.assertRaises(ValueError):
                SequenceSolver(A, True, method, **kwargs)
        with self.assertRaisesRegex(ValueError, "SPD"):
            SequenceSolver([[1., 1.], [0., 1.]], True, "zero")
        solver = SequenceSolver(A, True, "lu")
        for invalid in [[np.nan, 1.], [1j, 0.], [1.], [[1.], [1.]]]:
            with self.assertRaises(ValueError):
                solver.solve(invalid)


if __name__ == "__main__":
    unittest.main()
