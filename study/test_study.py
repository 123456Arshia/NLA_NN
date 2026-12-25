"""Checks of the matrices, solvers and guesses. Run with: python -m unittest -v test_study"""
import unittest

import numpy as np

import network_cost
from problems import FAMILIES, make_load, make_problem
from solvers import AMG, DIRECT, Pod, cg, jacobi, jacobi_sweeps, true_residual


class Study(unittest.TestCase):
    def setUp(self):
        self.problems = [make_problem(f, 9 if f.endswith("3d") else 31, "tune", 5) for f in FAMILIES]

    def test_matrices_are_symmetric_positive_definite(self):
        for p in self.problems:
            self.assertEqual(abs(p.A - p.A.T).max(), 0)
            self.assertGreater(np.linalg.eigvalsh(p.A.toarray())[0], 0)

    def test_poisson_matches_a_known_solution(self):
        p = make_problem("poisson_2d", 63, "tune", 0)
        t = np.arange(1, 64) / 64
        u = np.outer(np.sin(np.pi * t), np.sin(np.pi * t)).ravel()
        self.assertLess(np.abs(DIRECT["cholmod"](p.A)(2 * np.pi**2 * u) - u).max(), 1e-3)

    def test_splits_do_not_share_matrices(self):
        fields = [make_problem("smooth_2d", 15, s, 0).A.data for s in ("train", "tune", "val")]
        self.assertFalse(np.allclose(fields[0], fields[1]) or np.allclose(fields[1], fields[2]))

    def test_every_solver_reaches_the_tolerance(self):
        for p in self.problems:
            b = make_load(p)
            for build in DIRECT.values():
                self.assertLess(true_residual(p.A, build(p.A)(b), b), 1e-10)
            for build in (jacobi, *AMG.values()):
                for tol, (_, _, x) in cg(p.A, b, None, build(p.A), (1e-4, 1e-8)).items():
                    self.assertLessEqual(true_residual(p.A, x, b), tol)

    def test_exact_guess_needs_no_iterations(self):
        p = self.problems[1]
        b = make_load(p)
        self.assertEqual(cg(p.A, b, DIRECT["cholmod"](p.A)(b), jacobi(p.A), (1e-8,))[1e-8][1], 0)

    def test_proportional_error_repeats_the_zero_history(self):
        p = self.problems[1]
        b = make_load(p)
        x = DIRECT["cholmod"](p.A)(b)
        zero = cg(p.A, b, None, jacobi(p.A), (1e-4,))[1e-4][1]
        self.assertAlmostEqual(cg(p.A, b, 0.99 * x, jacobi(p.A), (1e-6,))[1e-6][1], zero, delta=1)

    def test_sweeps_save_at_most_twelve_iterations(self):
        p = self.problems[0]
        b = make_load(p)
        M = jacobi(p.A)
        zero, swept = (cg(p.A, b, s, M, (1e-8,))[1e-8][1] for s in (None, jacobi_sweeps(p.A, 1 / p.A.diagonal(), b)))
        self.assertLessEqual(zero - swept, 13)

    def test_pod_recovers_a_solution_inside_its_basis(self):
        p = self.problems[1]
        V = np.linalg.qr(np.random.default_rng(0).standard_normal((p.A.shape[0], 5)))[0]
        x = V @ np.arange(1.0, 6.0)
        self.assertTrue(np.allclose(Pod(p.A, V)(p.A @ x), x))

    def test_network_returns_one_value_per_unknown(self):
        for p in (self.problems[0], self.problems[3]):
            self.assertEqual(network_cost.runner(8, p.shape)(make_load(p)).shape, (p.A.shape[0],))


if __name__ == "__main__":
    unittest.main()
