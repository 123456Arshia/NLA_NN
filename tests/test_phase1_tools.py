"""Check the Phase 1 diagnostics on small cases with known answers."""
import math
import unittest
from functools import partial

import numpy as np
import torch
from scipy import sparse

from bench_solvers import jacobi_inverse
from data.graph_loader import EQUILIBRATED, decode_solution, encode_system, sparse_matvec
from datasets import pde_operators as pde
from eval import break_even, error_analysis, error_study, local_limits
from eval.start_structure import poisson_matrix
from models.rgs import RecurrentGraphSolver


def sweeps(A, b, count):
    inverse, x = jacobi_inverse(A), np.zeros(b.size)
    for _ in range(count):
        x = x + inverse * (b - A @ x)
    return x


class SweepLimitTests(unittest.TestCase):
    def test_k_sweeps_never_beat_k_more_iterations_in_the_energy_norm(self):
        A = pde.diffusion((9, 8), axis_scale=(1, 0.2))
        x = np.random.default_rng(0).standard_normal(72)
        b, inverse = A @ x, jacobi_inverse(A)
        energy = lambda y: math.sqrt((x - y) @ (A @ (x - y)))
        run = lambda start, m: error_study.pcg(A, b, start, lambda r: inverse * r, maxiter=m)[0]
        for k in (1, 3, 6):
            start = sweeps(A, b, k)
            for m in (0, 1, 5, 12):
                self.assertGreaterEqual(energy(run(start, m)), energy(run(np.zeros(72), m + k)) * (1 - 1e-10))


class PropagationTests(unittest.TestCase):
    def test_reach_is_exact_for_a_path(self):
        # A unit load at one end of a path. The far end is 9 edges away and matters.
        A = sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(10, 10), format="csr")
        b = np.eye(10)[0]
        self.assertEqual(local_limits.hop_distance(A, np.array([0])).tolist(), list(range(10)))
        self.assertEqual(local_limits.required_reach(A, b, 1e-8), 9)
        # CG then needs all ten iterations from zero, so the limit is attained.
        history = local_limits.cg_history(A, b, np.zeros(10), jacobi_inverse(A), tol=1e-8, maxiter=50)
        self.assertEqual(len(history) - 1, local_limits.fewest_iterations(9, -1))

    def test_smallest_residual_matches_dense_least_squares(self):
        A = poisson_matrix(6)
        b = local_limits.worst_case_loads(6)["edge"]
        support = local_limits.hop_distance(A, np.flatnonzero(b)) <= 2
        columns = A.toarray()[:, support]
        expected = np.linalg.norm(b - columns @ np.linalg.lstsq(columns, b, rcond=None)[0]) / np.linalg.norm(b)
        self.assertAlmostEqual(local_limits.smallest_residual(A, b, support), expected, places=12)

    def test_no_local_start_beats_the_limit_even_with_the_solution(self):
        # Give the start everything a k-hop view could hold: the true x near the load,
        # and the entries that minimise the residual there.
        A = poisson_matrix(16)
        inverse = jacobi_inverse(A)
        for b in local_limits.worst_case_loads(16).values():
            reach = local_limits.required_reach(A, b, 1e-6)
            distance = local_limits.hop_distance(A, np.flatnonzero(b))
            x = np.linalg.solve(A.toarray(), b)
            for k in (0, 3, 7):
                near = distance <= k
                fitted = np.zeros(b.size)
                fitted[near] = np.linalg.lstsq(A.toarray()[:, near], b, rcond=None)[0]
                for start in (np.where(near, x, 0.0), fitted):
                    used = len(local_limits.cg_history(A, b, start, inverse, tol=1e-6, maxiter=500)) - 1
                    self.assertGreaterEqual(used, local_limits.fewest_iterations(reach, k))

    def test_network_sees_two_hops_per_step_less_one(self):
        A = poisson_matrix(15)
        centre = 7 * 15 + 7
        distance = local_limits.hop_distance(A, np.array([centre]))
        b = np.random.default_rng(0).standard_normal(225)
        flipped = b.copy()
        flipped[centre] *= -1  # The norm stays the same, so only local information changes.
        for steps in (1, 2, 3):
            torch.manual_seed(0)
            network = RecurrentGraphSolver(5, 3, 16, horizon=steps).double().eval()

            def run(rhs):
                graph, operator = encode_system(A, rhs, EQUILIBRATED)
                with torch.no_grad():
                    return decode_solution(graph, network(graph, None, graph.b, Aop=partial(sparse_matvec, operator)))

            changed = (run(b) != run(flipped)).numpy()
            self.assertEqual(distance[changed].max(), 2 * steps - 1)

    def test_disconnected_unknowns_are_rejected(self):
        with self.assertRaises(ValueError):
            local_limits.required_reach(sparse.identity(3, format="csr"), np.eye(3)[0], 1e-8)


class LocalFilterTests(unittest.TestCase):
    def test_filter_is_local_and_improves_with_reach(self):
        from scipy.fft import dstn
        side, variance = 12, np.ones((12, 12))
        transform = lambda v: dstn(v, type=1, norm="ortho")
        load = np.zeros((side, side))
        load[5, 5] = 1.0
        response = local_limits.filter_response(side, 3, variance, 1)
        guess = transform(response * transform(load))
        row, col = np.indices((side, side))
        self.assertLess(np.abs(guess[abs(row - 5) + abs(col - 5) > 3]).max(), 1e-12)
        self.assertGreater(np.abs(guess[abs(row - 5) + abs(col - 5) == 3]).min(), 1e-6)
        angle = np.pi * np.arange(1, side + 1) / (side + 1)
        symbol = 4 - 2 * np.cos(angle)[:, None] - 2 * np.cos(angle)[None, :]
        errors = [np.sum((1 / symbol - local_limits.filter_response(side, k, variance, 1)) ** 2 * symbol**2) for k in (1, 3, 5)]
        self.assertTrue(errors[0] > errors[1] > errors[2])


class SpectrumTests(unittest.TestCase):
    def setUp(self):
        self.A = pde.diffusion((8, 7), axis_scale=(1, 0.3))
        self.apply = error_study.preconditioner(self.A, "sgs")
        self.spectrum = error_study.Spectrum(self.A, self.apply)

    def test_modes_diagonalise_the_preconditioned_operator(self):
        c = np.zeros(56)
        c[3] = 1.0
        mode = self.spectrum.vectors(c)
        np.testing.assert_allclose(self.apply(self.A @ mode), self.spectrum.values[3] * mode, atol=1e-10)
        self.assertAlmostEqual(mode @ (self.A @ mode), 1.0)
        error = np.random.default_rng(0).standard_normal(56)
        np.testing.assert_allclose(self.spectrum.vectors(self.spectrum.coefficients(error)), error, atol=1e-10)

    def test_measures_are_relative_to_a_zero_start(self):
        x = np.random.default_rng(1).standard_normal(56)
        measure = error_study.Measurer(self.A, self.apply, self.spectrum, 1e-8)
        half = measure(0.5 * x, x, self.A @ x)
        for name in ("residual", "preconditioned_residual", "energy", "error", "slow", "coarse"):
            self.assertAlmostEqual(half[name], 0.5, msg=name)
        self.assertTrue(all(value == 0 for value in measure(x, x, self.A @ x).values()))

    def test_preconditioners_are_symmetric_positive_definite(self):
        for name in ("none", "jacobi", "sgs"):
            M = error_study.preconditioner(self.A, name)(np.eye(56))
            np.testing.assert_allclose(M, M.T, atol=1e-12)
            self.assertGreater(np.linalg.eigvalsh(M)[0], 0)

    def test_crossing_interpolates_the_residual(self):
        history = np.array([1.0, 1e-2, 1e-6])
        self.assertEqual(error_study.crossing(history, 1e-2), 1.0)
        self.assertAlmostEqual(error_study.crossing(history, 1e-4), 1.5)
        self.assertEqual(error_study.crossing(history, 2.0), 0.0)
        self.assertTrue(math.isnan(error_study.crossing(history, 1e-9)))


class AnalysisTests(unittest.TestCase):
    @staticmethod
    def row(saved, residual, slow, start="a"):
        return {"system": "s", "preconditioner": "none", "load": "rough", "seed": "0", "start": start, "group": "natural",
                "iterations_1e-08": str(100 * (1 - saved)), "zero_1e-08": "100", "preconditioned_residual": str(residual),
                "slow": str(slow), "paired": max(residual, slow)}

    def test_digits_rule_and_ranking(self):
        rows = [self.row(0.5, 1e-4, 1e-4), self.row(0.25, 1e-6, 1e-2), self.row(-0.1, 1e-8, 10.0)]
        self.assertAlmostEqual(error_analysis.digits_rule(rows[0], "paired"), 0.5)
        self.assertAlmostEqual(error_analysis.digits_rule(rows[1], "paired"), 0.25)
        self.assertAlmostEqual(error_analysis.digits_rule(rows[2], "paired"), -0.125)
        self.assertAlmostEqual(error_analysis.rank_agreement(rows, "paired")["s"], 1.0)
        self.assertAlmostEqual(error_analysis.rank_agreement(rows, "preconditioned_residual")["s"], -1.0)

    def test_interval_resamples_operators(self):
        low, high = error_analysis.bootstrap_interval([0.0, 1.0])
        self.assertEqual((low, high), (0.0, 1.0))
        self.assertEqual(error_analysis.bootstrap_interval([0.2, 0.2]), [0.2, 0.2])


class BreakEvenTests(unittest.TestCase):
    def test_rule_is_exact_at_parity(self):
        self.assertAlmostEqual(break_even.time_ratio(2.0, 0.5, 0.25, 100, 0.1), 1.0)
        self.assertLess(break_even.time_ratio(1.9, 0.5, 0.25, 100, 0.1), 1.0)

    def test_savings(self):
        self.assertAlmostEqual(break_even.digits_saving(1e-2, 1e-8), 0.25)
        self.assertAlmostEqual(break_even.digits_saving(100.0, 1e-8), -0.25)
        self.assertEqual(break_even.digits_saving(1e-12, 1e-8), 1.0)
        self.assertAlmostEqual(break_even.hop_saving(7, 160), 0.05)

    def test_fits_recover_known_costs(self):
        sizes = [100, 400, 900]
        law = break_even.PowerLaw.fit(sizes, [3 * n**0.5 for n in sizes])
        self.assertAlmostEqual(law(2500), 150.0)
        cost = break_even.LinearCost.fit(sizes, [5 + 0.01 * n for n in sizes])
        self.assertAlmostEqual(cost(2500), 30.0)

    def test_repayment(self):
        self.assertEqual(break_even.repeated_solves_to_repay(100.0, 0.5), 200.0)
        self.assertEqual(break_even.repeated_solves_to_repay(100.0, -0.1), math.inf)


if __name__ == "__main__":
    unittest.main()
