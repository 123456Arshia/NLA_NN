"""Check the start diagnostics against cases with known answers."""
import unittest

import numpy as np
from scipy import sparse

from eval import start_structure as ss


class StartStructureTests(unittest.TestCase):
    def test_neighbourhoods_count_grid_hops(self):
        reach = ss.hop_neighbourhoods(ss.poisson_matrix(7), 2)
        self.assertEqual(reach[24].nnz, 13)  # Centre of the grid: 1 + 4 + 8.
        self.assertEqual(ss.hop_neighbourhoods(ss.poisson_matrix(7), 0).nnz, 49)

    def test_global_view_recovers_the_solution(self):
        A = ss.poisson_matrix(5)
        x = np.random.default_rng(0).standard_normal(25)
        np.testing.assert_allclose(ss.best_local_map(A, np.eye(25), 8) @ (A @ x), x, atol=1e-8)

    def test_local_map_is_optimal_and_ignores_distant_entries(self):
        A = ss.poisson_matrix(5)
        dense = A.toarray()
        W = ss.best_local_map(A, np.eye(25), 1)
        reach = ss.hop_neighbourhoods(A, 1)
        self.assertEqual(abs(W).multiply(reach == 0).nnz, 0)
        # Mean squared error is quadratic in W, so its gradient vanishes on allowed entries.
        gradient = (W.toarray() @ dense - np.eye(25)) @ dense.T
        self.assertLess(np.abs(gradient[reach.toarray() != 0]).max(), 1e-10)

    def test_mode_removal_splits_the_error(self):
        A = ss.poisson_matrix(6) + sparse.diags(np.linspace(0, 5, 36))
        error = np.random.default_rng(1).standard_normal(36)
        slow_removed = ss.remove_error_modes(A, error, smallest=10)
        fast_removed = ss.remove_error_modes(A, error, largest=26)
        np.testing.assert_allclose(slow_removed + fast_removed, error, atol=1e-12)
        np.testing.assert_allclose(ss.remove_error_modes(A, error), error, atol=1e-12)
        with self.assertRaises(ValueError):
            ss.remove_error_modes(A, error, smallest=20, largest=20)

    def test_removing_slow_error_beats_a_smaller_residual(self):
        median = ss.study(16, 2, [2])["median"]
        self.assertLess(median["fast half removed"]["residual"], 0.5 * median["slow half removed"]["residual"])
        self.assertLess(median["slow half removed"]["iterations"], 0.5 * median["fast half removed"]["iterations"])


if __name__ == "__main__":
    unittest.main()
