"""Check the corrected operators against exact values and known solutions."""
import unittest

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from datasets import pde_operators as pde
from datasets.synth_convdiff import build_convdiff_2d
from datasets.synth_poisson import build_poisson_2d


def order(errors):
    """Observed convergence order when the spacing halves each time."""
    return np.log2(np.array(errors[:-1]) / np.array(errors[1:]))


class DiffusionTests(unittest.TestCase):
    def test_constant_case_matches_the_existing_laplacian(self):
        difference = pde.diffusion((5, 7)) - build_poisson_2d(5, 7)
        self.assertLess(abs(difference).max(), 1e-10)

    def test_variable_coefficient_is_symmetric_positive_definite(self):
        field = pde.lognormal_field((9, 6), correlation=0.2, log_std=1.5, rng=np.random.default_rng(0))
        A = pde.diffusion((9, 6), field)
        self.assertEqual(abs(A - A.T).max(), 0.0)
        self.assertGreater(np.linalg.eigvalsh(A.toarray())[0], 0)

    def test_flux_form_converges_at_second_order(self):
        k = lambda x, y: 1 + x + 0.5 * np.sin(np.pi * y)
        errors = []
        for n in (7, 15, 31):
            x, y = pde.grid_points((n, n))
            u = np.sin(np.pi * x) * np.sin(2 * np.pi * y)
            ux, uy = np.pi * np.cos(np.pi * x) * np.sin(2 * np.pi * y), 2 * np.pi * np.sin(np.pi * x) * np.cos(2 * np.pi * y)
            f = 5 * np.pi**2 * k(x, y) * u - ux - 0.5 * np.pi * np.cos(np.pi * y) * uy
            solution = spla.spsolve(pde.diffusion((n, n), k).tocsc(), f.ravel())
            errors.append(np.abs(solution - u.ravel()).max())
        self.assertGreater(order(errors).min(), 1.8)

    def test_harmonic_faces_solve_a_jump_exactly(self):
        # In one dimension the flux is constant, so u is piecewise linear and exact.
        k = np.where(np.arange(11) <= 5, 1.0, 100.0)
        A = pde.diffusion((9,), k).toarray()
        resistance = np.r_[0, np.cumsum((1 / k[:-1] + 1 / k[1:]) / 2)]
        u = resistance / resistance[-1]
        np.testing.assert_allclose((A @ u[1:-1])[:-1], 0, atol=1e-8)

    def test_three_dimensions_and_anisotropy(self):
        A = pde.diffusion((3, 4, 5), axis_scale=(1, 0.1, 10))
        self.assertAlmostEqual(A.diagonal()[0], 2 * (16 + 0.1 * 25 + 10 * 36))
        self.assertAlmostEqual(A[0, 1], -10 * 36)
        self.assertAlmostEqual(A[0, 5], -0.1 * 25)
        self.assertAlmostEqual(A[0, 20], -16)

    def test_rejects_invalid_coefficients(self):
        for bad in (-1.0, np.ones((3, 3)), np.zeros((5, 5))):
            with self.assertRaises(ValueError):
                pde.diffusion((3, 3), bad)


class ConvectionTests(unittest.TestCase):
    def test_inflow_boundary_keeps_the_flow_term(self):
        # nu = .02 and v = (1.5, -.75) on a 4 x 4 grid: every diagonal is 4 nu/h^2 + |vx|/h + |vy|/h.
        expected = 4 * 0.02 * 25 + (1.5 + 0.75) * 5
        new = pde.convection_diffusion((4, 4), 0.02, (1.5, -0.75))
        old = build_convdiff_2d(4, 4, nu=0.02, vx=1.5, vy=-0.75)
        np.testing.assert_allclose(new.diagonal(), expected)
        self.assertLess(old.diagonal().min(), expected - 5)  # The defect this module corrects.
        off_diagonal = (new - old) - sparse.diags((new - old).diagonal())
        self.assertLess(abs(off_diagonal).max(), 1e-12)

    def test_convergence_orders(self):
        nu, vx, vy = 0.5, 2.0, -1.0
        for scheme, least in (("upwind", 0.8), ("central", 1.8), ("fitted", 1.8)):
            errors = []
            for n in (15, 31, 63):
                x, y = pde.grid_points((n, n))
                u = np.sin(np.pi * x) * np.sin(np.pi * y)
                f = 2 * nu * np.pi**2 * u + np.pi * (vx * np.cos(np.pi * x) * np.sin(np.pi * y)
                                                     + vy * np.sin(np.pi * x) * np.cos(np.pi * y))
                A = pde.convection_diffusion((n, n), nu, (vx, vy), scheme)
                errors.append(np.abs(spla.spsolve(A.tocsc(), f.ravel()) - u.ravel()).max())
            self.assertGreater(order(errors).min(), least, scheme)

    def test_fitted_scheme_is_exact_in_one_dimension(self):
        for v in (1e-6, 3.0, -40.0):
            A = pde.convection_diffusion((9,), 0.1, (v,), "fitted")
            x = np.arange(1, 10) / 10
            exact = (x - np.expm1(v * x / 0.1) / np.expm1(v / 0.1)) / v if abs(v) > 1e-3 else x * (1 - x) / 0.2
            np.testing.assert_allclose(spla.spsolve(A.tocsc(), np.ones(9)), exact, rtol=1e-5)

    def test_reversing_the_flow_transposes_the_matrix(self):
        forward = pde.convection_diffusion((5, 6), 0.05, (1.0, 0.3), "fitted")
        backward = pde.convection_diffusion((5, 6), 0.05, (-1.0, -0.3), "fitted")
        self.assertLess(abs(forward - backward.T).max(), 1e-12)
        self.assertGreater(abs(forward - forward.T).max(), 1.0)

    def test_variable_flow_and_zero_flow(self):
        swirl = lambda x, y: (y - 0.5, 0.5 - x)
        A = pde.convection_diffusion((9, 9), 0.01, swirl)
        off_diagonal = A - sparse.diags(A.diagonal())
        self.assertLessEqual(off_diagonal.max(), 0)
        self.assertGreaterEqual(np.asarray(A.sum(axis=1)).min(), -1e-9)
        still = pde.convection_diffusion((4, 3), 2.0, (0.0, 0.0), "fitted")
        self.assertLess(abs(still - 2 * pde.diffusion((4, 3))).max(), 1e-10)


class ElasticityTests(unittest.TestCase):
    def test_free_body_has_exactly_the_rigid_motions(self):
        A = pde.elasticity((3, 4), clamped=False).toarray()
        x, y = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 6), indexing="ij")
        one, zero = np.ones(30), np.zeros(30)
        for u, v in ((one, zero), (zero, one), (-y.ravel(), x.ravel())):
            np.testing.assert_allclose(A @ np.stack([u, v], axis=1).ravel(), 0, atol=1e-12)
        self.assertEqual(int((np.linalg.eigvalsh(A) < 1e-10).sum()), 3)

    def test_uniform_stretch_has_the_exact_energy(self):
        # Strain (1, 0, 0) on the unit square stores 1/(1 - nu^2) of twice the energy.
        A = pde.elasticity((3, 4), 0.25, clamped=False)
        x = np.repeat(np.linspace(0, 1, 5), 6)
        u = np.stack([x, 0 * x], axis=1).ravel()
        self.assertAlmostEqual(u @ (A @ u), 1 / (1 - 0.25**2))

    def test_clamped_matrix_is_symmetric_positive_definite(self):
        A = pde.elasticity((6, 5))
        self.assertEqual(A.shape, (60, 60))
        self.assertEqual(abs(A - A.T).max(), 0.0)
        self.assertGreater(np.linalg.eigvalsh(A.toarray())[0], 0)


class FieldTests(unittest.TestCase):
    def test_lognormal_field_has_the_requested_spread_and_smoothness(self):
        rng = np.random.default_rng(3)
        logs = np.stack([np.log(pde.lognormal_field((14, 14), correlation=0.2, log_std=2.0, rng=rng)) for _ in range(300)])
        self.assertAlmostEqual(logs.std(), 2.0, delta=0.2)
        # Correlation at a distance of 0.2 is exp(-1/2).
        lag = np.mean(logs[:, 0, :13] * logs[:, 3, :13]) / logs.var()
        self.assertAlmostEqual(lag, np.exp(-0.5), delta=0.08)


if __name__ == "__main__":
    unittest.main()
