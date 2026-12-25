import unittest

import numpy as np
import torch

from heat.equations import CHANGING, FAMILIES, Equation
from heat.model import WarmStart, apply_matrix, combine, energy_error
from heat.train import INPUTS, flip

N = 32


def tensors(system):
    A = system.matrix()
    residual = (system.b.ravel() - A @ system.previous.ravel()).reshape(system.b.shape)
    arrays = dict(diag=system.diag, right=system.right, down=system.down, residual=residual, change=system.x - system.previous)
    return {k: torch.from_numpy(v)[None, None] for k, v in arrays.items()}


class Equations(unittest.TestCase):
    def test_every_family_is_symmetric_positive_definite_and_solved(self):
        for number, family in enumerate(FAMILIES):
            for system in Equation("tune", number, N).solve(2):
                A = system.matrix()
                self.assertEqual(abs(A - A.T).max(), 0, family)
                self.assertGreater(np.linalg.eigvalsh(A.toarray())[0], 0, family)
                self.assertLess(np.linalg.norm(system.b.ravel() - A @ system.x.ravel()), 1e-9 * np.linalg.norm(system.b), family)

    def test_same_number_gives_same_equation(self):
        a, b, other = (Equation(s, 7, N).solve(1)[0].b for s in ("tune", "tune", "val"))
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, other))

    def test_matrix_changes_only_where_stated(self):
        for number, family in enumerate(FAMILIES):
            first, second = Equation("tune", number + 20, N).solve(2)
            self.assertEqual(not np.array_equal(first.diag, second.diag), family in CHANGING, family)

    def test_insulated_square_keeps_its_heat(self):
        equation = Equation("tune", 1, N)
        equation.sides, equation.source_kind = [("insulated", 0.0, 1.0)] * 4, "none"
        self.assertAlmostEqual(equation.solve(3)[-1].x.sum(), equation.start.sum(), places=8)


class Network(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.net = WarmStart(8, 3).double()
        self.data = tensors(Equation("tune", 11, N).solve(2)[1])

    def correction(self, **changes):
        batch = self.data | changes
        with torch.no_grad():
            return self.net(*(batch[k] for k in INPUTS))[0]

    def assertClose(self, a, b, tolerance=1e-8):
        self.assertLess(float((a - b).norm()), tolerance * float(b.norm()))

    def test_product_matches_sparse_matrix(self):
        system = Equation("tune", 6, N).solve(1)[0]
        d = tensors(system)
        v = np.random.default_rng(0).standard_normal((N, N))
        got = apply_matrix(d["diag"], d["right"], d["down"], torch.from_numpy(v)[None, None]).numpy().ravel()
        self.assertTrue(np.allclose(got, system.matrix() @ v.ravel(), rtol=1e-12))

    def test_units_sign_and_zero(self):
        base = self.correction()
        r = self.data["residual"]
        self.assertClose(self.correction(residual=1000 * r), 1000 * base)
        self.assertClose(self.correction(residual=-r), -base)
        self.assertEqual(float(self.correction(residual=0 * r).abs().max()), 0.0)
        scaled = {k: 1e6 * self.data[k] for k in INPUTS}  # The whole equation in other units.
        self.assertClose(self.correction(**scaled), base)

    def test_never_worse_than_previous_even_untrained(self):
        for number in range(20):
            d = tensors(Equation("tune", number, N).solve(2)[1])
            with torch.no_grad():
                correction, _ = self.net(*(d[k] for k in INPUTS))
            self.assertLessEqual(float(energy_error(correction, d["change"], d["diag"], d["right"], d["down"])), 1 + 1e-9)

    def test_perfect_direction_gives_exact_answer(self):
        d = self.data
        got, _ = combine(d["diag"], d["right"], d["down"], d["residual"], d["change"], torch.ones(1, 1, 1, 1))
        self.assertClose(got, d["change"], 1e-4)

    def test_flips_keep_the_equation_true(self):
        for kind in range(8):
            d = flip(self.data, kind)
            self.assertClose(apply_matrix(d["diag"], d["right"], d["down"], d["change"]), d["residual"], 1e-7)


if __name__ == "__main__":
    unittest.main()
