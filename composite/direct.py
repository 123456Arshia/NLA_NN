"""A reused sparse Cholesky factorisation (CHOLMOD) as a reference for whole simulations.

Needs scikit-sparse, which is not used anywhere else in this folder.
"""
from __future__ import annotations

import numpy as np

from heat.fast import residual


def cholesky(order: str = "amd", mode: str = "simplicial"):
    """Factor once, then two triangular solves per time step. The true residual is checked as for CG."""
    from sksparse.cholmod import cho_factor

    def setup(p):
        return cho_factor(p.matrix().tocsc(), order=order, supernodal_mode=mode), 0.0

    def simulate(d, e, s, loads, amplitude, start, factor, guess, tol, most):
        """The same steps and outputs as composite.kernels.make_simulation. Its counts are refinements beyond one solve."""
        inner = np.s_[1:-1, 1:-1]
        n, steps = d.shape[0] - 2, len(amplitude)
        x, r, f = start.copy(), np.zeros_like(d), np.zeros_like(d)
        counts, residuals = np.ones(steps, np.int64), np.zeros(steps)
        for t in range(steps):
            f[inner] = x[inner]
            for a, load in zip(amplitude[t], loads):
                f[inner] += a * load[inner]
            whole = np.linalg.norm(f[inner])
            x[inner] = factor.solve(f[inner].ravel()).reshape(n, n)
            residual(d, e, s, f, x, r)
            residuals[t] = np.linalg.norm(r[inner]) / whole
            while residuals[t] > tol and counts[t] < 5:
                x[inner] += factor.solve(r[inner].ravel()).reshape(n, n)
                residual(d, e, s, f, x, r)
                residuals[t], counts[t] = np.linalg.norm(r[inner]) / whole, counts[t] + 1
        return counts, residuals, x
    return setup, simulate
