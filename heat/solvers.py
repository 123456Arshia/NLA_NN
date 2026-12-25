"""Solvers and starting guesses, with the clock on. One thread everywhere."""
from __future__ import annotations

import time

import numpy as np
import pyamg
from scipy import linalg, sparse
from scipy.sparse import linalg as spla

SAFETY = 0.99  # CG aims slightly below the tolerance, so the recomputed residual also passes.


def cg(A, b, start, apply, tols, limit=20_000, history=None):
    """Preconditioned CG. Returns {tol: (seconds, iterations, solution)} from a single run.

    Tolerances are relative to |b|. A zero start (None) skips the product A @ x0.
    If history is a list, (seconds, residual norm) is appended for every iterate.
    Copying a solution out at each tolerance is not counted in the time.
    """
    out, pending = {}, sorted(tols, reverse=True)
    clock = time.perf_counter
    begin = clock()
    target = SAFETY * np.sqrt(b @ b)
    if start is None:
        x, r = np.zeros_like(b), b.copy()
    else:
        x, r = start.copy(), b - A @ start
    size, k, p = np.sqrt(r @ r), 0, None
    while True:
        if history is not None:
            history.append((clock() - begin, size))
        while pending and size <= pending[0] * target:
            now = clock()
            out[pending.pop(0)] = (now - begin, k, x.copy())
            begin += clock() - now
        if not pending or k >= limit:
            return out
        z = apply(r)
        rz = r @ z
        if p is None:
            p = z.copy()
        else:
            p *= rz / previous
            p += z
        q = A @ p
        alpha = rz / (p @ q)
        x = linalg.blas.daxpy(p, x, a=alpha)
        r = linalg.blas.daxpy(q, r, a=-alpha)
        previous, size, k = rz, np.sqrt(r @ r), k + 1


def true_residual(A, x, b) -> float:
    return float(np.linalg.norm(b - A @ x) / np.linalg.norm(b))


# Preconditioners. Each returns a function that applies M^-1. ---------------------------------

def jacobi(A):
    inverse = 1.0 / A.diagonal()
    return lambda r: inverse * r


def _amg(A, build):
    np.random.seed(0)  # PyAMG estimates spectral radii with NumPy's global generator.
    levels = build(A)
    # One bare V-cycle. The public solve() also computes two residual norms that CG does not need.
    cycle = levels._MultilevelSolver__solve

    def apply(r):
        x = np.zeros_like(r)
        cycle(0, x, r, "V")
        return x
    apply.levels = levels
    return apply


AMG = {
    "smoothed_aggregation": lambda A: _amg(A, lambda A: pyamg.smoothed_aggregation_solver(A, max_coarse=100)),
    "classical": lambda A: _amg(A, lambda A: pyamg.ruge_stuben_solver(A, max_coarse=100)),
}


# Direct solvers. Each returns a function that solves for one load. ---------------------------

def superlu(A):
    return spla.splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                     options={"SymmetricMode": True}).solve


def cholmod(A):
    from cvxopt import cholmod as library, matrix, spmatrix
    low = sparse.tril(A).tocoo()
    S = spmatrix(matrix(low.data), matrix(low.row.astype(np.int64)), matrix(low.col.astype(np.int64)), A.shape)
    library.options["supernodal"] = 2
    factor = library.symbolic(S)
    library.numeric(S, factor)

    def solve(b):
        x = matrix(b)
        library.solve(factor, x)
        return np.array(x).ravel()
    return solve


class Pardiso:
    def __init__(self, A):
        from pypardiso import PyPardisoSolver
        self.A = sparse.csr_matrix(sparse.triu(A))
        self.A.sort_indices()
        self.solver = PyPardisoSolver(mtype=2)
        self.solver.set_phase(12)
        self.solver._call_pardiso(self.A, np.zeros((A.shape[0], 1)))
        self.solver.set_phase(33)

    def __call__(self, b):
        return self.solver._call_pardiso(self.A, b.reshape(-1, 1)).ravel()

    def close(self):
        self.solver.free_memory(everything=True)


DIRECT = {"superlu": superlu, "cholmod": cholmod, "pardiso": Pardiso}


# Starting guesses ----------------------------------------------------------------------------

def jacobi_sweeps(A, inverse, b, count=12, damping=0.9):
    x = damping * inverse * b
    for _ in range(count - 1):
        x += damping * inverse * (b - A @ x)
    return x


class Pod:
    """Energy projection onto patterns of the training solutions. Setup is once per matrix."""

    def __init__(self, A, basis):
        self.V = basis
        self.factor = linalg.cho_factor(basis.T @ (A @ basis))

    def __call__(self, b):
        return self.V @ linalg.cho_solve(self.factor, self.V.T @ b)
