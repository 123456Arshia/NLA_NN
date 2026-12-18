"""Causal sparse solvers for one fixed matrix and a stream of right-hand sides.

Construct one instance per method and sequence, including each timing repeat.
Time construction and solve() externally. The component timers are diagnostics,
not a substitute for timing the full sequence.
"""
from __future__ import annotations

import math
from collections import deque
from time import perf_counter_ns

import numpy as np
from scipy import linalg, sparse
from scipy.sparse import linalg as spla

from bench_solvers import jacobi_inverse, jacobi_operator, normalized_residual, solve_krylov

METHODS = (
    "zero", "jacobi_preconditioned", "jacobi_warm", "previous", "extrapolate",
    "projection", "ilu", "lu", "rgs4", "rgs12", "adaptive",
)
TOL = 1e-8
LIMIT = 1500
RESTART = 50
GUARD = 0.85
MISS_LIMIT = 8
SKIP_COUNT = 8


class _History:
    """Ring of matched (b, x) columns. Column order does not affect the projection."""

    def __init__(self, n, capacity):
        self.B = np.empty((n, capacity), dtype=np.float64, order="F")
        self.X = np.empty_like(self.B)
        self.size = self._next = 0
        self._svd = None

    def add(self, b, x):
        # Copy into owned buffers. Neither the caller's inputs nor returned
        # solutions can subsequently change the historical observations.
        self.B[:, self._next] = b
        self.X[:, self._next] = x
        self._next = (self._next + 1) % self.B.shape[1]
        self.size = min(self.size + 1, self.B.shape[1])
        self._svd = None

    def project(self, b):
        if self._svd is None:
            B = self.B[:, :self.size]
            # Rank-revealing least squares without forming B.T @ B. Reuse
            # the factorization as long as no new column was inserted.
            u, s, vt = linalg.svd(B, full_matrices=False, check_finite=False)
            cutoff = np.finfo(np.float64).eps * max(B.shape) * s[0]
            rank = int(np.count_nonzero(s > cutoff))
            self._svd = u[:, :rank], s[:rank], vt[:rank]
        u, s, vt = self._svd
        c = vt.T @ ((u.T @ b) / s)
        return self.X[:, :self.size] @ c, len(s)


def _elapsed_ms(start):
    return (perf_counter_ns() - start) / 1e6


def _verified_residual(A, x, b):
    """Nonfinite proposals must fail closed and remain serializable."""
    if not np.isfinite(x).all():
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        residual = normalized_residual(A, x, b)
    return residual if math.isfinite(residual) else None


class SequenceSolver:
    """An online solver with no access to future loads or known solutions.

    spd is a positive-definiteness certificate supplied by the case builder.
    model is an already loaded RGSWarmStart for the selected inference horizon.
    For adaptive, fallback includes cold starts and skipped solves. Only
    attempted, rejected proposals count towards the consecutive miss limit.
    """

    def __init__(self, A, spd: bool, method: str, *, model=None, history=8, skip=True):
        if method not in METHODS:
            raise ValueError(f"Unknown sequence method {method!r}")
        if isinstance(history, bool) or not isinstance(history, (int, np.integer)) or history < 1:
            raise ValueError("history must be a positive integer")
        A = sparse.csr_matrix(A)
        if not A.shape[0] or A.shape[0] != A.shape[1] or np.iscomplexobj(A.data):
            raise ValueError("Expected a nonempty real square matrix")
        A = A.astype(np.float64, copy=False)
        if not A.has_canonical_format:
            A = A.copy()
            A.sum_duplicates()
        if not np.isfinite(A.data).all():
            raise ValueError("Matrix contains nonfinite entries")
        if spd and ((A != A.T).nnz or np.any(A.diagonal() <= 0)):
            raise ValueError("Inconsistent SPD certificate")
        self.A, self.method = A, method
        self._model = model
        if method in ("rgs4", "rgs12"):
            horizon = int(method[3:])
            if model is None or getattr(getattr(model, "model", None), "horizon", horizon) != horizon:
                raise ValueError(f"{method} requires a loaded {horizon}-step model")
        self._M = None
        self._solver = "cg" if spd else "gmres"
        if method in ("adaptive", "lu"):
            self._lu = spla.splu(A.tocsc())
            self._solver = "lu"
        elif method == "ilu":
            ilu = spla.spilu(A.tocsc(), drop_tol=1e-4, fill_factor=10)
            self._M = spla.LinearOperator(A.shape, matvec=ilu.solve, dtype=A.dtype)
            self._solver = "gmres"  # The incomplete factorization need not be SPD.
        elif method != "zero":
            self._inverse = jacobi_inverse(A)
            self._M = jacobi_operator(A, self._inverse)
        self._history = _History(A.shape[0], history) if method in ("projection", "adaptive") else None
        self._recent = deque(maxlen=2 if method == "extrapolate" else 1)
        self._skip = skip
        self._misses = self._remaining = 0

    def _projection(self, b, row):
        row["attempted"] = True
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                guess, row["rank"] = self._history.project(b)
        except np.linalg.LinAlgError:
            row["projection_failed"] = True
            return None
        if not np.isfinite(guess).all():
            row["nonfinite_proposal"] = True
            return None
        return guess

    def _direct(self, b, row):
        if self._history is not None:
            if self._remaining:
                self._remaining -= 1
                row["skipped"] = True
            elif self._history.size:
                start = perf_counter_ns()
                guess = self._projection(b, row)
                if guess is not None:
                    residual = _verified_residual(self.A, guess, b)
                    row["proposal_residual"] = residual
                    row["nonfinite_proposal"] = residual is None
                    if residual is not None and residual <= (TOL if np.any(b) else 0.0):
                        self._misses = 0
                        row.update(accepted=True, solver="reuse", proposal_ms=_elapsed_ms(start))
                        # Never append a projected solution to the direct history.
                        return guess, residual
                self._misses += 1
                if self._skip and self._misses == MISS_LIMIT:
                    self._remaining = SKIP_COUNT
                    self._misses = 0
                row["proposal_ms"] = _elapsed_ms(start)
            row["fallback"] = True

        start = perf_counter_ns()
        x = self._lu.solve(b)
        row["solver_ms"] = _elapsed_ms(start)
        return x, _verified_residual(self.A, x, b)

    def _initial_guess(self, b, row):
        if self.method in ("zero", "jacobi_preconditioned", "ilu"):
            return None
        if self._recent:
            if self.method == "extrapolate" and len(self._recent) == 2:
                with np.errstate(over="ignore", invalid="ignore"):
                    x = 2.0 * self._recent[-1] - self._recent[-2]
                if np.isfinite(x).all():
                    return x
                row.update(nonfinite_proposal=True, fallback=True)
            return self._recent[-1].copy()
        if self.method == "projection" and self._history.size:
            x = self._projection(b, row)
            if x is not None:
                row["accepted"] = True  # Used to initialize Krylov, not a certified solution.
                return x
            row["fallback"] = True
        jacobi = self._inverse * b
        if self.method in ("rgs4", "rgs12"):
            row["attempted"] = True
            guess, graph, inference = self._model.propose(self.A, b)
            row.update(graph_ms=float(graph), inference_ms=float(inference))
            if guess.shape != b.shape or np.iscomplexobj(guess):
                raise ValueError("Model returned an incompatible solution")
            residual = _verified_residual(self.A, guess, b)
            base = _verified_residual(self.A, jacobi, b)
            row.update(proposal_residual=residual, nonfinite_proposal=residual is None)
            if residual is not None and base is not None and residual <= GUARD * base:
                row["accepted"] = True
                return guess
            row["fallback"] = True
        return jacobi

    def solve(self, b) -> dict:
        """Solve one right-hand side, advancing only this instance's history."""
        if np.iscomplexobj(b):
            raise ValueError("Expected a real right-hand side")
        b = np.asarray(b, dtype=np.float64)
        if b.shape != (self.A.shape[0],) or not np.isfinite(b).all():
            raise ValueError("Expected a matching finite right-hand side vector")
        row = dict(solver=self._solver, iterations=0, exit_code=0, accepted=False, attempted=False,
                   fallback=False, skipped=False, rank=None, nonfinite_proposal=False,
                   projection_failed=False, proposal_residual=None, proposal_ms=0.0, solver_ms=0.0,
                   graph_ms=0.0, inference_ms=0.0,
                   history_size=self._history.size if self._history is not None else len(self._recent))
        if self._solver == "lu":
            x, residual = self._direct(b, row)
        else:
            start = perf_counter_ns()
            x0 = self._initial_guess(b, row)
            row["proposal_ms"] = _elapsed_ms(start)
            result = solve_krylov(self.A, b, method=self._solver, init=x0, M=self._M,
                                  tol=TOL, maxiter=LIMIT, restart=RESTART)
            # solve_krylov has already recomputed ||Ax-b|| from the returned x.
            x = result.solution
            finite = math.isfinite(result.residual) and np.isfinite(x).all()
            residual = float(result.residual) if finite else None
            row.update(iterations=int(result.iterations), exit_code=int(result.exit_code),
                       solver_ms=float(result.wall_ms))
        converged = row["exit_code"] == 0 and residual is not None and residual <= (TOL if np.any(b) else 0.0)
        if converged:
            if self._history is not None and row["solver"] != "reuse":
                self._history.add(b, x)
            elif self.method in ("previous", "extrapolate"):
                self._recent.append(x.copy())
        row.update(solution=x, residual=residual, converged=bool(converged))
        return row
