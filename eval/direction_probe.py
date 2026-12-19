"""Untimed GMRES diagnostics for manufactured systems with known solutions."""
from __future__ import annotations

import numpy as np
from scipy import sparse

from bench_solvers import jacobi_inverse, jacobi_operator, solve_krylov


def probe(A, b, x_true, x_j, x_n, *, restarts=(20, 50, 100), tol=1e-8, maxiter=1500) -> list[dict]:
    """Solve from four starts for each requested restart length.

    Supply b = A @ x_true, the benchmark Jacobi start x_j and the neural
    proposal x_n *before* fallback. The oracle needs x_true and is for
    diagnosis only. It matches the neural residual's unpreconditioned norm
    while preserving Jacobi's residual direction. Left preconditioning can
    change the relative magnitudes, so both norms are recorded.

    Residuals use ||b|| as denominator, except the preconditioned norm uses
    ||M b||. The cosine compares b - A x to b - A x_j before preconditioning.
    The solver caps the requested restart at the order of A.
    """
    A = sparse.csr_matrix(A)
    if any(np.iscomplexobj(v) for v in (A.data, b, x_true, x_j, x_n)):
        raise ValueError("The diagnostic requires real inputs.")
    A = A.astype(np.float64, copy=False)
    b, x_true, x_j, x_n = (np.asarray(v, dtype=np.float64) for v in (b, x_true, x_j, x_n))
    if A.shape != (b.size, b.size) or any(v.shape != (b.size,) for v in (b, x_true, x_j, x_n)):
        raise ValueError("Expected a square matrix and matching vectors.")
    if not all(np.isfinite(v).all() for v in (A.data, b, x_true, x_j, x_n)):
        raise ValueError("Inputs must be finite.")
    restarts = tuple(restarts)
    if not restarts or any(not isinstance(m, (int, np.integer)) or m < 1 for m in (*restarts, maxiter)):
        raise ValueError("Supply at least one restart and positive integer iteration limits.")
    if len(set(restarts)) != len(restarts) or not 0 < tol < 1:
        raise ValueError("Use distinct restart lengths and a tolerance between zero and one.")

    norm = np.linalg.norm
    b_norm, x_norm = norm(b), norm(x_true)
    if not b_norm or not x_norm or norm(b - A @ x_true) > 1e-12 * b_norm:
        raise ValueError("Expected a nonzero manufactured right-hand side b = A @ x_true.")
    inverse = jacobi_inverse(A)
    M = jacobi_operator(A, inverse)
    mb_norm = norm(inverse * b)
    if norm(x_j - inverse * b) > 1e-12 * mb_norm:
        raise ValueError("x_j must be the benchmark Jacobi warm start.")

    ax_j = A @ x_j
    r_j = b - ax_j
    j_norm = norm(r_j)
    if not j_norm:
        raise ValueError("The Jacobi residual is zero and has no direction to match.")
    scale = norm(b - A @ x_n) / j_norm
    oracle = x_true + scale * (x_j - x_true)
    if norm((b - A @ oracle) - scale * r_j) > 1e-10 * max(b_norm, scale * j_norm):
        raise ValueError("The oracle residual could not be matched at working precision.")

    # Minimize ||b - alpha * A x_j|| over real alpha. This uses no x_true.
    denom = ax_j @ ax_j
    alpha = (ax_j @ b) / denom if denom else 0.0
    starts = {
        "jacobi_warm": x_j,
        "rgs_raw": x_n,
        "oracle_matched": oracle,
        "jacobi_minres": alpha * x_j,
    }
    rows = []
    for restart in restarts:
        for method, x0 in starts.items():
            r = b - A @ x0
            r_norm = norm(r)
            cosine = float(np.clip((r @ r_j) / (r_norm * j_norm), -1, 1)) if r_norm else None
            result = solve_krylov(
                A, b, method="gmres", init=x0, M=M, tol=tol, maxiter=int(maxiter), restart=int(restart)
            )
            rows.append({
                "restart": int(restart),
                "method": method,
                "initial_residual": float(r_norm / b_norm),
                "preconditioned_initial_residual": float(norm(inverse * r) / mb_norm),
                "residual_cosine": cosine,
                "residual": result.residual,
                "converged": result.converged,
                "exit_code": result.exit_code,
                "iterations": result.iterations,
                "relative_forward_error": float(norm(result.solution - x_true) / x_norm),
            })
    return rows


def example() -> list[dict]:
    """A constructed candidate halves ||r|| but takes two GMRES steps instead of one.

    A = [[1, 1], [0, 1]], b = [0, 1]. Jacobi gives residual [-1, 0], an
    eigenvector. The candidate gives [0, 1/2], whose image [1/2, 1/2]
    is not parallel. The best one-step residual norm is 1 / (2 sqrt(2)).
    No model is involved in this example.
    """
    A = sparse.csr_matrix([[1., 1.], [0., 1.]])
    b = np.array([0., 1.])
    return probe(A, b, [-1., 1.], b, [-0.5, 0.5], restarts=(2,))
