"""
Quality-assurance utilities shared by both curated and synthetic pipelines.

These helpers keep solver-specific logic in one place so that every dataset
sample records consistent diagnostics (residual ratios, SPD detection, condition
number estimates, and baseline iteration counts).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from numpy.typing import ArrayLike
from scipy import sparse
from scipy.sparse import linalg as spla


def residual_ok(A: sparse.spmatrix, x: ArrayLike, b: ArrayLike, tol: float = 1e-12) -> bool:
    """
    Check whether ||A x - b|| / ||b|| is below ``tol``.
    """
    x_vec = np.atleast_1d(np.asarray(x))
    b_vec = np.atleast_1d(np.asarray(b))
    residual = A.dot(x_vec) - b_vec
    denom = np.linalg.norm(b_vec)
    ratio = np.linalg.norm(residual) / denom if denom > 0 else np.linalg.norm(residual)
    return ratio < tol


def symmetry_score(A: sparse.spmatrix) -> float:
    """
    Compute the relative 1-norm symmetry difference ||A - Aᵀ||₁ / ||A||₁.
    """
    A_csr = A.tocsr()
    diff = A_csr - A_csr.transpose()
    denom = spla.norm(A_csr, ord=1)
    numer = spla.norm(diff, ord=1)
    if denom == 0:
        return float(numer)
    return float(numer / denom)


@dataclass
class MatrixMetrics:
    sym_diff: float
    spd: bool
    lambda_min: Optional[float]
    lambda_max: Optional[float]
    sigma_min: Optional[float]
    sigma_max: Optional[float]
    kappa_est: float


def compute_matrix_metrics(
    A: sparse.spmatrix,
    *,
    sym_tol: float = 1e-9,
    digits: int = 3,
) -> MatrixMetrics:
    """
    Compute symmetry, SPD status, spectral bounds, and condition estimate.
    """
    A_csr = A.tocsr().asfptype()
    sym_diff = symmetry_score(A_csr)
    symmetric = sym_diff <= sym_tol
    small_matrix = max(A_csr.shape) <= 256

    lambda_min: Optional[float] = None
    lambda_max: Optional[float] = None
    spd = False

    if symmetric:
        try:
            if small_matrix:
                eigenvalues = np.linalg.eigvalsh(A_csr.toarray())
                lambda_min = float(eigenvalues[0])
                lambda_max = float(eigenvalues[-1])
            else:
                lambda_min = float(
                    spla.eigsh(A_csr, k=1, which="SA", return_eigenvectors=False)[0]
                )
                lambda_max = float(
                    spla.eigsh(A_csr, k=1, which="LA", return_eigenvectors=False)[0]
                )
            spd = lambda_min > 0.0
        except (spla.ArpackError, np.linalg.LinAlgError, ValueError):
            lambda_min = None
            lambda_max = None
            spd = False

    sigma_min: Optional[float] = None
    sigma_max: Optional[float] = None
    kappa = float("inf")

    try:
        if spd and lambda_min is not None and lambda_max is not None and lambda_min > 0:
            sigma_min = lambda_min
            sigma_max = abs(lambda_max)
            if sigma_max > 0:
                kappa = sigma_max / sigma_min
        else:
            if small_matrix:
                svs = np.linalg.svd(A_csr.toarray(), compute_uv=False)
                sigma_min = float(svs[-1])
                sigma_max = float(svs[0])
            else:
                sigma_max = float(
                    spla.svds(A_csr, k=1, which="LM", return_singular_vectors=False)[0]
                )
                sigma_min = float(
                    spla.svds(A_csr, k=1, which="SM", maxiter=1000, return_singular_vectors=False)[0]
                )
            if sigma_min > 0:
                kappa = sigma_max / sigma_min
    except (spla.ArpackError, np.linalg.LinAlgError, ValueError):
        pass

    if np.isfinite(kappa):
        kappa = float(np.round(kappa, digits))
    else:
        kappa = float("inf")

    return MatrixMetrics(
        sym_diff=float(sym_diff),
        spd=spd,
        lambda_min=lambda_min,
        lambda_max=lambda_max,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        kappa_est=kappa,
    )


def is_spd(A: sparse.spmatrix, *, assume_symmetric: bool = False) -> bool:
    metrics = compute_matrix_metrics(A)
    if assume_symmetric:
        return metrics.lambda_min is not None and metrics.lambda_min > 0
    return metrics.spd


def kappa_est(A: sparse.spmatrix, *, spd_hint: bool = False) -> float:
    return compute_matrix_metrics(A, sym_tol=1e-9).kappa_est


@dataclass
class IterationStats:
    """Lightweight container for baseline solver statistics."""

    method: str
    iterations: int
    residual_norm: float


def baseline_iters(
    A: sparse.spmatrix,
    b: ArrayLike,
    *,
    spd: bool,
    tol: float = 1e-8,
    maxiter: Optional[int] = None,
) -> Dict[str, IterationStats]:
    """
    Run CG or GMRES from zero, with and without Jacobi preconditioning.
    """
    A_csr = A.tocsr()
    b_vec = np.asarray(b)

    if b_vec.ndim != 1:
        raise ValueError("baseline_iters expects a 1-D right-hand side.")

    diag = A_csr.diagonal()
    safe_diag = np.where(np.abs(diag) > 0, diag, 1.0)
    jacobi = spla.LinearOperator(A_csr.shape, lambda x: x / safe_diag)

    stats: Dict[str, IterationStats] = {}
    if spd:
        stats["cg_zero"] = _run_iterative(spla.cg, A_csr, b_vec, tol, maxiter)
        stats["cg_jacobi"] = _run_iterative(spla.cg, A_csr, b_vec, tol, maxiter, M=jacobi)
    else:
        stats["gmres_zero"] = _run_iterative(
            spla.gmres, A_csr, b_vec, tol, maxiter, callback_type="legacy"
        )
        stats["gmres_jacobi"] = _run_iterative(
            spla.gmres, A_csr, b_vec, tol, maxiter, M=jacobi, callback_type="legacy"
        )

    return stats


def _run_iterative(solver, A, b, tol, maxiter, **kwargs) -> IterationStats:
    counter = {"k": 0}

    def callback(_):
        counter["k"] += 1

    kwargs = dict(kwargs)
    kwargs["callback"] = callback
    x, _ = solver(A, b, rtol=tol, atol=0.0, maxiter=maxiter, **kwargs)
    residual = np.linalg.norm(A.dot(x) - b)
    return IterationStats(method=solver.__name__, iterations=counter["k"], residual_norm=float(residual))
