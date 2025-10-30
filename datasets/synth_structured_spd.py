"""
Structured SPD builders (banded / Toeplitz-style).

This module generates diagonally dominant SPD matrices with controllable
bandwidth and condition number.  The implementation keeps things simple by
constructing symmetric Toeplitz bands and then adjusting the diagonal so the
matrix remains positive definite.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy import sparse

from . import io_utils
from .qa_checks import baseline_iters, compute_matrix_metrics, residual_ok


def build_banded_spd(
    n: int,
    bandwidth: int,
    *,
    diag_min: float = 1.0,
    diag_max: float = 10.0,
) -> sparse.csr_matrix:
    """
    Construct a symmetric positive definite matrix with specified bandwidth.
    """
    diagonals = []
    offsets = []

    diag_values = np.linspace(diag_min, diag_max, n)
    diagonals.append(diag_values)
    offsets.append(0)

    for k in range(1, bandwidth + 1):
        off_diag = 0.5 * np.exp(-k) * np.ones(n - k)
        diagonals.extend([off_diag, off_diag])
        offsets.extend([k, -k])

    A = sparse.diags(diagonals, offsets, shape=(n, n), format="csr")
    # Strengthen diagonal dominance to guarantee SPD.
    A = A + sparse.identity(n, format="csr") * (bandwidth + 1)
    return A


def generate_sample(
    n: int,
    bandwidth: int,
    *,
    root,
    uid: str,
    domain: str = "structured_spd",
    rng_seed: int = 0,
    global_seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build and persist a structured SPD sample with metadata.
    """
    A = build_banded_spd(n, bandwidth)
    rng = np.random.default_rng(rng_seed)
    x_true = rng.standard_normal(n)
    b = A.dot(x_true)

    if not residual_ok(A, x_true, b):
        raise RuntimeError("Residual check failed for structured SPD sample.")

    metrics = compute_matrix_metrics(A)
    stats = baseline_iters(A, b, spd=metrics.spd)

    diag = np.abs(A.diagonal())
    off_diag = np.abs(A).sum(axis=1).A1 - diag
    diag_dom = bool(np.all(diag >= off_diag))

    meta = io_utils.SampleMeta(
        domain=domain,
        n=n,
        nnz=A.nnz,
        symmetry="symmetric" if metrics.sym_diff <= 1e-9 else "general",
        spd=metrics.spd,
        diag_dom=diag_dom,
        kappa_est=metrics.kappa_est,
        source={"generator": "banded_spd", "bandwidth": bandwidth},
        seeds={
            "global_seed": global_seed if global_seed is not None else rng_seed,
            "per_sample_seed": rng_seed,
        },
        extra={
            "baseline_iters": {k: vars(v) for k, v in stats.items()},
            "sym_diff": metrics.sym_diff,
            "spectral": {
                "lambda_min": metrics.lambda_min,
                "lambda_max": metrics.lambda_max,
                "sigma_min": metrics.sigma_min,
                "sigma_max": metrics.sigma_max,
            },
        },
    ).to_dict()
    io_utils.save_sample(root, domain, n, uid, A, b, x_true, meta)
    return x_true, b
