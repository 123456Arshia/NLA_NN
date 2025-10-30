"""
Procedural generators for Poisson/heat equations on structured grids.

These routines emphasise clarity over raw performance so they can be reused in
teaching code or notebooks.  Each builder returns a SciPy CSR matrix ready for
the shared QA / persistence pipeline.
"""
from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np
from scipy import sparse

from . import io_utils
from .qa_checks import baseline_iters, compute_matrix_metrics, residual_ok


def _laplacian_1d(n: int, step: float, bc: str) -> sparse.csr_matrix:
    if n < 1:
        raise ValueError("n must be positive.")
    diag = np.full(n, 2.0 / step**2)
    off = np.full(n - 1, -1.0 / step**2)

    if bc == "dirichlet":
        pass
    elif bc == "neumann":
        if n == 1:
            diag[:] = 1.0 / step**2
        else:
            diag[0] = 1.0 / step**2
            diag[-1] = 1.0 / step**2
    else:
        raise ValueError(f"Unsupported 1-D boundary condition '{bc}'")

    diagonals = [diag]
    offsets = [0]
    if n > 1:
        diagonals.extend([off, off])
        offsets.extend([1, -1])
    return sparse.diags(diagonals, offsets, shape=(n, n), format="csr")


def build_poisson_2d(
    nx: int,
    ny: int,
    *,
    k_field: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    alpha: float = 0.0,
    bc: str = "dirichlet",
) -> sparse.csr_matrix:
    """
    Assemble the 5-point finite-difference Laplacian on ``[0, 1]^2``.
    """
    bc = bc.lower()
    if bc not in {"dirichlet", "neumann", "mixed"}:
        raise ValueError(f"Unsupported bc_type '{bc}'")

    bc_x = "dirichlet"
    bc_y = "dirichlet"
    if bc == "neumann":
        bc_x = bc_y = "neumann"
    elif bc == "mixed":
        bc_x = "dirichlet"
        bc_y = "neumann"

    hx = 1.0 / (nx + 1) if bc_x == "dirichlet" else 1.0 / max(nx - 1, 1)
    hy = 1.0 / (ny + 1) if bc_y == "dirichlet" else 1.0 / max(ny - 1, 1)

    Tx = _laplacian_1d(nx, hx, bc_x)
    Ty = _laplacian_1d(ny, hy, bc_y)

    A = sparse.kronsum(Ty, Tx, format="csr")
    if alpha != 0.0:
        A = A + alpha * sparse.identity(nx * ny, format="csr")

    if k_field is not None:
        xs = np.linspace(hx, 1.0 - hx, nx)
        ys = np.linspace(hy, 1.0 - hy, ny)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        coeff = k_field(X, Y).reshape(-1)
        A = sparse.diags(coeff) @ A
    return A


def build_poisson_3d(
    nx: int,
    ny: int,
    nz: int,
    *,
    alpha: float = 0.0,
) -> sparse.csr_matrix:
    """
    Assemble a 3D 7-point Laplacian on ``[0, 1]^3`` with Dirichlet BCs.
    """
    hx = 1.0 / (nx + 1)
    hy = 1.0 / (ny + 1)
    hz = 1.0 / (nz + 1)

    Tx = sparse.diags([-1, 2, -1], [-1, 0, 1], shape=(nx, nx), format="csr") / hx**2
    Ty = sparse.diags([-1, 2, -1], [-1, 0, 1], shape=(ny, ny), format="csr") / hy**2
    Tz = sparse.diags([-1, 2, -1], [-1, 0, 1], shape=(nz, nz), format="csr") / hz**2

    A = sparse.kronsum(sparse.kronsum(Tz, Ty, format="csr"), Tx, format="csr")
    if alpha != 0.0:
        A = A + alpha * sparse.identity(nx * ny * nz, format="csr")
    return A


def generate_sample(
    nx: int,
    ny: int,
    *,
    root,
    uid: str,
    domain: str = "poisson",
    alpha: float = 0.0,
    k_field: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    bc_type: str = "dirichlet",
    rng_seed: int = 0,
    global_seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a sample, solve for reference solution, run QA, and write it to disk.
    """
    A = build_poisson_2d(nx, ny, k_field=k_field, alpha=alpha, bc=bc_type)
    rng = np.random.default_rng(rng_seed)
    x_true = rng.standard_normal(A.shape[0])
    b = A.dot(x_true)

    if not residual_ok(A, x_true, b):
        raise RuntimeError("Residual check failed for generated Poisson sample.")

    metrics = compute_matrix_metrics(A)
    stats = baseline_iters(A, b, spd=metrics.spd)
    diag = np.abs(A.diagonal())
    off_diag = np.abs(A).sum(axis=1).A1 - diag
    diag_dom = bool(np.all(diag >= off_diag))

    k_stats = None
    if k_field is not None:
        xs = np.linspace(0.0, 1.0, nx)
        ys = np.linspace(0.0, 1.0, ny)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        coeff = k_field(X, Y).reshape(-1)
        k_stats = {
            "min": float(np.min(coeff)),
            "max": float(np.max(coeff)),
            "mean": float(np.mean(coeff)),
            "std": float(np.std(coeff)),
        }

    meta = io_utils.SampleMeta(
        domain=domain,
        n=A.shape[0],
        nnz=A.nnz,
        symmetry="symmetric" if metrics.sym_diff <= 1e-9 else "general",
        spd=metrics.spd,
        diag_dom=diag_dom,
        kappa_est=metrics.kappa_est,
        source={
            "generator": "poisson_fd",
            "nx": nx,
            "ny": ny,
            "alpha": alpha,
            "k_field": "none" if k_field is None else "custom",
            "bc_type": bc_type,
        },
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
            "grid_shape": [nx, ny],
            "alpha": alpha,
            "bc_type": bc_type,
            "k_stats": k_stats,
        },
    ).to_dict()
    io_utils.save_sample(root, domain, A.shape[0], uid, A, b, x_true, meta)
    return x_true, b
