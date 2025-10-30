"""
Convection–diffusion matrix generators.

The skeleton focuses on a constant-coefficient 2D discretisation with optional
upwind or first-order stabilised advection terms.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy import sparse

from . import io_utils
from .qa_checks import baseline_iters, compute_matrix_metrics, residual_ok


def _nonsym_score(A: sparse.csr_matrix, sigma_max: Optional[float]) -> Optional[float]:
    diff = A - A.transpose()
    if diff.nnz == 0:
        return 0.0
    try:
        from scipy.sparse.linalg import svds

        sigma_diff = svds(diff, k=1, return_singular_vectors=False)[0]
        if sigma_max and sigma_max > 0:
            return float(abs(sigma_diff) / sigma_max)
        return float(abs(sigma_diff))
    except Exception:
        return None


def build_convdiff_2d(
    nx: int,
    ny: int,
    *,
    nu: float,
    vx: float,
    vy: float,
    scheme: str = "upwind",
) -> sparse.csr_matrix:
    """
    Assemble a finite-difference discretisation of
        -∇·(ν∇u) + v·∇u = f
    on ``[0, 1]^2`` with Dirichlet boundary conditions.
    """
    hx = 1.0 / (nx + 1)
    hy = 1.0 / (ny + 1)
    n = nx * ny
    mat = sparse.lil_matrix((n, n), dtype=float)

    def idx(i: int, j: int) -> int:
        return i * ny + j

    diff_x = nu / hx**2
    diff_y = nu / hy**2

    for i in range(nx):
        for j in range(ny):
            row = idx(i, j)
            diag = 0.0

            # Diffusion contributions
            for di, weight, spacing in [(-1, diff_x, hx), (1, diff_x, hx)]:
                ni = i + di
                if 0 <= ni < nx:
                    col = idx(ni, j)
                    mat[row, col] += -weight
                diag += weight
            for dj, weight, spacing in [(-1, diff_y, hy), (1, diff_y, hy)]:
                nj = j + dj
                if 0 <= nj < ny:
                    col = idx(i, nj)
                    mat[row, col] += -weight
                diag += weight

            # Convection contributions
            if scheme == "upwind":
                if vx >= 0 and i > 0:
                    mat[row, idx(i - 1, j)] += -vx / hx
                    diag += vx / hx
                elif vx < 0 and i < nx - 1:
                    mat[row, idx(i + 1, j)] += vx / hx
                    diag -= vx / hx
                if vy >= 0 and j > 0:
                    mat[row, idx(i, j - 1)] += -vy / hy
                    diag += vy / hy
                elif vy < 0 and j < ny - 1:
                    mat[row, idx(i, j + 1)] += vy / hy
                    diag -= vy / hy
            elif scheme == "stabilized":
                beta_x = abs(vx) / hx
                beta_y = abs(vy) / hy
                diff_x_eff = diff_x + 0.5 * beta_x
                diff_y_eff = diff_y + 0.5 * beta_y
                # reuse diffusion loop with modified coefficients
                for di, weight in [(-1, diff_x_eff), (1, diff_x_eff)]:
                    ni = i + di
                    if 0 <= ni < nx:
                        col = idx(ni, j)
                        mat[row, col] += -weight
                    diag += weight
                for dj, weight in [(-1, diff_y_eff), (1, diff_y_eff)]:
                    nj = j + dj
                    if 0 <= nj < ny:
                        col = idx(i, nj)
                        mat[row, col] += -weight
                    diag += weight
            else:
                raise ValueError(f"Unknown scheme '{scheme}'")

            mat[row, row] += diag

    return mat.tocsr()


def generate_sample(
    nx: int,
    ny: int,
    *,
    root,
    uid: str,
    nu: float,
    vx: float,
    vy: float,
    scheme: str,
    domain: str = "convecdiff",
    rng_seed: int = 0,
    global_seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a convection–diffusion sample and persist it with metadata.
    """
    A = build_convdiff_2d(nx, ny, nu=nu, vx=vx, vy=vy, scheme=scheme)
    rng = np.random.default_rng(rng_seed)
    x_true = rng.standard_normal(A.shape[0])
    b = A.dot(x_true)

    if not residual_ok(A, x_true, b):
        raise RuntimeError("Residual check failed for generated convection–diffusion sample.")

    metrics = compute_matrix_metrics(A)
    stats = baseline_iters(A, b, spd=metrics.spd)
    speed = float(np.hypot(vx, vy))
    Pe = speed / max(nu, 1e-12)

    meta = io_utils.SampleMeta(
        domain=domain,
        n=A.shape[0],
        nnz=A.nnz,
        symmetry="symmetric" if metrics.sym_diff <= 1e-9 else "general",
        spd=metrics.spd,
        diag_dom=False,
        kappa_est=metrics.kappa_est,
        source={
            "generator": "convdiff_fd",
            "nx": nx,
            "ny": ny,
            "nu": nu,
            "vx": vx,
            "vy": vy,
            "scheme": scheme,
            "Pe": Pe,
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
            "nu": nu,
            "vx": vx,
            "vy": vy,
            "Pe": Pe,
            "scheme": scheme,
            "nonsym_score": _nonsym_score(A, metrics.sigma_max),
        },
    ).to_dict()
    io_utils.save_sample(root, domain, A.shape[0], uid, A, b, x_true, meta)
    return x_true, b
