"""
Random linear-system generators to broaden spectrum and structure coverage.

Provides dense/sparse SPD constructions, nonsymmetric perturbations, and
saddle-point (KKT) blocks.  Each helper returns SciPy CSR matrices that slot
into the shared QA + persistence pipeline.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds

from . import io_utils
from .qa_checks import baseline_iters, compute_matrix_metrics, residual_ok


def _orthonormal(n: int, rng: np.random.Generator) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


def random_spd_dense(n: int, kappa_target: float, rng: np.random.Generator) -> sparse.csr_matrix:
    lam_max = 1.0
    lam_min = lam_max / float(kappa_target)
    lam = np.geomspace(lam_max, lam_min, num=n)[::-1]
    Q = _orthonormal(n, rng)
    A = (Q * lam) @ Q.T
    A = 0.5 * (A + A.T)
    return sparse.csr_matrix(A)


def _rand_graph_laplacian(n: int, p: float, rng: np.random.Generator) -> tuple[sparse.csr_matrix, float]:
    iu = np.triu_indices(n, 1)
    mask = rng.random(iu[0].size) < p
    rows, cols = iu[0][mask], iu[1][mask]
    data = np.ones_like(rows, dtype=float)
    W = sparse.coo_matrix((data, (rows, cols)), shape=(n, n))
    W = W + W.T
    d = np.array(W.sum(axis=1)).ravel()
    L = sparse.diags(d) - W
    return L.tocsr(), float(d.max(initial=0.0))


def random_spd_sparse_via_laplacian(
    n: int,
    edge_prob: float,
    kappa_target: float,
    rng: np.random.Generator,
) -> sparse.csr_matrix:
    L, deg_max = _rand_graph_laplacian(n, edge_prob, rng)
    lam_max_est = 2.0 * max(1.0, deg_max)
    mu = lam_max_est / max(1.0, (kappa_target - 1.0))
    return (L + mu * sparse.identity(n, format="csr")).tocsr()


def random_nonsym_sparse(
    n: int,
    density: float,
    kappa_target: float,
    skew_strength: float,
    rng: np.random.Generator,
) -> sparse.csr_matrix:
    S = random_spd_sparse_via_laplacian(n, edge_prob=density, kappa_target=kappa_target, rng=rng)
    nnz = max(int(density * n * n), n)
    I = rng.integers(0, n, size=nnz)
    J = rng.integers(0, n, size=nnz)
    vals = rng.standard_normal(nnz)
    R = sparse.coo_matrix((vals, (I, J)), shape=(n, n)).tocsr()
    K = R - R.transpose()
    return (S + skew_strength * K).tocsr()


def random_kkt(
    n_primal: int,
    n_constraints: int,
    density: float,
    kappa_H: float,
    rng: np.random.Generator,
) -> sparse.csr_matrix:
    H = random_spd_sparse_via_laplacian(n_primal, edge_prob=density, kappa_target=kappa_H, rng=rng)
    nnz = max(int(density * n_primal * n_constraints), n_primal + n_constraints)
    I = rng.integers(0, n_constraints, size=nnz)
    J = rng.integers(0, n_primal, size=nnz)
    V = rng.standard_normal(nnz)
    B = sparse.coo_matrix((V, (I, J)), shape=(n_constraints, n_primal)).tocsr()
    top = sparse.hstack([H, B.transpose()], format="csr")
    bot = sparse.hstack([B, sparse.csr_matrix((n_constraints, n_constraints))], format="csr")
    return sparse.vstack([top, bot], format="csr")


def _nonsym_score(A: sparse.csr_matrix, sigma_max: Optional[float]) -> Optional[float]:
    diff = A - A.transpose()
    if diff.nnz == 0:
        return 0.0
    try:
        sigma_diff = svds(diff, k=1, return_singular_vectors=False)[0]
        if sigma_max and sigma_max > 0:
            return float(abs(sigma_diff) / sigma_max)
        return float(abs(sigma_diff))
    except Exception:
        return None


def _diag_dom(A: sparse.csr_matrix) -> bool:
    diag = np.abs(A.diagonal())
    off_diag = np.abs(A).sum(axis=1).A1 - diag
    return bool(np.all(diag >= off_diag))


def generate_sample(
    *,
    root,
    uid: str,
    subtype: str,
    params: Dict[str, float | int],
    rng_seed: int,
    global_seed: Optional[int] = None,
    domain: str = "random_linear",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a random linear-system sample and persist it with metadata.
    """
    rng = np.random.default_rng(rng_seed)
    subtype = subtype.lower()

    if subtype == "spd_dense":
        n = int(params["n"])
        kappa_target = float(params.get("kappa_target", 1e3))
        A = random_spd_dense(n, kappa_target, rng)
        generator_params = {"n": n, "kappa_target": kappa_target}
    elif subtype == "spd_sparse_lap":
        n = int(params["n"])
        edge_prob = float(params.get("edge_prob", 0.01))
        kappa_target = float(params.get("kappa_target", 1e3))
        A = random_spd_sparse_via_laplacian(n, edge_prob, kappa_target, rng)
        generator_params = {"n": n, "edge_prob": edge_prob, "kappa_target": kappa_target}
    elif subtype == "nonsym_sparse":
        n = int(params["n"])
        density = float(params.get("density", 0.01))
        kappa_target = float(params.get("kappa_target", 1e3))
        skew_strength = float(params.get("skew_strength", 0.5))
        A = random_nonsym_sparse(n, density, kappa_target, skew_strength, rng)
        generator_params = {
            "n": n,
            "density": density,
            "kappa_target": kappa_target,
            "skew_strength": skew_strength,
        }
    elif subtype == "kkt":
        n_primal = int(params["n_primal"])
        n_constraints = int(params["n_constraints"])
        density = float(params.get("density", 0.005))
        kappa_H = float(params.get("kappa_H", 1e3))
        A = random_kkt(n_primal, n_constraints, density, kappa_H, rng)
        generator_params = {
            "n_primal": n_primal,
            "n_constraints": n_constraints,
            "density": density,
            "kappa_H": kappa_H,
        }
    else:
        raise ValueError(f"Unknown random_linear subtype '{subtype}'")

    A = A.tocsr()
    n_rows = A.shape[0]
    x_true = rng.standard_normal(n_rows)
    rhs_list = [A.dot(x_true)] + [rng.standard_normal(n_rows) for _ in range(2)]
    primary_b = rhs_list[0]

    if not residual_ok(A, x_true, primary_b):
        raise RuntimeError("Residual check failed for generated random-linear sample.")

    metrics = compute_matrix_metrics(A)
    stats = baseline_iters(A, primary_b, spd=metrics.spd)

    meta = io_utils.SampleMeta(
        domain=domain,
        n=n_rows,
        nnz=A.nnz,
        symmetry="symmetric" if metrics.sym_diff <= 1e-9 else "general",
        spd=metrics.spd,
        diag_dom=_diag_dom(A),
        kappa_est=metrics.kappa_est,
        source={
            "generator": "random_linear",
            "subtype": subtype,
            **generator_params,
        },
        seeds={
            "global_seed": global_seed if global_seed is not None else rng_seed,
            "per_sample_seed": rng_seed,
        },
        extra={
            "rhs_count": len(rhs_list),
            "baseline_iters": {k: vars(v) for k, v in stats.items()},
            "sym_diff": metrics.sym_diff,
            "spectral": {
                "lambda_min": metrics.lambda_min,
                "lambda_max": metrics.lambda_max,
                "sigma_min": metrics.sigma_min,
                "sigma_max": metrics.sigma_max,
            },
            "nonsym_score": _nonsym_score(A, metrics.sigma_max),
        },
    ).to_dict()

    b_matrix = np.column_stack(rhs_list)
    io_utils.save_sample(root, domain, n_rows, uid, A, b_matrix, x_true, meta)
    return x_true, b_matrix
