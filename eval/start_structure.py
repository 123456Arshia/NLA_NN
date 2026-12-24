"""Diagnostics for what a starting guess must achieve to save Krylov iterations.

These tools need the exact solution or its covariance. They measure limits and
mechanisms and cannot serve as practical starting methods.

    python -m eval.start_structure --grid 32
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy import sparse

from bench_solvers import jacobi_inverse, jacobi_operator, normalized_residual, solve_krylov
from data.graph_loader import symmetric_scale


def poisson_matrix(side: int) -> sparse.csr_matrix:
    line = sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(side, side))
    return sparse.csr_matrix(sparse.kronsum(line, line))


def iterations_from(A: sparse.csr_matrix, b: np.ndarray, start: np.ndarray, *, tol: float = 1e-8) -> int:
    """Jacobi-preconditioned CG iterations from a given start, for SPD systems."""
    result = solve_krylov(A, b, method="cg", init=start, M=jacobi_operator(A, jacobi_inverse(A)),
                          tol=tol, maxiter=20 * A.shape[0])
    if not result.converged:
        raise RuntimeError("CG did not reach the requested tolerance.")
    return result.iterations


def remove_error_modes(A: sparse.csr_matrix, error: np.ndarray, *, smallest: int = 0, largest: int = 0) -> np.ndarray:
    """Remove error components along eigenvectors of the Jacobi-scaled SPD matrix.

    Small eigenvalues are the components that Jacobi-preconditioned CG reduces
    slowly. The dense eigendecomposition limits this to a few thousand unknowns.
    """
    n = A.shape[0]
    if smallest < 0 or largest < 0 or smallest + largest > n:
        raise ValueError("The numbers of removed modes must be nonnegative and at most the matrix order.")
    scale = symmetric_scale(A)
    S = sparse.diags(scale)
    _, vectors = np.linalg.eigh((S @ A @ S).toarray())
    coefficients = vectors.T @ (error / scale)
    coefficients[:smallest] = 0.0
    coefficients[n - largest:] = 0.0
    return scale * (vectors @ coefficients)


def hop_neighbourhoods(A: sparse.csr_matrix, hops: int) -> sparse.csr_matrix:
    """Row i marks the unknowns within ``hops`` edges of i, ignoring edge direction."""
    if hops < 0:
        raise ValueError("hops cannot be negative")
    n = A.shape[0]
    pattern = sparse.csr_matrix((abs(A) + abs(A).T + sparse.identity(n)) != 0, dtype=np.int64)
    reach = sparse.identity(n, dtype=np.int64, format="csr")
    for _ in range(hops):
        reach = sparse.csr_matrix((reach @ pattern) != 0, dtype=np.int64)
    return reach


def best_local_map(A: sparse.csr_matrix, covariance: np.ndarray, hops: int) -> sparse.csr_matrix:
    """Return W so that W b is the best local estimate of x when x ~ N(0, covariance).

    Entry i of the estimate is E[x_i | b on the hops-neighbourhood of i], with A
    known exactly. No predictor restricted to the same entries of b has a lower
    mean squared error in x. That does not bound its Krylov iteration count.
    """
    dense = A.toarray()
    cross = covariance @ dense.T
    rhs_covariance = dense @ cross
    reach = hop_neighbourhoods(A, hops)
    rows, cols, values = [], [], []
    for i in range(A.shape[0]):
        seen = reach.indices[reach.indptr[i]:reach.indptr[i + 1]]
        weights = np.linalg.lstsq(rhs_covariance[np.ix_(seen, seen)], cross[i, seen], rcond=None)[0]
        rows.append(np.full(seen.size, i))
        cols.append(seen)
        values.append(weights)
    return sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=A.shape)


def study(side: int, seeds: int, hops: list[int]) -> dict:
    """Repeat the planning pilots on one Poisson grid with Gaussian solutions."""
    A = poisson_matrix(side)
    n = A.shape[0]
    inverse = jacobi_inverse(A)
    maps = {h: best_local_map(A, np.eye(n), h) for h in hops}
    rows = []
    for seed in range(seeds):
        x_true = np.random.default_rng(seed).standard_normal(n)
        b = A @ x_true
        jacobi = inverse * b
        error = jacobi - x_true
        starts = {"jacobi": jacobi}
        starts.update({f"error x {factor:g}": x_true + factor * error for factor in (0.85, 0.1, 0.01)})
        starts["slow half removed"] = x_true + remove_error_modes(A, error, smallest=n // 2)
        starts["fast half removed"] = x_true + remove_error_modes(A, error, largest=n - n // 2)
        starts.update({f"best {h}-hop guess": W @ b for h, W in maps.items()})
        for name, start in starts.items():
            rows.append(dict(seed=seed, start=name, residual=normalized_residual(A, start, b),
                             iterations=iterations_from(A, b, start)))
    summary = {}
    for name in dict.fromkeys(row["start"] for row in rows):
        picked = [row for row in rows if row["start"] == name]
        summary[name] = {key: float(np.median([row[key] for row in picked])) for key in ("residual", "iterations")}
    return {"unknowns": n, "seeds": seeds, "median": summary, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", type=int, default=32)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--hops", type=int, nargs="*", default=[1, 2, 4, 8])
    args = parser.parse_args()
    print(json.dumps({k: v for k, v in study(args.grid, args.seeds, args.hops).items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
