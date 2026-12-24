"""Limits on what a local starting guess can save. Proofs are in docs/theory.md.

A start is k-local when each entry depends on b only within k matrix edges of
that unknown, and is zero where all of those entries are zero. Any such start,
however it was trained, obeys the propagation limit computed here.

    python -m eval.local_limits --grids 32 64 128
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.fft import dstn
from scipy.sparse import linalg as spla

from bench_solvers import jacobi_inverse
from eval.start_structure import best_local_map, poisson_matrix


def hop_distance(A: sparse.csr_matrix, sources: np.ndarray) -> np.ndarray:
    """Edges between each unknown and the nearest source, or -1 if unreachable."""
    pattern = sparse.csr_matrix((abs(A) + abs(A).T) != 0, dtype=np.int64)
    distance = np.full(A.shape[0], -1)
    front = np.zeros(A.shape[0], dtype=bool)
    front[sources] = True
    step = 0
    while front.any():
        distance[front] = step
        front = (pattern @ front.astype(np.int64) > 0) & (distance < 0)
        step += 1
    return distance


def smallest_residual(A: sparse.csr_matrix, b: np.ndarray, support: np.ndarray) -> float:
    """min ||b - A y|| / ||b|| over y that vanish outside the marked support."""
    columns = sparse.csc_matrix(A)[:, np.flatnonzero(support)]
    solve = spla.factorized(sparse.csc_matrix(columns.T @ columns))
    residual = b.astype(float).copy()
    for _ in range(3):  # Repeating the projection removes the normal equations' rounding error.
        residual -= columns @ solve(columns.T @ residual)
    return float(np.linalg.norm(residual) / np.linalg.norm(b))


def required_reach(A: sparse.csr_matrix, b: np.ndarray, tol: float) -> int:
    """Smallest j such that some y within j hops of the support of b meets the tolerance."""
    distance = hop_distance(A, np.flatnonzero(b))
    if np.any(distance < 0):
        raise ValueError("Every unknown must be connected to the support of b.")
    low, high = -1, int(distance.max())  # high always works because y can be the solution.
    while high - low > 1:
        middle = (low + high) // 2
        if smallest_residual(A, b, distance <= middle) <= tol:
            high = middle
        else:
            low = middle
    return high


def fewest_iterations(reach: int, hops: int) -> int:
    """Fewest Krylov iterations with a diagonal preconditioner after any hops-local start.

    A zero start behaves like hops = -1 because its first iterate is a multiple of M^-1 b.
    """
    return max(reach - hops, 0)


def cg_history(A, b, start, inverse, *, tol: float, maxiter: int) -> np.ndarray:
    """Relative true residuals of diagonally preconditioned CG, one per iterate."""
    x, r = start.copy(), b - A @ start
    z = inverse * r
    p, rz = z.copy(), r @ z
    norm = np.linalg.norm(b)
    history = [np.linalg.norm(r) / norm]
    while history[-1] > tol and len(history) <= maxiter:
        q = A @ p
        alpha = rz / (p @ q)
        x += alpha * p
        r -= alpha * q
        z = inverse * r
        rz, previous = r @ z, rz
        p = z + rz / previous * p
        history.append(np.linalg.norm(r) / norm)
    return np.array(history)


def worst_case_loads(side: int) -> dict[str, np.ndarray]:
    """Loads confined to one part of the boundary, so information must cross the grid."""
    wave = np.sin(np.pi * np.arange(1, side + 1) / (side + 1))
    edge, corner = np.zeros((side, side)), np.zeros((side, side))
    edge[0], corner[0, 0] = wave, 1.0
    return {"edge": edge.ravel(), "corner": corner.ravel()}


def study(sides: list[int], hops: list[int], tol: float) -> list[dict]:
    rows = []
    for side in sides:
        A = poisson_matrix(side)
        inverse = jacobi_inverse(A)
        for name, b in worst_case_loads(side).items():
            reach = required_reach(A, b, tol)
            zero = len(cg_history(A, b, np.zeros(b.size), inverse, tol=tol, maxiter=20 * side)) - 1
            for k in hops:
                fewest = fewest_iterations(reach, k)
                rows.append(dict(side=side, load=name, tol=tol, hops=k, reach=reach, zero_start=zero,
                                 fewest_possible=fewest, largest_saving=round(1 - fewest / zero, 4)))
    return rows


def filter_response(side: int, hops: int, variance: np.ndarray, emphasis: float) -> np.ndarray:
    """Frequency response of the best symmetric hops-local filter for 2D Poisson.

    variance is the prior variance of each sine mode of x. The filter minimises
    the expected squared error weighted by eigenvalue**(-emphasis), so -1 targets
    the residual, 0 the energy error and 1 the error norm. Larger values favour
    slow modes. Odd reflection at the boundary keeps the filter local and exact.
    """
    angle = np.pi * np.arange(1, side + 1) / (side + 1)
    symbol = 4.0 - 2.0 * np.cos(angle)[:, None] - 2.0 * np.cos(angle)[None, :]
    waves = np.cos(np.outer(np.arange(hops + 1), angle))
    basis = np.stack([(np.outer(waves[i], waves[j]) + np.outer(waves[j], waves[i])).ravel()
                      for i in range(hops + 1) for j in range(i + 1) if i + j <= hops], axis=1)
    # variance * symbol**(1 - emphasis) weights the relative error 1 - symbol * response.
    weight = np.sqrt(variance * symbol ** (1.0 - emphasis)).ravel()
    kernel = np.linalg.lstsq(basis * (symbol.ravel() * weight)[:, None], weight, rcond=1e-13)[0]
    return (basis @ kernel).reshape(side, side)


def typical_study(side: int, hops: list[int], seeds: int, tol: float) -> list[dict]:
    """Savings of the best local filters on random loads, choosing the emphasis per case.

    Picking the best emphasis after seeing the savings favours the local start.
    """
    A = poisson_matrix(side)
    inverse = jacobi_inverse(A)
    transform = lambda v: dstn(v.reshape(side, side), type=1, norm="ortho")
    mode = np.arange(1, side + 1)
    laplacian = np.pi**2 * (mode[:, None] ** 2 + mode[None, :] ** 2)
    symbol = 4.0 - 2.0 * np.cos(np.pi * mode / (side + 1))[:, None] - 2.0 * np.cos(np.pi * mode / (side + 1))[None, :]
    rows = []
    # Rough: independent unknowns. Smooth: a random-field load that is common in operator learning.
    for name, variance in (("rough", np.ones((side, side))), ("smooth", (laplacian + 49.0) ** -2.5 / symbol**2)):
        loads = [A @ transform(np.sqrt(variance) * np.random.default_rng(seed).standard_normal((side, side))).ravel()
                 for seed in range(seeds)]
        count = lambda b, start: len(cg_history(A, b, start, inverse, tol=tol, maxiter=40 * side)) - 1
        zero = [count(b, np.zeros(b.size)) for b in loads]
        for k in hops:
            saved = {}
            for emphasis in (-1, 0, 1, 2, 3):
                response = filter_response(side, k, variance, emphasis)
                saved[emphasis] = float(np.median([z - count(b, transform(response * transform(b)).ravel())
                                                   for b, z in zip(loads, zero)]))
            best = max(saved, key=saved.get)
            rows.append(dict(side=side, load=name, hops=k, zero_start=float(np.median(zero)), saved=saved[best],
                             emphasis=best, per_hop=round(saved[best] / (k + 1), 3), share=round(saved[best] / np.median(zero), 4)))
    return rows


def operator_study(name: str, A: sparse.csr_matrix, hops: list[int], seeds: int, tol: float) -> list[dict]:
    """Savings of the most accurate local guess, which knows A everywhere, on rough solutions."""
    inverse = jacobi_inverse(A)
    n = A.shape[0]
    count = lambda b, start: len(cg_history(A, b, start, inverse, tol=tol, maxiter=40 * n)) - 1
    loads = [A @ np.random.default_rng(seed).standard_normal(n) for seed in range(seeds)]
    zero = [count(b, np.zeros(n)) for b in loads]
    rows = []
    for k in hops:
        W = best_local_map(A, np.eye(n), k)
        saved = [z - count(b, W @ b) for b, z in zip(loads, zero)]
        rows.append(dict(operator=name, n=n, hops=k, zero_start=float(np.median(zero)), saved=float(np.median(saved)),
                         per_hop=round(float(np.median(saved)) / (k + 1), 3)))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grids", type=int, nargs="+", default=[32, 64])
    parser.add_argument("--hops", type=int, nargs="+", default=[-1, 7, 23])
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--typical", action="store_true", help="Test the best local filters on random loads instead.")
    parser.add_argument("--operators", nargs="*", help="Test the best local guess on these systems from eval.error_study.")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.operators:
        from eval.error_study import SYSTEMS, system
        split = {name: part for part, group in SYSTEMS.items() for name in group}
        rows = [row for name in args.operators
                for row in operator_study(name, system(split[name], name), args.hops, args.seeds, args.tol)]
    elif args.typical:
        rows = [row for side in args.grids for row in typical_study(side, args.hops, args.seeds, args.tol)]
    else:
        rows = study(args.grids, args.hops, args.tol)
    text = "".join(json.dumps(row) + "\n" for row in rows)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
