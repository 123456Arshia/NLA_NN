"""Matrices, loads and splits for the win test. Every matrix is symmetric positive definite.

`diffusion` and `lognormal_field` are shortened copies of the functions in the
archived repository's datasets/pde_operators.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.fft import dstn

FAMILIES = ("poisson_2d", "smooth_2d", "jump_2d", "smooth_3d")
# Seeds never overlap, so no matrix is shared. The test range is reserved and not used here.
SPLITS = {"train": 10_000, "tune": 20_000, "val": 30_000, "test": 40_000}


@dataclass
class Problem:
    A: sparse.csr_matrix
    shape: tuple[int, ...]
    name: str


def diffusion(nodal: np.ndarray) -> sparse.csr_matrix:
    """-div(k grad u) with zero boundary values. nodal holds k at interior and boundary points."""
    shape = tuple(n - 2 for n in nodal.shape)
    n = int(np.prod(shape))
    index = np.arange(n, dtype=np.int32).reshape(shape)
    diagonal, rows, cols, values = np.zeros(shape), [], [], []
    for axis, count in enumerate(shape):
        inner = tuple(slice(None) if d == axis else slice(1, -1) for d in range(len(shape)))
        line = np.moveaxis(nodal[inner], axis, 0)
        # The harmonic mean keeps the flux continuous where k jumps.
        flux = 2.0 * line[:-1] * line[1:] / (line[:-1] + line[1:]) * (count + 1) ** 2
        diagonal += np.moveaxis(flux[:-1] + flux[1:], 0, axis)
        ids = np.moveaxis(index, axis, 0)
        i, j, v = ids[:-1].ravel(), ids[1:].ravel(), -flux[1:-1].ravel()
        rows += [i, j]
        cols += [j, i]
        values += [v, v]
    rows.append(index.ravel())
    cols.append(index.ravel())
    values.append(diagonal.ravel())
    A = sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    A.sort_indices()
    return A


def lognormal_field(shape, correlation: float, log_std: float, rng, waves: int = 256) -> np.ndarray:
    """exp(log_std * g) for a smooth unit-variance random field g, at interior and boundary points."""
    axes = [np.linspace(0, 1, n + 2) for n in shape]
    total = np.zeros([a.size for a in axes])
    for k, phase in zip(rng.standard_normal((waves, len(shape))) / correlation, rng.uniform(0, 2 * np.pi, waves)):
        wave = np.exp(1j * phase)
        for d, (axis, rate) in enumerate(zip(axes, k)):
            wave = wave * np.exp(1j * rate * axis).reshape([-1 if e == d else 1 for e in range(len(shape))])
        total += wave.real
    return np.exp(log_std * np.sqrt(2.0 / waves) * total)


def make_problem(family: str, side: int, split: str, number: int) -> Problem:
    rng = np.random.default_rng([SPLITS[split] + number, FAMILIES.index(family)])
    shape = (side,) * (3 if family.endswith("3d") else 2)
    if family == "poisson_2d":
        field = np.ones([n + 2 for n in shape])
    elif family == "jump_2d":
        # Two materials divided by a smooth random curve, as in common Darcy benchmarks.
        g = np.log(lognormal_field(shape, rng.uniform(0.08, 0.2), 1.0, rng))
        field = np.where(g > np.median(g), 10 ** rng.uniform(1, 3), 1.0)
    else:
        field = lognormal_field(shape, rng.uniform(0.1, 0.3), rng.uniform(0.5, 1.5), rng)
    return Problem(diffusion(field), shape, f"{family}-{side}-{split}-{number}")


def frequencies(shape) -> np.ndarray:
    return sum(np.pi**2 * np.arange(1, n + 1).reshape([-1 if e == d else 1 for e in range(len(shape))]) ** 2
               for d, n in enumerate(shape))


def smooth_vector(shape, rng) -> np.ndarray:
    """Random field with covariance (49 - laplacian)^-2.5, a usual operator-learning load."""
    noise = rng.standard_normal(shape)
    return dstn((frequencies(shape) + 49.0) ** -1.25 * noise, type=1, norm="ortho").ravel()


def make_load(problem: Problem, number: int = 0) -> np.ndarray:
    rng = np.random.default_rng([abs(hash_name(problem.name)), number])
    b = smooth_vector(problem.shape, rng)
    return b / np.linalg.norm(b)


def hash_name(name: str) -> int:
    value = 0
    for c in name.encode():
        value = (value * 257 + c) % (2**31 - 1)
    return value
