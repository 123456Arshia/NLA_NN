"""Heat flow through composite materials in 3D: the same family as composite.problems, on a cube.

A = I + dt L from backward Euler and seven-point finite volumes. The arrays are padded by one cell on every side.
d is the diagonal. x, y and z are the couplings to the next cell along the last, middle and first axis, stored positive.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter

PATTERNS = ("spheres", "fibres", "laminate", "grains", "blobs")
HELD_OUT = "mesh"
SPLITS = {"train": 500_000_000, "val": 600_000_000, "test": 700_000_000, "pattern": 800_000_000, "size": 900_000_000}
INNER = np.s_[1:-1, 1:-1, 1:-1]


def smooth_field(n: int, length: float, rng) -> np.ndarray:
    """A random field with zero mean and unit variance. length is a fraction of the side."""
    field = gaussian_filter(rng.standard_normal((n, n, n)), length * n, mode="nearest", truncate=3)
    return (field - field.mean()) / field.std()


@dataclass
class Problem:
    d: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    loads: np.ndarray
    start: np.ndarray
    k: np.ndarray
    dt: float
    contrast: float
    pattern: str
    period: np.ndarray
    phase: np.ndarray

    def amplitude(self, steps: int) -> np.ndarray:
        """One row per time step, one column per load."""
        return np.sin(2 * np.pi * np.arange(1, steps + 1)[:, None] / self.period + self.phase)

    def matrix(self) -> sparse.csr_matrix:
        n = self.k.shape[0]
        parts, offsets = [self.d[INNER].ravel()], [0]
        for coupling, step in ((self.x, 1), (self.y, n), (self.z, n * n)):
            v = -coupling[INNER].ravel()[:-step]
            parts += [v, v]
            offsets += [step, -step]
        A = sparse.diags(parts, offsets, format="csr")
        A.eliminate_zeros()
        return A


def rods(n: int, count: int, radius, direction, rng) -> np.ndarray:
    """Straight round rods through random points. direction() gives the unit vector of each."""
    axis = (np.arange(n) + 0.5) / n
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1)
    inside = np.zeros((n, n, n), dtype=bool)
    for _ in range(count):
        gap, u = grid - rng.uniform(0, 1, 3), direction()
        inside |= (gap**2).sum(-1) - (gap @ u) ** 2 < radius() ** 2
    return inside


def layout(pattern: str, n: int, rng) -> np.ndarray:
    """False for the background and True for the second material. Lengths are fractions of the side."""
    axis = (np.arange(n) + 0.5) / n
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")

    def unit(v):
        return v / np.linalg.norm(v)

    if pattern == "spheres":
        inside = np.zeros((n, n, n), dtype=bool)
        radius = rng.uniform(0.05, 0.14)
        for _ in range(int(rng.uniform(0.2, 0.7) / (4 / 3 * np.pi * radius**3))):
            r = radius * rng.uniform(0.7, 1.2)
            centre = rng.uniform(0, 1, 3)
            low, high = np.maximum(((centre - r) * n).astype(int), 0), np.minimum(((centre + r) * n).astype(int) + 2, n)
            box = tuple(slice(a, b) for a, b in zip(low, high))
            inside[box] |= (z[box] - centre[0]) ** 2 + (y[box] - centre[1]) ** 2 + (x[box] - centre[2]) ** 2 < r * r
        return inside
    if pattern == "fibres":
        main, radius = unit(rng.standard_normal(3)), rng.uniform(0.03, 0.08)
        if rng.random() < 0.4:
            main = np.eye(3)[rng.integers(3)]
        count = int(rng.uniform(0.2, 0.7) / (np.pi * radius**2))
        return rods(n, count, lambda: radius * rng.uniform(0.7, 1.2), lambda: unit(main + rng.normal(0, 0.15, 3)), rng)
    if pattern == "laminate":
        normal = np.eye(3)[rng.integers(3)] if rng.random() < 0.6 else unit(rng.standard_normal(3))
        depth = (z * normal[0] + y * normal[1] + x * normal[2]) / rng.uniform(0.06, 0.25) + rng.uniform(0, 2)
        return depth % 1 < rng.uniform(0.25, 0.75)
    if pattern == "grains":
        from scipy.spatial import cKDTree
        points = rng.uniform(0, 1, (rng.integers(40, 600), 3))
        owner = cKDTree(points).query(np.stack([z.ravel(), y.ravel(), x.ravel()], 1))[1].reshape(n, n, n)
        return (rng.uniform(0, 1, len(points)) < rng.uniform(0.3, 0.7))[owner]
    if pattern == "blobs":
        return smooth_field(n, rng.uniform(0.04, 0.1), rng) > rng.uniform(-0.6, 0.6)
    if pattern == "mesh":
        return rods(n, int(rng.integers(20, 80)), lambda: rng.uniform(0.01, 0.025), lambda: unit(rng.standard_normal(3)), rng)
    raise ValueError(pattern)


def make(split: str, number: int, n: int = 64, window: int | None = None) -> Problem:
    """The pair (split, number) fixes the problem, for a given n. window cuts a smaller cube out of the layout."""
    rng = np.random.default_rng([SPLITS[split] + number, 7])
    pattern = HELD_OUT if split == "pattern" else PATTERNS[number % len(PATTERNS)]
    inside = layout(pattern, n, rng)
    contrast = 10 ** rng.uniform(2, 6)
    low, high = 1 / contrast, 1.0
    k = np.where(inside, high, low) if rng.random() < 0.5 else np.where(inside, low, high)
    if rng.random() < 0.3:  # A third material in some places.
        k = np.where(layout("blobs", n, rng) & inside, contrast ** -rng.uniform(0.2, 0.8), k)
    dt = 10 ** rng.uniform(-3, 0)
    scale = dt * n**2
    if window:
        a, b, c = rng.integers(0, n - window + 1, 3)
        k = k[a:a + window, b:b + window, c:c + window]
        n = window
    d, couplings = np.ones((n, n, n)), []
    for a in range(3):
        first, second = (tuple(part if b == a else slice(None) for b in range(3)) for part in (slice(None, -1), slice(1, None)))
        c = np.zeros((n, n, n))
        # The harmonic mean keeps the heat flux continuous where the material changes.
        c[first] = scale * 2 * k[first] * k[second] / (k[first] + k[second])
        d += c
        d[second] += c[first]
        couplings.append(c)
    sides = np.zeros((n, n, n))
    for a in range(3):
        for end in (0, -1):
            if rng.random() < 0.5:
                face = tuple(end if b == a else slice(None) for b in range(3))
                leak = 2 * scale * k[face]
                d[face] += leak
                sides[face] += leak * rng.uniform(-1, 1)
    loads = [sides]
    for _ in range(2):
        shape = smooth_field(n, rng.uniform(0.1, 0.3), rng) if rng.random() < 0.5 else 5.0 * layout("spheres", n, rng)
        loads.append(10 ** rng.uniform(-2, 0) * shape)
    z, y, x = couplings
    return Problem(*(np.pad(v, 1) for v in (d, x, y, z)), np.array([np.pad(v, 1) for v in loads]),
                   np.pad(smooth_field(n, rng.uniform(0.05, 0.3), rng), 1), k, dt, contrast, pattern,
                   rng.uniform(20, 200, 3), rng.uniform(0, 2 * np.pi, 3))
