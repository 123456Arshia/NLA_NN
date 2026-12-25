"""Heat flow in random composite materials.

    u_t = div(k grad u) + f,   backward Euler, fixed k and time step, so A = I + dt L never changes.

A is kept as three padded arrays (diagonal, coupling to the right, coupling downwards), as in heat.fast.
The right-hand side of step t is  previous + sum_j amplitude[t, j] * loads[j].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from heat.equations import smooth_field
from heat.fast import pad

PATTERNS = ("discs", "ellipses", "laminate", "grains", "blobs")
HELD_OUT = "mesh"
# Seeds never overlap between splits.
SPLITS = {"train": 0, "val": 100_000_000, "test": 200_000_000, "pattern": 300_000_000, "size": 400_000_000}


@dataclass
class Problem:
    d: np.ndarray
    e: np.ndarray
    s: np.ndarray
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
        inner = np.s_[1:-1, 1:-1]
        d, e, s = self.d[inner], self.e[inner], self.s[inner]
        n = d.shape[0]
        right, down = -e.ravel()[:-1], -s.ravel()[:-n]
        A = sparse.diags([down, right, d.ravel(), right, down], [-n, -1, 0, 1, n], format="csr")
        A.eliminate_zeros()
        return A


def layout(pattern: str, n: int, rng) -> np.ndarray:
    """0 for the background and 1 for the second material. Lengths are fractions of the side."""
    axis = (np.arange(n) + 0.5) / n
    y, x = np.meshgrid(axis, axis, indexing="ij")
    inside = np.zeros((n, n), dtype=bool)
    if pattern == "discs":
        radius = rng.uniform(0.02, 0.08)
        for _ in range(int(rng.uniform(0.2, 0.7) / (np.pi * radius**2))):
            a, b = rng.uniform(0, 1, 2)
            inside |= (y - a) ** 2 + (x - b) ** 2 < (radius * rng.uniform(0.7, 1.2)) ** 2
    elif pattern == "ellipses":
        long, ratio, main = rng.uniform(0.06, 0.2), rng.uniform(0.15, 0.4), rng.uniform(0, np.pi)
        for _ in range(int(rng.uniform(0.2, 0.7) / (np.pi * long**2 * ratio))):
            a, b, angle = *rng.uniform(0, 1, 2), main + rng.normal(0, 0.4)
            u = (y - a) * np.sin(angle) + (x - b) * np.cos(angle)
            v = (y - a) * np.cos(angle) - (x - b) * np.sin(angle)
            inside |= (u / long) ** 2 + (v / (ratio * long)) ** 2 < 1
    elif pattern == "laminate":
        angle, width = rng.choice([0, np.pi / 2, rng.uniform(0, np.pi)]), rng.uniform(0.02, 0.12)
        depth = (y * np.sin(angle) + x * np.cos(angle)) / width + rng.uniform(0, 2)
        inside = depth % 1 < rng.uniform(0.25, 0.75)
    elif pattern == "grains":
        points = rng.uniform(0, 1, (rng.integers(30, 400), 2))
        from scipy.spatial import cKDTree
        owner = cKDTree(points).query(np.stack([y.ravel(), x.ravel()], 1))[1].reshape(n, n)
        inside = (rng.uniform(0, 1, len(points)) < rng.uniform(0.3, 0.7))[owner]
    elif pattern == "blobs":
        field = smooth_field(n, rng.uniform(0.02, 0.08), rng)
        inside = field > rng.uniform(-0.6, 0.6)
    elif pattern == "mesh":
        for _ in range(rng.integers(10, 50)):
            a, b, angle = *rng.uniform(0, 1, 2), rng.uniform(0, np.pi)
            inside |= np.abs((y - a) * np.cos(angle) - (x - b) * np.sin(angle)) < rng.uniform(0.003, 0.012)
    return inside


def make(split: str, number: int, n: int = 256, window: int | None = None) -> Problem:
    """The pair (split, number) fixes the problem. window cuts a smaller square out of the n x n layout."""
    rng = np.random.default_rng([SPLITS[split] + number, 7])
    pattern = HELD_OUT if split == "pattern" else PATTERNS[number % len(PATTERNS)]
    inside = layout(pattern, n, rng)
    contrast = 10 ** rng.uniform(2, 6)
    low, high = 1 / contrast, 1.0
    k = np.where(inside, high, low) if rng.random() < 0.5 else np.where(inside, low, high)
    if rng.random() < 0.3:  # A third material in some places.
        k = np.where(layout("blobs", n, rng) & inside, contrast ** -rng.uniform(0.2, 0.8), k)
    dt = 10 ** rng.uniform(-3, 0)
    if window:
        a, b = rng.integers(0, n - window + 1, 2)
        k = k[a:a + window, b:b + window]
    size = k.shape[0]
    scale = dt * n**2
    e, s = np.zeros((size, size)), np.zeros((size, size))
    # The harmonic mean keeps the heat flux continuous where the material changes.
    e[:, :-1] = scale * 2 * k[:, :-1] * k[:, 1:] / (k[:, :-1] + k[:, 1:])
    s[:-1] = scale * 2 * k[:-1] * k[1:] / (k[:-1] + k[1:])
    d = 1.0 + e + s
    d[:, 1:] += e[:, :-1]
    d[1:] += s[:-1]
    sides = np.zeros((size, size))
    for cells in (np.s_[0], np.s_[-1], np.s_[:, 0], np.s_[:, -1]):
        if rng.random() < 0.5:
            leak = 2 * scale * k[cells]
            d[cells] += leak
            sides[cells] += leak * rng.uniform(-1, 1)
    loads = [sides]
    for _ in range(2):
        shape = smooth_field(size, rng.uniform(0.1, 0.4), rng) if rng.random() < 0.5 else 5.0 * layout("discs", size, rng)
        loads.append(10 ** rng.uniform(-2, 0) * shape)
    return Problem(pad(d), pad(e), pad(s), np.array([pad(v) for v in loads]), pad(smooth_field(size, rng.uniform(0.05, 0.4), rng)), k, dt,
                   contrast, pattern, rng.uniform(20, 200, 3), rng.uniform(0, 2 * np.pi, 3))
