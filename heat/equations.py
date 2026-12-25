"""Random heat equations, as sequences of sparse systems.

    capacity * du/dt = div(k grad u) + source,   on a square of n x n cells.

One backward Euler step gives a symmetric positive definite system A x = b, where x is the
next temperature. A has five diagonals, stored as three n x n arrays:

    diag    the diagonal
    right   coupling of cell (i, j) to (i, j + 1), last column zero
    down    coupling of cell (i, j) to (i + 1, j), last row zero

Couplings are stored as positive numbers, so the matrix entries are their negatives.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

FAMILIES = {
    "uniform": "one material",
    "smooth": "conductivity varies smoothly",
    "two_materials": "two materials with a sharp border",
    "layers": "stacked layers",
    "inclusions": "many small discs in a background material",
    "channels": "thin conducting or insulating lines",
    "directional": "heat flows more easily in one direction",
    "temperature": "conductivity depends on temperature",
    "melting": "latent heat near a melting temperature",
    "moving": "a disc of another material moves through",
}
CHANGING = ("temperature", "melting", "moving")  # The matrix differs at every step.
# Equation numbers never overlap between splits. The test range is reserved and not used yet.
SPLITS = {"train": 0, "tune": 10_000_000, "val": 20_000_000, "test": 30_000_000}
STEPS = 6


@dataclass
class System:
    """One time step. previous and before are the last two temperatures."""
    diag: np.ndarray
    right: np.ndarray
    down: np.ndarray
    b: np.ndarray
    previous: np.ndarray
    before: np.ndarray
    x: np.ndarray | None = None

    def matrix(self) -> sparse.csr_matrix:
        n = self.diag.shape[0]
        right, down = -self.right.ravel()[:-1], -self.down.ravel()[:-n]
        return sparse.diags([down, right, self.diag.ravel(), right, down], [-n, -1, 0, 1, n], format="csr")


def smooth_field(n: int, length: float, rng, waves: int = 128) -> np.ndarray:
    """Random field with mean 0 and variance 1 that varies over the given length."""
    axis = (np.arange(n) + 0.5) / n
    rate = rng.standard_normal((2, waves)) / length
    phase = rng.uniform(0, 2 * np.pi, waves)
    rows = np.exp(1j * (np.outer(axis, rate[0]) + phase))
    columns = np.exp(1j * np.outer(rate[1], axis))
    return np.sqrt(2.0 / waves) * (rows @ columns).real


class Equation:
    """Everything is drawn from (split, number), so a pair always gives the same equation."""

    def __init__(self, split: str, number: int, n: int = 64, family: str | None = None):
        names = list(FAMILIES)
        self.n, self.number = n, number
        self.family = family or names[number % len(names)]
        self.rng = rng = np.random.default_rng([SPLITS[split] + number, names.index(self.family)])
        axis = (np.arange(n) + 0.5) / n
        self.row, self.column = np.meshgrid(axis, axis, indexing="ij")
        self.dt = 10 ** rng.uniform(-4, 0)
        self.contrast = 10 ** (rng.uniform(0.5, 3) * rng.choice([-1, 1]))
        self.k = self._material(rng)
        self.capacity = np.ones((n, n))
        # Each side is held at a temperature, loses heat to the air, or is insulated.
        self.sides = [(rng.choice(["fixed", "air", "insulated"]), rng.uniform(-1, 1), 10 ** rng.uniform(-1, 2)) for _ in range(4)]
        self.source_kind = rng.choice(["none", "steady", "switching", "moving"])
        self.source_size = 10 ** rng.uniform(-1, 1) / max(self.dt, 1e-2)
        self.source_shape = smooth_field(n, rng.uniform(0.1, 0.4), rng)
        self.path = rng.uniform(0.15, 0.85, (2, 2))
        self.radius = rng.uniform(0.08, 0.25)
        self.beta = rng.uniform(1, 4) * rng.choice([-1, 1])
        self.latent, self.melting_point = 10 ** rng.uniform(0.5, 2), rng.uniform(-0.5, 0.5)
        self.start = self._initial(rng)
        self.switch = rng.uniform(-1, 1, STEPS + 1)

    # Ingredients -----------------------------------------------------------------------------

    def _discs(self, rng, count, small, large) -> np.ndarray:
        inside = np.zeros((self.n, self.n), dtype=bool)
        for _ in range(count):
            r, c = rng.uniform(0, 1, 2)
            inside |= (self.row - r) ** 2 + (self.column - c) ** 2 < rng.uniform(small, large) ** 2
        return inside

    def _material(self, rng) -> tuple[np.ndarray, np.ndarray]:
        """Conductivity along rows and along columns."""
        n, one = self.n, np.ones((self.n, self.n))
        if self.family == "smooth":
            k = np.exp(rng.uniform(0.5, 2) * smooth_field(n, rng.uniform(0.05, 0.3), rng))
        elif self.family == "two_materials":
            k = np.where(smooth_field(n, rng.uniform(0.08, 0.25), rng) > 0, self.contrast, 1.0)
        elif self.family == "layers":
            edges = np.sort(rng.uniform(0, 1, rng.integers(2, 9)))
            values = 10 ** rng.uniform(-1.5, 1.5, edges.size + 1)
            k = values[np.searchsorted(edges, self.row if rng.random() < 0.5 else self.column)]
        elif self.family == "inclusions":
            k = np.where(self._discs(rng, rng.integers(5, 40), 0.02, 0.1), self.contrast, 1.0)
        elif self.family == "channels":
            level = smooth_field(n, rng.uniform(0.1, 0.3), rng)
            k = np.where(np.abs(level) < rng.uniform(0.1, 0.3), self.contrast, 1.0)
        elif self.family == "directional":
            ratio = 10 ** rng.uniform(0.5, 2)
            pair = (ratio * one, one)
            return pair if rng.random() < 0.5 else pair[::-1]
        else:
            k = one
        return k, k

    def _initial(self, rng) -> np.ndarray:
        kind = rng.choice(["smooth", "spots", "blocks"])
        if kind == "smooth":
            return smooth_field(self.n, rng.uniform(0.05, 0.4), rng)
        if kind == "spots":
            return self._discs(rng, rng.integers(1, 6), 0.05, 0.2).astype(float)
        return np.where(smooth_field(self.n, rng.uniform(0.1, 0.3), rng) > 0, 1.0, -1.0)

    def _disc_at(self, step: int, radius: float) -> np.ndarray:
        r, c = self.path[0] + step / STEPS * (self.path[1] - self.path[0])
        return (self.row - r) ** 2 + (self.column - c) ** 2 < radius**2

    def source(self, step: int) -> np.ndarray:
        if self.source_kind == "none":
            return np.zeros((self.n, self.n))
        if self.source_kind == "moving":
            return 10 * self.source_size * self._disc_at(step, 0.08)
        return self.source_size * self.source_shape * (self.switch[step] if self.source_kind == "switching" else 1.0)

    # Assembly --------------------------------------------------------------------------------

    def system(self, previous, before, step: int) -> System:
        """The system for one step. Material properties use the previous temperature, so A x = b stays linear."""
        n, (down_k, right_k), capacity = self.n, self.k, self.capacity
        if self.family == "temperature":
            down_k = right_k = np.exp(self.beta * np.clip(previous, -1, 1))
        elif self.family == "moving":
            down_k = right_k = np.where(self._disc_at(step, self.radius), self.contrast, 1.0)
        elif self.family == "melting":
            capacity = 1 + self.latent * np.exp(-((previous - self.melting_point) / 0.2) ** 2)
        scale = self.dt * n**2
        right, down = np.zeros((n, n)), np.zeros((n, n))
        # The harmonic mean keeps the heat flux continuous where the material changes.
        right[:, :-1] = scale * 2 * right_k[:, :-1] * right_k[:, 1:] / (right_k[:, :-1] + right_k[:, 1:])
        down[:-1] = scale * 2 * down_k[:-1] * down_k[1:] / (down_k[:-1] + down_k[1:])
        diag = capacity + right + down
        diag[:, 1:] += right[:, :-1]
        diag[1:] += down[:-1]
        b = capacity * previous + self.dt * self.source(step)
        edges = [(np.s_[0], down_k), (np.s_[-1], down_k), (np.s_[:, 0], right_k), (np.s_[:, -1], right_k)]
        for (cells, k), (kind, outside, exchange) in zip(edges, self.sides):
            if kind == "insulated":
                continue
            resistance = 0.5 / (n * k[cells]) + (1 / exchange if kind == "air" else 0.0)
            leak = self.dt * n / resistance
            diag[cells] += leak
            b[cells] += leak * outside
        return System(diag, right, down, b, previous, before)

    def solve(self, steps: int = STEPS) -> list[System]:
        """All steps with their exact solutions."""
        out, before, previous, factor = [], self.start, self.start, None
        for step in range(1, steps + 1):
            system = self.system(previous, before, step)
            if factor is None or self.family in CHANGING:
                factor = spla.splu(system.matrix().tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                                   options={"SymmetricMode": True}).solve
            system.x = factor(system.b.ravel()).reshape(self.n, self.n)
            before, previous = previous, system.x
            out.append(system)
        return out
