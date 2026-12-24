"""Problem families for the training dataset. docs/dataset.md describes each one.

A family draws one random matrix of roughly the requested size and says where
its unknowns sit, so that smooth and localised loads can be built the same way
for every family. Everything follows from the random generator it receives.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy import sparse
from scipy.spatial import Delaunay, cKDTree

from . import pde_operators as pde


@dataclass
class Problem:
    A: sparse.csr_matrix
    spd: bool
    points: np.ndarray                      # One row of coordinates in the unit box per unknown.
    parameters: dict = field(default_factory=dict)
    component: Optional[np.ndarray] = None  # Which physical field each unknown belongs to.
    forced: Optional[np.ndarray] = None     # Unknowns whose equations may carry a load. All by default.
    sequence: Optional[Callable[[np.random.Generator, Callable, int], tuple[np.ndarray, np.ndarray]]] = None


def log_uniform(rng, low: float, high: float) -> float:
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def grid_shape(rng, unknowns: int, dimensions: int, stretch: float = 2.0) -> tuple[int, ...]:
    """A box with about the requested number of points and sides within the given ratio, longest first."""
    sides = np.exp(rng.uniform(-0.5, 0.5, dimensions) * np.log(stretch))
    sides *= (unknowns / np.prod(sides)) ** (1.0 / dimensions)
    return tuple(sorted((max(3, int(round(s))) for s in sides), reverse=True))


def grid_coordinates(shape) -> np.ndarray:
    return np.stack([axis.ravel() for axis in pde.grid_points(shape)], axis=1)


def jump_field(rng, shape, contrast: float, inclusions: int) -> np.ndarray:
    """Boxes and balls of a second material inside a uniform background, at every grid and boundary point."""
    axes = np.meshgrid(*[np.linspace(0, 1, n + 2) for n in shape], indexing="ij")
    inside = np.zeros(axes[0].shape, dtype=bool)
    for _ in range(inclusions):
        centre, size = rng.uniform(0, 1, len(shape)), rng.uniform(0.05, 0.25, len(shape))
        scaled = [(x - c) / s for x, c, s in zip(axes, centre, size)]
        inside |= sum(v**2 for v in scaled) < 1 if rng.random() < 0.5 else np.all([np.abs(v) < 1 for v in scaled], axis=0)
    return np.where(inside, contrast, 1.0)


def channel_field(rng, shape, contrast: float) -> np.ndarray:
    """Two materials divided by the sign of a smooth random field, as in common Darcy benchmarks."""
    smooth = np.log(pde.lognormal_field(shape, correlation=log_uniform(rng, 0.05, 0.3), log_std=1.0, rng=rng))
    return np.where(smooth > np.median(smooth), contrast, 1.0)


# Families -------------------------------------------------------------------

def poisson(rng, unknowns, split):
    """-lap(u) + c u on boxes. Without the c term, each grid shape is reserved for one split."""
    dimensions = 2 if rng.random() < 0.7 else 3
    reaction = 0.0 if rng.random() < 0.5 else log_uniform(rng, 1.0, 1000.0)
    allowed = {"train": range(8), "val": (8,), "test": (9,)}.get(split, range(10))
    while True:
        shape = grid_shape(rng, unknowns, dimensions, 3.0)
        if reaction or sum(k * n for k, n in zip((1, 3, 7), shape)) % 10 in allowed:
            break
    A = pde.diffusion(shape) + reaction * sparse.identity(int(np.prod(shape)), format="csr")
    return Problem(sparse.csr_matrix(A), True, grid_coordinates(shape), dict(shape=shape, reaction=reaction))


def anisotropic(rng, unknowns, split):
    """Diffusion much stronger along some axes than others."""
    dimensions = 2 if rng.random() < 0.7 else 3
    shape = grid_shape(rng, unknowns, dimensions)
    scale = [1.0] + [log_uniform(rng, 1e-3, 1.0) for _ in shape[1:]]
    scale = [float(v) for v in rng.permutation(scale)]
    return Problem(pde.diffusion(shape, axis_scale=scale), True, grid_coordinates(shape), dict(shape=shape, axis_scale=scale))


def darcy_smooth(rng, unknowns, split):
    """Flow through a material whose permeability varies smoothly, up to strongly."""
    shape = grid_shape(rng, unknowns, 2)
    correlation, spread = log_uniform(rng, 0.05, 0.5), float(rng.uniform(0.5, 3.0))
    field = pde.lognormal_field(shape, correlation=correlation, log_std=spread, rng=rng)
    return Problem(pde.diffusion(shape, field), True, grid_coordinates(shape),
                   dict(shape=shape, correlation=correlation, log_std=spread))


def darcy_jump(rng, unknowns, split):
    """Flow through two materials with a sharp boundary between them."""
    shape = grid_shape(rng, unknowns, 2)
    contrast = log_uniform(rng, 3.0, 1e4) ** (1 if rng.random() < 0.5 else -1)
    channels = bool(rng.random() < 0.5)
    field = channel_field(rng, shape, contrast) if channels else jump_field(rng, shape, contrast, int(rng.integers(3, 15)))
    return Problem(pde.diffusion(shape, field), True, grid_coordinates(shape),
                   dict(shape=shape, contrast=contrast, layout="channels" if channels else "inclusions"))


def diffusion_3d(rng, unknowns, split):
    """Three-dimensional diffusion with smooth or jumping coefficients."""
    shape = grid_shape(rng, unknowns, 3)
    smooth = bool(rng.random() < 0.5)
    if smooth:
        spread = float(rng.uniform(0.5, 2.5))
        field, detail = pde.lognormal_field(shape, correlation=log_uniform(rng, 0.1, 0.5), log_std=spread, rng=rng), dict(log_std=spread)
    else:
        contrast = log_uniform(rng, 3.0, 1e4) ** (1 if rng.random() < 0.5 else -1)
        field, detail = jump_field(rng, shape, contrast, int(rng.integers(3, 12))), dict(contrast=contrast)
    return Problem(pde.diffusion(shape, field), True, grid_coordinates(shape), dict(shape=shape, smooth=smooth, **detail))


def convection_diffusion(rng, unknowns, split):
    """Transport by a uniform, rotating or shearing flow. Nonsymmetric."""
    dimensions = 2 if rng.random() < 0.7 else 3
    shape = grid_shape(rng, unknowns, dimensions)
    peclet = log_uniform(rng, 1.0, 1000.0)  # |v| over nu on the unit box.
    scheme = "upwind" if rng.random() < 0.5 else "fitted"
    kind = str(rng.choice(["uniform", "rotating", "shear"]))
    direction = rng.standard_normal(dimensions)
    direction /= np.linalg.norm(direction)
    if kind == "uniform":
        velocity = tuple(float(v) for v in direction)
    elif kind == "rotating":
        turn = 1.0 if rng.random() < 0.5 else -1.0
        velocity = lambda *x: [2 * turn * (x[1] - 0.5), 2 * turn * (0.5 - x[0])] + [0 * x[0]] * (dimensions - 2)
    else:
        turn = 1.0 if rng.random() < 0.5 else -1.0
        velocity = lambda *x: [4 * turn * x[1] * (1 - x[1])] + [0 * x[0]] * (dimensions - 1)
    A = pde.convection_diffusion(shape, 1.0 / peclet, velocity, scheme)
    return Problem(A, False, grid_coordinates(shape), dict(shape=shape, peclet=peclet, scheme=scheme, flow=kind))


def elasticity(rng, unknowns, split):
    """A clamped elastic plate, uniform or with stiff and soft regions. Two unknowns per point."""
    shape = grid_shape(rng, unknowns / 2, 2)
    ratio, contrast = float(rng.uniform(0.0, 0.45)), log_uniform(rng, 1.0, 1000.0)
    elements = (shape[0] + 1, shape[1] + 1)
    modulus = jump_field(rng, (elements[0] - 2, elements[1] - 2), contrast, int(rng.integers(2, 10)))
    points = np.repeat(grid_coordinates(shape), 2, axis=0)
    return Problem(pde.elasticity(shape, ratio, modulus=modulus), True, points,
                   dict(shape=shape, poisson_ratio=ratio, contrast=contrast), component=np.tile([0, 1], len(points) // 2))


def heat_sequence(rng, unknowns, split):
    """Implicit time steps of the heat equation. The loads of one matrix are consecutive steps."""
    shape = grid_shape(rng, unknowns, 2)
    step = log_uniform(rng, 1e-4, 1e-1)
    field = pde.lognormal_field(shape, correlation=log_uniform(rng, 0.1, 0.5), log_std=float(rng.uniform(0, 1.5)), rng=rng)
    n = int(np.prod(shape))
    A = sparse.csr_matrix(sparse.identity(n) / step + pde.diffusion(shape, field))
    points = grid_coordinates(shape)

    def sequence(rng, solve, count):
        """The source moves and pulses slowly. Early steps are discarded so the start does not dominate."""
        centre, drift = rng.uniform(0.3, 0.7, 2), rng.uniform(-0.01, 0.01, 2)
        width, rate = rng.uniform(0.05, 0.2), rng.uniform(0.05, 0.3)
        u, loads, solutions = smooth_values(rng, points, 0.3), [], []
        for t in range(count + 5):
            distance = np.sum((points - centre - t * drift) ** 2, axis=1)
            b = u / step + 100.0 * (1 + 0.5 * np.sin(rate * t)) * np.exp(-distance / (2 * width**2))
            u = solve(b)
            loads.append(b)
            solutions.append(u)
        return np.stack(loads[5:], axis=1), np.stack(solutions[5:], axis=1)

    return Problem(A, True, points, dict(shape=shape, time_step=step), sequence=sequence)


def helmholtz(rng, unknowns, split):
    """Waves in a box, -lap(u) - k^2 u. Symmetric but indefinite, with at least ten points per wavelength."""
    shape = grid_shape(rng, unknowns, 2, 1.5)
    wavenumber = float(rng.uniform(5.0, max(6.0, 2 * np.pi * (min(shape) + 1) / 10)))
    A = pde.diffusion(shape) - wavenumber**2 * sparse.identity(int(np.prod(shape)), format="csr")
    return Problem(sparse.csr_matrix(A), False, grid_coordinates(shape), dict(shape=shape, wavenumber=wavenumber))


def stokes(rng, unknowns, split):
    """Slow viscous flow in a closed box on a staggered grid. A symmetric indefinite saddle-point system."""
    nx, ny = grid_shape(rng, unknowns / 3, 2)
    hx, hy, viscosity = 1.0 / nx, 1.0 / ny, log_uniform(rng, 0.01, 1.0)

    def second_difference(n, h, on_wall):
        # Velocities normal to a wall have a node on it. Tangential ones sit half a cell away.
        main = np.full(n, 2.0)
        if not on_wall:
            main[[0, -1]] = 3.0
        return sparse.diags([-np.ones(n - 1), main, -np.ones(n - 1)], [-1, 0, 1]) / h**2

    def difference(n, h):
        return sparse.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n)) / h

    eye = sparse.identity
    U = viscosity * (sparse.kron(second_difference(nx - 1, hx, True), eye(ny)) + sparse.kron(eye(nx - 1), second_difference(ny, hy, False)))
    V = viscosity * (sparse.kron(second_difference(nx, hx, False), eye(ny - 1)) + sparse.kron(eye(nx), second_difference(ny - 1, hy, True)))
    G = sparse.vstack([sparse.kron(difference(nx, hx), eye(ny)), sparse.kron(eye(nx), difference(ny, hy))])
    # A tiny pressure term fixes the pressure's free constant.
    A = sparse.bmat([[sparse.block_diag([U, V]), G], [G.T, -1e-6 / viscosity * eye(nx * ny)]], format="csr")
    A.eliminate_zeros()
    A.sort_indices()
    centre_x, centre_y = (np.arange(nx) + 0.5) * hx, (np.arange(ny) + 0.5) * hy
    face_x, face_y = np.arange(1, nx) * hx, np.arange(1, ny) * hy
    points = np.concatenate([np.stack([g.ravel() for g in np.meshgrid(a, b, indexing="ij")], axis=1)
                             for a, b in ((face_x, centre_y), (centre_x, face_y), (centre_x, centre_y))])
    component = np.repeat([0, 1, 2], [(nx - 1) * ny, nx * (ny - 1), nx * ny])
    return Problem(A, False, points, dict(shape=(nx, ny), viscosity=viscosity), component=component, forced=component < 2)


def unstructured(rng, unknowns, split):
    """Diffusion with linear elements on a random triangle mesh of a square, an L or a square with a hole."""
    domain = str(rng.choice(["square", "l_shape", "hole"]))
    area = {"square": 1.0, "l_shape": 0.75, "hole": 1 - np.pi * 0.04}[domain]
    side = max(8, int(round(np.sqrt(unknowns / area))) + 2)
    lattice = np.stack(np.meshgrid(*[np.linspace(0, 1, side)] * 2, indexing="ij"), axis=-1).reshape(-1, 2)
    inner = np.all((lattice > 1e-9) & (lattice < 1 - 1e-9), axis=1)
    points = lattice + inner[:, None] * rng.uniform(-0.3, 0.3, lattice.shape) / (side - 1)
    keep = {"square": lambda q: np.ones(len(q), dtype=bool),
            "l_shape": lambda q: ~((q[:, 0] > 0.5) & (q[:, 1] > 0.5)),
            "hole": lambda q: np.sum((q - 0.5) ** 2, axis=1) > 0.04}[domain]
    triangles = Delaunay(points).simplices
    triangles = triangles[keep(points[triangles].mean(axis=1))]
    corners = points[triangles]
    edges = np.stack([corners[:, 2] - corners[:, 1], corners[:, 0] - corners[:, 2], corners[:, 1] - corners[:, 0]], axis=1)
    double_area = np.abs(edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0])
    good = double_area > 1e-12
    triangles, edges, double_area, corners = triangles[good], edges[good], double_area[good], corners[good]
    spread = float(rng.uniform(0.0, 2.0))
    coefficient = np.exp(spread * smooth_values(rng, corners.mean(axis=1), log_uniform(rng, 0.1, 0.5)))
    local = coefficient[:, None, None] * np.einsum("tid,tjd->tij", edges, edges) / (2 * double_area)[:, None, None]
    n = len(points)
    A = sparse.csr_matrix((local.ravel(), (np.repeat(triangles, 3, axis=1).ravel(), np.tile(triangles, (1, 3)).ravel())), shape=(n, n))
    # Boundary edges belong to one triangle only. Their points carry the zero boundary value.
    pairs = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    unique, count = np.unique(pairs, axis=0, return_counts=True)
    free = np.zeros(n, dtype=bool)
    free[np.unique(triangles)] = True
    free[np.unique(unique[count == 1])] = False
    A = A[free][:, free]
    A = sparse.csr_matrix((A + A.T) / 2)
    A.sort_indices()
    return Problem(A, True, points[free], dict(domain=domain, log_std=spread))


def resistor_network(rng, unknowns, split):
    """Voltages in a random network of resistors with a few connections to ground."""
    n = int(unknowns)
    points = rng.uniform(0, 1, (n, 2))
    near = cKDTree(points).query(points, k=int(rng.integers(4, 9)))[1][:, 1:]
    order = np.argsort(points[:, 0], kind="stable")
    shortcuts = float(rng.choice([0.0, 0.01, 0.05]))
    pairs = np.sort(np.concatenate([
        np.stack([np.repeat(np.arange(n), near.shape[1]), near.ravel()], axis=1),
        np.stack([order[:-1], order[1:]], axis=1),  # A chain that keeps the network connected.
        rng.integers(0, n, (int(shortcuts * n), 2)),
    ]), axis=1)
    pairs = np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0)
    spread = float(rng.uniform(0.0, 2.0))
    conductance = np.exp(spread * rng.standard_normal(len(pairs)))
    W = sparse.csr_matrix((conductance, (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    W = W + W.T
    ground = np.zeros(n)
    ground[rng.choice(n, max(1, n // 100), replace=False)] = 1.0
    A = sparse.csr_matrix(sparse.diags(np.asarray(W.sum(axis=1)).ravel() + ground) - W)
    A.sort_indices()
    return Problem(A, True, points, dict(shortcuts=shortcuts, log_std=spread, neighbours=int(near.shape[1])))


FAMILIES: dict[str, Callable[..., Problem]] = {f.__name__: f for f in (
    poisson, anisotropic, darcy_smooth, darcy_jump, diffusion_3d, convection_diffusion,
    elasticity, heat_sequence, helmholtz, stokes, unstructured, resistor_network)}


# Loads ----------------------------------------------------------------------

def smooth_values(rng, points: np.ndarray, correlation: float, waves: int = 128) -> np.ndarray:
    """A unit-variance random field with the given correlation length, evaluated at any points."""
    frequency = rng.standard_normal((waves, points.shape[1])) / correlation
    phase = rng.uniform(0, 2 * np.pi, waves)
    total = np.zeros(len(points))
    for w, p in zip(frequency, phase):
        total += np.cos(points @ w + p)
    return total * np.sqrt(2.0 / waves)


LOADS = ("smooth", "smooth", "smooth", "localised", "localised", "uniform", "rough", "rough")


def make_load(kind: str, problem: Problem, rng) -> np.ndarray:
    """One right-hand side. Each physical field gets its own independent values."""
    n = problem.A.shape[0]
    if kind == "rough":
        return problem.A @ rng.standard_normal(n)
    component = np.zeros(n, dtype=int) if problem.component is None else problem.component
    b = np.zeros(n)
    for c in np.unique(component):
        where = component == c
        points = problem.points[where]
        if kind == "smooth":
            b[where] = smooth_values(rng, points, log_uniform(rng, 0.05, 0.5))
        elif kind == "localised":
            for _ in range(int(rng.integers(1, 5))):
                width = log_uniform(rng, 0.02, 0.1)
                distance = np.sum((points - rng.uniform(0, 1, points.shape[1])) ** 2, axis=1)
                b[where] += rng.standard_normal() * np.exp(-distance / (2 * width**2))
        elif kind == "uniform":
            b[where] = rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 2.0)
        else:
            raise ValueError(f"Unknown load: {kind}")
    if problem.forced is not None:
        b[~problem.forced] = 0.0
    return b
