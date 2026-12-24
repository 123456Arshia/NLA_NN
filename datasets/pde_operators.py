"""Finite-difference and finite-element operators for new experiments.

These replace the convection-diffusion and variable-coefficient Poisson
generators, which are kept unchanged because the archived benchmark uses them.
All problems live on the unit box with zero Dirichlet values on its boundary.
A grid of shape (n0, n1, ...) holds the interior points, so the spacing along
an axis with n points is 1/(n + 1). Unknowns are ordered with the last axis
varying fastest.
"""
from __future__ import annotations

from typing import Callable, Sequence, Union

import numpy as np
from scipy import sparse

Field = Union[None, float, np.ndarray, Callable[..., np.ndarray]]
SCHEMES = ("upwind", "central", "fitted")


def _shape(shape: Sequence[int]) -> tuple[int, ...]:
    shape = tuple(int(n) for n in shape)
    if not shape or min(shape) < 1:
        raise ValueError("Every grid dimension must be positive.")
    return shape


def grid_points(shape: Sequence[int]) -> list[np.ndarray]:
    """Coordinates of the interior points, one array per axis."""
    return np.meshgrid(*[np.arange(1, n + 1) / (n + 1) for n in _shape(shape)], indexing="ij")


def _face_values(field: Field, shape: tuple[int, ...], axis: int) -> np.ndarray:
    """Diffusion coefficient on the n + 1 faces along one axis."""
    faces = tuple(n + (d == axis) for d, n in enumerate(shape))
    if field is None or np.isscalar(field):
        values = np.full(faces, 1.0 if field is None else float(field))
    elif callable(field):
        axes = [(np.arange(n + 1) + 0.5) / (n + 1) if d == axis else np.arange(1, n + 1) / (n + 1)
                for d, n in enumerate(shape)]
        values = np.broadcast_to(field(*np.meshgrid(*axes, indexing="ij")), faces).astype(float)
    else:
        # Nodal values, boundary included. The harmonic mean keeps the flux
        # continuous where the coefficient jumps between two nodes.
        nodal = np.asarray(field, dtype=float)
        if nodal.shape != tuple(n + 2 for n in shape):
            raise ValueError("A coefficient array needs values at the interior and boundary points.")
        if not np.all(np.isfinite(nodal)) or np.any(nodal <= 0):
            raise ValueError("The diffusion coefficient must be positive and finite.")
        inner = tuple(slice(None) if d == axis else slice(1, -1) for d in range(len(shape)))
        line = np.moveaxis(nodal[inner], axis, 0)
        values = np.moveaxis(2.0 * line[:-1] * line[1:] / (line[:-1] + line[1:]), 0, axis)
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("The diffusion coefficient must be positive and finite.")
    return values


def _assemble(shape: tuple[int, ...], stencils: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> sparse.csr_matrix:
    """Build a matrix from (lower, centre, upper) weights for each axis.

    The centre weight never depends on whether a neighbour is an unknown or a
    boundary point. Only the coupling to a boundary point is dropped.
    """
    n = int(np.prod(shape))
    index = np.arange(n).reshape(shape)
    diagonal = sum(centre for _, centre, _ in stencils)
    rows, cols, values = [index.ravel()], [index.ravel()], [np.asarray(diagonal).ravel()]
    for axis, (lower, _, upper) in enumerate(stencils):
        head = tuple(slice(None, -1) if d == axis else slice(None) for d in range(len(shape)))
        tail = tuple(slice(1, None) if d == axis else slice(None) for d in range(len(shape)))
        rows += [index[tail].ravel(), index[head].ravel()]
        cols += [index[head].ravel(), index[tail].ravel()]
        values += [lower[tail].ravel(), upper[head].ravel()]
    A = sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    A.sort_indices()
    return A


def diffusion(shape: Sequence[int], coefficient: Field = None, axis_scale: Sequence[float] | None = None) -> sparse.csr_matrix:
    """-div(k grad u) in flux form, the operator of Darcy flow. Symmetric positive definite.

    coefficient is a constant, a function of the coordinates evaluated on cell
    faces, or an array of nodal values including the boundary. axis_scale
    multiplies the flux along each axis, for anisotropic problems.
    """
    shape = _shape(shape)
    scale = np.ones(len(shape)) if axis_scale is None else np.asarray(axis_scale, dtype=float)
    if scale.shape != (len(shape),) or np.any(scale <= 0):
        raise ValueError("axis_scale needs one positive value per axis.")
    stencils = []
    for axis, n in enumerate(shape):
        flux = _face_values(coefficient, shape, axis) * scale[axis] * (n + 1) ** 2
        first = tuple(slice(None, -1) if d == axis else slice(None) for d in range(len(shape)))
        last = tuple(slice(1, None) if d == axis else slice(None) for d in range(len(shape)))
        stencils.append((-flux[first], flux[first] + flux[last], -flux[last]))
    return _assemble(shape, stencils)


def convection_diffusion(
    shape: Sequence[int],
    diffusivity: float,
    velocity: Union[Sequence[float], Callable[..., Sequence[np.ndarray]]],
    scheme: str = "upwind",
) -> sparse.csr_matrix:
    """-nu lap(u) + v . grad(u) with constant or position-dependent v.

    Each scheme is a central difference with its own effective diffusivity.
    "central" adds nothing and may oscillate when |v| h > 2 nu. "upwind" adds
    |v| h / 2. "fitted" adds the smallest amount that is exact for constant
    coefficients in one dimension.
    """
    shape = _shape(shape)
    if diffusivity <= 0:
        raise ValueError("The diffusivity must be positive.")
    if scheme not in SCHEMES:
        raise ValueError(f"Unknown scheme '{scheme}'. Choose from {SCHEMES}.")
    components = velocity(*grid_points(shape)) if callable(velocity) else velocity
    if len(components) != len(shape):
        raise ValueError("The velocity needs one component per axis.")
    stencils = []
    for n, component in zip(shape, components):
        h = 1.0 / (n + 1)
        v = np.broadcast_to(np.asarray(component, dtype=float), shape)
        if scheme == "central":
            effective = np.full(shape, float(diffusivity))
        elif scheme == "upwind":
            effective = diffusivity + 0.5 * h * np.abs(v)
        else:
            peclet = 0.5 * h * v / diffusivity
            small = np.abs(peclet) < 1e-4
            safe = np.where(small, 1.0, peclet)
            effective = diffusivity * np.where(small, 1.0 + peclet**2 / 3.0, safe / np.tanh(safe))
        stencils.append((-(effective / h**2 + 0.5 * v / h), 2.0 * effective / h**2, -(effective / h**2 - 0.5 * v / h)))
    return _assemble(shape, stencils)


def elasticity(
    shape: Sequence[int], poisson_ratio: float = 0.3, *, modulus: np.ndarray | None = None, clamped: bool = True
) -> sparse.csr_matrix:
    """Plane-stress linear elasticity with bilinear elements.

    There are two displacements per point, stored together. modulus holds one
    stiffness per element, an array of shape (n0 + 1, n1 + 1), and defaults to
    one. clamped=False keeps the boundary points, which leaves the rigid
    motions in the nullspace.
    """
    shape = _shape(shape)
    if len(shape) != 2 or not -1.0 < poisson_ratio < 0.5:
        raise ValueError("Expected a 2D grid and a Poisson ratio between -1 and 0.5.")
    spacing = np.array([1.0 / (n + 1) for n in shape])
    D = np.array([[1, poisson_ratio, 0], [poisson_ratio, 1, 0], [0, 0, (1 - poisson_ratio) / 2]]) / (1 - poisson_ratio**2)
    corners = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    K = np.zeros((8, 8))
    for point in corners / np.sqrt(3.0):
        gradient = np.stack([corners[:, d] * (1 + corners[:, 1 - d] * point[1 - d]) / 4 for d in (0, 1)]) * (2 / spacing)[:, None]
        B = np.zeros((3, 8))
        B[0, 0::2] = B[2, 1::2] = gradient[0]
        B[1, 1::2] = B[2, 0::2] = gradient[1]
        K += B.T @ D @ B * np.prod(spacing) / 4
    nodes = np.arange((shape[0] + 2) * (shape[1] + 2)).reshape(shape[0] + 2, shape[1] + 2)
    element = np.stack([nodes[:-1, :-1], nodes[:-1, 1:], nodes[1:, :-1], nodes[1:, 1:]], axis=-1).reshape(-1, 4)
    dofs = (2 * element[:, :, None] + np.arange(2)).reshape(-1, 8)
    rows = np.repeat(dofs, 8, axis=1).ravel()
    cols = np.tile(dofs, (1, 8)).ravel()
    stiffness = np.ones(len(dofs)) if modulus is None else np.asarray(modulus, dtype=float)
    if modulus is not None:
        if stiffness.shape != (shape[0] + 1, shape[1] + 1) or not np.all(stiffness > 0) or not np.all(np.isfinite(stiffness)):
            raise ValueError("The modulus needs one positive value per element.")
        stiffness = stiffness.ravel()
    A = sparse.csr_matrix((np.outer(stiffness, K.ravel()).ravel(), (rows, cols)), shape=(2 * nodes.size,) * 2)
    if clamped:
        keep = (2 * nodes[1:-1, 1:-1].reshape(-1, 1) + np.arange(2)).ravel()
        A = A[keep][:, keep]
    A = sparse.csr_matrix((A + A.T) / 2)
    A.eliminate_zeros()
    A.sort_indices()
    return A


def lognormal_field(shape: Sequence[int], *, correlation: float, log_std: float, rng: np.random.Generator) -> np.ndarray:
    """exp(log_std * g) at interior and boundary points for a smooth unit-variance field g.

    g is a sum of random waves with Gaussian-distributed frequencies, so its
    covariance is exp(-|d|^2 / (2 correlation^2)) without any grid-size limit.
    """
    if correlation <= 0 or log_std < 0:
        raise ValueError("Expected a positive correlation length and a nonnegative spread.")
    waves = 256
    axes = np.meshgrid(*[np.linspace(0, 1, n + 2) for n in _shape(shape)], indexing="ij")
    frequency = rng.standard_normal((waves, len(axes))) / correlation
    phase = rng.uniform(0, 2 * np.pi, waves)
    field = np.zeros(axes[0].shape)
    for w, p in zip(frequency, phase):
        field += np.cos(sum(k * x for k, x in zip(w, axes)) + p)
    return np.exp(log_std * np.sqrt(2.0 / waves) * field)
