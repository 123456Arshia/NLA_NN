"""Which property of a starting guess predicts the iterations it saves?

Each symmetric positive definite system is solved from many different starts.
Every measure of start quality is then compared with the measured saving.
The measures need the exact solution, so they explain savings and are not
practical acceptance tests. docs/phase1.md fixes the systems and the analysis.

    python -m eval.error_study --split tuning --output reports/phase1/tuning.csv
"""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
from scipy import linalg, sparse
from scipy.sparse import linalg as spla

from bench_solvers import jacobi_inverse
from datasets import pde_operators as pde
from eval.start_structure import best_local_map

ROOT = Path(__file__).resolve().parents[1]
PRECONDITIONERS = ("none", "jacobi", "sgs", "amg")
LOADS = ("rough", "smooth", "sparse")
TOLERANCES = (1e-4, 1e-6, 1e-8)
RESIDUAL_MEASURES = ("residual", "preconditioned_residual")
ERROR_MEASURES = ("energy", "error", "slow", "coarse", "slow_clock", "span_clock")
MEASURES = RESIDUAL_MEASURES + ERROR_MEASURES
Apply = Callable[[np.ndarray], np.ndarray]


# Problems ------------------------------------------------------------------

def _jump(shape, contrast):
    axes = np.meshgrid(*[np.linspace(0, 1, n + 2) for n in shape], indexing="ij")
    return np.where(sum(np.floor(4 * x) for x in axes) % 2 == 0, 1.0, contrast)


def _lognormal(shape, spread, seed):
    return pde.lognormal_field(shape, correlation=0.15, log_std=spread, rng=np.random.default_rng(seed))


def _gallery(name):
    def load():
        from pyamg.gallery import load_example  # Optional package, needed only for these matrices.
        return sparse.csr_matrix(load_example(name)["A"], dtype=float)
    return load


SYSTEMS: dict[str, dict[str, Callable[[], sparse.csr_matrix]]] = {
    "tuning": {
        "poisson_2d": lambda: pde.diffusion((40, 40)),
        "anisotropic_2d": lambda: pde.diffusion((40, 40), axis_scale=(1.0, 0.01)),
        "lognormal_2d": lambda: pde.diffusion((40, 40), _lognormal((40, 40), 1.0, 11)),
    },
    "heldout": {
        "poisson_3d": lambda: pde.diffusion((12, 12, 12)),
        "lognormal_strong_2d": lambda: pde.diffusion((44, 40), _lognormal((44, 40), 2.5, 12)),
        "jump_2d": lambda: pde.diffusion((41, 41), _jump((41, 41), 1000.0)),
        "jump_3d": lambda: pde.diffusion((11, 12, 13), _jump((11, 12, 13), 100.0)),
        "elasticity_2d": lambda: pde.elasticity((28, 28)),
        "airfoil": _gallery("airfoil"),
        "elastic_bar": _gallery("bar"),
        "local_dg": _gallery("local_disc_galerkin_diffusion"),
    },
}


def preconditioner(A: sparse.csr_matrix, name: str) -> Apply:
    """Return the action of a symmetric positive definite M^-1."""
    if name == "none":
        return lambda r: r.copy()
    if name == "jacobi":
        inverse = jacobi_inverse(A)
        return lambda r: (inverse * r.T).T
    if name == "sgs":
        lower = spla.splu(sparse.csc_matrix(sparse.tril(A)), permc_spec="NATURAL", diag_pivot_thresh=0.0,
                          options={"SymmetricMode": True})
        diagonal = A.diagonal()
        return lambda r: lower.solve((diagonal * lower.solve(r).T).T, trans="T")
    if name == "amg":
        import pyamg
        np.random.seed(0)  # PyAMG estimates spectral radii with NumPy's global generator.
        cycle = pyamg.smoothed_aggregation_solver(A).aspreconditioner(cycle="V")
        return lambda r: cycle @ r if r.ndim == 1 else np.stack([cycle @ c for c in r.T], axis=1)
    raise ValueError(f"Unknown preconditioner: {name}")


# Solver --------------------------------------------------------------------

def pcg(A, b, start, apply: Apply, *, tol: float = 0.0, maxiter: int) -> tuple[np.ndarray, np.ndarray]:
    """Preconditioned CG. Returns the solution and relative residual norms of every iterate."""
    x, r = start.astype(float).copy(), b - A @ start
    norm = np.linalg.norm(b)
    history = [np.linalg.norm(r) / norm]
    z = apply(r)
    p, rz = z.copy(), r @ z
    while history[-1] > tol and len(history) <= maxiter:
        q = A @ p
        alpha = rz / (p @ q)
        x += alpha * p
        r -= alpha * q
        history.append(np.linalg.norm(r) / norm)
        z = apply(r)
        rz, previous = r @ z, rz
        p = z + rz / previous * p
    return x, np.array(history)


def crossing(history: np.ndarray, tol: float) -> float:
    """Iterations to reach tol, interpolating the logarithm of the residual."""
    below = np.flatnonzero(history <= tol)
    if not below.size:
        return float("nan")
    k = int(below[0])
    if k == 0:
        return 0.0
    high, low = np.log(history[k - 1]), np.log(max(history[k], np.finfo(float).tiny))
    return k - 1 + float((high - np.log(tol)) / (high - low))


# Measures ------------------------------------------------------------------

class Spectrum:
    """Modes of M^-1 A, scaled to unit energy. Small eigenvalues converge slowly in CG."""

    def __init__(self, A: sparse.csr_matrix, apply: Apply):
        self.factor = linalg.cholesky(A.toarray(), lower=True)
        S = self.factor.T @ apply(self.factor)
        self.values, self.rotation = linalg.eigh((S + S.T) / 2)
        if self.values[0] <= 0:
            raise ValueError("The preconditioned operator is not positive definite.")
        self.residual_modes = self.factor @ self.rotation

    def coefficients(self, error: np.ndarray) -> np.ndarray:
        """Energy coordinates of the error, slowest mode first."""
        return self.rotation.T @ (self.factor.T @ error)

    def vectors(self, coefficients: np.ndarray) -> np.ndarray:
        return linalg.solve_triangular(self.factor, self.rotation @ coefficients, lower=True, trans="T")

    @property
    def slow(self) -> np.ndarray:
        """Modes below the geometric mean of the extreme eigenvalues."""
        return self.values <= np.sqrt(self.values[0] * self.values[-1])

    def clocks(self, coefficients: np.ndarray, b_norm: float, tol: float) -> tuple[float, float]:
        """Two estimates of the iterations needed, from the CG rate and the error in each mode.

        The slow clock asks how long the modes up to i take when the interval
        [lambda_i, lambda_max] must be covered. The span clock looks at every
        interval [lambda_i, lambda_j] instead, and counts only the residual that
        lies beyond both of its ends. Error in fast modes then costs iterations
        too, because it widens the interval that the CG polynomial must cover.
        """
        parts = self.residual_modes * coefficients
        below = np.linalg.norm(np.cumsum(parts, axis=1), axis=0) / b_norm
        above = np.linalg.norm(np.cumsum(parts[:, ::-1], axis=1), axis=0)[::-1] / b_norm
        root = np.sqrt(self.values[None, :] / self.values[:, None])
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = np.log1p(2.0 / (root - 1.0))
        rate[root <= 1.0] = np.inf
        need = lambda amplitude: np.log(np.maximum(2.0 * amplitude / tol, 1.0))
        slow = np.max(need(below) / rate[:, -1])
        span = np.max(need(np.minimum(below[:, None], above[None, :])) / rate)
        return float(slow), float(span)


def aggregation(A: sparse.csr_matrix) -> sparse.csr_matrix:
    """Piecewise-constant prolongation from two rounds of greedy neighbour grouping."""
    P = sparse.identity(A.shape[0], format="csr")
    for _ in range(2):
        coarse = sparse.csr_matrix(P.T @ A @ P)
        strength = abs(coarse)
        strength.setdiag(0)
        strength.eliminate_zeros()
        peak = strength.max(axis=1).toarray().ravel()
        group = np.full(coarse.shape[0], -1)
        count = 0
        for i in range(coarse.shape[0]):
            if group[i] < 0:
                row = slice(strength.indptr[i], strength.indptr[i + 1])
                near = strength.indices[row][strength.data[row] >= 0.25 * peak[i]]
                group[i] = count
                group[near[group[near] < 0]] = count
                count += 1
        P = P @ sparse.csr_matrix((np.ones(group.size), (np.arange(group.size), group)), shape=(group.size, count))
    return sparse.csr_matrix(P)


class Measurer:
    def __init__(self, A, apply: Apply, spectrum: Spectrum, tol: float):
        self.A, self.apply, self.spectrum, self.tol = A, apply, spectrum, tol
        self.P = aggregation(A)
        self.coarse_solve = spla.factorized(sparse.csc_matrix(self.P.T @ A @ self.P))

    def _raw(self, error: np.ndarray, b_norm: float) -> dict[str, float]:
        residual = self.A @ error
        restricted = self.P.T @ residual
        c = self.spectrum.coefficients(error)
        slow_clock, span_clock = self.spectrum.clocks(c, b_norm, self.tol)
        return dict(
            residual=np.linalg.norm(residual),
            preconditioned_residual=np.linalg.norm(self.apply(residual)),
            energy=np.linalg.norm(c),
            error=np.linalg.norm(error),
            slow=np.linalg.norm(c[self.spectrum.slow]),
            coarse=np.sqrt(max(restricted @ self.coarse_solve(restricted), 0.0)),
            slow_clock=slow_clock,
            span_clock=span_clock,
        )

    def __call__(self, start: np.ndarray, x: np.ndarray, b: np.ndarray) -> dict[str, float]:
        """Each measure relative to its value for a zero start."""
        scale, value = self._raw(x, np.linalg.norm(b)), self._raw(x - start, np.linalg.norm(b))
        return {name: float(value[name] / scale[name]) for name in MEASURES}


# Loads and starts ----------------------------------------------------------

def _smooth(A, vectors, sweeps=150):
    inverse = jacobi_inverse(A)
    omega = 1.0 / _spread(A)
    for _ in range(sweeps):
        vectors = vectors - omega * (inverse * (A @ vectors).T).T
    return vectors


def _spread(A) -> float:
    """Upper bound on the largest eigenvalue of D^-1 A."""
    return float(np.max(np.asarray(abs(A).sum(axis=1)).ravel() / A.diagonal()))


def load_sequence(A, kind: str, rng: np.random.Generator, steps: int) -> np.ndarray:
    """Right-hand sides that vary smoothly in time, one column per step."""
    n, parts = A.shape[0], 20
    noise = rng.standard_normal((n, parts))
    if kind == "rough":
        shapes = A @ noise
    elif kind == "smooth":
        shapes = _smooth(A, noise)
    elif kind == "sparse":
        shapes = np.where(rng.random((n, 1)) < 0.01, noise, 0.0)
        shapes[rng.integers(n)] = noise[0]
    else:
        raise ValueError(f"Unknown load: {kind}")
    time = np.arange(steps)[None, :]
    weight = np.cos(rng.uniform(0, 0.3, (parts, 1)) * time + rng.uniform(0, 2 * np.pi, (parts, 1)))
    return shapes @ weight


def natural_starts(A, history_b, history_x, b, apply: Apply, training, local_map, slow_basis) -> Iterator[tuple[str, np.ndarray]]:
    """Starts available without knowing the solution of the current system."""
    inverse = jacobi_inverse(A)
    omega = 1.0 / _spread(A)
    first = apply(b)
    yield "jacobi", inverse * b
    yield "scaled_first_step", first * (b @ first) / (first @ (A @ first))
    y = np.zeros_like(b)
    for sweep in range(1, 13):
        y = y + omega * inverse * (b - A @ y)
        if sweep in (4, 12):
            yield f"sweeps_{sweep}", y.copy()
    yield "cg_10", pcg(A, b, np.zeros_like(b), apply, maxiter=10)[0]
    P = aggregation(A)
    yield "coarse_solve", P @ spla.spsolve(sparse.csc_matrix(P.T @ A @ P), P.T @ b)
    yield "slow_modes_10", slow_basis @ linalg.solve(slow_basis.T @ (A @ slow_basis), slow_basis.T @ b, assume_a="pos")
    yield "best_local_4", local_map @ b
    yield "previous", history_x[:, -1].copy()
    yield "extrapolated", 2 * history_x[:, -1] - history_x[:, -2]
    # Energy-optimal combination of the last eight solutions.
    Q = linalg.orth(history_x[:, -8:])
    yield "projected_8", Q @ linalg.solve(Q.T @ (A @ Q), Q.T @ b, assume_a="pos")
    train_b, train_x = training
    ridge = 1e-6 * np.linalg.norm(train_b, 2) ** 2
    yield "learned_linear", train_x @ linalg.solve(train_b.T @ train_b + ridge * np.eye(train_b.shape[1]), train_b.T @ b, assume_a="pos")


def controlled_starts(x, spectrum: Spectrum, rng) -> Iterator[tuple[str, np.ndarray]]:
    """Starts built from the solution, to remove chosen parts of the error to a chosen accuracy."""
    c = spectrum.coefficients(x)
    for accuracy in (0.5, 0.1, 0.01, 1e-4):
        yield f"all_{accuracy:g}", (1 - accuracy) * x
        for part, chosen in (("slow", spectrum.slow), ("fast", ~spectrum.slow)):
            yield f"{part}_{accuracy:g}", x - spectrum.vectors(np.where(chosen, accuracy * c, c))
    for size in (0.1, 0.001):
        noise = rng.standard_normal(x.size)
        yield f"noise_{size:g}", x + size * np.linalg.norm(x) * noise / np.linalg.norm(noise)


@lru_cache(maxsize=None)
def system(split: str, name: str) -> sparse.csr_matrix:
    A = SYSTEMS[split][name]()
    A = sparse.csr_matrix((A + A.T) / 2)
    A.sort_indices()
    return A


def approximate_slow_modes(A, count: int, seed: int) -> np.ndarray:
    """Five rounds of inverse iteration, as a realistic approximate deflation basis."""
    solve = spla.factorized(sparse.csc_matrix(A))
    Q = linalg.qr(np.random.default_rng(seed).standard_normal((A.shape[0], count)), mode="economic")[0]
    for _ in range(5):
        Q = linalg.qr(np.stack([solve(q) for q in Q.T], axis=1), mode="economic")[0]
    return Q


def run_system(split: str, name: str, preconditioners=PRECONDITIONERS, seeds: int = 3, controlled: bool = True) -> list[dict]:
    A = system(split, name)
    n = A.shape[0]
    solve = spla.factorized(sparse.csc_matrix(A))
    exact = lambda B: np.stack([solve(c) for c in B.T], axis=1)
    local_map = best_local_map(A, np.eye(n), 4)
    slow_basis = approximate_slow_modes(A, 10, 5)
    rows = []
    for M in preconditioners:
        apply = preconditioner(A, M)
        spectrum = Spectrum(A, apply)
        measure = Measurer(A, apply, spectrum, TOLERANCES[-1])
        for load in LOADS:
            train_b = np.concatenate([load_sequence(A, load, np.random.default_rng([99, i]), 1) for i in range(40)], axis=1)
            training = train_b, exact(train_b)
            for seed in range(seeds):
                rng = np.random.default_rng([seed, LOADS.index(load)])
                B = load_sequence(A, load, rng, 9)
                X = exact(B)
                b, x = B[:, -1], X[:, -1]
                x = x + solve(b - A @ x)
                starts = [("natural", *s) for s in natural_starts(A, B[:, :-1], X[:, :-1], b, apply, training, local_map, slow_basis)]
                if controlled:
                    starts += [("controlled", *s) for s in controlled_starts(x, spectrum, rng)]
                limit = 40 * n
                base = pcg(A, b, np.zeros(n), apply, tol=TOLERANCES[-1], maxiter=limit)[1]
                zero = {t: crossing(base, t) for t in TOLERANCES}
                for group, label, start in starts:
                    history = pcg(A, b, start, apply, tol=TOLERANCES[-1], maxiter=limit)[1]
                    row = dict(split=split, system=name, n=n, preconditioner=M, condition=spectrum.values[-1] / spectrum.values[0],
                               load=load, seed=seed, group=group, start=label)
                    for t in TOLERANCES:
                        row[f"zero_{t:.0e}"], row[f"iterations_{t:.0e}"] = zero[t], crossing(history, t)
                    rows.append(row | measure(start, x, b))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=tuple(SYSTEMS), required=True)
    parser.add_argument("--systems", nargs="*")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [row for name in args.systems or SYSTEMS[args.split] for row in run_system(args.split, name)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()} for row in rows)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
