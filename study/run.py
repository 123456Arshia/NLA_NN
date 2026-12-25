"""Time the baselines and the perfect-network test, one matrix at a time, on one thread.

    python run.py --output results/raw
"""
from __future__ import annotations

import os

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
from scipy import linalg

import network_cost
from problems import make_load, make_problem, smooth_vector
from solvers import AMG, DIRECT, Pod, cg, jacobi, jacobi_sweeps, true_residual

TOLS = (1e-2, 1e-4, 1e-6, 1e-8)
ERRORS = (0.1, 0.01, 0.001)
SHAPES = ("proportional", "smooth", "rough")
CHANGES = (0.1, 0.01)
MODES = 64
WIDTHS = (8, 16)
MULTIGRID = "classical"  # Chosen on the tuning matrices. Smoothed aggregation was slower in 2D and level in 3D.
# family, side, matrices, timed runs, timed runs of each Jacobi-CG solve
CASES = [("smooth_3d", 31, 8, 10, 5), ("smooth_3d", 47, 8, 5, 5), ("smooth_3d", 63, 5, 5, 3)]
CASES += [(f, s, *plan) for s, plan in ((127, (10, 10, 5)), (255, (8, 10, 3)), (511, (5, 5, 1)))
          for f in ("poisson_2d", "smooth_2d", "jump_2d")]


def timed(action, runs):
    """Median seconds after one warm-up run, with the last result."""
    action()
    samples = []
    for _ in range(runs):
        begin = time.perf_counter()
        result = action()
        samples.append(time.perf_counter() - begin)
    return float(np.median(samples)), result


def pod_basis(family, side):
    """Leading patterns of 100 training solutions, from 50 training matrices with two loads each."""
    columns = []
    for number in range(50):
        problem = make_problem(family, side, "train", number)
        if family.endswith("3d"):  # Factorising is slow in 3D.
            apply = AMG[MULTIGRID](problem.A)
            solve = lambda b: cg(problem.A, b, None, apply, (1e-10,))[1e-10][2]
        else:
            solve = DIRECT["cholmod"](problem.A)
        for load in range(2):
            x = solve(make_load(problem, load))
            columns.append(x / np.linalg.norm(x))
    X = np.stack(columns, axis=1)
    values, vectors = linalg.eigh(X.T @ X)
    return np.asfortranarray(linalg.qr(X @ vectors[:, ::-1][:, :MODES], mode="economic")[0])


def solve_rows(A, b, start, apply, runs, reference, energy):
    """Median time and iteration count at every tolerance from one kind of start."""
    cg(A, b, start, apply, (TOLS[0],))
    results = [cg(A, b, start, apply, TOLS) for _ in range(runs)]
    row = {}
    for tol in TOLS:
        done = [r[tol] for r in results if tol in r]
        residual = true_residual(A, done[-1][2], b) if done else None
        row[f"{tol:.0e}"] = dict(seconds=float(np.median([d[0] for d in done])) if done else None,
                                 iterations=done[-1][1] if done else None, residual=residual,
                                 verified=bool(done and residual <= tol))
    if start is None:
        return row | dict(start_error=1.0, start_residual=1.0)
    error = reference - start
    return row | dict(start_error=float(np.sqrt(error @ (A @ error)) / energy), start_residual=true_residual(A, start, b))


def measure(family, side, number, runs, slow_runs, basis) -> dict:
    problem = make_problem(family, side, "val", number)
    A, b = problem.A, make_load(problem)
    record = dict(family=family, side=side, unknowns=A.shape[0], matrix=problem.name, setup={}, direct={}, starts={}, cg={}, history={})
    record["verify"] = timed(lambda: true_residual(A, b, b), 5 * runs)[0]

    exact = None
    three = len(problem.shape) == 3
    for name in ("pardiso",) if three else ("cholmod", "pardiso"):
        close = []

        def factor():
            for old in close:
                old.close()
            close.clear()
            solver = DIRECT[name](A)
            if hasattr(solver, "close"):
                close.append(solver)
            return solver
        record["setup"][name], solver = timed(factor, 1 if three else min(runs, 5))
        seconds, x = timed(lambda: solver(b), runs)
        record["direct"][name] = dict(seconds=seconds, residual=true_residual(A, x, b))
        if exact is None:
            exact = solver
            truth = x + solver(b - A @ x)
        elif close:
            solver.close()

    preconditioners = {}
    for name, build in {"jacobi": jacobi, "multigrid": AMG[MULTIGRID]}.items():
        record["setup"][name], preconditioners[name] = timed(lambda: build(A), runs)

    rng = np.random.default_rng([number, side, 7])
    norm = lambda v: float(np.sqrt(v @ (A @ v)))
    energy = norm(truth)
    starts = {"zero": None}
    inverse = 1.0 / A.diagonal()
    record["starts"]["zero"] = 0.0
    record["starts"]["sweeps_12"], starts["sweeps_12"] = timed(lambda: jacobi_sweeps(A, inverse, b), runs)
    record["setup"]["pod"], pod = timed(lambda: Pod(A, basis), min(runs, 5))
    record["starts"]["pod"], starts["pod"] = timed(lambda: pod(b), runs)
    for change in CHANGES:  # The previous load differed from this one by this much.
        other = smooth_vector(problem.shape, rng)
        starts[f"previous_{change:g}"] = exact(b + change * other / np.linalg.norm(other))
        record["starts"][f"previous_{change:g}"] = 0.0
    errors = dict(proportional=-truth, smooth=exact(smooth_vector(problem.shape, rng)), rough=rng.standard_normal(b.size))
    for shape in SHAPES:
        for size in ERRORS:
            starts[f"{shape}_{size:g}"] = truth + size * energy / norm(errors[shape]) * errors[shape]

    for name, apply in preconditioners.items():
        repeat = slow_runs if name == "jacobi" else runs
        record["cg"][name] = {label: solve_rows(A, b, start, apply, repeat, truth, energy) for label, start in starts.items()}
        # From (1 - s) x, CG repeats the zero start's residuals times s. One history therefore covers every s.
        history = []
        cg(A, b, None, apply, (1e-10,), history=history)
        record["history"][name] = [[round(t, 7), float(f"{r:.4g}")] for t, r in history]
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", nargs="*", help="cases such as smooth_2d-255")
    parser.add_argument("--matrices", type=int, help="use fewer matrices, for a trial")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for family, side, count, runs, slow_runs in CASES:
        label = f"{family}-{side}"
        path = args.output / f"{label}.json"
        if (args.only and label not in args.only) or path.exists():
            continue
        begin = time.time()
        basis = pod_basis(family, side)
        shape = (side,) * (3 if family.endswith("3d") else 2)
        load = np.random.default_rng(0).standard_normal(int(np.prod(shape)))
        network = {}
        for width in WIDTHS:
            run = network_cost.runner(width, shape)
            network[width] = dict(seconds=timed(lambda: run(load), 5)[0], parameters=network_cost.build(width, len(shape))[1])
        records = [measure(family, side, i, runs, slow_runs, basis) for i in range(args.matrices or count)]
        path.write_text(json.dumps(dict(case=label, runs=runs, slow_runs=slow_runs, network=network, machine=platform.platform(),
                                        records=records)))
        print(f"{label}: {len(records)} matrices in {time.time() - begin:.0f} s", flush=True)


if __name__ == "__main__":
    main()
