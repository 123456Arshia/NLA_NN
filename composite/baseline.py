"""Standard multigrid conditioners for the composite problems, and the search for the best one.

    python -m composite.baseline --count 20 --output composite/results
"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyamg

from composite.kernels import algebraic_apply, algebraic_setup, box_apply, box_setup, make_simulation
from composite.problems import make
from heat.fast import multigrid_apply, multigrid_setup

TOL, MOST = 1e-8, 500
ALWAYS = 1e-3
simulate_series, simulate_box, simulate_algebraic = (make_simulation(a) for a in (multigrid_apply, box_apply, algebraic_apply))


def series(relax):
    return lambda p: multigrid_setup(p.d, p.e, p.s, relax), simulate_series


def box(**options):
    return lambda p: box_setup(p.d, p.e, p.s, **options), simulate_box


def classical(theta, interpolation="classical", second_pass=False, **options):
    build = lambda A: pyamg.ruge_stuben_solver(A, strength=("classical", {"theta": theta}), CF=("RS", {"second_pass": second_pass}),
                                               interpolation=interpolation, max_coarse=64)
    return lambda p: algebraic_setup(p.matrix(), build, **options), simulate_algebraic


def aggregation(theta, **options):
    build = lambda A: pyamg.smoothed_aggregation_solver(A, strength=("symmetric", {"theta": theta}), max_coarse=64)
    return lambda p: algebraic_setup(p.matrix(), build, **options), simulate_algebraic


def candidates() -> dict:
    found = {f"series, relax {w}": series(w) for w in (0.9, 1.0, 1.15)}
    for relax in (0.9, 1.0, 1.15, 1.3):
        found[f"box, lumped, V, relax {relax}"] = box(lump=ALWAYS, relax=relax)
    found["box, full, V, relax 1.0"] = box(relax=1.0)
    found["box, full, W, relax 1.0"] = box(relax=1.0, cycles=2)
    for relax in (1.0, 1.15):
        found[f"box, lumped, V, 2 sweeps, relax {relax}"] = box(lump=ALWAYS, sweeps=2, relax=relax)
        found[f"box, lumped, W, relax {relax}"] = box(lump=ALWAYS, cycles=2, relax=relax)
        found[f"box, lumped, W from grid 3, relax {relax}"] = box(lump=ALWAYS, cycles=2, twice_from=2, relax=relax)
        for coarse in (2, 3):
            found[f"box, lumped, V, {coarse} coarse sweeps, relax {relax}"] = box(lump=ALWAYS, coarse_sweeps=coarse, relax=relax)
    found["box, lumped, W from grid 3, 2 coarse sweeps, relax 1.0"] = box(lump=ALWAYS, coarse_sweeps=2, cycles=2, twice_from=2)
    for share in (0.2, 0.5, 0.8, 0.9, 0.95, 0.99):
        found[f"box, lumped above {share}, W from grid 3, relax 1.15"] = box(lump=share, cycles=2, twice_from=2, relax=1.15)
    for share in (0.5, 0.9):
        found[f"box, lumped above {share}, V, relax 1.15"] = box(lump=share, relax=1.15)
    for theta in (0.1, 0.25, 0.5):
        found[f"classical AMG, theta {theta}"] = classical(theta)
    found["classical AMG, theta 0.25, relax 1.15"] = classical(0.25, relax=1.15)
    found["classical AMG, theta 0.25, 2 sweeps"] = classical(0.25, sweeps=2)
    found["classical AMG, theta 0.25, W"] = classical(0.25, cycles=2)
    for theta in (0.0, 0.08):
        found[f"smoothed aggregation, theta {theta}"] = aggregation(theta)
    found["smoothed aggregation, theta 0.08, 2 sweeps"] = aggregation(0.08, sweeps=2)
    found["smoothed aggregation, theta 0.08, W"] = aggregation(0.08, cycles=2)
    return found


def measure(problem, method, steps, guess=2, tol=TOL) -> dict:
    """One full simulation. Times are in seconds."""
    setup, simulate = method
    amplitude = problem.amplitude(steps)
    begin = time.perf_counter()
    data = setup(problem)
    middle = time.perf_counter()
    counts, residuals, _ = simulate(problem.d, problem.e, problem.s, problem.loads, amplitude, problem.start, data, guess, tol, MOST)
    end = time.perf_counter()
    return dict(setup=middle - begin, solve=end - middle, iterations=int(counts.sum()), worst=float(residuals.max()),
                converged=bool((residuals <= tol).all()))


BASELINE = "box, lumped, W from grid 3, relax 1.15"  # Chosen by this search on validation layouts. See RESULTS.md.
GUESS = 2  # Extrapolation from the last three solutions, chosen by composite.budget on validation layouts.


def search(numbers, steps, names=None, guess=2) -> dict:
    table = {k: v for k, v in candidates().items() if names is None or k in names}
    small = make("train", 0, 256, 32)
    for method in table.values():
        measure(small, method, 2)
    out = {name: [] for name in table}
    for number in numbers:
        problem = make("val", number)
        for name, method in table.items():
            out[name].append(measure(problem, method, steps, guess))
    return out


def summary(rows, steps, target=100) -> tuple[float, float, float, int]:
    """Median total ms for a simulation of target steps, median iterations per step, median set-up ms, failures."""
    total = [1e3 * (r["setup"] + r["solve"] * target / steps) for r in rows]
    return (float(np.median(total)), float(np.median([r["iterations"] / steps for r in rows])),
            float(np.median([1e3 * r["setup"] for r in rows])), sum(not r["converged"] for r in rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--names", nargs="*")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    found = search(range(args.first, args.first + args.count), args.steps, args.names)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "baseline-search.json").write_text(json.dumps(found))
    print(f"{args.count} validation layouts, simulations of {args.steps} steps scaled to 100")
    print("| Conditioner | Total ms, median | Iterations per step | Set-up ms | Failures |\n|:--|--:|--:|--:|--:|")
    for name, rows in sorted(found.items(), key=lambda item: summary(item[1], args.steps)[0]):
        total, iterations, setup, failed = summary(rows, args.steps)
        print(f"| {name} | {total:.0f} | {iterations:.2f} | {setup:.1f} | {failed} |")


if __name__ == "__main__":
    main()
