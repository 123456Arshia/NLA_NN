"""Compare trained designs with the baseline on whole simulations, one CPU thread.

    python -m composite.evaluate --runs runs/medium-both --split val --count 20 --steps 20
"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from composite.baseline import BASELINE, GUESS, MOST, TOL, candidates, simulate_box
from composite.kernels import box_apply, box_setup, make_choosing_simulation
from composite.network import Chooser, Designer
from composite.problems import make


# Relative time of one iteration of a W-cycle from grid 4 and from grid 3 (counted from 0), measured on validation layouts.
COSTS = {3: 1.0, 2: 1.13}
simulate_choosing = make_choosing_simulation(box_apply)


def standard(name: str = BASELINE):
    setup, simulate = candidates()[name]
    return lambda p: (setup(p), 0.0), simulate


def trained(folder: Path):
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    net = Designer(**state["settings"])
    net.load_state_dict(state["net"])
    return net.eval(), state["cycle"]


def learned(folder: Path):
    """A trained design. The network runs once, and its time is measured separately from the set-up around it."""
    net, (cycles, twice_from) = trained(folder)

    def setup(p):
        chooser = Chooser(net)
        data = box_setup(p.d, p.e, p.s, cycles=cycles, twice_from=twice_from, choose=chooser)
        return data, chooser.spent
    return setup, simulate_box


def fastest_of(folder: Path | None = None, rounds: int = 1):
    """Try the standard multigrid, and the learned one if a folder is given, on early time steps. Keep the fastest.

    Each is tried with W-cycles from grid 4 and from grid 3, which share one set-up. The trials are ordinary time
    steps, solved to the same tolerance, so they cost only what the slower options lose on them.
    """
    net = trained(folder)[0] if folder else None

    def setup(p):
        plain, spent = box_setup(p.d, p.e, p.s, cycles=2, twice_from=3), 0.0
        kinds = [plain]
        if net:
            chooser = Chooser(net)
            kinds.append(box_setup(p.d, p.e, p.s, cycles=2, twice_from=3, choose=chooser))
            spent = chooser.spent
        return tuple(kind[:5] + (start,) for kind in kinds for start in COSTS), spent

    def simulate(d, e, s, loads, amplitude, start, options, guess, tol, most):
        costs = np.array(list(COSTS.values()) * (len(options) // len(COSTS)))
        return simulate_choosing(d, e, s, loads, amplitude, start, options, costs, rounds, guess, tol, most)
    return setup, simulate


def run(problem, method, steps, tol=TOL) -> dict:
    """One whole simulation. Times in milliseconds."""
    setup, simulate = method
    amplitude = problem.amplitude(steps)
    begin = time.perf_counter()
    data, network = setup(problem)
    middle = time.perf_counter()
    counts, residuals, *rest = simulate(problem.d, problem.e, problem.s, problem.loads, amplitude, problem.start, data, GUESS, tol, MOST)
    end = time.perf_counter()
    return dict(total=1e3 * (end - begin), setup=1e3 * (middle - begin - network), network=1e3 * network, solve=1e3 * (end - middle),
                iterations=int(counts.sum()), worst=float(residuals.max()), failed=int((residuals > tol).sum()), winner=int(rest[1]) if len(rest) > 1 else None)


def compare(split, numbers, n, methods, steps, repeats, tol=TOL, report=None) -> dict:
    """{method: [one list of repeated runs per layout]}. Methods take turns, in alternating order."""
    # Warm up on a grid of the same size. The number of grids is part of the compiled type, so a small one would not do.
    ready = make("train", 0, n)
    for method in methods.values():
        run(ready, method, 8)
    out = {name: [] for name in methods}
    for number in numbers:
        problem = make(split, number, n)
        runs = {name: [] for name in methods}
        for turn in range(repeats):
            for name in list(methods)[::1 if turn % 2 else -1]:
                runs[name].append(run(problem, methods[name], steps, tol))
        for name in methods:
            out[name].append(runs[name])
        if report:
            report(out)
    return out


def middle(runs, key) -> np.ndarray:
    """One number per layout: the median over its repeated runs."""
    return np.array([np.median([r[key] for r in layout]) for layout in runs])


def scaled(runs, steps, target) -> np.ndarray:
    """Total time per layout for a simulation of target steps."""
    return middle(runs, "setup") + middle(runs, "network") + middle(runs, "solve") * target / steps


def saving(base, other, draws=10_000) -> tuple[float, float, float]:
    """Percent by which the median of other is below the median of base, with a 95% paired bootstrap interval."""
    index = np.random.default_rng(0).integers(0, len(base), (draws, len(base)))
    values = 100 * (1 - np.median(other[index], 1) / np.median(base[index], 1))
    return 100 * (1 - np.median(other) / np.median(base)), *np.percentile(values, [2.5, 97.5])


def table(found, steps, target=None) -> str:
    target = target or steps
    base = next(iter(found))
    lines = ["| Method | Iterations per step | ms per iteration | Network ms | Set-up ms | Total ms, median (25th to 75th) | Fewer iterations | Less time | Failed solves |",
             "|:--|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for name, runs in found.items():
        iterations, total = middle(runs, "iterations") / steps, scaled(runs, steps, target)
        low, high = np.percentile(total, [25, 75])
        cells = ["", ""]
        if name != base:
            for k, pair in enumerate(((middle(found[base], "iterations"), middle(runs, "iterations")), (scaled(found[base], steps, target), total))):
                cells[k] = "{:+.1f}% [{:+.1f}, {:+.1f}]".format(*saving(*pair))
        lines.append(f"| {name} | {np.median(iterations):.2f} | {np.median(middle(runs, 'solve') / middle(runs, 'iterations').clip(1)):.2f} | "
                     f"{np.median(middle(runs, 'network')):.1f} | {np.median(middle(runs, 'setup')):.1f} | {np.median(total):.0f} ({low:.0f} to {high:.0f}) | "
                     f"{cells[0]} | {cells[1]} | {sum(r['failed'] for layout in runs for r in layout)} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, nargs="*", default=[])
    parser.add_argument("--also", nargs="*", default=[], help="other standard conditioners, by the names in composite.baseline")
    parser.add_argument("--fallback", type=Path, nargs="*", default=[], help="trained designs, each with the standard multigrid as a fallback")
    parser.add_argument("--standard-choice", action="store_true", help="also choose between the two standard cycles by trial")
    parser.add_argument("--rounds", type=int, default=1, help="trial steps for each option")
    parser.add_argument("--split", default="val")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--target", type=int, help="scale the solve time to a simulation of this many steps")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    methods = {"baseline": standard()} | {name: standard(name) for name in args.also} | {p.name: learned(p) for p in args.runs}
    if args.standard_choice:
        methods["standard, cycle by trial"] = fastest_of(rounds=args.rounds)
    methods |= {f"{p.name} or standard, by trial": fastest_of(p, args.rounds) for p in args.fallback}

    def report(out):
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(dict(split=args.split, n=args.n, steps=args.steps, found=out)))
    found = compare(args.split, range(args.first, args.first + args.count), args.n, methods, args.steps, args.repeats, report=report)
    print(f"{args.split}: {args.count} layouts, {args.n} x {args.n}, {args.steps} steps" + (f" scaled to {args.target}" if args.target else "")
          + f", {args.repeats} timed runs each")
    print(table(found, args.steps, args.target))


if __name__ == "__main__":
    main()
