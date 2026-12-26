"""Compare trained 3D designs with the standard conditioners on whole simulations, one CPU thread.

    python -m composite.evaluate3 --runs runs3/both --count 10 --steps 20

Every method solves the same time steps from its own solutions. Total time is set-up, network and all solves with their checks.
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

from composite.evaluate import table
from composite.kernels3 import box_setup, simulate
from composite.network3 import Designer, design
from composite.problems3 import make

GUESS, MOST = 2, 500
STANDARD = {"box, V": {}, "box, W from grid 3": dict(cycles=2, twice_from=2)}


def learned(folder: Path):
    """A trained design with the cycle that it was trained for. Returns its set-up options and the network's clock."""
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    net = Designer(**state["settings"])
    net.load_state_dict(state["net"])
    choose, clock = design(net.eval()), [0.0]

    def timed(*args):
        begin = time.perf_counter()
        out = choose(*args)
        clock[0] += time.perf_counter() - begin
        return out
    cycles, twice_from = state["cycle"]
    return dict(cycles=cycles, twice_from=twice_from, choose=timed), clock


def run(p, options, clock, steps: int, tol: float) -> dict:
    """One whole simulation. Times in milliseconds."""
    amplitude, clock[0] = p.amplitude(steps), 0.0
    begin = time.perf_counter()
    data = box_setup(p.d, p.x, p.y, p.z, **options)
    middle = time.perf_counter()
    counts, residuals, _ = simulate(p.d, p.x, p.y, p.z, p.loads, amplitude, p.start, data, GUESS, tol, MOST)
    end = time.perf_counter()
    return dict(total=1e3 * (end - begin), setup=1e3 * (middle - begin - clock[0]), network=1e3 * clock[0], solve=1e3 * (end - middle),
                iterations=int(counts.sum()), worst=float(residuals.max()), failed=int((residuals > tol).sum()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, nargs="*", default=[])
    parser.add_argument("--split", default="val")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--target", type=int, default=100, help="scale the solve time to a simulation of this many steps")
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pick", type=Path, help="write the name of the trained run with the lowest total time to this file")
    args = parser.parse_args()
    torch.set_num_threads(1)
    methods = {name: (options, [0.0]) for name, options in STANDARD.items()} | {folder.name: learned(folder) for folder in args.runs}
    # Warm up on the same grid size. The first method in the table is the one that the others are compared with.
    ready, found = make("train", 0, args.n), {name: [] for name in methods}
    for method in methods.values():
        run(ready, *method, 3, args.tol)
    for number in range(args.first, args.first + args.count):
        p = make(args.split, number, args.n)
        for name in list(methods)[::1 if number % 2 else -1]:
            found[name].append([run(p, *methods[name], args.steps, args.tol)])
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(dict(split=args.split, n=args.n, steps=args.steps, found=found)))
    base = min(STANDARD, key=lambda name: np.median([layout[0]["solve"] for layout in found[name]]))
    ordered = {"baseline": found[base]} | {name: rows for name, rows in found.items() if name != base}
    print(f"{args.split}: {args.count} layouts, {args.n} x {args.n} x {args.n}, {args.steps} steps scaled to {args.target}. The baseline is {base}.")
    print(table(ordered, args.steps, args.target))
    if args.pick:
        # Trained runs share one cycle, so they also share one time per iteration. That leaves less timing noise in the choice.
        rows = {folder.name: [layout[0] for layout in found[folder.name]] for folder in args.runs}
        every = [row for name in rows for row in rows[name]]
        each = sum(row["solve"] for row in every) / sum(row["iterations"] for row in every)
        cost = lambda row: row["setup"] + row["network"] + each * row["iterations"] * args.target / args.steps
        name = min(rows, key=lambda name: np.mean([np.log(cost(row)) for row in rows[name]]))
        args.pick.write_text(name)
        print(f"Lowest total time: {name}")


if __name__ == "__main__":
    main()
