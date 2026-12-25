"""Time whole simulations: every method solves the same sequence of time steps, on one CPU thread.

    python -m heat.time_steps --tuner runs/tuner0 --constants runs/constants --n 256 --count 30

CG always starts from the previous temperature. Building a preconditioner is part of the time, the
network included. It is built once while the matrix is fixed, and again whenever the matrix changes.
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

from heat import fast
from heat.equations import CHANGING, STEPS, Equation
from heat.solvers import DIRECT
from heat.tuner import Tuner

TOLS = (1e-4, 1e-6, 1e-8)


def load(path: Path):
    state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    net = Tuner(**state["settings"])
    net.load_state_dict(state["net"])
    return fast.compiled(net)


def methods(nets) -> dict:
    table = {"Jacobi": (fast.jacobi_setup, fast.jacobi_cg), "Incomplete Cholesky": (fast.cholesky_setup, fast.cholesky_cg),
             "Multigrid": (fast.multigrid_setup, fast.multigrid_cg)}
    for name, net in nets.items():
        table[name] = (lambda d, e, s, net=net: fast.tuned_setup(d, e, s, net), fast.multigrid_cg)
    return table


def simulate(fields, fixed, setup, cg, tol) -> tuple[float, float, int, float]:
    """Seconds in setup, seconds in CG, iterations, and the worst final residual, over all steps."""
    building = solving = worst = 0.0
    iterations, data = 0, None
    for d, e, s, f, start in fields:
        x = start.copy()
        begin = time.perf_counter()
        if data is None or not fixed:
            data = setup(d, e, s)
        middle = time.perf_counter()
        count, residual = cg(d, e, s, f, x, data, tol, 20_000)
        solving += time.perf_counter() - middle
        building += middle - begin
        iterations += count
        worst = max(worst, residual)
    return building, solving, iterations, worst


def direct(systems, fixed) -> tuple[float, float, int, float]:
    building = solving = worst = 0.0
    solve = None
    for system in systems:
        A, b = system.matrix(), system.b.ravel()
        begin = time.perf_counter()
        if solve is None or not fixed:
            solve = DIRECT["cholmod"](A)
        middle = time.perf_counter()
        x = solve(b)
        solving += time.perf_counter() - middle
        building += middle - begin
        worst = max(worst, float(np.linalg.norm(b - A @ x) / np.linalg.norm(b)))
    return building, solving, 0, worst


def run(split, numbers, n, nets, steps, repeats, with_direct=True, skip_slow=False) -> list[dict]:
    table, records = methods(nets), []
    if skip_slow:
        table = {k: v for k, v in table.items() if k not in ("Jacobi", "Incomplete Cholesky")}
    small = Equation(split, 0, 32).solve(1)[0]  # Compile everything before the clock starts.
    warm = [tuple(fast.pad(v) for v in (small.diag, small.right, small.down, small.b, small.previous))]
    for setup, cg in table.values():
        simulate(warm, True, setup, cg, 1e-4)
    for number in numbers:
        equation = Equation(split, number, n)
        systems, fixed = equation.solve(steps), equation.family not in CHANGING
        fields = [tuple(fast.pad(v) for v in (y.diag, y.right, y.down, y.b, y.previous)) for y in systems]
        # Difficulty as in heat.dataset: Jacobi-CG iterations of the first step from zero at 1e-6.
        d, e, s, f, _ = fields[0]
        record = dict(number=number, family=equation.family, fixed=fixed, n=n, steps=steps, rows={})
        if not skip_slow:
            record["difficulty"] = int(fast.jacobi_cg(d, e, s, f, np.zeros_like(f), fast.jacobi_setup(d, e, s), 1e-6, 20_000)[0])
        for tol in TOLS:
            samples = {name: [] for name in table}
            for turn in range(repeats):  # Methods take turns, so a slow moment on the machine hits all of them.
                for name in (list(table) if turn % 2 else list(table)[::-1]):
                    samples[name].append(simulate(fields, fixed, *table[name], tol))
            for name, found in samples.items():
                building, solving = (float(np.median([v[k] for v in found])) for k in (0, 1))
                assert found[0][3] <= tol, (number, name, tol, found[0][3])
                record["rows"][f"{name} {tol:.0e}"] = dict(ms=1e3 * (building + solving) / steps, setup_ms=1e3 * building / steps,
                                                           iterations=found[0][2] / steps)
        if with_direct:
            building, solving, _, _ = direct(systems, fixed)
            record["rows"]["Sparse Cholesky"] = dict(ms=1e3 * (building + solving) / steps, setup_ms=1e3 * building / steps, iterations=0)
        records.append(record)
    return records


def interval(values, draws=4000) -> tuple[float, float]:
    index = np.random.default_rng(0).integers(0, len(values), (draws, len(values)))
    return tuple(np.percentile(np.asarray(values)[index].mean(1), [2.5, 97.5]))


def table_of(records, names) -> str:
    lines = [f"{len(records)} equations, {records[0]['n']} x {records[0]['n']} cells, {records[0]['steps']} time steps each. Means per time step.", "",
             "| Method | " + " | ".join(f"Steps {t:.0e} | ms {t:.0e}" for t in TOLS) + " |", "|:--|" + "--:|" * (2 * len(TOLS))]
    for name in names:
        cells = []
        for tol in TOLS:
            rows = [r["rows"].get(f"{name} {tol:.0e}", r["rows"].get(name)) for r in records]
            cells += [f"{np.mean([r['iterations'] for r in rows]):.2f}", f"{np.mean([r['ms'] for r in rows]):.2f}"]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")
    for name in names:
        if name.startswith("Tuned"):
            for tol in TOLS:
                saved = [1 - r["rows"][f"{name} {tol:.0e}"]["ms"] / r["rows"][f"Multigrid {tol:.0e}"]["ms"] for r in records]
                low, high = interval(saved)
                lines.append(f"- {name}, {tol:.0e}: {100 * np.mean(saved):+.1f}% time saved against standard multigrid, 95% interval "
                             f"{100 * low:+.1f}% to {100 * high:+.1f}%, faster on {sum(v > 0 for v in saved)} of {len(saved)}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tuner", type=Path, nargs="+", required=True)
    parser.add_argument("--constants", type=Path)
    parser.add_argument("--split", default="val", choices=("tune", "val"))
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--fast-only", action="store_true", help="skip Jacobi, incomplete Cholesky and the direct solver")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    nets = {"Tuned constants": load(args.constants)} if args.constants else {}
    nets |= {"Tuned network" + (f" {p.name}" if len(args.tuner) > 1 else ""): load(p) for p in args.tuner}
    records = run(args.split, range(args.first, args.first + args.count), args.n, nets, args.steps, args.repeats, not args.fast_only, args.fast_only)
    names = [n for n in ("Jacobi", "Incomplete Cholesky", "Sparse Cholesky", "Multigrid", *nets) if not args.fast_only or n in ("Multigrid", *nets)]
    text = table_of(records, names)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f"steps-{args.n}.json").write_text(json.dumps(records))
        (args.output / f"steps-{args.n}.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
