"""Build the heat equation set, with equal numbers of easy, medium and hard equations.

    python -m heat.dataset --output data/heat --train 1000 --val 100

Difficulty is measured, not judged: it is the number of Jacobi-CG iterations that the first
time step needs from a zero start, at a relative residual of 1e-6.
"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from heat.equations import FAMILIES, STEPS, Equation
from heat.solvers import cg, jacobi

GROUPS = ("easy", "medium", "hard")
LIMITS = (100, 200)  # Easy is at most 100 iterations, hard is more than 200. Set on 300 tuning equations.
KEEP = (2, 4, 6)  # Time steps that are saved from each equation. Step 1 has no history.


def iterations(number: int, split: str, n: int) -> int:
    equation = Equation(split, number, n)
    system = equation.system(equation.start, equation.start, 1)
    A = system.matrix()
    return cg(A, system.b.ravel(), None, jacobi(A), (1e-6,))[1e-6][1]


def group_of(count: int) -> str:
    return GROUPS[sum(count > limit for limit in LIMITS)]


def choose(split: str, per_group: int, n: int, pool) -> list[tuple[int, str, int]]:
    """The first equations of each difficulty, as (number, group, iterations)."""
    chosen, room, start, block = [], Counter({g: per_group for g in GROUPS}), 0, max(200, per_group)
    while sum(room.values()):
        numbers = range(start, start + block)
        for number, count in zip(numbers, pool.map(partial(iterations, split=split, n=n), numbers, chunksize=16)):
            group = group_of(count)
            if room[group]:
                room[group] -= 1
                chosen.append((number, group, count))
        start += block
        if start > 100 * per_group + 2000:
            raise RuntimeError(f"Too few equations of some difficulty on this grid: {dict(room)} missing")
    return chosen


def samples(number: int, split: str, n: int) -> dict[str, np.ndarray]:
    """Network inputs and targets for the saved steps of one equation."""
    rows = []
    for system in np.array(Equation(split, number, n).solve(), dtype=object)[np.array(KEEP) - 1]:
        A = system.matrix()
        residual = system.b.ravel() - A @ system.previous.ravel()
        change = system.x.ravel() - system.previous.ravel()
        # What is left of the diagonal after the couplings. Taken here because it is lost to rounding in float32.
        slack = A @ np.ones(n * n)
        rows.append([system.diag, system.right, system.down, residual.reshape(n, n), change.reshape(n, n), slack.reshape(n, n)])
    data = np.array(rows, dtype=np.float32)
    return dict(zip(("diag", "right", "down", "residual", "change", "slack"), data.swapaxes(0, 1)))


def build(output: Path, split: str, per_group: int, n: int, pool) -> None:
    chosen = choose(split, per_group, n, pool)
    parts = list(pool.map(partial(samples, split=split, n=n), [c[0] for c in chosen], chunksize=16))
    arrays = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    names = list(FAMILIES)
    index = dict(number=np.repeat([c[0] for c in chosen], len(KEEP)), group=np.repeat([GROUPS.index(c[1]) for c in chosen], len(KEEP)),
                 iterations=np.repeat([c[2] for c in chosen], len(KEEP)))
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / f"{split}-{n}.npz", **arrays, **index)
    families = {g: dict(Counter(names[c[0] % len(names)] for c in chosen if c[1] == g)) for g in GROUPS}
    summary = dict(split=split, grid=n, equations=len(chosen), systems=len(chosen) * len(KEEP), steps_simulated=STEPS,
                   limits=LIMITS, families=families, chosen=chosen)
    (output / f"{split}-{n}.json").write_text(json.dumps(summary))
    print(f"{split}, {n} x {n}: {len(chosen)} equations, {len(chosen) * len(KEEP)} systems", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=int, default=1000, help="training equations per difficulty")
    parser.add_argument("--val", type=int, default=100, help="validation equations per difficulty")
    parser.add_argument("--n", type=int, default=64)
    args = parser.parse_args()
    with ProcessPoolExecutor() as pool:
        for split, count in (("train", args.train), ("val", args.val)):
            build(args.output, split, count, args.n, pool)


if __name__ == "__main__":
    main()
