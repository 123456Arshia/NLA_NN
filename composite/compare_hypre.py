"""Time our 3D box multigrid against hypre on the same time steps, one CPU thread.

    mpicc -O3 -march=native -I/usr/include/hypre composite/hypre_reference.c -lHYPRE -lm -o hypre_reference
    python -m composite.compare_hypre --program ./hypre_reference --count 15
"""
from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from composite.kernels3 import box_setup, simulate
from composite.problems3 import INNER, make

OUTSIDE = {"hypre PFMG": ("pfmg", "2"), "hypre BoomerAMG, 0.25": ("boomer", "25"), "hypre BoomerAMG, 0.5": ("boomer", "50")}
OURS = {"box, V": {}, "box, W from grid 3": dict(cycles=2, twice_from=2)}
WARM = 3  # The guess needs three earlier solutions.


def write(path: Path, p, steps: int) -> None:
    """The matrix, right-hand sides and extrapolated guesses, in the format of hypre_reference.c."""
    data, amplitude = box_setup(p.d, p.x, p.y, p.z), p.amplitude(steps + WARM)
    past, state = [p.start[INNER]] * 3, p.start
    with path.open("wb") as file:
        np.array([p.k.shape[0], steps], np.int64).tofile(file)
        for part in (p.d, p.x, p.y, p.z):
            np.ascontiguousarray(part[INNER]).tofile(file)
        for t in range(steps + WARM):
            right = state[INNER] + sum(a * load[INNER] for a, load in zip(amplitude[t], p.loads))
            guess = 3 * (past[2] - past[1]) + past[0]
            state = simulate(p.d, p.x, p.y, p.z, p.loads, amplitude[t:t + 1], state, data, 0, 1e-10, 300)[2]
            past = past[1:] + [state[INNER].copy()]
            if t >= WARM:
                right.tofile(file)
                guess.tofile(file)


def ours(p, options, steps: int, tol: float) -> tuple[float, float, float, float]:
    begin = time.perf_counter()
    data = box_setup(p.d, p.x, p.y, p.z, **options)
    middle = time.perf_counter()
    counts, residuals, _ = simulate(p.d, p.x, p.y, p.z, p.loads, p.amplitude(steps + WARM), p.start, data, 2, tol, 500)
    each = (time.perf_counter() - middle) / counts.sum()
    return 1e3 * (middle - begin), 1e3 * each * counts[WARM:].sum(), counts[WARM:].sum(), residuals.max()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--program", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=15)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--tol", type=float, default=1e-8)
    args = parser.parse_args()
    found = {name: [] for name in (*OUTSIDE, *OURS)}
    ours(make("train", 0, args.n), {}, 1, args.tol)  # Compile first.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "steps.bin"
        for number in range(args.first, args.first + args.count):
            p = make(args.split, number, args.n)
            write(path, p, args.steps)
            for name, method in OUTSIDE.items():
                run = subprocess.run([args.program.resolve(), path, *method, str(args.tol)], capture_output=True, text=True, check=True,
                                     env=os.environ | {"OMP_NUM_THREADS": "1"})
                found[name].append([float(v) for v in run.stdout.split()[-4:]])
            for name, options in OURS.items():
                found[name].append(ours(p, options, args.steps, args.tol))
    print("| Conditioner for CG | Iterations per step | ms per iteration | Set-up ms | 100 steps, s | Largest residual |\n|:--|--:|--:|--:|--:|--:|")
    for name, rows in found.items():
        setup, solve, count, worst = np.array(rows).T
        print(f"| {name} | {np.median(count) / args.steps:.1f} | {np.median(solve / count):.1f} | {np.median(setup):.0f} | "
              f"{np.median(setup + solve * 100 / args.steps) / 1e3:.1f} | {worst.max():.1e} |")


if __name__ == "__main__":
    main()
