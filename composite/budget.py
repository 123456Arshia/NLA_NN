"""Choose the starting guess and print the time a network may use, from the baseline alone.

    python -m composite.budget
"""
from __future__ import annotations

import argparse

import numpy as np

from composite.baseline import BASELINE, candidates, measure
from composite.problems import make

GUESSES = {-1: "zero", 0: "previous solution", 1: "extrapolated from 2", 2: "extrapolated from 3"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=25)
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()
    method = candidates()[BASELINE]
    measure(make("train", 0, 256, 32), method, 3)
    problems = [make("val", k) for k in range(args.count)]
    print("| Starting guess | Iterations per step, median | mean | ms per step, median |\n|:--|--:|--:|--:|")
    best, found = None, {}
    for guess, name in GUESSES.items():
        rows = found[guess] = [measure(p, method, args.steps, guess) for p in problems]
        counts, times = np.array([r["iterations"] for r in rows]) / args.steps, 1e3 * np.array([r["solve"] for r in rows]) / args.steps
        print(f"| {name} | {np.median(counts):.2f} | {counts.mean():.2f} | {np.median(times):.1f} |")
        best = guess if best is None or np.median(times) < best[1] else best[0], min(np.median(times), best[1] if best else np.inf)
    rows = found[best[0]]
    setup, step = 1e3 * np.median([r["setup"] for r in rows]), 1e3 * np.median([r["solve"] for r in rows]) / args.steps
    count = np.median([r["iterations"] for r in rows]) / args.steps
    print(f"\nBest guess: {GUESSES[best[0]]}. Baseline: {setup:.1f} ms set-up, then {step:.1f} ms and {count:.1f} iterations per step.\n")
    cuts = (0.1, 0.15, 0.2, 0.3, 0.5)
    print("Most time in ms that one network run may take and still finish 10% ahead, by the share of iterations it saves:\n")
    print("| Steps | Baseline ms | " + " | ".join(f"saves {100 * c:.0f}%" for c in cuts) + " | any network, at one iteration per step |")
    print("|--:|--:|" + "--:|" * (len(cuts) + 1))
    for steps in (1, 10, 100, 1000):
        whole = setup + steps * step
        room = [0.9 * whole - setup - steps * step * (1 - c) for c in cuts] + [0.9 * whole - setup - steps * step / count]
        print(f"| {steps} | {whole:.0f} | " + " | ".join(f"{v:.0f}" if v > 0 else "none" for v in room) + " |")
    print(f"\nA guess network runs at every step, so it must cost less than the iterations it removes: {step / count:.1f} ms for each one.")


if __name__ == "__main__":
    main()
