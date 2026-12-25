"""Turn the raw timings into network time budgets. See PROTOCOL.md.

    python analyse.py results/raw --output results
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

TOLS, COUNTS, MARGIN = ("1e-02", "1e-04", "1e-06", "1e-08"), (1, 10, 100), 0.1
SAFETY = 0.99
SOLVERS = ("jacobi", "multigrid")
STARTS = ("zero", "sweeps_12", "pod")


def baseline_totals(records, tol, count, previous=None) -> dict[str, np.ndarray]:
    """Total seconds per matrix for every baseline."""
    totals = {}
    for name in records[0]["direct"]:
        totals[f"direct ({name})"] = np.array([r["setup"][name] + count * (r["direct"][name]["seconds"] + r["verify"]) for r in records])
    for solver in SOLVERS:
        for start in STARTS + ((previous,) if previous else ()):
            totals[f"{solver}-CG, {start}"] = np.array([
                r["setup"][solver] + (r["setup"]["pod"] if start == "pod" else 0.0)
                + count * (r["starts"][start] + r["cg"][solver][start][tol]["seconds"] + r["verify"]) for r in records])
    return totals


def interval(values, draws=10_000) -> tuple[float, float]:
    index = np.random.default_rng(0).integers(0, len(values), (draws, len(values)))
    return tuple(np.percentile(np.asarray(values)[index].mean(axis=1), [2.5, 97.5]))


def time_from_error(record, solver, tol, error) -> float:
    """CG time from (1 - error) x, read off the zero start's history."""
    target = SAFETY * float(tol) / error
    return next(t for t, size in record["history"][solver] if size <= target)


def analyse(case) -> list[dict]:
    records, network, rows = case["records"], case["network"], []
    for tol in TOLS:
        for count in COUNTS:
            for loads, previous in (("unrelated", None), ("change 10%", "previous_0.1"), ("change 1%", "previous_0.01")):
                totals = baseline_totals(records, tol, count, previous)
                name = min(totals, key=lambda k: totals[k].mean())
                best = totals[name]
                allowed = {s: ((1 - MARGIN) * best - np.array([r["setup"][s] for r in records])) / count
                           - np.array([r["verify"] for r in records]) for s in SOLVERS}
                shared = dict(case=case["case"], unknowns=records[0]["unknowns"], matrices=len(records), tol=tol, loads_per_matrix=count,
                              loads=loads, best_baseline=name, baseline_ms=1e3 * best.mean() / count,
                              unet8_ms=1e3 * network["8"]["seconds"], unet16_ms=1e3 * network["16"]["seconds"])
                for shape in ("proportional", "smooth", "rough"):
                    for error in ("0.1", "0.01", "0.001"):
                        budgets = {s: allowed[s] - np.array([r["cg"][s][f"{shape}_{error}"][tol]["seconds"] for r in records]) for s in SOLVERS}
                        solver = max(budgets, key=lambda s: budgets[s].mean())
                        low, high = interval(budgets[solver])
                        zero, used = (np.mean([r["cg"][solver][k][tol]["iterations"] for r in records]) for k in ("zero", f"{shape}_{error}"))
                        rows.append(shared | dict(shape=shape, error=error, solver=solver, iterations_zero=zero, iterations_guess=used,
                                                  budget_ms=1e3 * budgets[solver].mean(), low_ms=1e3 * low, high_ms=1e3 * high,
                                                  beats_unet8=bool(low > network["8"]["seconds"]), beats_unet16=bool(low > network["16"]["seconds"])))
                # Largest proportional error that still wins, for a free network and for the small U-Net.
                needed = {}
                for label, cost in (("free", 0.0), ("unet8", network["8"]["seconds"])):
                    needed[label] = next((e for e in np.logspace(0, -8, 161) if max(
                        np.mean(allowed[s] - [time_from_error(r, s, tol, e) for r in records]) for s in SOLVERS) > cost), 0.0)
                for row in rows[-9:]:
                    row.update(error_needed_free=needed["free"], error_needed_unet8=needed["unet8"])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = [json.loads(p.read_text()) for p in sorted(args.raw.glob("*.json"))]
    solves = [t for c in cases for r in c["records"] for s in r["cg"].values() for v in s.values() for t in (v[k] for k in TOLS)]
    rows = [row for case in cases for row in analyse(case)]
    with (args.output / "budgets.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    possible = {}
    for r in rows:
        if r["error"] == "0.01" and r["shape"] != "rough":
            possible.setdefault((r["case"], r["tol"], r["loads_per_matrix"], r["loads"]), []).append(r["beats_unet8"])
    passed = [k for k, v in possible.items() if all(v)]
    print(f"{len(cases)} cases, {len(solves)} CG results, {sum(not s['verified'] for s in solves)} failed verification")
    print("Possible at 1e-4 to 1e-8:", [k for k in passed if k[1] != "1e-02"] or "none")
    print("Possible at 1e-2 (exploratory):", [k for k in passed if k[1] == "1e-02"] or "none")


if __name__ == "__main__":
    main()
