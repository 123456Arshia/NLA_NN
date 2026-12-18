"""Verify the two archived CPU pilots and print paired results as JSON.

Run from the repository root with python -m eval.audit_pilot. No model loading,
matrix downloads or third-party packages are needed. RHS indices are zero-based.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ("zero", "jacobi_preconditioned", "jacobi_warm")
RGS = "rgs_guarded"
REPEATS = 5
RHS_COUNT = 3
TOL = 1e-8
MAXITER = 1500
GUARD = 0.85  # Default in measure_case, absent from archived meta.json.


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def collapse(rows, cases: dict) -> dict:
    """Validate the full trial grid before reducing timing repeats per system."""
    groups = defaultdict(list)
    for r in rows:
        key = (r["case"], int(r["rhs_index"]), r["method"])
        groups[key].append(r)
    expected = {(c, i, m) for c in cases for i in range(RHS_COUNT) for m in (*BASELINES, RGS)}
    check(set(groups) == expected, f"Unexpected or missing groups: {set(groups) ^ expected}")

    systems = defaultdict(dict)
    for (case, rhs, method), runs in groups.items():
        label = f"{case} RHS {rhs} {method}"
        check(sorted(int(r["repeat"]) for r in runs) == list(range(REPEATS)), f"Repeat grid: {label}")
        # The archived CPU runs are deterministic apart from clocks and ordering.
        fixed = {k for k in runs[0] if k != "repeat" and not k.endswith("_ms")}
        check(all(r[k] == runs[0][k] for r in runs for k in fixed), f"Repeat disagreement: {label}")
        timings = ("graph_ms", "inference_ms", "solver_ms", "total_ms")
        for r in runs:
            graph, inference, solve, total = (float(r[k]) for k in timings)
            check(0 < total < math.inf and min(graph, inference, solve) >= 0
                  and graph + inference + solve <= total, f"Invalid timing: {label}")
        row = runs[0]
        solver = "cg" if cases[case]["spd"] else "gmres"
        check(row["solver"] == solver and 0 <= int(row["iterations"]) <= MAXITER, f"Solver: {label}")
        residual = float(row["residual"])
        converged = int(row["exit_code"]) == 0 and residual <= TOL
        check(0 <= residual < math.inf and row["converged"] == str(converged), f"Convergence: {label}")
        if method != RGS:
            check(row["used_rgs"] == "False" and not row["proposal_residual"], f"Baseline: {label}")
        systems[case, rhs][method] = {
            "converged": converged, "iterations": int(row["iterations"]),
            "initial": float(row["initial_residual"]), "residual": residual,
            "total_ms": median(float(r["total_ms"]) for r in runs),
            "inference_ms": median(float(r["inference_ms"]) for r in runs),
            "proposal": float(row["proposal_residual"]) if method == RGS else None,
            "used_rgs": row["used_rgs"],
        }
    return systems


def compare(systems: dict, baseline: str) -> dict:
    pairs = [(m[RGS], m[baseline]) for m in systems.values()
             if m[RGS]["converged"] and m[baseline]["converged"]]
    ratios = [n["total_ms"] / b["total_ms"] for n, b in pairs]
    inference_ratios = [n["inference_ms"] / b["total_ms"] for n, b in pairs]
    deltas = [n["iterations"] - b["iterations"] for n, b in pairs]
    return {
        "jointly_converged_systems": len(pairs),
        "median_total_time_ratio_rgs_over_baseline": median(ratios),
        "min_time_ratio": min(ratios), "max_time_ratio": max(ratios),
        "systems_with_lower_total_time": sum(r < 1 for r in ratios),
        "systems_inference_ms_above_baseline_total_ms": sum(r > 1 for r in inference_ratios),
        "min_inference_over_baseline_total": min(inference_ratios),
        "median_inference_over_baseline_total": median(inference_ratios),
        "median_iteration_delta_rgs_minus_baseline": median(deltas),
        "systems_with_fewer_iterations": sum(d < 0 for d in deltas),
        "systems_with_more_iterations": sum(d > 0 for d in deltas),
        "sum_iteration_delta": sum(deltas),
    }


def audit(rows: list[dict], summary: dict) -> dict:
    systems = collapse(rows, summary["cases"])
    accepted = []
    improved = 0
    for (case, rhs), methods in sorted(systems.items()):
        n, j = methods[RGS], methods["jacobi_warm"]
        check(0 < j["initial"] < math.inf and 0 <= n["proposal"] < math.inf, f"Residuals: {case} {rhs}")
        use = n["proposal"] <= GUARD * j["initial"]
        improved += n["proposal"] < j["initial"]
        check(n["used_rgs"] == str(use), f"Guard decision: {case} {rhs}")
        if use:
            check(n["initial"] == n["proposal"], f"Selected residual: {case} {rhs}")
            accepted.append({
                "case": case, "rhs_index": rhs,
                "proposal_residual": n["proposal"], "jacobi_residual": j["initial"],
                "residual_ratio": n["proposal"] / j["initial"],
                "jacobi_iterations": j["iterations"], "rgs_iterations": n["iterations"],
                "iteration_delta": n["iterations"] - j["iterations"],
                "time_ratio": n["total_ms"] / j["total_ms"] if n["converged"] and j["converged"] else None,
            })
        else:
            check(all(n[k] == j[k] for k in ("initial", "iterations", "residual", "converged")),
                  f"Jacobi fallback: {case} {rhs}")

    counts = {m: sum(s[m]["converged"] for s in systems.values()) for m in (*BASELINES, RGS)}
    paired = {b: compare(systems, b) for b in BASELINES}
    # Published summaries serve only as cross-checks for the recomputed results.
    overall = summary["overall"]
    check(len(systems) == overall["systems"] == 33, "Unexpected pilot size")
    check(len(accepted) == overall["methods"][RGS]["systems_with_rgs_accepted"], "Acceptance count")
    for method, count in counts.items():
        check(count == overall["methods"][method]["systems_converged"], f"Convergence count: {method}")
    for baseline, stats in overall["paired_rgs_comparisons"].items():
        for field, value in stats.items():
            check(paired[baseline][field] == value, f"Archived summary mismatch: {baseline} {field}")
    return {"trials": len(rows), "systems": len(systems), "systems_converged": counts,
            "lower_proposal_residual_than_jacobi": improved, "accepted_count": len(accepted),
            "accepted": accepted, "paired_rgs_comparisons": paired}


def main() -> None:
    digest = hashlib.sha256((ROOT / "models/rgs/best.pt").read_bytes()).hexdigest()
    reports = {}
    for horizon, name in [(4, "cv_benchmark_h4"), (12, "cv_benchmark")]:
        path = ROOT / "reports" / name
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        check(meta["checkpoint_sha256"] == digest and meta["rgs_horizon"] == horizon, f"Model: {name}")
        settings = {"repeats": REPEATS, "rhs_count": RHS_COUNT, "tol": TOL,
                    "maxiter": MAXITER, "seed": 42, "restart": 50}
        check(settings.items() <= meta["settings"].items(), f"Settings: {name}")
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        with (path / "timings.csv").open(newline="", encoding="utf-8") as f:
            reports[horizon] = audit(list(csv.DictReader(f)), summary)
    print(json.dumps({"checkpoint_sha256": digest, "horizons": reports}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
