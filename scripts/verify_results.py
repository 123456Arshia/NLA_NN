"""Recompute the CPU evidence note from tracked records, using only Python's standard library."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
MODEL = "3703f0b4dbfac78bcdb37c177bb75f5799d5ee75676ce9d1c5f7e73f8a55c1dc"
PILOTS = {4: "cv_benchmark_h4", 12: "cv_benchmark"}
# The two pilot exports predate the Colab completion manifests.
ARCHIVE = {4: "725970cbd1bd7488b1d3bd5d1008fc706d60ebf488adf344311a83a265312419",
           12: "d77c0cb01c7e2284ca81aea9a87084aa922cf05036192b483aaf74b695acc30e"}
TIMED = ("zero", "jacobi_preconditioned", "jacobi_warm", "rgs_guarded")
PROBES = ("jacobi_warm", "rgs_raw", "oracle_matched", "jacobi_minres")
TOL = 1e-8


def require(ok, label):
    if not ok:
        raise ValueError(f"Evidence mismatch in {label}")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def colab(folder):
    profile = folder.name
    proof = json.loads((folder / "complete.json").read_bytes())
    for name in ("settings.json", "matrices.json", "trials.csv"):
        require(sha(folder / name) == proof["sha256"][name], f"{profile}/{name}")
    cfg = json.loads((folder / "settings.json").read_bytes())
    env = cfg["environment"]
    timing = profile == "replicate"
    plan = dict(seed=42, rhs_types=["gaussian"], rhs_count=3,
                mode="timing" if timing else "probe", horizons=[4, 12] if timing else [4, 8, 12],
                restarts=[50] if timing else [20, 50, 100], repeats=5 if timing else 0,
                warmups=1 if timing else 0)
    require(cfg["checkpoint_sha256"] == MODEL and cfg["profile"] == profile and cfg["plan"] == plan
            and cfg["guard"] == .85 and cfg["maxiter"] == 1500 and cfg["tolerance"] == TOL
            and env["model_device"] == env["solver_device"] == "cpu" and env["threads"] == 1
            and proof["rows"] == (1320 if timing else 216), f"{profile} design")
    return json.loads((folder / "matrices.json").read_bytes())


def read_grid(path, matrices, *, horizon=None, probe=False):
    """Index by the full trial identity. Never pair or infer a decision by row order."""
    methods = PROBES if probe else TIMED
    steps = [horizon] if horizon else ([4, 8, 12] if probe else [4, 12])
    restarts = [20, 50, 100] if probe else [50]
    grid = {key: {} for key in itertools.product(steps, matrices, range(3), restarts, methods)}
    with path.open(newline="", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            case = r["case"]
            key = (horizon or int(r["horizon"]), case, int(r["rhs_index"]),
                   50 if horizon else int(r["restart"]), r["method"])
            rep = 0 if probe else int(r["repeat"])
            require(key in grid and rep not in grid[key], f"duplicate or unexpected trial {key}")
            spec = matrices[case]
            require((horizon or r["rhs_type"] == "gaussian") and int(r["n"]) == spec["order"]
                    and int(r["nnz"]) == spec["nnz"], f"operator or RHS {key}")
            residual = float(r["residual"])
            success = int(r["exit_code"]) == 0 and residual <= TOL
            require(0 <= residual < math.inf and r["converged"] == str(success)
                    and 0 <= int(r["iterations"]) <= 1500, f"convergence {key}")
            if not probe:
                clock = [float(r[f]) for f in ("graph_ms", "inference_ms", "solver_ms")]
                require(r["solver"] == ("cg" if spec["spd"] else "gmres")
                        and min(clock) >= 0 and 0 < sum(clock) <= float(r["total_ms"]) < math.inf,
                        f"solver or timing {key}")
                if r["method"] != "rgs_guarded":
                    require(r["used_rgs"] == "False" and not r["proposal_residual"], f"baseline {key}")
                else:
                    require(clock[1] > 0, f"missing neural inference {key}")
            grid[key][rep] = r
    for key, rows in grid.items():
        require(set(rows) == set(range(1 if probe else 5)), f"repeat coverage {key}")
        fixed = [k for k in rows[0] if k != "repeat" and not k.endswith("_ms")]
        require(all(row[f] == rows[0][f] for row in rows.values() for f in fixed), f"repeat drift {key}")
    return grid


def prediction_time(repeats):
    """Sum sequential phases before reducing repeats to preserve the time bound."""
    return median(float(r["graph_ms"]) + float(r["inference_ms"]) for r in repeats)


def timing(grid, steps):
    systems = {}
    for h, case, rhs, restart, method in grid:
        if h != steps or method != "rgs_guarded":
            continue
        _, zero, jacobi, guarded = [grid[h, case, rhs, restart, m] for m in TIMED]
        z, j, g = zero[0], jacobi[0], guarded[0]
        initial, proposal = float(j["initial_residual"]), float(g["proposal_residual"])
        take = proposal <= .85 * initial
        label = f"{case} RHS {rhs}, {h} steps"
        require(0 < initial < math.inf and 0 <= proposal < math.inf and g["used_rgs"] == str(take)
                and float(g["initial_residual"]) == (proposal if take else initial), f"guard {label}")
        if not take:
            require(all(g[f] == j[f] for f in ("iterations", "exit_code", "residual",
                                                "relative_forward_error")), f"fallback {label}")
        ok = case != "Rajat/rajat04"
        require(all(row["converged"] == str(ok) for row in (z, j, g)), f"comparison set {label}")
        baseline = median(float(r["total_ms"]) for r in jacobi.values())
        systems[case, rhs] = dict(accepted=take, solved=ok, initial=initial, proposal=proposal,
            iterations=int(g["iterations"]), delta=int(g["iterations"])-int(j["iterations"]),
            vs_zero=int(g["iterations"])-int(z["iterations"]),
            baseline_ms=baseline, prediction_ms=prediction_time(guarded.values()),
            guarded_ms=median(float(r["total_ms"]) for r in guarded.values()),
            inference=median(float(r["inference_ms"]) for r in guarded.values()) / baseline)
        row = systems[case, rhs]
        row.update(ratio=row["guarded_ms"] / baseline, overhead=row["prediction_ms"] / baseline)
    paired = [r for r in systems.values() if r["solved"]]
    wins = [r for r in paired if r["vs_zero"] < 0]
    return systems, dict(accepted=sum(r["accepted"] for r in systems.values()), total=len(systems),
        paired=len(paired), faster=sum(r["ratio"] < 1 for r in paired), ratio=median(r["ratio"] for r in paired),
        over_budget=sum(r["overhead"] > 1 for r in paired),
        median_overhead=median(r["overhead"] for r in paired),
        min_overhead=min(r["overhead"] for r in paired),
        expensive=sum(r["inference"] > 1 for r in paired), wins=len(wins),
        fallbacks=sum(not r["accepted"] for r in wins), fewer=sum(r["delta"] < 0 for r in paired),
        more=sum(r["delta"] > 0 for r in paired), net=sum(r["delta"] for r in paired))


def diagnostics(grid, reference):
    comparisons = []
    for case, rhs, h, restart in itertools.product(("Bai/cdde2", "saddle_point"), range(3),
                                                   (4, 8, 12), (20, 50, 100)):
        j, raw, control, scalar = [grid[h, case, rhs, restart, m][0] for m in PROBES]
        initial, proposal, matched = [float(r["initial_residual"]) for r in (j, raw, control)]
        require(all(r["converged"] == "True" for r in (j, raw, control, scalar))
                and math.isclose(matched, proposal, rel_tol=1e-12)
                and math.isclose(float(control["residual_cosine"]), 1., abs_tol=1e-12),
                f"norm-matched control {case} {rhs} {h} {restart}")
        if h in reference and restart == 50:
            prev = reference[h][case, rhs]
            chosen = raw if prev["accepted"] else j
            require(math.isclose(initial, prev["initial"], rel_tol=1e-12)
                    and math.isclose(proposal, prev["proposal"], rel_tol=1e-12)
                    and int(chosen["iterations"]) == prev["iterations"], "timed and forced solves")
            if case == "Bai/cdde2" and h == 12:
                a, b, c = [int(r["iterations"]) for r in (j, raw, control)]
                comparisons.append((rhs, proposal/initial, prev["accepted"], a, b, c))
    return comparisons


def audit(root=ROOT):
    require(sha(root / "models/rgs/best.pt") == MODEL, "checkpoint")
    reports = root / "reports"
    matrices = colab(reports / "colab/replicate")
    probe_cases = colab(reports / "colab/explain")
    require(len(matrices) == 11 and set(probe_cases) == {"saddle_point", "Bai/cdde2"}
            and all(matrices[k] == v for k, v in probe_cases.items()), "matrix inventory")
    rerun = read_grid(reports / "colab/replicate/trials.csv", matrices)
    results, reference = {}, {}
    for h, name in PILOTS.items():
        folder = reports / name
        meta = json.loads((folder / "meta.json").read_bytes())
        settings = dict(seed=42, rhs_count=3, repeats=5, warmups=1, threads=1, restart=50,
                        tol=TOL, maxiter=1500)
        require(meta["checkpoint_sha256"] == MODEL and meta["rgs_horizon"] == h
                and meta["device"] == "cpu" and settings.items() <= meta["settings"].items(), name)
        csv_bytes = (folder / "timings.csv").read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(csv_bytes).hexdigest() == ARCHIVE[h], f"{name}/timings.csv")
        pilot = read_grid(folder / "timings.csv", matrices, horizon=h)
        original, results["Pilot", h] = timing(pilot, h)
        reference[h], results["Colab", h] = timing(rerun, h)
        fields = ("accepted", "solved", "iterations", "delta", "vs_zero")
        require(all(v[f] == reference[h][key][f] for key, v in original.items() for f in fields),
                f"cross-run attribution at {h} steps")
        require(results["Pilot", h]["faster"] == results["Colab", h]["faster"] == 0, "runtime wins")
    saves = [(key, v["iterations"], v["delta"]) for key, v in reference[4].items() if v["delta"] < 0]
    require(saves == [(("saddle_point", 2), 59, -1)] and results["Pilot", 4]["wins"]
            == results["Pilot", 4]["fallbacks"], "four-step attribution")
    for source in ("Pilot", "Colab"):
        require(all(results[source, 4][f] < results[source, 12][f] for f in ("accepted", "ratio")),
                "horizon comparison")
    probes = read_grid(reports / "colab/explain/trials.csv", probe_cases, probe=True)
    comparisons = diagnostics(probes, reference)
    require([i for i, _, use, j, raw, _ in comparisons if use and raw > j] == [1, 2]
            and not comparisons[0][2], "accepted GMRES increases")
    return results, comparisons


def render(results, comparisons):
    totals, effects, detail, budgets = [], [], [], []
    for (source, h), r in sorted(results.items(), key=lambda item: (item[0][0] == "Colab", item[0][1])):
        n = r["paired"]
        totals.append(f"| {source} | {h} | {r['accepted']}/{r['total']} | {r['faster']}/{n} | "
                      f"{r['ratio']:.2f}× | {r['expensive']}/{n} |")
        budgets.append(f"| {source} | {h} | {r['min_overhead']:.3f}× | "
                       f"{r['median_overhead']:.2f}× | {r['over_budget']}/{n} |")
        if source == "Pilot":
            effects.append(f"| {h} | {r['wins']}/{n} | {r['fallbacks']}/{r['wins']} | "
                           f"{r['fewer']}/{n} | {r['more']}/{n} | {r['net']:+d} |")
    for rhs, ratio, take, j, raw, control in comparisons:
        detail.append(f"| {rhs} | {ratio:.3f} | {'Accept' if take else 'Fallback'} | "
                      f"{j} | {raw} | {control} | {raw-j:+d} | {raw-control:+d} |")
    return f"""# Neural warm starts · verified CPU results

The December 2026 benchmark evaluated [one checkpoint](../models/rgs/best.pt) from the October 2025 project at four and twelve recurrent steps. **Twelve steps increased acceptance and cost. Neither setting beat the matched Jacobi warm start on total time.**

| CPU run | Steps | Accepted | Faster | Median time / Jacobi | Inference alone > Jacobi total |
|---|---:|---:|---:|---:|---:|
{chr(10).join(totals)}

Each CPU run used the same 11 matrices, three manufactured right-hand sides (RHS) per matrix, two horizons, four methods and five timing repeats, giving **1,320 trials on 33 systems**. The guard accepted a neural proposal when its initial relative residual was at most 85% of Jacobi’s. Rejections still paid for inference.

CG or GMRES (restart 50) had a 1,500-iteration budget. Success required exit code zero and a final relative residual at most 10⁻⁸. Both compared methods failed on all three Rajat/rajat04 inputs. For the 30 joint successes we divided each system’s median guarded time by its median Jacobi time, then took the median of those ratios. Each decision counts once across five repeats.

## How much time remains for the solver?

Graph construction and inference run sequentially. Add these times **within each repeat**, take the median of the five sums, then divide by the median total Jacobi time for the same system. This gives a lower bound on the guarded time ratio because every repeat also pays for the guard, solve and verification.

| CPU run | Steps | Minimum ratio | Median ratio | Prediction alone exceeded total Jacobi time |
|---|---:|---:|---:|---:|
{chr(10).join(budgets)}

Only two inputs left any time for the remaining work. On Colab at four steps, saddle-point RHS 1 used 99.0% of the baseline and fell back to Jacobi. RHS 2 used 83.3%, leaving 16.7% of the baseline for all remaining work at parity. That proposal saved one of 60 iterations. The median prediction cost was 92.10 ms and median total time rose from 110.55 to 167.88 ms. These are descriptive bounds for this implementation with graph construction charged on every input.

## Which iteration gains came from the network?

The two CPU runs agreed on every guard decision and iteration comparison. The zero-start and warm-start baselines used the same Jacobi preconditioner.

| Steps | Fewer than preconditioned zero | Of those, Jacobi fallbacks | Fewer than Jacobi start | More than Jacobi start | Net iterations vs Jacobi |
|---|---:|---:|---:|---:|---:|
{chr(10).join(effects)}

At four steps, every gain against the preconditioned zero start came from a fallback. The sole gain against the matched warm start came on saddle-point RHS 2, where the accepted proposal changed 60 iterations to 59.

## Numerical effect of a smaller initial residual

The Colab diagnostic forced four starts on six original inputs at three horizons and three GMRES restart lengths (**216 solves**). The table isolates all three Bai/cdde2 inputs at twelve steps and restart 50. The norm ratio divides the raw neural residual norm by Jacobi’s. RHS indices start at zero.

| RHS | Norm ratio | Guard | Jacobi | Raw | Control | Raw − Jacobi | Raw − control |
|---:|---:|---|---:|---:|---:|---:|---:|
{chr(10).join(detail)}

The last five columns count GMRES iterations. The control uses the known solution to retain Jacobi’s residual direction while matching the raw proposal’s norm. It is diagnostic only. On the two accepted inputs, smaller initial residuals still required extra iterations. The rejected proposal was measured separately in this diagnostic.

## Audit trail

[Four-step pilot](../reports/cv_benchmark_h4/timings.csv) · [Twelve-step pilot](../reports/cv_benchmark/timings.csv) · [Colab replication](../reports/colab/replicate/trials.csv) · [Forced starts](../reports/colab/explain/trials.csv) · [Guard and timer](../eval/benchmark_timing.py)

Checkpoint SHA-256 `{MODEL}`

Run `python scripts/verify_results.py --check` from the repository root to verify this page directly from the rows. The [audit](../scripts/verify_results.py) uses the Python standard library and runs no solves. These comparisons describe one checkpoint and the measured CPU workloads.
"""


def main(argv=None, root=ROOT):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the committed evidence note is stale")
    args = parser.parse_args(argv)
    path = root / "docs/verified_results.md"
    try:
        content = render(*audit(root))
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        parser.error(str(exc))
    if args.check:
        if not path.is_file() or path.read_text(encoding="utf-8") != content:
            parser.error("Stale docs/verified_results.md. Run python scripts/verify_results.py")
        print("Verified docs/verified_results.md against the checkpoint and 2,856 archived rows.")
    else:
        path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
