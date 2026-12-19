"""Rebuild paired sequence results from completed runs. No solver imports or fitting."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

DRAWS, BOOT_SEED = 10_000, 20261219
METHODS = {"zero", "jacobi_preconditioned", "jacobi_warm", "previous", "extrapolate",
           "projection", "ilu", "lu", "rgs4", "rgs12", "adaptive"}
WORKLOADS = {"smooth", "low_rank", "abrupt", "independent"}
STATUSES = ("ok", "nonconverged", "resource_error", "solver_error")
NUMBERS = ("total_ms", "setup_ms", "iterations", "residual", "forward_error", "peak_rss_mib",
           "peak_gpu_mib")
FLAGS = ("accepted", "fallback", "skipped")
TRIAL = np.dtype([("status", "i1")] + [(s, "f8") for s in NUMBERS] + [(s, "?") for s in FLAGS])


def _boolean(raw):
    if raw not in ("True", "False", "1", "0"):
        raise ValueError(f"Invalid boolean {raw!r}")
    return raw in ("True", "1")


def _load(run):
    """Validate files and Cartesian product, then index without trusting row order."""
    proof = json.loads((run / "complete.json").read_text())
    hashes = proof["sha256"]
    if not {"trials.csv", "settings.json", "matrices.json"} <= hashes.keys():
        raise ValueError("Incomplete run manifest")
    for name, expected in hashes.items():
        if Path(name).name != name or hashlib.sha256((run / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Invalid path or checksum for {name}")

    cfg = json.loads((run / "settings.json").read_text())
    axes = [cfg[k] for k in ("workloads", "cases", "seeds", "methods")]
    axes += [range(cfg["repeats"]), range(cfg["steps"])]
    if any(not values or len(set(values)) != len(values) for values in axes):
        raise ValueError("Empty or duplicate trial dimension")
    shape = tuple(map(len, axes))
    if math.prod(shape) != proof["rows"]:
        raise ValueError("Row count does not match specified trial grid")
    indices = [{s: i for i, s in enumerate(values)} for values in axes]
    grid = np.empty(shape, dtype=TRIAL)
    grid["status"] = -1
    cases = {}
    with (run / "trials.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = (row["workload"], row["case"], int(row["seed"]), row["method"],
                   int(row["repeat"]), int(row["step"]))
            try:
                cell = grid[tuple(index[value] for index, value in zip(indices, key))]
            except KeyError as exc:
                raise ValueError(f"Out-of-grid trial {key}") from exc
            if cell["status"] != -1:
                raise ValueError(f"Duplicate trial {key}")
            info = (row["family"], int(row["n"]))
            if not info[0] or cases.setdefault(row["case"], info) != info:
                raise ValueError(f"Inconsistent matrix metadata {key}")
            cell["status"] = STATUSES.index(row["status"])
            ok = cell["status"] == 0
            for field in FLAGS:
                cell[field] = _boolean(row[field] or "False")
            for field in NUMBERS:
                cell[field] = float(row[field]) if row[field] else np.nan
            if _boolean(row["converged"]) != ok or (ok and not (
                    int(row["exit_code"]) == 0 and 0 <= cell["residual"] <= 1e-8)):
                raise ValueError(f"Inconsistent convergence {key}")
            if ok and not (0 < cell["total_ms"] < math.inf and 0 <= cell["setup_ms"] <= cell["total_ms"]):
                raise ValueError(f"Invalid timing {key}")
            if key[-1] and cell["setup_ms"] > 0:
                raise ValueError(f"Setup counted again {key}")
    if np.any(grid["status"] == -1):
        raise ValueError("Missing trial in completed run")
    recorded = json.loads((run / "matrices.json").read_text())
    if cases != {k: (v["family"], v["n"]) for k, v in recorded.items()}:
        raise ValueError("Trial matrix metadata disagree with matrices.json")
    return cfg, hashes, cases, grid


def _interval(values, families):
    """Sample *families*, retaining every paired observation in each sampled cluster."""
    groups = np.unique(families)
    if len(groups) < 2:
        return None, {}
    clusters = [values[families == group] for group in groups]
    # Pad for unequal cluster sizes. Padding is dropped from each draw's median.
    padded = np.full((len(groups), max(map(len, clusters))), np.nan)
    for row, subset in zip(padded, clusters):
        row[:len(subset)] = subset
    rng = np.random.default_rng(BOOT_SEED)
    samples = rng.integers(len(groups), size=(DRAWS, len(groups)))
    estimates = np.nanmedian(padded[samples].reshape(DRAWS, -1), axis=1)
    excluded = {str(g): float(np.median(values[families != g])) for g in groups}
    return np.quantile(estimates, [.025, .975]).tolist(), excluded


def _quartiles(values):
    return np.quantile(values, [.25, .5, .75]).tolist() if len(values) else [None] * 3


def _finite_stat(values, fn=np.median):
    x = values[np.isfinite(values)]
    return float(fn(x)) if x.size else None


def _method_stats(data, success, costs):
    valid = data["status"] == 0
    return dict(sequences=len(data), completed=int(success.sum()), trials=int(data.size),
                **{k: int((data["status"] == i).sum()) for i, k in enumerate(STATUSES)},
                median_sequence_ms=_finite_stat(costs[success]), median_setup_ms=_finite_stat(
                    data["setup_ms"][success, :, 0]),
                median_iterations=_finite_stat(data["iterations"][valid]),
                max_residual=_finite_stat(data["residual"][valid], np.max),
                median_forward_error=_finite_stat(data["forward_error"][valid]),
                peak_rss_mib=_finite_stat(data["peak_rss_mib"], np.max),
                peak_gpu_mib=_finite_stat(data["peak_gpu_mib"], np.max),
                fallback_fraction=float(np.mean(data["fallback"])),
                **{k: int(data[k].sum()) for k in FLAGS})


def _ratio_summary(ratio, paired):
    q25, median, q75 = _quartiles(ratio[paired])
    return dict(systems=len(ratio), paired=int(paired.sum()), q25=q25, median_ratio=median, q75=q75)


def _summarize(cfg, cases, grid):
    """The independent pairing key is matrix/workload/seed, never a timing repeat."""
    methods = cfg["methods"]
    names = [(c, seed) for c in cfg["cases"] for seed in cfg["seeds"]]
    families = np.array([cases[c][0] for c, _ in names])
    candidates = [m for m in methods if m == "adaptive" or m.startswith("adaptive_h")]
    controls = [m for m in methods if m not in candidates]
    if not controls or not candidates:
        raise ValueError("Expected adaptive and control methods")
    # Sort ties deterministically. All ablation arms share the same LU control.
    ids = [methods.index(m) for m in sorted(controls)]
    tables = {name: [] for name in ("summary", "methods", "matrices", "pairs", "prefixes")}
    results = {}
    for workload, block in zip(cfg["workloads"], grid):
        a = block.reshape(len(names), *block.shape[2:])
        # First sum steps within a repetition, then take the median of repeats.
        # Missing or failed prefixes have infinite selection cost, never zero.
        ok = (a["status"] == 0).all(axis=2)
        valid = np.logical_and.accumulate(ok, axis=-1)
        costs = np.median(np.cumsum(a["total_ms"], axis=-1), axis=2)
        costs[~valid] = np.inf
        for k, method in enumerate(methods):
            tables["methods"].append(dict(workload=workload, method=method,
                **_method_stats(a[:, k], valid[:, k, -1], costs[:, k, -1])))
        best = costs[:, ids].min(axis=1)
        winners = np.array(sorted(controls))[costs[:, ids, -1].argmin(axis=1)]
        control_ok = np.isfinite(best[:, -1])
        for candidate in candidates:
            ix = methods.index(candidate)
            cost = costs[:, ix]
            passed = valid[:, ix, -1]
            paired = passed & control_ok
            # Hold the analysis set fixed across prefixes. A different baseline
            # may be fastest for each length, conditional on prefix success.
            ratios = np.full_like(cost, np.nan)
            ratios[paired] = cost[paired] / best[paired]
            final = ratios[:, -1]
            lost = (ok[:, ids].any(axis=1) & ~ok[:, ix]).sum(axis=1)
            tags = dict(workload=workload, method=candidate)
            for k, (case, seed) in enumerate(names):
                tables["pairs"].append(dict(**tags, case=case, family=cases[case][0], seed=seed,
                    candidate_ms=float(cost[k, -1]) if passed[k] else None,
                    fastest=str(winners[k]) if control_ok[k] else None,
                    fastest_ms=float(best[k, -1]) if control_ok[k] else None,
                    ratio=float(final[k]) if paired[k] else None, lost_rhs=int(lost[k])))
            for case in cfg["cases"]:
                mask = np.array([c == case for c, _ in names])
                tables["matrices"].append(dict(**tags, case=case, family=cases[case][0], n=cases[case][1],
                    **_ratio_summary(final[mask], paired[mask]), lost_rhs=int(lost[mask].sum())))
            crossing = None
            for j in range(cfg["steps"]):
                prefix = _ratio_summary(ratios[:, j], paired)
                tables["prefixes"].append(dict(**tags, length=j+1, **prefix,
                    candidate_ms=_finite_stat(cost[paired, j]), fastest_ms=_finite_stat(best[paired, j])))
                if prefix["median_ratio"] is None or prefix["median_ratio"] >= 1:
                    crossing = None
                elif crossing is None:
                    crossing = j + 1
            ci, loo = _interval(final[paired], families[paired])
            point = dict(**tags, **_ratio_summary(final, paired),
                         families=len(set(families[paired])), lost_sequences=int((~passed & control_ok).sum()),
                         lost_rhs=int(lost.sum()), unavailable_baseline=int((~control_ok).sum()),
                         resource_errors=int((a["status"] == STATUSES.index("resource_error")).sum()),
                         break_even_step=crossing)
            tables["summary"].append(dict(**point, ci_low=ci[0] if ci else None, ci_high=ci[1] if ci else None))
            results.setdefault(candidate, {})[workload] = dict(**point, ci95=ci,
                leave_one_family_out=loo, fastest_counts=dict(Counter(map(str, winners[control_ok]))))
    return results, tables


def _held_out():
    root = Path(__file__).resolve().parents[1]
    sources = json.loads((root / "docs/matrix_sources.json").read_text(encoding="utf-8"))
    panel = {key: (d["family"], d["order"]) for key, d in sources.items() if d["held_out"]}
    panel.update({f"{family}_{side}": (family, side**2)
                  for family in ("poisson", "convection") for side in (32, 64, 128)})
    return panel


def _eligible(cfg, cases, result):
    """Only the pre-specified primary test can establish acceleration."""
    controls = dict(tolerance=1e-8, maxiter=1500, restart=50, guard=.85, history=8,
                    skip_after=8, skip_for=8)
    if (cfg["profile"] != "sequence_test" or cases != _held_out() or set(cfg["cases"]) != set(cases)
            or set(cfg["methods"]) != METHODS or set(cfg["workloads"]) != WORKLOADS
            or not controls.items() <= cfg.items()
            or cfg["steps"] != 32 or cfg["repeats"] != 3 or set(cfg["seeds"]) != {1729, 2718, 3141}):
        return False
    stats = result["adaptive"]
    if any(w["paired"] != 36 or w["lost_rhs"] or w["resource_errors"] for w in stats.values()):
        return False
    p = stats["smooth"]
    return bool(p["median_ratio"] <= .90 and p["ci95"] and p["ci95"][1] < 1)


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _figures(folder, tables):
    from matplotlib.figure import Figure

    colors = ("#006D69", "#B94720", "#365394", "#74559C", "#7A530D", "#18495F", "#405A31", "#90294F")
    main = "smooth" if any(x["workload"] == "smooth" for x in tables["summary"]) else tables["summary"][0]["workload"]
    multiple = len({x["method"] for x in tables["summary"]}) > 1
    rows = [x for x in tables["summary"] if x["workload"] == main] if multiple else tables["summary"]
    labels = [x["method"].replace("adaptive_", "") if multiple else x["workload"] for x in rows]
    fig = Figure(figsize=(7, 1.5+.43*len(labels)), layout="constrained")
    ax = fig.subplots()
    ax.set_title("History variants on " + main if multiple else "Adaptive reuse by workload",
                 loc="left", weight="bold")
    ax.set_xlabel("Median paired runtime ratio   ·   lower is faster")
    ax.axvline(1, color="#64748B", ls="--", lw=1)
    ax.set_yticks(range(len(rows)), [f"{label.replace('_', ' ')}   ({x['paired']}/{x['systems']})"
                                    for label, x in zip(labels, rows)])
    for i, row in enumerate(rows):
        color = colors[i % len(colors)]
        if row["ci_low"] is not None:
            ax.hlines(i, row["ci_low"], row["ci_high"], color=color, linewidth=2)
        if row["median_ratio"] is not None:
            ax.plot(row["median_ratio"], i, "o", color=color)
    ax.set_ylim(len(rows)-.45, -.55)
    ax.set_xscale("log")
    _save(fig, ax, folder / "comparison")

    fig = Figure(figsize=(7, 3.65), layout="constrained")
    ax = fig.subplots()
    ax.set_title("History variants on " + main if multiple else "When does reuse repay setup?",
                 loc="left", weight="bold")
    ax.axhline(1, color="#64748B", ls="--", lw=1)
    for i, (label, row) in enumerate(zip(labels, rows)):
        points = [x for x in tables["prefixes"]
                  if (x["method"], x["workload"]) == (row["method"], row["workload"])]
        ax.plot([p["length"] for p in points], [p["median_ratio"] for p in points],
                color=colors[i % len(colors)], label=label.replace("_", " "), lw=1.65,
                ls="--" if "always" in label else "-")
    ax.set(xlabel="Systems solved in order, including initial setup", ylabel="Median paired time ratio",
           yscale="log")
    n = len(points)
    ax.set_xticks(np.unique(np.maximum(1, np.round(np.linspace(0, n, 5)).astype(int))))
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncol=min(4, len(rows)), frameon=False, fontsize=8)
    _save(fig, ax, folder / "prefixes")


def _save(fig, ax, path):
    from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator
    for axis in (ax.xaxis, ax.yaxis):
        if axis.get_scale() == "log":
            low, high = axis.get_view_interval()
            if high/low < 2.5:
                axis.set_major_locator(MaxNLocator(nbins=5))
            else:
                # Keep the parity label and space ticks uniformly on wider ranges.
                step = next((s for s in (.25, .5, 1, 2, 4, 8)
                             if 6*s >= math.log2(high/low)), 16)
                powers = np.arange(math.ceil(math.log2(low)/step), math.floor(math.log2(high)/step)+1)
                axis.set_major_locator(FixedLocator(np.exp2(powers*step)))
            digits = max(3, int(-math.log10(high-low))+3)
            axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.{digits}g}×"))
            axis.set_minor_locator(NullLocator())
    ax.spines[["top", "right"]].set_visible(False)
    for extension in (".pdf", ".png"):
        fig.savefig(path.with_suffix(extension), dpi=220, bbox_inches="tight")
    fig.clear()


def _review(report, tables):
    verdict = "All acceleration conditions passed." if report["claim_permitted"] else "Acceleration is unconfirmed."
    lines = [f"# Sequence review · {report['profile']}", "", f"**{verdict}**", "",
             "The ratio divides the candidate's total sequence time by the fastest eligible baseline for "
             "that sequence. Times include setup. Each method must solve every step on every repeat. "
             "Take the median across repeats before pairing. Values below 1 favor the candidate.", "",
             "| Workload | Candidate | Paired sequences | Median | IQR | 95% interval | Lost RHS |",
             "|---|---|---:|---:|---:|---:|---:|"]
    def fmt(x):
        return f"{x:.3f}" if x is not None else "n/a"
    for r in tables["summary"]:
        lines.append(f"| {r['workload']} | {r['method']} | {r['paired']}/{r['systems']} | "
                     f"{fmt(r['median_ratio'])} | {fmt(r['q25'])} to {fmt(r['q75'])} | "
                     f"{fmt(r['ci_low'])} to {fmt(r['ci_high'])} | {r['lost_rhs']} |")
    lines += ["", "A lost RHS is a step that at least one baseline solved on every repeat and the "
              "candidate failed on at least one repeat. Check methods.csv for solver and hardware failures. "
              "Peak RSS is the process high-water mark, so it can also reflect earlier methods.",
              "", "## Fastest eligible baseline per sequence", ""]
    # All candidates in the same workload use the same baseline set.
    for name, row in next(iter(report["candidates"].values())).items():
        counts = ", ".join(f"{method} ({n})" for method, n in sorted(row["fastest_counts"].items()))
        lines.append(f"- **{name}**  {counts or 'None'}. No eligible baseline on "
                     f"{row['unavailable_baseline']} of {row['systems']} sequences.")
    lines += ["", "## Acceleration checks", ""]
    for label, flag in report["gate"].items():
        lines.append(f"- {label.replace('_', ' ').capitalize()} {'✓' if flag else 'unconfirmed'}")
    lines += ["", "Only full held-out runs can support a claim. Both runtimes must meet the smooth "
              "workload thresholds (median ratio at most 0.90 and upper interval endpoint below 1), "
              "with complete pairing, no lost right-hand sides, and no resource failures across workloads.",
              "", "Intervals resample entire paired matrix families 10,000 times, with seed 20261219. "
              "They are descriptive for this suite and conditional on joint success. Few families can "
              "give unstable intervals. See results.json for leave-one-family-out medians and gate checks.",
              "", "The break-even step in summary.csv is the first length where the median ratio remains "
              "below one through the last step. Prefix comparisons use the final paired set and select "
              "the fastest eligible baseline separately at each length.", ""]
    return "\n".join(lines)


def analyze(run: Path, replica: Path | None = None):
    """Read immutable run exports and write derived tables and figures under analysis/."""
    run = Path(run)
    cfg, hashes, cases, grid = _load(run)
    results, tables = _summarize(cfg, cases, grid)
    gate = dict(primary_pass=_eligible(cfg, cases, results), replica_pass=False,
                matching_design=False, distinct_colab_runtimes=False)
    report = dict(profile=cfg["profile"], sha256=hashes, gate=gate,
                  bootstrap=dict(draws=DRAWS, seed=BOOT_SEED, cluster="family"),
                  workloads=results.get("adaptive", {}), candidates=results)
    if replica is not None:
        other, checks, other_cases, other_grid = _load(Path(replica))
        fields = ("profile", "cases", "workloads", "seeds", "steps", "repeats", "methods",
                  "protocol_sha256", "checkpoint_sha256", "bundle_sha256", "source_sha256")
        first, second = cfg["environment"], other["environment"]
        gate["matching_design"] = bool(all(cfg.get(k) and cfg[k] == other.get(k) for k in fields)
            and cases == other_cases and hashes["matrices.json"] == checks["matrices.json"]
            and first["model_device"] == second["model_device"])
        gate["distinct_colab_runtimes"] = bool(first.get("colab") is True and second.get("colab") is True
            and first.get("runtime") and second.get("runtime") and first["runtime"] != second["runtime"])
        replicated, _ = _summarize(other, other_cases, other_grid)
        gate["replica_pass"] = _eligible(other, other_cases, replicated)
        report["replica"] = dict(sha256=checks, workloads=replicated.get("adaptive", {}))
    report["claim_permitted"] = all(gate.values())
    folder = run / "analysis"
    folder.mkdir(exist_ok=True)
    for name, rows in tables.items():
        _write_csv(folder / f"{name}.csv", rows)
    _figures(folder, tables)
    (folder / "review.md").write_text(_review(report, tables), encoding="utf-8")
    (folder / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--replica", type=Path)
    args = parser.parse_args()
    print(analyze(args.run, args.replica)["gate"])
    print(f"Saved analysis in {args.run / 'analysis'}")
