"""Describe matrix sensitivity in the two fixed CPU runs. Python standard library only."""
from __future__ import annotations

import argparse
import csv
import io
import math
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
SWEEP = {f"shifted_laplacian_kappa_{k}" for k in (10, 100, 1000, 10000)}


def check_match(pilot, colab):
    """Check system identities and numerical inputs before comparing the two environments."""
    if pilot.keys() != colab.keys():
        raise ValueError("Different matrix and RHS inventory across CPU runs")
    for key, left in pilot.items():
        right = colab[key]
        for field in ("initial", "proposal"):
            if not math.isclose(left[field], right[field], rel_tol=1e-10):
                raise ValueError(f"Different {field} residual on {key}")


def load_runs():
    # Reuse the trial-identity, repeat, guard and convergence checks even under -I -S.
    audit = run_path(str(ROOT / "scripts/verify_results.py"))
    summary, _ = audit["audit"](ROOT)
    reports = ROOT / "reports"
    replica = reports / "colab/replicate"
    matrices = audit["colab"](replica)
    grid = audit["read_grid"](replica / "trials.csv", matrices)
    runs = {}
    for h, source in audit["PILOTS"].items():
        pilot = audit["read_grid"](reports / source / "timings.csv", matrices, horizon=h)
        runs["Pilot", h], _ = audit["timing"](pilot, h)
        runs["Colab", h], _ = audit["timing"](grid, h)
        check_match(runs["Pilot", h], runs["Colab", h])
    for key, systems in runs.items():
        ratios = [s["guarded_ms"] / s["baseline_ms"] for s in systems.values() if s["solved"]]
        if len(ratios) != 30 or median(ratios) != summary[key]["ratio"]:
            raise ValueError(f"Inconsistent paired sample for {key}")
    return {(run, h): runs[run, h] for run in ("Pilot", "Colab") for h in (4, 12)}


def summarize(systems):
    """Drop entire matrices, then take the median over all remaining solved systems."""
    grouped = {}
    for (case, rhs), row in systems.items():
        if row["solved"]:
            grouped.setdefault(case, []).append(row["guarded_ms"] / row["baseline_ms"])

    def retained_median(excluded):
        return median(r for case, values in grouped.items() if case not in excluded for r in values)

    within = {case: median(values) for case, values in grouped.items()}
    without = {case: retained_median({case}) for case in grouped}
    return retained_median(set()), within, without, retained_median(SWEEP)


def results_csv(runs):
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["run", "steps", "matrix", "rhs_index", "accepted", "both_solved",
                     "jacobi_ms", "guarded_ms", "prediction_ms", "guarded_over_jacobi",
                     "prediction_over_jacobi"])
    for (run, steps), systems in runs.items():
        for (case, rhs), row in sorted(systems.items()):
            times = [row[k] for k in ("baseline_ms", "guarded_ms", "prediction_ms")]
            ratios = [t / times[0] for t in times[1:]] if row["solved"] else [None, None]
            writer.writerow([run, steps, case, rhs, row["accepted"], row["solved"], *times, *ratios])
    return output.getvalue()


def render(runs):
    lines, by_matrix = [], {}
    for (run, steps), systems in runs.items():
        full, within, without, reduced = summarize(systems)
        if len(within) != 10 or not SWEEP.issubset(within):
            raise ValueError(f"Unexpected matrix coverage in {run} at {steps} steps")
        lines.append(f"| {run} | {steps} | {full:.2f} | {min(without.values()):.2f}–"
                     f"{max(without.values()):.2f} | {reduced:.2f} |")
        for case in sorted({c for c, _ in systems}):
            entry = f"{within[case]:.2f} / {without[case]:.2f}" if case in within else "—"
            by_matrix.setdefault(case, []).append(entry)
    rows = [f"| `{case}` | " + " | ".join(values) + " |" for case, values in by_matrix.items()]
    return f"""# How much does the choice of matrix affect the result?

Removing any one of the ten matrices with joint successes left the median runtime ratio above one in all four comparisons. The size of the difference varied most on Colab at twelve steps.

| CPU run | Recurrent steps | All 30 systems | Range after dropping one matrix (27 systems) | Without all four shifts (18 systems) |
|---|---:|---:|---:|---:|
{chr(10).join(lines)}

For each matrix and right-hand side (RHS), divide the median total time of the guarded neural method by the median total time with a Jacobi start. Each median uses five timed repeats. A ratio of 2 means the guarded method took twice as long. Every jointly solved system contributes one ratio, including fallbacks. The table summarises those ratios separately for each run and step count.

## Matrix breakdown

Each cell gives **median for this matrix / median after omitting this matrix**. The first value uses its three right-hand sides. The second gives equal weight to each of the 27 systems remaining after removing all three inputs. The checkpoint stays fixed.

| Matrix | Pilot, 4 | Pilot, 12 | Colab, 4 | Colab, 12 |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

Both methods reached the iteration limit on all three `Rajat/rajat04` inputs. Their measured times describe unsuccessful attempts. The [system table](paired_results.csv) retains those rows with blank ratios. Each comparison therefore covers 30 of 33 systems.

The [conditioning sweep](../eval/experiment_cases.py) shifts a single weighted path Laplacian four ways. Removing those four matrices together tests how much this related group influences the median. It leaves six solved matrices. The ranges describe sensitivity to the composition of this benchmark. Both CPU runs evaluate the same inputs and checkpoint, so the ranges cannot establish performance on unseen matrices.

## Reproduce the analysis

Run `python3 -I -B -S scripts/sensitivity.py --check` from the repository root. Omit `--check` to regenerate this page and the CSV. The [script](../scripts/sensitivity.py) uses the [archived trial audit](../scripts/verify_results.py) and checks the two runs for matching initial and proposed relative residuals within a relative tolerance of 10⁻¹⁰.

In the CSV, `accepted` records the guard decision. The time columns are medians in milliseconds. For `prediction_ms`, graph construction and inference times are added within each repeat before taking the median. Dividing by the Jacobi total gives a lower bound on the guarded runtime ratio. See [timing and guard results](verified_results.md) for the raw records and benchmark protocol.
"""


def main(argv=None, directory=ROOT / "docs"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check both tracked files without writing")
    args = parser.parse_args(argv)
    runs = load_runs()
    for name, content in (("sensitivity.md", render(runs)), ("paired_results.csv", results_csv(runs))):
        path = directory / name
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                parser.error(f"Missing or stale {name}. Run python3 scripts/sensitivity.py")
        else:
            path.write_text(content, encoding="utf-8")
    print("Verified matrix sensitivity and 132 system records across four comparisons.")


if __name__ == "__main__":
    main()
