"""Build the paper from audited historical timings and optional Colab runs."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from eval import audit_pilot

ARCHIVES = {4: "cv_benchmark_h4", 12: "cv_benchmark"}
OPERATORS = [
    ("saddle_point", "Saddle point"),
    ("advection_diffusion", "Advection–diffusion"),
    ("Bai/cdde2", "Bai/cdde2"),
    ("HB/bcsstk03", "HB/bcsstk03"),
    ("HB/1138_bus", "HB/1138_bus"),
    ("anisotropic_poisson", "Anisotropic Poisson"),
    *[(f"shifted_laplacian_kappa_{10**p:g}", rf"Path, $\kappa_2=10^{p}$") for p in range(1, 5)],
]
INK, TEAL, COPPER = "#142D43", "#00756E", "#AF4826"


def archive():
    """Run the file-level audit and read the underlying paired systems."""
    audit = json.loads(subprocess.check_output(
        [sys.executable, "-m", "eval.audit_pilot"], cwd=ROOT, text=True))
    by_horizon = {}
    for horizon, name in ARCHIVES.items():
        folder = ROOT / "reports" / name
        with (folder / "timings.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        cases = json.loads((folder / "summary.json").read_text())["cases"]
        systems = audit_pilot.collapse(rows, cases)
        pairs = {key: m for key, m in systems.items()
                 if m["jacobi_warm"]["converged"] and m["rgs_guarded"]["converged"]}
        expected = {(op, rhs) for op, _ in OPERATORS for rhs in range(3)}
        if set(pairs) != expected or set(systems) - set(pairs) != {
                ("Rajat/rajat04", i) for i in range(3)}:
            raise ValueError("The archival comparison population has changed.")
        by_horizon[horizon] = pairs
    return audit, by_horizon


def ratios(pairs, key):
    return np.array([[pairs[name, i]["rgs_guarded"][key] / pairs[name, i]["jacobi_warm"]["total_ms"]
                      for i in range(3)] for name, _ in OPERATORS])


def draw_costs(pairs, path):
    """Plot all data points, offset by RHS; encode horizon twice for grayscale."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.8, "text.color": INK,
        "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
        "pdf.fonttype": 42, "mathtext.fontset": "dejavusans",
    })
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6.45, 3.65))
    fig.subplots_adjust(left=.23, right=.979, top=.82, bottom=.09, wspace=.12)
    y = np.arange(len(OPERATORS))
    series = ((4, TEAL, "o", -.19), (12, COPPER, "D", .19))
    for ax, metric, title in zip(axes, ("total_ms", "inference_ms"),
                                 ("Total time / Jacobi", "Inference alone / Jacobi")):
        for j in y[::2]:
            ax.axhspan(j - .5, j + .5, color="#EEF3F5", lw=0)
        ticks = [1, 2, 5, 10, 20, 50, 100]
        ax.set_xscale("log")
        ax.set_xlim(.93, 110)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([str(x) for x in ticks])
        ax.set_yticks(y, [name for _, name in OPERATORS])
        ax.set_ylim(9.5, -.5)
        ax.tick_params(axis="both", length=0, pad=4)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for x in ticks:
            ax.axvline(x, color=INK if x == 1 else "#C9D4DC", lw=.9 if x == 1 else .45)
        for horizon, color, marker, delta in series:
            a = ratios(pairs[horizon], metric)
            for i, yi in enumerate(y + delta):
                # Within each operator and horizon the vertical order is RHS 0, 1, 2.
                ax.scatter(a[i], yi + np.array([-.106, 0, .106]), marker=marker, s=12,
                           c=color, edgecolors="white", linewidths=.3, zorder=4)
        ax.set_title(title, weight="bold", color=INK, fontsize=9.4, pad=8)
    symbols = [plt.Line2D([], [], marker=m, color=c, lw=0, markersize=5.5, label=f"{h} steps")
               for h, c, m, _ in series]
    fig.legend(handles=symbols, loc="upper center", bbox_to_anchor=(.60, 1.018), ncol=2,
               handletextpad=.3, frameon=False, columnspacing=1.6)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def build_pilot(tmp):
    audit, pairs = archive()
    draw_costs(pairs, tmp / "pilot-costs.pdf")
    summaries, lengths, proposals = [], [], []
    for h, rows in pairs.items():
        record = audit["horizons"][str(h)]
        warm = record["paired_rgs_comparisons"]["jacobi_warm"]
        times = ratios(rows, "total_ms")
        costs = ratios(rows, "inference_ms")
        q1, mid, q3 = np.quantile(times, [.25, .5, .75])
        summaries.append(
            f"{h} & {record['accepted_count']}/33 & {len(rows)}/33 & "
            f"{warm['systems_with_fewer_iterations']}/30 & "
            f"{warm['systems_with_lower_total_time']}/30 & "
            rf"\(\mathbf{{{mid:.2f}}}\times\) & {q1:.2f}--{q3:.2f} " + r"\\")
        lengths.append(f"{h} & {times.min():.2f} & {mid:.2f} & {times.max():.2f} & "
                       f"{costs.min():.2f} & {np.median(costs):.2f} & {costs.max():.2f} " + r"\\")
        # Protect hard-coded prose against an incompatible archive.
        expected = {4: (1, 1, 0, -1, 4.71, 1.40), 12: (5, 2, 3, 74, 12.27, 4.68)}
        observed = (record["accepted_count"], warm["systems_with_fewer_iterations"],
                    warm["systems_with_more_iterations"], warm["sum_iteration_delta"],
                    round(mid, 2), round(costs.min(), 2))
        if round(np.median(times[:6]), 2) != {4: 4.63, 12: 11.58}[h]:
            raise ValueError("Review the shifted-path sensitivity analysis")
        if observed != expected[h] or record["lower_proposal_residual_than_jacobi"] != 6:
            raise ValueError(f"Review manuscript against changes to archived data at {h} steps")
        for a in sorted(record["accepted"], key=lambda t: (t["case"] != "saddle_point", t["rhs_index"])):
            label = "Saddle point" if a["case"] == "saddle_point" else "Bai/cdde2"
            delta = a["iteration_delta"]
            tint = "Copper" if delta > 0 else "Teal"
            proposals.append(
                f"{h} & {label} & {a['rhs_index']} & {a['residual_ratio']:.3f} & "
                f"{a['jacobi_iterations']} & {a['rgs_iterations']} & "
                rf"\textcolor{{{tint}}}{{\({delta:+d}\)}} & \({a['time_ratio']:.2f}\times\) " + r"\\")
    for name, lines in (("summary", summaries), ("costs", lengths), ("accepted", proposals)):
        (tmp / (name + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf8")


def sequence_results(tmp, run, replica):
    """Only the held-out profile may supply the optional results page."""
    from eval.sequence_analysis import analyze
    for path in (run, replica):
        if path is None:
            continue
        meta = json.loads((path / "settings.json").read_text())
        if meta["profile"] != "sequence_test":
            raise ValueError("Paper tables require held-out sequence_test results")
    result = analyze(run, replica)
    folder = run / "analysis"
    if result["profile"] != "sequence_test":
        raise ValueError("Unexpected report type")
    cases = result["workloads"]
    names = {"smooth": "Smooth", "low_rank": "Rank four", "abrupt": "Abrupt",
             "independent": "Independent"}

    def number(x):
        return "---" if x is None else f"{x:.3f}"

    def interval(vals):
        return "---" if not vals or None in vals else rf"[{number(vals[0])}, {number(vals[1])}]"

    lines = []
    for key, label in names.items():
        row = cases[key]
        lines.append(f"{label} & {row['paired']}/{row['systems']} & {number(row['median_ratio'])} & "
                     f"{interval([row['q25'],row['q75']])} & {interval(row['ci95'])} & "
                     f"{row['lost_sequences']} " + r"\\")
    trial_hash = result["sha256"]["trials.csv"]
    verdict = ("Both runs meet the prespecified criteria for an acceleration claim."
               if result["claim_permitted"] else
               "The evidence does not meet all four criteria for an acceleration claim.")
    from paper.colab_tables import clean, table

    def host(path):
        env = json.loads((path / "settings.json").read_text())["environment"]
        return clean(env.get("gpu") or env.get("cpu") or env["machine"])

    replica_status = "An independent replication has not been supplied."
    if replica is not None:
        other = result["replica"]["workloads"]["smooth"]
        replica_status = (
            f"The second run on {host(replica)} yielded a smooth median of {number(other['median_ratio'])} "
            f"and a 95\\% interval of {interval(other['ci95'])} "
            f"on {other['paired']}/{other['systems']} pairs. "
            f"Its trial SHA-256 begins \\texttt{{{result['replica']['sha256']['trials.csv'][:16]}}}.")
    primary = cases["smooth"]
    sensitivity = list(primary["leave_one_family_out"].values())
    answer = ("No sustained crossing occurred." if primary["break_even_step"] is None else
              f"The first sustained crossing occurred after {primary['break_even_step']} systems.")
    if sensitivity:
        answer += (f" Leaving out each family in turn gave smooth medians from "
                   f"{min(sensitivity):.3f} to {max(sensitivity):.3f}.")
    (tmp / "sequence-rows.tex").write_text("\n".join(lines) + "\n")
    (tmp / "sequence-status.tex").write_text(
        rf"\textbf{{{verdict}}} {replica_status} "
        rf"The primary run on {host(run)} has trial SHA-256 prefix \texttt{{{trial_hash[:16]}}}. "
        rf"{answer}" + "\n")
    copyfile(folder / "prefixes.pdf", tmp / "sequence-prefixes.pdf")
    with (folder / "matrices.csv").open(newline="") as fh:
        matrices = list(csv.DictReader(fh))
    with (folder / "methods.csv").open(newline="") as fh:
        methods = [row for row in csv.DictReader(fh) if row["workload"] == "smooth"]
    panel = {}
    for row in matrices:
        ratio = "---" if row["median_ratio"] == "" else number(float(row["median_ratio"]))
        panel.setdefault(row["case"], {})[row["workload"]] = f"{ratio} ({row['paired']})"
    matrix_rows = [[clean(op).replace("HB/494 bus", r"HB/494\_bus").replace("HB/orsirr 1", r"HB/orsirr\_1"),
                    *(x[k] for k in names)] for op, x in sorted(panel.items())]
    by_case = table(
        "lrrrr", "Operator & Smooth & Rank four & Abrupt & Independent", matrix_rows,
        "Median ratio per operator with paired seeds in parentheses. Each cell has at most three "
        "pairs. A dash indicates no joint successes.")
    method_rows = []
    for row in methods:
        def fmt(field, spec):
            return format(float(row[field]), spec) if row[field] else "---"
        winner = primary["fastest_counts"].get(row["method"], 0) if row["method"] != "adaptive" else "---"
        label = {"ilu": "ILU", "lu": "LU", "rgs4": "RGS 4", "rgs12": "RGS 12"}.get(
            row["method"], clean(row["method"]).capitalize())
        method_rows.append([label, row["completed"], winner,
                            fmt("median_sequence_ms", ".4g"), fmt("median_iterations", "g"),
                            fmt("max_residual", ".1e"), fmt("median_forward_error", ".1e"),
                            fmt("fallback_fraction", ".3f")])
    by_method = table(
        "lrrrrrrr", r"Method & Full & Best & ms & Steps & \(\rho_{\max}\) & Error & Fallback",
        method_rows, "Smooth sequences in the primary run. Full counts successful sequences and Best "
        "counts wins among eligible competitors. Median time excludes failed sequences, so it can "
        "compare different inputs across rows. Median iterations, maximum residual and median forward "
        "error use successful solves. Fallback fractions use all trials. For the candidate, direct "
        "solves include cold starts and bypasses.")
    (tmp / "sequence-detail.tex").write_text(
        "\n\n".join([r"\newpage", r"\section{Operator and method comparisons}", by_case, by_method]))


def ablation_results(tmp, run):
    from eval.sequence_analysis import analyze
    from paper.colab_tables import table
    if json.loads((run / "settings.json").read_text())["profile"] != "ablation":
        raise ValueError("Ablation tables require the ablation profile")
    result = analyze(run)
    rows = []
    for h in (2, 4, 8, 16):
        for rule in ("skip", "always"):
            candidate = result["candidates"][f"adaptive_h{h}_{rule}"]
            row = [h, "Yes" if rule == "skip" else "No"]
            for key in ("smooth", "low_rank", "abrupt", "independent"):
                item = candidate[key]
                ratio = item["median_ratio"]
                row.append(f"{ratio:.3f} ({item['paired']})" if ratio is not None else "--- (0)")
            rows.append(row)
    tab = table("rlrrrr", "History & Bypass & Smooth & Rank four & Abrupt & Independent", rows,
                "Median time relative to cached LU with the number of paired sequences in parentheses. "
                "Bypass skips eight attempts after eight misses. Each row uses the same LU timings. "
                "Unavailable comparisons are shown with a dash.")
    copyfile(run / "analysis/comparison.pdf", tmp / "ablation.pdf")
    (tmp / "ablation.tex").write_text("\n\n".join([
        r"\newpage", r"\section{Sensitivity to history length and bypass}",
        r"The ablation uses a single competitor, cached sparse LU. Ratios in this section have "
        r"a different denominator from the main test. The smooth workload remains primary. "
        rf"Trial SHA-256 prefix \texttt{{{result['sha256']['trials.csv'][:16]}}}.",
        tab, r"\begin{center}\includegraphics[width=\linewidth]{ablation.pdf}",
        r"\captionof{figure}{Smooth sequences by history length. Horizontal bars show 95\% "
        r"family bootstrap intervals when at least two families contribute.}\end{center}"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true", help="Include the audited 12 development sequences")
    parser.add_argument("--run", type=Path, help="Complete primary sequence_test directory")
    parser.add_argument("--replica", type=Path, help="Complete sequence_test on another VM")
    parser.add_argument("--ablation", type=Path, help="Complete ablation directory")
    for profile in ("replicate", "explain", "directions", "timing"):
        parser.add_argument("--" + profile, type=Path,
                            action="append" if profile == "timing" else "store",
                            help="Completed " + profile + " profile directory")
    parser.add_argument("--output", type=Path, default=HERE / "technical_report.pdf")
    args = parser.parse_args()
    if args.replica and not args.run:
        parser.error("--replica needs --run")
    with tempfile.TemporaryDirectory(prefix="nlann-paper-") as folder:
        tmp = Path(folder)
        build_pilot(tmp)
        if args.development:
            from paper.development import build
            build(tmp)
        if args.replicate or args.explain or args.directions or args.timing:
            from paper.colab_tables import followup
            followup(tmp, args)
        if args.run:
            sequence_results(tmp, args.run.resolve(), args.replica.resolve() if args.replica else None)
        if args.ablation:
            ablation_results(tmp, args.ablation.resolve())
        copyfile(HERE / "technical_report.tex", tmp / "manuscript.tex")
        copyfile(HERE / "references.tex", tmp / "references.tex")
        env = os.environ.copy()
        env.setdefault("SOURCE_DATE_EPOCH", "1797638400")
        for _ in range(3):
            run = subprocess.run(["pdflatex", "-no-shell-escape", "-interaction=nonstopmode",
                                  "-halt-on-error", "manuscript.tex"], cwd=tmp, env=env,
                                 text=True, capture_output=True)
            if run.returncode:
                raise RuntimeError(run.stdout[-2800:] + run.stderr[-500:])
        log = (tmp / "manuscript.log").read_text(errors="replace")
        for line in log.splitlines():
            if "Warning:" in line or "Overfull" in line:
                print(line)
        if "undefined references" in log or "Citation " in log and "undefined" in log:
            raise RuntimeError("Unresolved citations or references")
        copyfile(tmp / "manuscript.pdf", args.output)
        print(f"Built {args.output}")


if __name__ == "__main__":
    main()
