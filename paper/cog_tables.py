"""Build the manuscript's booktabs fragments from the archived CPU comparisons."""
from __future__ import annotations

import argparse
import csv
from itertools import product
import json
from math import isclose
from pathlib import Path
from statistics import median, quantiles
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from scripts.benchmark_view import diagnostic, timings
from scripts.verify_results import audit, require


def _table(columns, header, rows):
    begin = r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + columns + "@{}}"
    body = [" & ".join(map(str, row)) + r" \\" for row in rows]
    return "\n".join([begin, r"\toprule", header + r" \\", r"\midrule", *body,
                      r"\bottomrule", r"\end{tabular*}", ""])


def _cpu(stats):
    pairs = timings()
    rows = []
    for run, steps in product(("Pilot", "Colab"), (4, 12)):
        report = stats[run, steps]
        source = "Archive" if run == "Pilot" else run
        ratios = [r["ratio"] for r in pairs if r["source"] == source and r["steps"] == steps
                  and r["ratio"] is not None]
        q1, mid, q3 = quantiles(ratios, n=4, method="inclusive")
        require(len(ratios) == report["paired"] and isclose(mid, report["ratio"]), "CPU time ratios")
        rows.append([run, steps, f"{report['accepted']}/{report['total']}",
                     f"{report['faster']}/{len(ratios)}", rf"\({mid:.2f}\times\)",
                     f"{q1:.2f}--{q3:.2f}", f"{report['expensive']}/{len(ratios)}"])
    return _table("lrrrrrr", r"Run & Steps & Accepted & Faster & Median & Q1--Q3 & Inference \(>\) Jacobi", rows)


def _original(comparisons):
    rows = [[rhs, f"{ratio:.3f}", "Accept" if take else "Fallback", j, raw, matched,
             rf"\({raw-j:+d}\)", rf"\({raw-matched:+d}\)"]
            for rhs, ratio, take, j, raw, matched in comparisons]
    return _table("rrlrrrrr", r"RHS & Norm ratio & Decision & Jacobi & Raw & Matched & "
                  r"Raw \(-\) Jacobi & Raw \(-\) matched", rows)


def _family():
    # diagnostic verifies the entire extract's hashes and grid. Its return
    # value is the Bai/cdde2 Gaussian subset for all three restart lengths.
    reference = {r["rhs"]: r["delta"] for r in diagnostic() if r["restart"] == 50}
    with (ROOT / "reports/direction_pairs/pairs.csv").open(newline="", encoding="utf-8") as stream:
        pairs = [r for r in csv.DictReader(stream) if r["horizon"] == "12" and r["restart"] == "50"]
    rows = []
    for index in range(1, 7):
        name = f"Bai/cdde{index}"
        row = [name]
        for kind in ("gaussian", "sparse"):
            sample = [r for r in pairs if r["case"] == name and r["rhs_type"] == kind]
            require(len(sample) == 12, f"{name} {kind} denominator")
            deltas = {}
            for pair in sample:
                flags = pair["raw_converged"], pair["oracle_converged"]
                require(set(flags) <= {"True", "False"}, f"{name} convergence flags")
                if flags == ("True", "True"):
                    delta = int(pair["raw_iterations"]) - int(pair["oracle_iterations"])
                    require(delta == int(pair["raw_oracle_delta"]), f"{name} iteration contrast")
                    deltas[int(pair["rhs_index"])] = delta
            if name == "Bai/cdde2" and kind == "gaussian":
                require(deltas == reference, "Bai/cdde2 diagnostic")
            value = rf"\({median(deltas.values()):+g}\)" if deltas else "---"
            row.extend([f"{len(deltas)}/12", value])
        rows.append(row)
    return _table("lrrrr", r"""& \multicolumn{2}{c}{Gaussian} & \multicolumn{2}{c@{}}{Sparse} \\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
Matrix & Paired & Median \(\Delta\) & Paired & Median \(\Delta\)""", rows)


def _development():
    source = json.loads((HERE / "development.json").read_bytes())
    labels = {"smooth": "Smooth", "low_rank": "Rank four", "abrupt": "Abrupt", "independent": "Independent"}
    operators = ("poisson_16", "convection_16", "Bai/cdde2")
    grid = {(p["workload"], p["case"]): p for p in source["pairs"]}
    require(len(source["pairs"]) == 12 and grid.keys() == set(product(labels, operators))
            and source["successes"] == 2640, "development grid")
    rows = []
    for kind, label in labels.items():
        sample = [grid[kind, case] for case in operators]
        for pair in sample:
            require(pair["method"] == "adaptive" and pair["seed"] == "41" and pair["fastest"] == "lu"
                    and pair["lost_rhs"] == "0" and pair["accepted"] + pair["fallback"] == 20
                    and isclose(float(pair["ratio"]), float(pair["candidate_ms"]) / float(pair["fastest_ms"])),
                    "development comparators")
        accepted = sum(p["accepted"] for p in sample)
        ratios = [float(p["ratio"]) for p in sample]
        rows.append([label, f"{accepted}/60", *(f"{r:.3f}" for r in [*ratios, median(ratios)])])
    return _table("lrrrrr", "Workload & Accepted & Poisson & Convection--diffusion & Bai/cdde2 & Median", rows)


def write(folder, check=False):
    """Generate table fragments or compare their exact bytes without writing."""
    folder = Path(folder)
    stats, comparisons = audit()
    outputs = {"cpu": _cpu(stats), "original": _original(comparisons),
               "family": _family(), "development": _development()}
    if not check:
        folder.mkdir(parents=True, exist_ok=True)
    for name, content in outputs.items():
        path = folder / f"{name}.tex"
        data = content.encode("ascii")
        if check:
            require(path.is_file() and path.read_bytes() == data, f"{path}. Run python paper/cog_tables.py")
        else:
            path.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Reject stale or missing table fragments")
    args = parser.parse_args()
    write(HERE / "tables", check=args.check)
