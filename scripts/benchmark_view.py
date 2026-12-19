"""Build the GitHub figure and an offline, self-contained results explorer.

Run from the repository root with python -m scripts.benchmark_view [--check].
Checks use the standard library. Rendering uses Matplotlib and no new timings.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from hashlib import sha256
from base64 import b64encode
from itertools import product
import json
from pathlib import Path
import xml.etree.ElementTree as xml
from statistics import median

from eval.audit_pilot import ROOT, RGS, check, collapse
from scripts.verify_results import prediction_time


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def timings():
    replicate = read_rows(ROOT / "reports/colab/replicate/trials.csv")
    check(len(replicate) == 1320, "Incomplete replication")
    records = []
    for steps in [4, 12]:
        folder = ROOT / "reports" / ("cv_benchmark_h4" if steps == 4 else "cv_benchmark")
        cases = json.loads((folder / "summary.json").read_bytes())["cases"]
        for source, rows in [("Archive", read_rows(folder / "timings.csv")),
                             ("Colab", [r for r in replicate if int(r["horizon"]) == steps])]:
            systems = collapse(rows, cases)
            trials = defaultdict(list)
            for r in rows:
                if r["method"] == RGS:
                    trials[r["case"], int(r["rhs_index"])].append(r)
            for (name, rhs), group in sorted(systems.items()):
                n, j = group[RGS], group["jacobi_warm"]
                paired = j["converged"] and n["converged"]
                prediction = prediction_time(trials[name, rhs])
                check(0 < prediction <= n["total_ms"], "Prediction must be included in guarded time")
                records.append(dict(source=source, steps=steps, case=name, rhs=rhs,
                                    solver="CG" if cases[name]["spd"] else "GMRES",
                                    accepted=n["used_rgs"] == "True",
                                    quality=n["proposal"] / j["initial"],
                                    overhead=prediction / j["total_ms"] if paired else None,
                                    jacobi=j["total_ms"], guarded=n["total_ms"],
                                    iterations=[j["iterations"], n["iterations"]],
                                    ratio=n["total_ms"] / j["total_ms"] if paired else None))
    return records


def diagnostic():
    root = ROOT / "reports/direction_pairs"
    meta = json.loads((root / "complete.json").read_bytes())
    for name in ("pairs.csv", "matrices.json", "settings.json"):
        check(sha256((root / name).read_bytes()).hexdigest() == meta["sha256"][name], name)
    rows = read_rows(root / "pairs.csv")
    cases = [f"Bai/cdde{i}" for i in range(1, 7)]
    expected = set(product(cases, ("gaussian", "sparse"), (4, 8, 12), (20, 50, 100), range(12)))
    check(meta["rows"] == 4 * len(rows) == 5184, "Unexpected direction study size")
    result = []
    failed_both = 0
    for row in rows:
        key = (row["case"], row["rhs_type"], int(row["horizon"]), int(row["restart"]), int(row["rhs_index"]))
        check(key in expected, f"Repeated or unexpected pair {key}")
        expected.remove(key)
        a, b = (float(row[k + "_initial_residual"]) for k in ("raw", "oracle"))
        check(abs(a - b) <= 1e-10, f"Unmatched initial norms {key}")
        if key[0] == "Bai/cdde5" and key[2:4] == (12, 50):
            failed_both += row["raw_converged"] == row["oracle_converged"] == "False"
        if key[:3] == ("Bai/cdde2", "gaussian", 12):
            check(float(row["residual_ratio"]) < 1, "Unexpected residual comparison")
            check(row["raw_converged"] == row["oracle_converged"] == "True", "Missing contrast")
            delta = int(row["raw_iterations"]) - int(row["oracle_iterations"])
            check(delta == int(row["raw_oracle_delta"]), "Inconsistent paired change")
            result.append(dict(restart=key[3], rhs=key[4], delta=delta, quality=float(row["residual_ratio"])))
    check(not expected, "Missing diagnostics")
    check(failed_both == 24, "Recheck Bai/cdde5 failure counts")
    changes = {m: [r["delta"] for r in result if r["restart"] == m] for m in (20, 50, 100)}
    check(min(changes[50]) > 0 and median(changes[50]) == 51 and median(changes[100]) == 1,
          "Recheck the reported restart comparison")
    return sorted(result, key=lambda r: (r["restart"], r["rhs"]))


FIGURES = ROOT / "docs/figures"
PLOTS = ("cpu-time", "prediction-cost", "gmres-20", "gmres-50", "gmres-100")


def verify_figure(svg):
    root = xml.fromstring(svg)
    for steps, source in product((4, 12), ("Archive", "Colab")):
        group = root.find(f".//*[@id='pairs-{source}-{steps}']")
        check(group is not None and len(group.findall(".//{*}use")) == 30,
              f"Missing plotted observations for {source}, {steps} steps")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Audit saved vectors and HTML without Matplotlib")
    parser.add_argument("--export", type=Path, help="Also write journal PDFs and 600 dpi PNGs")
    parser.add_argument("--html-only", action="store_true",
                        help="Refresh just the HTML using previously audited plots")
    args = parser.parse_args()
    if args.html_only and (args.check or args.export):
        parser.error("Use --html-only by itself")
    if args.check and args.export:
        parser.error("Use --export when rendering new figures")
    runs, directions = timings(), diagnostic()
    payload = json.dumps(dict(timings=runs, directions=directions), separators=(",", ":"), allow_nan=False)
    if not args.check and not args.html_only:
        from scripts.benchmark_plots import build
        from scripts.design_figure import draw
        draw(ROOT / "report/figures/design.pdf")
        build(runs, directions, FIGURES, explorer=True)
        build(runs, directions, ROOT / "report/figures", "pdf")
        if args.export:
            for ext in ("pdf", "png", "svg"):
                build(runs, directions, args.export, ext)
    # Backends and font libraries can serialize equivalent vectors differently.
    # Verify the archived render against the exact input, plotting code and output hashes.
    charts = {name: (FIGURES / f"{name}.svg").read_bytes() for name in PLOTS}
    verify_figure(charts["cpu-time"])
    verify_figure(charts["prediction-cost"])
    sources = {"observations": payload.encode(),
               "plot_code": Path(__file__).with_name("benchmark_plots.py").read_bytes(),
               **{f"{k}.svg": v for k,v in charts.items()}}
    for name in ("cpu-time", "prediction-cost", "gmres-restarts"):
        sources[f"{name}.pdf"] = (ROOT / "report/figures" / f"{name}.pdf").read_bytes()
    hashes = json.dumps({k: sha256(v).hexdigest() for k,v in sources.items()}, indent=2, sort_keys=True)
    page = (ROOT / "scripts/benchmark_view.html").read_text(encoding="utf-8")
    page = page.replace("/*DATA*/null", payload.replace("<", r"\u003c"))
    for name, contents in charts.items():
        page = page.replace(f"@{name}@", "data:image/svg+xml;base64," + b64encode(contents).decode("ascii"))
    for output, content in [(FIGURES / "manifest.json", hashes + "\n"), (ROOT / "reports/benchmark.html", page)]:
        checking = args.check or (args.html_only and output.name == "manifest.json")
        if checking:
            check(output.read_text(encoding="utf-8") == content, f"Rebuild {output.name} with python -m scripts.benchmark_view")
        else:
            output.write_text(content, encoding="utf-8")
        print(f"{'Verified' if checking else 'Built'} {output.name}")


if __name__ == "__main__":
    main()
