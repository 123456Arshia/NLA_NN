"""Build the GitHub figure and an offline, self-contained results explorer.

Run from the repository root with python -m scripts.benchmark_view [--check].
The Python standard library suffices. No inference or new timings take place.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from html import escape
from itertools import product
import json
import math
from pathlib import Path
from statistics import median

from eval.audit_pilot import ROOT, RGS, check, collapse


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
            for (name, rhs), group in sorted(systems.items()):
                n, j = group[RGS], group["jacobi_warm"]
                paired = j["converged"] and n["converged"]
                records.append(dict(source=source, steps=steps, case=name, rhs=rhs,
                                    solver="CG" if cases[name]["spd"] else "GMRES",
                                    accepted=n["used_rgs"] == "True",
                                    quality=n["proposal"] / j["initial"],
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


def figure(records):
    """One x coordinate per paired system. Vertical offsets only separate marks."""
    ink, muted = "#172e43", "#4a6176"
    def xpos(ratio):
        check(0.75 <= ratio <= 100, "Update the chart limits for new evidence")
        return 212 + 322 * math.log10(ratio)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 416" width="1000" height="416" '
        'role="img" aria-labelledby="name desc">',
        '<title id="name">Total CPU time relative to a Jacobi warm start</title>',
        '<desc id="desc">Each row shows 30 paired systems on a log scale. Every dot lies above parity. '
        'Three systems failed for both methods in each run.</desc>',
        '<rect x="0" y="0" width="1000" height="416" rx="14" fill="#f6f9fb"/>',
        f'<g fill="{ink}" font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, text, size=17, color=ink, weight=400, anchor="start"):
        svg.append(f'<text x="{x:.2f}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}" fill="{color}">{escape(text)}</text>')

    label(31, 40, "Total CPU time relative to a Jacobi warm start", 24, weight=700)
    label(31, 68, "One dot per solved pair   ·   Five repeats per method   ·   Vertical bars mark the medians", 17, muted)
    label(31, 109, "STEPS", 14, muted, 700)
    label(106, 109, "RUN", 14, muted, 700)
    label(967, 109, "MEDIAN", 14, muted, 700, "end")
    for x in (1, 2, 5, 10, 20, 50, 100):
        mark = xpos(x)
        label(mark, 109, f"{x}×", 16, ink if x == 1 else muted, 700 if x == 1 else 400, "middle")
        stroke = "#425e72" if x == 1 else "#d7e1e8"
        svg.append(f'<path d="M{mark:.2f} 122V359" stroke="{stroke}" stroke-width="1.4"/>')
    svg.append('<path d="M30 236H969" stroke="#cedae3"/>')
    for i, (steps, source) in enumerate(product((4, 12), ("Archive", "Colab"))):
        y = (150, 208, 271, 329)[i]
        color = "#007c76" if steps == 4 else "#5c4eb1"
        label(31, y + 6, str(steps), 21, color, 700)
        label(106, y + 6, source)
        sample = [r for r in records if r["steps"] == steps and r["source"] == source and r["ratio"]]
        check(len(sample) == 30, "Unexpected paired sample")
        mid = median(r["ratio"] for r in sample)
        marks = []
        for row in sorted(sample, key=lambda r: r["ratio"]):
            x = xpos(row["ratio"])
            offsets = sorted(range(-27, 28), key=abs)
            dy = next((k for k in offsets if all(math.hypot(x-a, k-b) > 8.2 for a, b in marks)), None)
            check(dy is not None, "Insufficient vertical room for all pairs")
            marks.append((x, dy))
            title = f'{row["case"]} · RHS {row["rhs"]} · {row["ratio"]:.3f}×'
            svg.append(f'<circle cx="{x:.2f}" cy="{y+dy}" r="3.9" fill="{color}">'
                       f'<title>{escape(title)}</title></circle>')
        for stroke, w in (("#f6f9fb", 6), (ink, 3)):
            svg.append(f'<path d="M{xpos(mid):.2f} {y-22}v44" stroke="{stroke}" stroke-width="{w}"/>')
        label(967, y + 6, f"{mid:.2f}×", 21, color, 700, "end")
    label(31, 391, "1× means equal time. Values to the right favor Jacobi. The horizontal axis is logarithmic.", 17, muted)
    return "\n".join([*svg, "</g></svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if either committed view is stale")
    args = parser.parse_args()
    runs, directions = timings(), diagnostic()
    chart = figure(runs)
    payload = json.dumps(dict(timings=runs, directions=directions), separators=(",", ":"), allow_nan=False)
    page = (ROOT / "scripts/benchmark_view.html").read_text(encoding="utf-8")
    page = page.replace("<!--CHART-->", chart).replace("/*DATA*/null", payload.replace("<", r"\u003c"))
    for name, content in [("docs/figures/cpu-time.svg", chart), ("reports/benchmark.html", page)]:
        output = ROOT / name
        if args.check:
            check(output.read_text(encoding="utf-8") == content, f"Rebuild {name} with python -m scripts.benchmark_view")
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(content, encoding="utf-8")
        print(f"{'Verified' if args.check else 'Built'} {name}")


if __name__ == "__main__":
    main()
