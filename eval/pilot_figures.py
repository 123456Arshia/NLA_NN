"""Regenerate the figures in the Markdown report from the archived trial CSVs."""
import csv
import json
from statistics import median

import matplotlib.pyplot as plt

from eval.audit_pilot import ROOT, collapse


def ratios(name, metric):
    folder = ROOT / "reports" / name
    cases = json.loads((folder / "summary.json").read_text())["cases"]
    with (folder / "timings.csv").open(newline="") as stream:
        systems = collapse(list(csv.DictReader(stream)), cases)
    return sorted(m["rgs_guarded"][metric] / m["jacobi_warm"]["total_ms"]
                  for m in systems.values() if m["rgs_guarded"]["converged"] and m["jacobi_warm"]["converged"])


def chart(metric):
    cost = metric == "inference_ms"
    fig, ax = plt.subplots(figsize=(9, 2.9))
    ax.set_xscale("log")
    ax.set_xlim(0.9, 108)
    ax.set_ylim(-.65, 1.65)
    ax.axvline(1, color="#112D44", linewidth=1.1)
    ax.set_yticks([1, 0], ["4 steps", "12 steps"])
    ticks = [1, 2, 5, 10, 20, 50, 100]
    ax.set_xticks(ticks, [f"{v}×" for v in ticks])
    ax.minorticks_off()
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#CBD9DF", linewidth=.6)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    for y, name, color in [(1, "cv_benchmark_h4", "#006D69"), (0, "cv_benchmark", "#B94720")]:
        a = ratios(name, metric)
        if cost:
            ax.hlines(y, min(a), max(a), color=color, linewidth=1.5)
            ax.scatter([min(a), median(a), max(a)], [y]*3, s=[20, 45, 20], color=color)
            for x in [min(a), median(a), max(a)]:
                ax.text(x, y+.18, f"{x:.2f}×", ha="center", color=color, weight="bold")
        else:
            occupied = []
            for x in a:
                for j in range(30):
                    offset = ((j+1)//2) * (-1)**j * .10
                    if all(abs(offset-q) > .08 or max(x/u, u/x) > 1.05 for u, q in occupied):
                        break
                occupied.append((x, offset))
                ax.scatter(x, y+offset, color=color, s=20)
            ax.vlines(median(a), y-.35, y+.35, color="#112D44", linewidth=1.4)
            ax.text(median(a)*.90, y+.36, f"{median(a):.2f}×", ha="right", weight="bold")
    ax.set_title(("Inference alone" if cost else "Guarded total time") + " / full Jacobi warm-start time",
                 loc="left", weight="bold", color="#112D44", pad=12)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    for metric, name in [("total_ms", "timeplot"), ("inference_ms", "costplot")]:
        chart(metric).savefig(ROOT / "docs" / (name + ".svg"), bbox_inches="tight")
