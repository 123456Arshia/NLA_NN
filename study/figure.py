"""Draw the budget figure from results/budgets.csv: the time a network may take, divided by what a U-Net takes.

    python figure.py results/budgets.csv --output results/budget.png
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FAMILIES = {"poisson_2d": "2D Poisson", "smooth_2d": "2D smooth coefficients", "jump_2d": "2D jumping coefficients",
            "smooth_3d": "3D smooth coefficients"}


FLOOR = -0.35  # Every negative budget means the same thing, so all of them are drawn at this height.


def draw(rows, loads_per_matrix: str):
    """One panel per tolerance and family. The worse of the two non-rough error shapes is shown."""
    tolerances = {"1e-02": "10$^{-2}$", "1e-04": "10$^{-4}$", "1e-08": "10$^{-8}$"}
    figure, axes = plt.subplots(len(tolerances), len(FAMILIES), figsize=(10, 7), sharex="col", sharey=True, layout="constrained")
    styles = {"0.1": ("#7FA9CF", "v", "10% error"), "0.01": ("#1F6FB4", "o", "1% error"), "0.001": ("#0B2F52", "s", "0.1% error")}
    for i, (tol, tol_name) in enumerate(tolerances.items()):
        for j, (family, title) in enumerate(FAMILIES.items()):
            ax = axes[i, j]
            chosen = [r for r in rows if r["tol"] == tol and r["loads"] == "unrelated" and r["shape"] != "rough"
                      and r["loads_per_matrix"] == loads_per_matrix and r["case"].startswith(family)]
            sizes = sorted({int(r["unknowns"]) for r in chosen})
            ax.axhspan(-0.95, 0, color="#EDEDED", linewidth=0)
            ax.axhline(1, color="#B5400F", linestyle="--", linewidth=1.6)
            for k, (error, (colour, marker, label)) in enumerate(styles.items()):
                worst = {}
                for r in chosen:
                    if r["error"] == error:
                        ratio = tuple(float(r[key]) / float(r["unet8_ms"]) for key in ("budget_ms", "low_ms", "high_ms"))
                        n = int(r["unknowns"])
                        worst[n] = min(worst.get(n, ratio), ratio)
                x = [position + 0.12 * (k - 1) for position in range(len(sizes))]
                y, low, high = (np.maximum(v, FLOOR) for v in zip(*(worst[n] for n in sizes)))
                ax.errorbar(x, y, [y - low, high - y], color=colour, marker=marker, markersize=6, linewidth=0, elinewidth=1.4,
                            capsize=2.5, label=label)
            ax.set_xticks(range(len(sizes)), [f"{n / 1000:.0f}k" for n in sizes])
            ax.set_xlim(-0.5, len(sizes) - 0.5)
            ax.set_ylim(-0.95, 3.6)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=11, loc="left")
            if j == 0:
                ax.set_ylabel(f"Tolerance {tol_name}\nBudget / U-Net time", fontsize=10)
            if i == len(tolerances) - 1:
                ax.set_xlabel("Unknowns", fontsize=10)
            ax.tick_params(labelsize=9)
    axes[2, 0].text(-0.42, 1.1, "above this line, a small U-Net wins", fontsize=9, color="#B5400F")
    axes[2, 0].text(-0.42, -0.8, "even a free network loses", fontsize=9, color="#444444")
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False, fontsize=10)
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("budgets", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--loads", default="1", choices=("1", "10", "100"))
    args = parser.parse_args()
    with args.budgets.open(newline="") as stream:
        draw(list(csv.DictReader(stream)), args.loads).savefig(args.output, dpi=200)


if __name__ == "__main__":
    main()
