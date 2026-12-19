"""Vector figures for the benchmark report and its offline explorer."""
from __future__ import annotations

from math import log10
from statistics import median

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from eval.audit_pilot import check

INK, TEAL, COPPER = "#142D43", "#00756E", "#AF4826"
GRID = "#d0dae0"
STYLE = {"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
         "svg.fonttype": "path", "svg.hashsalt": "nla-nn-cpu", "text.color": INK,
         "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
         "ytick.color": INK, "axes.linewidth": .65, "mathtext.fontset": "dejavusans",
         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"}
OPERATORS = [
    ("saddle_point", "Saddle point"),
    ("advection_diffusion", "Advection–diffusion"),
    ("Bai/cdde2", "Bai/cdde2"),
    ("HB/bcsstk03", "HB/bcsstk03"),
    ("HB/1138_bus", "HB/1138_bus"),
    ("anisotropic_poisson", "Anisotropic Poisson"),
    *[(f"shifted_laplacian_kappa_{10**p:g}", rf"Path, $\kappa_2=10^{p}$") for p in range(1,5)],
]


def runtime(records):
    """Keep all three right-hand sides in a fixed order within each horizon."""
    fig = Figure(figsize=(7.8, 4.85))
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=.201, right=.973, bottom=.152, top=.813, wspace=.105)
    ticks = [1, 2, 5, 10, 20, 50, 100]
    series = [(4, TEAL, "o", -.205), (12, COPPER, "D", .205)]
    for ax, source, title in zip(axes, ("Archive", "Colab"),
                                 ("(A)  Original CPU benchmark", "(B)  Colab CPU replication")):
        ax.set_title(title, pad=8, fontsize=10.6, weight="bold", color=INK)
        ax.set_xscale("log")
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlim(.91, 109)
        ax.set_ylim(9.5, -.5)
        ax.set_yticks(range(10), [name for _, name in OPERATORS])
        ax.tick_params(axis="y", length=0, pad=5)
        ax.tick_params(axis="x", length=3, pad=4)
        ax.spines[["top", "right", "left"]].set_visible(False)
        for i in range(0, 10, 2):
            ax.axhspan(i-.5, i+.5, color="#f1f5f7", lw=0)
        ax.grid(axis="x", color=GRID, lw=.55)
        ax.axvline(1, color=INK, lw=1.1, ls=(0, (4, 2)))
        for steps, color, marker, offset in series:
            sample = {(r["case"], r["rhs"]): r["ratio"] for r in records
                      if r["source"] == source and r["steps"] == steps and r["ratio"] is not None}
            check(set(sample) == {(case,i) for case,_ in OPERATORS for i in range(3)},
                  "Unexpected paired systems")
            xs = [sample[case, i] for case, _ in OPERATORS for i in range(3)]
            ys = [j + offset + (i-1)*.123 for j in range(10) for i in range(3)]
            check(all(.91 < x < 109 for x in xs), "Update the axis range")
            ax.scatter(xs, ys, s=12.6 if steps == 4 else 9.6, marker=marker, c=color,
                       edgecolors="white", linewidths=.3, zorder=3, gid=f"pairs-{source}-{steps}")
            ax.text(.47 if steps == 4 else .53, 1.137, f"{median(xs):.2f}×",
                    transform=ax.transAxes, ha="right" if steps == 4 else "left",
                    fontsize=10.5, weight="bold", color=color, gid=f"median-{source}-{steps}")
    fig.text(.181, .9035, "Median ratio", ha="right", fontsize=9, color=INK)
    legend = [Line2D([], [], marker=m, color=c, lw=0, markersize=5, label=f"{h} steps")
              for h,c,m,_ in series]
    legend.append(Line2D([], [], color=INK, ls=(0,(4,2)), lw=1.1, label="Equal time"))
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.584,1.006), ncol=3,
               handlelength=1.7, columnspacing=1.7, handletextpad=.38, frameon=False)
    fig.text(.586, .032, r"Total time ratio  $T_{\rm guarded}/T_{\rm Jacobi}$  (log scale)",
             ha="center", fontsize=10)
    return fig


def prediction_cost(records):
    """Display all 30 phase ratios per row, offsetting nearby dots vertically."""
    fig = Figure(figsize=(7.8, 3.03))
    ax = fig.subplots()
    fig.subplots_adjust(left=.194, right=.756, bottom=.199, top=.862)
    ticks = [1, 2, 5, 10, 20, 50, 100]
    ax.set_xscale("log")
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_xlim(.70, 109)
    ax.set_ylim(3.55, -.55)
    ax.set_xlabel("Graph construction and inference / total Jacobi time  (log scale)", labelpad=6)
    ax.minorticks_off()
    ax.tick_params(axis="y", length=0, pad=8)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.axvspan(.70, 1, color="#e0f2ed", lw=0)
    ax.grid(axis="x", color=GRID, lw=.55)
    ax.axvline(1, color=INK, ls=(0, (4, 2)), lw=1)
    ax.axhline(1.5, color=GRID, lw=.55)
    for xpos, text in ((1, "Equal time"), (1.11, "Median"), (1.31, "Above 1×")):
        ax.text(xpos, 1.06, text, transform=ax.get_xaxis_transform() if xpos == 1 else ax.transAxes,
                ha="center", fontsize=9, weight="bold")
    labels = []
    for k, (source, steps) in enumerate([("Archive",4), ("Archive",12), ("Colab",4), ("Colab",12)]):
        xs = sorted(r["overhead"] for r in records if r["source"] == source and
                    r["steps"] == steps and r["overhead"] is not None)
        check(len(xs) == 30 and .7 < min(xs) and max(xs) < 109, "Review prediction cost ratios")
        labels.append(f"{'Pilot' if k < 2 else 'Colab'}  ·  {steps} steps")
        color = TEAL if steps == 4 else COPPER
        offsets = []
        for idx, x in enumerate(xs):
            occupied = {offsets[j] for j in range(idx) if log10(x / xs[j]) < .028}
            offsets.append(next(t for t in [0, 1, -1, 2, -2, 3, -3, 4, -4] if t not in occupied))
        ys = [k + d*.103 for d in offsets]
        ax.scatter(xs, ys, marker="o" if steps == 4 else "D", s=11 if steps == 4 else 7.6,
                   c=color, edgecolors="white", linewidths=.27, zorder=3, gid=f"pairs-{source}-{steps}")
        for x, text in [(1.11, f"{median(xs):.2f}×"), (1.31, f"{sum(x > 1 for x in xs)}/30")]:
            ax.text(x, k, text, transform=ax.get_yaxis_transform(), ha="center",
                    va="center", color=color, weight="bold", fontsize=9.5)
    ax.set_yticks(range(4), labels)
    return fig


def direction(pairs, restart=None):
    """Use a common zero and common scale for every restart comparison."""
    fig = Figure(figsize=(7.8, 2.95))
    ax = fig.subplots()
    fig.subplots_adjust(left=.116, right=.978, bottom=.20, top=.864)
    series = [(20, "#42647e"), (50, TEAL), (100, COPPER)]
    if restart is not None:
        series = [(m,c) for m,c in series if m == restart]
    for j,(m,c) in enumerate(series):
        sample = sorted((r["rhs"], r["delta"]) for r in pairs if r["restart"] == m)
        check([rhs for rhs,_ in sample] == list(range(12)), "Expected 12 matched diagnostic pairs")
        delta = [value for _,value in sample]
        check(min(delta) >= 0 and max(delta) <= 85, "Update diagnostic plot limits")
        x = [rhs + (j-1)*.24 if restart is None else rhs for rhs,_ in sample]
        bars = ax.bar(x, delta, color=c, width=.22 if restart is None else .6,
                      label=f"Restart {m}   (median +{median(delta):g})")
        if restart is not None:
            ax.bar_label(bars, padding=2, color=INK, fontsize=9)
    ax.set(ylim=(0,95), xlim=(-.6,11.6), xticks=list(range(12)), yticks=[0,20,40,60,80])
    ax.set_ylabel("Extra GMRES iterations", labelpad=7)
    ax.set_xlabel("Right-hand side index", labelpad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.55)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5,.98), frameon=False,
              ncol=len(series), fontsize=8.6, columnspacing=1.6, handlelength=1.1, handletextpad=.55)
    return fig


def build(records, diagnostics, output, fmt="svg", *, explorer=False):
    output.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context(STYLE):
        charts = {"cpu-time": runtime(records), "prediction-cost": prediction_cost(records)}
        if explorer:
            for m in (20,50,100):
                charts[f"gmres-{m}"] = direction(diagnostics, m)
        else:
            charts["gmres-restarts"] = direction(diagnostics)
        for name, fig in charts.items():
            metadata = {"Date": None} if fmt == "svg" else {"CreationDate": None} if fmt == "pdf" else {}
            path = output / f"{name}.{fmt}"
            fig.savefig(path, format=fmt, metadata=metadata, dpi=600)
            if fmt == "svg":
                lines = path.read_text(encoding="utf-8").splitlines()
                path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
