"""Draw the completed CPU experimental design as a two-panel vector PDF."""
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.patches import Polygon, Rectangle

INK, TEAL, COPPER = "#142D43", "#00756E", "#AF4826"


def draw(path):
    """Write a six-inch-wide figure. All coordinates and type sizes are in points."""
    width, height = 432, 244
    with rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "text.usetex": False, "savefig.bbox": None}):
        fig = Figure(figsize=(width / 72, height / 72), facecolor="white")
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
        ax.set_axis_off()

        def box(x, y, w, h, fill, stroke="none"):
            ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=stroke, lw=.8))

        def text(x, y, label, size=9, color=INK, bold=False):
            ax.text(x, y, label, ha="center", va="center", color=color,
                    fontsize=size, fontweight="bold" if bold else "normal")

        def arrow(x, y0, y1):
            ax.plot([x, x], [y0, y1 - 4], lw=1, color=INK)
            ax.add_patch(Polygon([(x - 3, y1 - 5), (x + 3, y1 - 5), (x, y1)], color=INK, lw=0))

        # The fork represents shared experimental controls, not a sequence of runs.
        box(48, 1, 336, 23, "white", INK)
        text(216, 12.5, "One frozen checkpoint   ·   Relative residual tolerance 10⁻⁸", 9.3, bold=True)
        ax.plot([216, 216], [24, 32], lw=1, color=INK)
        ax.plot([104, 328], [32, 32], lw=1, color=INK)

        def branch(x, accent, title, design, count, scope, outcome, measure, pairing):
            arrow(x, 32, 42)
            box(x - 103, 43, 206, 72, "white", accent)
            box(x - 103, 43, 206, 21, accent)
            text(x, 53.5, title, 10.4, "white", True)
            for i, line in enumerate(design):
                text(x, 75 + i * 14, line)
            arrow(x, 116, 130)
            box(x - 103, 131, 206, 40, "white", accent)
            text(x, 144, count, 10.1, accent, True)
            text(x, 158, scope)
            arrow(x, 172, 186)
            box(x - 103, 187, 206, 56, "#F2F6F8", INK)
            text(x, 200, outcome, 9.8, INK, True)
            text(x, 215, measure)
            text(x, 229, pairing)

        branch(104, TEAL, "(A)  CPU timing",
               ("11 matrices × 3 inputs = 33 systems",
                "2 horizons (4 and 12 inference steps)",
                "4 starts × 5 timed repeats per horizon"),
               "1,320 trials per run", "Archived CPU run and Colab replication",
               "Ratio of median times", "Guarded neural start ÷ Jacobi start",
               "30 paired systems per run and horizon")
        branch(328, COPPER, "(B)  Residual direction",
               ("6 original and 144 follow-up systems",
                "3 horizons (4, 8 and 12 inference steps)",
                "4 starts × 3 GMRES restart lengths"),
               "216 original + 5,184 follow-up", "Diagnostic solves at restarts 20, 50, 100",
               "Paired iteration differences", "Raw prediction − norm-matched control",
               "Joint successes at each restart length")

        fig.savefig(Path(path), format="pdf", facecolor="white", transparent=False,
                    metadata={"CreationDate": None, "ModDate": None})


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Output PDF")
    draw(parser.parse_args().path)
