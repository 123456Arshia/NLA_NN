"""Export and plot a compact, descriptive record of the locked development run."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import median

DATA = Path(__file__).with_name("development.json")
WORK = {"smooth": "Smooth", "low_rank": "Rank four", "abrupt": "Reset", "independent": "Independent"}
LABEL = {"poisson_16": "Poisson", "convection_16": "Convection–diffusion", "Bai/cdde2": "Bai/cdde2"}


def extract(run):
    from eval.sequence_analysis import analyze
    from eval.sequence_study import plan
    cfg = json.loads((run / "settings.json").read_bytes())
    if not plan("sequence_dev").items() <= cfg.items() or cfg["environment"]["model_device"] != "cpu":
        raise ValueError("Expected the three-operator CPU development design")
    report = analyze(run)
    info = json.loads((run / "complete.json").read_bytes())
    with (run / "trials.csv").open(newline="") as fh:
        trials = list(csv.DictReader(fh))
    with (run / "analysis/pairs.csv").open(newline="") as fh:
        pairs = list(csv.DictReader(fh))
    if info["rows"] != 2640 or len(pairs) != 12 or report["claim_permitted"]:
        raise ValueError("Unexpected development grid")
    for pair in pairs:
        rows = [r for r in trials if r["case"] == pair["case"] and r["workload"] == pair["workload"]
                and r["method"] == "adaptive"]
        pair["accepted"] = sum(r["accepted"] == "True" for r in rows)
        pair["fallback"] = sum(r["fallback"] == "True" for r in rows)
        pair["skipped"] = sum(r["skipped"] == "True" for r in rows)
    return dict(sha256=info["sha256"], bundle=cfg["bundle_sha256"], pairs=pairs,
                successes=sum(r["status"] == "ok" for r in trials))


def build(tmp):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator
    data = json.loads(DATA.read_text())
    rows = data["pairs"]
    if (data["successes"] != 2640 or len(rows) != 12 or
            any(r["fastest"] != "lu" or r["accepted"] + r["fallback"] != 20 for r in rows)):
        raise ValueError("The development text assumes the original complete run")
    by = {(r["workload"], r["case"]): r for r in rows}
    def ratios(w):
        return [float(by[w,c]["candidate_ms"]) / float(by[w,c]["fastest_ms"]) for c in LABEL]
    fig, ax = plt.subplots(figsize=(7.0, 2.95), layout="constrained")
    ax.set_xscale("log", base=2)
    ax.axvline(1, color="#9aa7ac", lw=1.3)
    for y, w in enumerate(WORK):
        scores = ratios(w)
        ax.hlines(y, min(scores), max(scores), color="#d3dde0", lw=1.4)
    for k, (case, title) in enumerate(LABEL.items()):
        ax.scatter([ratios(w)[k] for w in WORK], range(4), s=49, label=title,
                   marker=("o","D","^")[k], color=("#006D69","#B94720","#365394")[k], zorder=3)
    ax.set_yticks(range(4), WORK.values())
    ax.set_ylim(3.55, -.6)
    ax.set_xlim(.58,3.75)
    ticks = (.625,.8,1,1.25,1.6,2,2.5,3.2)
    ax.set_xticks(ticks, [str(x) for x in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="both", length=0, pad=6)
    ax.set_xlabel("Total sequence time relative to cached LU  ·  log scale", labelpad=8)
    ax.legend(loc="lower center", bbox_to_anchor=(.5,1.01), frameon=False, ncol=3, fontsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(tmp / "development.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    lines = []
    for w,title in WORK.items():
        counts = [sum(by[w,c][field] for c in LABEL) for field in ("accepted","fallback","skipped")]
        lines.append(f"{title} & {counts[0]} & {counts[1]} & {counts[2]} & {median(ratios(w)):.3f} " + r"\\")
    (tmp / "development-rows.tex").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(DATA.parents[1]))
    print(json.dumps(extract(Path(sys.argv[1])), indent=2))
