"""Compare the follow-up CPU replay with the original Colab records by trial identity."""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from eval.colab_study import verify_legacy_run
from scripts.verify_results import read_grid, require, timing


def records(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def indexed(path):
    rows = records(path / "trials.csv")
    keys = ("case", "rhs_type", "rhs_index", "horizon", "restart", "method", "repeat")
    table = {tuple(row.get(k, "") for k in keys): row for row in rows}
    require(len(table) == len(rows), "duplicate trial in " + str(path))
    return table


def compare(profile, original):
    replay = HERE / profile
    for folder in (original, replay):
        verify_legacy_run(folder)
    before, after = indexed(original), indexed(replay)
    require(before.keys() == after.keys(), "trial identity")
    iteration_changes = []
    differences = []
    guard = 0
    for key in sorted(before):
        a, b = before[key], after[key]
        if a.get("used_rgs") != b.get("used_rgs"):
            guard += 1
        if a["iterations"] != b["iterations"]:
            iteration_changes.append(key)
        if a["converged"] != b["converged"]:
            differences.append([profile, *key, a["converged"], b["converged"], a["iterations"],
                                b["iterations"], a["residual"], b["residual"]])
    print(f"{profile}: {len(after)} trials, {len(iteration_changes)} iteration-count changes, "
          f"{len(differences)} convergence changes, {guard} guard changes")
    require(guard == 0, "changed guard")
    if profile == "replicate":
        matrices = json.loads((replay / "matrices.json").read_bytes())
        grid = read_grid(replay / "trials.csv", matrices)
        for h, expected in ((4, 3.99), (12, 9.79)):
            _, result = timing(grid, h)
            require(result["paired"] == 30 and result["faster"] == 0 and
                    round(result["ratio"], 2) == expected, "replay timing summary")
            print(f"  {h} steps: {result['faster']}/{result['paired']} faster, "
                  f"median ratio {result['ratio']:.2f}")
        require({k[0] for k in iteration_changes} == {"HB/bcsstk03"}, "timing differences")
    if profile == "directions":
        for restart, expected in (("20", 52.5), ("50", 51), ("100", 1)):
            deltas = []
            for key, row in after.items():
                case, kind, rhs, horizon, m, method, repeat = key
                if (case, kind, horizon, m, method) != ("Bai/cdde2", "gaussian", "12", restart, "rgs_raw"):
                    continue
                control = after[case, kind, rhs, horizon, m, "oracle_matched", repeat]
                require(row["converged"] == control["converged"] == "True", "unpaired comparison")
                deltas.append(int(row["iterations"]) - int(control["iterations"]))
            require(len(deltas) == 12 and median(deltas) == expected, "replayed restart comparison")
            print(f"  restart {restart}: {median(deltas)} median extra iterations")
        require(all(r[1] == "Bai/cdde3" and r[5] == "20" for r in differences), "failure location")
        require(sum(r[9] == "True" for r in differences) == 7, "new successes")
    return len(iteration_changes), differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the saved differences without writing.")
    args = parser.parse_args()
    summary = io.StringIO()
    writer = csv.writer(summary, lineterminator="\n")
    writer.writerow(["profile", "case", "rhs_type", "rhs_index", "horizon", "restart", "method",
                     "repeat", "colab_success", "replay_success", "colab_iterations",
                     "replay_iterations", "colab_residual", "replay_residual"])
    for profile, source, expected in [("replicate", "colab/replicate", (80, 0)),
                                      ("explain", "colab/explain", (0, 0)),
                                      ("directions", "direction_pairs", (100, 13))]:
        counts, changes = compare(profile, ROOT / "reports" / source)
        require((counts, len(changes)) == expected, "comparison with " + source)
        writer.writerows(changes)
    path = HERE / "convergence_changes.csv"
    if args.check:
        require(path.read_bytes() == summary.getvalue().encode(), "convergence comparison CSV")
    else:
        path.write_bytes(summary.getvalue().encode())


if __name__ == "__main__":
    main()
