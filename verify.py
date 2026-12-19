"""Verify archived evidence without network access, model deserialization or new solves."""
from __future__ import annotations
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import runpy
from statistics import median

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT / "reports"


def require(ok, detail):
    if not ok:
        raise ValueError(f"Evidence check failed: {detail}")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_manifest():
    expected_files = {Path("models/rgs/best.pt")}
    for group in ("cv_benchmark", "cv_benchmark_h4", "colab/replicate", "colab/explain", "direction_pairs"):
        expected_files.update(p.relative_to(ROOT) for p in (RECORDS / group).iterdir()
                              if p.suffix in {".json", ".csv"})
    checked = set()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        require(Path(name) in expected_files and name not in checked, name)
        checked.add(name)
        p = (ROOT / name).resolve()
        require(p.is_relative_to(ROOT) and p.is_file() and digest(p) == expected, name)
    require({Path(x) for x in checked} == expected_files, "incomplete evidence manifest")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def pack(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def directions(checkpoint):
    base = RECORDS / "direction_pairs"
    proof = json.loads((base / "complete.json").read_bytes())
    for name in ["settings.json", "matrices.json", "trials.csv", "pairs.csv"]:
        require(proof["sha256"][name] == digest(base / name), name)
    cfg = json.loads((base / "settings.json").read_bytes())
    require(cfg["checkpoint_sha256"] == checkpoint and cfg["profile"] == "directions", "direction study")
    matrices = json.loads((base / "matrices.json").read_bytes())
    require(set(matrices) == {f"Bai/cdde{i}" for i in range(1, 7)}, "matrices")
    probes = runpy.run_path(str(ROOT / "eval/probe_summary.py"))
    grid = set(itertools.product(matrices, ["gaussian", "sparse"], range(12), [4, 8, 12],
                                 [20, 50, 100], probes["METHODS"]))
    trials = read_csv(base / "trials.csv")
    require(len(trials) == len(grid) == proof["rows"] == 5184, "diagnostic count")
    for row in trials:
        for name in ("rhs_index", "horizon", "restart", "iterations", "exit_code", "n", "nnz"):
            row[name] = int(row[name])
        for name in ("initial_residual", "preconditioned_initial_residual", "residual_cosine",
                     "residual", "relative_forward_error"):
            row[name] = float(row[name])
            require(math.isfinite(row[name]), name)
        key = tuple(row[n] for n in ("case", "rhs_type", "rhs_index", "horizon", "restart", "method"))
        require(key in grid, f"missing or duplicate {key}")
        grid.remove(key)
        spec = matrices[row["case"]]
        require(row["n"] == spec["order"] and row["nnz"] == spec["nnz"], key)
        require(0 <= row["iterations"] <= 1500 and row["residual"] >= 0, key)
        ok = row["exit_code"] == 0 and row["residual"] <= 1e-8
        require(row["converged"] == str(ok), key)
        row["converged"] = ok
    require(not grid, "incomplete grid")
    pairs, policies = probes["summarize_probes"](trials)
    require(len(pairs) == 1296 and pack(pairs) == (base / "pairs.csv").read_bytes(), "pair reconstruction")
    require(pack(policies) == (base / "policies.csv").read_bytes() and
            digest(base / "policies.csv") == proof["sha256"]["policies.csv"],
            "counterfactual policy reconstruction")
    require(all(math.isclose(p["raw_initial_residual"], p["oracle_initial_residual"], rel_tol=1e-10)
                for p in pairs), "matched initial residual norms")
    print("Expanded diagnostic: 5,184 solves reconstructed 1,296 paired records.")
    for restart, expected in [(20, 52.5), (50, 51), (100, 1)]:
        chosen = [p for p in pairs if p["case"] == "Bai/cdde2" and p["rhs_type"] == "gaussian"
                  and p["horizon"] == 12 and p["restart"] == restart]
        deltas = [p["raw_oracle_delta"] for p in chosen if p["raw_oracle_delta"] is not None]
        require(len(deltas) == 12 and median(deltas) == expected, f"restart {restart}")
        print(f"Bai/cdde2, 12 Gaussian inputs, 12 steps, restart {restart}: "
              f"median extra iterations {median(deltas):g} (range {min(deltas)} to {max(deltas)}).")


def main():
    check_manifest()
    cpu = runpy.run_path(str(ROOT / "scripts/verify_results.py"))
    results, original = cpu["audit"](ROOT)
    require(cpu["render"](results, original) == (ROOT / "docs/verified_results.md").read_text(),
            "stored timing summary")
    print("Verified the fixed checkpoint, 2,640 timed trials and 216 original diagnostic solves.")
    for run, h in itertools.product(["Pilot", "Colab"], [4, 12]):
        row = results[run, h]
        print(f"{run:6} {h:2} steps: accepted {row['accepted']}/33, faster {row['faster']}/30, "
              f"median time ratio {row['ratio']:.2f}, inference exceeded baseline on {row['expensive']}/30.")
    directions(cpu["MODEL"])


if __name__ == "__main__":
    main()
