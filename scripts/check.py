"""Run every check on this computer before uploading. Nothing runs on GitHub.

    python scripts/check.py
"""
from __future__ import annotations

import csv
import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("bench_solvers.py", "dry_run.py", "data", "datasets", "eval", "models", "scripts", "train")


def commands(scratch: Path) -> dict[str, list[str]]:
    checks = {
        "archive": ["-I", "-B", "-S", "verify.py"],
        "sensitivity": ["-I", "-B", "-S", "scripts/sensitivity.py", "--check"],
        "report tables": ["-I", "-B", "-S", "scripts/report_tables.py", "--check"],
        "results viewer": ["-B", "-S", "-m", "scripts.benchmark_view", "--check"],
        "replay comparison": ["-B", "validation/compare.py", "--check"],
        "syntax": ["-m", "compileall", "-q", *SOURCES],
        "fresh-run interface": ["rerun.py", "check", "--output", str(scratch / "rerun")],
        "synthetic benchmark": ["-W", "ignore", "-m", "eval.run_experiments", "--suite", "synthetic", "--offline", "--horizon", "4",
                                "--rhs-count", "1", "--repeats", "1", "--warmups", "0", "--output-dir", str(scratch / "benchmark")],
    }
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        checks[path.stem] = ["-B", "-W", "ignore", "-m", "unittest", f"tests.{path.stem}"]
    return checks


def benchmark_problem(path: Path) -> str | None:
    """Describe what is wrong with the synthetic benchmark's results, if anything."""
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 12 or {row["solver"] for row in rows} != {"cg", "gmres"}:
        return f"expected 3 systems and 4 methods with both solvers, got {len(rows)} trials"
    for row in rows:
        if row["converged"] != "True" or not float(row["residual"]) <= 1e-8 or not 0 < float(row["total_ms"]) < math.inf:
            return f"bad trial: {row}"
    return None


def main() -> int:
    environment = os.environ | {name: "1" for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")} | {"MPLBACKEND": "Agg"}
    begin, failures = time.monotonic(), []
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(os.cpu_count() or 1) as pool:
        def run(item):
            name, command = item
            result = subprocess.run([sys.executable, *command], cwd=ROOT, env=environment, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            problem = f"exit code {result.returncode}" if result.returncode else None
            if name == "synthetic benchmark" and not problem:
                problem = benchmark_problem(Path(folder) / "benchmark" / "timings.csv")
            return name, problem, result.stdout

        for name, problem, output in pool.map(run, commands(Path(folder)).items()):
            print(f"{'FAILED' if problem else 'ok':7s}{name}", flush=True)
            if problem:
                failures.append(name)
                print(f"{problem}\n{output[-3000:]}")
    print(f"{len(failures)} failed: {', '.join(failures)}" if failures else "Everything passed.", f"({time.monotonic() - begin:.0f} s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
