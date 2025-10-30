"""
Baseline solver benchmarking script.

Reads a manifest JSONL (e.g., train/val/test) and, for each sample, computes:
    * initial residual norms for {zero, Jacobi zero, 1×Gauss–Seidel}
    * CG (for SPD) or GMRES(restart=50) iterations with/without Jacobi preconditioner
    * wall-clock milliseconds and failure flags

Outputs per-sample CSV rows alongside aggregate summaries.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pathlib
import random
import subprocess
import sys
import time
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from datasets import io_utils, qa_checks


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    records = read_manifest(args.manifest)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict] = []
    for record in records:
        row = benchmark_sample(args.dataset_root, record, tol=args.tol)
        if row:
            rows.append(row)

    csv_path = output_dir / args.output_csv
    write_csv(rows, csv_path)
    summary_path = output_dir / "summary.json"
    summary = aggregate_summary(rows)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {csv_path}")
    print(f"Summary saved to {summary_path}")
    write_meta(output_dir / "meta.json", args, summary_path, len(rows))
    write_env_snapshot(output_dir / "env.txt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark CG/GMRES baselines for manifest samples.")
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--dataset-root", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--output-csv", type=str, default="baselines.csv")
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def read_manifest(path: pathlib.Path) -> List[Dict]:
    records: List[Dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def benchmark_sample(dataset_root: pathlib.Path, record: Dict, tol: float) -> Optional[Dict]:
    sample_path = dataset_root / record["path"]
    meta_path = sample_path / io_utils.META_FILENAME
    if not meta_path.exists():
        print(f"[baseline] Missing meta.json for {sample_path}, skipping.")
        return None
    meta = json.loads(meta_path.read_text())

    try:
        A = io_utils.mmread_csr(sample_path / io_utils.DEFAULT_MATRIX_FILENAME)
        b = np.load(sample_path / io_utils.B_FILENAME)
        if b.ndim > 1:
            b = b[:, 0]
        x_true = np.load(sample_path / io_utils.X_TRUE_FILENAME)
        if x_true.ndim > 1:
            x_true = x_true[:, 0]
    except Exception as exc:
        print(f"[baseline] Failed to load matrices for {sample_path}: {exc}")
        return None

    spd = bool(meta.get("spd", False))
    A_csr = A.tocsr()
    diag = A_csr.diagonal()
    safe_diag = np.where(np.abs(diag) > 0, diag, 1.0)
    inv_diag = 1.0 / safe_diag
    jacobi = spla.LinearOperator(A_csr.shape, lambda x: inv_diag * x)

    residuals = initial_residuals(A_csr, b)

    results: Dict[str, Dict] = {}
    if spd:
        results.update(run_solver(A_csr, b, tol, solver=spla.cg, name="cg_zero"))
        results.update(run_solver(A_csr, b, tol, solver=spla.cg, name="cg_jacobi", M=jacobi))
    else:
        results.update(
            run_solver(
                A_csr,
                b,
                tol,
                solver=lambda A, b, **kw: spla.gmres(A, b, restart=50, callback_type="legacy", **kw),
                name="gmres_zero",
            )
        )
        results.update(
            run_solver(
                A_csr,
                b,
                tol,
                solver=lambda A, b, **kw: spla.gmres(A, b, restart=50, callback_type="legacy", **kw),
                name="gmres_jacobi",
                M=jacobi,
            )
        )

    row = {
        "path": record["path"],
        "domain": record.get("domain"),
        "n": record.get("n"),
        "nnz": record.get("nnz"),
        "kappa_est": record.get("kappa_est"),
        "kappa_bin": record.get("kappa_bin"),
        "initial_res_zero": residuals["zero"],
        "initial_res_jacobi": residuals["jacobi"],
        "initial_res_gs": residuals["gauss_seidel"],
    }
    for key, result in results.items():
        row[f"{key}_iters"] = result["iterations"]
        row[f"{key}_residual"] = result["residual"]
        row[f"{key}_ms"] = result["wall_ms"]
        row[f"{key}_failed"] = result["failed"]
    return row


def initial_residuals(A: sparse.csr_matrix, b: np.ndarray) -> Dict[str, float]:
    zero = np.zeros_like(b)
    diag = A.diagonal()
    safe_diag = np.where(np.abs(diag) > 0, diag, 1.0)
    x_jacobi = b / safe_diag
    x_gs = gauss_seidel_step(A, b, zero)

    return {
        "zero": normalized_residual(A, zero, b),
        "jacobi": normalized_residual(A, x_jacobi, b),
        "gauss_seidel": normalized_residual(A, x_gs, b),
    }


def gauss_seidel_step(A: sparse.csr_matrix, b: np.ndarray, x0: np.ndarray) -> np.ndarray:
    # Perform one forward Gauss–Seidel sweep.
    x = x0.copy()
    A_csr = A.tocsr()
    diag = A_csr.diagonal()
    safe_diag = np.where(np.abs(diag) > 0, diag, 1.0)
    for i in range(A_csr.shape[0]):
        row_start, row_end = A_csr.indptr[i], A_csr.indptr[i + 1]
        row_indices = A_csr.indices[row_start:row_end]
        row_data = A_csr.data[row_start:row_end]
        sum_ax = 0.0
        for idx, value in zip(row_indices, row_data):
            if idx != i:
                sum_ax += value * x[idx]
        x[i] = (b[i] - sum_ax) / safe_diag[i]
    return x


def normalized_residual(A: sparse.csr_matrix, x: np.ndarray, b: np.ndarray) -> float:
    r = A.dot(x) - b
    denom = np.linalg.norm(b)
    if denom == 0:
        return float(np.linalg.norm(r))
    return float(np.linalg.norm(r) / denom)


def run_solver(A: sparse.csr_matrix, b: np.ndarray, tol: float, *, solver, name: str, M=None) -> Dict[str, Dict]:
    timings: Dict[str, Dict] = {}
    start = time.perf_counter()
    info = {"iterations": 0}

    def callback(_):
        info["iterations"] += 1

    kwargs = {"callback": callback, "rtol": tol, "atol": 0.0}
    if M is not None:
        kwargs["M"] = M

    try:
        x, exit_code = solver(A, b, **kwargs)
        wall_ms = (time.perf_counter() - start) * 1000.0
        residual = normalized_residual(A, x, b)
        failed = exit_code != 0 or residual > tol * 10
    except Exception:
        wall_ms = (time.perf_counter() - start) * 1000.0
        residual = math.inf
        failed = True
        info["iterations"] = -1

    timings[name] = {
        "iterations": info["iterations"],
        "residual": residual,
        "wall_ms": wall_ms,
        "failed": failed,
    }
    return timings


def sha256_of(path: pathlib.Path) -> Optional[str]:
    if path is None or not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def current_git_sha() -> Optional[str]:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return None


def write_meta(path: pathlib.Path, args: argparse.Namespace, summary_path: pathlib.Path, sample_count: int) -> None:
    meta = {
        "cmdline": list(sys.argv),
        "global_seed": args.seed,
        "dataset_root": str(args.dataset_root),
        "manifest": str(args.manifest),
        "manifest_sha256": sha256_of(args.manifest),
        "output_csv": args.output_csv,
        "tol": args.tol,
        "sample_count": sample_count,
        "summary": str(summary_path),
        "git_sha": current_git_sha(),
    }
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def write_env_snapshot(path: pathlib.Path) -> None:
    try:
        output = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], stderr=subprocess.DEVNULL)
        path.write_bytes(output)
    except Exception as exc:
        path.write_text(f"# pip freeze failed: {exc}\n", encoding="utf-8")


def write_csv(rows: List[Dict], path: pathlib.Path) -> None:
    if not rows:
        raise ValueError("No rows to write.")
    field_set = set()
    for row in rows:
        field_set.update(row.keys())
    fieldnames = sorted(field_set)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def aggregate_summary(rows: List[Dict]) -> Dict:
    buckets: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for row in rows:
        domain = row.get("domain", "unknown")
        k_bin = row.get("kappa_bin", "unknown")
        for key in list(row.keys()):
            if key.endswith("_iters") and not key.endswith("_failed_iters"):
                solver_name = key.replace("_iters", "")
                iterations = row[key]
                if iterations is not None and iterations >= 0:
                    buckets[(domain, solver_name)].append(iterations)

    summary: Dict[str, Dict[str, float]] = defaultdict(dict)
    for (domain, solver_name), values in buckets.items():
        if not values:
            continue
        summary[domain][solver_name] = float(np.median(values))
    return summary


if __name__ == "__main__":
    main()
