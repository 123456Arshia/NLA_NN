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
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from datasets import io_utils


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
    jacobi = jacobi_operator(A_csr, jacobi_inverse(A_csr))
    residuals = initial_residuals(A_csr, b)
    method = "cg" if spd else "gmres"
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
    for label, preconditioner in [("zero", None), ("jacobi", jacobi)]:
        key = f"{method}_{label}"
        try:
            result = solve_krylov(A_csr, b, method=method, M=preconditioner, tol=tol)
        except (ValueError, FloatingPointError) as exc:
            print(f"[baseline] {key} failed for {sample_path}: {exc}")
            row.update(
                {f"{key}_iters": -1, f"{key}_residual": math.inf, f"{key}_ms": None, f"{key}_failed": True}
            )
        else:
            row[f"{key}_iters"] = result.iterations
            row[f"{key}_residual"] = result.residual
            row[f"{key}_ms"] = result.wall_ms
            row[f"{key}_failed"] = not result.converged
    return row


def initial_residuals(A: sparse.csr_matrix, b: np.ndarray) -> Dict[str, float]:
    zero = np.zeros_like(b)
    x_jacobi = jacobi_inverse(A) * b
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


def jacobi_inverse(A: sparse.csr_matrix) -> np.ndarray:
    diagonal = A.diagonal()
    return 1.0 / np.where(diagonal != 0, diagonal, 1.0)


def jacobi_operator(A: sparse.csr_matrix, inverse: np.ndarray) -> spla.LinearOperator:
    return spla.LinearOperator(
        A.shape, matvec=lambda x: inverse * x.reshape(-1), dtype=inverse.dtype
    )


@dataclass(frozen=True)
class KrylovResult:
    solution: np.ndarray
    iterations: int
    residual: float
    wall_ms: float
    exit_code: int
    converged: bool


def solve_krylov(
    A: sparse.csr_matrix,
    b: np.ndarray,
    *,
    method: str,
    init: Optional[np.ndarray] = None,
    M: Optional[spla.LinearOperator] = None,
    tol: float = 1e-8,
    maxiter: Optional[int] = None,
    restart: int = 50,
) -> KrylovResult:
    if method not in ("cg", "gmres"):
        raise ValueError(f"Unknown Krylov method: {method}")
    residual_tolerance = tol if np.any(b) else 0.0
    if init is not None:
        initial_residual = normalized_residual(A, init, b)
        if math.isfinite(initial_residual) and initial_residual <= residual_tolerance:
            # SciPy 1.12 GMRES divides by zero when x0 already solves the system.
            return KrylovResult(init, 0, initial_residual, 0.0, 0, True)
    iterations = 0

    def callback(_):
        nonlocal iterations
        iterations += 1

    kwargs = {
        "x0": init,
        "M": M,
        "rtol": tol,
        "atol": 0.0,
        "maxiter": maxiter if maxiter is not None else A.shape[0] * 10,
        "callback": callback,
    }
    start = time.perf_counter_ns()
    if method == "cg":
        x, exit_code = spla.cg(A, b, **kwargs)
    else:
        # With this callback mode both maxiter and the callback count inner steps.
        x, exit_code = spla.gmres(
            A, b, restart=min(restart, A.shape[0]), callback_type="legacy", **kwargs
        )
    wall_ms = (time.perf_counter_ns() - start) / 1e6
    residual = normalized_residual(A, x, b)
    return KrylovResult(
        solution=x,
        iterations=iterations,
        residual=residual,
        wall_ms=wall_ms,
        exit_code=int(exit_code),
        converged=exit_code == 0 and math.isfinite(residual) and residual <= residual_tolerance,
    )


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
        for key in list(row.keys()):
            if key.endswith("_iters"):
                solver_name = key.removesuffix("_iters")
                iterations = row[key]
                if iterations is not None and iterations >= 0 and not row.get(f"{solver_name}_failed"):
                    buckets[(domain, solver_name)].append(iterations)

    summary: Dict[str, Dict[str, float]] = defaultdict(dict)
    for (domain, solver_name), values in buckets.items():
        if not values:
            continue
        summary[domain][solver_name] = float(np.median(values))
    return summary


if __name__ == "__main__":
    main()
