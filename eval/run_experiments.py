"""Benchmark generalisation, conditioning sensitivity and total solve time."""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import median
from typing import Iterator

import numpy as np
import scipy
import torch

from bench_solvers import current_git_sha, sha256_of, write_csv
from eval.benchmark_timing import RGSWarmStart, measure_case
from eval.experiment_cases import (
    DEFAULT_SUITESPARSE,
    ExperimentCase,
    conditioning_cases,
    suitesparse_case,
    synthetic_cases,
)


THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/rgs/best.pt"))
    parser.add_argument("--horizon", type=int, help="Recurrent steps to use. Defaults to the checkpoint capacity.")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/experiments"))
    parser.add_argument("--suite", choices=["all", "synthetic", "conditioning", "suitesparse"], default="all")
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/suitesparse"))
    parser.add_argument("--suitesparse", action="append", metavar="GROUP/MATRIX",
                        help="Override the default SuiteSparse selection. Repeat for more matrices.")
    parser.add_argument("--offline", action="store_true", help="Read SuiteSparse matrices from the local cache only.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rhs-count", type=int, default=3, help="Random manufactured solutions per matrix.")
    parser.add_argument("--repeats", type=int, default=5, help="Timed repeats per method and right-hand side.")
    parser.add_argument("--warmups", type=int, default=1, help="Untimed repeats per method and right-hand side.")
    parser.add_argument("--threads", type=int, default=1, help="Number of PyTorch CPU threads.")
    parser.add_argument("--tol", type=float, default=1e-8, help="Target relative residual.")
    parser.add_argument("--maxiter", type=int, default=1500, help="Krylov iteration budget per solve.")
    parser.add_argument("--restart", type=int, default=50, help="GMRES restart length.")
    args = parser.parse_args()
    for name in ("rhs_count", "repeats", "threads", "maxiter", "restart"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.warmups < 0 or args.seed < 0:
        parser.error("--warmups and --seed must be nonnegative")
    if not 0 < args.tol < 1:
        parser.error("--tol must be between zero and one")
    return args


def load_cases(args: argparse.Namespace) -> Iterator[ExperimentCase]:
    if args.suite in {"all", "synthetic"}:
        yield from synthetic_cases()
    if args.suite in {"all", "conditioning"}:
        yield from conditioning_cases(seed=args.seed)
    if args.suite in {"all", "suitesparse"}:
        matrix_ids = dict.fromkeys(args.suitesparse or DEFAULT_SUITESPARSE)
        for matrix_id in matrix_ids:
            yield suitesparse_case(matrix_id, args.cache_dir, offline=args.offline)


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def finite_median(values) -> float | None:
    finite = [value for value in values if value is not None and math.isfinite(value)]
    return float(median(finite)) if finite else None


def summarize(rows: list[dict]) -> dict:
    # Collapse timing repeats before comparing methods across distinct right-hand sides.
    by_problem = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_problem[(row["case"], row["rhs_index"])][row["method"]].append(row)

    by_method = defaultdict(list)
    for methods in by_problem.values():
        for method, runs in methods.items():
            by_method[method].append(runs)

    method_summary = {}
    for method, systems in by_method.items():
        successful = [runs for runs in systems if all(run["converged"] for run in runs)]
        method_summary[method] = {
            "systems_converged": len(successful),
            "systems_with_rgs_accepted": sum(any(run["used_rgs"] for run in runs) for runs in systems),
            "median_iterations_converged": finite_median(
                median(run["iterations"] for run in runs) for runs in successful
            ),
            "median_total_ms_converged": finite_median(
                median(run["total_ms"] for run in runs) for runs in successful
            ),
            "median_total_ms_all": finite_median(
                median(run["total_ms"] for run in runs) for runs in systems
            ),
            "median_graph_ms_all": finite_median(
                finite_median(run["graph_ms"] for run in runs) for runs in systems
            ),
            "median_inference_ms_all": finite_median(
                finite_median(run["inference_ms"] for run in runs) for runs in systems
            ),
            "median_final_residual_converged": finite_median(
                median(run["residual"] for run in runs) for runs in successful
            ),
            "median_forward_error_converged": finite_median(
                median(run["relative_forward_error"] for run in runs) for runs in successful
            ),
            "median_proposal_residual": finite_median(
                finite_median(run["proposal_residual"] for run in runs) for runs in systems
            ),
        }

    comparisons = {}
    for baseline in ("jacobi_preconditioned", "jacobi_warm"):
        ratios = []
        iteration_deltas = []
        for methods in by_problem.values():
            control, learned = methods[baseline], methods["rgs_guarded"]
            if all(run["converged"] for run in control + learned):
                ratios.append(
                    median(run["total_ms"] for run in learned)
                    / median(run["total_ms"] for run in control)
                )
                iteration_deltas.append(
                    median(run["iterations"] for run in learned)
                    - median(run["iterations"] for run in control)
                )
        comparisons[baseline] = {
            "jointly_converged_systems": len(ratios),
            "median_total_time_ratio_rgs_over_baseline": finite_median(ratios),
            "systems_with_lower_total_time": sum(ratio < 1 for ratio in ratios),
            "median_iteration_delta_rgs_minus_baseline": finite_median(iteration_deltas),
            "systems_with_fewer_iterations": sum(delta < 0 for delta in iteration_deltas),
        }

    return {"systems": len(by_problem), "methods": method_summary, "paired_rgs_comparisons": comparisons}


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    warm_start = RGSWarmStart.from_checkpoint(args.checkpoint, horizon=args.horizon, device="cpu")
    rows = []
    case_summaries = {}
    for case in load_cases(args):
        case_info = {
            "case": case.name,
            "family": case.family,
            "n": case.A.shape[0],
            "nnz": case.A.nnz,
            "spd": case.spd,
            "condition_number": case.condition_number,
            "condition_target": case.condition_target,
        }
        case_rows = []
        for rhs_index in range(args.rhs_count):
            # Reuse the same x_true across conditioning levels to pair the solves.
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, rhs_index]))
            x_true = rng.standard_normal(case.A.shape[0])
            b = case.A @ x_true
            runs = measure_case(
                case.A, b, spd=case.spd, warm_start=warm_start, x_true=x_true,
                repeats=args.repeats, warmups=args.warmups, tol=args.tol,
                maxiter=args.maxiter, restart=args.restart,
            )
            case_rows.extend({**case_info, "rhs_index": rhs_index, **asdict(run)} for run in runs)
        rows.extend(case_rows)
        case_summaries[case.name] = {**case_info, "provenance": case.provenance, **summarize(case_rows)}
        print(f"Finished {case.name} ({args.rhs_count} right-hand sides).", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.output_dir / "timings.csv")
    write_json(args.output_dir / "summary.json", {"overall": summarize(rows), "cases": case_summaries})
    write_json(args.output_dir / "meta.json", {
        "command": ["python", "-m", "eval.run_experiments", *sys.argv[1:]],
        "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "checkpoint_sha256": sha256_of(args.checkpoint),
        "rgs_horizon": warm_start.model.horizon,
        "rgs_edge_mode": warm_start.edge_mode,
        "git_sha": current_git_sha(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "device": "cpu",
        "thread_environment": {key: os.environ.get(key) for key in THREAD_ENV},
    })
    print(f"Wrote {len(rows)} measurements to {args.output_dir}.")


if __name__ == "__main__":
    main()
