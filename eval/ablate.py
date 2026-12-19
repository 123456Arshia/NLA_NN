"""
Grid ablation runner for the Recurrent Graph Solver.

This script sweeps over configuration combinations (e.g. GRU on/off, edge mode,
horizon) by invoking the training and evaluation entrypoints that already live in
the repository. Each run stores its artefacts under a dedicated work directory
and aggregates evaluation summaries into a single CSV for quick comparison.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import pathlib
import shlex
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ablation grid over RGS settings.")
    parser.add_argument("--dataset-root", type=pathlib.Path, required=True)
    parser.add_argument("--train-manifest", type=pathlib.Path, default=None)
    parser.add_argument("--val-manifest", type=pathlib.Path, default=None)
    parser.add_argument("--test-manifest", type=pathlib.Path, required=True)
    parser.add_argument(
        "--grid",
        type=str,
        default="gru=[0,1];edges=[dir,sym];T=[4,8]",
        help="Parameter grid spec, e.g. 'gru=[0,1];edges=[dir,sym];T=[4,8]'",
    )
    parser.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("reports/ablations_runs"))
    parser.add_argument("--report", type=pathlib.Path, default=pathlib.Path("reports/ablations.csv"))
    parser.add_argument("--schedule", type=pathlib.Path, default=None, help="Optional curriculum YAML passed to training.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--horizon", type=int, default=8, help="Unroll steps when the grid omits T.")
    parser.add_argument("--seed", type=int, default=12345, help="Seed forwarded to training/evaluation runs.")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--monotone-weight", type=float, default=0.0)
    parser.add_argument("--early-stop", type=int, default=0)
    parser.add_argument("--early-delta", type=float, default=0.0)
    parser.add_argument("--cosine", action="store_true")
    parser.add_argument("--cosine-min-lr", type=float, default=1e-5)
    parser.add_argument("--fallback-ratio", type=float, default=0.9)
    parser.add_argument("--train-extra", type=str, default="", help="Extra arguments forwarded to train/train_rgs.py.")
    parser.add_argument("--eval-extra", type=str, default="", help="Extra arguments forwarded to eval/eval_rgs.py.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip training if checkpoint already exists.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    parser.add_argument("--checkpoint-interval", type=int, default=0)
    return parser.parse_args()


def parse_grid_spec(spec: str) -> Dict[str, Sequence[str]]:
    grid: Dict[str, List[str]] = {}
    if not spec:
        return grid
    for part in spec.split(";"):
        if not part.strip():
            continue
        if "=" not in part:
            raise ValueError(f"Invalid grid component '{part}'. Expected key=[values].")
        key, raw_values = part.split("=", 1)
        key = key.strip()
        if "[" not in raw_values or "]" not in raw_values:
            raise ValueError(f"Invalid grid component '{part}'. Missing brackets.")
        inside = raw_values[raw_values.find("[") + 1 : raw_values.rfind("]")]
        tokens = [token.strip() for token in inside.split(",") if token.strip()]
        values = [normalise_token(token) for token in tokens]
        if not values:
            raise ValueError(f"No values parsed for '{key}'.")
        grid[key] = values
    return grid


def normalise_token(token: str) -> str:
    token = token.strip().strip("\"'")
    return token


def config_id(items: Dict[str, object]) -> str:
    parts = [f"{key}={value}" for key, value in sorted(items.items())]
    return "_".join(parts)


def ensure_dir(path: pathlib.Path) -> pathlib.Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_train_cmd(
    args: argparse.Namespace,
    combo: Dict[str, object],
    run_dir: pathlib.Path,
    checkpoint_path: pathlib.Path,
) -> List[str]:
    hidden_dim = int(combo.get("hidden", args.hidden_dim))
    horizon = int(combo.get("T", args.horizon))
    cmd: List[str] = [
        sys.executable,
        "-m",
        "train.train_rgs",
        "--dataset-root",
        str(args.dataset_root),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--hidden",
        str(hidden_dim),
        "--max-horizon",
        str(horizon),
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--monotone-weight",
        str(args.monotone_weight),
        "--early-stop",
        str(args.early_stop),
        "--early-delta",
        str(args.early_delta),
        "--output-dir",
        str(run_dir / "checkpoints"),
        "--save",
        str(checkpoint_path),
        "--log",
        str(run_dir / "train_logs"),
        "--checkpoint-interval",
        str(args.checkpoint_interval),
        "--seed",
        str(args.seed),
    ]
    train_manifest = args.train_manifest or (args.dataset_root / "splits" / "train.jsonl")
    val_manifest = args.val_manifest or (args.dataset_root / "splits" / "val.jsonl")
    cmd.extend(["--manifest", str(train_manifest)])
    cmd.extend(["--val", str(val_manifest)])
    if args.schedule:
        cmd.extend(["--schedule", str(args.schedule)])
    if args.cosine:
        cmd.append("--cosine")
        cmd.extend(["--cosine-min-lr", str(args.cosine_min_lr)])
    edge_mode = str(combo.get("edges", "dir"))
    if edge_mode == "sym":
        cmd.extend(["--edge-mode", "sym"])
    if not combo.get("gru", True):
        cmd.append("--no-gru")
    train_extra = shlex.split(args.train_extra) if args.train_extra else []
    cmd.extend(train_extra)
    return cmd


def build_eval_cmd(
    args: argparse.Namespace,
    combo: Dict[str, object],
    checkpoint_path: pathlib.Path,
    eval_dir: pathlib.Path,
) -> List[str]:
    horizon = int(combo.get("T", args.horizon))
    hidden_dim = int(combo.get("hidden", args.hidden_dim))
    edge_mode = str(combo.get("edges", "dir"))
    cmd: List[str] = [
        sys.executable,
        "-m",
        "eval.eval_rgs",
        "--manifest",
        str(args.test_manifest),
        "--dataset-root",
        str(args.dataset_root),
        "--checkpoint",
        str(checkpoint_path),
        "--output",
        str(eval_dir / "metrics.csv"),
        "--hidden-dim",
        str(hidden_dim),
        "--horizon",
        str(horizon),
        "--edge-mode",
        edge_mode,
        "--fallback-ratio",
        str(args.fallback_ratio),
        "--global-seed",
        str(args.seed),
    ]
    if not combo.get("gru", True):
        cmd.append("--no-gru")
    eval_extra = shlex.split(args.eval_extra) if args.eval_extra else []
    cmd.extend(eval_extra)
    return cmd


def cast_combo_values(combo: Dict[str, str]) -> Dict[str, object]:
    casted = {}
    for key, value in combo.items():
        if key in {"T", "hidden"}:
            casted[key] = int(value)
        elif key == "gru":
            casted[key] = value.lower() in {"1", "true", "yes"}
        else:
            casted[key] = value
    return casted


def run_subprocess(cmd: Sequence[str], dry_run: bool) -> float:
    print(" ".join(shlex.quote(part) for part in cmd))
    if dry_run:
        return 0.0
    start = time.perf_counter()
    subprocess.run(cmd, check=True)
    return time.perf_counter() - start


def read_summary(summary_path: pathlib.Path) -> Dict[str, Dict[str, Dict[str, float]]]:
    if not summary_path.exists():
        raise FileNotFoundError(f"Expected summary at {summary_path}")
    return json.loads(summary_path.read_text())


def aggregate_results(
    report_path: pathlib.Path,
    runs: List[Dict[str, str]],
) -> None:
    if not runs:
        print("No runs completed; nothing to aggregate.")
        return
    fieldnames = sorted({field for row in runs for field in row.keys()})
    ensure_dir(report_path.parent)
    with report_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in runs:
            writer.writerow(row)
    print(f"Wrote aggregated ablation table to {report_path}")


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


def write_meta_report(path: pathlib.Path, args: argparse.Namespace, run_count: int) -> None:
    meta = {
        "cmdline": list(sys.argv),
        "grid": args.grid,
        "run_count": run_count,
        "dataset_root": str(args.dataset_root),
        "train_manifest": str(args.train_manifest or (args.dataset_root / "splits" / "train.jsonl")),
        "val_manifest": str(args.val_manifest or (args.dataset_root / "splits" / "val.jsonl")),
        "test_manifest": str(args.test_manifest),
        "train_manifest_sha256": sha256_of(args.train_manifest or (args.dataset_root / "splits" / "train.jsonl")),
        "val_manifest_sha256": sha256_of(args.val_manifest or (args.dataset_root / "splits" / "val.jsonl")),
        "test_manifest_sha256": sha256_of(args.test_manifest),
        "manifest_sha256": sha256_of(args.test_manifest),
        "git_sha": current_git_sha(),
        "global_seed": args.seed,
    }
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def write_env_snapshot(path: pathlib.Path) -> None:
    try:
        output = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], stderr=subprocess.DEVNULL)
        path.write_bytes(output)
    except Exception as exc:
        path.write_text(f"# pip freeze failed: {exc}\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    grid = parse_grid_spec(args.grid)
    combos_raw = list(dict(zip(grid.keys(), values)) for values in itertools.product(*grid.values())) if grid else [{}]

    runs: List[Dict[str, str]] = []
    for combo in combos_raw:
        combo = cast_combo_values(combo)
        combo.setdefault("T", args.horizon)
        if combo["T"] < 1:
            raise ValueError("Ablation horizon must be positive.")
        ident = config_id(combo)
        run_dir = args.work_dir / ident
        checkpoint_path = run_dir / "best.pt"
        eval_dir = run_dir / "eval"
        if not args.dry_run:
            ensure_dir(eval_dir)
        train_cmd = build_train_cmd(args, combo, run_dir, checkpoint_path)
        eval_cmd = build_eval_cmd(args, combo, checkpoint_path, eval_dir)

        if not checkpoint_path.exists() or not args.skip_existing:
            train_time = run_subprocess(train_cmd, args.dry_run)
        else:
            train_time = 0.0
            print(f"[skip] Training skipped for {ident}; checkpoint exists.")

        eval_time = run_subprocess(eval_cmd, args.dry_run)
        if args.dry_run:
            continue
        summary_path = eval_dir / "summary.json"
        summary = read_summary(summary_path)
        for domain, bins in summary.items():
            for kappa_bin, metrics in bins.items():
                row = {
                    "config": ident,
                    "domain": domain,
                    "kappa_bin": kappa_bin,
                    "n": metrics.get("n"),
                    "n_paired_zero": metrics.get("n_paired_zero"),
                    "n_paired_jacobi": metrics.get("n_paired_jacobi"),
                    "median_delta_iters_vs_zero": metrics.get("median_delta_iters_vs_zero"),
                    "median_delta_iters_vs_jacobi": metrics.get("median_delta_iters_vs_jacobi"),
                    "median_rgs_residual": metrics.get("median_rgs_residual"),
                    "rgs_usage_rate": metrics.get("rgs_usage_rate"),
                    "train_time_s": f"{train_time:.2f}",
                    "eval_time_s": f"{eval_time:.2f}",
                }
                row.update(combo)
                runs.append(row)

    if not args.dry_run:
        aggregate_results(args.report, runs)
        ensure_dir(args.report.parent)
        write_meta_report(args.report.parent / "meta.json", args, len(runs))
        write_env_snapshot(args.report.parent / "env.txt")


if __name__ == "__main__":
    main()
