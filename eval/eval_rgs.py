"""Evaluate RGS checkpoints and report iteration savings vs CG/GMRES baselines."""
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
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy import sparse

from bench_solvers import KrylovResult, jacobi_inverse, jacobi_operator, solve_krylov
from data.graph_loader import LEGACY, GraphBatch, decode_solution, encode_system
from datasets.io_utils import load_matrix
from models import RecurrentGraphSolver


def load_local_model(args: argparse.Namespace, device: torch.device) -> Tuple[RecurrentGraphSolver, int]:
    """Load the full checkpoint and record the actual evaluation dimensions on args."""
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    sd = state["model"] if isinstance(state, dict) and "model" in state else state
    stored_horizon = int(sd["alpha"].numel())
    # Newer checkpoints record how many of the stored steps were trained.
    checkpoint_horizon = int(state.get("trained_horizon", stored_horizon))
    if args.horizon is None:
        args.horizon = checkpoint_horizon
    if not 1 <= args.horizon <= checkpoint_horizon:
        raise ValueError(f"horizon must be between 1 and {checkpoint_horizon} for this checkpoint")
    # Infer hidden_dim and node_dim from checkpoint for backward compatibility
    hidden_dim_inf = int(sd.get("head.0.weight").shape[1]) if "head.0.weight" in sd else args.hidden_dim
    msg_in = int(sd.get("msg_mlp.0.weight").shape[1]) if "msg_mlp.0.weight" in sd else (hidden_dim_inf + 2 + 3 + 3)
    node_dim_inf = msg_in - (hidden_dim_inf + 2 + 3)
    model = RecurrentGraphSolver(
        node_dim=node_dim_inf,
        edge_dim=3,
        hidden_dim=hidden_dim_inf,
        horizon=stored_horizon,
        use_gru=not args.no_gru,
    ).to(device).double()
    model.load_state_dict(sd)
    # Keep all learned step sizes for strict loading, unroll only the requested prefix.
    model.horizon = args.horizon
    model.eval()
    args.hidden_dim = hidden_dim_inf
    args.encoding = state.get("encoding", LEGACY)
    return model, node_dim_inf


def main() -> None:
    args = parse_args()
    set_seed(args.global_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = read_manifest(args.manifest)
    model, node_dim_inf = load_local_model(args, device)

    rows: List[Dict] = []
    for record in records:
        sample_dir = args.dataset_root / record["path"]
        meta = json.loads((sample_dir / "meta.json").read_text())
        A = load_matrix(sample_dir)
        b = np.load(sample_dir / "b.npy")
        if b.ndim > 1:
            b = b[:, 0]
        b = b.astype(np.float64)

        graph, operator = encode_system(A, b, args.encoding)
        graph = move_graph_to_device(graph, device)
        graph = apply_edge_mode(graph, args.edge_mode)
        graph = adapt_node_features(graph, target_dim=node_dim_inf)
        b_t = graph.b

        # Generate K proposals and keep the best by residual
        x_candidates: List[np.ndarray] = []
        rnorms: List[float] = []
        K = max(1, int(args.proposals))
        for _ in range(K):
            if args.enable_dropout:
                model.train()
            else:
                model.eval()
            with torch.no_grad():
                # Optional alpha jitter to diversify proposals without retraining
                alpha_scale = None
                if args.alpha_jitter > 0:
                    jitter = 1.0 + (2.0 * np.random.rand(model.alpha.numel()) - 1.0) * args.alpha_jitter
                    alpha_scale = torch.from_numpy(jitter).to(b_t).double()
                x_tmp = model(graph, operator, b_t, alpha_scale=alpha_scale)
            x_proposal = decode_solution(graph, x_tmp).cpu().numpy()
            rn = normalized_residual(A, x_proposal, b)
            x_candidates.append(x_proposal)
            rnorms.append(rn)
        best_idx = int(np.argmin(rnorms))
        x_hat = x_candidates[best_idx]
        rgs_residual = rnorms[best_idx]

        # Optional one-step line-search refinement
        if args.refine_line_search:
            if meta.get("spd", False):
                x_hat = sd_refine_spd_numpy(x_hat, A, b)
            else:
                x_hat = line_search_once_numpy(x_hat, A, b)
            rgs_residual = normalized_residual(A, x_hat, b)

        jacobi_init = jacobi_initial_guess(A, b)
        jacobi_residual = normalized_residual(A, jacobi_init, b)
        zero_residual = normalized_residual(A, np.zeros_like(b), b)
        gs_init = gauss_seidel_step(A, b, np.zeros_like(b))
        gs_residual = normalized_residual(A, gs_init, b)

        threshold = args.fallback_ratio * jacobi_residual
        use_rgs = rgs_residual <= threshold
        init_vec = x_hat if use_rgs else jacobi_init
        init_label = "rgs" if use_rgs else "jacobi"

        method = "cg" if meta.get("spd", False) else "gmres"

        base_zero = run_solver(A, b, method=method, init=None, precondition=False)
        base_jacobi = run_solver(A, b, method=method, init=jacobi_init, precondition=True)
        eval_rgs = run_solver(A, b, method=method, init=init_vec, precondition=True)
        paired_zero = base_zero.converged and eval_rgs.converged
        paired_jacobi = base_jacobi.converged and eval_rgs.converged

        rows.append(
            {
                "path": record["path"],
                "domain": record.get("domain"),
                "kappa_bin": record.get("kappa_bin") or meta.get("kappa_bin") or kappa_bin(meta.get("kappa_est")),
                "method": method,
                "init_used": init_label,
                "residual_zero": zero_residual,
                "residual_jacobi": jacobi_residual,
                "residual_gauss_seidel": gs_residual,
                "residual_rgs": rgs_residual,
                "iters_zero": base_zero.iterations,
                "iters_jacobi": base_jacobi.iterations,
                "iters_rgs": eval_rgs.iterations,
                "delta_iters_vs_zero": base_zero.iterations - eval_rgs.iterations if paired_zero else None,
                "delta_iters_vs_jacobi": base_jacobi.iterations - eval_rgs.iterations if paired_jacobi else None,
                "ms_zero": base_zero.wall_ms,
                "ms_jacobi": base_jacobi.wall_ms,
                "ms_rgs": eval_rgs.wall_ms,
                "delta_ms_vs_zero": base_zero.wall_ms - eval_rgs.wall_ms if paired_zero else None,
                "delta_ms_vs_jacobi": base_jacobi.wall_ms - eval_rgs.wall_ms if paired_jacobi else None,
                "final_res_zero": base_zero.residual,
                "final_res_jacobi": base_jacobi.residual,
                "final_res_rgs": eval_rgs.residual,
                "converged_zero": base_zero.converged,
                "converged_jacobi": base_jacobi.converged,
                "converged_rgs": eval_rgs.converged,
                "fallback_threshold": threshold,
                "used_rgs": use_rgs,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.output)
    summary = aggregate(rows)
    summary_path = args.output.parent / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    write_meta(args.output.parent / "meta.json", args, summary_path)
    write_env_snapshot(args.output.parent / "env.txt")
    print(f"Wrote {len(rows)} rows to {args.output} and summary to {summary_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RGS initialisations vs CG/GMRES")
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--dataset-root", type=pathlib.Path, required=True)
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True, help="CSV file for per-sample metrics")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--horizon", type=int, help="Unroll steps (defaults to the checkpoint horizon)")
    parser.add_argument("--no-gru", action="store_true", help="Disable GRU updates (match training ablations)")
    parser.add_argument("--edge-mode", choices=["dir", "sym"], default="dir", help="Edge feature mode used at train time")
    parser.add_argument(
        "--fallback-ratio",
        type=float,
        default=0.85,
        help="Require RGS residual <= ratio * Jacobi residual to accept RGS initialisation",
    )
    parser.add_argument("--refine-line-search", action=argparse.BooleanOptionalAction, default=True,
                        help="Apply one refinement step before testing the fallback rule (default: enabled)")
    parser.add_argument("--proposals", type=int, default=1, help="Number of proposals (best-of-K)")
    parser.add_argument("--enable-dropout", action="store_true", help="Enable dropout during proposals to diversify")
    parser.add_argument("--alpha-jitter", type=float, default=0.0, help="Scale step sizes per-step by Uniform(1±jitter) for K proposals")
    parser.add_argument("--global-seed", type=int, default=0, help="Seed for deterministic evaluation bookkeeping")
    return parser.parse_args()


def read_manifest(path: pathlib.Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def move_graph_to_device(graph: GraphBatch, device: torch.device) -> GraphBatch:
    graph.node_feat = graph.node_feat.to(device)
    graph.edge_index = graph.edge_index.to(device)
    graph.edge_attr = graph.edge_attr.to(device)
    graph.diag = graph.diag.to(device)
    graph.b = graph.b.to(device)
    for key, value in graph.scaling.items():
        graph.scaling[key] = value.to(device)
    return graph


def apply_edge_mode(graph: GraphBatch, mode: str) -> GraphBatch:
    if mode == "sym":
        attr = graph.edge_attr
        if attr.size(1) >= 1:
            first = torch.abs(attr[:, :1])
            rest = torch.zeros_like(attr[:, 1:])
            graph.edge_attr = torch.cat([first, rest], dim=1)
    return graph


def adapt_node_features(graph: GraphBatch, target_dim: int) -> GraphBatch:
    cur = graph.node_feat
    c = cur.size(1)
    if c == target_dim:
        return graph
    if c > target_dim:
        graph.node_feat = cur[:, :target_dim]
        return graph
    # pad with zeros if fewer features (unlikely)
    pad = torch.zeros(cur.size(0), target_dim - c, dtype=cur.dtype, device=cur.device)
    graph.node_feat = torch.cat([cur, pad], dim=1)
    return graph


def line_search_once_numpy(x: np.ndarray, A: sparse.csr_matrix, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    r = b - A.dot(x)
    d = r  # minimal-residual direction
    Ad = A.dot(d)
    num = float(Ad @ r)
    den = float(Ad @ Ad)
    if den > eps:
        x = x + (num / den) * d
    return x


def sd_refine_spd_numpy(x: np.ndarray, A: sparse.csr_matrix, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    r = b - A.dot(x)
    Ar = A.dot(r)
    num = float(r @ r)
    den = float(r @ Ar)
    if den > eps and den > 0:
        x = x + (num / den) * r
    return x


def jacobi_initial_guess(A: sparse.csr_matrix, b: np.ndarray) -> np.ndarray:
    diag = A.diagonal()
    safe_diag = np.where(np.abs(diag) > 0, diag, 1.0)
    return b / safe_diag


def gauss_seidel_step(A: sparse.csr_matrix, b: np.ndarray, x0: np.ndarray) -> np.ndarray:
    x = x0.copy()
    A = A.tocsr()
    diag = A.diagonal()
    safe_diag = np.where(np.abs(diag) > 0, diag, 1.0)
    for i in range(A.shape[0]):
        row_start, row_end = A.indptr[i], A.indptr[i + 1]
        row_indices = A.indices[row_start:row_end]
        row_data = A.data[row_start:row_end]
        sum_ax = 0.0
        for idx, value in zip(row_indices, row_data):
            if idx != i:
                sum_ax += value * x[idx]
        x[i] = (b[i] - sum_ax) / safe_diag[i]
    return x


def normalized_residual(A: sparse.csr_matrix, x: np.ndarray, b: np.ndarray) -> float:
    r = A.dot(x) - b
    denom = np.linalg.norm(b)
    return float(np.linalg.norm(r) / denom if denom > 0 else np.linalg.norm(r))


def run_solver(
    A: sparse.csr_matrix,
    b: np.ndarray,
    *,
    method: str,
    init: Optional[np.ndarray] = None,
    precondition: bool = False,
) -> KrylovResult:
    M = jacobi_operator(A, jacobi_inverse(A)) if precondition else None
    restart = min(50, max(10, A.shape[0] // 4))
    return solve_krylov(A, b, method=method, init=init, M=M, restart=restart)


def write_csv(rows: List[Dict], path: pathlib.Path) -> None:
    if not rows:
        raise ValueError("No evaluation rows to write.")
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def aggregate(rows: List[Dict]) -> Dict:
    buckets: Dict[Tuple[str, str], Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    usage: Dict[Tuple[str, str], List[bool]] = defaultdict(list)
    for row in rows:
        key = (row.get("domain", "unknown"), row.get("kappa_bin", "unknown"))
        for field in ("delta_iters_vs_zero", "delta_iters_vs_jacobi"):
            if row[field] is not None:
                buckets[key][field].append(row[field])
        buckets[key]["residual_rgs"].append(row["residual_rgs"])
        usage[key].append(bool(row.get("used_rgs", False)))

    summary = {}
    for (domain, kbin), metrics in buckets.items():
        used = usage[(domain, kbin)]
        zero = metrics["delta_iters_vs_zero"]
        jacobi = metrics["delta_iters_vs_jacobi"]
        summary.setdefault(domain, {})[kbin] = {
            "n": len(used),
            "n_paired_zero": len(zero),
            "n_paired_jacobi": len(jacobi),
            "median_delta_iters_vs_zero": float(np.median(zero)) if zero else None,
            "median_delta_iters_vs_jacobi": float(np.median(jacobi)) if jacobi else None,
            "median_rgs_residual": float(np.median(metrics["residual_rgs"])),
            "rgs_usage_rate": float(sum(used) / len(used)) if used else float("nan"),
        }
    return summary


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


def write_meta(path: pathlib.Path, args: argparse.Namespace, summary_path: pathlib.Path) -> None:
    meta = {
        "cmdline": list(sys.argv),
        "global_seed": args.global_seed,
        "dataset_root": str(args.dataset_root),
        "manifest": str(args.manifest),
        "manifest_sha256": sha256_of(args.manifest),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_of(args.checkpoint),
        "horizon": args.horizon,
        "hidden_dim": args.hidden_dim,
        "edge_mode": args.edge_mode,
        "encoding": args.encoding,
        "fallback_ratio": args.fallback_ratio,
        "refine_line_search": args.refine_line_search,
        "proposals": args.proposals,
        "alpha_jitter": args.alpha_jitter,
        "git_sha": current_git_sha(),
        "summary": str(summary_path),
    }
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def write_env_snapshot(path: pathlib.Path) -> None:
    try:
        output = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], stderr=subprocess.DEVNULL)
        path.write_bytes(output)
    except Exception as exc:
        path.write_text(f"# pip freeze failed: {exc}\n", encoding="utf-8")


def kappa_bin(kappa: Optional[float]) -> str:
    if kappa is None or not isinstance(kappa, (int, float)) or not math.isfinite(kappa) or kappa <= 0:
        return "unknown"
    edges = [1e2, 1e3, 1e4]
    for edge in edges:
        if kappa <= edge:
            digits = int(math.log10(edge))
            return f"<=1e{digits}"
    return ">1e4"


if __name__ == "__main__":
    main()
