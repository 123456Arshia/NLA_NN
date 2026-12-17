"""
Side-by-side evaluation of plain vs refined RGS initialisation.

Plain: single deterministic forward (no line search, no jitter), gate at --fallback-ratio-plain.
Refined: best-of-K proposals (+ optional alpha jitter) + one-step line-search,
         gate at --fallback-ratio-refined.

Outputs per-sample CSV and a summary JSON aggregating medians/usage rates by domain and kappa-bin.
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
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy import sparse
from scipy.io import mmread

from data.graph_loader import GraphBatch, csr_to_graph
from eval.eval_rgs import run_solver
from models import RecurrentGraphSolver


def main() -> None:
    args = parse_args()
    set_seed(args.global_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = read_manifest(args.manifest)

    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    sd = state["model"] if isinstance(state, dict) and "model" in state else state
    if args.horizon is None:
        args.horizon = int(sd["alpha"].numel())
    hidden_dim_inf = int(sd.get("head.0.weight").shape[1]) if "head.0.weight" in sd else args.hidden_dim
    msg_in = int(sd.get("msg_mlp.0.weight").shape[1]) if "msg_mlp.0.weight" in sd else (hidden_dim_inf + 2 + 3 + 3)
    node_dim_inf = msg_in - (hidden_dim_inf + 2 + 3)
    model = RecurrentGraphSolver(
        node_dim=node_dim_inf,
        edge_dim=3,
        hidden_dim=hidden_dim_inf,
        horizon=args.horizon,
        use_gru=not args.no_gru,
    ).to(device).double()
    model.load_state_dict(sd)
    model.eval()

    rows: List[Dict] = []
    for record in records:
        sample_dir = args.dataset_root / record["path"]
        meta = json.loads((sample_dir / "meta.json").read_text())
        A = mmread(sample_dir / "A.mtx").tocsr()
        b = np.load(sample_dir / "b.npy")
        if b.ndim > 1:
            b = b[:, 0]
        b = b.astype(np.float64)

        graph = csr_to_graph(A, b)
        graph = move_graph_to_device(graph, device)
        graph = apply_edge_mode(graph, args.edge_mode)
        graph = adapt_node_features(graph, node_dim_inf)
        b_t = graph.b
        rhs_scale = graph.scaling["b_norm"].item()

        # Plain proposal
        model.eval()
        with torch.no_grad():
            x_plain = model(graph, A, b_t).cpu().numpy() * rhs_scale
        res_plain = normalized_residual(A, x_plain, b)

        # Refined proposal: best-of-K with optional alpha jitter + one-step line search
        x_candidates: List[np.ndarray] = []
        rnorms: List[float] = []
        K = max(1, int(args.proposals))
        for _ in range(K):
            if args.enable_dropout:
                model.train()
            else:
                model.eval()
            with torch.no_grad():
                alpha_scale = None
                if args.alpha_jitter > 0:
                    jitter = (1.0 + (2.0 * np.random.rand(model.horizon) - 1.0) * float(args.alpha_jitter))
                    alpha_scale = torch.from_numpy(jitter).to(b_t).double()
                x_tmp = model(graph, A, b_t, alpha_scale=alpha_scale)
            x_proposal = x_tmp.cpu().numpy() * rhs_scale
            rn = normalized_residual(A, x_proposal, b)
            x_candidates.append(x_proposal)
            rnorms.append(rn)
        best_idx = int(np.argmin(rnorms))
        x_ref = x_candidates[best_idx]

        # One-step line search
        if args.refine_line_search:
            if meta.get("spd", False):
                x_ref = sd_refine_spd_numpy(x_ref, A, b)
            else:
                x_ref = line_search_once_numpy(x_ref, A, b)
        res_ref = normalized_residual(A, x_ref, b)

        # Baselines
        jacobi_init = jacobi_initial_guess(A, b)
        res_jac = normalized_residual(A, jacobi_init, b)
        res_zero = normalized_residual(A, np.zeros_like(b), b)

        # Gate each variant independently
        use_plain = res_plain <= args.fallback_ratio_plain * res_jac
        init_plain = x_plain if use_plain else jacobi_init
        use_ref = res_ref <= args.fallback_ratio_refined * res_jac
        init_ref = x_ref if use_ref else jacobi_init

        method = "cg" if meta.get("spd", False) else "gmres"
        base_zero = run_solver(A, b, method=method, init=None, precondition=False)
        base_jacobi = run_solver(A, b, method=method, init=jacobi_init, precondition=True)
        eval_plain = run_solver(A, b, method=method, init=init_plain, precondition=True)
        eval_ref = run_solver(A, b, method=method, init=init_ref, precondition=True)

        rows.append(
            {
                "path": record["path"],
                "domain": record.get("domain"),
                "kappa_bin": record.get("kappa_bin") or meta.get("kappa_bin") or kappa_bin(meta.get("kappa_est")),
                "method": method,
                # residuals
                "residual_zero": res_zero,
                "residual_jacobi": res_jac,
                "residual_plain": res_plain,
                "residual_refined": res_ref,
                # usage decisions
                "used_plain": use_plain,
                "used_refined": use_ref,
                # iterations/time
                "iters_zero": base_zero.iterations,
                "iters_jacobi": base_jacobi.iterations,
                "iters_plain": eval_plain.iterations,
                "iters_refined": eval_ref.iterations,
                "delta_iters_plain_vs_jacobi": base_jacobi.iterations - eval_plain.iterations,
                "delta_iters_refined_vs_jacobi": base_jacobi.iterations - eval_ref.iterations,
                "delta_iters_refined_vs_plain": eval_plain.iterations - eval_ref.iterations,
                "ms_zero": base_zero.wall_ms,
                "ms_jacobi": base_jacobi.wall_ms,
                "ms_plain": eval_plain.wall_ms,
                "ms_refined": eval_ref.wall_ms,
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
    p = argparse.ArgumentParser(description="Compare plain vs refined RGS initialisation in one pass")
    p.add_argument("--manifest", type=pathlib.Path, required=True)
    p.add_argument("--dataset-root", type=pathlib.Path, required=True)
    p.add_argument("--checkpoint", type=pathlib.Path, required=True)
    p.add_argument("--output", type=pathlib.Path, required=True)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--horizon", type=int, help="Unroll steps (defaults to the checkpoint horizon)")
    p.add_argument("--no-gru", action="store_true")
    p.add_argument("--edge-mode", choices=["dir", "sym"], default="dir")
    # refined controls
    p.add_argument("--proposals", type=int, default=2)
    p.add_argument("--alpha-jitter", type=float, default=0.1)
    p.add_argument("--enable-dropout", action="store_true")
    p.add_argument("--refine-line-search", action="store_true", default=True)
    # gates
    p.add_argument("--fallback-ratio-plain", type=float, default=0.90)
    p.add_argument("--fallback-ratio-refined", type=float, default=0.85)
    p.add_argument("--global-seed", type=int, default=0)
    return p.parse_args()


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
    pad = torch.zeros(cur.size(0), target_dim - c, dtype=cur.dtype, device=cur.device)
    graph.node_feat = torch.cat([cur, pad], dim=1)
    return graph


def jacobi_initial_guess(A: sparse.csr_matrix, b: np.ndarray) -> np.ndarray:
    diag = A.diagonal()
    safe_diag = np.where(np.abs(diag) > 0, diag, 1.0)
    return b / safe_diag


def normalized_residual(A: sparse.csr_matrix, x: np.ndarray, b: np.ndarray) -> float:
    r = A.dot(x) - b
    denom = np.linalg.norm(b)
    return float(np.linalg.norm(r) / denom if denom > 0 else np.linalg.norm(r))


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
    # Aggregate medians and usage rates by domain and κ-bin
    buckets: Dict[Tuple[str, str], Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    usage_plain: Dict[Tuple[str, str], List[bool]] = defaultdict(list)
    usage_ref: Dict[Tuple[str, str], List[bool]] = defaultdict(list)
    for row in rows:
        key = (row.get("domain", "unknown"), row.get("kappa_bin", "unknown"))
        buckets[key]["delta_plain"].append(row["delta_iters_plain_vs_jacobi"])
        buckets[key]["delta_ref"].append(row["delta_iters_refined_vs_jacobi"])
        buckets[key]["delta_ref_vs_plain"].append(row["delta_iters_refined_vs_plain"])
        usage_plain[key].append(bool(row.get("used_plain", False)))
        usage_ref[key].append(bool(row.get("used_refined", False)))

    summary = {}
    for (domain, kbin), metrics in buckets.items():
        up = usage_plain[(domain, kbin)]
        ur = usage_ref[(domain, kbin)]
        summary.setdefault(domain, {})[kbin] = {
            "median_delta_iters_plain_vs_jacobi": float(np.median(metrics["delta_plain"])) if metrics["delta_plain"] else float("nan"),
            "median_delta_iters_refined_vs_jacobi": float(np.median(metrics["delta_ref"])) if metrics["delta_ref"] else float("nan"),
            "median_delta_iters_refined_vs_plain": float(np.median(metrics["delta_ref_vs_plain"])) if metrics["delta_ref_vs_plain"] else float("nan"),
            "usage_rate_plain": float(sum(up) / len(up)) if up else float("nan"),
            "usage_rate_refined": float(sum(ur) / len(ur)) if ur else float("nan"),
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
        "horizon": args.horizon,
        "hidden_dim": args.hidden_dim,
        "edge_mode": args.edge_mode,
        "fallback_ratio_plain": args.fallback_ratio_plain,
        "fallback_ratio_refined": args.fallback_ratio_refined,
        "proposals": args.proposals,
        "alpha_jitter": args.alpha_jitter,
        "refine_line_search": bool(args.refine_line_search),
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


def line_search_once_numpy(x: np.ndarray, A: sparse.csr_matrix, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    r = b - A.dot(x)
    d = r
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
