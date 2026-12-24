"""Training loop for the Recurrent Graph Solver (RGS)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from scipy import sparse

from data.graph_loader import ENCODINGS, EQUILIBRATED, GraphBatch, collate_graphs, encode_system, sparse_matvec
from datasets.io_utils import load_matrix
from datasets.split_manifest import check_disjoint, load_manifest
from models import RecurrentGraphSolver


@dataclass
class SampleRecord:
    path: pathlib.Path
    domain: str
    kappa_bin: str
    spd: bool
    column: int = 0  # Which right-hand side to use when the sample stores several.


class GraphDataset(Dataset):
    def __init__(self, root: pathlib.Path, manifest_path: pathlib.Path, encoding: str = EQUILIBRATED) -> None:
        self.root = root
        self.encoding = encoding
        self.records: List[SampleRecord] = []
        with manifest_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                record = json.loads(line)
                sample_dir = root / record["path"]
                # Datasets from datasets.build_dataset list their loads. Each one is a training example.
                for column in range(len(record.get("loads") or [None])):
                    self.records.append(
                        SampleRecord(
                            sample_dir,
                            record.get("domain", "unknown"),
                            record.get("kappa_bin", "unknown"),
                            record.get("spd", True),
                            column,
                        )
                    )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        record = self.records[idx]
        A = load_matrix(record.path)
        b = np.load(record.path / "b.npy", mmap_mode="r")
        b = np.array(b[:, record.column] if b.ndim > 1 else b)
        graph, operator = encode_system(A, b, self.encoding)
        return graph, operator, torch.from_numpy(b).double(), record.domain, record.kappa_bin, record.spd

    def indices_for_stage(self, stage: "CurriculumStage") -> List[int]:
        indices: List[int] = []
        for idx, record in enumerate(self.records):
            if not record_matches_stage(record, stage):
                continue
            indices.append(idx)
        return indices


def collate(batch):
    graphs, As, _, domains, kappa_bins, spd_flags = zip(*batch)
    batched_graph = collate_graphs(graphs)
    block_A = sparse.block_diag(As, format="csr")
    node_counts = [g.node_feat.size(0) for g in graphs]
    return batched_graph, block_A, node_counts, domains, kappa_bins, spd_flags


def compute_loss(
    residuals: Sequence[torch.Tensor],
    weights: torch.Tensor,
    node_counts: Sequence[int],
    b_vec: torch.Tensor,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Weighted squared relative residuals, averaged over the systems in a batch.

    ``residuals`` and ``b_vec`` must describe the same system. The first version
    divided residuals of the normalised system by the norm of the original b,
    which weighted every sample by 1 / ||b||^2.
    """
    rhs_segments = torch.split(b_vec, list(node_counts))
    step_segments = [torch.split(r, list(node_counts)) for r in residuals]
    ratios: List[torch.Tensor] = []
    for idx, rhs in enumerate(rhs_segments):
        denom = torch.linalg.norm(rhs)
        denom = torch.where(denom > 0, denom, torch.ones_like(denom))
        ratios.append(torch.stack([torch.linalg.norm(step[idx]) for step in step_segments]) / denom)
    loss = torch.stack([(weights * ratio**2).sum() for ratio in ratios]).mean()
    return loss, ratios


def residual_ratio_loss(
    x: torch.Tensor,
    residuals: Sequence[torch.Tensor],
    block_A: sparse.csr_matrix,
    node_counts: Sequence[int],
    b_vec: torch.Tensor,
    spd_flags: Sequence[bool],
    eps: float = 1e-20,
) -> torch.Tensor:
    # Use final residual only
    r_final = residuals[-1]
    # Compute A r once for the whole block to reuse per segment
    Ar_full = sparse_matvec(block_A, r_final)
    loss = torch.zeros((), dtype=r_final.dtype, device=r_final.device)
    start = 0
    for idx, seg in enumerate(node_counts):
        end = start + seg
        r_seg = r_final[start:end]
        Ar_seg = Ar_full[start:end]
        # Baseline from Jacobi warmstart
        diag = torch.from_numpy(block_A[start:end, start:end].diagonal()).to(r_final.device, dtype=r_final.dtype)
        safe_diag = torch.where(torch.abs(diag) > 0, diag, torch.ones_like(diag))
        x_jac = b_vec[start:end] / safe_diag
        r_jac = (sparse_matvec(block_A[start:end, start:end], x_jac) - b_vec[start:end])
        base = torch.clamp((r_jac @ r_jac), min=eps)

        # Loss on final residual
        num = (r_seg @ r_seg)
        loss1 = 0.5 * torch.log(torch.clamp(num / base, min=eps))
        seg_loss = loss1

        # Optional 1-step PSD unroll for SPD segments: r1 = r - alpha * A r
        if bool(spd_flags[idx]):
            den = torch.clamp((r_seg @ Ar_seg), min=eps)
            alpha = torch.clamp(num / den, min=0.0)
            r1 = r_seg - alpha * Ar_seg
            num1 = (r1 @ r1)
            loss2 = 0.5 * torch.log(torch.clamp(num1 / base, min=eps))
            seg_loss = seg_loss + loss2

        loss = loss + seg_loss
        start = end
    return loss / max(len(node_counts), 1)


def monotone_penalty(ratios: List[torch.Tensor], weight: float) -> torch.Tensor:
    if weight <= 0 or not ratios:
        ref = ratios[0] if ratios else torch.tensor(0.0, dtype=torch.double)
        return torch.zeros((), dtype=ref.dtype, device=ref.device)
    penalty = torch.zeros((), dtype=ratios[0].dtype, device=ratios[0].device)
    for seq in ratios:
        if seq.numel() <= 1:
            continue
        diffs = seq[1:] - seq[:-1]
        penalty = penalty + torch.relu(diffs).mean()
    return weight * penalty / max(len(ratios), 1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_eta(elapsed: float, completed_epochs: int, total_epochs: int) -> str:
    if completed_epochs <= 0 or completed_epochs >= total_epochs:
        return "00:00"
    remaining_epochs = total_epochs - completed_epochs
    avg = elapsed / completed_epochs
    eta_sec = max(avg * remaining_epochs, 0.0)
    minutes, seconds = divmod(int(eta_sec + 0.5), 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


@dataclass
class CurriculumStage:
    def __init__(self, cfg: Dict) -> None:
        self.name: str = cfg.get("name", "stage")
        self.epochs: int = cfg.get("epochs", 1)
        self.horizon: int = cfg.get("horizon", 4)
        self.weight_scheme: str = cfg.get("weights", "pow2_decay")
        filters = cfg.get("filters", {})
        self.kappa_bins: Optional[List[str]] = filters.get("kappa_bins")
        self.spd_only: bool = filters.get("spd_only", False)
        self.domains: Optional[List[str]] = filters.get("domains")

    def weight_vector(self) -> torch.Tensor:
        if self.weight_scheme == "pow2_decay":
            return torch.tensor([2.0 ** -(self.horizon - idx) for idx in range(1, self.horizon + 1)], dtype=torch.double)
        return torch.ones(self.horizon, dtype=torch.double)


class Curriculum:
    def __init__(self, stages: List[Dict], device: torch.device) -> None:
        self.stages = [CurriculumStage(cfg) for cfg in stages]
        if not self.stages:
            raise ValueError("Curriculum requires at least one stage.")
        self.device = device
        self.stage_index = 0
        self.epoch_in_stage = 0
        self._weights = self.stages[0].weight_vector().to(device)

    @property
    def current_stage(self) -> CurriculumStage:
        return self.stages[self.stage_index]

    @property
    def weights(self) -> torch.Tensor:
        return self._weights

    def step(self, val_loss: float) -> None:
        self.epoch_in_stage += 1
        if self.epoch_in_stage >= self.current_stage.epochs and self.stage_index < len(self.stages) - 1:
            self.stage_index += 1
            self._weights = self.current_stage.weight_vector().to(self.device)
            self.epoch_in_stage = 0


def batch_loss(
    residuals: Sequence[torch.Tensor],
    weights: torch.Tensor,
    block_A: sparse.csr_matrix,
    node_counts: Sequence[int],
    b_vec: torch.Tensor,
    spd_flags: Sequence[bool],
    *,
    loss_mode: str,
    monotone_weight: float,
) -> torch.Tensor:
    """The training objective, shared by the training and validation loops."""
    if loss_mode == "res_ratio":
        return residual_ratio_loss(
            x=torch.zeros_like(b_vec),  # unused by this loss
            residuals=residuals,
            block_A=block_A,
            node_counts=node_counts,
            b_vec=b_vec,
            spd_flags=spd_flags,
        )
    loss, ratios = compute_loss(residuals, weights, node_counts, b_vec)
    return loss + monotone_penalty(ratios, monotone_weight)


def original_residuals(
    graph: GraphBatch, block_A: sparse.csr_matrix, residual: torch.Tensor, node_counts: Sequence[int]
) -> List[Tuple[float, float]]:
    """Relative residuals of the network and the Jacobi start in the original units."""
    scale = graph.scaling["D_inv_sqrt"].cpu().numpy() if graph.encoding == EQUILIBRATED else np.ones(residual.numel())
    b = graph.b.cpu().numpy() / scale
    r = residual.detach().cpu().numpy() / scale
    diagonal = block_A.diagonal() / scale**2
    x_jacobi = b / np.where(diagonal != 0, diagonal, 1.0)
    r_jacobi = b - (block_A @ (x_jacobi / scale)) / scale
    pairs, start = [], 0
    for count in node_counts:
        part = slice(start, start + count)
        norm = np.linalg.norm(b[part]) or 1.0
        pairs.append((np.linalg.norm(r[part]) / norm, np.linalg.norm(r_jacobi[part]) / norm))
        start += count
    return pairs


def evaluate(
    model: RecurrentGraphSolver,
    loader: DataLoader,
    device: torch.device,
    weights: torch.Tensor,
    edge_mode: str,
    monotone_weight: float,
    loss_mode: str = "multi_horizon",
) -> Tuple[float, float, float]:
    """Mean loss per system, with median network and Jacobi residuals."""
    model.eval()
    total, systems = 0.0, 0
    pairs: List[Tuple[float, float]] = []
    with torch.no_grad():
        for batch_graph, block_A, node_counts, _, _, spd_flags in loader:
            graph = apply_edge_mode(move_graph_to_device(batch_graph, device), edge_mode)
            _, residuals = model(graph, block_A, graph.b, return_residuals=True)
            loss = batch_loss(residuals, weights, block_A, node_counts, graph.b, spd_flags,
                              loss_mode=loss_mode, monotone_weight=monotone_weight)
            total += float(loss) * len(node_counts)
            systems += len(node_counts)
            pairs.extend(original_residuals(graph, block_A, residuals[-1], node_counts))
    network, jacobi = np.median(np.asarray(pairs), axis=0)
    return total / systems, float(network), float(jacobi)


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


def save_checkpoint(model, optimizer, path: pathlib.Path, epoch: int, val_loss: float, **details) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "val_loss": val_loss,
            **details,
        },
        path,
    )

def record_matches_stage(record: SampleRecord, stage: "CurriculumStage") -> bool:
    if stage.kappa_bins and record.kappa_bin not in stage.kappa_bins:
        return False
    if stage.spd_only and not record.spd:
        return False
    if stage.domains and record.domain not in stage.domains:
        return False
    return True


def sha256_of(path: pathlib.Path) -> Optional[str]:
    if path is None or not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def current_git_sha() -> Optional[str]:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return None


def write_meta(
    path: pathlib.Path,
    *,
    args: argparse.Namespace,
    train_manifest: pathlib.Path,
    val_manifest: pathlib.Path,
) -> None:
    manifest_path = args.dataset_root / "manifest.jsonl"
    meta = {
        "cmdline": list(sys.argv),
        "global_seed": args.seed,
        "dataset_root": str(args.dataset_root),
        "train_manifest": str(train_manifest),
        "val_manifest": str(val_manifest),
        "train_manifest_sha256": sha256_of(train_manifest),
        "val_manifest_sha256": sha256_of(val_manifest),
        "manifest_sha256": sha256_of(manifest_path),
        "git_sha": current_git_sha(),
    }
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def write_env_snapshot(path: pathlib.Path) -> None:
    try:
        output = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"],
            stderr=subprocess.DEVNULL,
        )
        path.write_bytes(output)
    except Exception as exc:
        path.write_text(f"# pip freeze failed: {exc}\n", encoding="utf-8")


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset_root = args.dataset_root
    train_manifest_path = args.train_manifest or (dataset_root / "splits" / "train.jsonl")
    val_manifest_path = args.val_manifest or (dataset_root / "splits" / "val.jsonl")

    check_disjoint({"train": load_manifest(train_manifest_path), "val": load_manifest(val_manifest_path)})
    train_ds = GraphDataset(dataset_root, train_manifest_path, args.encoding)
    val_ds = GraphDataset(dataset_root, val_manifest_path, args.encoding)

    model = RecurrentGraphSolver(
        node_dim=5,
        edge_dim=3,
        hidden_dim=args.hidden_dim,
        horizon=args.max_horizon,
        use_gru=not args.no_gru,
    ).to(device).double()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = None

    if args.schedule is not None:
        import yaml

        schedule_cfg = yaml.safe_load(pathlib.Path(args.schedule).read_text())
        curriculum = Curriculum(schedule_cfg.get("stages", []), device)
    else:
        stages = [
            {
                "name": "default",
                "epochs": args.epochs,
                "horizon": args.max_horizon,
                "weights": "pow2_decay",
                "filters": {"kappa_bins": args.curriculum_bins, "spd_only": False, "domains": None},
            }
        ]
        curriculum = Curriculum(stages, device)
    for stage in curriculum.stages:
        if not 1 <= stage.horizon <= args.max_horizon:
            raise ValueError(f"Stage {stage.name} uses {stage.horizon} steps, outside 1 to {args.max_horizon}.")
        for name, dataset in (("training", train_ds), ("validation", val_ds)):
            if not dataset.indices_for_stage(stage):
                raise ValueError(f"Stage {stage.name} has no matching {name} samples.")

    log_dir: pathlib.Path = args.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = log_dir / "metrics.jsonl"
    save_path = args.save_path or (args.output_dir / "best.pt")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if metrics_path.exists():
        metrics_path.unlink()
    write_meta(log_dir / "meta.json", args=args, train_manifest=train_manifest_path, val_manifest=val_manifest_path)
    write_env_snapshot(log_dir / "env.txt")

    total_epochs = sum(stage.epochs for stage in curriculum.stages)
    if args.cosine:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_epochs,
            eta_min=args.cosine_min_lr,
        )

    patience = args.early_stop
    best_val_stage = float("inf")
    stale_epochs = 0
    history: List[Dict] = []
    current_stage_index = None
    trained_horizon = 0
    start_time = time.perf_counter()
    for epoch in range(total_epochs):
        model.train()
        train_loss_total = 0.0
        used_batches = 0
        train_systems = 0
        stage = curriculum.current_stage
        weights = curriculum.weights
        if curriculum.stage_index != current_stage_index:
            train_loader, val_loader = (
                DataLoader(Subset(dataset, dataset.indices_for_stage(stage)), batch_size=args.batch_size,
                           shuffle=shuffle, collate_fn=collate)
                for dataset, shuffle in ((train_ds, True), (val_ds, False))
            )
            current_stage_index = curriculum.stage_index
            # Later steps would receive no gradient, so do not spend time on them.
            model.horizon = stage.horizon
            trained_horizon = max(trained_horizon, stage.horizon)
            # Losses from different stages use different data and horizons, so a
            # checkpoint only competes with others from its own stage.
            best_val_stage = float("inf")
            stale_epochs = 0

        for batch_graph, block_A, node_counts, domains, kappa_bins, spd_flags in train_loader:
            optimizer.zero_grad()
            graph = move_graph_to_device(batch_graph, device)
            graph = apply_edge_mode(graph, args.edge_mode)
            _, residuals = model(graph, block_A, graph.b, return_residuals=True)
            loss = batch_loss(residuals, weights, block_A, node_counts, graph.b, spd_flags,
                              loss_mode=args.loss_mode, monotone_weight=args.monotone_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
            optimizer.step()
            train_loss_total += float(loss.item()) * len(node_counts)
            train_systems += len(node_counts)
            used_batches += 1

        val_loss, residual_ratio, jac_ratio = evaluate(
            model,
            val_loader,
            device,
            weights,
            args.edge_mode,
            args.monotone_weight,
            args.loss_mode,
        )
        avg_train_loss = train_loss_total / max(train_systems, 1)
        metrics = {
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_loss": val_loss,
            "residual_ratio": residual_ratio,
            "jacobi_ratio": jac_ratio,
            "horizon": stage.horizon,
            "stage": stage.name,
            "enabled_bins": stage.kappa_bins,
            "batches_used": used_batches,
            "lr": optimizer.param_groups[0]["lr"],
        }
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(metrics) + "\n")
        history.append(metrics)
        progress_pct = 100.0 * (epoch + 1) / max(total_epochs, 1)
        elapsed = time.perf_counter() - start_time
        stage_elapsed = min(curriculum.epoch_in_stage + 1, stage.epochs)
        stage_progress_pct = 100.0 * stage_elapsed / max(stage.epochs, 1)
        eta = compute_eta(elapsed, epoch + 1, total_epochs)
        print(
            f"[{progress_pct:6.2f}% | ETA {eta}] "
            f"Epoch {epoch + 1:03d}/{total_epochs:03d} | stage={stage.name} ({stage_progress_pct:5.1f}%) | "
            f"train={avg_train_loss:.4e} | val={val_loss:.4e} | res_ratio={residual_ratio:.4e} | "
            f"jac_ratio={jac_ratio:.4e} | batches_used={used_batches} | lr={optimizer.param_groups[0]['lr']:.2e}"
        )
        final_stage = curriculum.stage_index == len(curriculum.stages) - 1
        details = {
            "encoding": args.encoding,
            "stage": stage.name,
            "final_stage": final_stage,
            "trained_horizon": trained_horizon,
            "loss_mode": args.loss_mode,
            "loss_version": 2,
        }
        improved = val_loss < best_val_stage
        stale_epochs = 0 if val_loss + args.early_delta < best_val_stage else stale_epochs + 1
        if improved:
            best_val_stage = val_loss
            save_checkpoint(model, optimizer, save_path, epoch, val_loss, **details)

        if args.checkpoint_interval and epoch % args.checkpoint_interval == 0:
            save_checkpoint(model, optimizer, args.output_dir / f"epoch_{epoch}.pt", epoch, val_loss, **details)

        curriculum.step(val_loss)
        if scheduler is not None:
            scheduler.step()

        # Stopping early in a warm-up stage would skip the target problems.
        if patience and final_stage and stale_epochs >= patience:
            print(f"Early stopping after {epoch+1} epochs without improvement.")
            break

    print(f"Best validation loss in stage {stage.name}: {best_val_stage:.4e}, saved to {save_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Recurrent Graph Solver")
    parser.add_argument("--dataset-root", type=pathlib.Path, required=True)
    parser.add_argument("--train-manifest", "--manifest", dest="train_manifest", type=pathlib.Path, default=None)
    parser.add_argument("--val-manifest", "--val", dest="val_manifest", type=pathlib.Path, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--hidden-dim", "--hidden", dest="hidden_dim", type=int, default=128)
    parser.add_argument("--start-horizon", type=int, default=4)
    parser.add_argument("--max-horizon", "--T", dest="max_horizon", type=int, default=8)
    parser.add_argument("--horizon-warmup", type=int, default=5, help="Increase horizon every N epochs")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-gru", action="store_true", help="Disable GRU updates and use MLP residual updates")
    parser.add_argument("--edge-mode", choices=["dir", "sym"], default="dir", help="Edge feature mode (directed vs symmetric)")
    parser.add_argument("--encoding", choices=ENCODINGS, default=EQUILIBRATED,
                        help="System scaling: equilibrated is unit independent, legacy matches the archived checkpoint")
    parser.add_argument("--monotone-weight", type=float, default=0.0, help="Penalty weight for non-monotonic residual sequences")
    parser.add_argument("--loss-mode", choices=["multi_horizon", "res_ratio"], default="multi_horizon", help="Training loss mode")
    parser.add_argument(
        "--curriculum-bins",
        nargs="*",
        default=["<=1e2", "<=1e3", "<=1e4", ">1e4", "unknown"],
        help="Order in which kappa bins are introduced to training",
    )
    parser.add_argument("--checkpoint-interval", type=int, default=10)
    parser.add_argument("--output-dir", type=pathlib.Path, default=pathlib.Path("checkpoints"))
    parser.add_argument("--save-path", "--save", dest="save_path", type=pathlib.Path, default=None)
    parser.add_argument("--log-dir", "--log", dest="log_dir", type=pathlib.Path, default=pathlib.Path("reports/train"))
    parser.add_argument("--schedule", type=pathlib.Path, default=None, help="Curriculum YAML file")
    parser.add_argument("--early-stop", type=int, default=0, help="Number of epochs with no improvement before stopping (0 disables)")
    parser.add_argument("--early-delta", type=float, default=0.0, help="Minimum improvement to reset early stopping patience")
    parser.add_argument("--cosine", action="store_true", help="Enable cosine annealing learning rate schedule")
    parser.add_argument("--cosine-min-lr", type=float, default=1e-5, help="Minimum LR for cosine annealing")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
