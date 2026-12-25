"""Train the warm-start network. Run the same command again to continue after an interruption.

    python -m heat.train --data data/heat --output runs/seed0 --seed 0 --steps 30000
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from heat.dataset import GROUPS
from heat.model import WarmStart, energy_error

INPUTS = ("diag", "right", "down", "residual")


def load(path: Path, device: str = "cpu") -> dict[str, torch.Tensor]:
    """A split in memory. Each row is divided by its largest diagonal entry and scaled to unit change."""
    with np.load(path) as file:
        data = {key: torch.from_numpy(file[key]) for key in INPUTS + ("change", "group")}
    top = data["diag"].amax((1, 2), keepdim=True)
    size = data["change"].square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-30)
    for key in ("diag", "right", "down"):
        data[key] = data[key] / top
    data["residual"], data["change"] = data["residual"] / top / size, data["change"] / size
    return {key: value.to(device) for key, value in data.items()}


def flip(batch: dict[str, torch.Tensor], kind: int) -> dict[str, torch.Tensor]:
    """The same equation on a flipped or transposed square. kind is 0 to 7."""
    batch = dict(batch)
    if kind & 1:  # Transpose: the couplings swap roles.
        batch = {k: v.mT for k, v in batch.items()}
        batch["right"], batch["down"] = batch["down"], batch["right"]
    if kind & 2:  # Left to right. Couplings sit on cell borders, so the empty last column stays last.
        batch = {k: v.flip(-1) for k, v in batch.items()}
        batch["right"] = batch["right"].roll(-1, -1)
    if kind & 4:
        batch = {k: v.flip(-2) for k, v in batch.items()}
        batch["down"] = batch["down"].roll(-1, -2)
    return batch


def take(data, rows) -> dict[str, torch.Tensor]:
    return {k: data[k][rows][:, None] for k in INPUTS + ("change",)}


def errors(net, batch) -> torch.Tensor:
    correction, _ = net(*(batch[k] for k in INPUTS))
    return energy_error(correction, batch["change"], batch["diag"], batch["right"], batch["down"])


@torch.no_grad()
def validate(net, data, batch=64) -> dict[str, float]:
    net.eval()
    found = torch.cat([errors(net, take(data, slice(i, i + batch))) for i in range(0, len(data["group"]), batch)])
    net.train()
    return {g: float(found[data["group"] == i].median()) for i, g in enumerate(GROUPS)} | {
        "score": float((found + 1e-4).log().mean().exp())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--rate", type=float, default=1e-3)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--directions", type=int, default=4)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--every", type=int, default=1000, help="steps between checks and saves")
    parser.add_argument("--limit", type=int, help="train on the first systems only, for a memory test")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "done.json").exists():
        print(f"{args.output.name} is already trained")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    data, checks = load(args.data / f"train-{args.n}.npz", device), load(args.data / f"val-{args.n}.npz", device)
    if args.limit:
        data = checks = {k: v[: args.limit] for k, v in data.items()}
    net = WarmStart(args.width, args.directions).to(device)
    optimiser = torch.optim.AdamW(net.parameters(), lr=args.rate, weight_decay=1e-4)
    warm = min(500, args.steps // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min((s + 1) / warm, 0.5 + 0.5 * math.cos(math.pi * s / args.steps)))
    saved, first, log, best = args.output / "last.pt", 0, [], math.inf
    if saved.exists():
        state = torch.load(saved, map_location=device, weights_only=True)
        net.load_state_dict(state["net"])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        first, log, best = state["step"], state["log"], state["best"]
        print(f"continuing from step {first}")
    begin, total, count = time.time(), 0.0, len(data["group"])
    for step in range(first, args.steps):
        # The order depends only on the seed and the step, so a continued run sees the same batches.
        draw = np.random.default_rng([args.seed, step])
        rows = torch.from_numpy(draw.integers(0, count, args.batch)).to(device)
        batch = take(data, rows)
        if not args.limit:
            batch = flip(batch, int(draw.integers(8)))
        # Each tenfold drop in energy error saves about the same number of iterations, hence the logarithm.
        loss = (errors(net, batch) + 1e-4).log().mean()
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        total += loss.item()
        if (step + 1) % args.every == 0 or step + 1 == args.steps:
            span = (step % args.every) + 1
            row = dict(step=step + 1, train=math.exp(total / span), seconds=round(time.time() - begin), **validate(net, checks))
            total = 0.0
            log.append(row)
            print("  ".join(f"{k} {v:.4g}" for k, v in row.items()), flush=True)
            weights = dict(settings=net.settings, net=net.state_dict(), step=step + 1)
            if row["score"] < best:
                best = row["score"]
                torch.save(weights, args.output / "best.pt")
            state = weights | dict(optimiser=optimiser.state_dict(), schedule=schedule.state_dict(), log=log, best=best)
            torch.save(state, args.output / "partial.pt")
            (args.output / "partial.pt").replace(saved)
    (args.output / "done.json").write_text(json.dumps(dict(settings=net.settings, seed=args.seed, steps=args.steps, log=log), indent=1))


if __name__ == "__main__":
    main()
