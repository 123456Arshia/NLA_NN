"""Train the multigrid tuner. Run the same command again to continue after an interruption.

    python -m heat.train_tuner --data data/heat --output runs/tuner0 --seed 0 --steps 5000
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from heat.train import flip
from heat.tuner import Multigrid, Tuner, cg_errors

KEYS = ("right", "down", "slack", "residual", "change")


def load(path: Path, device: str) -> dict[str, torch.Tensor]:
    """A split in memory, with each matrix divided by its largest diagonal entry."""
    with np.load(path) as file:
        data = {key: torch.from_numpy(file[key]) for key in KEYS + ("diag", "group")}
    top = data.pop("diag").amax((1, 2), keepdim=True)
    size = data["change"].square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-30)
    for key in ("right", "down", "slack"):
        data[key] = data[key] / top
    data["residual"], data["change"] = data["residual"] / top / size, data["change"] / size
    return {key: value.to(device) for key, value in data.items()}


def shrink(net, batch, steps: int) -> torch.Tensor:
    """Logarithm of the average factor by which one CG step reduces the energy error."""
    precondition = Multigrid(batch["right"], batch["down"], batch["slack"], net)
    return (cg_errors(*(batch[k] for k in KEYS), precondition, steps)[:, -1] + 1e-6).log() / steps


@torch.no_grad()
def validate(net, data, steps, batch=60) -> dict[str, float]:
    found = torch.cat([shrink(net, {k: data[k][i:i + batch] for k in KEYS}, steps) for i in range(0, len(data["group"]), batch)])
    return {g: float(found[data["group"] == i].mean().exp()) for i, g in enumerate(("easy", "medium", "hard"))} | {
        "score": float(found.mean().exp())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--rate", type=float, default=3e-3)
    parser.add_argument("--width", type=int, default=8, help="on the finest grid. 0 trains fifteen constants, as a control")
    parser.add_argument("--coarse-width", type=int, default=24)
    parser.add_argument("--cg-steps", type=int, default=4)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--every", type=int, default=250, help="steps between checks and saves")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "done.json").exists():
        print(f"{args.output.name} is already trained")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    data, checks = (load(args.data / f"{split}-{args.n}.npz", device) for split in ("train", "val"))
    net = Tuner(args.width, args.coarse_width).to(device)
    optimiser = torch.optim.Adam(net.parameters(), lr=args.rate)
    warm = max(1, min(200, args.steps // 10))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min((s + 1) / warm, 0.5 + 0.5 * math.cos(math.pi * s / args.steps)))
    saved, first, log, best = args.output / "last.pt", 0, [], math.inf
    if saved.exists():
        state = torch.load(saved, map_location=device, weights_only=True)
        net.load_state_dict(state["net"])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        first, log, best = state["step"], state["log"], state["best"]
        print(f"continuing from step {first}")
    else:
        print("standard recipe", {k: round(v, 4) for k, v in validate(net, checks, args.cg_steps).items()}, flush=True)
    begin, total = time.time(), 0.0
    for step in range(first, args.steps):
        # The order depends only on the seed and the step, so a continued run sees the same batches.
        draw = np.random.default_rng([args.seed, step])
        rows = torch.from_numpy(draw.integers(0, len(data["group"]), args.batch)).to(device)
        loss = shrink(net, flip({k: data[k][rows] for k in KEYS}, int(draw.integers(8))), args.cg_steps).mean()
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        total += loss.item()
        if (step + 1) % args.every == 0 or step + 1 == args.steps:
            row = dict(step=step + 1, train=math.exp(total / (step % args.every + 1)), seconds=round(time.time() - begin),
                       **validate(net, checks, args.cg_steps))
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
