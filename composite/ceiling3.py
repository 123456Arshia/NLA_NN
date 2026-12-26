"""How much could any network of this kind save in 3D? Tune its outputs freely for each matrix, without a network.

    python -m composite.ceiling3 --data data/composite3 --layouts 0 1 2 --steps 170

The numbers are tuned on random starting errors, half of them smooth, and scored on the errors of real simulations.
Gradient descent need not find the best numbers, so this is what tuning reached and not a proven bound.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from composite.network3 import PAIRS, RELAX, relaxations, reweigh
from composite.train3 import load, rate, sample


def tune(batch, steps: int, smallest: int, seed: int = 0, cg_steps: int = 8):
    """The mean log factor per CG step of every matrix, with the standard numbers and with tuned ones."""
    b, n = batch.shape[0], batch.shape[-1]
    sizes = [n >> k for k in range(1, 8) if n >> (k - 1) > smallest]
    free = [torch.zeros(b, len(PAIRS) + RELAX, m, m, m, dtype=batch.dtype, requires_grad=True) for m in sizes]
    optimiser = torch.optim.Adam(free, lr=0.1)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
    draw, cycle = torch.Generator().manual_seed(seed), (1, 1, smallest)

    def choose(C, mass, loss, W, k):
        return reweigh(W, free[k][:, :len(PAIRS)]), relaxations(free[k][:, len(PAIRS):])
    for step in range(steps):
        now = batch.clone()
        for k in range(4, batch.shape[1]):
            if step % 2:
                rough = torch.randn(b, 1, n // 4, n // 4, n // 4, generator=draw, dtype=batch.dtype)
                now[:, k] = F.interpolate(rough, size=n, mode="trilinear")[:, 0]
            else:
                now[:, k] = torch.randn(b, n, n, n, generator=draw, dtype=batch.dtype)
        loss = rate(choose, now, cg_steps, cycle).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
    with torch.no_grad():
        return rate(None, batch, cg_steps, cycle).numpy(), rate(choose, batch, cg_steps, cycle).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--layouts", type=int, nargs="+", required=True)
    parser.add_argument("--steps", type=int, default=170)
    parser.add_argument("--whole", action="store_true", help="whole 64 x 64 x 64 layouts instead of 32 x 32 x 32 windows")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.whole:
        batch = torch.from_numpy(np.stack([sample(("val", 1_000_000 + k, 64)) for k in args.layouts]))
    else:
        batch = load(args.data, "val", 40, 32)[args.layouts]
    before, after = tune(batch, args.steps, batch.shape[-1] // 16)
    for k, b, a in zip(args.layouts, before, after):
        print(f"layout {k}: error factor per step {np.exp(b):.3f} to {np.exp(a):.3f}, {100 * (1 - b / a):.1f}% fewer steps")


if __name__ == "__main__":
    main()
