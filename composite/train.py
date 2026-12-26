"""Train a designer of box multigrid. Run the same command again to continue after an interruption.

    python -m composite.train --data data/composite --output runs/medium-both --size medium --learn both

The loss is the average log factor by which a CG step shrinks the energy error, over the first few steps
from the extrapolated starting guess of a real simulation.
"""
from __future__ import annotations

import os
import sys

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import linalg as spla

from composite.network import BoxMultigrid, Designer, cg_errors
from composite.problems import make

WINDOW, WARM_STEPS, FLIPS = 128, 5, 8


def sample(job) -> np.ndarray:
    """One matrix with the residual and error of the extrapolated guess, after a few exact time steps."""
    split, number, window = job
    p = make(split, number, 256, window if window < 256 else None)
    solve = spla.splu(p.matrix().tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True}).solve
    inner = np.s_[1:-1, 1:-1]
    past = [p.start[inner].ravel()] * 3
    for row in p.amplitude(WARM_STEPS):
        b = past[-1] + sum(a * load[inner].ravel() for a, load in zip(row, p.loads))
        guess = 3 * (past[-1] - past[-2]) + past[-3]
        past = past[1:] + [solve(b)]
    error = past[-1] - guess
    error /= np.abs(error).max() + 1e-300
    shape = (window, window)
    return np.stack([p.d[inner], p.e[inner], p.s[inner], (p.matrix() @ error).reshape(shape), error.reshape(shape)])


def load(folder: Path, split: str, count: int, window: int = WINDOW) -> torch.Tensor:
    path = folder / f"{split}-{window}-{count}.npy"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor() as pool:
            # Windows for checking use validation numbers far from those that tune and choose on full grids.
            first = 0 if split == "train" else 1_000_000
            data = np.stack(list(pool.map(sample, [(split, first + k, window) for k in range(count)], chunksize=4)))
        np.save(folder / f"partial-{os.getpid()}.npy", data)
        (folder / f"partial-{os.getpid()}.npy").replace(path)
    return torch.from_numpy(np.load(path, mmap_mode="c"))  # Copy-on-write, so parallel workers share the memory.


def flip(batch, kind: int):
    """The same problem on a flipped or transposed square. kind is 0 to 7."""
    d, e, s, r, x = batch.unbind(1)
    if kind & 1:
        d, e, s, r, x = d.mT, s.mT, e.mT, r.mT, x.mT
    if kind & 2:
        d, e, s, r, x = (v.flip(-1) for v in (d, e, s, r, x))
        e = e.roll(-1, -1)
    if kind & 4:
        d, e, s, r, x = (v.flip(-2) for v in (d, e, s, r, x))
        s = s.roll(-1, -2)
    return torch.stack([d, e, s, r, x], 1)


def rate(net, batch, cg_steps: int, cycle) -> torch.Tensor:
    A = torch.cat([batch[:, :3], torch.zeros_like(batch[:, :2])], 1)
    return cg_errors(A, batch[:, 3], batch[:, 4], BoxMultigrid(A, net, *cycle), cg_steps)[:, -1].log() / cg_steps


def work(rank: int, args) -> None:
    """One of args.workers processes. Each takes its own batch, and the gradients are averaged."""
    if args.workers > 1:
        torch.set_num_threads(1)
        torch.distributed.init_process_group("gloo", init_method=f"file://{(args.output / 'meeting').resolve()}", rank=rank, world_size=args.workers)
    train(args, rank)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", default="medium", choices=("constant", "small", "medium", "large"))
    parser.add_argument("--learn", default="both", choices=("settings", "smoother", "transfer", "both", "keep"))
    parser.add_argument("--cycles", type=int, default=2, help="1 for a V-cycle, 2 for a W-cycle")
    parser.add_argument("--twice-from", type=int, default=3, help="first grid that a W-cycle visits twice, 0 is the finest")
    parser.add_argument("--window", type=int, default=WINDOW, choices=(64, 128, 256), help="256 is the whole layout")
    parser.add_argument("--smallest", type=int, default=8, help="side of the coarsest grid in training. 4 on windows of 128 gives as many grids as 8 on 256")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--rate", type=float, default=2e-3)
    parser.add_argument("--cg-steps", type=int, default=8)
    parser.add_argument("--train", type=int, default=800)
    parser.add_argument("--checks", type=int, default=60)
    parser.add_argument("--every", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1, help="processes that share each step")
    parser.add_argument("--start", type=Path, help="continue from the weights of another run")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "done.json").exists():
        print(f"{args.output.name} is already trained")
        return
    load(args.data, "train", args.train, args.window), load(args.data, "val", args.checks, args.window)
    if args.workers == 1:
        work(0, args)
    else:
        (args.output / "meeting").unlink(missing_ok=True)
        torch.multiprocessing.spawn(work, (args,), args.workers)


def train(args, rank: int, kit=None) -> None:
    """kit is the module with the parts that depend on the dimension: load, Designer, rate, flip and FLIPS."""
    kit = kit or sys.modules[__name__]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    data, checks = kit.load(args.data, "train", args.train, args.window), kit.load(args.data, "val", args.checks, args.window)
    net, cycle = kit.Designer(args.size, args.learn).to(device), (args.cycles, args.twice_from)
    grids = (*cycle, args.smallest)
    micro = getattr(args, "micro", None) or args.batch  # Problems held in memory at once. It does not change the result.
    if args.start:
        net.load_state_dict(torch.load(args.start / "best.pt", map_location=device, weights_only=True)["net"])
    optimiser = torch.optim.Adam(net.parameters(), lr=args.rate)
    warm = max(1, args.steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min((s + 1) / warm, 0.5 + 0.5 * math.cos(math.pi * s / args.steps)))

    @torch.no_grad()
    def check() -> float:
        size = min(10, micro)
        return float(torch.cat([kit.rate(net, checks[i:i + size].to(device), args.cg_steps, grids) for i in range(0, len(checks), size)]).mean().exp())

    saved, first, log, best, spent = args.output / "last.pt", 0, [], math.inf, 0.0
    if saved.exists():
        state = torch.load(saved, map_location=device, weights_only=True)
        net.load_state_dict(state["net"])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        first, log, best, spent = state["step"], state["log"], state["best"], state["spent"]
    else:
        first_check = check()
        if rank == 0:
            print(f"before training: {first_check:.4f}", flush=True)
    begin, total, skipped = time.time(), 0.0, 0
    for step in range(first, args.steps):
        # The order depends only on the seed and the step, so a continued run sees the same batches.
        draw = np.random.default_rng([args.seed, step, rank])
        batch, kind = data[torch.from_numpy(draw.integers(0, len(data), args.batch))], int(draw.integers(kit.FLIPS))
        while True:
            try:
                optimiser.zero_grad(set_to_none=True)
                loss = 0.0
                for part in batch.split(micro):
                    share = kit.rate(net, kit.flip(part.to(device), kind), args.cg_steps, grids).sum() / args.batch
                    share.backward()
                    loss += share.item()
                break
            except torch.cuda.OutOfMemoryError:
                if micro == 1 and getattr(kit, "SAVE_MEMORY", True):
                    raise
            if micro == 1:
                kit.SAVE_MEMORY = True
            micro = max(1, micro // 2)
            share = None
            torch.cuda.empty_cache()
            print(f"out of memory, continuing with {micro} at once" + (" and less stored" if getattr(kit, "SAVE_MEMORY", False) else ""), flush=True)
        if args.workers > 1:
            for part in net.parameters():
                if part.grad is None:
                    part.grad = torch.zeros_like(part)
                torch.distributed.all_reduce(part.grad)
                part.grad /= args.workers
        size = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if torch.isfinite(size):
            optimiser.step()
        else:
            skipped += 1
        schedule.step()
        total += loss
        if rank == 0 and ((step + 1) % args.every == 0 or step + 1 == args.steps):
            row = dict(step=step + 1, train=math.exp(total / (step % args.every + 1)), check=check(), seconds=round(spent + time.time() - begin, 1), skipped=skipped)
            total = 0.0
            log.append(row)
            weights = dict(settings=net.settings, cycle=cycle, net=net.state_dict(), step=step + 1)
            if row["check"] < best:
                best = row["check"]
                torch.save(weights, args.output / "best.pt")
            state = weights | dict(optimiser=optimiser.state_dict(), schedule=schedule.state_dict(), log=log, best=best, spent=row["seconds"])
            torch.save(state, args.output / "partial.pt")
            (args.output / "partial.pt").replace(saved)
            print("  ".join(f"{k} {v:.4g}" for k, v in row.items()), flush=True)
    if rank == 0:
        (args.output / "done.json").write_text(json.dumps(dict(settings=net.settings, cycle=cycle, options={k: str(v) for k, v in vars(args).items()},
                                                              parameters=sum(p.numel() for p in net.parameters()), log=log), indent=1))


if __name__ == "__main__":
    main()
