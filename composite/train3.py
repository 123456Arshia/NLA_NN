"""Train a designer of the 3D box multigrid. The loop, resuming and logs are those of composite.train.

    python -m composite.train3 --data data/composite3 --output runs3/both --size medium --learn both
"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from composite import train as loop
from composite.kernels3 import box_setup, simulate
from composite.network3 import LEARN, SEVEN, SIZES, BoxMultigrid, Designer, Level, cg_errors
from composite.problems3 import INNER, make

FULL, TIMES, FLIPS = 64, (6, 25), 48
SAVE_MEMORY = False  # Recompute every cycle in the backward pass instead of storing it.
PERMUTATIONS = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))


def sample(job) -> np.ndarray:
    """One matrix (d, x, y, z) and the errors of the extrapolated guess at two times of its simulation."""
    split, number, window = job
    p = make(split, number, FULL, window if window < FULL else None)
    data, out = box_setup(p.d, p.x, p.y, p.z), [v[INNER] for v in (p.d, p.x, p.y, p.z)]
    past, now, amplitude = [], 0, p.amplitude(max(TIMES))
    state = p.start
    for t in range(1, max(TIMES) + 1):
        state = simulate(p.d, p.x, p.y, p.z, p.loads, amplitude[t - 1:t], state, data, 0, 1e-12, 80)[2]
        past = past[-3:] + [state[INNER].copy()]
        if t in TIMES:
            error = past[3] - 3 * (past[2] - past[1]) - past[0]
            out.append(error / (np.abs(error).max() + 1e-300))
    return np.stack(out)


def load(folder: Path, split: str, count: int, window: int) -> torch.Tensor:
    path = folder / f"3d-{split}-{window}-{count}.npy"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        first = 0 if split == "train" else 1_000_000  # Far from the validation layouts that tune and choose.
        with ProcessPoolExecutor() as pool:
            data = np.lib.format.open_memmap(folder / f"partial-{os.getpid()}.npy", "w+", np.float64, (count, 4 + len(TIMES), window, window, window))
            for k, v in enumerate(pool.map(sample, [(split, first + k, window) for k in range(count)], chunksize=2)):
                data[k] = v
                if (k + 1) % 250 == 0:
                    print(f"{k + 1} of {count} made", flush=True)
        data.flush()
        (folder / f"partial-{os.getpid()}.npy").replace(path)
    return torch.from_numpy(np.load(path, mmap_mode="c"))


def flip(batch, kind: int):
    """The same problems with the cube turned or mirrored. kind is 0 to 47."""
    order, mirror = PERMUTATIONS[kind // 8], kind % 8
    batch = batch.permute(0, 1, *(2 + a for a in order))
    # Couplings are stored for the last, middle and first axis.
    couplings = [batch[:, 3 - a] for a in order]
    fields = [batch[:, 0], couplings[2], couplings[1], couplings[0], *batch[:, 4:].unbind(1)]
    for axis in range(3):
        if mirror >> axis & 1:
            fields = [v.flip(axis + 1) for v in fields]
            fields[3 - axis] = fields[3 - axis].roll(-1, axis + 1)
    return torch.stack(fields, 1)


def rate(net, batch, cg_steps: int, cycle) -> torch.Tensor:
    """Mean log factor per CG step, averaged over the two right-hand sides of every matrix."""
    b, n = batch.shape[0], batch.shape[-1]
    d, x, y, z = batch[:, :4].unbind(1)
    before = lambda v, axis: torch.roll(v, 1, axis)  # The last coupling along each axis is zero.
    C = batch.new_zeros(b, 27, n, n, n)
    for t, v in zip(SEVEN, (before(z, 1), before(y, 2), before(x, 3), d, x, y, z)):
        C[:, t] = v
    precondition, level = BoxMultigrid(C, net, *cycle), Level(C, True)
    total = 0.0
    for error in batch[:, 4:].unbind(1):
        total = total + cg_errors(C, level.product(error), error, precondition, cg_steps, SAVE_MEMORY)[:, -1].log() / cg_steps
    return total / (batch.shape[1] - 4)


def work(rank: int, args) -> None:
    global SAVE_MEMORY
    SAVE_MEMORY = args.save_memory
    if args.workers > 1:
        torch.set_num_threads(1)
        torch.distributed.init_process_group("gloo", init_method=f"file://{(args.output / 'meeting').resolve()}", rank=rank, world_size=args.workers)
    loop.train(args, rank, sys.modules[__name__])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", default="medium", choices=SIZES)
    parser.add_argument("--learn", default="both", choices=LEARN)
    parser.add_argument("--cycles", type=int, default=1, help="1 for a V-cycle, 2 for a W-cycle")
    parser.add_argument("--twice-from", type=int, default=1, help="first grid that a W-cycle visits twice, 0 is the finest")
    parser.add_argument("--window", type=int, default=32, choices=(16, 32, 64), help="64 is the whole layout")
    parser.add_argument("--smallest", type=int, help="side of the coarsest grid. The default gives as many grids as 4 on 64")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--micro", type=int, help="problems held in memory at once. The default is the whole batch")
    parser.add_argument("--save-memory", action="store_true", help="slower, with much less memory")
    parser.add_argument("--rate", type=float, default=5e-3)
    parser.add_argument("--cg-steps", type=int, default=8)
    parser.add_argument("--train", type=int, default=1200)
    parser.add_argument("--checks", type=int, default=40)
    parser.add_argument("--every", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1, help="processes that share each step")
    parser.add_argument("--start", type=Path, help="continue from the weights of another run")
    args = parser.parse_args()
    args.smallest = args.smallest or args.window // 16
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


if __name__ == "__main__":
    main()
