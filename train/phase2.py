"""Train every Phase 2 network on 2D Poisson problems. docs/phase2.md has the plan.

Finished runs are skipped and interrupted ones continue from their last saved
step, so the same command can be repeated after a disconnect.

    python -m train.phase2 --data dataset_root --output runs/phase2 --stage screen
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from datasets.io_utils import load_matrix
from models.starts import NETWORKS, System, build, prepare, propose

LOSSES = ("residual", "energy", "iterations")
TOLERANCES = (1e-4, 1e-8)
STEPS = 6000
MATRICES_PER_STEP = 4
WARMUP = 100
RATE, FINAL_RATE = 1e-3, 1e-5
SHARPNESS = 5.0      # Steepness of the smooth iteration count, per factor of ten in the residual.
CG_LIMIT = 400


@dataclass
class Example:
    """One matrix with its loads, scaled so that every load has unit length."""
    system: System
    solution: torch.Tensor
    name: str
    unknowns: int
    zero_count: float = 0.0  # Smooth iteration count from a zero start, filled in when first needed.


def poisson_rows(data: Path, split: str) -> list[dict]:
    """Manifest rows of the 2D Poisson matrices in one split."""
    rows = [json.loads(line) for line in (Path(data) / "splits" / f"{split}.jsonl").read_text().splitlines()]
    chosen = []
    for row in sorted((r for r in rows if r["domain"] == "poisson"), key=lambda r: r["path"]):
        meta = json.loads((Path(data) / row["path"] / "meta.json").read_text())
        if len(meta["parameters"]["shape"]) == 2:
            chosen.append(dict(row, shape=tuple(meta["parameters"]["shape"])))
    if not chosen:
        raise ValueError(f"No 2D Poisson matrices in the {split} split of {data}.")
    return chosen


def validation_halves(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """One half chooses the loss for each network. The other half is only for the report."""
    return rows[0::2], rows[1::2]


def make_example(A, B, X, shape, name: str, device) -> Example:
    system, scale, norms = prepare(A, B, shape=shape, hierarchy=True, device=device)
    solution = torch.as_tensor(X / scale[:, None] / norms, dtype=system.b.dtype, device=device)
    return Example(system, solution, name, A.shape[0])


def load_examples(data: Path, rows: list[dict], device) -> list[Example]:
    examples = []
    for row in rows:
        folder = Path(data) / row["path"]
        examples.append(make_example(load_matrix(folder), np.load(folder / "b.npy"), np.load(folder / "x_true.npy"),
                                     row["shape"], row["path"], device))
    return examples


def mixed_loads(example: Example, rng: np.random.Generator) -> tuple[System, torch.Tensor]:
    """Replace half of the loads by random mixtures of two, whose solutions are mixed the same way."""
    b, y = example.system.b, example.solution
    count = b.shape[1]
    weights = np.eye(count)
    for column in range(count // 2):
        weights[:, column] = 0.0
        weights[rng.choice(count, 2, replace=False), column] = rng.standard_normal(2)
    weights = torch.as_tensor(weights, dtype=b.dtype, device=b.device)
    b, y = b @ weights, y @ weights
    size = b.norm(dim=0)
    return example.system.with_loads(b / size), y / size


def cg_residuals(system: System, start: torch.Tensor, tol: float, limit: int = CG_LIMIT) -> list[torch.Tensor]:
    """Relative residuals of CG for each load, in double precision, until all reach the tolerance.

    The scaled matrix has a unit diagonal, so this is Jacobi-preconditioned CG.
    """
    double = System(system.A.to(torch.float64), system.b.double(), system.shape, system.excess, system.source, system.target, system.weight)
    x = start.double()
    r = double.b - double.apply(x)
    p, rr = r, (r * r).sum(0)
    history = [rr.sqrt()]
    tiny = torch.finfo(torch.float64).tiny
    while len(history) <= limit and bool((history[-1] > tol).any()):
        q = double.apply(p)
        alpha = rr / (p * q).sum(0).clamp_min(tiny)
        r = r - alpha * q
        rr, previous = (r * r).sum(0), rr
        p = r + rr / previous.clamp_min(tiny) * p
        history.append((rr + tiny).sqrt())
    return history


def iteration_counts(history: list[torch.Tensor], tol: float) -> np.ndarray:
    """Iterations each load needs to first reach the tolerance."""
    residuals = torch.stack([h.detach() for h in history]).cpu().numpy()
    reached = residuals <= tol
    return np.where(reached.any(axis=0), reached.argmax(axis=0), len(history)).astype(float)


def smooth_iterations(history: list[torch.Tensor], tol: float) -> torch.Tensor:
    """The published iteration-count loss: a sigmoid replaces each step's "not yet converged".

    Arisaka and Li (2023) apply the sigmoid to the residual itself. We use its
    logarithm, because at 1e-8 the raw difference is almost always negligible.
    """
    residuals = torch.stack(history)
    return torch.sigmoid(SHARPNESS * torch.log10(residuals.clamp_min(1e-30) / tol)).sum(0)


def loss_value(kind: str, network, example: Example, system: System, solution: torch.Tensor) -> torch.Tensor:
    guess, residual = propose(network, system)
    if kind == "residual":
        return residual.norm(dim=0).mean()
    if kind == "energy":
        error = ((solution - guess) * residual).sum(0).clamp_min(0)
        return ((error + 1e-12) / (solution * system.b).sum(0)).sqrt().mean()
    if kind == "iterations":
        if not example.zero_count:
            with torch.no_grad():
                history = cg_residuals(example.system, torch.zeros_like(guess), TOLERANCES[-1])
                example.zero_count = float(smooth_iterations(history, TOLERANCES[-1]).mean())
        return smooth_iterations(cg_residuals(system, guess, TOLERANCES[-1]), TOLERANCES[-1]).mean() / example.zero_count
    raise ValueError(f"Unknown loss: {kind}")


def learning_rate(step: int, steps: int) -> float:
    if step < WARMUP:
        return RATE * (step + 1) / WARMUP
    progress = (step - WARMUP) / max(1, steps - WARMUP)
    return FINAL_RATE + 0.5 * (RATE - FINAL_RATE) * (1 + math.cos(math.pi * min(progress, 1.0)))


def save_atomically(payload, path: Path) -> None:
    """A disconnect during saving must not damage the previous copy."""
    temporary = path.with_suffix(".part")
    if path.suffix == ".json":
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    else:
        torch.save(payload, temporary)
    os.replace(temporary, path)


def run_name(network: str, loss: str, seed: int) -> str:
    return f"{network}-{loss}-{seed}"


def train_run(folder: Path, network_name: str, loss: str, seed: int, examples: list[Example], *, steps: int = STEPS,
              save_seconds: float = 120.0, deadline: float = math.inf, device="cpu") -> str:
    """Train one network. Returns "done", "skipped" or "paused" when time runs out."""
    folder.mkdir(parents=True, exist_ok=True)
    settings = dict(network=network_name, loss=loss, seed=seed, steps=steps, matrices=len(examples), batch=MATRICES_PER_STEP)
    finished, state_path = folder / "done.json", folder / "state.pt"
    if finished.exists():
        if json.loads(finished.read_text())["settings"] != settings:
            raise ValueError(f"{folder} holds a finished run with other settings. Use a new output folder.")
        return "skipped"
    torch.manual_seed(seed)
    network = build(network_name).to(device)
    optimiser = torch.optim.AdamW(network.parameters(), lr=RATE, weight_decay=1e-4)
    step, log, seconds, skipped = 0, [], 0.0, 0
    if state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=True)
        if state["settings"] != settings:
            raise ValueError(f"{folder} holds an unfinished run with other settings. Use a new output folder.")
        network.load_state_dict(state["network"])
        optimiser.load_state_dict(state["optimiser"])
        step, log, seconds, skipped = state["step"], state["log"], state["seconds"], state["skipped"]
        print(f"  continuing {folder.name} at step {step} of {steps}", flush=True)

    def save():
        save_atomically(dict(settings=settings, network=network.state_dict(), optimiser=optimiser.state_dict(), step=step,
                             log=log, seconds=seconds, skipped=skipped), state_path)

    network.train()
    begin = last_save = time.monotonic()
    recent: list[float] = []
    while step < steps:
        if time.monotonic() > deadline:
            seconds += time.monotonic() - begin
            save()
            return "paused"
        # The random choices depend only on the seed and step, so a resumed run sees the same problems.
        rng = np.random.default_rng([seed, step])
        # The iteration count is only informative near a good solution, so its first half uses the energy loss.
        kind = "energy" if loss == "iterations" and step < steps // 2 else loss
        for group in optimiser.param_groups:
            group["lr"] = learning_rate(step, steps)
        optimiser.zero_grad(set_to_none=True)
        total = 0.0
        for index in rng.choice(len(examples), min(MATRICES_PER_STEP, len(examples)), replace=False):
            value = loss_value(kind, network, examples[index], *mixed_loads(examples[index], rng)) / MATRICES_PER_STEP
            value.backward()
            total += float(value.detach())
        size = torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        if math.isfinite(total) and bool(torch.isfinite(size)):
            optimiser.step()
        else:
            skipped += 1
        recent.append(total)
        step += 1
        if step % max(1, steps // 60) == 0 or step == steps:
            log.append([step, kind, float(np.mean(recent))])
            recent = []
        if time.monotonic() - last_save > save_seconds:
            seconds += time.monotonic() - begin
            begin = last_save = time.monotonic()
            save()
    seconds += time.monotonic() - begin
    if skipped > steps // 100:
        print(f"  warning: {folder.name} skipped {skipped} steps with non-finite gradients", flush=True)
    save_atomically(dict(settings=settings, network={k: v.cpu() for k, v in network.state_dict().items()}), folder / "weights.pt")
    save_atomically(dict(settings=settings, seconds=round(seconds, 1), skipped_steps=skipped, log=log, final_loss=log[-1][2],
                         parameters=sum(p.numel() for p in network.parameters()), device=str(device),
                         device_name=torch.cuda.get_device_name() if str(device).startswith("cuda") else "cpu",
                         torch=torch.__version__), finished)
    state_path.unlink(missing_ok=True)
    return "done"


def load_network(folder: Path, device="cpu"):
    saved = torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
    network = build(saved["settings"]["network"])
    network.load_state_dict(saved["network"])
    return network.to(device).eval()


@torch.no_grad()
def saved_share(network, examples: list[Example], tol: float = TOLERANCES[-1]) -> float:
    """Mean share of Jacobi-CG iterations saved, giving every matrix the same weight."""
    shares = []
    for example in examples:
        zero = iteration_counts(cg_residuals(example.system, torch.zeros_like(example.solution), tol), tol)
        used = iteration_counts(cg_residuals(example.system, propose(network, example.system)[0], tol), tol)
        shares.append(float(np.mean(1 - used / zero)))
    return float(np.mean(shares))


def choose_losses(output: Path, examples: list[Example], networks, device) -> dict[str, str]:
    """For each network, keep the loss whose first seed saved the most iterations on the selection half."""
    path = output / "chosen_losses.json"
    if path.exists():
        return json.loads(path.read_text())["chosen"]
    scores = {name: {loss: saved_share(load_network(output / run_name(name, loss, 0), device), examples) for loss in LOSSES}
              for name in networks}
    chosen = {name: max(values, key=values.get) for name, values in scores.items()}
    save_atomically(dict(chosen=chosen, saved_share=scores), path)
    return chosen


def measure_speed(networks, examples: list[Example], steps: int, device) -> dict[str, float]:
    """Estimated hours for one full run of each network, from a few steps of each loss."""
    hours = {}
    synchronise = torch.cuda.synchronize if str(device).startswith("cuda") else (lambda: None)
    for name in networks:
        torch.manual_seed(0)
        network, cost = build(name).to(device), {}
        for kind in LOSSES:
            times = []
            for trial in range(6):
                example = examples[trial * len(examples) // 6]
                loads = mixed_loads(example, np.random.default_rng(trial))
                loss_value(kind, network, example, *loads)  # Fills in the zero start's count, which is needed only once.
                synchronise()
                begin = time.perf_counter()
                loss_value(kind, network, example, *loads).backward()
                synchronise()
                times.append(time.perf_counter() - begin)
            cost[kind] = float(np.mean(times[1:])) * MATRICES_PER_STEP * steps / 3600
        cost["iterations"] = (cost["iterations"] + cost["energy"]) / 2
        hours[name] = sum(cost.values())
    return hours


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("speed", "screen", "seeds"), required=True,
                        help="screen trains every loss once, seeds repeats the best loss with two more seeds")
    parser.add_argument("--networks", nargs="+", choices=tuple(NETWORKS), default=list(NETWORKS))
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--hours", type=float, default=math.inf, help="Pause cleanly after this long")
    parser.add_argument("--save-seconds", type=float, default=120.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    deadline = time.monotonic() + 3600 * args.hours
    args.output.mkdir(parents=True, exist_ok=True)
    examples = load_examples(args.data, poisson_rows(args.data, "train"), args.device)
    print(f"{len(examples)} training matrices on {args.device}", flush=True)
    if args.stage == "speed":
        hours = measure_speed(args.networks, examples, args.steps, args.device)
        for name, value in hours.items():
            print(f"  {name:12s} about {60 * value:6.1f} minutes for its three losses")
        # The second stage repeats one loss twice per network, about two thirds of the first.
        print(f"Estimated total: {sum(hours.values()):.1f} h for screening and {sum(hours.values()) * 2 / 3:.1f} h for the extra seeds")
        return
    if args.stage == "screen":
        jobs = [(name, loss, 0) for name in args.networks for loss in LOSSES]
    else:
        selection, _ = validation_halves(poisson_rows(args.data, "val"))
        chosen = choose_losses(args.output, load_examples(args.data, selection, args.device), args.networks, args.device)
        jobs = [(name, chosen[name], seed) for seed in (1, 2) for name in args.networks]
    for number, (name, loss, seed) in enumerate(jobs, 1):
        begin = time.monotonic()
        status = train_run(args.output / run_name(name, loss, seed), name, loss, seed, examples, steps=args.steps,
                           save_seconds=args.save_seconds, deadline=deadline, device=args.device)
        print(f"[{number}/{len(jobs)}] {run_name(name, loss, seed)}: {status} in {(time.monotonic() - begin) / 60:.1f} min", flush=True)
        if status == "paused":
            print("Time is up. Run the same command again to continue.", flush=True)
            return
    print(f"Stage {args.stage} is complete.", flush=True)


if __name__ == "__main__":
    main()
