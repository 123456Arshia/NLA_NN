"""Compare the network's starting guess with free and classical ones, on validation equations.

    python -m heat.evaluate --data data/heat --runs runs/seed0 runs/seed1 --output runs/report

Iterations decide whether the guess is good. Total time, with the network included, decides whether
it is worth using. Everything runs on one CPU thread. Every solve is checked with b - A x.
"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy import linalg

from heat.dataset import GROUPS, KEEP
from heat.equations import CHANGING, STEPS, Equation
from heat.model import WarmStart
from heat.solvers import AMG, DIRECT, Pod, cg, jacobi, jacobi_sweeps, true_residual

TOLS = (1e-2, 1e-4, 1e-6)
PATTERNS = 64


def timed(action, runs=3):
    action()
    samples = []
    for _ in range(runs):
        begin = time.perf_counter()
        result = action()
        samples.append(time.perf_counter() - begin)
    return float(np.median(samples)), result


def pod_basis(path: Path) -> np.ndarray:
    """Leading patterns of the training corrections, the same data the network learns from."""
    with np.load(path) as file:
        change = file["change"].astype(np.float64)
    X = change.reshape(len(change), -1)
    X = X / np.linalg.norm(X, axis=1, keepdims=True).clip(1e-30)
    size = X.shape[1]
    vectors = linalg.eigh(X.T @ X, subset_by_index=(size - PATTERNS, size - 1))[1]
    return np.asfortranarray(vectors)


def network(path: Path):
    state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    net = WarmStart(**state["settings"])
    net.load_state_dict(state["net"])
    net.eval()

    def guess(system, residual):
        top = system.diag.max()
        size = np.sqrt(np.mean(residual**2)) or 1.0
        arrays = (system.diag / top, system.right / top, system.down / top, residual.reshape(system.b.shape) / size)
        with torch.inference_mode():
            correction, _ = net(*(torch.from_numpy(a.astype(np.float32))[None, None] for a in arrays))
        return correction[0, 0].numpy().astype(np.float64).ravel() * (size / top)
    return guess


def measure(system, basis, nets) -> dict:
    A = system.matrix()
    b, previous, before = system.b.ravel(), system.previous.ravel(), system.before.ravel()
    precondition = jacobi(A)
    inverse = 1.0 / A.diagonal()
    starts = {
        "zero": lambda: None,
        "previous": lambda: previous,
        "extrapolated": lambda: 2 * previous - before,
        "sweeps": lambda: previous + jacobi_sweeps(A, inverse, b - A @ previous),
        "pod": lambda: previous + Pod(A, basis)(b - A @ previous),
    }
    for name, guess in nets.items():
        starts[name] = lambda guess=guess: previous + guess(system, b - A @ previous)
    energy = lambda v: float(np.sqrt(v @ (A @ v)))
    rows = {}
    for name, make in starts.items():
        cost, start = timed(make)
        runs = [cg(A, b, start, precondition, TOLS) for _ in range(3)]
        rows[name] = dict(cost=cost, error=energy(system.x.ravel() - (0 if start is None else start)) / max(energy(system.x.ravel() - previous), 1e-30))
        for tol in TOLS:
            rows[name][f"{tol:.0e}"] = dict(iterations=runs[0][tol][1], seconds=float(np.median([r[tol][0] for r in runs])),
                                            verified=true_residual(A, runs[0][tol][2], b) <= tol)
    setup, cycle = timed(lambda: AMG["classical"](A), 1)
    solve = [cg(A, b, previous, cycle, TOLS) for _ in range(3)]
    rows["multigrid"] = dict(cost=setup) | {f"{t:.0e}": dict(iterations=solve[0][t][1], seconds=float(np.median([s[t][0] for s in solve]))) for t in TOLS}
    setup, factor = timed(lambda: DIRECT["cholmod"](A), 1)
    rows["direct"] = dict(setup=setup, solve=timed(lambda: factor(b))[0])
    return rows


def interval(values, draws=4000) -> list[float]:
    values = np.asarray(values, dtype=float)
    index = np.random.default_rng(0).integers(0, len(values), (draws, len(values)))
    return [float(v) for v in np.percentile(values[index].mean(1), [2.5, 97.5])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--per-group", type=int, help="use fewer equations per difficulty")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    chosen = json.loads((args.data / f"val-{args.n}.json").read_text())["chosen"]
    if args.per_group:
        chosen = [c for g in GROUPS for c in [c for c in chosen if c[1] == g][: args.per_group]]
    basis = pod_basis(args.data / f"train-{args.n}.npz")
    nets = {f"network {run.name}": network(run) for run in args.runs}
    records = []
    for number, group, _ in chosen:
        equation = Equation("val", number, args.n)
        systems = equation.solve()
        for step in KEEP:
            records.append(dict(number=number, group=group, family=equation.family, step=step, changing=equation.family in CHANGING,
                                rows=measure(systems[step - 1], basis, nets)))
    (args.output / "records.json").write_text(json.dumps(records))
    (args.output / "report.md").write_text(report(records, list(nets)))
    print((args.output / "report.md").read_text())


def report(records, nets) -> str:
    """Means over equations. Each equation first averages its own time steps."""
    names = {"zero": "Zero", "previous": "Previous temperature", "extrapolated": "Extrapolated from two steps",
             "sweeps": "Previous + 12 Jacobi sweeps", "pod": f"Previous + POD, {PATTERNS} patterns"} | {n: n.capitalize() for n in nets}

    def per_equation(group, value):
        found = {}
        for r in records:
            if group in ("all", r["group"]):
                found.setdefault(r["number"], []).append(value(r))
        return np.array([np.mean(v) for v in found.values()])

    failed = sum(not r["rows"][s][f"{t:.0e}"]["verified"] for r in records for s in names for t in TOLS)
    lines = [f"{len({r['number'] for r in records})} validation equations, {len(records)} systems. {failed} solves failed the final check.", ""]
    for tol in (f"{t:.0e}" for t in TOLS):
        lines += [f"### Tolerance {tol}: mean Jacobi-CG iterations", "", "| Starting guess | Easy | Medium | Hard |", "|:--|--:|--:|--:|"]
        for key, label in names.items():
            lines.append(f"| {label} | " + " | ".join(f"{per_equation(g, lambda r: r['rows'][key][tol]['iterations']).mean():.1f}" for g in GROUPS) + " |")
        for net in nets:
            cells = []
            for g in GROUPS:
                rivals = {k: per_equation(g, lambda r: r["rows"][k][tol]["iterations"]) for k in ("previous", "extrapolated", "sweeps", "pod")}
                best = min(rivals, key=lambda k: rivals[k].mean())
                saved = rivals[best] - per_equation(g, lambda r: r["rows"][net][tol]["iterations"])
                low, high = interval(saved)
                cells.append(f"{saved.mean():+.1f} [{low:+.1f}, {high:+.1f}] vs {best}")
            lines.append(f"| *Saved by {net} against the best other guess, 95% interval* | " + " | ".join(cells) + " |")
        lines += ["", f"### Tolerance {tol}: mean total time in ms, one CPU thread", "", "| Method | Easy | Medium | Hard |", "|:--|--:|--:|--:|"]
        total = {label: (lambda r, key=key: r["rows"][key]["cost"] + r["rows"][key][tol]["seconds"]) for key, label in names.items()}
        total["Multigrid-CG from previous, new setup"] = lambda r: r["rows"]["multigrid"]["cost"] + r["rows"]["multigrid"][tol]["seconds"]
        # A fixed matrix is factorised once for all steps of its equation.
        total["Sparse Cholesky, reused while the matrix is fixed"] = lambda r: (
            r["rows"]["direct"]["setup"] / (1 if r["changing"] else STEPS) + r["rows"]["direct"]["solve"])
        for label, value in total.items():
            lines.append(f"| {label} | " + " | ".join(f"{1e3 * per_equation(g, value).mean():.2f}" for g in GROUPS) + " |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
