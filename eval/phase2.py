"""Compare the trained Phase 2 networks with classical starts and solvers.

Quality and iterations use every load. Times use one load per matrix, on one
CPU thread and, when there is one, on the GPU. docs/phase2.md states the rules.

    python -m eval.phase2 --data dataset_root --runs runs/phase2
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy import linalg, sparse
from scipy.fft import dstn, idstn
from scipy.sparse import linalg as spla

from datasets.build_dataset import SEED, Factor
from datasets.families import FAMILIES, LOADS, make_load
from datasets.io_utils import load_matrix
from eval.error_study import aggregation, pcg, preconditioner
from models.starts import NETWORKS, prepare, propose
from train.phase2 import (CG_LIMIT, TOLERANCES, Example, cg_residuals, iteration_counts, load_examples, load_network,
                          losses_for, make_example, poisson_rows, run_name, save_atomically, validation_halves)

SEEDS = (0, 1, 2)
LARGE = (16000, 24000, 40000)
LARGE_LIMIT = 4000
BEATS_JACOBI = 0.9
POD_MODES, POD_GRID = 64, 65


# Problems ------------------------------------------------------------------

def large_problems(count: int) -> list[dict]:
    """2D Poisson grids several times larger than any training grid, with exact solutions."""
    problems, attempt = [], 0
    while len(problems) < count:
        rng = np.random.default_rng([SEED, 77, attempt])
        attempt += 1
        problem = FAMILIES["poisson"](rng, LARGE[len(problems) % len(LARGE)], "val")
        if len(problem.parameters["shape"]) != 2:
            continue
        factor = Factor(problem.A)
        B = np.stack([make_load(kind, problem, rng) for kind in LOADS], axis=1)
        problems.append(dict(name=f"large-{len(problems)}", A=problem.A, B=B, X=np.stack([factor.solve(b) for b in B.T], axis=1),
                             shape=problem.parameters["shape"]))
    return problems


def stored_problems(data: Path, rows: list[dict]) -> list[dict]:
    return [dict(name=row["path"], A=load_matrix(Path(data) / row["path"]), B=np.load(Path(data) / row["path"] / "b.npy"),
                 X=np.load(Path(data) / row["path"] / "x_true.npy"), shape=row["shape"]) for row in rows]


# Classical starts, on the scaled system --------------------------------------

def interpolation(count: int, points: int) -> sparse.csr_matrix:
    """Linear interpolation from an even grid that includes the boundary to count interior points."""
    position = np.arange(1, count + 1) / (count + 1) * (points - 1)
    left = np.minimum(position.astype(int), points - 2)
    right = position - left
    rows = np.repeat(np.arange(count), 2)
    return sparse.csr_matrix((np.stack([1 - right, right], axis=1).ravel(), (rows, np.stack([left, left + 1], axis=1).ravel())), shape=(count, points))


def pod_basis(examples: list[Example]) -> np.ndarray:
    """Main patterns of the training solutions on one reference grid. The same information, without a network."""
    columns = []
    for example in examples:
        rows, cols = example.system.shape
        padded = np.zeros((example.solution.shape[1], rows + 2, cols + 2))
        padded[:, 1:-1, 1:-1] = example.solution.T.double().cpu().numpy().reshape(-1, rows, cols)
        grid = np.linspace(0, 1, POD_GRID)
        for axis, n in ((1, rows), (2, cols)):
            position = grid * (n + 1)
            left = np.minimum(position.astype(int), n)
            share = (position - left).reshape((-1, 1) if axis == 1 else (1, -1))
            padded = np.take(padded, left, axis=axis) * (1 - share) + np.take(padded, left + 1, axis=axis) * share
        flat = padded.reshape(len(padded), -1)
        columns.append(flat / np.linalg.norm(flat, axis=1, keepdims=True))
    snapshots = np.concatenate(columns).T
    # Eigenvectors of the grid-sized Gram matrix are cheaper than a full singular value decomposition.
    vectors = linalg.eigh(snapshots @ snapshots.T, subset_by_index=[len(snapshots) - POD_MODES, len(snapshots) - 1])[1]
    return vectors.T.reshape(POD_MODES, POD_GRID, POD_GRID)


def classical_starts(basis: np.ndarray):
    """Each start takes the scaled matrix, one load and the grid shape."""
    def sweeps(A, b, shape):
        x = b.copy()
        for _ in range(11):
            x = x + 0.9 * (b - A @ x)
        return x

    def coarse(A, b, shape):
        P = aggregation(A)
        return P @ spla.spsolve(sparse.csc_matrix(P.T @ A @ P), P.T @ b)

    def pod(A, b, shape):
        left, right = interpolation(shape[0], basis.shape[1]), interpolation(shape[1], basis.shape[2])
        V = np.stack([(left @ mode @ right.T).ravel() for mode in basis], axis=1)
        V = linalg.qr(V, mode="economic")[0]
        return V @ linalg.solve(V.T @ (A @ V), V.T @ b, assume_a="pos")

    return {"zero": lambda A, b, shape: np.zeros_like(b), "jacobi": lambda A, b, shape: b.copy(), "sweeps_12": sweeps,
            "coarse_solve": coarse, "pod_64": pod}


# Measurements ----------------------------------------------------------------

@torch.no_grad()
def quality(example: Example, guess: torch.Tensor, limit: int) -> dict[str, np.ndarray]:
    residual = example.system.b - example.system.apply(guess)
    error = ((example.solution - guess) * residual).sum(0).clamp_min(0) / (example.solution * example.system.b).sum(0)
    history = cg_residuals(example.system, guess, TOLERANCES[-1], limit)
    return dict(residual=residual.norm(dim=0).cpu().numpy(), energy_error=error.sqrt().cpu().numpy(),
                **{f"iterations_{tol:.0e}": iteration_counts(history, tol) for tol in TOLERANCES})


def quality_rows(start: str, network, examples: list[Example], group: str, limit: int, classical=None) -> list[dict]:
    rows = []
    for example in examples:
        if classical is None:
            with torch.no_grad():
                guess = propose(network, example.system)[0]
        else:
            A = sparse.csr_matrix((example.system.A.values().double().cpu().numpy(), example.system.A.col_indices().cpu().numpy(),
                                   example.system.A.crow_indices().cpu().numpy()), shape=example.system.A.shape)
            loads = example.system.b.double().cpu().numpy()
            guess = torch.as_tensor(np.stack([classical(A, b, example.system.shape) for b in loads.T], axis=1),
                                    dtype=example.system.b.dtype, device=example.system.b.device)
        values = quality(example, guess, limit)
        for column in range(example.system.b.shape[1]):
            rows.append(dict(start=start, group=group, matrix=example.name, unknowns=example.unknowns, load=LOADS[column], column=column,
                             **{key: float(value[column]) for key, value in values.items()}))
    return rows


def median_seconds(action, repeats: int, synchronise=lambda: None):
    samples = []
    for _ in range(repeats):
        synchronise()
        begin = time.perf_counter()
        result = action()
        synchronise()
        samples.append(time.perf_counter() - begin)
    return float(np.median(samples)), result


def cpu_times(problem: dict, networks: dict, starts: dict, tol: float, repeats: int) -> list[dict]:
    """Total time for one load on one CPU thread, from the original matrix to a solution at the tolerance."""
    A, b, shape = problem["A"], problem["B"][:, 0], problem["shape"]
    limit = LARGE_LIMIT

    def solve_from(make):
        begin = time.perf_counter()
        scaled, load, guess = make()
        ready = time.perf_counter() - begin
        history = pcg(scaled, load, guess, lambda r: r, tol=tol, maxiter=limit)[1]
        return ready, len(history) - 1, history[-1] <= tol

    def scale_system():
        from data.graph_loader import symmetric_scale
        scale = symmetric_scale(A)
        load = scale * b
        return sparse.csr_matrix(sparse.diags(scale) @ A @ sparse.diags(scale)), load / np.linalg.norm(load)

    def classical(start):
        def make():
            scaled, load = scale_system()
            return scaled, load, start(scaled, load, shape)
        return make

    def learned(network):
        def make():
            scaled, load = scale_system()
            system, _, _ = prepare(A, b, shape=shape, hierarchy=network.needs_levels)
            with torch.no_grad():
                return scaled, load, propose(network, system)[0].double().numpy().ravel()
        return make

    rows = []
    for name, make in [(n, classical(s)) for n, s in starts.items()] + [(n, learned(m)) for n, m in networks.items()]:
        make()
        total, (ready, iterations, reached) = median_seconds(lambda: solve_from(make), repeats)
        rows.append(dict(device="cpu", method=name, total_ms=1e3 * total, start_ms=1e3 * ready, iterations=iterations, reached=bool(reached)))

    def multigrid():
        scaled, load = scale_system()
        history = pcg(scaled, load, np.zeros_like(load), preconditioner(scaled, "amg"), tol=tol, maxiter=200)[1]
        return len(history) - 1, history[-1] <= tol

    def direct():
        x = spla.splu(A.tocsc()).solve(b)
        return 0, np.linalg.norm(b - A @ x) <= tol * np.linalg.norm(b)

    angles = [np.pi * np.arange(1, n + 1) / (n + 1) for n in shape]
    reaction = float(A.diagonal()[0] - sum(2.0 * (n + 1) ** 2 for n in shape))
    symbol = sum((n + 1) ** 2 * (2 - 2 * np.cos(a)).reshape([-1 if d == axis else 1 for d in range(2)])
                 for axis, (n, a) in enumerate(zip(shape, angles))) + reaction

    def sine():
        x = idstn(dstn(b.reshape(shape), type=1) / symbol, type=1).ravel()
        return 0, np.linalg.norm(b - A @ x) <= tol * np.linalg.norm(b)

    for name, action in (("multigrid_cg", multigrid), ("sparse_direct", direct), ("sine_transform", sine)):
        action()
        total, (iterations, reached) = median_seconds(action, repeats)
        rows.append(dict(device="cpu", method=name, total_ms=1e3 * total, start_ms=float("nan"), iterations=iterations, reached=bool(reached)))
    return rows


def gpu_times(problem: dict, networks: dict, tol: float, repeats: int, device: str) -> list[dict]:
    """The same comparison with both the network and CG on the GPU, including transfers from the CPU."""
    A, b, shape = problem["A"], problem["B"][:, 0], problem["shape"]
    synchronise = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)
    rows = []
    for name, network in [("zero", None), *networks.items()]:
        def run():
            begin = time.perf_counter()
            system, _, _ = prepare(A, b, shape=shape, hierarchy=network is not None and network.needs_levels, device=device)
            with torch.no_grad():
                guess = torch.zeros_like(system.b) if network is None else propose(network, system)[0]
                synchronise()
                ready = time.perf_counter() - begin
                history = cg_residuals(system, guess, tol, LARGE_LIMIT)
            return ready, len(history) - 1, float(history[-1][0]) <= tol
        run()
        total, (ready, iterations, reached) = median_seconds(run, repeats, synchronise)
        rows.append(dict(device="gpu", method=name, total_ms=1e3 * total, start_ms=1e3 * ready, iterations=iterations, reached=bool(reached)))
    return rows


# Report ----------------------------------------------------------------------

def per_matrix(rows: list[dict], value) -> dict[str, float]:
    """Average a value over the loads of each matrix, so that every matrix counts once."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["matrix"]].append(value(row))
    return {matrix: float(np.mean(values)) for matrix, values in groups.items()}


def interval(values, draws: int = 10000) -> tuple[float, float]:
    """95% interval for a mean, resampling matrices."""
    values = np.asarray(values, dtype=float)
    picks = np.random.default_rng(0).integers(values.size, size=(draws, values.size))
    low, high = np.quantile(values[picks].mean(axis=1), [0.025, 0.975])
    return float(low), float(high)


def summarise(rows: list[dict], group: str) -> dict[str, dict]:
    """One line per start: how good its guesses are and what they save."""
    chosen = [r for r in rows if r["group"] == group]
    zero = {(r["matrix"], r["column"]): r for r in chosen if r["start"] == "zero"}
    jacobi = {(r["matrix"], r["column"]): r for r in chosen if r["start"] == "jacobi"}
    summary = {}
    for start in dict.fromkeys(r["start"] for r in chosen):
        own = [r for r in chosen if r["start"] == start]
        entry = dict(median_residual=float(np.median([r["residual"] for r in own])),
                     median_energy_error=float(np.median([r["energy_error"] for r in own])),
                     beats_jacobi=float(np.mean([r["residual"] < jacobi[r["matrix"], r["column"]]["residual"] for r in own])))
        for tol in TOLERANCES:
            key = f"iterations_{tol:.0e}"
            saved = per_matrix(own, lambda r: 1 - r[key] / zero[r["matrix"], r["column"]][key])
            entry[f"saved_{tol:.0e}"] = float(np.mean(list(saved.values())))
            entry[f"interval_{tol:.0e}"] = interval(list(saved.values()))
            entry[f"iterations_saved_{tol:.0e}"] = float(np.mean([zero[r["matrix"], r["column"]][key] - r[key] for r in own]))
        summary[start] = entry
    return summary


def time_table(times: list[dict], group: str, device: str, tol: float) -> dict[str, dict]:
    """Median total time of each method over matrices, relative to a zero start on the same device."""
    chosen = [r for r in times if (r["group"], r["device"], r["tol"]) == (group, device, tol)]
    base = {r["matrix"]: r["total_ms"] for r in chosen if r["method"] == "zero"}
    table = {}
    for method in dict.fromkeys(r["method"] for r in chosen):
        own = [r for r in chosen if r["method"] == method]
        table[method] = dict(ratio=float(np.median([r["total_ms"] / base[r["matrix"]] for r in own])),
                             total_ms=float(np.median([r["total_ms"] for r in own])),
                             start_ms=float(np.median([r["start_ms"] for r in own])), reached=all(r["reached"] for r in own))
    return table


def verdicts(summary: dict[str, dict], chosen: dict[str, str]) -> dict:
    """Apply the rules fixed in docs/phase2.md."""
    gate, spread = {}, {}
    for name, loss in chosen.items():
        runs = [summary[run_name(name, loss, seed)] for seed in SEEDS if run_name(name, loss, seed) in summary]
        gate[name] = dict(seeds=len(runs), beats_jacobi=[round(r["beats_jacobi"], 3) for r in runs],
                          passed=len(runs) == len(SEEDS) and all(r["beats_jacobi"] >= BEATS_JACOBI for r in runs))
        if len(runs) > 1:
            spread[name] = float(np.std([r["saved_1e-08"] for r in runs], ddof=1))
    return dict(gate=gate, any_passed=any(g["passed"] for g in gate.values()), seed_spread_of_saving=spread)


def write_report(folder: Path, summary, times, chosen, decision, machine: dict) -> Path:
    percent = lambda v: "n/a" if v != v else f"{100 * v:.1f}%"
    lines = ["# Phase 2 results", "", f"Run on {machine['gpu'] or 'CPU only'}. The rules are in `docs/phase2.md`.", "",
             "## Gate: does the network beat the Jacobi start on unseen matrices?", "",
             "| Network | Chosen loss | Share of loads with a smaller residual, per seed | Passed |", "|:--|:--|:--|:--|"]
    for name, entry in decision["gate"].items():
        lines.append(f"| {name} | {chosen[name]} | {', '.join(percent(v) for v in entry['beats_jacobi']) or 'not trained'} | "
                     f"{'yes' if entry['passed'] else 'no' if entry['seeds'] == len(SEEDS) else 'not finished'} |")
    for group, title in (("report", "Unseen matrices of the training sizes"), ("large", "Unseen matrices several times larger")):
        if not summary.get(group):
            continue
        lines += ["", f"## Guess quality: {title.lower()}", "",
                  "Savings are shares of Jacobi-CG iterations against a zero start. Brackets are 95% intervals over matrices.", "",
                  "| Start | Median residual | Median energy error | Saved at 1e-4 | Saved at 1e-8 |", "|:--|--:|--:|:--|:--|"]
        for start, e in summary[group].items():
            cells = [f"{percent(e[f'saved_{t:.0e}'])} [{percent(e[f'interval_{t:.0e}'][0])}, {percent(e[f'interval_{t:.0e}'][1])}]" for t in TOLERANCES]
            lines.append(f"| {start} | {e['median_residual']:.3g} | {e['median_energy_error']:.3g} | {cells[0]} | {cells[1]} |")
        for device in ("cpu", "gpu"):
            for tol in TOLERANCES:
                table = time_table(times, group, device, tol)
                if table:
                    label = "one CPU thread" if device == "cpu" else "GPU"
                    lines += ["", f"### Total time on {label}, tolerance {tol:.0e}: {title.lower()}", "",
                              "| Method | Time relative to a zero start | Total | Making the guess | Always converged |", "|:--|--:|--:|--:|:--|"]
                    for method, e in sorted(table.items(), key=lambda item: item[1]["ratio"]):
                        made = "" if math.isnan(e["start_ms"]) else f"{e['start_ms']:.1f} ms"
                        lines.append(f"| {method} | {e['ratio']:.2f} | {e['total_ms']:.1f} ms | {made} | {'yes' if e['reached'] else 'NO'} |")
    path = folder / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()} for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--large", type=int, default=6, help="Number of larger grids")
    parser.add_argument("--timed", type=int, default=9, help="Report matrices to time, spread over their sizes")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    runs = {folder.name: folder for folder in sorted(args.runs.iterdir()) if (folder / "done.json").exists()}
    if not runs:
        parser.error(f"No finished runs in {args.runs}.")
    chosen_path = args.runs / "chosen_losses.json"
    trained = [name for name in NETWORKS if any(run_name(name, loss, 0) in runs for loss in losses_for(name))]
    chosen = json.loads(chosen_path.read_text())["chosen"] if chosen_path.exists() else {}
    for name in trained:  # Before the selection has run, report whatever has been trained.
        chosen.setdefault(name, next(loss for loss in ("energy", *losses_for(name)) if run_name(name, loss, 0) in runs))
    folder = args.runs / "report"
    folder.mkdir(exist_ok=True)

    _, report_rows = validation_halves(poisson_rows(args.data, "val"))
    large = large_problems(args.large)
    groups = {"report": (load_examples(args.data, report_rows, args.device), CG_LIMIT),
              "large": ([make_example(p["A"], p["B"], p["X"], p["shape"], p["name"], args.device) for p in large], LARGE_LIMIT)}
    starts = classical_starts(pod_basis(load_examples(args.data, poisson_rows(args.data, "train"), "cpu")))
    networks = {name: load_network(path, args.device) for name, path in runs.items()}
    rows = []
    for group, (examples, limit) in groups.items():
        if examples:
            for name, start in starts.items():
                rows += quality_rows(name, None, examples, group, limit, classical=start)
            for name, network in networks.items():
                rows += quality_rows(name, network, examples, group, limit)
        print(f"Measured guesses on the {group} matrices", flush=True)
    write_csv(folder / "quality.csv", rows)
    summary = {group: summarise(rows, group) for group, (examples, _) in groups.items() if examples}

    by_size = sorted(stored_problems(args.data, report_rows), key=lambda p: p["A"].shape[0])
    picked = [by_size[i] for i in sorted({int(round(v)) for v in np.linspace(0, len(by_size) - 1, min(args.timed, len(by_size)))})]
    timed = {name: run_name(name, chosen[name], 0) for name in trained if run_name(name, chosen[name], 0) in runs}
    threads = torch.get_num_threads()
    times = []
    for group, problems in (("report", picked), ("large", large)):
        for problem in problems:
            for tol in TOLERANCES:
                torch.set_num_threads(1)
                measured = cpu_times(problem, {k: load_network(runs[v]) for k, v in timed.items()}, starts, tol, args.repeats)
                torch.set_num_threads(threads)
                if args.device.startswith("cuda"):
                    measured += gpu_times(problem, {k: networks[v] for k, v in timed.items()}, tol, args.repeats, args.device)
                times += [dict(group=group, matrix=problem["name"], unknowns=problem["A"].shape[0], tol=tol, **row) for row in measured]
        print(f"Timed the {group} matrices", flush=True)
    write_csv(folder / "times.csv", times)
    decision = verdicts(summary["report"], {name: chosen[name] for name in trained})
    machine = dict(gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None, torch=torch.__version__)
    save_atomically(dict(machine=machine, chosen=chosen, decision=decision, summary=summary), folder / "summary.json")
    print(f"Report: {write_report(folder, summary, times, chosen, decision, machine)}")


if __name__ == "__main__":
    main()
