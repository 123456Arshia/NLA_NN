"""Predict whether a starting guess saves total time, from costs measured on small problems.

A start wins when the solver time it saves exceeds the time to make and check it:

    saving * zero_iterations * iteration_time > start_time + check_time

The saving comes from the digits rule or, for a local network, from the limit of
one iteration per hop. Times are a fixed cost plus a cost per unknown, and
iteration counts follow a power law. Both are fitted on small grids. The pilot
then times larger grids.
No trained network is involved. Networks contribute their real running time, and
a constructed error stands in for the accuracy they might reach.

    python -m eval.break_even --output reports/phase1/break_even.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
from scipy.fft import dstn
from scipy.optimize import nnls

from data.graph_loader import EQUILIBRATED, decode_solution, encode_system, sparse_matvec
from datasets import pde_operators as pde
from eval.error_study import pcg, preconditioner
from eval.local_limits import filter_response
from models.rgs import RecurrentGraphSolver

STEPS = 4
REACH = 2 * STEPS - 1  # Hops visible to the output after four message-passing steps.


@dataclass(frozen=True)
class PowerLaw:
    """value = scale * n ** exponent, fitted by least squares on logarithms."""
    scale: float
    exponent: float

    @classmethod
    def fit(cls, sizes, values) -> "PowerLaw":
        if len(set(sizes)) < 2 or min(values) <= 0:
            raise ValueError("A power law needs positive values at two or more sizes.")
        exponent, intercept = np.polyfit(np.log(sizes), np.log(values), 1)
        return cls(float(np.exp(intercept)), float(exponent))

    def __call__(self, n: float) -> float:
        return self.scale * n**self.exponent


@dataclass(frozen=True)
class LinearCost:
    """seconds = fixed + per_unknown * n, fitted for equal relative errors."""
    fixed: float
    per_unknown: float

    @classmethod
    def fit(cls, sizes, seconds) -> "LinearCost":
        if len(set(sizes)) < 2 or min(seconds) <= 0:
            raise ValueError("A cost needs positive times at two or more sizes.")
        sizes, seconds = np.asarray(sizes, dtype=float), np.asarray(seconds, dtype=float)
        fixed, slope = nnls(np.stack([1.0 / seconds, sizes / seconds], axis=1), np.ones(sizes.size))[0]
        return cls(float(fixed), float(slope))

    def __call__(self, n: float) -> float:
        return self.fixed + self.per_unknown * n


def digits_saving(relative_error: float, tol: float) -> float:
    """Share of iterations saved by a start whose residual and slow error have this relative size."""
    return min(max(math.log(relative_error) / math.log(tol), -1.0), 1.0)


def hop_saving(hops: int, zero_iterations: float) -> float:
    """Share of iterations that a hops-local start can save at one iteration per hop."""
    return min((hops + 1) / zero_iterations, 1.0)


def time_ratio(start_time: float, check_time: float, saving: float, zero_iterations: float, iteration_time: float) -> float:
    """Total time with the start over total time from zero. Below one, the start wins."""
    solve = zero_iterations * iteration_time
    return (start_time + check_time + (1.0 - saving) * solve) / solve


def repeated_solves_to_repay(one_off_time: float, saved_per_solve: float) -> float:
    """Solves needed before training or setup time is recovered. Infinite if nothing is saved."""
    return one_off_time / saved_per_solve if saved_per_solve > 0 else math.inf


class SpectralNetwork(torch.nn.Module):
    """Four Fourier layers of width 32 with 24 modes, the size NOWS reports for Poisson."""

    def __init__(self, width: int = 32, modes: int = 24, layers: int = 4):
        super().__init__()
        self.modes = modes
        self.lift, self.project = torch.nn.Conv2d(3, width, 1), torch.nn.Conv2d(width, 1, 1)
        self.local = torch.nn.ModuleList(torch.nn.Conv2d(width, width, 1) for _ in range(layers))
        self.weights = torch.nn.ParameterList(
            torch.randn(2, width, width, modes, modes, dtype=torch.cfloat) / width**2 for _ in range(layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lift(x)
        for local, weight in zip(self.local, self.weights):
            m = min(self.modes, x.shape[-1] // 2)
            spectrum = torch.fft.rfft2(x)
            out = torch.zeros_like(spectrum)
            out[..., :m, :m] = torch.einsum("bixy,ioxy->boxy", spectrum[..., :m, :m], weight[0][..., :m, :m])
            out[..., -m:, :m] = torch.einsum("bixy,ioxy->boxy", spectrum[..., -m:, :m], weight[1][..., :m, :m])
            x = torch.nn.functional.gelu(torch.fft.irfft2(out, s=x.shape[-2:]) + local(x))
        return self.project(x)


def median_time(action, repeats: int) -> float:
    action()
    samples = []
    for _ in range(repeats):
        begin = time.perf_counter()
        action()
        samples.append(time.perf_counter() - begin)
    return float(np.median(samples))


def smooth_load(side: int, seed: int) -> np.ndarray:
    """Random field with covariance (-lap + 49)^-2.5, a common operator-learning load."""
    mode = np.arange(1, side + 1)
    laplacian = np.pi**2 * (mode[:, None] ** 2 + mode[None, :] ** 2)
    noise = np.random.default_rng(seed).standard_normal((side, side))
    return dstn((laplacian + 49.0) ** -1.25 * noise, type=1, norm="ortho").ravel()


def start_makers(side: int, A) -> dict[str, dict]:
    """Every kind of start: how long it takes and how good a well-trained version could be."""
    n = side * side
    modes = {}
    for width in (8, 128):
        torch.manual_seed(0)
        network = RecurrentGraphSolver(5, 3, width, horizon=STEPS).double().eval()

        def predict(b, network=network):
            graph, operator = encode_system(A, b, EQUILIBRATED)
            with torch.no_grad():
                return decode_solution(graph, network(graph, None, graph.b, Aop=partial(sparse_matvec, operator))).numpy()

        modes[f"graph_network_{width}"] = dict(run=predict, kind="local")
    torch.manual_seed(0)
    spectral = SpectralNetwork().eval()
    grid = torch.linspace(0, 1, side)
    coordinates = torch.stack(torch.meshgrid(grid, grid, indexing="ij"))

    def operator_network(b):
        with torch.no_grad():
            field = torch.from_numpy(b.reshape(1, side, side) / np.linalg.norm(b)).float()
            return spectral(torch.cat([field, coordinates])[None]).double().numpy().ravel()

    for error in (0.05, 0.005):
        modes[f"operator_network_{error:g}"] = dict(run=operator_network, kind="global", error=error)
    # A free start with the accuracy of a previous time step.
    modes["previous_solution_0.05"] = dict(run=lambda b: np.zeros(n), kind="global", error=0.05)
    return modes


def constructed_start(kind: dict, A, b, x, side: int, seed: int) -> np.ndarray:
    """The start that an ideal local or an accurate global predictor would supply."""
    if kind["kind"] == "local":
        mode = np.arange(1, side + 1)
        variance = np.ones((side, side))
        response = filter_response(side, REACH, variance, -1)
        return dstn(response * dstn(b.reshape(side, side), type=1, norm="ortho"), type=1, norm="ortho").ravel()
    # A smooth relative error keeps the error's spectrum close to the solution's.
    points = pde.grid_points((side, side))
    rng = np.random.default_rng([seed, 5])
    wave = sum(rng.standard_normal() * np.cos(np.pi * (i * points[0] + j * points[1])) for i in range(3) for j in range(3)).ravel()
    error = x * wave
    return x + kind["error"] * np.linalg.norm(x) / np.linalg.norm(error) * error


def measure(side: int, name: str, tolerances, seeds: int, repeats: int) -> tuple[list[dict], dict]:
    """Time the zero start and every other start on one grid."""
    from scipy.sparse.linalg import splu

    A = pde.diffusion((side, side)) / (side + 1) ** 2
    apply = preconditioner(A, name)
    makers = start_makers(side, A)
    factor = splu(A.tocsc())
    loads = [smooth_load(side, seed) for seed in range(seeds)]
    zero = np.zeros(side * side)
    make = {label: 0.0 if label.startswith("previous") else median_time(lambda: maker["run"](loads[0]), repeats)
            for label, maker in makers.items()}
    check = median_time(lambda: np.linalg.norm(loads[0] - A @ zero), 5 * repeats)
    rows, costs = [], dict(n=side * side, make=make, check=check, iterations={}, iteration_time=[])
    for tol in tolerances:
        counts = {label: [] for label in ("zero", *makers)}
        times = {label: [] for label in ("zero", *makers)}
        for seed, b in enumerate(loads):
            x = factor.solve(b)
            starts = {"zero": zero} | {label: constructed_start(maker, A, b, x, side, seed) for label, maker in makers.items()}
            for _ in range(repeats):
                for label, start in starts.items():
                    begin = time.perf_counter()
                    history = pcg(A, b, start, apply, tol=tol, maxiter=40 * side)[1]
                    times[label].append(time.perf_counter() - begin)
                    counts[label].append(len(history) - 1)
        base, iterations = float(np.median(times["zero"])), float(np.median(counts["zero"]))
        costs["iterations"][tol] = iterations
        costs["iteration_time"].append(base / iterations)
        for label, maker in makers.items():
            extra = 0.0 if label.startswith("previous") else check
            total = make[label] + extra + float(np.median(times[label]))
            rows.append(dict(side=side, n=side * side, preconditioner=name, tol=tol, start=label, kind=maker["kind"],
                             error=maker.get("error", ""), zero_iterations=iterations, iterations=float(np.median(counts[label])),
                             start_ms=1e3 * make[label], zero_ms=1e3 * base, actual_ratio=total / base))
    costs["iteration_time"] = float(np.median(costs["iteration_time"]))
    return rows, costs


def predict(rows: list[dict], costs: list[dict], tolerances) -> None:
    """Add the predicted ratio to each row, using only the small-grid costs."""
    sizes = [c["n"] for c in costs]
    iteration = LinearCost.fit(sizes, [c["iteration_time"] for c in costs])
    check = LinearCost.fit(sizes, [c["check"] for c in costs])
    counts = {tol: PowerLaw.fit(sizes, [c["iterations"][tol] for c in costs]) for tol in tolerances}
    make = {label: LinearCost.fit(sizes, [c["make"][label] for c in costs])
            for label in costs[0]["make"] if not label.startswith("previous")}
    for row in rows:
        n, zero = row["n"], counts[row["tol"]](row["n"])
        saving = hop_saving(REACH, zero) if row["kind"] == "local" else digits_saving(row["error"], row["tol"])
        free = row["start"] not in make
        row["predicted_ratio"] = time_ratio(0.0 if free else make[row["start"]](n), 0.0 if free else check(n), saving, zero, iteration(n))


def summarise(rows: list[dict], margin: float = 0.1) -> dict:
    """Share of clear wins and losses with the right prediction."""
    clear = [r for r in rows if abs(r["actual_ratio"] - 1) > margin]
    right = [r for r in clear if (r["actual_ratio"] < 1) == (r["predicted_ratio"] < 1)]
    gap = [abs(math.log2(r["predicted_ratio"] / r["actual_ratio"])) for r in rows]
    return dict(cases=len(rows), clear=len(clear), clear_wins=sum(r["actual_ratio"] < 1 for r in clear), right=len(right),
                median_error_factor=round(2 ** float(np.median(gap)), 3))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", type=int, nargs="+", default=[32, 48, 64])
    parser.add_argument("--test", type=int, nargs="+", default=[128, 192])
    parser.add_argument("--preconditioners", nargs="+", default=["jacobi", "amg"])
    parser.add_argument("--tolerances", type=float, nargs="+", default=[1e-4, 1e-8])
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = []
    for name in args.preconditioners:
        fitted = [measure(side, name, args.tolerances, args.seeds, args.repeats)[1] for side in args.fit]
        rows = [row for side in args.test for row in measure(side, name, args.tolerances, args.seeds, args.repeats)[0]]
        predict(rows, fitted, args.tolerances)
        results += rows
    for r in results:
        print(f"{r['side']:4d} {r['preconditioner']:6s} {r['tol']:.0e} {r['start']:24s} start {r['start_ms']:8.1f} ms  solve {r['zero_ms']:7.1f} ms"
              f"  iterations {r['zero_iterations']:.0f}->{r['iterations']:.0f}  ratio {r['actual_ratio']:8.2f}  predicted {r['predicted_ratio']:8.2f}")
    print(summarise(results))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, list(results[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in results)


if __name__ == "__main__":
    main()
