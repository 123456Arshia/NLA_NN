"""Time classical and learned warm starts with the same Krylov solver settings."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from bench_solvers import jacobi_inverse, jacobi_operator, normalized_residual, solve_krylov
from data.graph_loader import LEGACY, decode_solution, encode_system
from eval.eval_rgs import adapt_node_features, apply_edge_mode, move_graph_to_device
from models import RecurrentGraphSolver


@dataclass(frozen=True)
class RGSWarmStart:
    model: RecurrentGraphSolver
    device: torch.device
    node_dim: int
    edge_mode: str
    encoding: str = LEGACY

    @classmethod
    def from_checkpoint(
        cls,
        path: Path,
        *,
        horizon: int | None = None,
        device: str | torch.device = "cpu",
        edge_mode: str = "dir",
    ) -> RGSWarmStart:
        device = torch.device(device)
        if edge_mode not in ("dir", "sym"):
            raise ValueError(f"Unknown edge mode: {edge_mode}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        weights = checkpoint.get("model", checkpoint)
        hidden_dim = weights["head.0.weight"].shape[1]
        edge_dim = 3
        node_dim = weights["msg_mlp.0.weight"].shape[1] - hidden_dim - 2 - edge_dim
        stored_horizon = weights["alpha"].numel()
        # Newer checkpoints record how many of the stored steps were trained.
        trained_horizon = checkpoint.get("trained_horizon", stored_horizon)
        if horizon is None:
            horizon = trained_horizon
        if not 1 <= horizon <= trained_horizon:
            raise ValueError(f"horizon must be between 1 and {trained_horizon} for this checkpoint")

        model = RecurrentGraphSolver(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            horizon=stored_horizon,
            use_gru="gru.weight_ih" in weights,
        ).to(device=device, dtype=torch.float64)
        model.load_state_dict(weights)
        model.horizon = horizon
        model.eval()
        return cls(model, device, node_dim, edge_mode, checkpoint.get("encoding", LEGACY))

    def propose(self, A: sparse.csr_matrix, b: np.ndarray) -> tuple[np.ndarray, float, float]:
        start = time.perf_counter_ns()
        graph, operator = encode_system(A, b, self.encoding)
        graph = move_graph_to_device(graph, self.device)
        graph = apply_edge_mode(graph, self.edge_mode)
        graph = adapt_node_features(graph, self.node_dim)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        graph_ready = time.perf_counter_ns()
        with torch.inference_mode():
            x = decode_solution(graph, self.model(graph, operator, graph.b)).cpu().numpy()
        done = time.perf_counter_ns()
        return x, (graph_ready - start) / 1e6, (done - graph_ready) / 1e6


@dataclass(frozen=True)
class TimingObservation:
    method: str
    solver: str
    repeat: int
    iterations: int
    exit_code: int
    converged: bool
    initial_residual: float
    residual: float
    relative_forward_error: float | None
    proposal_residual: float | None
    used_rgs: bool
    graph_ms: float
    inference_ms: float
    solver_ms: float
    total_ms: float


def measure_case(
    A: sparse.csr_matrix,
    b: np.ndarray,
    *,
    spd: bool,
    warm_start: RGSWarmStart | None = None,
    repeats: int = 3,
    warmups: int = 1,
    tol: float = 1e-8,
    maxiter: int | None = None,
    restart: int = 50,
    fallback_ratio: float = 0.85,
    x_true: np.ndarray | None = None,
) -> list[TimingObservation]:
    """Run interleaved trials for one loaded matrix and RHS.

    A trial includes per-solve initialization, preconditioner construction, the
    Krylov call, and the final relative residual check. Input and checkpoint
    loading and the forward-error diagnostic happen outside the measured interval.
    """
    A = sparse.csr_matrix(A)
    b = np.asarray(b)
    if b.ndim != 1 or A.shape != (b.size, b.size) or not b.size:
        raise ValueError("Expected a non-empty square matrix and a matching RHS vector")
    if np.iscomplexobj(A.data) or np.iscomplexobj(b):
        raise ValueError("The benchmark expects real matrices and RHS vectors")
    A = A.astype(np.float64, copy=False)
    b = b.astype(np.float64, copy=False)
    if not np.isfinite(A.data).all() or not np.isfinite(b).all():
        raise ValueError("The matrix and RHS must contain only finite values")
    if repeats < 1 or warmups < 0:
        raise ValueError("repeats must be positive and warmups cannot be negative")
    if (maxiter is not None and maxiter < 1) or restart < 1:
        raise ValueError("maxiter and restart must be positive")
    if not math.isfinite(tol) or tol <= 0 or not 0 < fallback_ratio <= 1:
        raise ValueError("tol must be positive and fallback_ratio must be in (0, 1]")
    if x_true is not None:
        x_true = np.asarray(x_true, dtype=np.float64)
        if x_true.shape != b.shape or not np.isfinite(x_true).all():
            raise ValueError("x_true must be finite and have the same shape as b")

    solver = "cg" if spd else "gmres"
    methods = ["zero", "jacobi_preconditioned", "jacobi_warm"]
    if warm_start is not None:
        methods.append("rgs_guarded")

    observations = []
    for trial in range(warmups + repeats):
        repeat = trial - warmups
        # Rotate methods to avoid assigning the same position to each one.
        offset = trial % len(methods)
        for method in methods[offset:] + methods[:offset]:
            observation = _measure_trial(
                A,
                b,
                x_true=x_true,
                method=method,
                solver=solver,
                repeat=repeat,
                warm_start=warm_start,
                fallback_ratio=fallback_ratio,
                tol=tol,
                maxiter=maxiter,
                restart=restart,
            )
            if repeat >= 0:
                observations.append(observation)
    return observations


def _measure_trial(
    A: sparse.csr_matrix,
    b: np.ndarray,
    *,
    x_true: np.ndarray | None,
    method: str,
    solver: str,
    repeat: int,
    warm_start: RGSWarmStart | None,
    fallback_ratio: float,
    tol: float,
    maxiter: int | None,
    restart: int,
) -> TimingObservation:
    start = time.perf_counter_ns()
    preconditioner = None
    init = None
    initial_residual = None
    proposal_residual = None
    used_rgs = False
    graph_ms = 0.0
    inference_ms = 0.0
    if method != "zero":
        inverse = jacobi_inverse(A)
        preconditioner = jacobi_operator(A, inverse)
        if method in ("jacobi_warm", "rgs_guarded"):
            init = inverse * b
    if method == "rgs_guarded" and warm_start is not None:
        candidate, graph_ms, inference_ms = warm_start.propose(A, b)
        proposal_residual = normalized_residual(A, candidate, b)
        initial_residual = normalized_residual(A, init, b)
        used_rgs = math.isfinite(proposal_residual) and proposal_residual <= fallback_ratio * initial_residual
        if used_rgs:
            init = candidate
            initial_residual = proposal_residual

    result = solve_krylov(
        A, b, method=solver, init=init, M=preconditioner, tol=tol, maxiter=maxiter, restart=restart
    )
    total_ms = (time.perf_counter_ns() - start) / 1e6
    if initial_residual is None:
        if init is None:
            initial_residual = 1.0 if np.linalg.norm(b) else 0.0
        else:
            initial_residual = normalized_residual(A, init, b)
    forward_error = None
    if x_true is not None:
        distance = np.linalg.norm(result.solution - x_true)
        denominator = np.linalg.norm(x_true)
        forward_error = float(distance / denominator if denominator else distance)
    return TimingObservation(
        method=method,
        solver=solver,
        repeat=repeat,
        iterations=result.iterations,
        exit_code=result.exit_code,
        converged=result.converged,
        initial_residual=initial_residual,
        residual=result.residual,
        relative_forward_error=forward_error,
        proposal_residual=proposal_residual,
        used_rgs=used_rgs,
        graph_ms=graph_ms,
        inference_ms=inference_ms,
        solver_ms=result.wall_ms,
        total_ms=total_ms,
    )
