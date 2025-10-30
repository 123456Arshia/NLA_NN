"""
Minimal Modified Nodal Analysis (MNA) generator for RLC networks.

We restrict ourselves to resistors and independent voltage sources for the
initial skeleton.  The resulting matrix has the standard saddle-point form:

    [ G  B ]
    [ Bᵀ 0 ]

where ``G`` is the nodal conductance matrix and ``B`` encodes voltage-source
connections.  Random networks are produced with bounded degree to avoid
pathological graph structures.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import sparse

from . import io_utils
from .qa_checks import baseline_iters, compute_matrix_metrics, residual_ok


@dataclass
class CircuitConfig:
    num_nodes: int
    num_resistors: int
    num_voltage_sources: int
    r_bounds: Tuple[float, float] = (1e-3, 1e3)


def build_random_circuit(config: CircuitConfig, rng: np.random.Generator) -> Tuple[sparse.csr_matrix, Dict[str, object]]:
    """
    Generate an MNA matrix for a random resistor + voltage-source network.
    """
    if config.num_nodes < 2:
        raise ValueError("Need at least 2 nodes (including reference).")
    n_nodes = config.num_nodes - 1  # exclude reference node
    m_vs = config.num_voltage_sources

    # Conductance matrix
    G = sparse.lil_matrix((n_nodes, n_nodes), dtype=float)

    edges = _sample_edges(config.num_nodes - 1, config.num_resistors, rng)
    resistances = np.exp(rng.uniform(np.log(config.r_bounds[0]), np.log(config.r_bounds[1]), size=len(edges)))

    for (u, v), R in zip(edges, resistances):
        g = 1.0 / R
        if u != 0:
            ui = u - 1
            G[ui, ui] += g
        if v != 0:
            vi = v - 1
            G[vi, vi] += g
        if u != 0 and v != 0:
            ui = u - 1
            vi = v - 1
            G[ui, vi] -= g
            G[vi, ui] -= g

    # Voltage source incidence matrix
    B = sparse.lil_matrix((n_nodes, m_vs), dtype=float)
    vs_edges = _sample_edges(config.num_nodes - 1, m_vs, rng)
    for k, (u, v) in enumerate(vs_edges):
        if u != 0:
            B[u - 1, k] = 1.0
        if v != 0:
            B[v - 1, k] = -1.0

    G_csr = G.tocsr()
    B_csr = B.tocsr()

    top = sparse.hstack([G_csr, B_csr])
    bottom = sparse.hstack([B_csr.transpose(), sparse.csr_matrix((m_vs, m_vs))])
    A = sparse.vstack([top, bottom], format="csr")

    stats = _circuit_stats(config.num_nodes, edges, vs_edges, G_csr)
    return A, stats


def _sample_edges(num_nonref_nodes: int, count: int, rng: np.random.Generator):
    """
    Sample edges with bounded degree (approximate) by rejecting duplicates.
    Nodes are indexed with 0 as reference.
    """
    edges = []
    attempts = 0
    while len(edges) < count and attempts < count * 10:
        u = rng.integers(0, num_nonref_nodes + 1)
        v = rng.integers(0, num_nonref_nodes + 1)
        if u == v:
            continue
        edge = tuple(sorted((u, v)))
        if edge not in edges:
            edges.append(edge)
        attempts += 1
    return edges


def _circuit_stats(num_nodes_total: int, resistor_edges, vs_edges, G: sparse.csr_matrix) -> Dict[str, object]:
    nodes = range(num_nodes_total)
    degree = np.zeros(num_nodes_total, dtype=float)

    def _bump(edge_list):
        for u, v in edge_list:
            degree[u] += 1
            degree[v] += 1

    _bump(resistor_edges)
    _bump(vs_edges)

    nonref_nodes = [n for n in nodes if n != 0]
    if nonref_nodes:
        avg_degree = float(np.mean(degree[nonref_nodes]))
    else:
        avg_degree = 0.0

    connected = _is_connected(num_nodes_total, resistor_edges + vs_edges)

    rng = np.random.default_rng(0)
    v = rng.standard_normal(G.shape[0])
    currents = G @ v
    kcl_passed = bool(abs(currents.sum()) < 1e-8)

    return {
        "n_nodes": num_nodes_total,
        "n_vsources": len(vs_edges),
        "n_isources": 0,
        "avg_degree": avg_degree,
        "connected": connected,
        "kcl_passed": kcl_passed,
    }


def _is_connected(num_nodes_total: int, edges) -> bool:
    if num_nodes_total <= 1:
        return True
    adjacency = {i: set() for i in range(num_nodes_total)}
    for u, v in edges:
        adjacency[u].add(v)
        adjacency[v].add(u)
    visited = set()
    stack = [0]
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        stack.extend(adjacency[node] - visited)
    return len(visited) == num_nodes_total


def generate_sample(
    *,
    root,
    uid: str,
    config: CircuitConfig,
    domain: str = "circuits",
    rng_seed: int = 0,
    global_seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a random circuit matrix, create RHS/solution, and persist it.
    """
    rng = np.random.default_rng(rng_seed)
    A, circuit_stats = build_random_circuit(config, rng)
    x_true = rng.standard_normal(A.shape[0])
    b = A.dot(x_true)

    if not residual_ok(A, x_true, b):
        raise RuntimeError("Residual check failed for generated circuit sample.")

    metrics = compute_matrix_metrics(A)
    stats = baseline_iters(A, b, spd=metrics.spd)
    meta = io_utils.SampleMeta(
        domain=domain,
        n=A.shape[0],
        nnz=A.nnz,
        symmetry="symmetric" if metrics.sym_diff <= 1e-9 else "general",
        spd=metrics.spd,
        diag_dom=False,
        kappa_est=metrics.kappa_est,
        source={
            "generator": "mna_random",
            "num_nodes": config.num_nodes,
            "num_resistors": config.num_resistors,
            "num_voltage_sources": config.num_voltage_sources,
            "bounds": config.r_bounds,
        },
        seeds={
            "global_seed": global_seed if global_seed is not None else rng_seed,
            "per_sample_seed": rng_seed,
        },
        extra={
            "baseline_iters": {k: vars(v) for k, v in stats.items()},
            "sym_diff": metrics.sym_diff,
            "spectral": {
                "lambda_min": metrics.lambda_min,
                "lambda_max": metrics.lambda_max,
                "sigma_min": metrics.sigma_min,
                "sigma_max": metrics.sigma_max,
            },
            "circuit_stats": circuit_stats,
        },
    ).to_dict()
    io_utils.save_sample(root, domain, A.shape[0], uid, A, b, x_true, meta)
    return x_true, b
