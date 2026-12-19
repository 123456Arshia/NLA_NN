"""Locked operators and independent, reproducible RHS streams for the sequence study."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from datasets.synth_convdiff import build_convdiff_2d
from datasets.synth_poisson import build_poisson_2d
from eval.experiment_cases import ExperimentCase, suitesparse_case

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache/suitesparse"
SOURCES = json.loads((ROOT / "docs/matrix_sources.json").read_text())
SEEDS = (1729, 2718, 3141)
WORKLOADS = ("smooth", "low_rank", "abrupt", "independent")
PUBLIC = tuple(name for name, rec in SOURCES.items() if rec["held_out"])
TEST = PUBLIC + tuple(f"{name}_{n}" for n in (32, 64, 128) for name in ("poisson", "convection"))
DEV = ("poisson_16", "convection_16", "Bai/cdde2")
CHECK = ("poisson_5", "convection_5")


def load_case(name: str, *, offline=True, cache=CACHE) -> ExperimentCase:
    if name in SOURCES:
        spec = SOURCES[name]
        case = suitesparse_case(name, cache, offline=offline)
        if (case.provenance["matrix_sha256"] != spec["matrix_sha256"]
                or case.A.shape != (spec["order"],) * 2 or case.A.nnz != spec["nnz"]):
            raise ValueError(f"Matrix differs from pinned source: {name}")
        # Large SPD cases have a public collection certificate, even when
        # diagonal dominance alone is inconclusive. Bind it to the exact file.
        if spec["spd"] and ((case.A != case.A.T).nnz or np.any(case.A.diagonal() <= 0)
                            or (spec["order"] <= 2048 and not case.spd)):
            raise ValueError(f"Invalid SPD certificate for {name}")
        return ExperimentCase(name, spec["family"], case.A, spec["spd"], case.condition_number,
                              None, {**case.provenance, "spd_source": spec["url"]})
    family, side = name.rsplit("_", 1)
    n = int(side)
    if family == "poisson":
        A = build_poisson_2d(n, n, bc="dirichlet")
        source = "Dirichlet Poisson"
    elif family == "convection":
        A = build_convdiff_2d(n, n, nu=.02, vx=1.5, vy=-.75, scheme="upwind")
        source = "upwind convection-diffusion, nu=.02, vx=1.5, vy=-.75"
    else:
        raise ValueError(name)
    return ExperimentCase(name, family, sparse.csr_matrix(A, dtype=np.float64),
                          family == "poisson", None, None, {"grid": str(n), "generator": source})


def csr_hash(A):
    A = sparse.csr_matrix(A, copy=True)
    A.sum_duplicates()
    A.eliminate_zeros()
    A.sort_indices()
    h = hashlib.sha256()
    for array, dtype in [(A.shape, "<i8"), (A.indptr, "<i8"), (A.indices, "<i8"), (A.data, "<f8")]:
        h.update(np.asarray(array, dtype=dtype).tobytes())
    return h.hexdigest()


def manufacture(case, workload: str, seed: int, steps: int):
    """Return immutable (truth, RHS) pairs. Only the current RHS reaches a solver."""
    if workload not in WORKLOADS or steps < 1:
        raise ValueError("Invalid stream")
    key = hashlib.sha256(f"{case.name}/{workload}".encode()).digest()
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        [seed, *np.frombuffer(key[:16], dtype="<u4").tolist()])))
    n = case.A.shape[0]
    if workload == "low_rank":
        basis = rng.standard_normal((n, 4))
    for t in range(steps):
        if workload == "low_rank":
            x = basis @ rng.standard_normal(4)
        elif workload == "independent":
            x = rng.standard_normal(n)
        else:
            k = t if workload == "smooth" else t % 8
            if k == 0:
                omega = rng.uniform(.01, .1, n)
                phase = rng.uniform(0., 2*np.pi, n)
            x = np.sin(omega * k + phase)
        b = case.A @ x
        x.setflags(write=False)
        b.setflags(write=False)
        yield x, b


if __name__ == "__main__":
    for key in SOURCES:
        c = load_case(key, offline=False)
        print(key, c.A.shape[0], c.provenance["matrix_sha256"])
