"""Build the training dataset: generated equations and real matrices, with exact solutions.

    python -m datasets.build_dataset --output dataset_root --profile standard

Every sample is one matrix with several right-hand sides. The same command
always draws the same problems. See docs/dataset.md for the contents.
"""
from __future__ import annotations

import argparse
import json
import os
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from . import io_utils, real_matrices
from .families import FAMILIES, LOADS, log_uniform, make_load
from .make_manifest import iter_samples, write_jsonl
from .split_manifest import check_disjoint

SEED = 20261224
VERSION = 1
SPLITS = ("train", "val", "test", "test_large")
# Matrices per family in each split.
PROFILES = {
    "quick": (6, 2, 2, 1),
    "standard": (200, 30, 30, 5),
    "full": (1000, 60, 60, 10),
}
SIZES = {"train": (400, 4000), "val": (400, 4000), "test": (400, 4000), "test_large": (16000, 40000)}
LARGEST_RESIDUAL = 1e-9
LARGEST_CONDITION = 1e14


class Factor:
    """A sparse direct solver that also certifies positive definiteness."""

    def __init__(self, A: sparse.csr_matrix):
        self.A = A
        self.symmetric = abs(A - A.T).max() == 0
        self.spd, self.lu = False, None
        if self.symmetric and A.diagonal().min() > 0:
            # Without row exchanges, a symmetric matrix is positive definite exactly when every pivot is positive.
            try:
                lu = spla.splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
                if np.array_equal(lu.perm_r, lu.perm_c) and lu.U.diagonal().min() > 0:
                    self.spd, self.lu = True, lu
            except RuntimeError:
                pass
        if self.lu is None:
            self.lu = spla.splu(A.tocsc())

    def solve(self, b: np.ndarray) -> np.ndarray:
        x = self.lu.solve(b)
        for _ in range(2):
            x = x + self.lu.solve(b - self.A @ x)
        return x

    def condition(self) -> float:
        """Estimated condition number in the 1-norm."""
        inverse = spla.LinearOperator(self.A.shape, matvec=self.lu.solve, rmatvec=lambda v: self.lu.solve(v, "T"), dtype=float)
        return float(spla.onenormest(self.A) * spla.onenormest(inverse))


def relative_residuals(A, X, B) -> np.ndarray:
    return np.linalg.norm(B - A @ X, axis=0) / np.linalg.norm(B, axis=0)


def examine(A: sparse.csr_matrix, factor: Factor | None = None) -> dict:
    """Check that a matrix is usable, or raise with the reason."""
    if not np.all(np.isfinite(A.data)):
        raise ValueError("The matrix has nonfinite entries.")
    factor = factor or Factor(A)
    np.random.seed(0)  # SciPy's norm estimator uses NumPy's global generator.
    condition = factor.condition()
    if not condition < LARGEST_CONDITION:
        raise ValueError(f"The matrix is numerically singular (condition {condition:.1e}).")
    b = A @ np.random.default_rng(0).standard_normal(A.shape[0])
    residual = np.linalg.norm(b - A @ factor.solve(b)) / np.linalg.norm(b)
    if not residual <= LARGEST_RESIDUAL:
        raise ValueError(f"The direct solver only reached a residual of {residual:.1e}.")
    return dict(spd=factor.spd, symmetric=factor.symmetric, condition=condition)


def graph_loads(A: sparse.csr_matrix, rng) -> tuple[list[str], np.ndarray]:
    """Loads for a matrix with no known geometry, smoothed along its own connections."""
    n = A.shape[0]
    pattern = sparse.csr_matrix((abs(A) + abs(A).T) != 0, dtype=float) + sparse.identity(n)
    walk = sparse.csr_matrix(sparse.diags(1.0 / np.asarray(pattern.sum(axis=1)).ravel()) @ pattern)
    kinds, columns = [], []
    for kind in LOADS:
        if kind == "smooth":
            b = rng.standard_normal(n)
            for _ in range(int(log_uniform(rng, 10, 200))):
                b = walk @ b
            b = b / np.abs(b).max()
        elif kind == "localised":
            b = np.zeros(n)
            b[rng.choice(n, int(rng.integers(1, 5)), replace=False)] = rng.standard_normal()
        elif kind == "uniform":
            b = np.ones(n)
        else:
            b = A @ rng.standard_normal(n)
        kinds.append(kind)
        columns.append(b)
    return kinds, np.stack(columns, axis=1)


def save(root: Path, domain: str, uid: str, split: str, A, factor: Factor, kinds, B, X, facts: dict, extra: dict) -> None:
    residuals = relative_residuals(A, X, B)
    if not (np.all(np.isfinite(X)) and np.max(residuals) <= LARGEST_RESIDUAL):
        raise ValueError(f"{domain} {uid}: a solution only reached a residual of {np.max(residuals):.1e}.")
    difference = abs(A - A.T)
    meta = dict(
        dataset_version=VERSION, domain=domain, split=split, n=A.shape[0], nnz=A.nnz, spd=factor.spd,
        sym_diff=float(np.sqrt(difference.multiply(difference).sum() / A.multiply(A).sum())),
        kappa_est=facts["condition"], kappa_norm="1", loads=list(kinds), rhs_count=B.shape[1],
        largest_residual=float(np.max(residuals)), **extra)
    io_utils.save_sample(root, domain, A.shape[0], uid, A, B, X, meta, store_csr_cache=True, matrix_market=False)


def build_generated(job: tuple[str, str, int, str]) -> str:
    """Draw, solve, check and store one generated matrix."""
    root, domain, index, split = job
    family = zlib.crc32(domain.encode())
    # A draw can fail its checks, for example a Helmholtz problem at resonance. Then take the next one.
    for attempt in range(20):
        seed = [SEED, family, SPLITS.index(split), index, attempt]
        rng = np.random.default_rng(seed)
        problem = FAMILIES[domain](rng, log_uniform(rng, *SIZES[split]), split)
        try:
            factor = Factor(problem.A)
            facts = examine(problem.A, factor)
            if factor.spd != problem.spd:
                raise ValueError("The matrix does not have the definiteness its family promises.")
            if problem.sequence is not None:
                kinds = ["time_step"] * len(LOADS)
                B, X = problem.sequence(rng, factor.solve, len(LOADS))
            else:
                kinds = LOADS
                B = np.stack([make_load(kind, problem, rng) for kind in kinds], axis=1)
                X = np.stack([factor.solve(b) for b in B.T], axis=1)
            save(Path(root), domain, f"{split}-{index:05d}", split, problem.A, factor, kinds, B, X, facts,
                 dict(parameters=problem.parameters, seeds=dict(entropy=seed), source=dict(kind="generated")))
            return "ok"
        except (ValueError, RuntimeError):
            continue
    raise RuntimeError(f"No usable {domain} matrix after 20 attempts.")


def build_real(job: tuple[str, str, dict]) -> str:
    """Fetch, check and store one SuiteSparse matrix. A supplied load replaces the first smooth one."""
    root, cache, entry = job
    data = real_matrices.fetch(entry["group"], entry["name"], Path(cache), entry["sha256"])
    A, supplied = real_matrices.read_archive(data, entry["name"])
    factor = Factor(A)
    facts = examine(A, factor)
    rng = np.random.default_rng([SEED, zlib.crc32(f"{entry['group']}/{entry['name']}".encode())])
    kinds, B = graph_loads(A, rng)
    if supplied is not None and np.any(supplied[:, 0]):
        kinds[0], B[:, 0] = "supplied", supplied[:, 0]
    X = np.stack([factor.solve(b) for b in B.T], axis=1)
    # Real matrices can be so ill-conditioned that some loads have no accurate solution.
    good = np.all(np.isfinite(X), axis=0) & (relative_residuals(A, X, B) <= LARGEST_RESIDUAL)
    if not good.any():
        raise ValueError(f"{entry['group']}/{entry['name']} has no accurate solution.")
    save(Path(root), "suitesparse", f"{entry['group']}__{entry['name']}", entry["split"], A, factor,
         [k for k, g in zip(kinds, good) if g], B[:, good], X[:, good], facts,
         dict(source=dict(kind="suitesparse", source_url=real_matrices.URL.format(**entry), problem=entry["kind"],
                          archive_sha256=entry["sha256"], split_group=f"suitesparse:{entry['group']}")))
    return "ok"


def summarise(rows: list[dict]) -> dict:
    table = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        cell = table[row["domain"]][row["split"]]
        cell["matrices"] += 1
        cell["systems"] += row["stats"]["rhs_count"]
    return {domain: {split: dict(cells[split]) for split in SPLITS if split in cells} for domain, cells in sorted(table.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="quick")
    parser.add_argument("--families", nargs="*", choices=tuple(FAMILIES), default=list(FAMILIES))
    parser.add_argument("--no-real", action="store_true", help="Skip the SuiteSparse matrices and the download.")
    parser.add_argument("--cache", type=Path, default=Path("cache/real_matrices"))
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"{args.output} is not empty. Choose a new folder so that old samples cannot mix in.")
    root = str(args.output)
    generated = [(root, domain, index, split) for domain in args.families
                 for split, count in zip(SPLITS, PROFILES[args.profile]) for index in range(count)]
    real = [] if args.no_real else [(root, str(args.cache), entry) for entry in real_matrices.load_selection()]
    with ProcessPoolExecutor(args.workers) as pool:
        # Large matrices first, so that no single one is left running alone at the end.
        generated.sort(key=lambda job: job[3] != "test_large")
        for count, _ in enumerate(pool.map(build_generated, generated, chunksize=4), 1):
            if count % 500 == 0:
                print(f"{count} of {len(generated)} generated matrices", flush=True)
        for _ in pool.map(build_real, real):
            pass
    rows = list(iter_samples(args.output, verify=False))
    splits = {split: [row for row in rows if row["split"] == split] for split in SPLITS}
    check_disjoint(splits)
    write_jsonl(rows, args.output / "manifest.jsonl")
    for split, members in splits.items():
        if members:
            write_jsonl(members, args.output / "splits" / f"{split}.jsonl")
    summary = dict(version=VERSION, seed=SEED, profile=args.profile, matrices=len(rows),
                   systems=sum(row["stats"]["rhs_count"] for row in rows), contents=summarise(rows))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
