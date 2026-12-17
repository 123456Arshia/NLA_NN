"""Sparse matrix cases for the generalisation and conditioning benchmarks."""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
import math
from pathlib import Path
import re
import tarfile
from tempfile import TemporaryDirectory
from typing import BinaryIO, Iterable, Iterator

import numpy as np
import requests
from scipy import linalg, sparse
from scipy.io import mmread

from datasets.synth_convdiff import build_convdiff_2d


SUITESPARSE_FAMILIES = {
    "HB/bcsstk03": "structural",
    "HB/1138_bus": "power_network",
    "Bai/cdde2": "fluid_dynamics",
    "Rajat/rajat04": "circuit_simulation",
}
DEFAULT_SUITESPARSE = tuple(SUITESPARSE_FAMILIES)
DEFAULT_CONDITION_TARGETS = (10.0, 100.0, 1_000.0, 10_000.0)
MAX_DENSE_ORDER = 2048


@dataclass(frozen=True)
class ExperimentCase:
    name: str
    family: str
    A: sparse.csr_matrix
    spd: bool
    condition_number: float | None
    condition_target: float | None
    provenance: dict[str, str]


def _spectral_metrics(matrix: sparse.csr_matrix) -> tuple[bool, float | None, str]:
    symmetric = (matrix != matrix.T).nnz == 0
    if matrix.shape[0] > MAX_DENSE_ORDER:
        # Strict diagonal dominance with positive diagonal certifies SPD.
        diagonal = matrix.diagonal()
        off_diagonal = np.asarray(abs(matrix).sum(axis=1)).ravel() - abs(diagonal)
        spd = symmetric and bool(np.all(diagonal > off_diagonal))
        return spd, None, "not_computed"

    dense = matrix.toarray()
    if symmetric:
        eigenvalues = linalg.eigvalsh(dense, overwrite_a=True, check_finite=False)
        singular_values = abs(eigenvalues)
        spd = bool(eigenvalues[0] > 0)
        method = "dense_eigenvalues"
    else:
        singular_values = linalg.svdvals(dense, overwrite_a=True, check_finite=False)
        spd = False
        method = "dense_svd"
    smallest = float(singular_values.min())
    condition = float(singular_values.max()) / smallest if smallest > 0 else math.inf
    return spd, condition if math.isfinite(condition) else None, method


def synthetic_cases() -> Iterator[ExperimentCase]:
    """Return one new structured example for each synthetic problem family."""
    nx, ny = 16, 24
    tx = sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(nx, nx), format="csr")
    ty = sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(ny, ny), format="csr")
    poisson = sparse.kronsum(tx, 0.05 * ty, format="csr")

    advection = build_convdiff_2d(18, 30, nu=0.02, vx=1.5, vy=-0.75, scheme="upwind")

    # Independent pairwise difference constraints give B full row rank.
    # A positive definite primal block with these constraints gives a nonsingular KKT system.
    constraints = 96
    primals = 2 * constraints
    primal = sparse.diags(
        [-0.75, 2.0, -0.75], [-1, 0, 1], shape=(primals, primals), format="csr"
    )
    constraint = sparse.kron(
        sparse.eye(constraints, format="csr"), [[1.0, -1.0]], format="csr"
    )
    saddle = sparse.bmat([[primal, constraint.T], [constraint, None]], format="csr")

    for name, matrix, construction in (
        ("anisotropic_poisson", poisson, "16x24 grid, y:x diffusion ratio 0.05"),
        ("advection_diffusion", advection, "18x30 upwind grid, nu=0.02, v=(1.5,-0.75)"),
        ("saddle_point", saddle, "192 primal variables, 96 pairwise difference constraints"),
    ):
        spd, condition, condition_method = _spectral_metrics(matrix)
        yield ExperimentCase(
            name, name, matrix, spd, condition, None,
            {"kind": "synthetic", "construction": construction, "condition_method": condition_method},
        )


def conditioning_cases(
    size: int = 256,
    targets: Iterable[float] = DEFAULT_CONDITION_TARGETS,
    seed: int = 0,
) -> Iterator[ExperimentCase]:
    """Vary the shift of one weighted path Laplacian while holding its pattern fixed."""
    if size < 2:
        raise ValueError("Conditioning cases require a matrix order of at least two.")
    weights = np.random.default_rng(seed).uniform(0.5, 1.5, size - 1)
    diagonal = np.r_[weights, 0.0] + np.r_[0.0, weights]
    off_diagonal = -weights
    index = size - 1
    largest = linalg.eigvalsh_tridiagonal(
        diagonal, off_diagonal, select="i", select_range=(index, index)
    )[0]
    for target in targets:
        if not math.isfinite(target) or target <= 1:
            raise ValueError("Condition targets must be finite and greater than one.")
        # The unshifted Laplacian has minimum eigenvalue zero.
        shift = largest / (target - 1.0)
        scale = largest + shift
        shifted_diagonal = (diagonal + shift) / scale
        shifted_off_diagonal = off_diagonal / scale
        matrix = sparse.diags(
            [shifted_off_diagonal, shifted_diagonal, shifted_off_diagonal],
            [-1, 0, 1], format="csr",
        )
        smallest = linalg.eigvalsh_tridiagonal(
            shifted_diagonal, shifted_off_diagonal, select="i", select_range=(0, 0)
        )[0]
        measured_largest = linalg.eigvalsh_tridiagonal(
            shifted_diagonal, shifted_off_diagonal, select="i", select_range=(index, index)
        )[0]
        if smallest <= 0:
            raise ValueError(f"Condition target {target:g} cannot be resolved at float64 precision.")
        yield ExperimentCase(
            f"shifted_laplacian_kappa_{target:g}", "shifted_graph_laplacian",
            matrix, True, float(measured_largest / smallest), float(target),
            {
                "kind": "conditioning",
                "construction": "weighted path Laplacian plus diagonal shift, unit spectral norm",
                "seed": str(seed),
                "shift": str(shift),
                "condition_method": "tridiagonal_eigenvalues",
            },
        )


def _read_matrix_stream(stream: BinaryIO) -> tuple[sparse.csr_matrix, str]:
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    stream.seek(0)
    raw = mmread(stream)
    if raw.shape[0] != raw.shape[1] or raw.shape[0] == 0 or np.iscomplexobj(raw):
        raise ValueError("Expected a non-empty real square matrix.")
    matrix = sparse.csr_matrix(raw, dtype=np.float64)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    if matrix.nnz == 0 or not np.isfinite(matrix.data).all():
        raise ValueError("Expected a matrix with finite entries and at least one nonzero.")
    return matrix, digest.hexdigest()


def _read_matrix_file(path: Path, name: str) -> tuple[sparse.csr_matrix, str]:
    if path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as archive:
            members = [
                member for member in archive.getmembers()
                if member.isfile() and Path(member.name).name == f"{name}.mtx"
            ]
            if len(members) != 1:
                raise ValueError(f"Expected one {name}.mtx in {path}, found {len(members)}.")
            # Read the matrix directly without extracting files to the filesystem.
            with archive.extractfile(members[0]) as stream:
                return _read_matrix_stream(stream)
    open_stream = gzip.open if path.suffix == ".gz" else open
    with open_stream(path, "rb") as stream:
        return _read_matrix_stream(stream)


def suitesparse_case(
    matrix_id: str, cache_dir: Path, *, offline: bool = False
) -> ExperimentCase:
    """Use a cached Matrix Market file or fetch the official SuiteSparse archive."""
    if re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+", matrix_id) is None:
        raise ValueError(f"Expected a SuiteSparse group/name identifier, got {matrix_id!r}.")
    group, name = matrix_id.split("/")
    cache = Path(cache_dir) / group
    archive_path = cache / f"{name}.tar.gz"
    page_url = f"https://sparse.tamu.edu/{matrix_id}"
    archive_url = f"https://sparse.tamu.edu/MM/{matrix_id}.tar.gz"

    for path in (cache / f"{name}.mtx", cache / f"{name}.mtx.gz", archive_path):
        if path.is_file():
            matrix, digest = _read_matrix_file(path, name)
            break
    else:
        if offline:
            raise FileNotFoundError(f"No cached matrix for {matrix_id} in {cache}.")
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as temp_dir:
            download_path = Path(temp_dir) / archive_path.name
            with requests.get(archive_url, stream=True, timeout=(10, 30)) as response:
                response.raise_for_status()
                with download_path.open("wb") as download:
                    for block in response.iter_content(chunk_size=1024 * 1024):
                        download.write(block)
            matrix, digest = _read_matrix_file(download_path, name)
            download_path.replace(archive_path)

    spd, condition, method = _spectral_metrics(matrix)
    return ExperimentCase(
        matrix_id, SUITESPARSE_FAMILIES.get(matrix_id, "suitesparse"),
        matrix, spd, condition, None,
        {
            "kind": "suitesparse",
            "matrix_page": page_url,
            "archive_url": archive_url,
            "matrix_sha256": digest,
            "condition_method": method,
        },
    )
