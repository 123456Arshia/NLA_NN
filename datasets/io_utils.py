"""
Shared I/O helpers for the Phase 1 dataset pipeline.

Only lightweight dependencies from SciPy / NumPy are used so that both the
curation scripts and synthetic generators can share the same persistence layer.
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional

import hashlib
import numpy as np
from scipy import sparse
from scipy.io import mmread, mmwrite


DEFAULT_MATRIX_FILENAME = "A.mtx"
CSR_CACHE_FILENAME = "A_csr.npz"
B_FILENAME = "b.npy"
X_TRUE_FILENAME = "x_true.npy"
META_FILENAME = "meta.json"


def ensure_dir(path: pathlib.Path) -> None:
    """Create directory (and parents) if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)


def save_sample(
    root: pathlib.Path | str,
    domain: str,
    n: int,
    uid: str,
    A: sparse.spmatrix,
    b: np.ndarray,
    x_true: np.ndarray,
    meta: Mapping[str, Any],
    *,
    store_csr_cache: bool = False,
    float_precision: Optional[int] = None,
    matrix_market: bool = True,
) -> pathlib.Path:
    """
    Persist a (A, b, x_true, meta) tuple to the canonical on-disk layout.

    Parameters
    ----------
    root:
        Base directory that contains all dataset domains.
    domain:
        Domain name, such as ``poisson`` or ``circuits``.
    n:
        Number of rows/columns; used in the nested directory name.
    uid:
        Zero-padded identifier unique within the domain/size bucket.
    A:
        Sparse system matrix; will be saved in MatrixMarket format.
    b:
        Right-hand side array.  Accepts shape (n,) or (k, n) / (n, k); if multiple
        RHS vectors are present the array is persisted as-is.
    x_true:
        Reference solution vector; shape must broadcast with ``b``.
    meta:
        JSON-serialisable metadata dictionary containing provenance and QA fields.
    store_csr_cache:
        When true, also export a SciPy CSR ``npz`` for faster reloads.
    float_precision:
        Optional number of decimal digits for ``mmwrite`` output to control file size.
    matrix_market:
        Set to false to store only the CSR file, which is smaller and faster to read.

    Returns
    -------
    pathlib.Path
        Directory where the sample was written.
    """
    sample_dir = pathlib.Path(root) / f"domain={domain}" / f"n={n}" / f"id={uid}"
    ensure_dir(sample_dir)

    A_csr = A.tocsr()
    if not matrix_market and not store_csr_cache:
        raise ValueError("Store the matrix in at least one format.")
    if matrix_market:
        mmwrite(
            sample_dir / DEFAULT_MATRIX_FILENAME,
            A_csr,
            field="real",
            precision=float_precision if float_precision is not None else 16,
            symmetry="general",
        )

    if store_csr_cache:
        sparse.save_npz(sample_dir / CSR_CACHE_FILENAME, A_csr)

    np.save(sample_dir / B_FILENAME, np.asarray(b))
    np.save(sample_dir / X_TRUE_FILENAME, np.asarray(x_true))

    meta_dict = dict(meta)
    checksums = {
        "b_npy": _sha256(sample_dir / B_FILENAME),
        "x_true_npy": _sha256(sample_dir / X_TRUE_FILENAME),
    }
    if matrix_market:
        checksums["A_mtx"] = _sha256(sample_dir / DEFAULT_MATRIX_FILENAME)
    if store_csr_cache:
        checksums["A_csr_npz"] = _sha256(sample_dir / CSR_CACHE_FILENAME)
    existing_checksums = dict(meta_dict.get("checksums", {}))
    existing_checksums.update(checksums)
    meta_dict["checksums"] = existing_checksums

    with (sample_dir / META_FILENAME).open("w", encoding="utf-8") as fh:
        json.dump(_stringify_meta(meta_dict), fh, indent=2, sort_keys=True)

    return sample_dir


def mmread_csr(path: pathlib.Path | str) -> sparse.csr_matrix:
    """
    Read a MatrixMarket file and return a CSR sparse matrix.
    """
    matrix = mmread(str(path))
    if sparse.isspmatrix(matrix):
        return matrix.tocsr()
    return sparse.csr_matrix(matrix)


def load_matrix(sample_dir: pathlib.Path | str) -> sparse.csr_matrix:
    """Read a stored sample's matrix from whichever format it was saved in."""
    sample_dir = pathlib.Path(sample_dir)
    if (sample_dir / DEFAULT_MATRIX_FILENAME).exists():
        return mmread_csr(sample_dir / DEFAULT_MATRIX_FILENAME)
    return sparse.csr_matrix(sparse.load_npz(sample_dir / CSR_CACHE_FILENAME))


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stringify_meta(meta: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Convert NumPy scalars/arrays into JSON-friendly values.
    """
    def convert(value: Any) -> Any:
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (list, tuple)):
            return [convert(v) for v in value]
        if isinstance(value, dict):
            return {str(k): convert(v) for k, v in value.items()}
        if isinstance(value, pathlib.PurePath):
            return str(value)
        return value

    return {str(k): convert(v) for k, v in meta.items()}


@dataclass
class SampleMeta:
    """
    Convenience container for metadata assembly.
    """

    domain: str
    n: int
    nnz: int
    symmetry: str
    spd: bool
    diag_dom: bool
    kappa_est: float
    source: Mapping[str, Any] = field(default_factory=dict)
    seeds: Mapping[str, Any] = field(default_factory=dict)
    notes: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        base = {
            "domain": self.domain,
            "n": self.n,
            "nnz": self.nnz,
            "symmetry": self.symmetry,
            "spd": bool(self.spd),
            "diag_dom": bool(self.diag_dom),
            "kappa_est": float(self.kappa_est),
            "source": dict(self.source),
            "seeds": dict(self.seeds),
        }
        if self.notes:
            base["notes"] = self.notes
        base.update(self.extra)
        return base
