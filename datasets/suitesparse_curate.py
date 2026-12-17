"""
Curated-matrix ingestion helpers.

The functions here take care of downloading Matrix Market files, constructing
multiple right-hand sides, running QA checks, and writing samples to disk using
the shared layout from :mod:`datasets.io_utils`.
"""
from __future__ import annotations

import argparse
import json
import gzip
import hashlib
import pathlib
import re
import tarfile
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from typing import BinaryIO, Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlparse

import numpy as np
import requests
from scipy import sparse
from scipy.io import mmread

from . import io_utils
from .qa_checks import (
    IterationStats,
    MatrixMetrics,
    baseline_iters,
    compute_matrix_metrics,
    residual_ok,
)


HTML_RE = re.compile(b"(?i)<html|<!DOCTYPE html")

MatrixInfo = Tuple[sparse.csr_matrix, Dict[str, str]]


def _fetch_mtx(
    url: str,
    mirrors: Tuple[str, ...] = (),
    local_path: Optional[str] = None,
    timeout: int = 30,
) -> Tuple[bytes, str]:
    if local_path:
        path = pathlib.Path(local_path)
        if not path.exists():
            raise FileNotFoundError(f"Local MatrixMarket path not found: {local_path}")
        return path.read_bytes(), str(path.resolve())

    urls = (url, *mirrors)
    headers = {"User-Agent": "Mozilla/5.0"}
    last_err: Optional[Exception] = None

    for candidate in urls:
        try:
            response = requests.get(
                candidate,
                headers=headers,
                allow_redirects=True,
                timeout=timeout,
                stream=True,
            )
            response.raise_for_status()
            data = response.content
            head = data[:512]
            ctype = response.headers.get("Content-Type", "")
            if "text/html" in ctype or HTML_RE.search(head):
                last_err = RuntimeError(f"HTML received from {candidate}")
                continue
            if not data:
                last_err = RuntimeError(f"Empty response from {candidate}")
                continue
            return data, response.url
        except Exception as exc:
            last_err = exc
            continue

    raise last_err if last_err else RuntimeError("Unknown download failure")


def _is_matrixmarket(data: bytes) -> bool:
    buf = data
    if data.startswith(b"\x1f\x8b"):
        try:
            buf = gzip.decompress(data)
        except Exception:
            return False
    line = buf.splitlines()[0].strip() if buf else b""
    if line.startswith(b"%%MatrixMarket"):
        return True
    if len(buf) > 262 and buf[257:262] == b"ustar":
        return True
    return False


def ingest_mtx(
    path_or_url: str,
    cache_dir: Optional[pathlib.Path] = None,
    *,
    mirrors: Tuple[str, ...] = (),
    local_path: Optional[str] = None,
) -> MatrixInfo:
    """
    Read a Matrix Market file from disk or download it to a local cache.
    """
    path = pathlib.Path(path_or_url)
    if path.exists():
        matrix_path = _maybe_extract(path, path.parent)
        matrix = io_utils.mmread_csr(matrix_path)
        provenance = {"path": str(matrix_path.resolve()), "sha256": _sha256(matrix_path)}
        if matrix_path != path:
            provenance["source_path"] = str(path.resolve())
        return matrix, provenance

    if cache_dir is None and not local_path:
        raise FileNotFoundError(f"{path_or_url} not found and no cache_dir/local_path provided.")

    cache_dir = pathlib.Path(cache_dir or pathlib.Path("."))
    io_utils.ensure_dir(cache_dir)

    data, effective_url = _fetch_mtx(path_or_url, mirrors=mirrors, local_path=local_path)
    if not _is_matrixmarket(data):
        raise RuntimeError(f"Downloaded file from {effective_url} is not a MatrixMarket archive or MatrixMarket file.")

    target_name = _target_name(effective_url)
    target_path = cache_dir / target_name
    target_path.write_bytes(data)

    matrix_path = _maybe_extract(target_path, cache_dir)
    matrix = io_utils.mmread_csr(matrix_path)
    provenance = {
        "path": str(matrix_path.resolve()),
        "archive_path": str(target_path.resolve()) if matrix_path != target_path else None,
        "sha256": _sha256(matrix_path if matrix_path.exists() else target_path),
        "source_url": effective_url,
    }
    if provenance.get("archive_path") is None:
        provenance.pop("archive_path")
    return matrix, provenance


def make_rhs(
    A: sparse.spmatrix,
    *,
    rng: np.random.Generator,
    mode: str = "Ax_true",
    num_random_dense: int = 2,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Build a reference solution and accompanying right-hand sides.
    """
    n = A.shape[0]
    if mode != "Ax_true":
        raise ValueError(f"Unsupported mode: {mode}")

    x_true = rng.standard_normal(n)
    rhs = [A.dot(x_true)]
    for _ in range(num_random_dense):
        rhs.append(rng.standard_normal(n))
    return x_true, rhs


def assemble_meta(
    A: sparse.csr_matrix,
    domain: str,
    provenance: Mapping[str, str],
    seeds: Mapping[str, int],
    metrics: MatrixMetrics,
    extra: Optional[Mapping[str, object]] = None,
    *,
    sym_tol: float = 1e-9,
) -> Dict[str, object]:
    """
    Produce the canonical metadata dictionary.
    """
    diag = np.abs(A.diagonal())
    off_diag = np.abs(A).sum(axis=1).A1 - diag
    diag_dom = bool(np.all(diag >= off_diag))

    meta = io_utils.SampleMeta(
        domain=domain,
        n=A.shape[0],
        nnz=A.nnz,
        symmetry="symmetric" if metrics.sym_diff <= sym_tol else "general",
        spd=metrics.spd,
        diag_dom=diag_dom,
        kappa_est=metrics.kappa_est,
        source=provenance,
        seeds=seeds,
    ).to_dict()
    meta.update(
        {
            "sym_diff": metrics.sym_diff,
            "spectral": {
                "lambda_min": metrics.lambda_min,
                "lambda_max": metrics.lambda_max,
                "sigma_min": metrics.sigma_min,
                "sigma_max": metrics.sigma_max,
            },
        }
    )
    if extra:
        meta.update(extra)
    return meta


def process_matrix(
    *,
    root: pathlib.Path,
    domain: str,
    uid: str,
    path_or_url: str,
    rng_seed: int,
    cache_dir: Optional[pathlib.Path] = None,
    global_seed: Optional[int] = None,
    mirrors: Tuple[str, ...] = (),
    local_path: Optional[str] = None,
) -> Optional[pathlib.Path]:
    """
    High-level helper: download/read matrix, create RHS vectors, run QA, and persist.
    """
    rng = np.random.default_rng(rng_seed)
    try:
        A, provenance = ingest_mtx(
            path_or_url,
            cache_dir,
            mirrors=mirrors,
            local_path=local_path,
        )
    except Exception as exc:
        failure_dir = pathlib.Path(root) / f"domain={domain}" / "n=0" / f"id={uid}"
        io_utils.ensure_dir(failure_dir)
        failure_meta = {
            "domain": domain,
            "source": {"path_or_url": path_or_url},
            "curated_download": "failed",
            "reason": str(exc),
            "seeds": {
                "global_seed": global_seed if global_seed is not None else rng_seed,
                "per_sample_seed": rng_seed,
            },
        }
        (failure_dir / io_utils.META_FILENAME).write_text(
            json.dumps(failure_meta, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        print(f"[curate] Skipping {path_or_url}: {exc}")
        return None

    x_true, rhs_list = make_rhs(A, rng=rng)

    primary_b = rhs_list[0]
    metrics = compute_matrix_metrics(A)
    spd_flag = metrics.spd
    stats = baseline_iters(A, primary_b, spd=spd_flag)

    if not residual_ok(A, x_true, primary_b):
        raise ValueError("Reference solution failed residual check.")

    meta = assemble_meta(
        A,
        domain=domain,
        provenance=provenance,
        seeds={
            "global_seed": global_seed if global_seed is not None else rng_seed,
            "per_sample_seed": rng_seed,
        },
        metrics=metrics,
        extra={
            "rhs_count": len(rhs_list),
            "baseline_iters": {k: vars(v) for k, v in stats.items()},
        },
    )

    bundle = {
        "b": np.vstack(rhs_list).T if len(rhs_list) > 1 else primary_b,
        "x_true": x_true,
    }

    return io_utils.save_sample(root, domain, A.shape[0], uid, A, bundle["b"], bundle["x_true"], meta)


def _sha256(path: pathlib.Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(8192):
            sha.update(chunk)
    return sha.hexdigest()


def _maybe_extract(path: pathlib.Path, cache_dir: pathlib.Path) -> pathlib.Path:
    """
    If ``path`` is an archive, extract the contained MatrixMarket file.
    """
    if path.name.endswith(".tar.gz"):
        target = cache_dir / f"{path.name.removesuffix('.tar.gz')}.mtx"
        with tarfile.open(path, "r|gz") as archive:
            for member in archive:
                if member.isfile() and member.name.endswith(".mtx"):
                    with archive.extractfile(member) as src:
                        return _write_extracted_matrix(src, target)
        raise FileNotFoundError(f"No regular .mtx file found in archive {path}")
    if path.suffix == ".gz":
        target = cache_dir / path.with_suffix("").name
        with gzip.open(path, "rb") as src:
            return _write_extracted_matrix(src, target)
    return path


def _write_extracted_matrix(src: BinaryIO, target: pathlib.Path) -> pathlib.Path:
    with TemporaryDirectory(dir=target.parent) as tmp_dir:
        temporary = pathlib.Path(tmp_dir) / target.name
        with temporary.open("wb") as dst:
            copyfileobj(src, dst)
        temporary.replace(target)
    return target


def _target_name(url: str) -> str:
    parsed = urlparse(url)
    name = pathlib.Path(parsed.path).name
    if not name:
        return "matrix.mtx"
    return name




def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest a curated SuiteSparse matrix.")
    parser.add_argument("--root", type=pathlib.Path, required=True, help="Dataset root directory.")
    parser.add_argument("--domain", type=str, required=True)
    parser.add_argument("--uid", type=str, required=True)
    parser.add_argument("--source", type=str, required=True, help="Path or URL to MatrixMarket file.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cache-dir", type=pathlib.Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    process_matrix(
        root=args.root,
        domain=args.domain,
        uid=args.uid,
        path_or_url=args.source,
        rng_seed=args.seed,
        cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()
