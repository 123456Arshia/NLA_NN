"""
Manifest generator for the Phase 1 dataset.

Scans ``dataset_root`` for sample directories (``domain=.../n=.../id=...``),
verifies recorded checksums, and writes a JSONL manifest containing the key
metadata needed by loaders and splitters.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
from typing import Dict, Iterable, Iterator, List, Optional

import numpy as np

from . import io_utils
from .operator_identity import operator_identity

SAMPLE_FILES = {
    "A_mtx": io_utils.DEFAULT_MATRIX_FILENAME,
    "A_csr_npz": io_utils.CSR_CACHE_FILENAME,
    "b_npy": io_utils.B_FILENAME,
    "x_true_npy": io_utils.X_TRUE_FILENAME,
}


def main() -> None:
    args = parse_args()
    rows = list(iter_samples(args.dataset_root, verify=not args.no_verify))
    write_jsonl(rows, args.output)
    print(f"Wrote {len(rows)} samples to {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate manifest.jsonl for the dataset.")
    parser.add_argument("--dataset-root", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, default=None)
    parser.add_argument("--no-verify", action="store_true", help="Skip checksum verification.")
    return parser.parse_args()


def iter_samples(root: pathlib.Path, *, verify: bool = True) -> Iterator[Dict]:
    root = root.resolve()
    for meta_path in sorted(root.glob("domain=*/n=*/id=*/meta.json")):
        meta = json.loads(meta_path.read_text())
        if meta.get("curated_download") == "failed":
            continue
        sample_dir = meta_path.parent
        rel_path = sample_dir.relative_to(root)

        checksums = meta.get("checksums", {})
        if verify and checksums:
            _verify_checksums(sample_dir, checksums)

        row = {
            "path": str(rel_path),
            "domain": meta.get("domain"),
            "n": meta.get("n"),
            "nnz": meta.get("nnz"),
            "spd": meta.get("spd"),
            "sym_diff": meta.get("sym_diff"),
            "kappa_est": meta.get("kappa_est"),
            "kappa_bin": kappa_bin(meta.get("kappa_est")),
            "checksums": checksums,
            "source": meta.get("source", {}),
            "stats": _collect_stats(meta),
            "seeds": meta.get("seeds", {}),
            "operator": operator_identity(io_utils.load_matrix(sample_dir)),
        }
        for key in ("split", "loads"):
            if key in meta:
                row[key] = meta[key]
        yield row


def _collect_stats(meta: Dict) -> Dict:
    stats = {}
    for key in (
        "grid_shape",
        "alpha",
        "bc_type",
        "k_stats",
        "Pe",
        "scheme",
        "nonsym_score",
        "circuit_stats",
        "rhs_count",
    ):
        if key in meta:
            stats[key] = meta[key]
    return stats


def _verify_checksums(sample_dir: pathlib.Path, recorded: Dict[str, str]) -> None:
    for label, rel_name in SAMPLE_FILES.items():
        if label not in recorded:
            continue
        file_path = sample_dir / rel_name
        if not file_path.exists():
            raise FileNotFoundError(f"Expected file missing for checksum: {file_path}")
        current = _sha256(file_path)
        if recorded[label] != current:
            raise ValueError(f"Checksum mismatch for {file_path}: expected {recorded[label]}, got {current}")


def write_jsonl(rows: Iterable[Dict], output: Optional[pathlib.Path]) -> None:
    rows = list(rows)
    output_path = output or pathlib.Path("manifest.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, separators=(",", ":"), ensure_ascii=False))
            fh.write("\n")


def kappa_bin(kappa: Optional[float]) -> str:
    if kappa is None or not isinstance(kappa, (float, int)) or not math.isfinite(kappa) or kappa <= 0:
        return "unknown"
    edges = [1e2, 1e3, 1e4]
    for edge in edges:
        if kappa <= edge:
            digits = int(math.log10(edge))
            return f"<=1e{digits}"
    return ">1e4"


def _sha256(path: pathlib.Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
