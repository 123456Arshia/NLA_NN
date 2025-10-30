"""Create train/val/test JSONL manifests with κ-stratified splits."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import json as _json


def main() -> None:
    args = parse_args()
    records = load_manifest(args.manifest)
    splits = split_records(records)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in splits.items():
        output_path = args.output_dir / f"{split_name}.jsonl"
        write_jsonl(rows, output_path)
    print_summary(splits)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split manifest.jsonl into train/val/test JSONL files.")
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    return parser.parse_args()


def load_manifest(path: pathlib.Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def split_records(records: List[Dict]) -> Dict[str, List[Dict]]:
    splits = {"train": [], "val": [], "test": []}
    by_domain: Dict[str, List[Dict]] = defaultdict(list)
    for record in records:
        by_domain[record.get("domain")].append(record)

    for domain, domain_records in by_domain.items():
        size_groups: Dict[Tuple, List[Dict]] = defaultdict(list)
        for record in domain_records:
            size_groups[size_token(record)].append(record)

        tokens = sorted(size_groups.keys(), key=_size_sort_key)

        if len(tokens) >= 3:
            train_tokens = tokens[:-2]
            val_token = tokens[-2]
            test_token = tokens[-1]

            for token in train_tokens:
                splits["train"].extend(_ordered_by_kappa(size_groups[token]))
            splits["val"].extend(_ordered_by_kappa(size_groups[val_token]))
            splits["test"].extend(_ordered_by_kappa(size_groups[test_token]))
        elif len(tokens) == 2:
            splits["train"].extend(_ordered_by_kappa(size_groups[tokens[0]]))
            splits["test"].extend(_ordered_by_kappa(size_groups[tokens[1]]))
        else:
            # Single size token; round robin by κ bin across splits.
            splits_chunk = _ordered_by_kappa(size_groups[tokens[0]])
            for idx, record in enumerate(splits_chunk):
                target = ["train", "val", "test"][idx % 3]
                splits[target].append(record)

    return splits


def _ordered_by_kappa(records: List[Dict]) -> List[Dict]:
    if not records:
        return []
    buckets: Dict[str, List[Dict]] = defaultdict(list)
    for record in records:
        buckets[record.get("kappa_bin", "unknown")].append(record)

    order = ["<=1e2", "<=1e3", "<=1e4", ">1e4", "unknown"]
    output: List[Dict] = []
    for key in order:
        output.extend(buckets.pop(key, []))
    for remaining in buckets.values():
        output.extend(remaining)
    # No per-split tagging here; caller decides final destination.
    return output


def write_jsonl(rows: Iterable[Dict], path: pathlib.Path) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, separators=(",", ":"), ensure_ascii=False))
            fh.write("\n")


def print_summary(splits: Dict[str, List[Dict]]) -> None:
    for split_name, rows in splits.items():
        print(f"{split_name}: {len(rows)} samples")
        counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for record in rows:
            domain = record.get("domain", "unknown")
            k_bin = record.get("kappa_bin", "unknown")
            counts[domain][k_bin] += 1
        for domain in sorted(counts.keys()):
            bin_counts = ", ".join(
                f"{kbin}:{counts[domain][kbin]}"
                for kbin in sorted(counts[domain].keys())
            )
            print(f"  {domain}: {bin_counts}")


def size_token(record: Dict) -> Tuple:
    domain = record.get("domain")
    stats = record.get("stats") or {}
    if domain in {"poisson", "convecdiff"}:
        shape = stats.get("grid_shape")
        if shape:
            return tuple(shape)
    if domain == "circuits":
        circuit = stats.get("circuit_stats") or {}
        if isinstance(circuit, dict):
            n_nodes = circuit.get("n_nodes")
            if n_nodes is not None:
                return ("circuits", n_nodes)
    if domain == "random_linear":
        subtype = (record.get("source") or {}).get("subtype")
        return (subtype, record.get("n"))
    return (domain, record.get("n"))


def _size_sort_key(token: Tuple) -> Tuple:
    return tuple((str(part), part) for part in token)


def kappa_bin(kappa: float) -> str:
    if kappa is None or not isinstance(kappa, (int, float)) or not math.isfinite(kappa) or kappa <= 0:
        return "unknown"
    edges = [1e2, 1e3, 1e4]
    for edge in edges:
        if kappa <= edge:
            digits = int(math.log10(edge))
            return f"<=1e{digits}"
    return ">1e4"

# ---------------------------------------------------------------------------
# Legacy dry-run helpers
# ---------------------------------------------------------------------------


@dataclass
class SampleInfo:
    path: pathlib.Path
    rel_path: pathlib.Path
    domain: str
    n: int
    uid: str
    meta: Dict


@dataclass
class SplitSpec:
    train_ids: Optional[List[str]] = None
    val_ids: Optional[List[str]] = None
    test_ids: Optional[List[str]] = None
    train_sizes: Optional[List[int]] = None
    val_sizes: Optional[List[int]] = None
    test_sizes: Optional[List[int]] = None


def scan_samples(root: pathlib.Path) -> List[SampleInfo]:
    root = root.resolve()
    samples: List[SampleInfo] = []
    for meta_path in sorted(root.glob("domain=*/n=*/id=*/meta.json")):
        meta = _json.loads(meta_path.read_text())
        if meta.get("curated_download") == "failed":
            continue
        sample_dir = meta_path.parent
        rel = sample_dir.relative_to(root)
        domain = meta.get("domain") or rel.parts[0].split("=", 1)[-1]
        n_token = rel.parts[1].split("=", 1)[-1] if len(rel.parts) > 1 else meta.get("n")
        uid = rel.parts[2].split("=", 1)[-1] if len(rel.parts) > 2 else meta.get("uid", "000000")
        try:
            n_val = int(meta.get("n", int(n_token)))
        except (TypeError, ValueError):
            try:
                n_val = int(n_token)
            except Exception:
                n_val = 0
        samples.append(
            SampleInfo(
                path=sample_dir,
                rel_path=rel,
                domain=str(domain),
                n=n_val,
                uid=str(uid),
                meta=meta,
            )
        )
    return samples


def split_by_family(samples: List[SampleInfo], specs: Dict[str, SplitSpec]) -> Dict[str, List[Dict]]:
    manifest = {"train": [], "val": [], "test": []}
    for sample in samples:
        spec = specs.get(sample.domain)
        bucket = _assign_split(sample, spec)
        manifest[bucket].append(
            {
                "path": str(sample.rel_path),
                "domain": sample.domain,
                "n": sample.n,
                "uid": sample.uid,
                "meta": sample.meta,
            }
        )
    return manifest


def write_manifest(manifest: Dict[str, List[Dict]], path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        _json.dump(manifest, fh, indent=2, sort_keys=True)


def _assign_split(sample: SampleInfo, spec: Optional[SplitSpec]) -> str:
    if spec is None:
        return "train"

    uid = sample.uid
    n_val = sample.n

    if spec.test_ids and uid in spec.test_ids:
        return "test"
    if spec.val_ids and uid in spec.val_ids:
        return "val"
    if spec.train_ids and uid in spec.train_ids:
        return "train"

    if spec.test_sizes and n_val in spec.test_sizes:
        return "test"
    if spec.val_sizes and n_val in spec.val_sizes:
        return "val"
    if spec.train_sizes and n_val in spec.train_sizes:
        return "train"

    return "train"


if __name__ == "__main__":
    main()
