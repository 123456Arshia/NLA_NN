"""Create train/val/test JSONL manifests that never share a matrix.

Records join one group when they have the same matrix up to scale, come from the
same SuiteSparse group, or name the same ``source.split_group``. Whole groups are
then assigned to splits within each domain.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import json as _json

from .operator_identity import PROBE_TOLERANCE, same_operator

SUITESPARSE_URL = re.compile(r"/(?:MM|mat|RB)/([^/]+)/[^/]+\.(?:tar\.gz|mat|mtx)")


def main() -> None:
    args = parse_args()
    records = load_manifest(args.manifest)
    if args.strategy == "legacy-size":
        splits = split_records(records)
    else:
        splits = split_by_operator(
            records, seed=args.seed, val_fraction=args.val_fraction, test_fraction=args.test_fraction
        )
        check_disjoint(splits)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in splits.items():
        output_path = args.output_dir / f"{split_name}.jsonl"
        write_jsonl(rows, output_path)
    print_summary(splits)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split manifest.jsonl into train/val/test JSONL files.")
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--strategy", choices=("operator", "legacy-size"), default="operator",
                        help="operator keeps each matrix in one split; legacy-size reproduces the first version and can leak")
    parser.add_argument("--seed", type=int, default=0, help="Seed for assigning groups to splits")
    parser.add_argument("--val-fraction", type=float, default=0.15, help="Share of matrix groups per domain")
    parser.add_argument("--test-fraction", type=float, default=0.15, help="Share of matrix groups per domain")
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


def source_group(record: Dict) -> Optional[str]:
    """Return a provenance group whose members must stay together, if known."""
    source = record.get("source") or {}
    if source.get("split_group"):
        return str(source["split_group"])
    match = SUITESPARSE_URL.search(str(source.get("source_url") or ""))
    return f"suitesparse:{match.group(1)}" if match else None


def operator_groups(records: List[Dict]) -> List[int]:
    """Label every record so that related records share the same label."""
    parent = list(range(len(records)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    by_source: Dict[str, int] = {}
    by_pattern: Dict[str, List[int]] = defaultdict(list)
    for i, record in enumerate(records):
        if "operator" not in record:
            raise ValueError(
                f"{record.get('path')} has no matrix identity. Rebuild the manifest with datasets.make_manifest."
            )
        by_pattern[record["operator"]["pattern_sha256"]].append(i)
        name = source_group(record)
        if name is not None:
            parent[find(i)] = find(by_source.setdefault(name, i))

    for members in by_pattern.values():
        members.sort(key=lambda i: records[i]["operator"]["probes"][0])
        for position, i in enumerate(members):
            first = records[i]["operator"]["probes"][0]
            for j in members[position + 1:]:
                if records[j]["operator"]["probes"][0] - first > PROBE_TOLERANCE:
                    break
                if same_operator(records[i]["operator"], records[j]["operator"]):
                    parent[find(j)] = find(i)
    return [find(i) for i in range(len(records))]


def split_by_operator(
    records: List[Dict], *, seed: int = 0, val_fraction: float = 0.15, test_fraction: float = 0.15
) -> Dict[str, List[Dict]]:
    """Assign whole groups to splits within each domain, independent of record order.

    Fractions count groups, because the matrix is the unit of generalisation.
    A domain needs three groups to appear in every split. Two groups give a
    training and a test group, and one group is used for training only.
    """
    if val_fraction < 0 or test_fraction < 0 or val_fraction + test_fraction >= 1:
        raise ValueError("Split fractions must be nonnegative and sum to less than one.")
    records = sorted(records, key=lambda record: str(record.get("path")))
    groups: Dict[int, List[Dict]] = defaultdict(list)
    for label, record in zip(operator_groups(records), records):
        groups[label].append(record)

    by_domain: Dict[str, List[List[Dict]]] = defaultdict(list)
    for members in groups.values():
        # Records are sorted, so the first path names the group reproducibly.
        by_domain[str(members[0].get("domain"))].append(members)

    splits: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}
    for domain in sorted(by_domain):
        members = sorted(
            by_domain[domain],
            key=lambda group: hashlib.sha256(f"{seed}:{group[0].get('path')}".encode()).hexdigest(),
        )
        count = len(members)
        n_test = max(1, round(test_fraction * count)) if test_fraction and count >= 2 else 0
        n_val = max(1, round(val_fraction * count)) if val_fraction and count >= 3 else 0
        if count < 3:
            print(f"[warn] {domain} has {count} independent matrix group(s), too few for every split.")
        for index, group in enumerate(members):
            name = "test" if index < n_test else "val" if index < n_test + n_val else "train"
            splits[name].extend(group)
    return splits


def check_disjoint(splits: Dict[str, List[Dict]]) -> None:
    """Raise if one matrix or source group appears in more than one split."""
    tagged = [(name, record) for name, rows in splits.items() for record in rows]
    seen: Dict[int, Tuple[str, Dict]] = {}
    for label, (name, record) in zip(operator_groups([record for _, record in tagged]), tagged):
        first_name, first = seen.setdefault(label, (name, record))
        if first_name != name:
            raise ValueError(
                f"{first.get('path')} ({first_name}) and {record.get('path')} ({name}) share a matrix or source group."
            )


def split_records(records: List[Dict]) -> Dict[str, List[Dict]]:
    """Original size-based split, kept for reference. It can place one matrix in several splits."""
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
