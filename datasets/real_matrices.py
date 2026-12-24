"""A pinned selection of SuiteSparse matrices for the training dataset.

real_matrices.json lists every matrix with the checksum of its archive, so a
rebuild fetches the same data or stops. Archives are read in memory and never
unpacked to disk.

    python -m datasets.real_matrices --index ssstats.csv   # Choose the matrices again.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import tarfile
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.io import mmread

SELECTION = Path(__file__).with_name("real_matrices.json")
URL = "https://sparse.tamu.edu/MM/{group}/{name}.tar.gz"
KINDS = (
    "2D/3D problem", "acoustics problem", "chemical process simulation problem", "circuit simulation problem",
    "computational fluid dynamics problem", "computational fluid dynamics", "electromagnetics problem",
    "materials problem", "model reduction problem", "power network problem", "semiconductor device problem",
    "structural problem", "thermal problem",
)
# Earlier experiments in this project used these groups, so they can never be test data.
SEEN_GROUPS = ("HB", "Bai", "Rajat")
UNKNOWNS = (400, 40000)
MAX_NONZEROS = 1_000_000


def order_key(text: str) -> str:
    return hashlib.sha256(f"nlann-real-1:{text}".encode()).hexdigest()


def candidates(index: Path, per_group: int, per_seen_group: int) -> list[dict]:
    """Real, square, physical problems, with a limit per group so that no source dominates."""
    fields = "group name rows cols nonzeros real binary nd posdef pattern_symmetry symmetry kind".split()
    groups = defaultdict(list)
    with Path(index).open(newline="", encoding="utf-8") as stream:
        for line in list(csv.reader(stream))[2:]:
            row = dict(zip(fields, line))
            if (row["kind"] in KINDS and row["real"] == "1" and row["binary"] == "0" and row["rows"] == row["cols"]
                    and UNKNOWNS[0] <= int(row["rows"]) <= UNKNOWNS[1] and int(row["nonzeros"]) <= MAX_NONZEROS):
                groups[row["group"]].append(row)
    chosen = []
    for name in sorted(groups):
        limit = per_seen_group if name in SEEN_GROUPS else per_group
        chosen += sorted(groups[name], key=lambda row: order_key(f"{name}/{row['name']}"))[:limit]
    return chosen


def split_of(group: str) -> str:
    """Whole groups go to one split. Most unseen groups are kept for testing."""
    if group in SEEN_GROUPS:
        return "train"
    share = int(order_key(group)[:8], 16) / 16**8
    return "test" if share < 0.6 else "val" if share < 0.75 else "train"


def fetch(group: str, name: str, cache: Path, sha256: str | None = None, timeout: float = 120.0) -> bytes:
    path = Path(cache) / f"{group}__{name}.tar.gz"
    if path.exists():
        data = path.read_bytes()
    else:
        request = urllib.request.Request(URL.format(group=group, name=name), headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if sha256 is not None and digest != sha256:
        raise ValueError(f"{group}/{name} differs from the pinned archive.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".part")
        temporary.write_bytes(data)
        temporary.replace(path)
    return data


def read_archive(data: bytes, name: str) -> tuple[sparse.csr_matrix, np.ndarray | None]:
    """Return the matrix and its supplied right-hand sides, if there are any."""
    matrix, loads = None, None
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive:
            leaf = member.name.rsplit("/", 1)[-1]
            if not member.isfile() or leaf not in (f"{name}.mtx", f"{name}_b.mtx"):
                continue
            content = mmread(io.BytesIO(archive.extractfile(member).read()))
            if leaf == f"{name}.mtx":
                matrix = content
            else:
                loads = np.asarray(content.todense() if sparse.issparse(content) else content, dtype=float)
    if matrix is None:
        raise ValueError(f"The archive of {name} holds no matrix.")
    A = sparse.csr_matrix(matrix, dtype=np.float64)
    A.sum_duplicates()
    A.eliminate_zeros()
    A.sort_indices()
    if loads is not None:
        loads = loads.reshape(A.shape[0], -1) if loads.shape[0] == A.shape[0] else None
    return A, loads


def load_selection() -> list[dict]:
    return json.loads(SELECTION.read_text(encoding="utf-8"))["matrices"]


def main() -> None:
    from .build_dataset import examine

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=Path, required=True, help="ssstats.csv from sparse.tamu.edu/files")
    parser.add_argument("--cache", type=Path, default=Path("cache/real_matrices"))
    parser.add_argument("--per-group", type=int, default=4)
    parser.add_argument("--per-seen-group", type=int, default=16)
    args = parser.parse_args()

    def consider(row):
        try:
            data = fetch(row["group"], row["name"], args.cache)
            A, loads = read_archive(data, row["name"])
            facts = examine(A)
        except Exception as error:  # Every rejection is recorded with its reason.
            return dict(row, reason=f"{type(error).__name__}: {str(error)[:80]}")
        return dict(group=row["group"], name=row["name"], kind=row["kind"], split=split_of(row["group"]), n=A.shape[0], nnz=A.nnz,
                    spd=facts["spd"], condition=float(f"{facts['condition']:.3g}"), supplied_loads=0 if loads is None else loads.shape[1],
                    sha256=hashlib.sha256(data).hexdigest())

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(consider, candidates(args.index, args.per_group, args.per_seen_group)))
    kept = [r for r in results if "reason" not in r]
    rejected = [dict(group=r["group"], name=r["name"], reason=r["reason"]) for r in results if "reason" in r]
    SELECTION.write_text(json.dumps(dict(source="SuiteSparse Matrix Collection, CC BY 4.0, https://sparse.tamu.edu",
                                         matrices=kept, rejected=rejected), indent=1) + "\n", encoding="utf-8")
    print(f"Kept {len(kept)} matrices and rejected {len(rejected)}.")


if __name__ == "__main__":
    main()
