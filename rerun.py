"""Run a fresh CPU experiment in a separate location. Only --fetch enables a download."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from verify import check_manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=("check", "replicate", "explain", "directions"))
    p.add_argument("--output", type=Path, default=ROOT / "runs")
    p.add_argument("--fetch", action="store_true", help="Fetch missing SuiteSparse archives from the collection.")
    p.add_argument("--inputs-only", action="store_true", help="Check the matrices and stop before solving.")
    args = p.parse_args()
    check_manifest()
    os.chdir(ROOT)
    for key in ("VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    import torch
    from eval import colab_study as study
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.profile != "check":
        folder = ROOT / "reports"
        if args.profile == "directions":
            folder /= "direction_pairs"
        else:
            folder = folder / "colab" / args.profile
        cases = json.loads((folder / "matrices.json").read_text())
        for name, record in cases.items():
            expected = record["provenance"].get("matrix_sha256")
            if expected is None:
                continue
            matrix = study.suitesparse_case(name, ROOT / "cache/suitesparse", offline=not args.fetch)
            if matrix.provenance["matrix_sha256"] != expected:
                raise ValueError(f"Different Matrix Market file for {name}")
            print("Matrix verified:", name)
    if args.inputs_only:
        return
    # Keep results from different code snapshots in separate directories, even in a ZIP.
    signature = hashlib.sha256((ROOT / "SHA256SUMS").read_bytes())
    paths = [Path(name) for name in ("bench_solvers.py", "rerun.py", "verify.py", "requirements.txt")]
    paths.extend(f for package in ("data", "datasets", "models", "eval")
                 for f in Path(package).rglob("*.py"))
    for path in sorted(paths):
        signature.update(path.as_posix().encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    stamp = signature.hexdigest()
    settings = SimpleNamespace(profile=args.profile, output=args.output.resolve(),
                               label="fresh", bundle_sha256=stamp)
    folder = study.run(settings, "cpu")
    study.verify_legacy_run(folder)


if __name__ == "__main__":
    main()
