"""
Phase 1 miniature dry-run script.

This orchestrates a small end-to-end dataset build covering:
    1. Curated SuiteSparse/Matrix Market matrices (small exemplars).
    2. Synthetic Poisson, convection–diffusion, circuit, and banded SPD samples.
    3. Split manifest + basic QA metrics.

Usage
-----
    python dry_run.py --dataset-root ./dataset_root --cache-dir ./cache

The script prints a short summary of residual ratios and baseline iterations for
every generated sample.  All downloads are cached under ``--cache-dir``.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from collections import defaultdict
from typing import Dict, List, Optional
from urllib.parse import urlparse

import numpy as np

from datasets import (
    io_utils,
    qa_checks,
    split_manifest,
    suitesparse_curate,
    synth_circuit_mna,
    synth_convdiff,
    synth_poisson,
    synth_structured_spd,
    synth_random_linear,
)


CURATED_MINISET = [
    {
        "domain": "poisson",
        "source": "https://sparse.tamu.edu/mat/HB/bcsstk03.tar.gz?download",
        "seed": 1234,
    },
    {
        "domain": "poisson",
        "source": "https://sparse.tamu.edu/mat/HB/bcsstk11.tar.gz?download",
        "seed": 1235,
    },
    {
        "domain": "convecdiff",
        "source": "https://sparse.tamu.edu/mat/Bai/cdde2.tar.gz",
        "seed": 2234,
    },
    {
        "domain": "circuits",
        "source": "https://sparse.tamu.edu/mat/Rajat/rajat04.tar.gz",
        "seed": 3234,
    },
]


GLOBAL_SEED = 20240301


def next_uid(counters: Dict[str, int], domain: str, offset: int = 0) -> str:
    counters[domain] += 1
    return f"{counters[domain] + offset:06d}"


def run_curated(
    root: pathlib.Path,
    cache_dir: pathlib.Path,
    counters: Dict[str, int],
    *,
    curated_cache: Optional[str] = None,
) -> None:
    for item in CURATED_MINISET:
        uid = next_uid(counters, item["domain"], offset=100)

        local_path = None
        if curated_cache:
            cache_dir_override = pathlib.Path(curated_cache)
            candidate_name = pathlib.Path(urlparse(item["source"]).path).name
            candidate = cache_dir_override / candidate_name
            if candidate.exists():
                local_path = str(candidate)

        suitesparse_curate.process_matrix(
            root=root,
            domain=item["domain"],
            uid=uid,
            path_or_url=item["source"],
            rng_seed=item["seed"],
            cache_dir=cache_dir,
            global_seed=GLOBAL_SEED,
            local_path=local_path,
        )


def run_synthetic(root: pathlib.Path, counters: Dict[str, int]) -> None:
    # Poisson grids
    for nx in (32, 64):
        uid = next_uid(counters, "poisson")
        synth_poisson.generate_sample(
            nx,
            nx,
            root=root,
            uid=uid,
            domain="poisson",
            rng_seed=5000 + nx,
            alpha=0.01,
            bc_type="dirichlet" if nx == 32 else "neumann",
            global_seed=GLOBAL_SEED,
        )
    uid = next_uid(counters, "poisson")
    synth_poisson.generate_sample(
        128,
        128,
        root=root,
        uid=uid,
        domain="poisson",
        rng_seed=5128,
        alpha=0.05,
        k_field=lambda x, y: 1.0 + 0.5 * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y),
        bc_type="mixed",
        global_seed=GLOBAL_SEED,
    )

    # Convection–diffusion grids
    uid = next_uid(counters, "convecdiff")
    synth_convdiff.generate_sample(
        64,
        64,
        root=root,
        uid=uid,
        domain="convecdiff",
        nu=1e-2,
        vx=10.0,
        vy=5.0,
        scheme="upwind",
        rng_seed=6064,
        global_seed=GLOBAL_SEED,
    )
    uid = next_uid(counters, "convecdiff")
    synth_convdiff.generate_sample(
        64,
        64,
        root=root,
        uid=uid,
        domain="convecdiff",
        nu=5e-3,
        vx=20.0,
        vy=-10.0,
        scheme="stabilized",
        rng_seed=7064,
        global_seed=GLOBAL_SEED,
    )

    # Circuit synthetic sample
    uid = next_uid(counters, "circuits")
    synth_circuit_mna.generate_sample(
        root=root,
        uid=uid,
        domain="circuits",
        config=synth_circuit_mna.CircuitConfig(
            num_nodes=50,
            num_resistors=120,
            num_voltage_sources=8,
            r_bounds=(1e-1, 1e2),
        ),
        rng_seed=9001,
        global_seed=GLOBAL_SEED,
    )

    # Banded SPD samples
    uid = next_uid(counters, "structured_spd")
    synth_structured_spd.generate_sample(
        n=512,
        bandwidth=3,
        root=root,
        uid=uid,
        domain="structured_spd",
        rng_seed=4512,
        global_seed=GLOBAL_SEED,
    )
    uid = next_uid(counters, "structured_spd")
    synth_structured_spd.generate_sample(
        n=2048,
        bandwidth=5,
        root=root,
        uid=uid,
        domain="structured_spd",
        rng_seed=5048,
        global_seed=GLOBAL_SEED,
    )


def run_random_linear(root: pathlib.Path, counters: Dict[str, int]) -> None:
    configs = [
        {
            "subtype": "spd_dense",
            "params": {"n": 256, "kappa_target": 1e2},
            "seed": 8101,
        },
        {
            "subtype": "spd_dense",
            "params": {"n": 256, "kappa_target": 1e4},
            "seed": 8102,
        },
        {
            "subtype": "spd_sparse_lap",
            "params": {"n": 2048, "edge_prob": 0.005, "kappa_target": 1e2},
            "seed": 8201,
        },
        {
            "subtype": "spd_sparse_lap",
            "params": {"n": 2048, "edge_prob": 0.005, "kappa_target": 1e3},
            "seed": 8202,
        },
        {
            "subtype": "nonsym_sparse",
            "params": {"n": 2048, "density": 0.005, "kappa_target": 1e3, "skew_strength": 0.3},
            "seed": 8301,
        },
        {
            "subtype": "kkt",
            "params": {"n_primal": 1024, "n_constraints": 300, "density": 0.004, "kappa_H": 1e3},
            "seed": 8401,
        },
    ]

    for cfg in configs:
        uid = next_uid(counters, "random_linear")
        synth_random_linear.generate_sample(
            root=root,
            uid=uid,
            domain="random_linear",
            subtype=cfg["subtype"],
            params=cfg["params"],
            rng_seed=cfg["seed"],
            global_seed=GLOBAL_SEED,
        )


def build_manifest(root: pathlib.Path) -> Dict[str, List[Dict]]:
    samples = split_manifest.scan_samples(root)
    spec = {
        "poisson": split_manifest.SplitSpec(
            train_sizes=[32 * 32],
            val_sizes=[64 * 64],
            test_sizes=[128 * 128],
            test_ids=["000104", "000105"],
        ),
        "convecdiff": split_manifest.SplitSpec(
            train_ids=["000001"],
            val_ids=["000002"],
            test_ids=["000103"],
        ),
        "circuits": split_manifest.SplitSpec(
            train_ids=["000001"],
            test_ids=["000102"],
        ),
        "structured_spd": split_manifest.SplitSpec(
            train_sizes=[512],
            test_sizes=[2048],
        ),
        "random_linear": split_manifest.SplitSpec(
            train_ids=["000001", "000003"],
            val_ids=["000005"],
            test_ids=["000002", "000004", "000006"],
        ),
    }
    manifest = split_manifest.split_by_family(samples, spec)
    split_manifest.write_manifest(manifest, root / "manifest.json")
    return manifest


def print_metrics(root: pathlib.Path) -> None:
    samples = split_manifest.scan_samples(root)
    print("\nSample QA summary\n-----------------")
    for sample in samples:
        A = io_utils.mmread_csr(sample.path / io_utils.DEFAULT_MATRIX_FILENAME)
        b = np.load(sample.path / io_utils.B_FILENAME)
        x_true = np.load(sample.path / io_utils.X_TRUE_FILENAME)

        if b.ndim > 1:
            b_vec = b[:, 0]
        else:
            b_vec = b

        zero_resid = np.linalg.norm(A.dot(np.zeros_like(b_vec)) - b_vec) / np.linalg.norm(b_vec)
        diag = A.diagonal()
        safe_diag = np.where(np.abs(diag) > 0, diag, 1.0)
        jacobi_x0 = b_vec / safe_diag
        jacobi_resid = np.linalg.norm(A.dot(jacobi_x0) - b_vec) / np.linalg.norm(b_vec)
        true_resid = np.linalg.norm(A.dot(x_true if x_true.ndim == 1 else x_true[:, 0]) - b_vec) / np.linalg.norm(b_vec)

        baseline = sample.meta.get("baseline_iters", {})
        print(
            f"{sample.domain:15s} n={sample.n:<8d} uid={sample.uid}  "
            f"r0_res={zero_resid:.2e}  jacobi_res={jacobi_resid:.2e}  "
            f"x*_res={true_resid:.2e}  baseline={baseline}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 1 dataset dry-run generator.")
    parser.add_argument("--dataset-root", type=pathlib.Path, required=True)
    parser.add_argument("--cache-dir", type=pathlib.Path, required=True)
    parser.add_argument("--skip-curated", dest="skip_curated", action="store_true", help="Skip curated downloads (default).")
    parser.add_argument("--no-skip-curated", dest="skip_curated", action="store_false", help="Include curated downloads if available.")
    parser.set_defaults(skip_curated=True)
    parser.add_argument("--curated-cache", type=str, default=None, help="Directory containing pre-downloaded curated matrices.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    io_utils.ensure_dir(args.dataset_root)
    io_utils.ensure_dir(args.cache_dir)

    counters = defaultdict(int)
    run_synthetic(args.dataset_root, counters)
    run_random_linear(args.dataset_root, counters)
    if args.skip_curated:
        print("Skipping curated downloads (--skip-curated).")
    else:
        run_curated(
            args.dataset_root,
            args.cache_dir,
            counters,
            curated_cache=args.curated_cache,
        )
    manifest = build_manifest(args.dataset_root)
    print(json.dumps(manifest, indent=2))
    print_metrics(args.dataset_root)


if __name__ == "__main__":
    main()
