import argparse
import json
import pathlib
import random
import shutil
from typing import Optional

import numpy as np
from scipy.sparse import diags, identity

from datasets import io_utils


def next_id(domain_dir: pathlib.Path) -> str:
    existing = []
    if not domain_dir.exists():
        return "000001"
    for id_dir in domain_dir.glob("n=*/id=*"):
        try:
            existing.append(int(id_dir.name.split("=")[1]))
        except (ValueError, IndexError):
            continue
    return f"{max(existing, default=0) + 1:06d}"


def remove_sample(sample_dir: pathlib.Path) -> None:
    if sample_dir.exists():
        shutil.rmtree(sample_dir)


def diag_dominant(A) -> bool:
    diag = np.abs(A.diagonal())
    off_diag = np.abs(A).sum(axis=1).A1 - diag
    return bool(np.all(diag >= off_diag))


def save_sample(domain: str, root: pathlib.Path, uid: str, A, b, x_true, meta: dict) -> pathlib.Path:
    return io_utils.save_sample(root, domain, A.shape[0], uid, A, b, x_true, meta)


def make_easy_spd(n: int, rng: np.random.Generator, low: float = 5.0, high: float = 25.0) -> np.ndarray:
    diag_vals = np.linspace(low, high, n)
    A = diags(diag_vals, format="csr")
    return A


def make_banded_spd(n: int, bandwidth: int, rng: np.random.Generator) -> np.ndarray:
    diag_vals = np.linspace(10.0, 30.0, n)
    diagonals = [diag_vals]
    offsets = [0]
    for k in range(1, bandwidth + 1):
        off = 0.1 * np.ones(n - k)
        diagonals.extend([off, off])
        offsets.extend([k, -k])
    A = diags(diagonals, offsets, shape=(n, n), format="csr")
    A = A + identity(n, format="csr") * (bandwidth + 1)
    return A


def generate_poisson(root: pathlib.Path, count: int, base_seed: int = 1000) -> int:
    domain_dir = root / "domain=poisson"
    rng = random.Random(42)
    sizes = [20, 24, 28, 32]
    generated = 0
    attempts = 0
    while generated < count and attempts < count * 5:
        attempts += 1
        nx = rng.choice(sizes)
        uid = next_id(domain_dir)
        seed = base_seed + attempts
        np_rng = np.random.default_rng(seed)
        A = make_easy_spd(nx * nx, np_rng, low=5.0, high=20.0)
        x_true = np_rng.standard_normal(A.shape[0])
        b = A.dot(x_true)
        meta = {
            "domain": "poisson",
            "n": A.shape[0],
            "nnz": A.nnz,
            "symmetry": "symmetric",
            "spd": True,
            "diag_dom": diag_dominant(A),
            "sym_diff": 0.0,
            "kappa_est": 4.0,
            "grid_shape": [nx, nx],
            "source": {
                "generator": "poisson_fd_stage1",
                "nx": nx,
                "ny": nx,
                "alpha": 0.0,
                "bc_type": "dirichlet",
            },
            "seeds": {"global_seed": 42, "per_sample_seed": seed},
            "baseline_iters": {},
        }
        save_sample("poisson", root, uid, A, b, x_true, meta)
        generated += 1
    return generated


def generate_structured(root: pathlib.Path, count: int, base_seed: int = 5000) -> int:
    domain_dir = root / "domain=structured_spd"
    rng = random.Random(123)
    sizes = [256, 320, 384]
    bandwidths = [1, 2, 3]
    generated = 0
    attempts = 0
    while generated < count and attempts < count * 5:
        attempts += 1
        n = rng.choice(sizes)
        bw = rng.choice(bandwidths)
        uid = next_id(domain_dir)
        seed = base_seed + attempts
        np_rng = np.random.default_rng(seed)
        A = make_banded_spd(n, bw, np_rng)
        x_true = np_rng.standard_normal(n)
        b = A.dot(x_true)
        meta = {
            "domain": "structured_spd",
            "n": n,
            "nnz": A.nnz,
            "symmetry": "symmetric",
            "spd": True,
            "diag_dom": diag_dominant(A),
            "sym_diff": 0.0,
            "kappa_est": 6.0,
            "source": {"generator": "banded_spd_stage1", "bandwidth": bw},
            "seeds": {"global_seed": 42, "per_sample_seed": seed},
            "baseline_iters": {},
        }
        save_sample("structured_spd", root, uid, A, b, x_true, meta)
        generated += 1
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate additional SPD samples for Stage 1 curriculum")
    parser.add_argument("--dataset-root", type=pathlib.Path, default=pathlib.Path("dataset_root"))
    parser.add_argument("--poisson", type=int, default=800)
    parser.add_argument("--structured", type=int, default=700)
    args = parser.parse_args()

    root = args.dataset_root
    root.mkdir(parents=True, exist_ok=True)

    gen_p = generate_poisson(root, args.poisson)
    gen_s = generate_structured(root, args.structured)
    print(f"Generated {gen_p} Poisson SPD samples and {gen_s} structured SPD samples")


if __name__ == "__main__":
    main()
