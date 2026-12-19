"""Run the pre-specified sequence study. Analysis is a separate, read-only-input command."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import importlib.util
import os
from pathlib import Path
import platform
import re
import resource
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

from bench_solvers import current_git_sha, sha256_of
from eval.benchmark_timing import RGSWarmStart
from eval.colab_study import atomic, checkpoint, digest, encoded, env_info
from eval.sequence_cases import CHECK, DEV, ROOT, SEEDS, TEST, WORKLOADS, csr_hash, load_case, manufacture
from eval.sequence_solvers import GUARD, LIMIT, METHODS, RESTART, TOL, SequenceSolver

MODEL = ROOT / "models/rgs/best.pt"
PROTOCOL = ROOT / "docs/protocol.md"
MODEL_SHA = "3703f0b4dbfac78bcdb37c177bb75f5799d5ee75676ce9d1c5f7e73f8a55c1dc"
ABLATIONS = ("lu",) + tuple(f"adaptive_h{h}_{rule}" for h in (2, 4, 8, 16) for rule in ("skip", "always"))
PROFILES = {
    "sequence_check": (CHECK, (7,), 4, 1, METHODS),
    "sequence_dev": (DEV, (41,), 20, 1, METHODS),
    "sequence_test": (TEST, SEEDS, 32, 3, METHODS),
    "ablation": (TEST, SEEDS, 32, 3, ABLATIONS),
}
FIELDS = ("case family n nnz workload seed repeat step method position solver status converged exit_code "
          "iterations residual forward_error setup_ms total_ms proposal_ms solver_ms graph_ms inference_ms "
          "attempted accepted skipped fallback projection_failed nonfinite_proposal rank history_size "
          "proposal_residual peak_rss_mib peak_gpu_mib error").split()


def plan(profile):
    cases, seeds, steps, repeats, methods = PROFILES[profile]
    return dict(profile=profile, cases=list(cases), seeds=list(seeds), steps=steps, repeats=repeats,
                methods=list(methods), workloads=list(WORKLOADS), tolerance=TOL, maxiter=LIMIT,
                restart=RESTART, guard=GUARD, history=8, skip_after=8, skip_for=8)


def source_digest():
    files = [ROOT / "bench_solvers.py", PROTOCOL, ROOT / "docs/matrix_sources.json"]
    for folder in ("data", "datasets", "eval", "models"):
        files.extend(sorted((ROOT / folder).glob("*.py")))
    return digest(encoded({str(p.relative_to(ROOT)): sha256_of(p) for p in files}))


def settings(profile, device, bundle_sha256):
    if sha256_of(MODEL) != MODEL_SHA:
        raise ValueError("Original checkpoint SHA-256 mismatch")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested without a GPU runtime")
    rev = ROOT / "REVISION"
    revision = rev.read_text().strip() if rev.exists() else current_git_sha()
    env = env_info(device, timed=True)
    env.update(platform=platform.platform(), colab=bool(os.environ.get("COLAB_RELEASE_TAG")
               or os.environ.get("COLAB_BACKEND_VERSION") or os.environ.get("COLAB_GPU")
               or (Path("/content").exists() and importlib.util.find_spec("google")
                   and importlib.util.find_spec("google.colab"))))
    return {**plan(profile), "environment": env, "protocol_sha256": sha256_of(PROTOCOL),
            "checkpoint_sha256": MODEL_SHA, "bundle_sha256": bundle_sha256, "code_revision": revision,
            "source_sha256": source_digest()}


def build(case, name, models):
    if name in ABLATIONS and name != "lu":
        _, history, rule = name.split("_")
        return SequenceSolver(case.A, case.spd, "adaptive", history=int(history[1:]), skip=rule == "skip")
    return SequenceSolver(case.A, case.spd, name, model=models.get(name))


def _failure(exc):
    msg = str(exc)
    memory = isinstance(exc, MemoryError) or any(k in msg.lower() for k in (
        "out of memory", "cannot allocate", "allocate memory", "cuda error", "insufficient resources"))
    return dict(status="resource_error" if memory else "solver_error", error=f"{type(exc).__name__}: {msg[:220]}",
                converged=False, accepted=False, attempted=False, fallback=False, skipped=False)


NUMERICAL_ERRORS = (MemoryError, RuntimeError, np.linalg.LinAlgError, FloatingPointError, OverflowError)


def measure(case, name, models, pairs, repeat, position):
    """Create fresh state and charge all setup to step zero. The solver never sees truth."""
    cuda = name in models and models[name].device.type == "cuda"
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    fail = None
    start = time.perf_counter_ns()
    try:
        solver = build(case, name, models)
    except NUMERICAL_ERRORS as exc:
        fail = _failure(exc)
    setup = (time.perf_counter_ns() - start) / 1e6
    for step, (x, b) in enumerate(pairs):
        charge = setup if step == 0 else 0.
        if fail is not None:
            row = dict(fail, total_ms=charge)
        else:
            start = time.perf_counter_ns()
            try:
                row = solver.solve(b)
                if cuda:
                    torch.cuda.synchronize()
                row["total_ms"] = charge + (time.perf_counter_ns()-start) / 1e6
                estimate = row.pop("solution")
                with np.errstate(invalid="ignore", over="ignore"):
                    err = float(np.linalg.norm(estimate - x) / (np.linalg.norm(x) or 1.))
                row.update(forward_error=err if math.isfinite(err) else None,
                           status="ok" if row["converged"] else "nonconverged")
            except NUMERICAL_ERRORS as exc:
                # A solver exception invalidates its history for the remaining steps.
                fail = _failure(exc)
                row = dict(fail, total_ms=charge + (time.perf_counter_ns()-start)/1e6)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        row.update(step=step, method=name, repeat=repeat, position=position, setup_ms=charge,
                   peak_rss_mib=rss / (1024**2 if sys.platform == "darwin" else 1024),
                   peak_gpu_mib=torch.cuda.max_memory_allocated()/1024**2 if cuda else None)
        yield row


def check_block(rows, cfg, name, workload, seed):
    expected = set(itertools.product(cfg["methods"], range(cfg["repeats"]), range(cfg["steps"])))
    for r in rows:
        if (r["case"], r["workload"], r["seed"]) != (name, workload, seed):
            raise ValueError("Block has incorrect stream")
        key = (r["method"], r["repeat"], r["step"])
        if key not in expected:
            raise ValueError(f"Duplicate or unexpected trial {key}")
        expected.remove(key)
        if r["converged"] != (r["status"] == "ok") or (r["converged"] and not (
                r["exit_code"] == 0 and 0 <= r["residual"] <= TOL and r["total_ms"] > 0)):
            raise ValueError(f"Inconsistent convergence {key}")
        if r["step"] and r["setup_ms"] != 0:
            raise ValueError("Duplicate setup cost")
    if expected:
        raise ValueError("Incomplete trial grid")


def collect(case, cfg, kind, seed, models, offset):
    pairs = list(manufacture(case, kind, seed, cfg["steps"]))
    methods = cfg["methods"]
    rows = []
    for repeat in range(cfg["repeats"]):
        k = (offset + repeat) % len(methods)
        for position, name in enumerate(methods[k:] + methods[:k]):
            for row in measure(case, name, models, pairs, repeat, position):
                rows.append(dict(case=case.name, family=case.family, workload=kind, seed=seed,
                                 n=case.A.shape[0], nnz=case.A.nnz, **row))
    return rows


def run(args):
    cfg = settings(args.profile, args.device, args.bundle_sha256 or source_digest())
    run_id = digest(encoded(cfg))[:16]
    folder = args.output / args.label / f"{args.profile}-{args.device}-{run_id}"
    blocks = folder / "blocks"
    blocks.mkdir(parents=True, exist_ok=True)
    proof = folder / "complete.json"
    if proof.exists():
        record = json.loads(proof.read_text())
        if any(sha256_of(folder/k) != v for k, v in record["sha256"].items()):
            raise ValueError(f"Corrupt completed run at {folder}")
        print(f"COMPLETE {folder}", flush=True)
        return folder
    atomic(folder / "settings.json", encoded(cfg))
    print(f"Workspace {folder} on {cfg['environment']['runtime']}", flush=True)
    models = {m: RGSWarmStart.from_checkpoint(MODEL, horizon=int(m[3:]), device=args.device)
              for m in cfg["methods"] if m.startswith("rgs")}
    matrices = {}
    total = len(cfg["cases"]) * len(cfg["workloads"]) * len(cfg["seeds"])
    count = done = 0
    start = time.monotonic()
    # Stream the final CSV so process memory does not grow with the number of blocks.
    temp = folder / "trials.csv.tmp"
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        for name in cfg["cases"]:
            case = load_case(name, offline=not args.fetch)
            matrices[name] = dict(family=case.family, n=case.A.shape[0], nnz=case.A.nnz, spd=case.spd,
                                  csr_sha256=csr_hash(case.A), provenance=case.provenance)
            # Separate untimed state. Never use the first measured solution to warm anything.
            warmup = list(manufacture(case, "independent", 9001, 1))
            for method in cfg["methods"]:
                list(measure(case, method, models, warmup, -1, 0))
            for kind, seed in itertools.product(cfg["workloads"], cfg["seeds"]):
                key = f"{name.replace('/', '_')}-{kind}-{seed}"
                rows, result = checkpoint(
                    blocks, key, lambda: collect(case, cfg, kind, seed, models, done),
                    validate=lambda block: check_block(block, cfg, name, kind, seed),
                )
                writer.writerows(rows)
                count += len(rows)
                done += 1
                print(f"PROGRESS {done}/{total} {key} {result} ({count} rows) {time.monotonic()-start:.1f}s",
                      flush=True)
    temp.replace(folder / "trials.csv")
    atomic(folder / "matrices.json", encoded(matrices))
    hashes = {f: sha256_of(folder/f) for f in ("settings.json","matrices.json","trials.csv")}
    atomic(proof, encoded(dict(rows=count, sha256=hashes, completed_utc=datetime.now(timezone.utc).isoformat())))
    print(f"COMPLETE {folder}", flush=True)
    return folder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=PROFILES, default="sequence_check")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--output", type=Path, default=ROOT/"reports"/"sequences")
    p.add_argument("--label", default="study01")
    p.add_argument("--bundle-sha256")
    p.add_argument("--fetch", action="store_true", help="Download missing pinned matrices from SuiteSparse")
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]{1,48}", args.label):
        p.error("Invalid run label")
    if args.bundle_sha256 and not re.fullmatch("[a-f0-9]{64}", args.bundle_sha256):
        p.error("Invalid bundle digest")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(args)


if __name__ == "__main__":
    main()
