"""Resumable NLANN experiments. Launch with python -m eval.colab_study from the bundle root."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import re
import time
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np
import scipy
import torch

from bench_solvers import current_git_sha, jacobi_inverse, sha256_of
from eval.benchmark_timing import RGSWarmStart, measure_case
from eval.direction_probe import probe
from eval.experiment_cases import (
    DEFAULT_CONDITION_TARGETS, DEFAULT_SUITESPARSE, conditioning_cases, suitesparse_case, synthetic_cases,
)
from eval.probe_summary import METHODS as PROBE_METHODS, summarize_probes
from eval.run_experiments import THREAD_ENV, summarize

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "models/rgs/best.pt"
GUARD, TOL, LIMIT = 0.85, 1e-8, 1500
BAI = tuple(f"Bai/cdde{i}" for i in range(1, 7))
ARCHIVE = "d93844255e70c5abefb087bf58e49874581f365e"
TIMED_METHODS = ("zero", "jacobi_preconditioned", "jacobi_warm", "rgs_guarded")
SYNTHETIC = ("anisotropic_poisson", "advection_diffusion", "saddle_point")
CONDITIONING = tuple(f"shifted_laplacian_kappa_{k:g}" for k in DEFAULT_CONDITION_TARGETS)
EXPECTED_CASES = {
    "check": SYNTHETIC,
    "replicate": SYNTHETIC + CONDITIONING + DEFAULT_SUITESPARSE,
    "explain": ("saddle_point", "Bai/cdde2"),
    "directions": BAI,
    "timing": BAI,
}


@dataclass(frozen=True)
class Plan:
    mode: str
    horizons: tuple[int, ...]
    seed: int
    rhs_count: int
    rhs_types: tuple[str, ...] = ("gaussian",)
    restarts: tuple[int, ...] = (50,)
    repeats: int = 0
    warmups: int = 0


PLANS = {
    "check": Plan("timing", (4,), 42, 1, repeats=1, warmups=1),
    "replicate": Plan("timing", (4, 12), 42, 3, repeats=5, warmups=1),
    "explain": Plan("probe", (4, 8, 12), 42, 3, restarts=(20, 50, 100)),
    "directions": Plan("probe", (4, 8, 12), 20261219, 12, ("gaussian", "sparse"), (20, 50, 100)),
    "timing": Plan("timing", (4, 8, 12), 20261219, 12, ("gaussian", "sparse"), repeats=5, warmups=1),
}


def cases(profile):
    if profile in ("directions", "timing"):
        ids = BAI
    else:
        for case in synthetic_cases():
            if profile != "explain" or case.name == "saddle_point":
                yield case
        if profile == "check":
            return
        if profile == "replicate":
            yield from conditioning_cases(seed=42)
        ids = ("Bai/cdde2",) if profile == "explain" else DEFAULT_SUITESPARSE
    for name in ids:
        yield suitesparse_case(name, ROOT / "cache/suitesparse", offline=True)


def manufacture(case, plan, kind, rhs):
    """Use the same Gaussian draws across operators and a separate RNG for the sparse mask."""
    n = case.A.shape[0]
    x = np.random.default_rng(np.random.SeedSequence([plan.seed, rhs])).standard_normal(n)
    if kind == "sparse":
        rng = np.random.default_rng(np.random.SeedSequence([plan.seed, rhs, 1]))
        keep = rng.choice(n, max(1, round(0.05 * n)), replace=False)
        x_sparse = np.zeros_like(x)
        x_sparse[keep] = x[keep]
        x = x_sparse
    elif kind != "gaussian":
        raise ValueError(kind)
    return x, case.A @ x


def atomic(path, data):
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temp.write_bytes(data)
    temp.replace(path)


def encoded(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, indent=2).encode() + b"\n"


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def code_revision():
    revision = ROOT / "REVISION"
    return revision.read_text(encoding="utf-8").strip() if revision.is_file() else current_git_sha()


def env_info(device, timed):
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    details = dict(
        cpu=cpu, machine=platform.machine(), platform=platform.platform(), python=platform.python_version(),
        colab=any(key in os.environ for key in ("COLAB_RELEASE_TAG", "COLAB_GPU", "COLAB_BACKEND_VERSION")),
        numpy=np.__version__, scipy=scipy.__version__, torch=str(torch.__version__),
        threads=torch.get_num_threads(), thread_environment={k: os.getenv(k) for k in THREAD_ENV},
        model_device=device, solver_device="cpu", precision="float64",
        gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
        cuda=torch.version.cuda if device == "cuda" else None,
    )
    if timed:
        # Never pool timings from different VMs. A reboot starts a fresh directory.
        boot = Path("/proc/sys/kernel/random/boot_id")
        details["runtime"] = digest(boot.read_bytes())[:16] if boot.is_file() else uuid.uuid4().hex
    return details


def collect(case, plan, kind, h, model):
    rows = []
    for rhs in range(plan.rhs_count):
        x, b = manufacture(case, plan, kind, rhs)
        if plan.mode == "timing":
            trials = measure_case(case.A, b, spd=case.spd, warm_start=model, x_true=x,
                                  tol=TOL, restart=50, maxiter=LIMIT, fallback_ratio=GUARD,
                                  repeats=plan.repeats, warmups=plan.warmups)
            records = [dict(asdict(trial), restart=50) for trial in trials]
        else:
            if case.spd:
                raise ValueError("The direction study uses GMRES only")
            candidate, _, _ = model.propose(case.A, b)
            if not np.isfinite(candidate).all():
                raise ValueError(f"Nonfinite probe proposal: {case.name} {kind} RHS {rhs} horizon {h}")
            records = probe(case.A, b, x, jacobi_inverse(case.A) * b, candidate,
                            restarts=plan.restarts, tol=TOL, maxiter=LIMIT)
        for record in records:
            for field, value in record.items():
                if isinstance(value, (float, np.floating)) and not math.isfinite(value):
                    if plan.mode == "probe":
                        raise ValueError(f"Nonfinite probe {field}: {case.name} {kind} RHS {rhs} horizon {h}")
                    # The timing guard has already fallen back on a nonfinite
                    # proposal. Preserve the trial with a blank diagnostic.
                    record[field] = None
        rows.extend(dict(case=case.name, rhs_type=kind, rhs_index=rhs, horizon=h,
                         n=case.A.shape[0], nnz=case.A.nnz, **record) for record in records)
    return rows


def checkpoint(folder, name, compute, *, validate=None):
    """Store one complete block and its digest. An interrupted write can be retried."""
    path = folder / (name + ".json")
    if path.exists():
        result = json.loads(path.read_bytes())
        if result["sha256"] != digest(encoded(result["rows"])):
            raise ValueError(f"Corrupt block {name}. Move it aside and run again.")
        if validate:
            validate(result["rows"])
        return result["rows"], "resumed"
    rows = compute()
    if validate:
        validate(rows)
    atomic(path, encoded(dict(rows=rows, sha256=digest(encoded(rows)),
                              finished_utc=datetime.now(timezone.utc).isoformat())))
    return rows, "computed"


def time_tables(rows):
    """Pair inside each matrix, distribution and horizon, then summarize without pooling RHS types."""
    groups = defaultdict(list)
    for r in rows:
        for name in (r["case"], "ALL"):
            groups[name, r["rhs_type"], r["horizon"]].append(r)
    output = []
    for (case, kind, h), trials in groups.items():
        # summarize() also computes an unused per-system forward-error
        # median. None is not orderable with floats, so supply NaN only in
        # this transient diagnostic. Never impute missing times or errors.
        s = summarize([t if t["relative_forward_error"] is not None
                       else dict(t, relative_forward_error=math.nan) for t in trials])
        methods = s["methods"]
        w, j = methods["rgs_guarded"], methods["jacobi_warm"]
        p = s["paired_rgs_comparisons"]["jacobi_warm"]
        by_system = defaultdict(lambda: defaultdict(list))
        for row in trials:
            by_system[row["case"], row["rhs_index"]][row["method"]].append(row)
        gains = losses = mixed = 0
        for methods in by_system.values():
            jb = all(t["converged"] for t in methods["jacobi_warm"])
            rg = all(t["converged"] for t in methods["rgs_guarded"])
            gains += int(rg and not jb)
            losses += int(jb and not rg)
            mixed += int(len({bool(t["used_rgs"]) for t in methods["rgs_guarded"]}) > 1)
        output.append(dict(case=case, rhs_type=kind, horizon=h, systems=s["systems"],
                           convergence_gains=gains, convergence_losses=losses, mixed_acceptance=mixed,
                           accepted=w["systems_with_rgs_accepted"], neural_solved=w["systems_converged"],
                           jacobi_solved=j["systems_converged"], joint=p["jointly_converged_systems"],
                           median_ratio=p["median_total_time_ratio_rgs_over_baseline"],
                           faster=p["systems_with_lower_total_time"],
                           fewer=p["systems_with_fewer_iterations"],
                           median_delta=p["median_iteration_delta_rgs_minus_baseline"]))
    return output


def _validate_grid(rows, plan, matrices, kinds, horizons):
    """Check fresh blocks, resumed blocks and CSV exports against the same trial keys."""
    timed = plan.mode == "timing"
    expected = set(product(matrices, kinds, horizons, range(plan.rhs_count), plan.restarts,
                           TIMED_METHODS if timed else PROBE_METHODS, range(plan.repeats) if timed else (None,)))
    diagnostics = ("initial_residual", "relative_forward_error", "residual")
    diagnostics += (("proposal_residual", "graph_ms", "inference_ms", "solver_ms", "total_ms")
                    if timed else ("preconditioned_initial_residual", "residual_cosine"))
    for r in rows:
        key = (r["case"], r["rhs_type"], int(r["horizon"]), int(r["rhs_index"]), int(r["restart"]),
               r["method"], int(r["repeat"]) if timed else r.get("repeat"))
        if key not in expected:
            raise ValueError(f"Duplicate or unexpected trial {key}")
        expected.remove(key)
        matrix = matrices[r["case"]]
        if (int(r["n"]), int(r["nnz"])) != (matrix["order"], matrix["nnz"]):
            raise ValueError(f"Matrix mismatch for trial {key}")
        for field in diagnostics:
            if r[field] in (None, ""):
                if not timed and field != "residual_cosine":
                    raise ValueError(f"Missing probe {field} for trial {key}")
            elif not math.isfinite(float(r[field])):
                raise ValueError(f"Nonfinite {field} for trial {key}")
        residual = float(r["residual"]) if r["residual"] not in (None, "") else None
        success = int(r["exit_code"]) == 0 and residual is not None and 0 <= residual <= TOL
        if str(r["converged"]) != str(success) or not 0 <= int(r["iterations"]) <= LIMIT:
            raise ValueError(f"Inconsistent solver outcome for trial {key}")
        if timed:
            if r["solver"] != ("cg" if matrix["spd"] else "gmres") or not float(r["total_ms"] or 0) > 0:
                raise ValueError(f"Invalid solver or timing for trial {key}")
            used = str(r["used_rgs"])
            if used not in ("True", "False") or (
                used == "True" and (r["method"] != "rgs_guarded" or r["proposal_residual"] in (None, ""))
            ):
                raise ValueError(f"Invalid guard decision for trial {key}")
    if expected:
        raise ValueError(f"Missing {len(expected)} trials, including {next(iter(expected))}")


def verify_legacy_run(folder: Path) -> dict:
    """Verify a completed v1 or v2 Colab export without regenerating inputs or running solvers."""
    folder = Path(folder)
    proof = json.loads((folder / "complete.json").read_bytes())
    hashes = proof["sha256"]
    common = {"settings.json", "matrices.json", "trials.csv"}
    if not common <= hashes.keys():
        raise ValueError("Incomplete Colab manifest")
    for name, checksum in hashes.items():
        if Path(name).name != name or not checksum or sha256_of(folder / name) != checksum:
            raise ValueError(f"Invalid filename or checksum for {name}")
    settings = json.loads((folder / "settings.json").read_bytes())
    profile = settings["profile"]
    plan = PLANS.get(profile)
    if plan is None or settings["plan"] != json.loads(encoded(asdict(plan))):
        raise ValueError("Unrecognized Colab profile or plan")
    outputs = {"timing_summary.csv"} if plan.mode == "timing" else {"pairs.csv", "policies.csv"}
    if set(hashes) != common | outputs:
        raise ValueError("Unexpected or missing Colab outputs")
    if (settings["guard"], settings["tolerance"], settings["maxiter"]) != (GUARD, TOL, LIMIT):
        raise ValueError("Solver settings do not match the pilot extension")
    if settings["checkpoint_sha256"] != sha256_of(CHECKPOINT) or not settings["checkpoint_sha256"]:
        raise ValueError("Checkpoint mismatch")
    matrices = json.loads((folder / "matrices.json").read_bytes())
    if set(matrices) != set(EXPECTED_CASES[profile]):
        raise ValueError("Matrix set does not match the profile")
    with (folder / "trials.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != proof["rows"]:
        raise ValueError("Manifest row count mismatch")
    _validate_grid(rows, plan, matrices, plan.rhs_types, plan.horizons)
    return dict(profile=profile, mode=plan.mode, rows=len(rows), sha256=hashes)


def run(args, device):
    plan = PLANS[args.profile]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but unavailable. Select a GPU runtime in Colab.")
    meta = dict(profile=args.profile, plan=asdict(plan), guard=GUARD, tolerance=TOL, maxiter=LIMIT,
                code_base=ARCHIVE, code_revision=code_revision(), bundle_sha256=args.bundle_sha256,
                checkpoint_sha256=sha256_of(CHECKPOINT), environment=env_info(device, plan.mode == "timing"))
    run_id = digest(encoded(meta))[:12]
    folder = args.output / args.label / f"{args.profile}-{device}-{run_id}"
    blocks = folder / "blocks"
    blocks.mkdir(parents=True, exist_ok=True)
    atomic(folder / "settings.json", encoded(meta))
    print(f"{device} / {args.profile}  ->  {folder}", flush=True)
    models = {h: RGSWarmStart.from_checkpoint(CHECKPOINT, horizon=h, device=device) for h in plan.horizons}
    all_rows, matrices = [], {}
    start = time.monotonic()
    for ix, case in enumerate(cases(args.profile)):
        diag = case.A.diagonal()
        matrices[case.name] = dict(provenance=case.provenance, order=case.A.shape[0], nnz=case.A.nnz,
                                   spd=case.spd, condition=case.condition_number,
                                   diagonal_min=float(diag.min()), diagonal_max=float(diag.max()))
        for kind in plan.rhs_types:
            # Rotate the horizon that runs first across matrices.
            hs = plan.horizons
            offset = ix % len(hs)
            for h in hs[offset:] + hs[:offset]:
                name = f"{case.name.replace('/', '_')}-{kind}-h{h}"
                rows, status = checkpoint(
                    blocks, name, lambda: collect(case, plan, kind, h, models[h]),
                    validate=lambda block: _validate_grid(
                        block, plan, {case.name: matrices[case.name]}, (kind,), (h,)),
                )
                all_rows.extend(rows)
                print(f"{time.monotonic()-start:6.1f}s  {name}  {status}  ({len(all_rows)} rows)", flush=True)
    if set(matrices) != set(EXPECTED_CASES[args.profile]):
        raise ValueError("Matrix set does not match the profile")
    _validate_grid(all_rows, plan, matrices, plan.rhs_types, plan.horizons)
    tables = {"trials": all_rows}
    if plan.mode == "timing":
        tables["timing_summary"] = time_tables(all_rows)
    else:
        tables["pairs"], tables["policies"] = summarize_probes(all_rows)
    atomic(folder / "matrices.json", encoded(matrices))
    checksums = {p: sha256_of(folder / p) for p in ("settings.json", "matrices.json")}
    for key, records in tables.items():
        data = csv_bytes(records)
        atomic(folder / (key + ".csv"), data)
        checksums[key + ".csv"] = digest(data)
    atomic(folder / "complete.json", encoded(dict(sha256=checksums, rows=len(all_rows))))
    print(f"COMPLETE {folder}", flush=True)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--profile", choices=PLANS)
    task.add_argument("--verify-only", type=Path, metavar="DIR",
                      help="Verify a completed Colab export without launching any experiments.")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto", "both"), default="auto")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--label", default="study01")
    parser.add_argument("--bundle-sha256")
    args = parser.parse_args()
    if args.verify_only is not None:
        print(json.dumps(verify_legacy_run(args.verify_only), indent=2))
        raise SystemExit(0)
    if args.output is None or args.bundle_sha256 is None:
        parser.error("--profile also requires --output and --bundle-sha256")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", args.label):
        parser.error("Use 1–48 letters, digits, hyphens or underscores in the run label.")
    if not re.fullmatch("[a-f0-9]{64}", args.bundle_sha256):
        parser.error("Use the digest of the verified bundle.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.device in ("both", "cuda") and not torch.cuda.is_available():
        parser.error("No GPU detected. Select a Colab GPU or choose cpu.")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    for d in (["cpu", "cuda"] if args.device == "both" else [args.device]):
        run(args, d)
