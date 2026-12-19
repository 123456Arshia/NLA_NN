"""Recover whole sequence checkpoints. Never create a single-VM study export."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from datetime import datetime
import io
import itertools
import json
import math
import os
from pathlib import Path
import re
import sys
import zipfile

if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from eval import sequence_study as study
from eval.colab_study import atomic, checkpoint, digest, encoded


def snapshot(path, stack):
    """Read an original run folder or a ZIP with one run, without extracting paths."""
    if path.is_dir():
        return path
    archive = stack.enter_context(zipfile.ZipFile(path))
    names = archive.namelist()
    configs = [n for n in names if n.split("/")[-1] == "settings.json"]
    if len(configs) != 1 or len(names) != len(set(names)):
        raise ValueError(f"Expected one run and unique ZIP members in {path}")
    return zipfile.Path(archive, at=configs[0][:-len("settings.json")])


def validate_settings(cfg):
    profile = cfg["profile"]
    if profile not in study.PROFILES or any(cfg[k] != v for k, v in study.plan(profile).items()):
        raise ValueError("Settings disagree with the frozen study plan")
    if (cfg["source_sha256"] != study.source_digest()
            or cfg["protocol_sha256"] != study.sha256_of(study.PROTOCOL)
            or cfg["checkpoint_sha256"] != study.MODEL_SHA
            or not re.fullmatch("[a-f0-9]{64}", cfg["bundle_sha256"])
            or not cfg["code_revision"]):
        raise ValueError("Verify the study source, protocol, checkpoint and bundle identifiers")
    env = cfg["environment"]
    if (not re.fullmatch(r"[a-f0-9]{16,32}", env["runtime"]) or env["precision"] != "float64"
            or env["threads"] != 1
            or env["model_device"] != "cpu" or env["solver_device"] != "cpu"):
        raise ValueError("Only identified, single-threaded CPU sequence runs are recoverable")
    return {k: v for k, v in cfg.items() if k != "environment"}


def streams(cfg):
    grid = itertools.product(cfg["cases"], cfg["workloads"], cfg["seeds"])
    return {f"{case.replace('/', '_')}-{kind}-{seed}":
            dict(case=case, workload=kind, seed=seed, offset=offset)
            for offset, (case, kind, seed) in enumerate(grid)}


def validate_rows(rows, cfg, slot, matrix):
    study.check_block(rows, cfg, slot["case"], slot["workload"], slot["seed"])
    methods = cfg["methods"]
    for i, row in enumerate(rows):
        position = row["position"]
        repeat = row["repeat"]
        if (not 0 <= position < len(methods)
                or (repeat * len(methods) + position) * cfg["steps"] + row["step"] != i
                or row["method"] != methods[(slot["offset"] + repeat + position) % len(methods)]):
            raise ValueError("Incorrect block position or method rotation")
        if any(row[k] != matrix[k] for k in ("family", "n", "nnz")):
            raise ValueError("Unexpected operator metadata")
        if (row["status"] not in ("ok", "nonconverged", "solver_error", "resource_error")
                or not 0 <= row["setup_ms"] <= row["total_ms"] < math.inf):
            raise ValueError("Invalid status or recorded time")


def ratios(rows, cfg):
    """All methods, steps and repeats in this comparison come from the same block."""
    totals = {m: [0.] * cfg["repeats"] for m in cfg["methods"]}
    failed = set()
    for row in rows:
        totals[row["method"]][row["repeat"]] += row["total_ms"]
        if not row["converged"]:
            failed.add(row["method"])
    costs = {m: float(np.median(times)) for m, times in totals.items() if m not in failed}
    controls = [(time, name) for name, time in costs.items() if not name.startswith("adaptive")]
    best, winner = min(controls, default=(None, None))
    for name in totals:
        if name.startswith("adaptive"):
            candidate = costs.get(name)
            yield dict(method=name, candidate_ms=candidate, fastest=winner, fastest_ms=best,
                       ratio=candidate / best if best and candidate else None)


def write_csv(path, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, buffer.getvalue().encode())


class Recovery:
    def __init__(self, output):
        self.output = output
        self.segments = output / "segments"
        self.manifest = output / "recovery.json"
        self.design = None
        self.matrices = {}
        self.blocks = {}
        self.settings = {}

    def register(self, raw):
        cfg = json.loads(raw)
        spec = validate_settings(cfg)
        if self.design is None:
            self.design = spec
            self.slots = streams(spec)
            for name in spec["cases"]:
                case = study.load_case(name, offline=True)
                self.matrices[name] = dict(family=case.family, n=case.A.shape[0], nnz=case.A.nnz,
                                           csr_sha256=study.csr_hash(case.A))
        elif self.design != spec:
            raise ValueError("Conflicting study designs, bundles or revisions")
        sid = digest(raw)
        self.settings[sid] = cfg
        return sid

    def accept(self, sid, key, raw):
        if key not in self.slots:
            raise ValueError(f"Unexpected block {key}")
        slot = self.slots[key]
        record = json.loads(raw)
        rows = record["rows"]
        if record["sha256"] != digest(encoded(rows)):
            raise ValueError(f"Corrupt checkpoint digest for {key}")
        if datetime.fromisoformat(record["finished_utc"]).utcoffset() is None:
            raise ValueError(f"Missing checkpoint time zone for {key}")
        validate_rows(rows, self.design, slot, self.matrices[slot["case"]])
        env = self.settings[sid]["environment"]
        identity = dict(**slot, runtime=env["runtime"], settings_sha256=sid, block_sha256=digest(raw),
                        rows_sha256=record["sha256"], finished_utc=record["finished_utc"],
                        statuses=dict(Counter(r["status"] for r in rows)))
        if self.blocks.setdefault(key, identity) != identity:
            raise ValueError(f"Conflicting duplicate {key}. Keep independent runs separate.")

    def load(self, sources):
        """Validate the union before copying anything. Never alter original checkpoints."""
        if any(self.output.resolve().is_relative_to(p.resolve()) for p in sources):
            raise ValueError("Keep the recovery directory outside the source runs")
        old = {}
        stored = []
        if self.manifest.exists():
            old = json.loads(self.manifest.read_bytes())
            stored = sorted(p for p in self.segments.iterdir() if p.is_dir())
        elif self.output.exists() and any(self.output.iterdir()):
            raise ValueError("Choose an empty recovery directory separate from all source runs")
        pending = {}
        with ExitStack() as stack:
            for path in [*stored, *sources]:
                root = snapshot(path, stack)
                settings = root / "settings.json"
                sid = self.register(settings.read_bytes())
                if path in stored and path.name != sid:
                    raise ValueError(f"Changed settings in {path}")
                dest = self.segments / sid
                pending[dest / "settings.json"] = settings, sid
                folder = root / "blocks"
                if not folder.is_dir():
                    raise ValueError(f"Missing blocks directory in {path}")
                for file in folder.iterdir():
                    if file.name.endswith(".tmp"):
                        continue  # An interrupted atomic write is not a completed checkpoint.
                    if not file.name.endswith(".json") or not file.is_file():
                        raise ValueError(f"Unexpected checkpoint entry {file.name}")
                    key = file.name[:-5]
                    self.accept(sid, key, file.read_bytes())
                    pending[dest / "blocks" / file.name] = file, self.blocks[key]["block_sha256"]
            if self.design is None:
                raise ValueError("Supply at least one original snapshot")
            if old and (old["design"] != self.design or old["matrices"] != self.matrices or
                        any(self.blocks.get(k) != v for k, v in old["blocks"].items())):
                raise ValueError("Recovery evidence changed. Restore the original snapshots.")
            self.segments.mkdir(parents=True, exist_ok=True)
            for target, (file, checksum) in pending.items():
                if target.exists():
                    continue
                raw = file.read_bytes()
                if digest(raw) != checksum:
                    raise ValueError("Snapshot changed during recovery")
                target.parent.mkdir(parents=True, exist_ok=True)
                atomic(target, raw)
            for sid in self.settings:
                (self.segments / sid / "blocks").mkdir(exist_ok=True)
        self.save()

    def missing(self):
        return [key for key in self.slots if key not in self.blocks]

    def save(self):
        report = dict(descriptive_only=True, claim_permitted=False, design=self.design,
                      recovery_script_sha256=study.sha256_of(Path(__file__)),
                      settings=self.settings, matrices=self.matrices, blocks=self.blocks,
                      completed_blocks=len(self.blocks), expected_blocks=len(self.slots),
                      missing_blocks=self.missing())
        atomic(self.manifest, encoded(report))

    def resume(self, bundle_sha256, limit=None):
        """Use the frozen worker and the original global offset even after several gaps."""
        if bundle_sha256 != self.design["bundle_sha256"]:
            raise ValueError("Wrong private bundle digest")
        keys = self.missing()[:limit]
        if not keys:
            return
        cfg = study.settings(self.design["profile"], "cpu", bundle_sha256)
        raw = encoded(cfg)
        sid = self.register(raw)
        root = self.segments / sid
        blocks = root / "blocks"
        blocks.mkdir(parents=True, exist_ok=True)
        if not (root / "settings.json").exists():
            atomic(root / "settings.json", raw)
        self.save()
        models = {m: study.RGSWarmStart.from_checkpoint(study.MODEL, horizon=int(m[3:]), device="cpu")
                  for m in cfg["methods"] if m.startswith("rgs")}
        for name, group in itertools.groupby(keys, lambda key: self.slots[key]["case"]):
            case = study.load_case(name, offline=True)
            warmup = list(study.manufacture(case, "independent", 9001, 1))
            for method in cfg["methods"]:
                list(study.measure(case, method, models, warmup, -1, 0))
            for key in group:
                slot = self.slots[key]
                checkpoint(blocks, key,
                           lambda: study.collect(case, cfg, slot["workload"], slot["seed"], models, slot["offset"]),
                           validate=lambda rows: validate_rows(rows, cfg, slot, self.matrices[name]))
                self.accept(sid, key, (blocks / f"{key}.json").read_bytes())
                self.save()
                print(f"RECOVERED {len(self.blocks)}/{len(self.slots)} {key} on {cfg['environment']['runtime']}",
                      flush=True)

    def describe(self):
        if self.missing():
            raise ValueError("Descriptive tables require every verified block")
        pairs = []
        groups = defaultdict(list)
        for key in self.slots:
            block = self.blocks[key]
            raw = (self.segments / block["settings_sha256"] / "blocks" / f"{key}.json").read_bytes()
            if digest(raw) != block["block_sha256"]:
                raise ValueError(f"Checkpoint changed since verification for {key}")
            for row in ratios(json.loads(raw)["rows"], self.design):
                pairs.append(dict(block=key, **self.slots[key], runtime=block["runtime"],
                                  settings_sha256=block["settings_sha256"], **row))
                for runtime in ("all", block["runtime"]):
                    groups[runtime, block["workload"], row["method"]].append(row["ratio"])
        summary = []
        for (runtime, kind, method), values in groups.items():
            valid = [v for v in values if v is not None]
            lo, med, hi = np.quantile(valid, [.25, .5, .75]) if valid else (None, None, None)
            summary.append(dict(runtime=runtime, workload=kind, method=method, blocks=len(values),
                                paired=len(valid), q25=lo, median_ratio=med, q75=hi, claim_permitted=False))
        write_csv(self.output / "descriptive_pairs.csv", pairs)
        write_csv(self.output / "descriptive_summary.csv", summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", type=Path, nargs="*", help="Run directories or ZIP files")
    parser.add_argument("--output", type=Path, required=True, help="Dedicated recovery directory")
    parser.add_argument("--resume", metavar="BUNDLE_SHA256", help="Compute missing CPU blocks")
    parser.add_argument("--max-blocks", type=int, help="Stop after this many new blocks")
    args = parser.parse_args(argv)
    if args.max_blocks is not None and (not args.resume or args.max_blocks < 1):
        parser.error("--max-blocks requires --resume and a positive integer")
    job = Recovery(args.output)
    job.load(args.snapshots)
    if args.resume:
        job.resume(args.resume, args.max_blocks)
    print(f"Verified {len(job.blocks)}/{len(job.slots)} blocks. Descriptive only. See {job.manifest}")
    if job.missing():
        print("Missing blocks:", *job.missing())
    else:
        job.describe()
        print("Saved descriptive tables. Ineligible for acceleration claims or replication.")


if __name__ == "__main__":
    study.torch.set_num_threads(1)
    study.torch.set_num_interop_threads(1)
    main()
