"""Checkpoint complete paired Colab blocks outside the frozen timed worker."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
import uuid

from scripts.recover_sequence import Recovery, atomic, digest, encoded, streams, study
from scripts.session_analysis import AMENDMENT, EARLY_BLOCKS, EARLY_BOOT, FROZEN, LEGACY_SETTINGS, analyze_pass
from scripts.session_store import Store

PROFILES = dict(primary="sequence_test", replica="sequence_test", ablation="ablation", check="sequence_check")


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def writer(root, takeover=False):
    """Guard against accidental concurrent use. DriveFS is not a distributed lock."""
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "writer.json"
    token = uuid.uuid4().hex
    if takeover and lock.exists():
        lock.rename(root / f"interrupted-writer-{token}.json")
    payload = encoded(dict(token=token, started_utc=now(), pid=os.getpid()))
    try:
        with lock.open("xb") as f:
            f.write(payload)
    except FileExistsError as exc:
        raise RuntimeError(f"Writer present in {root}. Verify the prior VM has stopped before takeover.") from exc

    def owns():
        if not lock.exists() or lock.read_bytes() != payload:
            raise RuntimeError("Writer changed. Stop and inspect the preserved evidence.")

    try:
        owns()
        yield owns
    except BaseException as exc:
        atomic(root / f"interrupted-{token}.json", encoded(dict(
            token=token, interrupted_utc=now(), error=type(exc).__name__, message=str(exc)[:500])))
        raise
    finally:
        if lock.exists() and lock.read_bytes() == payload:
            lock.unlink()


def reserve(base, cohort, runtime):
    """Permanent assignment even if this VM stops before publishing its first block."""
    if cohort not in ("primary", "replica"):
        return
    if not re.fullmatch("[0-9a-f]{16}", runtime):
        raise ValueError("A stable Colab boot identifier is required")
    if cohort == "replica" and runtime == EARLY_BOOT:
        raise ValueError("The original VM cannot run the replica")
    directory = base / "assignments"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{runtime}.json"
    expected = encoded(dict(cohort=cohort, runtime=runtime))
    if not path.exists():
        try:
            with path.open("xb") as f:
                f.write(expected)
        except FileExistsError:
            pass
    if path.read_bytes() != expected:
        raise ValueError("This VM is reserved for the other pass. Use a fresh CPU runtime.")


class TimeLimit(Exception):
    """Clean pause after publication of an indivisible block."""


class Session(Recovery):
    def __init__(self, workspace, scratch, cohort, owns):
        super().__init__(scratch / cohort)
        self.cohort = cohort
        self.amendment_sha256 = study.sha256_of(study.ROOT / "docs/session_protocol.md")
        if self.amendment_sha256 != AMENDMENT:
            raise ValueError("Unexpected protocol amendment")
        self.owns = owns
        self.workspace = workspace
        self.base = workspace / "Sequence sessions"
        self.root = self.base / cohort
        self.progress = self.root / "progress.json"
        self.profile = PROFILES[cohort]
        self.slots = streams(study.plan(self.profile))
        contract = dict(plan=study.plan(self.profile), inputs=FROZEN, amendment=AMENDMENT)
        self.store = Store(self.root, cohort, digest(encoded(contract)))
        self.sources = {}
        self.published = set()
        self.deadline = math.inf

    def register(self, raw):
        sid = digest(raw)
        if sid not in self.settings:
            cfg = json.loads(raw)
            if cfg["profile"] != self.profile:
                raise ValueError("Wrong cohort profile")
            if self.cohort != "check":
                if any(cfg[k] != v for k, v in FROZEN.items()) or not cfg["environment"]["colab"]:
                    raise ValueError("Only the pinned Colab experiment may contribute timed blocks")
                if any(cfg["environment"]["thread_environment"].get(k) != "1" for k in (
                        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")):
                    raise ValueError("Numerical thread settings changed")
            super().register(raw)
            boot = cfg["environment"]["runtime"]
            if boot == EARLY_BOOT and self.cohort == "primary" and sid != LEGACY_SETTINGS:
                raise ValueError("Original runtime settings changed")
            reserve(self.base, self.cohort, boot)
            folder = self.segments / sid
            (folder / "blocks").mkdir(parents=True, exist_ok=True)
            atomic(folder / "settings.json", raw)
        return sid

    def restore_block(self, key, settings, raw):
        sid = self.register(settings)
        if self.cohort == "primary" and key in EARLY_BLOCKS:
            if sid != LEGACY_SETTINGS or digest(raw) != EARLY_BLOCKS[key]:
                raise ValueError("Previously observed block differs from the archived original")
        self.accept(sid, key, raw)
        atomic(self.segments / sid / "blocks" / f"{key}.json", raw)

    def import_original(self):
        """Check cumulative snapshots together before publishing any of the new ones."""
        evidence = self.workspace / "Execution and evidence"
        paths = sorted(evidence.glob("nlann-snapshot-study01-*.zip"))
        if not paths:
            return
        # Check for replacement before interpreting cumulative archives.
        for p in paths:
            sha = study.sha256_of(p)
            if self.sources.get(p.name, sha) != sha:
                raise ValueError(f"Changed source archive {p.name}")
        legacy = Recovery(self.output / "original")
        legacy.load(paths)
        if set(legacy.settings) != {LEGACY_SETTINGS}:
            raise ValueError("Unexpected original worker identity")
        for p in paths:
            sha = study.sha256_of(p)
            if self.sources.setdefault(p.name, sha) != sha:
                raise ValueError(f"Changed source archive {p.name}")
        folder = legacy.segments / LEGACY_SETTINGS
        settings = (folder / "settings.json").read_bytes()
        for key in legacy.blocks:
            self.restore_block(key, settings, (folder / "blocks" / f"{key}.json").read_bytes())

    def restore(self):
        old = json.loads(self.progress.read_bytes()) if self.progress.exists() else None
        if old is not None:
            if old["identity"] != self.store.identity:
                raise ValueError("Unexpected saved design")
            self.sources.update(old["original_archives"])
        for key, settings, raw in self.store.iter_blocks():
            self.restore_block(key, settings, raw)
            self.published.add(key)
        if self.cohort == "primary":
            self.import_original()
            if not EARLY_BLOCKS.keys() <= self.blocks.keys():
                raise ValueError("Restore the original three blocks from the private evidence folder")
        if old is not None and (any(self.blocks.get(k) != v for k, v in old["blocks"].items())
                                or (old["blocks"] and old["matrices"] != self.matrices)):
            raise ValueError("Published evidence missing or changed. Check Drive sync before resuming.")
        if set(self.blocks) != set(list(self.slots)[:len(self.blocks)]):
            raise ValueError("Gap in block order. Restore missing evidence first.")
        self.save()

    def save(self):
        """Recovery.resume calls this before warm-up and after each validated checkpoint."""
        self.owns()
        for key in self.slots:
            if key in self.blocks and key not in self.published:
                sid = self.blocks[key]["settings_sha256"]
                folder = self.segments / sid
                self.store.commit(key, (folder / "settings.json").read_bytes(),
                                  (folder / "blocks" / f"{key}.json").read_bytes())
                self.published.add(key)
        self.owns()
        summary = dict(identity=self.store.identity, amendment_sha256=AMENDMENT,
                       original_archives=self.sources, completed_blocks=len(self.blocks),
                       expected_blocks=len(self.slots), missing_blocks=self.missing(),
                       blocks=self.blocks, matrices=self.matrices, settings=self.settings,
                       claim_permitted=False, updated_utc=now(),
                       scheduler_sha256={p.name: study.sha256_of(p) for p in (
                           Path(__file__), Path(__file__).with_name("session_store.py"),
                           Path(__file__).with_name("recover_sequence.py"),
                           Path(__file__).with_name("session_analysis.py"))})
        atomic(self.progress, encoded(summary))
        if self.progress.read_bytes() != encoded(summary):
            raise RuntimeError("Failed progress manifest read-back")
        print(f"Verified {self.cohort} {len(self.blocks)}/{len(self.slots)}. "
              f"Next {next(iter(self.missing()), 'complete')}", flush=True)
        if time.monotonic() >= self.deadline:
            raise TimeLimit

    def advance(self, limit, deadline, legacy_stopped):
        if not self.missing():
            return
        if self.cohort == "primary" and not legacy_stopped:
            raise ValueError("Stop scheduling until the original worker is off and its final snapshot is archived")
        if self.cohort != "check" and (not Path("/proc/sys/kernel/random/boot_id").is_file()
                                      or study.torch.cuda.is_available()):
            raise ValueError("Select a CPU Colab runtime with a stable boot ID")
        if not self.design:
            self.register(encoded(study.settings(self.profile, "cpu", FROZEN["bundle_sha256"])))
        self.deadline = deadline
        try:
            self.resume(FROZEN["bundle_sha256"], limit=limit or None)
        except TimeLimit:
            print("Time budget reached. All completed blocks are saved.")


def execute(workspace, cohort, action, max_blocks=0, hours=8., takeover=False, legacy_stopped=False):
    if max_blocks < 0 or not math.isfinite(hours) or hours <= 0:
        raise ValueError("Expected a nonnegative block limit and a positive duration")
    if action not in ("status", "resume", "analyze") or cohort not in PROFILES:
        raise ValueError("Unknown action or cohort")
    deadline = time.monotonic() + hours * 3600
    base = Path(workspace) / "Sequence sessions"
    with tempfile.TemporaryDirectory() as temp, writer(base / cohort, takeover) as owns:
        job = Session(Path(workspace), Path(temp), cohort, owns)
        job.restore()
        if action == "resume":
            job.advance(max_blocks, deadline, legacy_stopped)
        if action == "analyze":
            if job.missing():
                raise ValueError("Analysis requires a complete pass")
            folder = job.root / "analysis"
            if cohort == "primary" and (base / "replica" / "commits").exists():
                with writer(base / "replica") as other_owns:
                    other = Session(Path(workspace), Path(temp), "replica", other_owns)
                    other.restore()
                    analyze_pass(job, folder, replica=other if not other.missing() else None)
            else:
                analyze_pass(job, folder)
            print(f"Review {folder / 'review.md'}")
        return json.loads(job.progress.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--cohort", choices=PROFILES, required=True)
    parser.add_argument("--action", choices=("status", "resume", "analyze"), default="status")
    parser.add_argument("--max-blocks", type=int, default=0)
    parser.add_argument("--hours", type=float, default=8.)
    parser.add_argument("--takeover", action="store_true")
    parser.add_argument("--legacy-stopped", action="store_true")
    study.torch.set_num_threads(1)
    study.torch.set_num_interop_threads(1)
    execute(**vars(parser.parse_args()))
