"""Analyze complete Colab block cohorts under a separate amended decision rule."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import tempfile

import numpy as np

from eval import sequence_analysis as base
from scripts import recover_sequence as recovery

FROZEN = {
    "bundle_sha256": "cc1ea1b642e4b8228d565e6b86f53baff4c2a14c628a3c3d4f5d2cbf1d9f76ae",
    "code_revision": "280dcf33a07e842d8414748a347b141d96a60ee2",
    "protocol_sha256": "82ee4cf4f1dcecaec01f0ff7907a2048d70246671fcc775936463406a28e2404",
    "source_sha256": "3bcdba043bddae807b906397ac37c8b6c56276b934d35c52e66b61100285f64d",
    "checkpoint_sha256": recovery.study.MODEL_SHA,
}
EARLY = "HB/bcsstk14"
EARLY_BOOT = "0a02bda81680c342"
LEGACY_SETTINGS = "52059c410a57449ee822e571a1bce3be445ad1a25d00913fbce9969398050074"
# Pinned bytes of the three pre-amendment observations. A matching boot alone
# cannot distinguish the original measurements from a later rerun on that VM.
EARLY_BLOCKS = {
    "HB_bcsstk14-smooth-1729": "041066f1daea687a20ed29472635f9189da2285d2749c3fe9d7ba4ac154be57f",
    "HB_bcsstk14-smooth-2718": "5f8a822912d823d065a2f8bc01b001b3f9921b34637b18cc8c288a2426e73193",
    "HB_bcsstk14-smooth-3141": "b7f0cdce387d09b785b078b94e323138aadf966f8d52174198feed6254eb1fcd",
}
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
AMENDMENT = "fc399429679b9f7cb8e9c3c7c64c5ee064576f9dbc1b6ac12f911ecb82f8fe21"
SCHEMA = "amended-colab-blocks-v1"


def _grid(job):
    """Recheck the backing files and index each whole block exactly once, in memory."""
    cfg = job.design
    slots = recovery.streams(cfg)
    if (job.missing() or slots != job.slots or slots.keys() != job.blocks.keys()
            or set(cfg["cases"]) != job.matrices.keys()):
        raise ValueError("A complete, exact block grid is required before analysis")
    if job.cohort not in {"primary", "replica", "ablation", "check"}:
        raise ValueError("Unknown cohort")
    if not re.fullmatch("[a-f0-9]{64}", job.amendment_sha256):
        raise ValueError("Invalid amendment digest")
    used = {}
    for sid in sorted({b["settings_sha256"] for b in job.blocks.values()}):
        if not re.fullmatch("[a-f0-9]{64}", sid):
            raise ValueError("Invalid settings digest")
        raw = (job.segments / sid / "settings.json").read_bytes()
        settings = json.loads(raw)
        if (recovery.digest(raw) != sid or settings != job.settings[sid]
                or recovery.validate_settings(settings) != cfg):
            raise ValueError("Settings changed since recovery")
        used[sid] = settings["environment"]

    axes = [cfg[k] for k in ("workloads", "cases", "seeds", "methods")]
    index = [{name: i for i, name in enumerate(axis)} for axis in axes]
    grid = np.empty((*map(len, axes), cfg["repeats"], cfg["steps"]), dtype=base.TRIAL)
    grid["status"] = -1
    for key, slot in slots.items():
        block = job.blocks[key]
        sid = block["settings_sha256"]
        raw = (job.segments / sid / "blocks" / f"{key}.json").read_bytes()
        record = json.loads(raw)
        rows = record["rows"]
        if (recovery.digest(raw) != block["block_sha256"]
                or not recovery.digest(recovery.encoded(rows)) == record["sha256"] == block["rows_sha256"]
                or not slot.items() <= block.items() or block["runtime"] != used[sid]["runtime"]
                or record["finished_utc"] != block["finished_utc"]
                or dict(Counter(r["status"] for r in rows)) != block["statuses"]):
            raise ValueError(f"Checkpoint or provenance changed for {key}")
        recovery.validate_rows(rows, cfg, slot, job.matrices[slot["case"]])
        data = grid[index[0][slot["workload"]], index[1][slot["case"]], index[2][slot["seed"]]]
        for row in rows:
            if row["step"] == 0 and row["status"] == "ok" and not 0 < row["setup_ms"] < row["total_ms"]:
                raise ValueError(f"Missing setup or solve time for {key}")
            cell = data[index[3][row["method"]], row["repeat"], row["step"]]
            cell["status"] = base.STATUSES.index(row["status"])
            for field in base.NUMBERS:
                cell[field] = row.get(field) if row.get(field) is not None else np.nan
            for field in base.FLAGS:
                cell[field] = base._boolean(str(row.get(field, False)))
    if np.any(grid["status"] < 0):
        raise ValueError("Missing trials")
    return grid, used


def _subset(rows, field="ratio", interval=False):
    valid = [r for r in rows if r[field] is not None]
    ratios = np.array([r[field] for r in valid])
    lower, median, upper = base._quartiles(ratios)
    point = dict(systems=len(rows), paired=len(valid), unpaired=len(rows)-len(valid),
                 wins=int((ratios < 1).sum()),
                 q25=lower, median_ratio=median, q75=upper)
    if interval:
        ci, _ = base._interval(ratios, np.array([r["family"] for r in valid]))
        point.update(ci_low=ci[0] if ci else None, ci_high=ci[1] if ci else None)
    return point


def _comparisons(job, grid, tables):
    """Preserve the within-machine pairing when looking at cached LU and sensitivity."""
    cfg = job.design
    lu = grid[:, :, :, cfg["methods"].index("lu")]
    solved = (lu["status"] == 0).all(axis=(-1, -2))
    cost = np.median(np.cumsum(lu["total_ms"], axis=-1)[..., -1], axis=-1)
    groups = defaultdict(list)
    for pair in tables["pairs"]:
        case, workload, seed = pair["case"], pair["workload"], pair["seed"]
        key = f"{case.replace('/', '_')}-{workload}-{seed}"
        record = job.blocks[key]
        pos = (cfg["workloads"].index(workload), cfg["cases"].index(case), cfg["seeds"].index(seed))
        ms = float(cost[pos]) if solved[pos] else None
        candidate = pair["candidate_ms"]
        pair.update(block=key, runtime=record["runtime"], settings_sha256=record["settings_sha256"],
                    **{status: record["statuses"].get(status, 0) for status in base.STATUSES[1:]},
                    lu_ms=ms, ratio_to_lu=candidate/ms if candidate and ms else None)
        groups[workload, pair["method"]].append(pair)

    tables.update(cached_lu=[], runtimes=[], sensitivity=[])
    for (workload, method), rows in groups.items():
        tags = dict(workload=workload, method=method)
        valid = [r for r in rows if r["ratio_to_lu"] is not None]
        tables["cached_lu"].append(dict(**tags, **_subset(rows, "ratio_to_lu", True),
            candidate_ms=base._finite_stat(np.array([r["candidate_ms"] for r in valid])),
            lu_ms=base._finite_stat(np.array([r["lu_ms"] for r in valid]))))
        for sid in sorted({r["settings_sha256"] for r in rows}):
            subset = [r for r in rows if r["settings_sha256"] == sid]
            env = job.settings[sid]["environment"]
            fields = ("runtime", "cpu", "machine", "python", "numpy", "scipy", "torch", "model_device")
            tables["runtimes"].append(dict(**tags, settings_sha256=sid,
                **{f: env.get(f) for f in fields}, **_subset(subset),
                **{s: sum(r[s] for r in subset) for s in (*base.STATUSES[1:], "lost_rhs")},
                median_ratio_to_lu=_subset(subset, "ratio_to_lu")["median_ratio"]))
        for subject in ("runtime", "family", "case"):
            values = sorted({r[subject] for r in rows})
            if subject == "case":
                values = [EARLY] if EARLY in values else []
            for name in values:
                subset = [r for r in rows if r[subject] != name]
                tables["sensitivity"].append(dict(**tags, omit=subject, value=name, **_subset(subset),
                    median_ratio_to_lu=_subset(subset, "ratio_to_lu")["median_ratio"]))


def _pass(job):
    grid, environments = _grid(job)
    cfg = job.design
    cases = {c: (v["family"], v["n"]) for c, v in job.matrices.items()}
    candidates, tables = base._summarize(cfg, cases, grid)
    _comparisons(job, grid, tables)
    errors = {s: sum(r[s] for r in tables["methods"]) for s in ("solver_error", "resource_error")}
    report = dict(schema=SCHEMA, cohort=job.cohort, profile=cfg["profile"], design=cfg,
                  environments=environments, matrices=job.matrices, blocks=job.blocks,
                  original_archives=getattr(job, "sources", {}), publication_pending=False,
                  amendment_sha256=job.amendment_sha256, completed_blocks=len(job.blocks),
                  workloads=candidates.get("adaptive", {}), candidates=candidates,
                  bootstrap=dict(cluster="family", draws=base.DRAWS, seed=base.BOOT_SEED),
                  errors=errors, original_thresholds_met=base._eligible(cfg, cases, candidates),
                  cached_lu=tables["cached_lu"], runtimes=tables["runtimes"],
                  sensitivity=tables["sensitivity"], v1_claim_permitted=False, claim_permitted=False)
    return report, tables


def _gate(first, other):
    """Audit evidence across cohorts separately from the original single-VM decision."""
    reports = [first] + ([other] if other is not None else [])
    envs = [e for r in reports for e in r["environments"].values()]
    def hardware(env):
        return {k: v for k, v in env.items() if k != "runtime"}
    def values(report, field):
        return {b[field] for b in report["blocks"].values()}
    def complete(report):
        design = report["design"]
        return (design["profile"] == "sequence_test"
                and recovery.study.plan("sequence_test").items() <= design.items()
                and report["blocks"].keys() == recovery.streams(design).keys()
                and FROZEN.items() <= design.items())
    return dict(
        primary=first["cohort"] == "primary" and complete(first),
        replication=other is not None and other["cohort"] == "replica" and complete(other),
        primary_thresholds=first["original_thresholds_met"],
        replica_thresholds=other is not None and other["original_thresholds_met"],
        no_execution_errors=all(not any(r["errors"].values()) for r in reports),
        matching_design=other is not None and first["design"] == other["design"],
        matching_amendment=other is not None and (
            first["amendment_sha256"] == other["amendment_sha256"] == AMENDMENT),
        original_primary_blocks=all(
            dict(runtime=EARLY_BOOT, settings_sha256=LEGACY_SETTINGS, block_sha256=sha).items()
            <= first["blocks"].get(key, {}).items() for key, sha in EARLY_BLOCKS.items()),
        matching_matrices=other is not None and first["matrices"] == other["matrices"]
            and first["matrices"].keys() == set(first["design"]["cases"])
            and all(re.fullmatch("[a-f0-9]{64}", m.get("csr_sha256", "")) for m in first["matrices"].values()),
        matching_cpu_and_software=bool(envs) and all(
            e.get("colab") is True and all(e.get(k) for k in ("cpu","machine","python","numpy","scipy","torch"))
            and all(e.get("thread_environment", {}).get(k) == "1" for k in THREADS)
            and hardware(e) == hardware(envs[0]) for e in envs),
        disjoint_boots=other is not None and values(first, "runtime").isdisjoint(values(other, "runtime")),
        independent_blocks=other is not None and values(first, "rows_sha256").isdisjoint(
            values(other, "rows_sha256")),
    )


def _review(report, tables):
    def fmt(value):
        return f"{value:.3f}" if value is not None else "n/a"
    exploratory = report["cohort"] in ("check", "ablation")
    decision = ("Exploratory only." if exploratory else "Amended criteria met." if
                report["amended_criteria_met"] else "Amended acceleration criteria unconfirmed.")
    lines = [f"# Session analysis · {report['cohort']}", "", f"**{decision}**",
             "This analysis cannot establish a claim under the original single-VM protocol.", "",
             "At adoption, three smooth HB/bcsstk14 blocks had completed. Two ratios had already "
             "been inspected. The prospective replication repeats the same inputs on fresh Colab VMs.", "",
             "Timings are conditional on the observed machines and matrix families. All steps and repeats "
             "for a comparison share one VM. The ratio divides the candidate median whole-sequence time "
             "by the fastest jointly eligible competitor median, including setup. Values below one favor "
             "the candidate. Eligibility requires every step on every repeat to converge.", "",
             "| Workload | Method | Paired | Median ratio | IQR | 95% interval | Lost RHS |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for r in tables["summary"]:
        lines.append(f"| {r['workload']} | {r['method']} | {r['paired']}/{r['systems']} | "
                     f"{fmt(r['median_ratio'])} | {fmt(r['q25'])} to {fmt(r['q75'])} | "
                     f"{fmt(r['ci_low'])} to {fmt(r['ci_high'])} | {r['lost_rhs']} |")
    lines.extend(["", "Family bootstrap intervals use 10,000 paired draws with seed 20261219. They "
                  "condition on joint success and the actual VM assignments. Few clusters and "
                  "differences between hosts limit generalization.", "",
                  "Review cached_lu.csv for the matched direct solver comparison, runtimes.csv for "
                  "hardware and software differences, and sensitivity.csv for leave-one-VM-out, "
                  "leave-one-family-out and HB/bcsstk14 exclusions where available. Absolute "
                  "times across machines are descriptive. Inspect methods.csv for failures. "
                  "Prefix ratios retain the final paired set and reselect the comparator at each length."])
    if not exploratory:
        lines += ["", "## Amended checks", ""]
        for name, value in report["gate"].items():
            lines.append(f"- {name.replace('_',' ').capitalize()} — {'verified' if value else 'unconfirmed'}")
    if "replica" in report:
        lines += ["", "See replica/ for the independently analyzed second cohort."]
    return "\n".join(lines) + "\n"


def _stage(folder, report, tables):
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        base._write_csv(folder / f"{name}.csv", rows)
    base._figures(folder, tables)
    (folder / "review.md").write_text(_review(report, tables), encoding="utf-8")
    report["artifact_sha256"] = {
        str(path.relative_to(folder)): recovery.digest(path.read_bytes())
        for path in folder.rglob("*") if path.is_file()
    }
    (folder / "results.json").write_bytes(recovery.encoded(report))


def _publish(stage, folder):
    """Invalidate old verdicts before replacing their tables. Publish the decision last."""
    outputs = [folder]
    if (stage / "replica").exists():
        outputs.append(folder / "replica")
    for dest in outputs:
        old = dest / "results.json"
        if (dest.is_symlink() or (dest / "complete.json").exists()
                or (old.exists() and json.loads(old.read_bytes()).get("schema") != SCHEMA)):
            raise ValueError("Use a separate output directory for amended results")
    pending = dict(schema=SCHEMA, publication_pending=True, claim_permitted=False,
                   v1_claim_permitted=False, amended_claim_permitted=False, amended_criteria_met=False)
    for dest in outputs:
        dest.mkdir(parents=True, exist_ok=True)
        recovery.atomic(dest / "results.json", recovery.encoded(pending))
        recovery.atomic(dest / "review.md", b"Analysis publication incomplete. Rebuild before use.\n")
    for dest in reversed(outputs):
        source = stage / dest.relative_to(folder)
        for path in source.iterdir():
            if path.is_file() and path.name not in {"results.json", "review.md"}:
                recovery.atomic(dest / path.name, path.read_bytes())
        recovery.atomic(dest / "review.md", (source / "review.md").read_bytes())
        result = (source / "results.json").read_bytes()
        for name, checksum in json.loads(result)["artifact_sha256"].items():
            if recovery.digest((dest / name).read_bytes()) != checksum:
                raise ValueError(f"Incomplete analysis export for {name}")
        recovery.atomic(dest / "results.json", result)


def analyze_pass(job, folder: Path, replica=None) -> dict:
    """Write separate cohort analyses. No merged trial export or original gate is produced."""
    folder = Path(folder)
    report, tables = _pass(job)
    other = None
    if replica is not None:
        other, second = _pass(replica)
        other.update(gate=_gate(other, None), amended_claim_permitted=False, amended_criteria_met=False)
        report["replica"] = other
    gate = _gate(report, other)
    passed = all(gate.values())
    report.update(gate=gate, amended_claim_permitted=passed, amended_criteria_met=passed)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        if other is not None:
            _stage(stage / "replica", other, second)
        _stage(stage, report, tables)
        for source in (job, replica):
            if source is not None and hasattr(source, "owns"):
                source.owns()
        _publish(stage, folder)
    return report
