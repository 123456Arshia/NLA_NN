"""Synthetic times on toy grids only. These tests never evaluate held-out systems."""
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    from scripts import session_analysis as analysis
    from scripts import recover_sequence as recovery
except ModuleNotFoundError as exc:
    if exc.name != "scripts":
        raise
    analysis = None


def fake_run(root, failure=None):
    """LU completes in 8 ms and the best comparator in 4 ms. Candidate costs vary by VM."""
    cfg = recovery.study.settings("sequence_check", "cpu", analysis.FROZEN["bundle_sha256"])
    inputs = []
    slots = recovery.streams(cfg)
    for i, name in enumerate(cfg["cases"]):
        run = root / f"input{i}"
        inputs.append(run)
        (run / "blocks").mkdir(parents=True)
        cfg["environment"].update(threads=1, runtime=str(i+1)*16, cpu=f"Toy CPU {i}")
        (run / "settings.json").write_bytes(recovery.encoded(cfg))
        case = recovery.study.load_case(name)
        for key, slot in slots.items():
            if slot["case"] != name:
                continue
            shift = slot["offset"] % len(cfg["methods"])
            methods = cfg["methods"][shift:] + cfg["methods"][:shift]
            rows = []
            for position, method in enumerate(methods):
                for step in range(cfg["steps"]):
                    cost = dict(lu=2., previous=1., adaptive=.5 + i).get(method, 3.)
                    row = dict(case=name, family=case.family, n=case.A.shape[0], nnz=case.A.nnz,
                               workload=slot["workload"], seed=slot["seed"], position=position,
                               method=method, step=step, repeat=0, status="ok", converged=True,
                               residual=1e-10, forward_error=1e-9, iterations=2, exit_code=0,
                               total_ms=cost, setup_ms=.1 if step == 0 else 0,
                               accepted=False, fallback=False, skipped=False, peak_rss_mib=200.)
                    if failure and name == cfg["cases"][0] and step == 2 and method == "adaptive":
                        row.update(status=failure, converged=False, residual=None)
                    rows.append(row)
            recovery.checkpoint(run / "blocks", key, lambda: rows)
    job = recovery.Recovery(root / "validated")
    job.load(inputs)
    job.cohort = "check"
    job.amendment_sha256 = analysis.AMENDMENT
    return job


def synthetic_decision(role):
    """Exercise the administrative predicates independently from the numerical tests."""
    design = dict(recovery.study.plan("sequence_test"), **analysis.FROZEN)
    runtime = analysis.EARLY_BOOT if role == "primary" else "e" * 16
    env = dict(runtime=runtime, colab=True, cpu="test", machine="x86_64",
               thread_environment={k: "1" for k in analysis.THREADS},
               python="3", numpy="2", scipy="1", torch="2")
    return dict(cohort=role, design=design, amendment_sha256=analysis.AMENDMENT,
                original_thresholds_met=True, errors={"resource_error": 0, "solver_error": 0},
                environments={"a": env}, matrices={k: {"csr_sha256": "a"*64} for k in design["cases"]},
                blocks={k: dict(runtime=runtime, rows_sha256=role + k,
                                settings_sha256=analysis.LEGACY_SETTINGS if role == "primary" else "d"*64,
                                block_sha256=analysis.EARLY_BLOCKS.get(k) if role == "primary" else "e"*64)
                        for k in recovery.streams(design)})


@unittest.skipIf(analysis is None, "Original sealed archive excludes the separate amendment scripts")
class SessionAnalysisTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "analysis"

    def test_complete_grid_pairing_and_host_sensitivity(self):
        job = fake_run(self.root)
        result = analysis.analyze_pass(job, self.folder)
        self.assertFalse(result["v1_claim_permitted"] or result["amended_criteria_met"])
        self.assertFalse(result["gate"]["matching_cpu_and_software"])
        self.assertEqual(result["workloads"]["smooth"]["median_ratio"], 1.)
        self.assertEqual(result["cached_lu"][0]["median_ratio"], .5)
        self.assertEqual(result["cached_lu"][0]["lu_ms"], 8.)
        self.assertEqual(result["cached_lu"][0]["wins"], 2)
        hosts = {row["runtime"]: row["median_ratio"] for row in result["runtimes"]}
        self.assertEqual(hosts, {"1"*16: .5, "2"*16: 1.5})
        omit = {r["value"]: r["median_ratio"] for r in result["sensitivity"] if r["omit"] == "runtime"}
        self.assertEqual(omit, {"1"*16: 1.5, "2"*16: .5})
        self.assertIn("Exploratory only", (self.folder / "review.md").read_text())
        self.assertFalse((self.folder / "complete.json").exists())
        self.assertFalse((self.folder / "trials.csv").exists())
        self.assertEqual(json.loads((self.folder / "results.json").read_text()), result)
        for file, checksum in result["artifact_sha256"].items():
            self.assertEqual(recovery.digest((self.folder / file).read_bytes()), checksum)
        with (self.folder / "prefixes.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 16)
        for plot in ("prefixes.pdf", "comparison.png"):
            self.assertGreater((self.folder / plot).stat().st_size, 1000)

    def test_reject_changed_files_and_missing_or_conflicting_identity(self):
        job = fake_run(self.root)
        key = next(iter(job.blocks))
        block = job.blocks.pop(key)
        with self.assertRaisesRegex(ValueError, "complete"):
            analysis.analyze_pass(job, self.folder)
        job.blocks[key] = block
        with patch.dict(block, runtime="4"*16), self.assertRaisesRegex(ValueError, "provenance"):
            analysis.analyze_pass(job, self.folder)
        directory = job.segments / block["settings_sha256"]
        path = directory / "blocks" / f"{key}.json"
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "Checkpoint"):
            analysis.analyze_pass(job, self.folder)
        path.write_bytes(original)
        cfg = directory / "settings.json"
        cfg.write_bytes(cfg.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "Settings changed"):
            analysis.analyze_pass(job, self.folder)
        self.assertFalse(self.folder.exists())

    def test_setup_omission_fails_even_with_recomputed_digest(self):
        job = fake_run(self.root)
        identity = next(iter(job.blocks.values()))
        blocks = job.segments / identity["settings_sha256"] / "blocks"
        path = next(blocks.glob("*.json"))
        data = json.loads(path.read_bytes())
        data["rows"][0]["setup_ms"] = 0.
        data["sha256"] = recovery.digest(recovery.encoded(data["rows"]))
        raw = recovery.encoded(data)
        path.write_bytes(raw)
        job.blocks[path.stem].update(rows_sha256=data["sha256"], block_sha256=recovery.digest(raw))
        with self.assertRaisesRegex(ValueError, "Missing setup"):
            analysis.analyze_pass(job, self.folder)

    def test_interrupted_rebuild_cannot_leave_a_prior_success_marker(self):
        job = fake_run(self.root)
        self.folder.mkdir()
        result = self.folder / "results.json"
        prior = dict(schema=analysis.SCHEMA, amended_criteria_met=True)
        result.write_bytes(recovery.encoded(prior))
        atomic = recovery.atomic
        def interrupt(path, payload):
            if path.name == "summary.csv":
                raise OSError("Simulated disconnect")
            atomic(path, payload)
        with patch.object(analysis.base, "_figures"):
            with patch.object(recovery, "atomic", side_effect=interrupt), self.assertRaises(OSError):
                analysis.analyze_pass(job, self.folder)
            pending = json.loads(result.read_bytes())
            self.assertTrue(pending["publication_pending"])
            self.assertFalse(pending["amended_criteria_met"])
            rebuilt = analysis.analyze_pass(job, self.folder)
            self.assertFalse(rebuilt["publication_pending"])
            self.assertEqual(json.loads(result.read_bytes()), rebuilt)

    def test_parent_preflight_protects_uninterrupted_results_and_replica(self):
        one = fake_run(self.root)
        self.folder.mkdir()
        result = self.folder / "results.json"
        result.write_text('{"claim_permitted":false}')
        with patch.object(analysis.base, "_figures"), self.assertRaisesRegex(ValueError, "separate"):
            analysis.analyze_pass(one, self.folder, one)
        self.assertFalse((self.folder / "replica").exists())
        self.assertEqual(json.loads(result.read_bytes()), {"claim_permitted": False})

    def test_failed_method_is_missing_and_recorded_per_vm(self):
        first = fake_run(self.root / "a", "solver_error")
        second = fake_run(self.root / "b", "resource_error")
        with patch.object(analysis.base, "_figures"):
            report = analysis.analyze_pass(first, self.folder, second)
        self.assertFalse(report["gate"]["no_execution_errors"])
        self.assertFalse(report["gate"]["disjoint_boots"])
        self.assertEqual(report["errors"]["solver_error"], 4)
        self.assertEqual(report["replica"]["errors"]["resource_error"], 4)
        self.assertEqual(report["workloads"]["smooth"]["paired"], 1)
        self.assertEqual(report["workloads"]["smooth"]["lost_rhs"], 1)
        self.assertEqual(sum(row["unpaired"] for row in report["runtimes"]), 4)
        self.assertTrue((self.folder / "replica/results.json").is_file())
        self.assertFalse(report["amended_claim_permitted"])

    def test_omit_full_early_operator_across_seeds(self):
        job = fake_run(self.root)
        grid, _ = analysis._grid(job)
        # Relabel a toy case only for the sensitivity helper. No public operator is loaded.
        old = job.design["cases"][0]
        job.design["cases"][0] = analysis.EARLY
        job.blocks = {k.replace(old, "HB_bcsstk14"): v for k, v in job.blocks.items()}
        cases = {name: ("toy", 25) for name in job.design["cases"]}
        _, tables = analysis.base._summarize(job.design, cases, grid)
        analysis._comparisons(job, grid, tables)
        omitted = [r for r in tables["sensitivity"] if r["omit"] == "case"]
        self.assertEqual(len(omitted), 4)
        self.assertTrue(all(r["value"] == analysis.EARLY and r["median_ratio"] == 1.5 for r in omitted))

    def test_amended_gate_requires_independent_matched_complete_passes(self):
        first = synthetic_decision("primary")
        other = synthetic_decision("replica")
        self.assertTrue(all(analysis._gate(first, other).values()))
        self.assertFalse(all(analysis._gate(first, None).values()))
        key = next(iter(first["blocks"]))
        for field, value in (("amendment_sha256", "b"*64), ("cohort", "ablation"),
                             ("original_thresholds_met", False), ("matrices", {}),
                             ("errors", {"solver_error": 1}), ("errors", {"resource_error": 1})):
            with self.subTest(field=field), patch.dict(other, {field: value}):
                self.assertFalse(all(analysis._gate(first, other).values()))
        for key_name in ("bundle_sha256", "source_sha256", "protocol_sha256", "code_revision",
                         "checkpoint_sha256"):
            with patch.dict(first["design"], {key_name: "x"}), patch.dict(other["design"], {key_name: "x"}):
                self.assertFalse(all(analysis._gate(first, other).values()))
        for field in ("runtime", "rows_sha256"):
            with patch.dict(other["blocks"][key], {field: first["blocks"][key][field]}):
                self.assertFalse(all(analysis._gate(first, other).values()))
        for field in ("cpu", "numpy", "torch", "scipy", "colab"):
            with patch.dict(other["environments"]["a"], {field: "changed"}):
                self.assertFalse(all(analysis._gate(first, other).values()))
        partial = copy.deepcopy(other)
        del partial["blocks"][key]
        self.assertFalse(all(analysis._gate(first, partial).values()))
        for field in ("runtime", "settings_sha256", "block_sha256"):
            with patch.dict(first["blocks"][key], {field: "5"*16}):
                self.assertFalse(analysis._gate(first, other)["original_primary_blocks"])
        for report in (first, other):
            report["environments"]["a"]["thread_environment"]["OMP_NUM_THREADS"] = "2"
        self.assertFalse(analysis._gate(first, other)["matching_cpu_and_software"])
