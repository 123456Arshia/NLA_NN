"""Small fixtures exercise the analysis without timing real systems."""
import csv
import hashlib
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eval.sequence_analysis import (METHODS, WORKLOADS, _eligible, _held_out, _interval, _load,
                                    _summarize, analyze)


def fixture(path, *, profile="sequence_check", runtime="vmA", methods=("lu", "previous", "adaptive")):
    path.mkdir(exist_ok=True)
    cfg = dict(profile=profile, cases=["x", "y", "z"], workloads=["smooth"],
               seeds=[7], repeats=3, steps=2, methods=methods, checkpoint_sha256="checkpoint",
               protocol_sha256="protocol", bundle_sha256="bundle", source_sha256="source",
               environment=dict(runtime=runtime, model_device="cpu", colab=True))
    (path / "settings.json").write_text(json.dumps(cfg))
    meta = {c: dict(family="heat" if c in ("x", "y") else "other", n=20) for c in cfg["cases"]}
    (path / "matrices.json").write_text(json.dumps(meta))
    rows = []
    # Each median whole adaptive cost is 5, but summing per-step medians gives 4.
    times = {"lu": ((1,9),)*3, "previous": ((4,4),)*3, "adaptive": ((1,4),(4,1),(2,2))}
    for case, method, rep, step in itertools.product(cfg["cases"], methods, range(3), range(2)):
        t = times.get(method, times["adaptive"])[rep][step]
        rows.append(dict(case=case, family="heat" if case in ("x", "y") else "other", workload="smooth",
                         seed=7, method=method, repeat=rep, step=step, n=20, total_ms=t,
                         setup_ms=int(step == 0), accepted=False, fallback=False, skipped=False,
                         iterations=2, residual=1e-9, forward_error=.0001, peak_rss_mib=250,
                         status="ok", converged=True, exit_code=0, peak_gpu_mib=None))
    commit(path, rows)
    return rows


def commit(path, rows):
    with (path / "trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(reversed(rows))
    sha = {file: hashlib.sha256((path / file).read_bytes()).hexdigest()
           for file in ("settings.json", "matrices.json", "trials.csv")}
    (path / "complete.json").write_text(json.dumps(dict(rows=len(rows), sha256=sha)))


def summary(path):
    cfg, _, cases, grid = _load(path)
    return _summarize(cfg, cases, grid)


class SequenceAnalysisTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.rows = fixture(self.path)

    def test_median_after_sum_and_prefix_reselection(self):
        out, tables = summary(self.path)
        smooth = out["adaptive"]["smooth"]
        self.assertEqual(smooth["median_ratio"], 5/8)
        self.assertEqual(smooth["fastest_counts"], {"previous": 3})
        self.assertEqual(smooth["break_even_step"], 2)
        self.assertEqual([x["median_ratio"] for x in tables["prefixes"]], [2., 5/8])
        self.assertEqual(smooth["leave_one_family_out"], {"heat": 5/8, "other": 5/8})
        self.assertEqual(smooth["ci95"], [5/8, 5/8])

    def test_failure_on_one_repeat_prevents_selection(self):
        for r in self.rows:
            if r["repeat"] == r["step"] == 0:
                if r["case"] == "x" and r["method"] == "previous":
                    r.update(status="resource_error", converged=False, residual=None, total_ms=None)
                if r["case"] == "z" and r["method"] == "adaptive":
                    r.update(status="nonconverged", converged=False, residual=1e-4)
        commit(self.path, self.rows)
        out, tables = summary(self.path)
        p = out["adaptive"]["smooth"]
        self.assertEqual((p["paired"], p["lost_rhs"], p["lost_sequences"]), (2,1,1))
        self.assertEqual((p["resource_errors"], p["ci95"]), (1, None))
        self.assertEqual(tables["pairs"][0]["fastest"], "lu")
        self.assertEqual(tables["pairs"][1]["fastest"], "previous")
        self.assertIsNone(tables["pairs"][2]["ratio"])

    def test_failed_controls_no_spurious_gain(self):
        for r in self.rows:
            if r["method"] != "adaptive":
                r.update(status="solver_error", converged=False)
        commit(self.path, self.rows)
        out, _ = summary(self.path)
        p = out["adaptive"]["smooth"]
        self.assertEqual(p["unavailable_baseline"], 3)
        self.assertIsNone(p["median_ratio"])

    def test_refuses_corrupt_inputs(self):
        (self.path / "trials.csv").write_text("modified")
        with self.assertRaisesRegex(ValueError, "checksum"):
            _load(self.path)
        for rows, msg in [(self.rows[:-1], "count"), (self.rows[:-1]+self.rows[:1], "Duplicate"),
                          (self.rows[:-1]+[dict(self.rows[-1], step=5)], "Out-of-grid"),
                          (self.rows[:-1]+[dict(self.rows[-1], exit_code=1)], "convergence"),
                          (self.rows[:-1]+[dict(self.rows[-1], residual=1.)], "convergence")]:
            commit(self.path, rows)
            with self.assertRaisesRegex(ValueError, msg):
                _load(self.path)

    def test_bootstrap_keeps_clusters(self):
        values = np.array([1., 1., 8.])
        labels = np.array(["a", "a", "b"])
        ci, loo = _interval(values, labels)
        self.assertEqual((ci, loo), ([1.,8.], {"a":8., "b":1.}))
        self.assertEqual(_interval(values, labels), (ci, loo))

    def test_outputs_and_ablation(self):
        result = analyze(self.path)
        out = self.path / "analysis"
        self.assertEqual(json.loads((out / "results.json").read_text()), result)
        self.assertFalse(result["claim_permitted"])
        for file in ["comparison.pdf","prefixes.png","review.md","matrices.csv","summary.csv"]:
            self.assertGreater((out / file).stat().st_size, 0)
        fixture(self.path, profile="ablation", methods=("lu", "adaptive_h2_skip", "adaptive_h4_always"))
        results, _ = summary(self.path)
        self.assertEqual(set(results), {"adaptive_h2_skip", "adaptive_h4_always"})
        self.assertEqual(results["adaptive_h2_skip"]["smooth"]["fastest_counts"], {"lu":3})

    def test_gate_requires_complete_primary_workload(self):
        cases = _held_out()
        cfg = dict(profile="sequence_test", steps=32, repeats=3, methods=list(METHODS),
                   tolerance=1e-8, maxiter=1500, restart=50, guard=.85, history=8, skip_after=8, skip_for=8,
                   workloads=list(WORKLOADS), seeds=[1729,2718,3141], cases=list(cases))
        p = dict(paired=36, systems=36, median_ratio=.9, ci95=[.8,.99], lost_rhs=0, resource_errors=0)
        stats = {kind: dict(p) for kind in WORKLOADS}
        self.assertTrue(_eligible(cfg, cases, {"adaptive":stats}))
        for delta in [dict(lost_rhs=1), dict(resource_errors=1), dict(median_ratio=.91),
                      dict(ci95=[.7,1.]), dict(paired=35), dict(ci95=None)]:
            self.assertFalse(_eligible(cfg, cases, {"adaptive":dict(stats, smooth=dict(p, **delta))}))
        self.assertFalse(_eligible(dict(cfg, seeds=[1,2,3]), cases, {"adaptive":stats}))
        stats["abrupt"]["lost_rhs"] = 1
        self.assertFalse(_eligible(cfg, cases, {"adaptive":stats}))

    @patch("eval.sequence_analysis._figures")
    @patch("eval.sequence_analysis._eligible", return_value=True)
    def test_replica_must_use_new_vm_and_same_protocol(self, *_):
        replica = self.path / "replica"
        rows = fixture(replica)
        self.assertFalse(analyze(self.path, replica)["claim_permitted"])
        rows = fixture(replica, runtime="vmB")
        self.assertTrue(analyze(self.path, replica)["claim_permitted"])
        cfg = replica / "settings.json"
        cfg.write_text(cfg.read_text().replace("protocol", "changed"))
        commit(replica, rows)
        self.assertFalse(analyze(self.path, replica)["claim_permitted"])
