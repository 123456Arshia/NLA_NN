"""Exercise the published numbers and independently perturb attribution evidence."""
from contextlib import redirect_stderr
import csv
import io
from pathlib import Path
import shutil
import tempfile
import unittest

try:
    from scripts import verify_results as audit
except ImportError as exc:
    if exc.name not in {"scripts", "scripts.verify_results"}:
        raise
    audit = None


@unittest.skipIf(audit is None, "The frozen Colab package predates the separate evidence audit")
class VerifyResultsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.reports = audit.ROOT / "reports"
        self.matrices = audit.colab(self.reports / "colab/replicate")

    def test_tracked_results_and_guarded_attribution(self):
        results, effect = audit.audit()
        for source, expected in (("Pilot", (4.71, 12.27)), ("Colab", (4.91, 11.26))):
            for h, count, ratio in zip((4, 12), (1, 5), expected):
                row = results[source, h]
                self.assertEqual((row["total"], row["accepted"], row["paired"], row["faster"]),
                                 (33, count, 30, 0))
                self.assertEqual(round(row["ratio"], 2), ratio)
            a, b = results[source, 4], results[source, 12]
            self.assertEqual((a["wins"], a["fallbacks"], a["fewer"], a["net"]), (19, 19, 1, -1))
            self.assertEqual((b["wins"], b["fallbacks"], b["more"], b["net"]), (18, 17, 3, 74))
        self.assertEqual([(take, raw-j, raw-c) for _, _, take, j, raw, c in effect],
                         [(False, 47, 47), (True, 60, 61), (True, 25, 32)])
        self.assertEqual(audit.render(results, effect), (audit.ROOT / "docs/verified_results.md").read_text())

    def test_prediction_cost_lower_bound(self):
        # Adding separate medians would give 2 ms instead of 10 ms here.
        trials = [dict(graph_ms=g, inference_ms=i) for g, i in [(9, 1), (1, 9), (1, 1)]]
        self.assertEqual(audit.prediction_time(trials), 10)
        results, _ = audit.audit()
        expected = {("Pilot", 4): (30, 1.447, 3.56), ("Pilot", 12): (30, 4.728, 11.14),
                    ("Colab", 4): (28, .833, 3.85), ("Colab", 12): (30, 3.677, 10.28)}
        for key, stats in results.items():
            self.assertEqual((stats["over_budget"], round(stats["min_overhead"], 3),
                              round(stats["median_overhead"], 2)), expected[key])
        grid = audit.read_grid(self.reports / "colab/replicate/trials.csv", self.matrices)
        rows, _ = audit.timing(grid, 4)
        best = rows["saddle_point", 2]
        self.assertEqual([round(best[k], 2) for k in ("prediction_ms", "baseline_ms", "guarded_ms")],
                         [92.10, 110.55, 167.88])
        self.assertTrue(all(r["inference"] <= r["overhead"] <= r["ratio"] for r in rows.values()))
        self.assertEqual({key: (round(r["overhead"] * 100, 1), r["accepted"], r["delta"])
                          for key, r in rows.items() if r["solved"] and r["overhead"] < 1},
                         {("saddle_point", 1): (99.0, False, 0), ("saddle_point", 2): (83.3, True, -1)})

    def test_duplicate_and_missing_repeats(self):
        with (self.reports / "cv_benchmark_h4/timings.csv").open(newline="") as stream:
            rows = list(csv.reader(stream))
        for records in (rows[:-1], rows[:-1] + rows[1:2]):
            bad = self.tmp / "bad.csv"
            with bad.open("w", newline="") as stream:
                csv.writer(stream).writerows(records)
            with self.assertRaisesRegex(ValueError, "repeat coverage|duplicate"):
                audit.read_grid(bad, self.matrices, horizon=4)

    def test_acceptance_and_fallback_are_inferred_from_the_rows(self):
        grid = audit.read_grid(self.reports / "cv_benchmark_h4/timings.csv", self.matrices, horizon=4)
        proposal = grid[4, "anisotropic_poisson", 0, 50, "rgs_guarded"]
        for row in proposal.values():
            row["used_rgs"] = "True"
        with self.assertRaisesRegex(ValueError, "guard"):
            audit.timing(grid, 4)
        for row in proposal.values():
            row.update(used_rgs="False", iterations="42")
        with self.assertRaisesRegex(ValueError, "fallback"):
            audit.timing(grid, 4)

    def test_control_must_actually_match_the_norm(self):
        folder = self.reports / "colab/explain"
        grid = audit.read_grid(folder / "trials.csv", audit.colab(folder), probe=True)
        grid[12, "Bai/cdde2", 1, 50, "oracle_matched"][0]["initial_residual"] = "0.01"
        with self.assertRaisesRegex(ValueError, "norm-matched"):
            audit.diagnostics(grid, {})

    def test_reject_corrupt_model_and_colab_input(self):
        model = self.tmp / "models/rgs/best.pt"
        model.parent.mkdir(parents=True)
        model.write_bytes(b"wrong checkpoint")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            audit.audit(self.tmp)
        folder = self.tmp / "explain"
        shutil.copytree(self.reports / "colab/explain", folder)
        (folder / "trials.csv").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "explain/trials.csv"):
            audit.colab(folder)

    def test_stale_check_never_overwrites_the_page(self):
        (self.tmp / "docs").mkdir()
        for name in ("reports", "models"):
            (self.tmp / name).symlink_to(audit.ROOT / name, target_is_directory=True)
        page = self.tmp / "docs/verified_results.md"
        page.write_text("stale")
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            audit.main(["--check"], self.tmp)
        self.assertEqual(page.read_text(), "stale")
        audit.main([], self.tmp)
        self.assertEqual(page.read_bytes(), (audit.ROOT / "docs/verified_results.md").read_bytes())
