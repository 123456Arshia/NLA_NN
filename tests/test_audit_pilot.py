"""Regression and integrity checks using the immutable pilot inputs."""
import csv
import json
import unittest

from eval.audit_pilot import ROOT, audit


def archived(name):
    path = ROOT / "reports" / name
    with (path / "timings.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f)), json.loads((path / "summary.json").read_text(encoding="utf-8"))


class PilotAuditTest(unittest.TestCase):
    def test_matched_systems_and_accepted_cases(self):
        for name, expected, ratio in [
            ("cv_benchmark_h4", [-1], 4.71),
            ("cv_benchmark", [-6, -6, 1, 25, 60], 12.27),
        ]:
            with self.subTest(name=name):
                rows, summary = archived(name)
                result = audit(rows[::-1], summary)
                self.assertEqual(result["trials"], 660)
                self.assertEqual(result["lower_proposal_residual_than_jacobi"], 6)
                self.assertEqual(sorted(a["iteration_delta"] for a in result["accepted"]), expected)
                paired = result["paired_rgs_comparisons"]
                self.assertEqual(paired["zero"]["jointly_converged_systems"], 27)
                warm = paired["jacobi_warm"]
                self.assertEqual(warm["jointly_converged_systems"], 30)
                self.assertEqual(warm["systems_inference_ms_above_baseline_total_ms"], 30)
                self.assertAlmostEqual(warm["median_total_time_ratio_rgs_over_baseline"], ratio, places=2)

    def test_duplicate_repeat(self):
        rows, summary = archived("cv_benchmark")
        with self.assertRaisesRegex(ValueError, "Repeat grid"):
            audit(rows + [rows[0]], summary)

    def test_guard_disagrees_with_recorded_proposal(self):
        rows, summary = archived("cv_benchmark")
        for row in rows:
            if row["used_rgs"] == "True":
                row["used_rgs"] = "False"
        with self.assertRaisesRegex(ValueError, "Guard decision"):
            audit(rows, summary)

    def test_invalid_clock(self):
        rows, summary = archived("cv_benchmark_h4")
        rows[0]["total_ms"] = "nan"
        with self.assertRaisesRegex(ValueError, "Invalid timing"):
            audit(rows, summary)

    def test_summary_is_cross_checked(self):
        rows, summary = archived("cv_benchmark_h4")
        summary["overall"]["paired_rgs_comparisons"]["jacobi_warm"]["systems_with_fewer_iterations"] = 3
        with self.assertRaisesRegex(ValueError, "Archived summary mismatch"):
            audit(rows, summary)
