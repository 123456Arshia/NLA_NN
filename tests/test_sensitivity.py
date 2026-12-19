"""Independent checks on the unit of analysis and the generated evidence."""
import csv
import io
from statistics import median
import unittest

from scripts import sensitivity as study


class SensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = study.load_runs()

    def test_one_row_per_system_and_no_time_ratios_for_failed_pairs(self):
        rows = list(csv.DictReader(io.StringIO(study.results_csv(self.runs))))
        keys = {(r["run"], r["steps"], r["matrix"], r["rhs_index"]) for r in rows}
        self.assertEqual((len(rows), len(keys)), (132, 132))
        for r in rows:
            if r["matrix"] == "Rajat/rajat04":
                self.assertEqual((r["both_solved"], r["guarded_over_jacobi"],
                                  r["prediction_over_jacobi"]), ("False", "", ""))
            else:
                self.assertEqual(r["both_solved"], "True")
                self.assertLessEqual(float(r["prediction_over_jacobi"]),
                                     float(r["guarded_over_jacobi"]))

    def test_omit_all_three_inputs_and_recompute_from_raw_times(self):
        # Independent calculation for one run. Five repeats are timing replicates.
        path = study.ROOT / "reports/cv_benchmark_h4/timings.csv"
        times = {}
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["method"] in ("jacobi_warm", "rgs_guarded") and row["converged"] == "True":
                    key = row["case"], int(row["rhs_index"])
                    times.setdefault(key, {}).setdefault(row["method"], []).append(float(row["total_ms"]))
        ratios = {key: median(t["rgs_guarded"]) / median(t["jacobi_warm"]) for key, t in times.items()}
        full, within, without, sweep = study.summarize(self.runs["Pilot", 4])
        self.assertEqual(full, median(ratios.values()))
        self.assertEqual(len(without), 10)
        for matrix in without:
            inside = [v for (m, _), v in ratios.items() if m == matrix]
            outside = [v for (m, _), v in ratios.items() if m != matrix]
            self.assertEqual((len(inside), len(outside)), (3, 27))
            self.assertEqual((within[matrix], without[matrix]), (median(inside), median(outside)))
        remaining = [v for (m, _), v in ratios.items() if not m.startswith("shifted_laplacian_")]
        self.assertEqual((len(remaining), median(remaining)), (18, sweep))

    def test_mismatched_inputs_raise_even_when_keys_match(self):
        pilot = self.runs["Pilot", 4]
        other = dict(self.runs["Colab", 4])
        a, b = ("saddle_point", 1), ("saddle_point", 2)
        other[a], other[b] = other[b], other[a]
        with self.assertRaisesRegex(ValueError, "residual"):
            study.check_match(pilot, other)
        del other[a]
        with self.assertRaisesRegex(ValueError, "inventory"):
            study.check_match(pilot, other)

    def test_published_results(self):
        values = []
        for systems in self.runs.values():
            full, _, omitted, sweep = study.summarize(systems)
            values.append(tuple(round(x, 2) for x in (full, min(omitted.values()), max(omitted.values()), sweep)))
        self.assertEqual(values, [(4.71, 4.66, 4.75, 4.63), (12.27, 12.22, 12.41, 11.58),
                                  (4.91, 4.44, 5.47, 4.07), (11.26, 10.20, 13.53, 9.86)])
        docs = study.ROOT / "docs"
        self.assertEqual(study.render(self.runs), (docs / "sensitivity.md").read_text(encoding="utf-8"))
        self.assertEqual(study.results_csv(self.runs), (docs / "paired_results.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
