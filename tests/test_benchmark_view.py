"""Offline consistency checks for the GitHub chart and interactive report."""
import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as xml
from statistics import median

try:
    from scripts import benchmark_view as view
except ImportError as exc:
    if exc.name not in {"scripts", "scripts.benchmark_view"}:
        raise
    view = None


@unittest.skipIf(view is None, "The compute bundle omits the review-only artifacts")
class BenchmarkViewTests(unittest.TestCase):
    def test_figure_pairs_and_failures(self):
        rows = view.timings()
        self.assertEqual(len(rows), 132)
        self.assertEqual({r["case"] for r in rows if r["ratio"] is None}, {"Rajat/rajat04"})
        chart = xml.fromstring(view.figure(rows))
        self.assertEqual(len(chart.findall(".//{*}circle")), 120)
        for source in ("Archive", "Colab"):
            for steps, accepts in ((4, 1), (12, 5)):
                group = [r for r in rows if (r["source"], r["steps"]) == (source, steps)]
                self.assertEqual(sum(x["accepted"] for x in group), accepts)
                self.assertEqual(sum(x["ratio"] is not None and x["ratio"] > 1 for x in group), 30)

    def test_direction_differences(self):
        raw = view.diagnostic()
        self.assertEqual(len(raw), 36)
        for restart, expected in [(50, 51), (100, 1)]:
            values = [d["delta"] for d in raw if d["restart"] == restart]
            self.assertEqual(len(values), 12)
            self.assertTrue(all(x > 0 for x in values))
            self.assertEqual(median(values), expected)

    def test_payload_matches_tables(self):
        page = (view.ROOT / "reports/benchmark.html").read_text(encoding="utf-8")
        embedded = page.split("const data=", 1)[1].split(";\n", 1)[0]
        self.assertEqual(json.loads(embedded), dict(timings=view.timings(), directions=view.diagnostic()))
        self.assertNotIn("<script src", page)
        self.assertNotIn("<!--CHART-->", page)
