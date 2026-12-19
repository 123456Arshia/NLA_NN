"""Consistency checks across the measurement archive, data guide and paper."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import unittest
from urllib.parse import unquote, urlsplit

import verify

ROOT = Path(__file__).resolve().parents[1]


class ResearchArchiveTests(unittest.TestCase):
    def test_matrix_catalog_matches_all_three_experiments(self):
        catalog = json.loads((ROOT / "docs/matrix_sources.json").read_bytes())
        seen = set()
        for study, folder in (("timing", "colab/replicate"), ("diagnostic", "colab/explain"),
                              ("expanded", "direction_pairs")):
            matrices = json.loads((ROOT / "reports" / folder / "matrices.json").read_bytes())
            external = {k: v for k, v in matrices.items() if v["provenance"].get("matrix_sha256")}
            self.assertEqual(set(external), {k for k, v in catalog.items() if study in v["studies"]})
            for case, record in external.items():
                seen.add(case)
                for field in ("order", "nnz"):
                    self.assertEqual(catalog[case][field], record[field])
                self.assertEqual(catalog[case]["matrix_sha256"], record["provenance"]["matrix_sha256"])
                self.assertEqual(catalog[case]["url"], record["provenance"]["matrix_page"])
        self.assertEqual(len(seen), 9)
        self.assertEqual(set(catalog), seen)

    def test_matched_control_and_censoring(self):
        with (ROOT / "reports/direction_pairs/pairs.csv").open(newline="") as stream:
            pairs = list(csv.DictReader(stream))
        self.assertEqual(len(pairs), 1296)
        missing = []
        for pair in pairs:
            self.assertAlmostEqual(float(pair["raw_initial_residual"]),
                                   float(pair["oracle_initial_residual"]), places=10)
            if pair["raw_converged"] == pair["oracle_converged"] == "True":
                delta = int(pair["raw_iterations"]) - int(pair["oracle_iterations"])
                self.assertEqual(int(pair["raw_oracle_delta"]), delta)
            else:
                self.assertEqual(pair["raw_oracle_delta"], "")
                missing.append(pair)
        self.assertTrue(missing)

    def test_local_documentation_links(self):
        files = list(ROOT.glob("*.md"))
        for folder in ("docs", "report", "reports/direction_pairs", "validation"):
            files.extend((ROOT / folder).glob("*.md"))
        for path in files:
            for target in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
                parts = urlsplit(target)
                if parts.scheme or not parts.path:
                    continue
                dest = (path.parent / unquote(parts.path)).resolve()
                self.assertTrue(dest.is_relative_to(ROOT) and dest.exists(), (path.name, target))

    def test_evidence_inventory(self):
        verify.check_manifest()
        self.assertTrue((ROOT / "report/report.pdf").read_bytes().startswith(b"%PDF-"))
        self.assertIn("When Neural Warm Starts Fail", (ROOT / "CITATION.cff").read_text())
