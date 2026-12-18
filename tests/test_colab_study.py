import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse

from eval.colab_study import PLANS, checkpoint, collect, manufacture, time_tables
from eval.probe_summary import summarize_probes


class StudyTests(unittest.TestCase):
    def test_masks(self):
        case = SimpleNamespace(A=sparse.eye(961, format="csr"))
        x, _ = manufacture(case, PLANS["directions"], "gaussian", 0)
        y, _ = manufacture(case, PLANS["timing"], "sparse", 0)
        self.assertEqual(np.count_nonzero(y), 48)
        self.assertTrue((x[y != 0] == y[y != 0]).all())
        z, _ = manufacture(case, PLANS["replicate"], "gaussian", 0)
        self.assertTrue((z == np.random.default_rng(42).standard_normal(961)).all())

    def test_small_timing_and_probes(self):
        case = SimpleNamespace(A=sparse.csr_matrix([[1., 1.], [0., 1.]]), spd=False, name="toy")
        model = SimpleNamespace(propose=lambda A, b: (b, 0., 0.))
        rows = collect(case, PLANS["check"], "gaussian", 4, model)
        self.assertEqual(len(rows), 4)
        self.assertEqual(time_tables(rows)[0]["joint"], 1)
        pairs, policies = summarize_probes(collect(case, PLANS["explain"], "gaussian", 4, model))
        self.assertEqual((len(pairs), len(policies)), (9, 15))
        self.assertTrue(all(p["raw_delta"] == 0 for p in pairs))

    def test_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            rows = [{"case": "toy"}]
            self.assertEqual(checkpoint(directory, "a", lambda: rows), (rows, "computed"))
            self.assertEqual(checkpoint(directory, "a", lambda: self.fail()), (rows, "resumed"))
            path = directory / "a.json"
            path.write_text(path.read_text().replace("toy", "corrupt"))
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                checkpoint(directory, "a", lambda: rows)
