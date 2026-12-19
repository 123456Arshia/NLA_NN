"""Check the optional training grid and local inference comparison."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shlex
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse
from scipy.io import mmwrite

from eval import ablate, compare_inference as compare


class AblationCommandsTests(unittest.TestCase):
    def test_grid_and_default_horizons_reach_both_modules(self):
        with tempfile.TemporaryDirectory() as temp:
            for grid, expected in (("gru=[0];T=[2]", "2"), ("gru=[0]", "5")):
                args = ["ablate", "--dataset-root", temp, "--test-manifest", "test.jsonl",
                        "--work-dir", temp, "--grid", grid, "--horizon", "5", "--dry-run"]
                out = io.StringIO()
                with patch.object(sys, "argv", args), redirect_stdout(out):
                    ablate.main()
                train, evaluate = map(shlex.split, out.getvalue().splitlines())
                self.assertEqual(train[1:3], ["-m", "train.train_rgs"])
                self.assertEqual(evaluate[1:3], ["-m", "eval.eval_rgs"])
                self.assertEqual(train[train.index("--max-horizon") + 1], expected)
                self.assertEqual(evaluate[evaluate.index("--horizon") + 1], expected)
                self.assertEqual(train[train.index("--save") + 1], evaluate[evaluate.index("--checkpoint") + 1])
                for cmd in (train, evaluate):
                    self.assertIn("--no-gru", cmd)
                self.assertFalse(list(Path(temp).iterdir()))

    def test_compare_shorter_unroll_with_jitter(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            mmwrite(folder / "A.mtx", sparse.diags([2., 3., 5.]))
            np.save(folder / "b.npy", np.array([1., 2., 3.]))
            (folder / "meta.json").write_text('{"spd":true}')
            manifest = folder / "test.jsonl"
            manifest.write_text('{"path":".","domain":"fixture"}')
            checkpoint = Path(__file__).resolve().parents[1] / "models/rgs/best.pt"
            args = ["compare", "--dataset-root", temp, "--manifest", str(manifest),
                    "--checkpoint", str(checkpoint), "--output", str(folder / "results.csv"),
                    "--horizon", "4", "--hidden-dim", "8", "--no-refine-line-search"]
            with patch.object(sys, "argv", args), patch.object(compare, "write_env_snapshot"), redirect_stdout(io.StringIO()):
                compare.main()
            meta = json.loads((folder / "meta.json").read_text())
            self.assertEqual((meta["horizon"], meta["hidden_dim"]), (4, 128))
            self.assertFalse(meta["refine_line_search"])
            summary = json.loads((folder / "summary.json").read_text())
            self.assertEqual(summary["fixture"]["unknown"]["n_paired_refined_vs_plain"], 1)

    def test_failed_pairs_cannot_contribute_iteration_savings(self):
        failed = SimpleNamespace(converged=False, iterations=200)
        success = SimpleNamespace(converged=True, iterations=10)
        self.assertIsNone(compare.iteration_gain(failed, success))
        self.assertIsNone(compare.iteration_gain(success, failed))
        row = dict(delta_iters_plain_vs_jacobi=2, delta_iters_refined_vs_jacobi=None,
                   delta_iters_refined_vs_plain=None, used_plain=True, used_refined=False)
        agg = compare.aggregate([row])["unknown"]["unknown"]
        self.assertEqual(agg["n_paired_plain_vs_jacobi"], 1)
        self.assertEqual(agg["n_paired_refined_vs_plain"], 0)
        self.assertIsNone(agg["median_delta_iters_refined_vs_jacobi"])


if __name__ == "__main__":
    unittest.main()
