"""Local checkpoint loading and paired evaluation on a small test problem."""
import csv
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy import sparse
from scipy.io import mmwrite

from eval import eval_rgs
from eval.benchmark_timing import RGSWarmStart


CHECKPOINT = Path(__file__).resolve().parents[1] / "models/rgs/best.pt"


class LocalEvaluatorTests(unittest.TestCase):
    def _args(self, horizon):
        return Namespace(checkpoint=CHECKPOINT, horizon=horizon, hidden_dim=128, no_gru=False)

    def test_unpaired_results_do_not_count_as_iteration_savings(self):
        row = dict(domain="toy", kappa_bin="easy", residual_rgs=0.2,
                   delta_iters_vs_zero=None, delta_iters_vs_jacobi=None)
        summary = eval_rgs.aggregate([row, dict(row, delta_iters_vs_zero=3)])["toy"]["easy"]
        self.assertEqual(summary["n"], 2)
        self.assertEqual(summary["n_paired_zero"], 1)
        self.assertEqual(summary["median_delta_iters_vs_zero"], 3)
        self.assertEqual(summary["n_paired_jacobi"], 0)
        self.assertIsNone(summary["median_delta_iters_vs_jacobi"])

    def test_horizons_preserve_all_parameters(self):
        for horizon in (None, 1, 4, 12):
            with self.subTest(horizon=horizon):
                args = self._args(horizon)
                model, features = eval_rgs.load_local_model(args, torch.device("cpu"))
                self.assertEqual(model.horizon, 12 if horizon is None else horizon)
                self.assertEqual(args.horizon, model.horizon)
                self.assertEqual(model.alpha.numel(), 12)
                self.assertGreater(features, 0)
                self.assertFalse(model.training)
        for horizon in (-1, 0, 13):
            with self.subTest(horizon=horizon), self.assertRaisesRegex(ValueError, "between 1 and 12"):
                eval_rgs.load_local_model(self._args(horizon), torch.device("cpu"))

    def test_four_step_cli_with_and_without_jitter(self):
        matrix = sparse.diags([-1., 4., -1.], [-1, 0, 1], shape=(6, 6), format="csr")
        rhs = np.arange(1., 7.)
        baseline = RGSWarmStart.from_checkpoint(CHECKPOINT, horizon=4)
        x, _, _ = baseline.propose(matrix, rhs)
        expected = eval_rgs.normalized_residual(matrix, x, rhs)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample = root / "case"
            sample.mkdir()
            mmwrite(sample / "A.mtx", matrix)
            np.save(sample / "b.npy", rhs)
            (sample / "meta.json").write_text('{"spd":true}')
            manifest = root / "test.jsonl"
            manifest.write_text('{"path":"case","domain":"fixture"}\n')
            output = root / "metrics.csv"
            argv = ["eval.eval_rgs", "--manifest", str(manifest), "--dataset-root", tmp,
                    "--checkpoint", str(CHECKPOINT), "--output", str(output), "--horizon", "4"]
            for extra in (["--no-refine-line-search"], ["--proposals", "2", "--alpha-jitter", "0.1"]):
                with self.subTest(extra=extra), patch.object(sys, "argv", argv + extra), \
                        patch.object(torch.cuda, "is_available", return_value=False), \
                        patch.object(eval_rgs, "write_env_snapshot"):
                    eval_rgs.main()
                    meta = json.loads((root / "meta.json").read_text())
                    self.assertEqual(meta["horizon"], 4)
                    self.assertEqual(meta["checkpoint_sha256"], eval_rgs.sha256_of(CHECKPOINT))
                    with output.open() as fh:
                        row, = csv.DictReader(fh)
                    self.assertEqual(row["converged_rgs"], "True")
                    self.assertLessEqual(float(row["final_res_rgs"]), 1e-8)
                    if "--no-refine-line-search" in extra:
                        self.assertFalse(meta["refine_line_search"])
                        self.assertAlmostEqual(float(row["residual_rgs"]), expected, places=12)
                    else:
                        self.assertTrue(meta["refine_line_search"])
                        self.assertEqual(meta["alpha_jitter"], 0.1)
                        self.assertTrue(np.isfinite(float(row["residual_rgs"])))


if __name__ == "__main__":
    unittest.main()
