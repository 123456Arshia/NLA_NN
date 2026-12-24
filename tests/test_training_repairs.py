"""Guard the repaired training objective, encoding and checkpoint selection."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy import sparse

from data.graph_loader import (
    EQUILIBRATED, LEGACY, collate_graphs, csr_to_graph, decode_solution, encode_system, symmetric_scale,
)
from datasets import io_utils, make_manifest, split_manifest
from eval.benchmark_timing import RGSWarmStart
from models import RecurrentGraphSolver
from train import train_rgs

CHECKPOINT = Path(__file__).resolve().parents[1] / "models/rgs/best.pt"


def saddle_point():
    """A nonsymmetric system with zero diagonal entries."""
    return sparse.csr_matrix(np.array([
        [4.0, -1.0, 0.0, 1.0], [-2.0, 5.0, -1.0, 0.0], [0.0, -1.0, 3.0, 2.0], [1.0, 0.0, 2.0, 0.0]]))


def small_model(horizon=3):
    torch.manual_seed(0)
    return RecurrentGraphSolver(5, 3, hidden_dim=8, horizon=horizon).double()


def write_sample(root, uid, A, b, spd=True, kappa=10.0, domain="toy", source=None):
    x = np.linalg.solve(A.toarray(), b)
    io_utils.save_sample(root, domain, A.shape[0], uid, A, b, x,
                         dict(domain=domain, n=A.shape[0], spd=spd, kappa_est=kappa, source=source or {}))


class LossTests(unittest.TestCase):
    def test_loss_is_the_weighted_squared_relative_residual(self):
        b = torch.tensor([3.0, 4.0, 0.6, 0.8], dtype=torch.double)
        steps = [b.clone(), 0.5 * b]
        weights = torch.tensor([0.5, 1.0], dtype=torch.double)
        loss, ratios = train_rgs.compute_loss(steps, weights, [2, 2], b)
        self.assertAlmostEqual(float(loss), 0.5 + 0.25, places=14)
        for ratio in ratios:
            np.testing.assert_allclose(ratio, [1.0, 0.5])

    def test_rescaling_b_leaves_the_loss_unchanged(self):
        A, b = saddle_point(), np.array([1.0, -2.0, 0.5, 3.0])
        model = small_model()
        for encoding in (LEGACY, EQUILIBRATED):
            losses = []
            for factor in (1.0, 10.0, 1000.0):
                graph, operator = encode_system(A, factor * b, encoding)
                _, residuals = model(graph, operator, graph.b, return_residuals=True)
                losses.append(float(train_rgs.compute_loss(residuals, torch.ones(3).double(), [4], graph.b)[0]))
            np.testing.assert_allclose(losses, losses[0], rtol=1e-10)

    def test_zero_rhs_is_finite(self):
        b = torch.zeros(2, dtype=torch.double)
        loss, _ = train_rgs.compute_loss([b], torch.ones(1).double(), [2], b)
        self.assertEqual(float(loss), 0.0)


class EncodingTests(unittest.TestCase):
    def test_proposal_does_not_depend_on_units(self):
        A, b = saddle_point(), np.array([1.0, -2.0, 0.5, 3.0])
        model = small_model()

        def propose(left, right):
            graph, operator = encode_system(left, right, EQUILIBRATED)
            with torch.no_grad():
                return decode_solution(graph, model(graph, operator, graph.b)).numpy()

        reference = propose(A, b)
        self.assertGreater(np.linalg.norm(reference), 0)
        for matrix_factor, rhs_factor in ((1e6, 1e6), (1e-6, 1.0), (1.0, 1e5), (7.0, 0.3)):
            with self.subTest(matrix=matrix_factor, rhs=rhs_factor):
                np.testing.assert_allclose(propose(matrix_factor * A, rhs_factor * b),
                                           reference * rhs_factor / matrix_factor, rtol=1e-9)

    def test_scaled_system_has_the_same_solution(self):
        A, b = saddle_point(), np.array([1.0, -2.0, 0.5, 3.0])
        graph, operator = encode_system(A, b, EQUILIBRATED)
        y = torch.from_numpy(np.linalg.solve(operator.toarray(), graph.b.numpy()))
        np.testing.assert_allclose(decode_solution(graph, y), np.linalg.solve(A.toarray(), b), rtol=1e-12)
        self.assertAlmostEqual(float(torch.linalg.norm(graph.b)), 1.0, places=14)

    def test_scale_handles_empty_rows_and_negative_diagonals(self):
        scale = symmetric_scale(sparse.csr_matrix(np.diag([-4.0, 0.0, 9.0])))
        np.testing.assert_allclose(scale, [0.5, 1.0, 1 / 3])

    def test_archived_checkpoint_keeps_the_original_calculation(self):
        A = sparse.diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(6, 6), format="csr")
        b = np.arange(1.0, 7.0)
        warm = RGSWarmStart.from_checkpoint(CHECKPOINT)
        self.assertEqual((warm.encoding, warm.model.horizon), (LEGACY, 12))
        graph = csr_to_graph(A, b)
        with torch.inference_mode():
            expected = (warm.model(graph, A, graph.b) * graph.scaling["b_norm"]).numpy()
        np.testing.assert_array_equal(warm.propose(A, b)[0], expected)

    def test_encodings_cannot_be_mixed_in_a_batch(self):
        A, b = saddle_point(), np.ones(4)
        graphs = tuple(encode_system(A, b, name)[0] for name in (LEGACY, EQUILIBRATED))
        with self.assertRaisesRegex(ValueError, "different encodings"):
            collate_graphs(graphs)

    def test_validation_reports_residuals_in_original_units(self):
        systems = [(saddle_point(), np.array([1.0, -2.0, 0.5, 3.0])),
                   (sparse.csr_matrix(np.diag([1.0, 50.0]) + 0.1), np.array([2.0, 1.0]))]
        model = small_model()
        for encoding in (LEGACY, EQUILIBRATED):
            encoded = [encode_system(A, b, encoding) for A, b in systems]
            graph = collate_graphs(tuple(g for g, _ in encoded))
            operator = sparse.block_diag([op for _, op in encoded], format="csr")
            with torch.no_grad():
                _, residuals = model(graph, operator, graph.b, return_residuals=True)
                pairs = train_rgs.original_residuals(graph, operator, residuals[-1], [4, 2])
                for (A, b), (single, op), (network, jacobi) in zip(systems, encoded, pairs):
                    x = decode_solution(single, model(single, op, single.b)).numpy()
                    self.assertAlmostEqual(network, np.linalg.norm(b - A @ x) / np.linalg.norm(b), places=10)
                    if encoding == EQUILIBRATED or A.diagonal().all():
                        d = A.diagonal()
                        x_j = b / np.where(d != 0, d, 1.0)
                        self.assertAlmostEqual(jacobi, np.linalg.norm(b - A @ x_j) / np.linalg.norm(b), places=10)


class TrainingRunTests(unittest.TestCase):
    """The archived checkpoint came from the first curriculum stage, so steps 5 to 12 were never trained."""

    def test_archived_checkpoint_trained_only_four_steps(self):
        state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        self.assertEqual(list(state["model"])[0], "alpha")
        second_moment = state["optimizer"]["state"][0]["exp_avg_sq"]
        self.assertTrue(torch.all(second_moment[:4] > 0))
        self.assertTrue(torch.all(second_moment[4:] == 0))

    def _run(self, root, stages, epochs_seen):
        schedule = root / "schedule.yaml"
        schedule.write_text(json.dumps({"stages": stages}))
        argv = ["train", "--dataset-root", str(root), "--schedule", str(schedule), "--hidden", "8",
                "--max-horizon", "3", "--batch-size", "2", "--output-dir", str(root / "out"),
                "--log-dir", str(root / "log"), "--early-stop", "1"]
        losses = iter(epochs_seen)
        with patch.object(sys, "argv", argv), patch.object(train_rgs, "write_env_snapshot"), \
                patch.object(torch.cuda, "is_available", return_value=False), \
                patch.object(train_rgs, "evaluate", side_effect=lambda *a: (next(losses), 1.0, 1.0)), \
                redirect_stdout(io.StringIO()):
            train_rgs.train(train_rgs.parse_args())
        return torch.load(root / "out" / "best.pt", weights_only=True)

    def _dataset(self, root):
        rng = np.random.default_rng(0)
        for i in range(12):
            A = sparse.csr_matrix(np.diag(rng.uniform(4, 9, 5)) + np.eye(5, k=1) + np.eye(5, k=-1))
            write_sample(root, f"{i:06d}", A, rng.standard_normal(5), kappa=10.0 if i % 2 else 500.0)
        rows = list(make_manifest.iter_samples(root))
        (root / "splits").mkdir()
        parts = {"train": rows[:6], "val": rows[6:]}
        for name, part in parts.items():
            split_manifest.write_jsonl(part, root / "splits" / f"{name}.jsonl")
        return parts

    def test_checkpoint_comes_from_the_final_stage(self):
        easy = dict(name="easy", epochs=2, horizon=1, filters=dict(kappa_bins=["<=1e2"]))
        hard = dict(name="hard", epochs=3, horizon=3, filters=dict(kappa_bins=["<=1e2", "<=1e3"]))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self._dataset(root)
            # The easy stage has far smaller losses, which used to win outright.
            state = self._run(root, [easy, hard], [1e-6, 2e-6, 0.5, 0.4, 0.6])
            self.assertEqual((state["stage"], state["epoch"], state["final_stage"]), ("hard", 3, True))
            self.assertEqual((state["trained_horizon"], state["encoding"]), (3, EQUILIBRATED))
            self.assertTrue(torch.all(state["optimizer"]["state"][0]["exp_avg_sq"] > 0))
            warm = RGSWarmStart.from_checkpoint(root / "out" / "best.pt")
            self.assertEqual((warm.encoding, warm.model.horizon), (EQUILIBRATED, 3))

    def test_untrained_steps_are_not_used(self):
        stage = dict(name="short", epochs=1, horizon=2, filters={})
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self._dataset(root)
            self._run(root, [stage], [0.5])
            path = root / "out" / "best.pt"
            self.assertEqual(RGSWarmStart.from_checkpoint(path).model.horizon, 2)
            with self.assertRaisesRegex(ValueError, "between 1 and 2"):
                RGSWarmStart.from_checkpoint(path, horizon=3)

    def test_stage_without_data_and_leaking_splits_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            parts = self._dataset(root)
            missing = dict(name="missing", epochs=1, horizon=1, filters=dict(kappa_bins=[">1e4"]))
            with self.assertRaisesRegex(ValueError, "no matching training samples"):
                self._run(root, [missing], [0.5])
            split_manifest.write_jsonl(parts["train"][:1], root / "splits" / "val.jsonl")
            with self.assertRaisesRegex(ValueError, "share a matrix"):
                self._run(root, [dict(name="any", epochs=1, horizon=1, filters={})], [0.5])

    def test_real_training_reduces_the_loss(self):
        stage = dict(name="all", epochs=15, horizon=3, filters={})
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self._dataset(root)
            schedule = root / "schedule.yaml"
            schedule.write_text(json.dumps({"stages": [stage]}))
            for mode in ("multi_horizon", "res_ratio"):
                with self.subTest(mode=mode):
                    argv = ["train", "--dataset-root", str(root), "--schedule", str(schedule), "--hidden", "8",
                            "--max-horizon", "3", "--batch-size", "2", "--lr", "0.01", "--loss-mode", mode,
                            "--output-dir", str(root / mode), "--log-dir", str(root / f"log_{mode}")]
                    with patch.object(sys, "argv", argv), patch.object(train_rgs, "write_env_snapshot"), \
                            patch.object(torch.cuda, "is_available", return_value=False), \
                            redirect_stdout(io.StringIO()):
                        train_rgs.train(train_rgs.parse_args())
                    log = [json.loads(line) for line in (root / f"log_{mode}" / "metrics.jsonl").read_text().splitlines()]
                    self.assertLess(log[-1]["val_loss"], log[0]["val_loss"])


if __name__ == "__main__":
    unittest.main()
