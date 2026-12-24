"""Check the Phase 2 networks, losses, resumable trainer and evaluation on small problems."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy import sparse

from datasets import build_dataset, pde_operators as pde
from datasets.make_manifest import iter_samples, write_jsonl
from eval import phase2 as evaluation
from models import starts
from train import phase2 as training


def example(shape=(9, 7), loads=4, seed=0):
    A = pde.diffusion(shape)
    X = np.random.default_rng(seed).standard_normal((A.shape[0], loads))
    return training.make_example(A, A @ X, X, shape, "toy", "cpu")


def small(name):
    """The real networks, narrow enough for quick tests."""
    torch.manual_seed(0)
    return {"local": lambda: starts.LocalGraph(8, 2), "multiscale": lambda: starts.MultiscaleGraph(8, 1),
            "unet": lambda: starts.UNet(4, 3), "fourier": lambda: starts.Fourier(4, 4, 2)}[name]()


class NetworkTests(unittest.TestCase):
    def test_every_network_takes_any_grid_and_can_be_trained(self):
        for name in ("local", "multiscale", "unet", "fourier"):
            for shape in ((9, 7), (17, 12)):
                with self.subTest(name=name, shape=shape):
                    problem, network = example(shape), small(name)
                    guess, residual = starts.propose(network, problem.system)
                    self.assertEqual(guess.shape, problem.system.b.shape)
                    residual.norm(dim=0).mean().backward()
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in network.parameters()))

    def test_guess_ignores_units_and_follows_the_load(self):
        problem = example()
        for name in ("multiscale", "unet", "fourier"):
            network = small(name).double()
            system = starts.prepare(pde.diffusion((9, 7)), np.eye(63)[:, :2], shape=(9, 7), hierarchy=True, dtype=torch.float64)[0]
            guess = starts.propose(network, system)[0]
            self.assertEqual(network(system.with_loads(torch.zeros_like(system.b))).abs().max().item(), 0.0, name)
            flipped = network(system.with_loads(system.b.flip(1)))
            torch.testing.assert_close(flipped, network(system).flip(1))  # Loads in one batch do not affect each other.
            rescaled = starts.prepare(100 * pde.diffusion((9, 7)), 5 * np.eye(63)[:, :2], shape=(9, 7), hierarchy=True, dtype=torch.float64)[0]
            torch.testing.assert_close(starts.propose(network, rescaled)[0], guess, rtol=1e-6, atol=1e-9)
        self.assertAlmostEqual(problem.system.b.norm(dim=0).max().item(), 1.0, places=5)

    def test_energy_scale_is_optimal(self):
        problem = example()
        y = torch.randn_like(problem.system.b)
        best, residual = starts.energy_scale(problem.system, y)
        torch.testing.assert_close(residual, problem.system.b - problem.system.apply(best), atol=1e-5, rtol=1e-5)
        energy = lambda guess: ((problem.solution - guess) * problem.system.apply(problem.solution - guess)).sum(0)
        for factor in (0.9, 1.1):
            self.assertTrue(torch.all(energy(best) < energy(factor * best)))
        nothing = starts.energy_scale(problem.system, torch.zeros_like(y))[0]
        self.assertTrue(torch.all(nothing == 0))

    def test_hierarchy_covers_every_unknown(self):
        A = pde.diffusion((20, 15))
        for use_pyamg in (True, False):
            with patch.dict("sys.modules", {} if use_pyamg else {"pyamg": None, "pyamg.aggregation": None}):
                levels = starts.build_levels(A, "cpu", torch.float32)
            self.assertLessEqual(levels[-1].node.shape[0], 6)
            for fine, coarse in zip(levels, levels[1:]):
                self.assertEqual(sorted(set(fine.parent.tolist())), list(range(coarse.node.shape[0])))
                self.assertEqual(fine.parent.numel(), fine.node.shape[0])
                self.assertLess(coarse.node.shape[0], fine.node.shape[0])


class LossTests(unittest.TestCase):
    def test_cg_matches_the_reference_solver(self):
        from eval.error_study import pcg
        problem = example((12, 10))
        A = sparse.csr_matrix(problem.system.A.to_dense().double().numpy())
        history = training.cg_residuals(problem.system, torch.zeros_like(problem.system.b), 1e-8)
        counts = training.iteration_counts(history, 1e-8)
        for column in range(4):
            b = problem.system.b[:, column].double().numpy()
            reference = pcg(A, b, np.zeros_like(b), lambda r: r, tol=1e-8, maxiter=500)[1]
            self.assertLessEqual(abs(counts[column] - (len(reference) - 1)), 1)

    def test_smooth_count_tracks_the_true_count(self):
        problem = example((12, 10))
        for start in (torch.zeros_like(problem.solution), 0.999 * problem.solution):
            history = training.cg_energy_errors(problem.system, start, problem.exact, 1e-8)
            smooth = training.smooth_iterations(history, 1e-8).numpy()
            np.testing.assert_allclose(smooth, training.iteration_counts(history, 1e-8), atol=1.5)

    def test_iteration_gradient_is_exact(self):
        problem = example((8, 6), loads=1)
        start = 0.9 * problem.exact[1]
        direction = torch.as_tensor(np.random.default_rng(1).standard_normal(start.shape))
        direction /= direction.norm() / start.norm()
        value = lambda x: training.smooth_iterations(training.cg_energy_errors(problem.system, x, problem.exact, 1e-4), 1e-4).sum()
        x = start.clone().requires_grad_()
        value(x).backward()
        step = 1e-5
        numeric = (value(start + step * direction) - value(start - step * direction)) / (2 * step)
        self.assertAlmostEqual((x.grad * direction).sum().item(), numeric.item(), delta=1e-3 * abs(numeric.item()) + 1e-6)

    def test_every_loss_is_small_for_an_exact_guess_and_has_a_gradient(self):
        problem = example()

        class Known(torch.nn.Module):
            def __init__(self, noise):
                super().__init__()
                self.noise = torch.nn.Parameter(torch.tensor(float(noise)))

            def forward(self, system):
                return problem.solution + self.noise * torch.linspace(-1, 1, problem.solution.numel()).reshape(problem.solution.shape)

        for kind in training.LOSSES + training.SOLVER_LOSSES:
            exact = training.loss_value(kind, Known(0.0), problem, problem.system, problem.exact)
            network = Known(1.0)
            rough = training.loss_value(kind, network, problem, problem.system, problem.exact)
            rough.backward()
            self.assertLess(exact.item(), 0.5 * rough.item(), kind)
            self.assertGreater(network.noise.grad.item(), 0.0, kind)

    def test_mixed_loads_keep_matching_solutions(self):
        problem = example(loads=8)
        system, (load, solution) = training.mixed_loads(problem, np.random.default_rng(0))
        torch.testing.assert_close(system.apply(solution.float()), system.b, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(load.float(), system.b)
        torch.testing.assert_close(system.b[:, 4:], problem.system.b[:, 4:])
        self.assertFalse(torch.allclose(system.b[:, :4], problem.system.b[:, :4]))


class TrainerTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.examples = [example((9, 7), 8, 1), example((8, 8), 8, 2)]
        patcher = patch.dict(starts.NETWORKS, {"unet": lambda: starts.UNet(4, 3)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_training(self, name, **options):
        return training.train_run(Path(self.folder.name) / name, "unet", "iterations", 3, self.examples, steps=12, **options)

    def test_an_interrupted_run_ends_exactly_like_an_uninterrupted_one(self):
        self.assertEqual(self.run_training("whole"), "done")
        clock = iter(range(10**6))
        with patch.object(training.time, "monotonic", lambda: float(next(clock))):
            statuses = []
            while not statuses or statuses[-1] == "paused":
                statuses.append(self.run_training("parts", deadline=next(clock) + 8.0, save_seconds=3.0))
                self.assertLess(len(statuses), 20)
        self.assertGreater(len(statuses), 2)
        whole, parts = (training.load_network(Path(self.folder.name) / name) for name in ("whole", "parts"))
        for a, b in zip(whole.parameters(), parts.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertFalse((Path(self.folder.name) / "parts" / "state.pt").exists())
        self.assertEqual(self.run_training("parts"), "skipped")

    def test_changed_settings_never_mix_with_old_results(self):
        self.run_training("run")
        with self.assertRaises(ValueError):
            training.train_run(Path(self.folder.name) / "run", "unet", "iterations", 3, self.examples, steps=13)


class NotebookTests(unittest.TestCase):
    def test_notebook_matches_the_code(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "Phase2_Colab.ipynb"
        cells = [c for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
        source = {c["metadata"]["id"]: "".join(c["source"]) for c in cells}
        self.assertFalse(any(c["outputs"] for c in cells))
        for name, text in source.items():
            compile(text, name, "exec")
        self.assertRegex(source["setup"], r'COMMIT = "[0-9a-f]{40}"')
        self.assertIn(f"else {training.STEPS}\n", source["setup"])
        self.assertIn(f"else {json.dumps(list(starts.NETWORKS))}\n", source["setup"])
        runs = sum(len(training.losses_for(name)) for name in starts.NETWORKS)
        self.assertEqual(runs, 2 * len(starts.NETWORKS) + 2)  # The count that Step 4 waits for.


class EndToEndTests(unittest.TestCase):
    def test_train_choose_and_report(self):
        tiny = {"unet": lambda: starts.UNet(4, 3), "local_8": lambda: starts.LocalGraph(8, 1)}
        with tempfile.TemporaryDirectory() as folder, patch.dict(starts.NETWORKS, tiny, clear=True), \
                patch.object(evaluation, "LARGE", (900,)), patch.object(evaluation, "POD_GRID", 17), patch.object(evaluation, "POD_MODES", 8):
            data, runs = Path(folder) / "data", Path(folder) / "runs"
            for split, count in (("train", 6), ("val", 8)):
                for index in range(count):
                    build_dataset.build_generated((str(data), "poisson", index, split))
            rows = list(iter_samples(data, verify=False))
            for split in ("train", "val"):
                write_jsonl([r for r in rows if r["split"] == split], data / "splits" / f"{split}.jsonl")
            common = ["phase2", "--data", str(data), "--device", "cpu"]
            for stage in ("screen", "seeds"):
                with patch("sys.argv", [*common, "--output", str(runs), "--stage", stage, "--steps", "2", "--networks", *tiny]), patch("builtins.print"):
                    training.main()
            # Multigrid needs an optional package, so a plain solve stands in for it here.
            with patch("sys.argv", [*common, "--runs", str(runs), "--large", "1", "--timed", "1", "--repeats", "1"]), patch("builtins.print"), \
                    patch.object(evaluation, "preconditioner", lambda A, name: lambda r: r):
                evaluation.main()
            summary = json.loads((runs / "report" / "summary.json").read_text())
            self.assertEqual({e["seeds"] for e in summary["decision"]["gate"].values()}, {3})
            self.assertEqual(summary["summary"]["report"]["zero"]["saved_1e-08"], 0.0)
            # Twelve sweeps of a polynomial method save at most about twelve iterations.
            self.assertLessEqual(summary["summary"]["report"]["sweeps_12"]["iterations_saved_1e-08"], 13)
            text = (runs / "report" / "report.md").read_text()
            self.assertTrue(all(word in text for word in ("sine_transform", "sparse_direct", "multigrid_cg", "unet")))
            self.assertNotIn("| NO |", text)


if __name__ == "__main__":
    unittest.main()
