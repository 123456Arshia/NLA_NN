"""Check the dataset families, solver certificates, splits and real-matrix reader."""
import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.io import mmwrite
from scipy.spatial.distance import cdist

from data.graph_loader import symmetric_scale
from datasets import build_dataset, io_utils, real_matrices
from datasets.build_dataset import Factor
from datasets.families import FAMILIES, LOADS, make_load
from datasets.make_manifest import iter_samples, write_jsonl
from datasets.split_manifest import check_disjoint
from train.train_rgs import GraphDataset


class FamilyTests(unittest.TestCase):
    def test_every_family_is_repeatable_and_keeps_its_promises(self):
        for name, family in FAMILIES.items():
            with self.subTest(name):
                problem = family(np.random.default_rng(4), 600, "train")
                again = family(np.random.default_rng(4), 600, "train")
                n = problem.A.shape[0]
                self.assertEqual((problem.A != again.A).nnz, 0)
                self.assertTrue(400 <= n <= 800, n)
                self.assertEqual(problem.points.shape[0], n)
                self.assertTrue(problem.points.min() >= 0 and problem.points.max() <= 1)
                self.assertEqual(Factor(problem.A).spd, problem.spd)
                self.assertEqual(Factor(problem.A).symmetric, name != "convection_diffusion")
                for kind in set(LOADS):
                    b = make_load(kind, problem, np.random.default_rng(0))
                    self.assertTrue(np.all(np.isfinite(b)) and np.any(b), kind)

    def test_poisson_grids_never_repeat_across_splits(self):
        shapes = {}
        for split in ("train", "val", "test"):
            drawn = (FAMILIES["poisson"](np.random.default_rng(i), 500, split) for i in range(40))
            shapes[split] = {p.parameters["shape"] for p in drawn if p.parameters["reaction"] == 0}
            self.assertTrue(shapes[split])
        self.assertFalse(shapes["train"] & shapes["val"] or shapes["train"] & shapes["test"] or shapes["val"] & shapes["test"])

    def test_unstructured_elements_reproduce_linear_functions(self):
        # Deep inside a uniform material, a linear function carries no load.
        for seed in range(20):
            problem = FAMILIES["unstructured"](np.random.default_rng(seed), 500, "train")
            inside = np.asarray(abs(problem.A).sum(axis=1)).ravel() > 0
            flat = np.abs(np.asarray(problem.A.sum(axis=1)).ravel()) < 1e-9
            self.assertGreater(flat[inside].mean(), 0.5)
            if problem.parameters["log_std"] < 0.3:
                scale = np.asarray(abs(problem.A).sum(axis=1)).ravel()
                loads = np.abs(problem.A @ problem.points)[flat] / scale[flat, None]
                self.assertLess(np.median(loads), 0.05)

    def test_stokes_flow_conserves_mass(self):
        problem = FAMILIES["stokes"](np.random.default_rng(1), 900, "train")
        pressure = problem.component == 2
        x = Factor(problem.A).solve(make_load("smooth", problem, np.random.default_rng(2)))
        divergence = problem.A[pressure][:, ~pressure] @ x[~pressure]
        gradient = problem.A[~pressure][:, pressure] @ x[pressure]
        self.assertLess(np.linalg.norm(divergence), 1e-4 * np.linalg.norm(gradient))
        level = problem.A @ pressure.astype(float)
        np.testing.assert_allclose(level[~pressure], 0, atol=1e-10)  # A constant pressure drives no flow.

    def test_training_scaling_bounds_every_entry(self):
        # Stokes has a tiny pressure diagonal, which once inflated its scaled entries 500-fold.
        for name, family in FAMILIES.items():
            A = family(np.random.default_rng(6), 600, "train").A
            scale = symmetric_scale(A)
            scaled = abs(sparse.diags(scale) @ A @ sparse.diags(scale))
            self.assertLessEqual(scaled.max(), 1 + 1e-5, name)
            np.testing.assert_allclose(symmetric_scale(100.0 * A), scale / 10, rtol=1e-6)
            if name not in ("stokes", "convection_diffusion"):
                np.testing.assert_allclose(scaled.diagonal(), 1.0)

    def test_heat_loads_are_consecutive_steps(self):
        problem = FAMILIES["heat_sequence"](np.random.default_rng(3), 500, "train")
        factor = Factor(problem.A)
        B, X = problem.sequence(np.random.default_rng(0), factor.solve, 6)
        source = B[:, 1:] - X[:, :-1] / problem.parameters["time_step"]
        self.assertGreater(source.min(), -1e-6 * np.abs(B).max())  # The heat source is never negative.
        change = np.linalg.norm(np.diff(X, axis=1), axis=0) / np.linalg.norm(X[:, 1:], axis=0)
        self.assertLess(change.max(), 0.5)

    def test_smooth_loads_are_smooth_in_space(self):
        problem = FAMILIES["unstructured"](np.random.default_rng(5), 900, "train")
        nearest = cdist(problem.points, problem.points) + 9 * np.eye(len(problem.points))
        near = nearest.argmin(axis=1)
        correlation = lambda b: np.corrcoef(b, b[near])[0, 1]
        self.assertGreater(correlation(make_load("smooth", problem, np.random.default_rng(1))), 0.8)


class CertificateTests(unittest.TestCase):
    def test_definiteness_is_measured(self):
        self.assertTrue(Factor(sparse.csr_matrix([[2.0, 1.0], [1.0, 2.0]])).spd)
        self.assertFalse(Factor(sparse.csr_matrix([[1.0, 2.0], [2.0, 1.0]])).spd)
        self.assertFalse(Factor(sparse.csr_matrix([[2.0, 1.0], [0.0, 2.0]])).spd)

    def test_singular_and_nonfinite_matrices_are_rejected(self):
        with self.assertRaises((ValueError, RuntimeError)):
            build_dataset.examine(sparse.csr_matrix([[1.0, 1.0], [1.0, 1.0 + 1e-15]]))
        with self.assertRaises(ValueError):
            build_dataset.examine(sparse.csr_matrix([[np.nan, 0.0], [0.0, 1.0]]))


class BuildTests(unittest.TestCase):
    def test_samples_are_exact_disjoint_and_ready_for_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for domain in ("darcy_jump", "stokes", "heat_sequence"):
                for split, count in (("train", 2), ("val", 1), ("test", 1)):
                    for index in range(count):
                        build_dataset.build_generated((folder, domain, index, split))
            rows = list(iter_samples(root))  # This also verifies every checksum.
            self.assertEqual(len(rows), 12)
            check_disjoint({s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")})
            for row in rows:
                sample = root / row["path"]
                A, B, X = io_utils.load_matrix(sample), np.load(sample / "b.npy"), np.load(sample / "x_true.npy")
                self.assertEqual(B.shape, (row["n"], len(LOADS)))
                self.assertLess(build_dataset.relative_residuals(A, X, B).max(), 1e-9)
            write_jsonl(rows, root / "all.jsonl")
            data = GraphDataset(root, root / "all.jsonl")
            self.assertEqual(len(data), 12 * len(LOADS))
            first, last = data[0][2].numpy(), data[len(LOADS) - 1][2].numpy()
            stored = np.load(root / rows[0]["path"] / "b.npy")
            np.testing.assert_array_equal(first, stored[:, 0])
            np.testing.assert_array_equal(last, stored[:, -1])
            self.assertEqual(build_dataset.summarise(rows)["stokes"]["train"], {"matrices": 2, "systems": 16})


class RealMatrixTests(unittest.TestCase):
    @staticmethod
    def archive(name, A, b):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w:gz") as tar:
            for leaf, content in ((f"{name}.mtx", A), (f"{name}_b.mtx", b), ("../escape.mtx", A)):
                data = io.BytesIO()
                mmwrite(data, content)
                info = tarfile.TarInfo(f"{name}/{leaf}")
                info.size = len(data.getvalue())
                tar.addfile(info, io.BytesIO(data.getvalue()))
        return stream.getvalue()

    def test_reader_returns_the_matrix_and_supplied_load(self):
        A, b = sparse.csr_matrix([[4.0, 1.0], [0.0, 3.0]]), np.array([[1.0], [2.0]])
        matrix, loads = real_matrices.read_archive(self.archive("toy", A, b), "toy")
        self.assertEqual((matrix != A).nnz, 0)
        np.testing.assert_array_equal(loads, b)
        with self.assertRaises(ValueError):
            real_matrices.read_archive(self.archive("toy", A, b), "other")

    def test_changed_archives_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "G__toy.tar.gz").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                real_matrices.fetch("G", "toy", Path(folder), hashlib.sha256(b"original").hexdigest())
            self.assertEqual(real_matrices.fetch("G", "toy", Path(folder)), b"changed")

    def test_pinned_selection_keeps_groups_apart(self):
        record = json.loads(real_matrices.SELECTION.read_text())
        homes = {}
        for entry in record["matrices"]:
            self.assertEqual(entry["split"], real_matrices.split_of(entry["group"]))
            self.assertEqual(homes.setdefault(entry["group"], entry["split"]), entry["split"])
            self.assertEqual(len(entry["sha256"]), 64)
        self.assertTrue(all(homes.get(group, "train") == "train" for group in real_matrices.SEEN_GROUPS))
        self.assertGreaterEqual(sum(entry["split"] == "test" for entry in record["matrices"]), 60)


if __name__ == "__main__":
    unittest.main()
