import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import sparse

from eval import colab_study as study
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

    def test_grid_requires_all_methods_repeats_and_restarts(self):
        case = SimpleNamespace(A=sparse.csr_matrix([[1., 1.], [0., 1.]]), spd=False, name="toy")
        model = SimpleNamespace(propose=lambda A, b: (b, 0., 0.))
        matrices = {"toy": dict(order=2, nnz=3, spd=False)}
        for profile, change in [("replicate", {"repeat": 5}), ("explain", {"restart": 99})]:
            plan = PLANS[profile]
            rows = collect(case, plan, "gaussian", 4, model)

            def validate(block):
                study._validate_grid(block, plan, matrices, ("gaussian",), (4,))

            validate(rows)
            for corrupt in (rows[:-1], rows[:-1] + [rows[0]], rows[:-1] + [dict(rows[-1], **change)],
                            rows[:-1] + [dict(rows[-1], method="unregistered")]):
                with self.assertRaises(ValueError):
                    validate(corrupt)
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(ValueError, "Missing"):
                    checkpoint(Path(tmp), "bad", lambda: rows[:-1], validate=validate)
                self.assertFalse((Path(tmp) / "bad.json").exists())
                checkpoint(Path(tmp), "existing", lambda: rows[:-1])
                with self.assertRaisesRegex(ValueError, "Missing"):
                    checkpoint(Path(tmp), "existing", lambda: self.fail(), validate=validate)

    def test_nonfinite_proposal_preserves_guarded_timing_only(self):
        case = SimpleNamespace(A=sparse.csr_matrix([[1., 1.], [0., 1.]]), spd=False, name="toy")
        model = SimpleNamespace(propose=lambda A, b: (np.full_like(b, np.nan), 0., 0.))
        rows = collect(case, PLANS["check"], "gaussian", 4, model)
        neural = next(r for r in rows if r["method"] == "rgs_guarded")
        self.assertIsNone(neural["proposal_residual"])
        self.assertFalse(neural["used_rgs"])
        self.assertTrue(neural["converged"])
        self.assertIn(b'"proposal_residual": null', study.encoded(rows))
        neural["relative_forward_error"] = None
        self.assertEqual(time_tables(rows)[0]["joint"], 1)
        with self.assertRaisesRegex(ValueError, "Nonfinite probe proposal"):
            collect(case, PLANS["explain"], "gaussian", 4, model)

    def test_legacy_export_verification(self):
        # Deliberately omit v2-only code_revision and environment metadata.
        plan = PLANS["check"]
        settings = dict(profile="check", plan=asdict(plan), guard=study.GUARD, tolerance=study.TOL,
                        maxiter=study.LIMIT, checkpoint_sha256=study.sha256_of(study.CHECKPOINT))
        matrices = {name: dict(order=2, nnz=3, spd=False) for name in study.EXPECTED_CASES["check"]}
        model = SimpleNamespace(propose=lambda A, b: (b, 0., 0.))
        rows = []
        for name in matrices:
            case = SimpleNamespace(A=sparse.csr_matrix([[1., 1.], [0., 1.]]), spd=False, name=name)
            rows.extend(collect(case, plan, "gaussian", 4, model))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files = {"settings.json": study.encoded(settings), "matrices.json": study.encoded(matrices),
                     "trials.csv": study.csv_bytes(rows), "timing_summary.csv": study.csv_bytes(time_tables(rows))}

            def save():
                for name, data in files.items():
                    (folder / name).write_bytes(data)
                hashes = {name: study.digest(data) for name, data in files.items()}
                (folder / "complete.json").write_bytes(study.encoded(dict(rows=len(rows), sha256=hashes)))

            save()
            self.assertEqual(study.verify_legacy_run(folder)["rows"], 12)
            (folder / "trials.csv").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "checksum"):
                study.verify_legacy_run(folder)
            files["trials.csv"] = study.csv_bytes(rows[:-1] + [rows[0]])
            save()
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                study.verify_legacy_run(folder)

    def test_revision_and_runtime_provenance(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(study, "ROOT", Path(tmp)):
            with patch.object(study, "current_git_sha", return_value="git-revision"):
                self.assertEqual(study.code_revision(), "git-revision")
                (Path(tmp) / "REVISION").write_text("bundle-revision\n")
                self.assertEqual(study.code_revision(), "bundle-revision")
        with patch.dict("os.environ", {"COLAB_GPU": "0"}):
            info = study.env_info("cpu", timed=False)
        self.assertTrue(info["colab"])
        self.assertTrue(info["platform"])
