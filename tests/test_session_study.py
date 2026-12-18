"""Use tiny check systems only. No held-out timings or Drive access."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from scripts import session_study as runner


class SessionStudyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.workspace = Path(tmp.name)
        self.root = self.workspace / "Sequence sessions" / "check"
        self.progress = self.root / "progress.json"
        self.commits = self.root / "commits"
        self.log = StringIO()
        previous = runner.study.torch.get_num_threads()
        runner.study.torch.set_num_threads(1)
        self.addCleanup(runner.study.torch.set_num_threads, previous)

    def go(self, action="resume", cohort="check", **kw):
        with redirect_stdout(self.log):
            return runner.execute(self.workspace, cohort, action, **kw)

    def test_restart_and_analyze_across_processes(self):
        original = runner.study.settings

        def run_on(boot, **kw):
            def settings(*args):
                cfg = original(*args)
                cfg["environment"]["runtime"] = boot
                return cfg
            with patch.object(runner.study, "settings", settings):
                return self.go(**kw)

        first = run_on("a"*16, max_blocks=2)
        self.assertEqual(first["completed_blocks"], 2)
        with self.assertRaisesRegex(ValueError, "complete pass"):
            self.go("analyze")
        final = run_on("b"*16)
        self.assertEqual(final["completed_blocks"], 8)
        self.assertEqual(final["missing_blocks"], [])
        self.assertEqual({r["runtime"] for r in final["blocks"].values()}, {"a"*16, "b"*16})
        for k, v in first["blocks"].items():
            self.assertEqual(final["blocks"][k], v)
        with patch.object(runner.study, "collect", side_effect=AssertionError("reran a block")):
            self.assertEqual(self.go()["blocks"], final["blocks"])
            self.go("analyze")
        report = json.loads((self.root / "analysis/results.json").read_bytes())
        self.assertFalse(report["claim_permitted"])
        self.assertFalse(report["amended_claim_permitted"])

    def test_cutoff_and_interrupted_compute(self):
        self.assertEqual(self.go(hours=1e-12)["completed_blocks"], 0)
        first = self.go(max_blocks=1)
        with patch.object(runner.study, "collect", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.go()
        self.assertTrue(list(self.root.glob("interrupted-*.json")))
        self.assertEqual(first["blocks"], self.go("status")["blocks"])
        self.assertEqual(self.go(max_blocks=1)["completed_blocks"], 2)

    def test_disconnect_between_commit_and_progress(self):
        first = self.go(max_blocks=1)
        old = self.progress.read_bytes()
        second = self.go(max_blocks=1)
        self.progress.write_bytes(old)
        self.assertEqual(self.go("status")["blocks"], second["blocks"])
        key, = second["blocks"].keys() - first["blocks"].keys()
        shutil.rmtree(self.commits / key)
        with self.assertRaisesRegex(ValueError, "missing or changed"):
            self.go()

    def test_refuse_gap_or_role_swap(self):
        first = self.go(max_blocks=2)
        self.progress.unlink()
        early = min(first["blocks"], key=lambda k: first["blocks"][k]["offset"])
        shutil.rmtree(self.commits / early)
        with self.assertRaisesRegex(ValueError, "Gap"):
            self.go("status")
        self.root.rename(self.root.with_name("replica"))
        with self.assertRaisesRegex(ValueError, "Wrong cohort"):
            self.go("status", cohort="replica")

    def test_writer_ownership_takeover_and_vm_assignment(self):
        with runner.writer(self.root) as verify:
            with self.assertRaisesRegex(RuntimeError, "Writer present"):
                self.go("status")
            verify()
        (self.root / "writer.json").write_bytes(b"interrupted")
        self.go("status", takeover=True)
        self.assertIn(b"interrupted", [p.read_bytes() for p in self.root.glob("interrupted-*.json")])
        for role in ("primary", "primary"):
            runner.reserve(self.root, role, "a"*16)
        with self.assertRaisesRegex(ValueError, "other pass"):
            runner.reserve(self.root, "replica", "a"*16)
        with self.assertRaisesRegex(ValueError, "original VM"):
            runner.reserve(self.root, "replica", runner.EARLY_BOOT)

    def test_missing_legacy_backups_and_wrong_design(self):
        with self.assertRaisesRegex(ValueError, "original three"):
            self.go("status", cohort="primary")
        with patch.object(runner, "AMENDMENT", "0"*64):
            with self.assertRaisesRegex(ValueError, "amendment"):
                self.go()
        with self.assertRaisesRegex(ValueError, "duration"):
            self.go(hours=float("nan"))
