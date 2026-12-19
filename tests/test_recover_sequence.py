"""Exercise interruptions and VM changes on 5x5 operators only."""
import copy
import csv
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from eval import sequence_study as study
from eval.colab_study import checkpoint, digest, encoded

# The original sealed Colab bundle excludes all scripts.
try:
    from scripts.recover_sequence import Recovery, streams
except ModuleNotFoundError as exc:
    if exc.name not in {"scripts", "scripts.recover_sequence"}:
        raise
    Recovery = None


@unittest.skipIf(Recovery is None, "Standalone recovery tool not in this bundle")
class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "recovered"
        self.src = self.root / "original"
        self.blocks = self.src / "blocks"
        self.blocks.mkdir(parents=True)
        # Two methods and repeated solves make dropped repeats and rotations observable.
        small = (study.CHECK, (7,), 3, 3, ("lu", "adaptive"))
        toy = patch.dict(study.PROFILES, {"sequence_check": small})
        toy.start()
        self.addCleanup(toy.stop)
        self.cfg = study.settings("sequence_check", "cpu", "a"*64)
        self.cfg["environment"].update(runtime="1"*16, threads=1)
        (self.src / "settings.json").write_bytes(encoded(self.cfg))
        self.slots = streams(self.cfg)
        self.keys = list(self.slots)
        for index in (0, 2, 4):
            key = self.keys[index]
            slot = self.slots[key]
            case = study.load_case(slot["case"])
            rows = study.collect(case, self.cfg, slot["workload"], 7, {}, index)
            checkpoint(self.blocks, key, lambda: rows)
        self.path = self.blocks / f"{self.keys[0]}.json"

    def test_partial_snapshot_and_incremental_zip(self):
        (self.blocks / ".interrupted.tmp").write_text("partial")
        archive = shutil.make_archive(str(self.root / "snapshot"), "zip", self.root, self.src.name)
        job = Recovery(self.output)
        job.load([self.src, Path(archive)])
        self.assertEqual(job.missing(), [self.keys[i] for i in (1, 3, 5, 6, 7)])
        with self.assertRaisesRegex(ValueError, "every verified block"):
            job.describe()
        with self.assertRaisesRegex(ValueError, "Wrong private bundle"):
            job.resume("b"*64)
        self.assertFalse(list(self.output.glob("*.csv")))
        self.assertFalse(list(self.output.rglob("complete.json")))

    def test_resume_noncontiguous_offsets_warmups_and_two_vms(self):
        job = Recovery(self.output)
        job.load([self.src])
        second = copy.deepcopy(self.cfg)
        second["environment"]["runtime"] = "2"*16
        with (patch.object(study, "settings", return_value=second),
              patch.object(study, "collect", wraps=study.collect) as collect,
              patch.object(study, "measure", wraps=study.measure) as measure):
            job.resume("a"*64, 2)
            self.assertEqual([call.args[-1] for call in collect.call_args_list], [1, 3])
            warms = [call for call in measure.call_args_list if call.args[-2] == -1]
            self.assertEqual([call.args[1] for call in warms], self.cfg["methods"])
            self.assertEqual(len(warms[0].args[3]), 1)
            self.assertEqual(len(job.missing()), 3)
            again = Recovery(self.output)
            again.load([])
            again.resume("a"*64)
            again.resume("a"*64)
            self.assertEqual([call.args[-1] for call in collect.call_args_list], [1, 3, 5, 6, 7])
        again.describe()
        proof = json.loads(again.manifest.read_text())
        self.assertEqual((proof["completed_blocks"], proof["expected_blocks"]), (8, 8))
        self.assertFalse(proof["claim_permitted"])
        self.assertEqual(len(proof["settings"]), 2)
        self.assertEqual(len(list(self.blocks.glob("*.json"))), 3)
        self.assertFalse(list(self.output.rglob("complete.json")))
        self.assertFalse(list(self.output.rglob("trials.csv")))
        with (self.output / "descriptive_pairs.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["runtime"] for r in rows],
                         [("1" if i in (0,2,4) else "2")*16 for i in range(8)])
        self.assertEqual([r["block"] for r in rows], self.keys)
        with (self.output / "descriptive_summary.csv").open() as stream:
            self.assertTrue(all(r["claim_permitted"] == "False" for r in csv.DictReader(stream)))

    def test_corrupt_rehashed_and_foreign_blocks(self):
        original = json.loads(self.path.read_text())
        for mutation in ("checksum", "partial", "duplicate", "position", "residual", "n", "seed", "setup"):
            with self.subTest(mutation=mutation):
                block = copy.deepcopy(original)
                rows = block["rows"]
                if mutation == "partial":
                    rows.pop()
                elif mutation == "duplicate":
                    rows[-1] = rows[0]
                elif mutation == "setup":
                    rows[1]["setup_ms"] = .001
                elif mutation == "checksum":
                    rows[0]["total_ms"] += 1
                else:
                    rows[0][mutation] += 1
                if mutation != "checksum":
                    block["sha256"] = digest(encoded(rows))
                self.path.write_bytes(encoded(block))
                with self.assertRaises(ValueError):
                    Recovery(self.output).load([self.src])
                self.assertFalse(self.output.exists())

    def test_disallow_conflicting_snapshots_or_design(self):
        other = self.root / "another"
        shutil.copytree(self.src, other)
        cfg = copy.deepcopy(self.cfg)
        cfg["environment"]["runtime"] = "2"*16
        (other / "settings.json").write_bytes(encoded(cfg))
        with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
            Recovery(self.output).load([self.src, other])
        cfg["bundle_sha256"] = "b"*64
        (other / "settings.json").write_bytes(encoded(cfg))
        with self.assertRaisesRegex(ValueError, "Conflicting study"):
            Recovery(self.output).load([self.src, other])
        cfg["history"] = 9
        (other / "settings.json").write_bytes(encoded(cfg))
        with self.assertRaisesRegex(ValueError, "frozen study plan"):
            Recovery(self.output).load([other])

    def test_recheck_persisted_block_and_deletion(self):
        job = Recovery(self.output)
        job.load([self.src])
        stored = next(job.segments.glob("*/blocks/*.json"))
        stored.unlink()
        with self.assertRaisesRegex(ValueError, "evidence changed"):
            Recovery(self.output).load([])

    def test_preserve_failed_repeats(self):
        record = json.loads(self.path.read_text())
        rows = record["rows"]
        rows[0].update(status="resource_error", converged=False, residual=None)
        record["sha256"] = digest(encoded(rows))
        self.path.write_bytes(encoded(record))
        job = Recovery(self.output)
        job.load([self.src])
        self.assertEqual(job.blocks[self.keys[0]]["statuses"]["resource_error"], 1)
        self.assertNotIn(self.keys[0], job.missing())
        with patch.object(study, "settings", return_value=self.cfg):
            job.resume("a"*64)
        job.describe()
        with (self.output / "descriptive_pairs.csv").open() as stream:
            data = next(csv.DictReader(stream))
        self.assertEqual((data["ratio"], data["fastest_ms"]), ("", ""))
