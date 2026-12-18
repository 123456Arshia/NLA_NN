"""Storage checks use synthetic bytes only, without timing any solvers."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import errno
import hashlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import zipfile

try:
    from scripts import session_store as storage
except (ModuleNotFoundError, ImportError) as exc:
    if exc.name not in {"scripts", "scripts.session_store"}:
        raise
    storage = None


@unittest.skipIf(storage is None, "Session tools omitted from original study package")
class StoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "primary"
        self.store = storage.Store(self.root, "primary", "a"*64)
        self.key = "HB_bcsstk14-smooth-1729"
        self.cfg = b'{"environment":{"runtime":"0123456789abcdef"}}\n'
        self.block = b'{ "rows": [], "sha256": "fixture" }\n'

    def commit(self):
        self.store.commit(self.key, self.cfg, self.block)
        return self.store.commits / self.key

    def test_exact_retry_portable_zip_and_restart(self):
        from scripts.recover_sequence import snapshot
        self.assertEqual(list(self.store.iter_blocks()), [])
        self.assertFalse(self.root.exists())
        folder = self.commit()
        payload = next(folder.glob("*.zip"))
        marker = json.loads((folder / "commit.json").read_bytes())
        self.assertEqual(marker["payload_sha256"], hashlib.sha256(payload.read_bytes()).hexdigest())
        self.assertEqual(marker["runtime"], "0123456789abcdef")
        with ExitStack() as stack:
            source = snapshot(payload, stack)
            self.assertEqual((source / "settings.json").read_bytes(), self.cfg)
            blocks = source / "blocks"
            self.assertTrue(blocks.is_dir())
            self.assertEqual([p.name for p in blocks.iterdir()], [self.key + ".json"])
            self.assertEqual((blocks / (self.key + ".json")).read_bytes(), self.block)
        with patch.object(storage, "_write", side_effect=AssertionError("retry rewrote evidence")):
            self.commit()
            for cfg, block in [(self.cfg, self.block.rstrip()), (self.cfg.rstrip(), self.block)]:
                with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
                    self.store.commit(self.key, cfg, block)
        reopened = storage.Store(self.root, "primary", "a"*64)
        second = self.cfg.replace(b"0123", b"abcd")
        reopened.commit("another", second, self.block)
        self.assertEqual(list(reopened.iter_blocks()),
                         [(self.key, self.cfg, self.block), ("another", second, self.block)])

    def test_interruptions_never_publish_partial_data(self):
        self.store.commit("already", self.cfg, self.block)
        staged = self.store.commits / "broken.tmp"
        staged.mkdir()
        (staged / "commit.json").write_bytes(b"{")
        (self.store.commits / "dangling.zip.tmp").write_bytes(b"x")

        def interrupt(path, raw):
            if path.name == "commit.json":
                self.assertEqual(len(list(path.parent.glob("*.zip"))), 1)
                raise OSError("Interrupted before commit")
            original(path, raw)

        original = storage._write
        with patch.object(storage, "_write", side_effect=interrupt), self.assertRaises(OSError):
            self.commit()
        self.assertEqual(list(self.store.iter_blocks()), [("already", self.cfg, self.block)])
        # Simulate a lost acknowledgement after a successful publication.
        with patch.object(self.store, "_load", side_effect=OSError("disconnect")), self.assertRaises(OSError):
            self.commit()
        self.commit()
        self.assertEqual(len(list(self.store.iter_blocks())), 2)

    def test_marker_and_payload_fail_closed(self):
        folder = self.commit()
        for path in folder.iterdir():
            original = path.read_bytes()
            for mutation in (None, original[:-1], original + b"x"):
                with self.subTest(file=path.name), self.assertRaises(ValueError):
                    if mutation is None:
                        path.unlink()
                    else:
                        path.write_bytes(mutation)
                    list(self.store.iter_blocks())
                with self.assertRaises(ValueError):
                    self.commit()
                path.write_bytes(original)
        for name, design in [("other", "a"*64), ("primary", "b"*64)]:
            other = storage.Store(self.root, name, design)
            with self.assertRaises(ValueError):
                list(other.iter_blocks())
            with self.assertRaises(ValueError):
                other.commit("new", self.cfg, self.block)

    def test_reject_unsafe_paths_and_unexpected_zip_entries(self):
        for key in ("", ".", "..", "/tmp", "bad/name", "x\\y", "x.json", "x\n", "é"):
            with self.assertRaises(ValueError):
                self.store.commit(key, self.cfg, self.block)
            with self.assertRaises(ValueError):
                storage.Store(self.root, key, "a"*64)
        with self.assertRaises(ValueError):
            storage.Store(self.root, "primary", "a"*63)
        with self.assertRaises(ValueError):
            self.store.commit("invalid", b"{}", self.block)
        folder = self.commit()
        link = self.store.commits / "link"
        link.symlink_to(folder, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.store.commit("link", self.cfg, self.block)
        with self.assertRaises(ValueError):
            list(self.store.iter_blocks())
        link.unlink()
        archive = next(folder.glob("*.zip"))
        buf = io.BytesIO(archive.read_bytes())
        with zipfile.ZipFile(buf, "a") as z:
            z.writestr("../extra", b"never extract")
        archive.unlink()
        checksum = hashlib.sha256(buf.getvalue()).hexdigest()
        (folder / f"{self.key}-{checksum}.zip").write_bytes(buf.getvalue())
        marker = folder / "commit.json"
        marker.write_bytes(storage._encode(dict(json.loads(marker.read_bytes()), payload_sha256=checksum)))
        with self.assertRaisesRegex(ValueError, "ZIP members"):
            list(self.store.iter_blocks())

    def test_competing_writers_cannot_replace_each_other(self):
        for different in (True, False):
            key = f"race-{different}"
            barrier = threading.Barrier(2, timeout=5)
            original = self.store._stage

            def pause(*args):
                original(*args)
                barrier.wait()

            with patch.object(self.store, "_stage", side_effect=pause), ThreadPoolExecutor(2) as pool:
                blocks = [self.block, self.block.rstrip() if different else self.block]
                jobs = [pool.submit(self.store.commit, key, self.cfg, raw) for raw in blocks]
                errors = [job.exception() for job in jobs]
            self.assertEqual(errors.count(None), 1 if different else 2)
            if different:
                self.assertIsInstance(next(e for e in errors if e), ValueError)
            self.assertIn((key, self.cfg, blocks[errors.index(None)]), list(self.store.iter_blocks()))

    def test_unsupported_fsync_vs_io_error(self):
        with patch.object(storage.os, "fsync", side_effect=OSError(errno.ENOTSUP, "unsupported")):
            self.commit()
        with patch.object(storage.os, "fsync", side_effect=OSError(errno.EIO, "I/O error")):
            with self.assertRaises(OSError):
                self.store.commit("damaged", self.cfg, self.block)
        self.assertEqual(list(self.store.iter_blocks()), [(self.key, self.cfg, self.block)])
