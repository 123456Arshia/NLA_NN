"""Publish one independently recoverable ZIP per verified sequence checkpoint.

The runner owns the single-writer lease and validates the scientific design.
This layer binds the original bytes, runtime, cohort and design to a marker.
Directory rename publishes only fully staged commits on the mounted filesystem.
A successful read-back cannot attest to remote Drive synchronization.
"""
from __future__ import annotations

import errno
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import zipfile


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _encode(fields):
    return (json.dumps(fields, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _safe(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError(f"Unsafe store identifier {value!r}")


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or unsafe evidence file {path}")
    return path.read_bytes()


def _sync(fd):
    try:
        os.fsync(fd)
    except OSError as exc:
        # Some FUSE mounts lack fsync. Always close and re-read the data.
        if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.ENOSYS):
            raise


def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        _sync(fd)
    finally:
        os.close(fd)


def _write(path, data):
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        _sync(stream.fileno())
    if _read(path) != data:
        raise ValueError(f"Failed read-back for {path}")


def _publish(dest, populate):
    if dest.is_symlink():
        raise ValueError(f"Unsafe store path {dest}")
    if dest.exists():
        return
    with tempfile.TemporaryDirectory(dir=dest.parent, suffix=".tmp") as temp:
        stage = Path(temp)
        populate(stage)
        _sync_dir(stage)
        try:
            # A rename cannot replace another writer's nonempty directory.
            os.rename(stage, dest)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            # The caller verifies the winning publication against its inputs.
        _sync_dir(dest.parent)


class Store:
    def __init__(self, root: Path, cohort: str, design_hash: str):
        _safe(cohort)
        if not isinstance(design_hash, str) or not re.fullmatch("[a-f0-9]{64}", design_hash):
            raise ValueError("Expected a lowercase SHA-256 design digest")
        self.root = Path(root)
        self.commits = self.root / "commits"
        self.identity = dict(version=1, cohort=cohort, design_sha256=design_hash)

    def _prepare(self, create):
        if self.root.is_symlink() or self.commits.is_symlink():
            raise ValueError("Unsafe store directory")
        identity = _encode(self.identity)
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
            _publish(self.commits, lambda d: _write(d / ".identity.json", identity))
        elif not self.commits.exists():
            return False
        if _read(self.commits / ".identity.json") != identity:
            raise ValueError("Wrong cohort or design for this store")
        return True

    def _metadata(self, key, settings, block):
        try:
            runtime = json.loads(settings)["environment"]["runtime"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Missing runtime in settings") from exc
        _safe(runtime)
        return dict(**self.identity, key=key, runtime=runtime,
                    settings_sha256=_sha(settings), block_sha256=_sha(block))

    def _stage(self, stage, key, settings, block):
        metadata = self._metadata(key, settings, block)
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            for name, raw in (("settings.json", settings), (f"blocks/{key}.json", block),
                              ("metadata.json", _encode(metadata))):
                archive.writestr(zipfile.ZipInfo(name), raw, compress_type=zipfile.ZIP_DEFLATED)
        payload = data.getvalue()
        checksum = _sha(payload)
        _write(stage / f"{key}-{checksum}.zip", payload)
        _sync_dir(stage)
        _write(stage / "commit.json", _encode(dict(**metadata, payload_sha256=checksum)))

    def _load(self, key):
        _safe(key)
        folder = self.commits / key
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError(f"Invalid commit directory for {key}")
        marker = _read(folder / "commit.json")
        manifest = json.loads(marker)
        files = [p for p in folder.iterdir() if p.name != "commit.json"]
        if len(files) != 1:
            raise ValueError(f"Expected one payload for {key}")
        payload = _read(files[0])
        checksum = _sha(payload)
        if (files[0].name != f"{key}-{checksum}.zip" or not isinstance(manifest, dict)
                or manifest.get("payload_sha256") != checksum):
            raise ValueError(f"Invalid payload digest for {key}")
        try:
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                names = ["settings.json", f"blocks/{key}.json", "metadata.json"]
                if archive.namelist() != names:
                    raise ValueError(f"Unexpected ZIP members for {key}")
                settings, block, recorded = map(archive.read, names)
        except zipfile.BadZipFile as exc:
            raise ValueError(f"Invalid ZIP for {key}") from exc
        metadata = self._metadata(key, settings, block)
        if (recorded != _encode(metadata)
                or marker != _encode(dict(**metadata, payload_sha256=checksum))):
            raise ValueError(f"Corrupt commit or wrong identity for {key}")
        return settings, block

    def commit(self, key: str, settings: bytes, block: bytes) -> None:
        _safe(key)
        if not isinstance(settings, bytes) or not isinstance(block, bytes):
            raise TypeError("Supply original settings and checkpoint bytes")
        self._prepare(create=True)
        _publish(self.commits / key, lambda stage: self._stage(stage, key, settings, block))
        if self._load(key) != (settings, block):
            raise ValueError(f"Conflicting duplicate checkpoint {key}")

    def iter_blocks(self):
        if not self._prepare(create=False):
            return
        for folder in sorted(self.commits.iterdir()):
            if folder.name == ".identity.json" or folder.name.endswith(".tmp"):
                continue
            yield folder.name, *self._load(folder.name)
