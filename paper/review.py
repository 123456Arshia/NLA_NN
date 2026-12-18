"""Recompile the private review edition using only checksummed study exports."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))


def verify_archive(path, sha, dest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Unexpected ZIP checksum for {path.name}")
    with zipfile.ZipFile(path) as z:
        if len(z.namelist()) != len(set(z.namelist())):
            raise ValueError(f"Duplicate ZIP member in {path.name}")
        proof = z.read("complete.json")
        dest.mkdir()
        for name, digest in json.loads(proof)["sha256"].items():
            if Path(name).name != name or Path(name).suffix not in (".csv", ".json"):
                raise ValueError("Unexpected evidence filename")
            content = z.read(name)
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Invalid table checksum for {name}")
            (dest / name).write_bytes(content)
        (dest / "complete.json").write_bytes(proof)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", type=Path, help="Directory containing the verified execution ZIPs")
    parser.add_argument("--output", type=Path, default=HERE / "manuscript.pdf")
    args = parser.parse_args()
    cmd = [sys.executable, str(HERE / "build.py"), "--output", str(args.output.resolve()),
           "--replicate", "reports/colab/replicate", "--explain", "reports/colab/explain", "--development"]
    with tempfile.TemporaryDirectory(prefix="warm-start-review-") as td:
        for line in (ROOT / "docs/evidence.sha256").read_text().splitlines():
            sha, name = line.split()
            parts = name.split("-")
            if len(parts) != 4 or parts[1] not in ("directions", "timing", "sequence_test", "ablation", "sequence_dev"):
                continue
            run = Path(td)/Path(name).stem
            verify_archive(args.exports/name, sha, run)
            option = parts[1]
            if option == "sequence_dev":
                from paper.development import DATA, extract
                if json.loads(DATA.read_bytes()) != extract(run):
                    raise ValueError("Development summaries differ from verified trials")
                continue
            if option == "sequence_test":
                option = "replica" if parts[2].startswith("replica") else "run"
            cmd.extend(["--"+option, str(run)])
        subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
