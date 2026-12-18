"""Build a reproducible private study archive from a committed checkout."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.sequence_cases import SOURCES, load_case
from eval.sequence_study import MODEL_SHA


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build(output, fetch):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)
    revision = git("rev-parse", "HEAD").decode().strip()
    paths = ["bench_solvers.py", "curriculum.yaml", "dry_run.py", "requirements.txt",
             "data", "models", "datasets", "eval", "tests", "train", "scripts/recover_sequence.py",
             "scripts/session_study.py", "scripts/session_store.py", "scripts/session_analysis.py",
             "docs/session_protocol.md", "reports/cv_benchmark",
             "reports/cv_benchmark_h4", "docs/matrix_sources.json", "docs/protocol.md",
             "docs/colab.md", "docs/cv_benchmark.md", "docs/technical_report.md",
             "docs/costplot.svg", "docs/timeplot.svg"]
    names = git("ls-tree", "-r", "--name-only", revision, "--", *paths).decode().splitlines()
    if git("diff", "--name-only", revision, "--", *paths).strip():
        raise ValueError("Commit changes to the study inputs before building.")
    files = {n: (ROOT/n).read_bytes() for n in names}
    if sha(files["models/rgs/best.pt"]) != MODEL_SHA:
        raise ValueError("Invalid model weights")
    for case, spec in SOURCES.items():
        rel = f"cache/suitesparse/{case}.tar.gz"
        if not (ROOT/rel).is_file() and fetch:
            load_case(case, offline=False)
        files[rel] = (ROOT/rel).read_bytes()
        with tarfile.open(fileobj=io.BytesIO(files[rel]), mode="r:gz") as tf:
            name = case.split("/")[-1]
            member = tf.getmember(f"{name}/{name}.mtx")
            if not member.isfile() or sha(tf.extractfile(member).read()) != spec["matrix_sha256"]:
                raise ValueError(f"Matrix checksum failed for {case}")
    files["REVISION"] = (revision + "\n").encode()
    files["SHA256.json"] = (json.dumps({k: sha(v) for k,v in files.items()}, indent=2, sort_keys=True)+"\n").encode()
    with ZipFile(output, "w") as bundle:
        for name, data in sorted(files.items()):
            info = ZipInfo(name, (2026, 12, 19, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            bundle.writestr(info, data)
    with ZipFile(output) as check:
        if check.testzip() is not None:
            raise ValueError("Corrupt archive")
    print(sha(output.read_bytes()), output, revision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("nlann-study-v2.zip"))
    parser.add_argument("--fetch", action="store_true", help="Download missing SuiteSparse archives")
    args = parser.parse_args()
    build(args.output, args.fetch)
