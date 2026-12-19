"""Check the saved evidence and build the private interim article, optionally auditing full exports."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import os
import re
import shutil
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


NEJM_SHA256 = "c52ca7a756258001dd21c8df6f2d00cd65aedf40f09d4bc052291c3602e0ad6b"
FILES = ("manuscript.tex", "references.bib", "figures/cpu-time.pdf",
         "figures/gmres-restarts.pdf", "figures/prediction-cost.pdf", "figures/design.pdf", "tables/cpu.tex",
         "tables/original.tex", "tables/family.tex", "tables/development.tex")


def verify_exports(exports, tmp):
    """Compare both private archives with the compact records used in this edition."""
    from eval.colab_study import verify_legacy_run
    from paper.development import DATA, extract

    checks = {name: sha for sha, name in (line.split() for line in
              (ROOT / "docs/evidence.sha256").read_text().splitlines())}
    for profile, name in (("sequence_dev", "nlann-sequence_dev-study01-cpu.zip"),
                          ("directions", "nlann-directions-frozen01-cpu.zip")):
        run = tmp / profile
        verify_archive(exports / name, checks[name], run)
        if profile == "sequence_dev":
            if json.loads(DATA.read_bytes()) != extract(run):
                raise ValueError("Development summaries differ from verified trials")
        else:
            verify_legacy_run(run)
            for item in ("complete.json", "settings.json", "matrices.json", "pairs.csv"):
                if (run / item).read_bytes() != (ROOT / "reports/direction_pairs" / item).read_bytes():
                    raise ValueError(f"Direction extract differs from the private archive for {item}")


def compile_article(tmp):
    env = os.environ.copy()
    env.setdefault("SOURCE_DATE_EPOCH", "1797638400")
    tex = ["pdflatex", "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error", "manuscript.tex"]
    for cmd in (tex, ["bibtex", "manuscript"], tex, tex, tex):
        result = subprocess.run(cmd, cwd=tmp, env=env, text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stdout[-2000:] + result.stderr[-400:])
    log = (tmp / "manuscript.log").read_text(errors="replace")
    problems = [line for line in log.splitlines() if any(t in line for t in
                ("Overfull", "undefined", "Missing character:", "Please (re)run", "multiply defined"))]
    if problems:
        raise ValueError("Review the final typesetting pass\n" + "\n".join(problems))
    aux = (tmp / "manuscript.aux").read_text()
    keys = set(re.findall(r"\\citation\{([^}]+)\}", aux)) - {"biblatex-control"}
    entries = re.findall(r"\\entry\{([^}]+)\}", (tmp / "manuscript.bbl").read_text())
    if not keys or keys != set(entries) or len(entries) != len(keys):
        raise ValueError(f"Unresolved or duplicated bibliography entries {keys} / {entries}")
    print(f"Verified {len(entries)} numbered references")


def check_source():
    from paper.cog_tables import write
    write(HERE / "tables", check=True)
    subprocess.run([sys.executable, "-m", "scripts.benchmark_view", "--check"], cwd=ROOT, check=True)
    source = (HERE / "manuscript.tex").read_text(encoding="utf-8")
    abstract = source.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0].strip()
    if not 200 <= len(abstract.split()) <= 250 or "\\cite" in abstract or "\n\n" in abstract:
        raise ValueError("Check the length, citations or paragraph count in the abstract")
    if re.findall(r"\\section\{([^}]+)\}", source) != [
            "Introduction", "Results", "Discussion", "Materials and Methods"]:
        raise ValueError("Check numbered section order")
    if "Interim report --- study incomplete" not in source or "Study status" not in source:
        raise ValueError("Keep the current study status visible until a full review")
    for name in FILES:
        if not (HERE / name).is_file():
            raise FileNotFoundError(name)
    print(f"Verified the Cog source and {len(abstract.split())}-word abstract")


def prepare(tmp, nejm):
    for name in FILES:
        dest = tmp / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE / name, dest)
    if nejm:
        if hashlib.sha256(nejm.read_bytes()).hexdigest() != NEJM_SHA256:
            raise ValueError("Unexpected CTAN biblatex-nejm archive")
        with zipfile.ZipFile(nejm) as z:
            for name in ("nejm.bbx", "nejm.cbx"):
                (tmp / name).write_bytes(z.read("biblatex-nejm/" + name))


def package(tmp, target, nejm):
    instructions = (
        "Set manuscript.tex as the main file and use pdfLaTeX with BibTeX.\n"
        "Run pdflatex manuscript, bibtex manuscript, then pdflatex manuscript three times.\n"
        "No external trial files, Python, shell escape or network access are required.\n"
        "The tables and vector figures were generated from the private NLA_NN benchmark.\n"
        "The original biblatex-nejm distribution is preserved in vendor/ under its own license.\n"
        "Keep the full distribution with the unmodified style files. See https://ctan.org/pkg/biblatex-nejm\n"
        "This private draft requires author review of the declarations before submission.\n")
    files = {n: (tmp / n).read_bytes() for n in (*FILES, "nejm.bbx", "nejm.cbx")}
    files["vendor/biblatex-nejm.zip"] = nejm.read_bytes()
    files["README.txt"] = instructions.encode()
    with zipfile.ZipFile(target, "w") as bundle:
        for name, data in sorted(files.items()):
            entry = zipfile.ZipInfo(name, (2026,12,19,0,0,0))
            bundle.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)
    print(f"Packed editable article in {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", type=Path, nargs="?", help="Additionally audit the two original ZIP archives")
    parser.add_argument("--output", type=Path, default=HERE / "manuscript.pdf")
    parser.add_argument("--check", action="store_true", help="Check source and table inputs without TeX")
    parser.add_argument("--nejm-zip", type=Path, help="Original CTAN archive if the style is not installed")
    parser.add_argument("--package", type=Path, help="Assemble a portable LaTeX source ZIP")
    args = parser.parse_args()
    if args.package and (args.nejm_zip is None or args.check):
        parser.error("--package requires --nejm-zip and a full build")
    check_source()
    with tempfile.TemporaryDirectory(prefix="warm-start-review-") as td:
        tmp = Path(td)
        if args.exports:
            verify_exports(args.exports, tmp)
        if args.check:
            return
        prepare(tmp, args.nejm_zip)
        compile_article(tmp)
        shutil.copyfile(tmp / "manuscript.pdf", args.output)
        print(f"Built {args.output}")
        if args.package:
            package(tmp, args.package, args.nejm_zip)


if __name__ == "__main__":
    main()
