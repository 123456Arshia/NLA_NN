"""Build the private Colab entry point from the reviewed session tools."""
from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import textwrap
import zipfile

import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "notebooks/Sequence_Sessions.ipynb"
BUNDLE_SHA = "cc1ea1b642e4b8228d565e6b86f53baff4c2a14c628a3c3d4f5d2cbf1d9f76ae"
ADDON = ("scripts/recover_sequence.py", "scripts/session_store.py", "scripts/session_study.py",
         "scripts/session_analysis.py", "docs/session_protocol.md")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def addon():
    files = {name: (ROOT / name).read_bytes() for name in ADDON}
    for name, raw in files.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    hashes = {name: digest(data) for name, data in files.items()}
    files["SHA256.json"] = (json.dumps(hashes, indent=2, sort_keys=True) + "\n").encode()
    buf = io.BytesIO()
    # Fixed metadata and stored bytes make this independent of host and zlib version.
    with zipfile.ZipFile(buf, "w") as out:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            out.writestr(info, data)
    return buf.getvalue()


def build():
    tools = addon()
    book = nb.v4.new_notebook(metadata={
        "colab": {"name": TARGET.name, "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"},
    })

    def cell(key, source, *, code=False, form=False):
        source = textwrap.dedent(source).strip()
        make = nb.v4.new_code_cell if code else nb.v4.new_markdown_cell
        if code:
            compile(source, key, "exec")
        entry = make(source, id=key, metadata={"id": key})
        if form:
            entry.metadata.cellView = "form"
        book.cells.append(entry)

    cell("overview", """
        # Neural warm starts · Sequence sessions
        **Private Colab CPU study** · Paired comparisons across runtimes

        Can verified reuse beat the fastest successful competitor once setup and fallback count?
        Each block keeps every method, step and timing repeat for one operator, workload and seed
        on the same machine. Later sessions can continue with the first missing block.

        **Start on a CPU runtime.** Keep `nlann-study-v2.zip` in **My Drive → NLA_NN - Colab Research**.
        Leave `primary` and `status` selected, choose **Runtime → Run all**, then authorize Drive.
        Status imports verified original backups and reports progress without timing new solves.
        Keep this notebook and its outputs private.
    """)
    cell("choices", """
        ## 1 · Choose one task

        | Cohort | Scope |
        |---|---|
        | `primary` | Continue the first pass, including verified original blocks |
        | `replica` | Repeat the 144 comparisons on fresh CPU machines, separate from the primary pass |
        | `ablation` | Compare history lengths and skipping against cached LU in a separate pass |
        | `check` | Exercise all methods on small systems |

        **Resume** computes missing blocks. Set `MAX_BLOCKS` to 1 for one new block or 0 for all remaining
        blocks within the time budget. `HOURS` is a soft cutoff. A block in progress may finish later.
        **Analyze** rebuilds tables and figures from a completed pass. Primary analysis includes the
        replica automatically once it is complete.

        Run only one writer per cohort. Check `LEGACY_STOPPED` for a primary resume only after the
        original worker has stopped and its latest backups are on Drive. Use `TAKEOVER` only if the
        previous session left a lock and you have confirmed its writer has stopped. Clear the boxes
        after use. Choose **Run all** after changing the controls.
    """)
    cell("controls", """
        #@title Session controls
        COHORT = "primary" #@param ["primary", "replica", "ablation", "check"]
        ACTION = "status" #@param ["status", "resume", "analyze"]
        MAX_BLOCKS = 0 #@param {type:"integer"}
        HOURS = 8.0 #@param {type:"number"}
        LEGACY_STOPPED = False #@param {type:"boolean"}
        TAKEOVER = False #@param {type:"boolean"}
        print(COHORT, "·", ACTION)
    """, code=True, form=True)
    cell("setup-notes", """
        ## 2 · Verify the code

        The notebook mounts Drive, checks the original study ZIP and verifies each file before use.
        The scheduling and analysis tools are embedded below. Each invocation uses a new temporary
        directory on the VM. The frozen solver and matrix files stay unchanged.
    """)
    cell("verify", """
        #@title Mount Drive and verify both packages
        import base64, hashlib, io, json, math, os, subprocess, sys, tempfile, time, zipfile
        from pathlib import Path, PurePosixPath
        from google.colab import drive

        ROOT = None
        WORKSPACE = Path("/content/drive/MyDrive/NLA_NN - Colab Research")
        BUNDLE_HASH = "__BUNDLE__"
        TOOLS_HASH = "__TOOLS_HASH__"

        def verify_and_copy(payload, expected, root):
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError("Package digest mismatch. Use the original study ZIP and matching notebook.")
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                names = archive.namelist()
                manifest = json.loads(archive.read("SHA256.json"))
                if len(set(names)) != len(names) or set(names) != set(manifest) | {"SHA256.json"}:
                    raise ValueError("Unexpected or duplicate package members")
                for name, checksum in manifest.items():
                    path = PurePosixPath(name)
                    if path.is_absolute() or ".." in path.parts or str(path) != name or "\\\\" in name:
                        raise ValueError(f"Unsafe package path {name}")
                    data = archive.read(name)
                    if hashlib.sha256(data).hexdigest() != checksum:
                        raise ValueError(f"Checksum mismatch for {name}")
                    dest = root / path
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with dest.open("xb") as stream:
                        stream.write(data)
                print("Verified", len(manifest), "files · SHA-256", expected)

        def prepare():
            drive.mount("/content/drive")
            bundle = WORKSPACE / "nlann-study-v2.zip"
            for _ in range(6):
                if bundle.is_file():
                    break
                time.sleep(2)
            else:
                raise FileNotFoundError(f"Check your Drive account and the original package at {bundle}")
            root = Path(tempfile.mkdtemp(prefix="nlann-sessions-"))
            verify_and_copy(bundle.read_bytes(), BUNDLE_HASH, root)
            tools = base64.b64decode("__TOOLS__", validate=True)
            verify_and_copy(tools, TOOLS_HASH, root)
            print("Frozen solver revision", (root / "REVISION").read_text().strip())
            return root

        ROOT = prepare()
    """.replace("__BUNDLE__", BUNDLE_SHA).replace("__TOOLS_HASH__", digest(tools))
       .replace("__TOOLS__", base64.b64encode(tools).decode("ascii")), code=True, form=True)
    cell("execution-notes", """
        ## 3 · Run and check progress

        A completed block is saved to Drive with its settings and checksums. If Colab stops in the
        middle of a block, the next resume recomputes that block in full. Do not start another
        writer while this cell is active.
    """)
    cell("execute", """
        from IPython.display import Markdown, display

        def execute():
            if ROOT is None:
                raise RuntimeError("Run the package verification cell successfully first.")
            if type(MAX_BLOCKS) is not int or MAX_BLOCKS < 0 or not math.isfinite(HOURS) or HOURS <= 0:
                raise ValueError("Use a nonnegative integer for MAX_BLOCKS and positive hours.")
            if ACTION == "resume" and COHORT == "primary" and not LEGACY_STOPPED:
                raise ValueError("Confirm that the original worker stopped before resuming primary.")
            env = os.environ.copy()
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                         "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
                env[name] = "1"
            env["MPLBACKEND"] = "Agg"
            command = [sys.executable, "-u", "-m", "scripts.session_study",
                       "--workspace", str(WORKSPACE), "--cohort", COHORT, "--action", ACTION,
                       "--max-blocks", str(MAX_BLOCKS), "--hours", str(HOURS)]
            if TAKEOVER:
                command.append("--takeover")
            if LEGACY_STOPPED:
                command.append("--legacy-stopped")
            subprocess.run(command, cwd=ROOT, env=env, check=True)
            if ACTION == "analyze":
                review = WORKSPACE / "Sequence sessions" / COHORT / "analysis" / "review.md"
                display(Markdown(review.read_text(encoding="utf-8")))
                print("Tables and figures", review.parent)
            print("Allow Drive to sync before ending this runtime.")

        execute()
    """, code=True)
    cell("interpretation", """
        ## 4 · Preserve and interpret the evidence

        Leave Drive mounted. Confirm that new archives appear in **Sequence sessions** in Drive
        before disconnecting. A successful local read can precede cloud synchronization. On a fresh
        VM, run `status` first and check the completed count before resuming.

        The multi-session protocol was adopted after two initial ratios had been seen.
        Only the amended comparison can use these passes. The replication repeats the same
        inputs on separate machines. The check and ablation do not establish acceleration.
    """)
    nb.validate(book)
    return book


if __name__ == "__main__":
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    nb.write(build(), TARGET)
    print(digest(TARGET.read_bytes()), TARGET)
