# Recover an interrupted sequence study

For the amended Colab study use [Sequence sessions](sessions.md) to resume verified blocks.
The recovery procedure below remains descriptive and separate from the fresh replication.

Prefer an uninterrupted CPU run and an independent repeat on a fresh Colab VM. If the original VM still exists, rerun the ordinary profile with the same label, device and bundle. The original runner rechecks its checkpoints before continuing. On a new VM it creates a different run.

Use [the recovery tool](../scripts/recover_sequence.py) when an interruption makes a single-VM run impractical. This is a descriptive follow-up outside the [frozen decision rule](protocol.md). A result assembled across VMs cannot support an acceleration claim or serve as an independent reproduction. Keep each independent experiment in its own recovery directory.

## Preserve the source

Save the original run folder, including `settings.json` and `blocks/*.json`, to private Drive. An ordinary ZIP containing one such folder also works. Keep the raw evidence unchanged. A block is one matrix, workload and seed, with **every** method, repetition and step. A complete `sequence_test` block has 1,056 rows. The study has 144 such blocks, or 152,064 timed rows. Temporary files and a partially written trial CSV provide no usable block. If a VM disappears before its files are copied to persistent storage, local-only measurements are lost.

For a run on ephemeral Colab storage, create a snapshot while the runtime is still available. Set `run` to the exact directory printed after `Workspace` by the original worker and `folder` to an existing private Drive folder. This cell copies only committed checkpoint files. If a new block finishes during the copy, a later snapshot can include it.

```python
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib

run = Path("/content/replace-with-the-printed-run-directory")
folder = Path("/content/drive/MyDrive/NLA_NN - Colab Research")
snapshot = folder / f"snapshot-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.zip"
with ZipFile(snapshot, "x", compression=ZIP_DEFLATED) as archive:
    archive.write(run / "settings.json", "settings.json")
    for path in sorted((run / "blocks").glob("*.json")):
        archive.write(path, f"blocks/{path.name}")
print(snapshot.name, hashlib.sha256(snapshot.read_bytes()).hexdigest())
```

Record the ZIP digest separately. Checkpoint hashes detect accidental damage. The original format does not cryptographically bind a block to a VM. Its runtime identity comes from the accompanying settings, so never move individual blocks between source directories.

## Validate on Colab

Run the bundle verification and dependency cells of the private study notebook on a CPU runtime. They define `ROOT`, `HOME`, `EXPECTED` and `ENV`. The original sealed ZIP predates this standalone tool. Keep a reviewed copy of `scripts/recover_sequence.py` in the private study folder alongside the ZIP. Copy only that script into the temporary study tree. Keep the frozen modules, checkpoint, revision and matrix cache intact.

```python
import shutil, subprocess, sys
(ROOT / "scripts").mkdir(exist_ok=True)
tool = ROOT / "scripts" / "recover_sequence.py"
shutil.copyfile(HOME / "recover_sequence.py", tool)
out = HOME / "recovery" / "primary"
cmd = [sys.executable, "-u", str(tool), "--output", str(out)]

def recover(*args):
    subprocess.run([*cmd, *map(str, args)], cwd=ROOT, env=ENV, check=True)

recover(HOME / "snapshot-REPLACE.zip")
```

Replace the last argument with the actual snapshot path. Multiple paths can be supplied together. Inspection runs no benchmark. It checks the plan, code and protocol digests, original checkpoint identifier, CPU settings, matrix metadata, checkpoint hash, trial grid, order, rotation, residual requirements and charges for setup. It reconstructs matrix hashes from the pinned offline inputs. The original partially completed checkpoints record operator names and dimensions, so those reconstructed hashes document the recovery inputs.

The tool copies validated evidence to `segments/<settings SHA-256>/`, writes `recovery.json` and lists every missing block. It accepts byte-identical copies from repeated snapshots of the same run. Conflicts stop processing. Investigate any corruption and restore a trusted original snapshot in a fresh directory. Never choose a duplicate on the basis of its timing. Use only one writer per output directory.

## Finish missing blocks

Only after the original worker has stopped, use the verified bundle digest to opt into computation. The tool requires the same source, protocol, checkpoint, revision, bundle and study design. It records the replacement CPU, runtime ID and package versions in a separate segment.

```python
recover("--resume", EXPECTED, "--max-blocks", 4)
recover()  # Revalidate saved evidence and list remaining work.
```

Omit `--max-blocks` to finish all remaining work. After a disconnect, repeat the notebook setup and script-copy steps, then call `recover()` with the same output directory before resuming. Each resumed case gets independent untimed warm-ups with seed 9001 for every method. The frozen collector uses the original global offset, including any gaps. Interrupted blocks restart in full. Complete blocks containing solver failures or resource errors are retained. No timing, history or solution is spliced across machines.

The equivalent shell commands from the verified study root are

```sh
python scripts/recover_sequence.py --output "$RECOVERY" "$SNAPSHOT"
python scripts/recover_sequence.py --output "$RECOVERY" --resume "$BUNDLE_SHA256" --max-blocks 4
python scripts/recover_sequence.py --output "$RECOVERY"
```

## Interpret the output

The manifest maps each block to its offset, matrix, workload, seed, runtime, settings hash, file and row hashes, completion time and status counts. It always records `claim_permitted: false`. Keep it and all segments together.

Only after every block passes validation does the tool write `descriptive_pairs.csv` and `descriptive_summary.csv`. For each block, it compares the median whole-sequence time of the candidate to the fastest median among baselines that converged at every step and repeat. A failed candidate or unavailable baseline leaves the ratio blank. The summary gives paired counts, median and quartiles by workload, candidate and runtime. Rows marked `all` summarize within-block ratios only. They do not average absolute times across VMs. Machine differences can coincide with case difficulty, so report the runtime breakdown and exclusions alongside these summaries.

There is no combined `trials.csv` or `complete.json`, significance test, confidence interval or claim gate. Keep the recovered evidence separate from ordinary single-VM exports and the paper's confirmatory analysis.
