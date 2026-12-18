# Continue the sequence study across Colab sessions

Use [Sequence_Sessions.ipynb](../notebooks/Sequence_Sessions.ipynb) on a **CPU runtime**.
Each block covers one operator, workload and seed. All methods, steps and timing repeats
in that block run together on one VM. A new VM can continue at the next block.

The [amendment](session_protocol.md) preserves the [original experiment](protocol.md)
and adds a separate comparison. Three smooth HB/bcsstk14 blocks were complete when
the amendment was adopted. Two adaptive versus LU ratios had already been inspected.
Report the first pass and the fresh replication separately.

## Start with status

1. Keep the original `nlann-study-v2.zip` in **My Drive → NLA_NN - Colab Research**.
   Use the exact archive in the [checksum register](evidence.sha256). The notebook
   verifies the archive and its contents, then adds the session tools on the VM.
2. Preserve the original run and all cumulative backups. Primary imports look in
   `Execution and evidence/nlann-snapshot-study01-*.zip` below the study folder.
   Each snapshot contains the original `settings.json` and complete `blocks/*.json`.
   The first import needs all three original blocks. Identical overlaps are safe.
3. Leave `COHORT=primary` and `ACTION=status` selected. Choose **Runtime → Run all**
   and authorize Drive. Check the verified count and next block. Status imports
   verified backups and updates progress without timing solves. For a small test
   independent of the backups, select `check` and `resume`.

| Cohort | Blocks | Timed rows | Purpose |
|---|---:|---:|---|
| `check` | 8 | 352 | Exercise all methods on two small grids |
| `primary` | 144 | 152,064 | Continue the original paired measurements |
| `replica` | 144 | 152,064 | Repeat the same inputs on fresh VMs |
| `ablation` | 144 | 124,416 | Compare eight history policies with cached LU |

## Resume or pause

**Run one writer per cohort**, including status and analysis. Drive locks cannot
coordinate disconnected machines. For primary, stop the original worker, preserve its
final snapshot and check `LEGACY_STOPPED` on each resume. This box confirms the stop.
It cannot stop another worker.

Select `resume` and run all cells. Set `MAX_BLOCKS=1` for one new block, or `0` for
all remaining blocks within the budget. The default `HOURS=8.0` is a soft limit.
The runner checks time between blocks. Allow the current block to finish and the
cell to return for a clean pause. A forced stop can cost the unfinished block.

Keep Drive mounted until the latest ZIP, `commit.json` and `progress.json` appear
in Drive under `Sequence sessions/<cohort>`. A successful read on the VM can
precede cloud synchronization. On the next CPU runtime, run `status` and compare
the count before resuming. The runner rechecks committed bytes and repeats an
interrupted block in full. Keep failures in the record.

- **Writer present** — Confirm the previous process has stopped. If its lock remains,
  run `status` once with `TAKEOVER` checked, then clear it. Preserve the interruption logs.
- **Missing or conflicting evidence** — Wait for sync, check the account and restore
  exact files from the original backups. Preserve both conflicting copies for inspection.
  Never edit a marker, skip a gap or choose a run by performance.
- **VM assigned to the other pass** — Connect to a fresh CPU VM. Primary and replica
  require disjoint boot identities. Renaming the notebook or restarting Python cannot
  release an assignment. Keep the numerical software and CPU class matched across passes.

## Reproduce and review

The notebook uses one numerical thread. To reproduce a status invocation directly
after the package verification cell, use its `ROOT` and `WORKSPACE` variables.

```python
env = os.environ.copy()
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    env[key] = "1"
subprocess.run([sys.executable, "-u", "-m", "scripts.session_study",
                "--workspace", str(WORKSPACE), "--cohort", "primary",
                "--action", "status", "--max-blocks", "0", "--hours", "8.0"],
               cwd=ROOT, env=env, check=True)
```

The [runner](../scripts/session_study.py) maps the confirmation boxes to
`--legacy-stopped` and `--takeover`. To regenerate the notebook from a reviewed
checkout with `nbformat` installed, run `python scripts/build_session_notebook.py`.

Choose `analyze` on a complete cohort. Primary analysis also checks the replica
when its commits exist, so wait until both writers have stopped. Repeat primary
analysis once the replica is complete. Open `analysis/review.md` and inspect
`results.json`, `methods.csv`, `runtimes.csv` and `sensitivity.csv`. If
`publication_pending` is true, rerun analysis before using any tables. Only
`amended_criteria_met` in the combined review evaluates the amended decision.
Split runs cannot establish an uninterrupted result under the original protocol.
