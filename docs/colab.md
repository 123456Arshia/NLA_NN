# Private Colab study guide

For paired CPU measurements across multiple VMs, follow [Sequence sessions](sessions.md).
The original notebook below covers the pilot and uninterrupted sequence profiles.

Use **Neural_Warm_Starts_Study.ipynb** and **nlann-study-v2.zip** in the same **NLA_NN - Colab Research** folder at the top of My Drive. The historical Neural_Warm_Starts.ipynb and nlann-colab.zip pair stays intact for comparison. The study notebook verifies the package before extraction, then runs the study on the VM. Keep saved outputs and weights restricted. No repository credentials are needed.

## Sequence study

Read [the prospective protocol](protocol.md) before starting. Use one CPU runtime at a time per timed run. Keep the original package and all run folders. A fresh VM must start a separate timing run.

| Profile | Scope | Timed rows |
|---|---|---:|
| sequence_check | Small SPD and nonsymmetric operators, all eleven methods | 352 |
| sequence_dev | Two generated operators and Bai/cdde2, development seed 41 | 2,640 |
| sequence_test | 12 held-out operators, 4 workloads, 3 seeds, 32 steps, 11 methods and 3 repeats | 152,064 |
| ablation | Same systems, eight history configurations and cached LU | 124,416 |
| analyze | Read completed sequence export and optional independent replica | 0 |

Run the first two profiles before using sequence_test. Keep the eight-vector, eight-miss, eight-solve policy fixed. The first held-out run and fresh-VM replication should use distinct labels and the identical ZIP. Use analyze to rebuild the analysis from completed runs. Diagnostic and development results cannot pass the acceleration gate. No GPU is needed for these CPU comparisons.

The [source inventory](matrix_sources.json) pins the Matrix Market payloads by SHA-256, including all six new public operators. Archive headers are unchanged. The original 11 plus 5 further Bai operators and 12 evaluation operators make 28. Small verification and development grids do not count as additional evaluation operators. Dates for archived project work and follow-up evaluation are separate.

## Packaging and audit

In a clean checkout, run `python scripts/build_colab_bundle.py --fetch`. If rebuilding at a different revision, digest or compression version, update the notebook's expected hash after checking the printed digest against your own archive. Preserve the original bundle to replicate a run. The package embeds REVISION, the input file hashes, the original model, both archived timing exports and 15 matrix archives. The required dependencies are in requirements.txt. Run-specific settings include exact package and hardware information. From the package root these are equivalent commands for a small verification run.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest discover -s tests
python -m eval.sequence_study --profile sequence_check --output runs
python -m eval.sequence_analysis runs/study01/sequence_check-*
```

In each sequence run, settings.json freezes inputs, matrices.json identifies the realized matrices and trials.csv records paired trials. Only complete.json authorizes analysis. A solver exception leaves explicit failed rows for the affected solves. Process RSS is cumulative. CUDA allocator peaks are device-specific. Prefix ratios include setup and use the same eligible baselines throughout each stream. Retain partial and unsuccessful runs for audit. Keep large archives and exports in restricted Drive storage.

## Pilot extension

1. Run all with `check` and `cpu` on the default CPU runtime. Approve Drive mounting when Colab asks. This reads the pilot, validates the archive, verifies the two-dimensional example and times one repeat on three synthetic systems. Disregard the timing estimates in this check.
2. Select `replicate` on CPU to compare with the original acceptance and convergence counts. Expect hardware-dependent timings. Select `explain` to force the proposals the archived guard hid.
3. Select `directions` for the expanded GMRES experiment. An accelerator speeds only the model portion if it helps at all. Run `timing` on CPU first, then on a GPU runtime with `cuda` if available within the cumulative four-hour budget. Record host differences. Choose a fresh run label for an independent repeat. After changing runtime, run all cells again.
4. Disconnect the accelerator when done. The notebook never changes the runtime or purchases compute. Colab resource availability can change. See the [Colab FAQ](https://research.google.com/colaboratory/faq.html).

## Reading a run

The profiles, controls and question are described in the [report](technical_report.md). A profile runs only when selected. Each directory holds settings, matrix provenance, checksummed per-block JSON, trial rows, summary CSVs and a completion manifest. All reported times are milliseconds. For timing, each block covers one operator, solution class and horizon. Methods rotate within an RHS. The CPU SciPy solver is the same for both devices. CUDA graph transfer is included in graph time. The existing model rebuilds the sparse operator for each matvec, and inference time includes these copies and the final return to CPU. No caching or batching is assumed. CUDA reduction order may affect marginal decisions.

**Timing.** The group marked ALL pools systems only within one horizon, solution class and device. Paired times use medians within systems and joint convergence across all repeats. Accepted counts include a system if any repeat accepted. Mixed decisions are counted separately. Check convergence losses and gains separately. The archive has no mixed decisions. The unpreconditioned and preconditioned zero starts remain in the trial log. Do not use the 12-row check for performance claims.

**Diagnostics.** The four starts are Jacobi, forced neural, Jacobi-direction oracle matched to the neural initial norm, and a scalar line search along the Jacobi start. The last is named `jacobi_minres` for minimum residual along a single direction. All four use GMRES. The oracle uses the known solution and is excluded from timing. Use the same raw proposal across restarts. The original RHS counts and seeds are retained in `explain`. In the extension a second seeded generator selects 48 of 961 Gaussian entries to keep for the sparse manufactured solution. Equal-order matrices share draws and masks.

**Primary contrast.** On Bai/cdde2 with 12 steps, restart 50 and 12 fresh Gaussian solutions, examine raw minus oracle iterations and show all paired values with each arm's failures. Positive differences mean the neural direction required more work at matched magnitude. At a constant diagonal this also matches relative preconditioned norms. This is a directional diagnostic, not proof of a spectral cause. Inspect the five other matrices, distribution shift and restart interactions separately. Small paired samples, repeated solutions across matrices and the related Bai sequence limit generalization. Keep evaluation matrices separate from any subsequent training or guard selection. Evaluate any selected policy on new operator families before a general claim.

**Guard replay.** In the two diagnostic profiles every candidate is solved once per restart. The policy table selects the observed raw solve or the observed Jacobi solve at each threshold. Guard outcomes are exact within those trials. The rows reuse the same observations. They cannot estimate new wall times. Deltas are left minus reference, conditional on both solves converging. Negative is better. Counts of missed benefits and avoided harm refer to iteration changes. Convergence changes have separate fields. The unguarded policy has an empty threshold. Never pool rows over thresholds or restarts as extra samples.

**Resuming.** Each finished block is checked before reuse. Rerun with the same label and settings. An interrupted block runs again. For diagnostics, software or hardware changes start a new folder. Timings also require the same VM boot. To recover a damaged block, move only that block out of its run folder before retrying. Avoid two simultaneous jobs with the same label. The notebook reads only completed, checksum-verified exports. Figures are derived after completion.

## Provenance

Archive base [d938442](https://github.com/123456Arshia/NLA_NN/tree/d93844255e70c5abefb087bf58e49874581f365e) on 17 December 2026. The original checkpoint is identical to that in both pilot metadata files. The bundle includes the original project source, training recipe, checkpoint and two timing archives, plus the Colab study modules, tests, editable report, figures and matrix archives. Source revisions for the original timing runs are unknown. The local bundle is a private working copy. No Git history, tokens, personal paths or environment directories are needed.

Original matrix archives are unmodified, with Matrix Market headers intact. [SuiteSparse Matrix Collection](https://sparse.tamu.edu/about#license), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite T. A. Davis and Y. Hu (2011), [The University of Florida Sparse Matrix Collection](https://doi.org/10.1145/2049662.2049663), and S. P. Kolodziej et al. (2019), [The SuiteSparse Matrix Collection Website Interface](https://doi.org/10.21105/joss.01244). See the individual records for credits.

- [HB/bcsstk03](https://sparse.tamu.edu/HB/bcsstk03), [HB/1138_bus](https://sparse.tamu.edu/HB/1138_bus), [Rajat/rajat04](https://sparse.tamu.edu/Rajat/rajat04)
- Bai [cdde1](https://sparse.tamu.edu/Bai/cdde1), [cdde2](https://sparse.tamu.edu/Bai/cdde2), [cdde3](https://sparse.tamu.edu/Bai/cdde3), [cdde4](https://sparse.tamu.edu/Bai/cdde4), [cdde5](https://sparse.tamu.edu/Bai/cdde5), [cdde6](https://sparse.tamu.edu/Bai/cdde6)
