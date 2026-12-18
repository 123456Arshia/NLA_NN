# Evidence register

[Recompute the headline results](../REPRODUCING.md) · [Inspect the paired systems](verified_results.md) · [Read the report](../paper/manuscript.pdf)

The original two archives in reports/cv_benchmark and reports/cv_benchmark_h4 predate this study. The current checkout includes the complete CPU replication and original diagnostic tables in reports/colab. It also includes a [compact extract](../reports/direction_pairs/README.md) with all 1,296 matched comparisons in the expanded diagnostic. Their compressed checkpoints, the study packages and larger raw datasets remain on private Drive. Execution ZIPs are under **Execution and evidence** and the input packages sit alongside the notebooks. Verify each ZIP against [the SHA-256 manifest](evidence.sha256) before extraction. The complete.json files identify the inputs to the table builders. Only complete, verified experiments contribute to the paper. Partial checkpoints support recovery only.

## Completed CPU measurements

| Profile | Rows | Evidence and scope |
|---|---:|---|
| replicate | 1,320 | The two horizons again accepted 1/33 and 5/33. Median cost was 4.91× and 11.26× Jacobi on 30 paired systems. |
| explain | 216 | At restart 50 on the three original Bai/cdde2 loads, twelve-step raw proposals needed 47, 61 and 32 extra iterations over the equal-norm oracle. |
| directions | 5,184 | All twelve fresh Gaussian Bai/cdde2 solves needed more GMRES iterations from the raw prediction than the norm-matched control at horizon 12. The median gap was 51 at restart 50 and 1 at restart 100. |
| sequence_check | 352 | Code verification on two small grids. |
| sequence_dev | 2,640 | Three operators, seed 41, one timing replicate and 20 right-hand sides per sequence. |

The development comparison is descriptive. On smooth inputs the adaptive candidate used 24 verified projections in 60 solves. The median runtime ratio to the fastest competing baseline was 1.386. The ratio was 1.119 on the favorable rank-four control with 48 projections, 2.370 on reset sequences with six projections, and 1.434 on independent inputs with none. Cached LU won among controls for each smooth sequence. The three smooth ratios ranged from 0.724 to 2.648. This small run motivated no parameter change and is excluded from the held-out comparison.

## Reproduction

The v1 Colab package preserved the pilot extension before the sequence study. Its in-package code_base refers to the archival Git base. The bundle digest identifies the actual code that ran. For the sequence package use Git revision `280dcf33a07e842d8414748a347b141d96a60ee2`, the [protocol](protocol.md) frozen in `35d759c`, and the exact ZIP digest. Compact records here do not include intermediate checkpoint blocks. Those can be recovered from the ZIP files.

```sh
python -m eval.audit_pilot
python -m eval.colab_study --verify-only reports/colab/replicate
python -m eval.colab_study --verify-only reports/colab/explain
python paper/build.py --development --replicate reports/colab/replicate --explain reports/colab/explain
```

The commands above reproduce the pilot and development sections. Use `python paper/review.py "/path/to/Execution and evidence"` with the completed ZIP files to include all measured extensions, including the direction study.

For a sequence or ablation ZIP, extract it to its own directory and run `python -m eval.sequence_analysis DIR`. To evaluate the independent replication, add `--replica FRESH_DIR` to that same command. A complete result on one VM is insufficient for the planned acceleration claim. See [the guide](colab.md) for notebook controls.

## Outstanding evidence

The extension is paused. The held-out test, independent replication, expanded timing profiles and ablation require complete, inspected exports before inclusion. See the [amended design](session_protocol.md) and [resumption guide](sessions.md) for the distinction between original and multi-session evidence. The adaptive method has no demonstrated held-out speedup. The manuscript remains a private draft for review.
