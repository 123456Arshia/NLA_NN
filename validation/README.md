# CPU replay on Apple silicon

This follow-up checked whether the documented commands reproduced the study on another CPU. It used the same weights and manufactured systems. Its results are reported separately from the two runs in the [technical report](../report/report.pdf).

## Agreement and differences

| Comparison with Colab | Rows | Changed iteration count | Changed convergence outcome |
|:--|--:|--:|--:|
| [Timing experiment](replicate/trials.csv) | 1,320 | 80 | 0 |
| [Original diagnostic](explain/trials.csv) | 216 | 0 | 0 |
| [Expanded diagnostic](directions/trials.csv) | 5,184 | 100 | 13 |

**Timing.** The guard made the same decisions on both computers. The 80 changed counts were all on HB/bcsstk03 and include repeated measurements. On the 30 joint successes the neural method was faster on zero systems at either horizon. Median paired runtime ratios were 3.99 at four recurrent steps and 9.79 at twelve. Compare the [replay summaries](replicate/timing_summary.csv) with the [Colab summaries](../reports/colab/replicate/timing_summary.csv). Absolute times and ratios vary with the computing environment.

**Matched controls.** On the twelve Gaussian Bai/cdde2 inputs at twelve recurrent steps, the median raw-minus-control differences were 52.5, 51 and 1 iteration for GMRES restart lengths 20, 50 and 100. These reproduce the archived medians.

**Failure sensitivity.** All [13 changed outcomes](convergence_changes.csv) occurred on Bai/cdde3 at restart 20. Seven failed in the Colab run and converged in the replay. Six changed in the other direction. For example, when RHS 8 was Gaussian and the horizon was eight, the matched control reached a relative residual of 1.83 × 10⁻⁸ after 1,500 iterations on Colab and 9.98 × 10⁻⁹ after 1,491 iterations in the replay. The tolerance was 10⁻⁸. The total number of successful solves changed from 3,998 to 3,999. This net change of one obscures the two-way differences. Several rows share a right-hand side. They are dependent observations.

The data identify a sensitivity to the execution environment. Multiple factors changed together, including the hardware and numerical libraries. These observations cannot attribute an individual difference to a particular library or processor.

## Verify the comparison

With the [benchmark environment](../README.md#quick-start) installed, run this command from the repository root.

```bash
python -B validation/compare.py --check
```

The [comparison script](compare.py) validates both archives and pairs trials by matrix, right-hand side type and index, horizon, restart, starting method and repeat where applicable. Omit `--check` to regenerate the differences CSV. The script checks these recorded runs. Timings on other computers are free to differ.

## Execution record

The three profiles ran on macOS arm64 in double precision with one numerical thread. Python 3.11.5, NumPy 1.26.4, SciPy 1.17.1 and PyTorch 2.11.0 were used. Each profile used the [runner](../rerun.py) with locally cached, verified Matrix Market files. The [timing](replicate/settings.json), [initial diagnostic](explain/settings.json) and [expanded diagnostic](directions/settings.json) records preserve the actual environment, input definitions and seeds.

These measurements were taken during preparation of the repository, with uncommitted changes on top of commit `d938442`. The saved `code_revision` identifies that base. The `bundle_sha256` field identifies the measurement sources and input manifest by content. The value can be reconstructed from commit `46251ba` by substituting the `d938442` versions of `eval/ablate.py`, `eval/compare_inference.py` and `eval/eval_rgs.py` when computing the [runner digest](../rerun.py). Those optional evaluation utilities were subsequently updated. The benchmark solver, weights, timing and diagnostic routines were unchanged. The CSV files, settings and completion manifests here are the original exports. No timings were pooled across runs.
