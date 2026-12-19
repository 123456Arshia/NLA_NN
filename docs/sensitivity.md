# How much does the choice of matrix affect the result?

Removing any one of the ten matrices with joint successes left the median runtime ratio above one in all four comparisons. The size of the difference varied most on Colab at twelve steps.

| CPU run | Recurrent steps | All 30 systems | Range after dropping one matrix (27 systems) | Without all four shifts (18 systems) |
|---|---:|---:|---:|---:|
| Pilot | 4 | 4.71 | 4.66–4.75 | 4.63 |
| Pilot | 12 | 12.27 | 12.22–12.41 | 11.58 |
| Colab | 4 | 4.91 | 4.44–5.47 | 4.07 |
| Colab | 12 | 11.26 | 10.20–13.53 | 9.86 |

For each matrix and right-hand side (RHS), divide the median total time of the guarded neural method by the median total time with a Jacobi start. Each median uses five timed repeats. A ratio of 2 means the guarded method took twice as long. Every jointly solved system contributes one ratio, including fallbacks. The table summarises those ratios separately for each run and step count.

## Matrix breakdown

Each cell gives **median for this matrix / median after omitting this matrix**. The first value uses its three right-hand sides. The second gives equal weight to each of the 27 systems remaining after removing all three inputs. The checkpoint stays fixed.

| Matrix | Pilot, 4 | Pilot, 12 | Colab, 4 | Colab, 12 |
|---|---:|---:|---:|---:|
| `Bai/cdde2` | 3.51 / 4.75 | 8.68 / 12.41 | 3.33 / 5.47 | 7.37 / 13.53 |
| `HB/1138_bus` | 4.75 / 4.66 | 12.41 / 12.26 | 4.09 / 5.47 | 10.17 / 13.53 |
| `HB/bcsstk03` | 4.66 / 4.72 | 12.29 / 12.22 | 5.68 / 4.44 | 14.16 / 10.20 |
| `Rajat/rajat04` | — | — | — | — |
| `advection_diffusion` | 4.03 / 4.75 | 9.87 / 12.41 | 3.84 / 5.47 | 8.71 / 13.53 |
| `anisotropic_poisson` | 16.02 / 4.66 | 46.93 / 12.22 | 21.60 / 4.44 | 62.46 / 10.20 |
| `saddle_point` | 2.55 / 4.75 | 6.17 / 12.41 | 2.19 / 5.47 | 5.00 / 13.53 |
| `shifted_laplacian_kappa_10` | 24.43 / 4.66 | 67.44 / 12.22 | 27.68 / 4.44 | 78.68 / 10.20 |
| `shifted_laplacian_kappa_100` | 10.33 / 4.66 | 31.40 / 12.22 | 12.39 / 4.44 | 33.09 / 10.20 |
| `shifted_laplacian_kappa_1000` | 4.86 / 4.71 | 12.50 / 12.26 | 5.60 / 4.44 | 13.71 / 10.20 |
| `shifted_laplacian_kappa_10000` | 3.66 / 4.75 | 9.46 / 12.41 | 4.28 / 5.47 | 8.91 / 13.53 |

Both methods reached the iteration limit on all three `Rajat/rajat04` inputs. Their measured times describe unsuccessful attempts. The [system table](paired_results.csv) retains those rows with blank ratios. Each comparison therefore covers 30 of 33 systems.

The [conditioning sweep](../eval/experiment_cases.py) shifts a single weighted path Laplacian four ways. Removing those four matrices together tests how much this related group influences the median. It leaves six solved matrices. The ranges describe sensitivity to the composition of this benchmark. Both CPU runs evaluate the same inputs and checkpoint, so the ranges cannot establish performance on unseen matrices.

## Reproduce the analysis

Run `python3 -I -B -S scripts/sensitivity.py --check` from the repository root. Omit `--check` to regenerate this page and the CSV. The [script](../scripts/sensitivity.py) uses the [archived trial audit](../scripts/verify_results.py) and checks the two runs for matching initial and proposed relative residuals within a relative tolerance of 10⁻¹⁰.

In the CSV, `accepted` records the guard decision. The time columns are medians in milliseconds. For `prediction_ms`, graph construction and inference times are added within each repeat before taking the median. Dividing by the Jacobi total gives a lower bound on the guarded runtime ratio. See [timing and guard results](verified_results.md) for the raw records and benchmark protocol.
