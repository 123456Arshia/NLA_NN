# Neural warm starts · verified CPU results

The December 2026 benchmark evaluated [one checkpoint](../models/rgs/best.pt) from the October 2025 project at four and twelve recurrent steps. **Twelve steps increased acceptance and cost. Neither setting beat the matched Jacobi warm start on total time.**

| CPU run | Steps | Accepted | Faster | Median time / Jacobi | Inference alone > Jacobi total |
|---|---:|---:|---:|---:|---:|
| Pilot | 4 | 1/33 | 0/30 | 4.71× | 30/30 |
| Pilot | 12 | 5/33 | 0/30 | 12.27× | 30/30 |
| Colab | 4 | 1/33 | 0/30 | 4.91× | 28/30 |
| Colab | 12 | 5/33 | 0/30 | 11.26× | 30/30 |

Each CPU run used the same 11 matrices, three manufactured right-hand sides (RHS) per matrix, two horizons, four methods and five timing repeats, giving **1,320 trials on 33 systems**. The guard accepted a neural proposal when its initial relative residual was at most 85% of Jacobi’s. Rejections still paid for inference.

CG or GMRES (restart 50) had a 1,500-iteration budget. Success required exit code zero and a final relative residual at most 10⁻⁸. Both compared methods failed on all three Rajat/rajat04 inputs. For the 30 joint successes we divided each system’s median guarded time by its median Jacobi time, then took the median of those ratios. Each decision counts once across five repeats.

## How much time remains for the solver?

Graph construction and inference run sequentially. Add these times **within each repeat**, take the median of the five sums, then divide by the median total Jacobi time for the same system. This gives a lower bound on the guarded time ratio because every repeat also pays for the guard, solve and verification.

| CPU run | Steps | Minimum ratio | Median ratio | Prediction alone exceeded total Jacobi time |
|---|---:|---:|---:|---:|
| Pilot | 4 | 1.447× | 3.56× | 30/30 |
| Pilot | 12 | 4.728× | 11.14× | 30/30 |
| Colab | 4 | 0.833× | 3.85× | 28/30 |
| Colab | 12 | 3.677× | 10.28× | 30/30 |

Only two inputs left any time for the remaining work. On Colab at four steps, saddle-point RHS 1 used 99.0% of the baseline and fell back to Jacobi. RHS 2 used 83.3%, leaving 16.7% of the baseline for all remaining work at parity. That proposal saved one of 60 iterations. The median prediction cost was 92.10 ms and median total time rose from 110.55 to 167.88 ms. These are descriptive bounds for this implementation with graph construction charged on every input.

## Which iteration gains came from the network?

The two CPU runs agreed on every guard decision and iteration comparison. The zero-start and warm-start baselines used the same Jacobi preconditioner.

| Steps | Fewer than preconditioned zero | Of those, Jacobi fallbacks | Fewer than Jacobi start | More than Jacobi start | Net iterations vs Jacobi |
|---|---:|---:|---:|---:|---:|
| 4 | 19/30 | 19/19 | 1/30 | 0/30 | -1 |
| 12 | 18/30 | 17/18 | 2/30 | 3/30 | +74 |

At four steps, every gain against the preconditioned zero start came from a fallback. The sole gain against the matched warm start came on saddle-point RHS 2, where the accepted proposal changed 60 iterations to 59.

## Numerical effect of a smaller initial residual

The Colab diagnostic forced four starts on six original inputs at three horizons and three GMRES restart lengths (**216 solves**). The table isolates all three Bai/cdde2 inputs at twelve steps and restart 50. The norm ratio divides the raw neural residual norm by Jacobi’s. RHS indices start at zero.

| RHS | Norm ratio | Guard | Jacobi | Raw | Control | Raw − Jacobi | Raw − control |
|---:|---:|---|---:|---:|---:|---:|---:|
| 0 | 0.853 | Fallback | 152 | 199 | 152 | +47 | +47 |
| 1 | 0.832 | Accept | 140 | 200 | 139 | +60 | +61 |
| 2 | 0.845 | Accept | 170 | 195 | 163 | +25 | +32 |

The last five columns count GMRES iterations. The control uses the known solution to retain Jacobi’s residual direction while matching the raw proposal’s norm. It is diagnostic only. On the two accepted inputs, smaller initial residuals still required extra iterations. The rejected proposal was measured separately in this diagnostic.

## Audit trail

[Four-step pilot](../reports/cv_benchmark_h4/timings.csv) · [Twelve-step pilot](../reports/cv_benchmark/timings.csv) · [Colab replication](../reports/colab/replicate/trials.csv) · [Forced starts](../reports/colab/explain/trials.csv) · [Guard and timer](../eval/benchmark_timing.py)

Checkpoint SHA-256 `3703f0b4dbfac78bcdb37c177bb75f5799d5ee75676ce9d1c5f7e73f8a55c1dc`

Run `python scripts/verify_results.py --check` from the repository root to verify this page directly from the rows. The [audit](../scripts/verify_results.py) uses the Python standard library and runs no solves. These comparisons describe one checkpoint and the measured CPU workloads.
