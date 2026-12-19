# Neural warm starts for sparse linear systems

**Can a learned initial guess reduce the time to a verified solution?** On 33 sparse systems, increasing inference from four to twelve recurrent steps raised acceptance from 1 to 5 predictions. Neither setting beat a Jacobi warm start on any of the 30 systems both methods solved. A second CPU run reproduced that result.

**Interim report · Study incomplete.** The original CPU benchmark, replication and residual diagnostics are complete. Expanded timing and the independent evaluation of solution reuse are unfinished.

[Read the paper](paper/manuscript.pdf) · [Check the results](docs/verified_results.md) · [Explore individual solves](reports/benchmark.html) · [Reproduce the study](REPRODUCING.md)

![Paired runtime ratios on two CPU runs at four and twelve steps. All 30 jointly solved systems in each comparison took longer with the guarded neural start.](docs/figures/cpu-time.svg)

| Recurrent steps | Accepted in each run | Faster in each run | Archived CPU time / Jacobi | Colab CPU time / Jacobi |
|---:|---:|---:|---:|---:|
| 4 | 1/33 | 0/30 | 4.71× | 4.91× |
| 12 | 5/33 | 0/30 | 12.27× | 11.26× |

The [Matplotlib figure](scripts/benchmark_plots.py) shows all three right-hand sides for each matrix. Circles and diamonds distinguish four and twelve steps. [Download the vector PDF](paper/figures/cpu-time.pdf).

Each reported median summarizes the ratios across paired systems after taking the median of five timings per method and system. Both methods exhausted the iteration budget on all three inputs for [Rajat/rajat04](https://sparse.tamu.edu/Rajat/rajat04). The two runs use the same systems and the same [frozen network](docs/model.md). The conclusions apply to those CPU implementations and workloads.

## What explains the result?

**Inference can cost more than the solve.** On the original CPU, inference alone took longer than the complete Jacobi baseline on all 30 paired systems at both settings. In Colab, this held on 28 of 30 pairs at four steps and all 30 at twelve. Even in the most favorable Colab case, constructing the graph and running the network consumed [83.3% of the baseline time](docs/verified_results.md#how-much-time-remains-for-the-solver). The solver then took 59 iterations instead of 60.

![Graph construction and inference times divided by the complete Jacobi time. Only two four-step Colab cases were below parity.](docs/figures/prediction-cost.svg)

**A smaller residual can take longer to resolve.** On two inputs for [Bai/cdde2](https://sparse.tamu.edu/Bai/cdde2), the accepted twelve-step prediction reduced the initial residual norm by about 16%. GMRES iterations went from 140 to 200 and from 170 to 195.

**Residual direction matters on this case.** A diagnostic control kept the Jacobi residual direction and matched the neural residual norm using the known solution. On 12 fresh Gaussian inputs for Bai/cdde2, the raw prediction required more iterations on all twelve. The median excess fell from 51 at GMRES restart 50 to one at restart 100. The control is only usable in a diagnostic. [Inspect all 1,296 paired records](reports/direction_pairs/pairs.csv) from the 5,184-solve study.

## Verify the findings offline

A checkout and Python 3.10 or later are enough for the evidence checks. They use the standard library and run no new solves.

```sh
python scripts/verify_results.py --check
python -m scripts.benchmark_view --check
```

The first command checks the model digest and 2,856 archived rows, including the CPU replication and the 216 original diagnostic solves. The second checks the expanded diagnostic pairs, the chart and the interactive report. Download [benchmark.html](reports/benchmark.html) and open it locally to filter results by matrix, guard decision, CPU run and inference setting. The file works offline.

## How the comparison works

1. Draw three manufactured solutions for each of 11 sparse matrices and form $b = Ax_\star$. The [pilot report](docs/cv_benchmark.md) identifies the matrices, conditioning sweep and seeds.
2. Compare four starts. Two start at zero, with and without Jacobi preconditioning. The matched alternatives use a Jacobi warm start or a guarded network prediction with the same preconditioner.
3. Accept a finite prediction $x_N$ when $\lVert b-Ax_N\rVert_2 \le 0.85\lVert b-Ax_J\rVert_2$. Otherwise use the Jacobi guess $x_J$. Both paths pay the prediction cost.
4. Run CG on verified symmetric positive-definite operators and GMRES with restart 50 otherwise. Require a successful exit and a freshly verified relative residual at most $10^{-8}$ within 1,500 iterations. Include setup, guard, solve and verification in the timer.
5. Rotate method order and time five repeats after warm-up. The two inference settings give **1,320 timed trials per CPU run**. Repeats measure timing variability. The 33 systems share 11 matrices.

[Guard and timer](eval/benchmark_timing.py) · [Residual-direction control](eval/direction_probe.py) · [Derivation and counterexample](docs/technical_report.md) · [Evidence register](docs/evidence.md)

## Project history and scope

| Stage | What is available |
|---|---|
| [October 2025 project](https://github.com/123456Arshia/NLA_NN/commit/d5cafd16242d0dd48ebe15b562f525dd1daf8333) | [Graph network](models/rgs.py), [training workflow](docs/training.md), data generation and Krylov solver integration |
| [December 2026 archive](https://github.com/123456Arshia/NLA_NN/tree/d93844255e70c5abefb087bf58e49874581f365e) | [Four-step](reports/cv_benchmark_h4/timings.csv) and [twelve-step](reports/cv_benchmark/timings.csv) trials with one checkpoint |
| December 2026 follow-up | [Colab replication](reports/colab/replicate/trials.csv), [original diagnostics](reports/colab/explain/trials.csv), [expanded direction study](reports/direction_pairs/README.md) and [LaTeX manuscript](paper/manuscript.tex) |

The dates distinguish development and archival commits from new measurements. No new network was trained for this benchmark. The report is a private research draft. [Suggested CV entry](docs/cv_description.md)

### Separate study · Reusing solutions for a fixed matrix

The [adaptive solver](eval/sequence_solvers.py) projects a new right-hand side onto up to eight previous direct solves, verifies the candidate, and falls back to cached sparse LU. It bypasses projection for eight solves after eight misses. [Development measurements](paper/development.json) are exploratory. **The held-out comparison is paused. No acceleration over cached LU has been established.**

The [original protocol](docs/protocol.md) specifies 11 methods, 12 evaluation operators, four workloads and 4,608 distinct systems. A [dated amendment](docs/session_protocol.md) documents previously viewed results and a separate design for multiple CPU sessions. It keeps all methods and repeats for each comparison on one VM. These measurements are excluded from the neural benchmark.

[Study notebook](notebooks/Neural_Warm_Starts_Study.ipynb) · [Session recovery](docs/sessions.md) · [Analysis code](scripts/session_analysis.py) · [Matrix provenance](docs/matrix_sources.json)
