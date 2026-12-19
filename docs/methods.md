# What the two experiments measure

The timing study asks whether a neural prediction saves enough Krylov iterations to cover its cost. The diagnostic asks why a smaller initial residual can still require more iterations. The experiments have different endpoints and comparison groups.

## 1. Starting a solve

For a real sparse system $Ax=b$, let $D$ be the diagonal of $A$ with each zero diagonal entry replaced by one. Write $M=D^{-1}$ and $\rho(x)=\lVert b-Ax\rVert_2/\lVert b\rVert_2$. All measured systems have nonzero $b$.

| Method in the CSVs | Starting point | Preconditioner | Comparison |
|:--|:--|:--|:--|
| `zero` | $0$ | None | Plain iterative solve |
| `jacobi_preconditioned` | $0$ | $M$ | Effect of diagonal preconditioning |
| `jacobi_warm` | $x_J=Mb$ | $M$ | Effect of the inexpensive diagonal guess |
| `rgs_guarded` | $x_N$ when accepted, otherwise $x_J$ | $M$ | Incremental value of paying for a neural prediction |

The [guard](../eval/benchmark_timing.py) accepts the proposed solution $x_N$ if $\rho(x_N)$ is finite and at most $0.85 \rho(x_J)$. The primary comparison keeps the same solver, preconditioner, tolerances and inputs. Only the guarded policy can incur the prediction cost. A rejected prediction can still look favourable compared with a zero start because the fallback supplies the entire improvement.

### Model

The [graph encoder](../data/graph_loader.py) builds directed edges for nonzero coefficients. It uses diagonal magnitudes to scale edge weights and supplies the scaled entry, magnitude and sign as edge features. Node features include the absolute normalised right-hand side, two row norms, row degree and inverse diagonal. A separate residual channel preserves the sign of the right-hand side.

The [network](../models/rgs.py) starts from zero, passes messages along edges and updates 128-dimensional node states with a gated recurrent unit. Its learned corrections use a bounded step size. The residual uses the original matrix. The network predicts for $b/\lVert b\rVert_2$ and the [inference code](../eval/benchmark_timing.py) rescales the output by $\lVert b\rVert_2$. Both timing settings use the same 169,741 parameters. Horizon means the number of recurrent updates per prediction.

## 2. Timing protocol

1. Select three synthetic operators, four diagonal shifts of one weighted path Laplacian and four [SuiteSparse matrices](phase1_curated_sources.md). For each matrix draw three Gaussian vectors $x_*$ and set $b=Ax_*$. The seed is 42. Equal-order operators can share vectors.
2. Use CG on operators marked symmetric positive definite and GMRES with restart 50 otherwise. Count **inner** GMRES iterations. The [solver wrapper](../bench_solvers.py) uses the [SciPy legacy callback convention](https://docs.scipy.org/doc/scipy-1.12.0/reference/generated/scipy.sparse.linalg.gmres.html). Both methods have an iteration budget of 1,500.
3. Warm up once and rotate the method order across five timed repeats. Run in double precision on one numerical thread. Exclude file I/O and loading model weights. Charge each solve for setup, preconditioning, prediction and guard where applicable, iteration and final residual verification. Compute relative forward error against the manufactured solution outside the timer.
4. Require a successful exit and a recomputed relative residual at most $10^{-8}$. Report failures even if both methods fail. A failed attempt cannot supply a time to convergence.

For system $i$ and one choice of horizon and CPU run, the paired ratio is

$$
R_i=\frac{\operatorname{median}_{r=1,\ldots,5} T_{i,r}^{\mathrm{guarded}}}
{\operatorname{median}_{r=1,\ldots,5} T_{i,r}^{\mathrm{Jacobi}}}.
$$

The headline number is the median of these ratios over joint successes. Each system has one vote. Ratios below one favour the neural policy. The three failed inputs remain in the guard denominator. Timing repeats measure machine variability on the same inputs. The [sensitivity analysis](sensitivity.md) removes entire matrix groups to preserve this dependence. It is descriptive and gives no population confidence interval.

**Prediction budget.** Sum graph construction and inference within each repeat before taking the median. Divide by the median Jacobi total for that system. If this lower bound exceeds one, eliminating every remaining cost would still leave the method slower under these measured conditions. A bound below one leaves a time budget for the remaining work. See the [measured breakdown](verified_results.md).

## 3. Residual-direction experiment

Force four starts, including neural proposals rejected in the timed study. In addition to $x_J$ and $x_N$, the [probe](../eval/direction_probe.py) constructs a scalar multiple of $x_J$ minimising the initial residual along that line and a control

$$
x_C=x_*+\frac{\lVert b-Ax_N\rVert_2}{\lVert b-Ax_J\rVert_2}(x_J-x_*).
$$

Since $Ax_*=b$, the control residual is a positive multiple of the Jacobi residual with the neural residual’s norm. This matches **unpreconditioned** norms. Left preconditioning can still change their relative sizes. The reference uses $x_*$ and cannot serve as a practical starting method for an unknown solution.

The [original probe](../reports/colab/explain/) used six inputs, three horizons, three restart lengths and four starts. The [follow-up](../reports/direction_pairs/) used six operators, two input types, twelve inputs per type, three horizons, three restart lengths and four starts. Its 5,184 solves give 1,296 paired comparisons. The manufactured solution is Gaussian or sparse with 5% of positions retained. Inputs with equal size share draws across operators. Restart settings re-use the same inputs.

The signed contrast is raw neural iterations minus matched-control iterations on joint successes. Positive values favour the control. On Bai/cdde2 at twelve steps, increasing restart from 50 to 100 nearly removed the median difference on twelve Gaussian inputs. On Bai/cdde5 at restart 50, both arms failed on all 24 inputs at that horizon. Neither the iteration differences nor the simulated acceptance policies establish a timing gain.

## 4. Interpretation and related work

[Eshaghi et al.](https://arxiv.org/abs/2511.02481v4) evaluate neural operator initialisation on PDE workloads. [Vigot and Cuenot](https://doi.org/10.1007/s44205-026-00191-z) study recurrent graph predictions for a Poisson problem with flexible GMRES. This benchmark starts each solve from the current matrix and right-hand side, charges for a fresh graph and uses a fixed checkpoint. The different inputs, solver choices and cost boundaries preclude a direct ranking.

The [training record](model.md) cannot establish which operators the model encountered during training. The study measures one saved checkpoint. Cross-machine agreement on this suite leaves performance with new weights, larger systems, accelerators, graph reuse and real application right-hand sides open. The [technical report](../report/report.pdf) gives the full references and figures.
