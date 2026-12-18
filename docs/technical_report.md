# When a smaller residual costs more

## Neural warm starts for sparse Krylov solvers

**Arshia**  /  NLA_NN  /  Technical report for review  /  19 December 2026

> **Archive edition.** This report preserves the pilot analysis and its follow-up design. The [current manuscript](../paper/manuscript.pdf) and [verified results](verified_results.md) incorporate the completed Colab replication and diagnostics.

### Abstract

Can a recurrent graph network reduce the time needed to solve a sparse linear system? We reanalyzed 1,320 timed trials on 33 systems. Extending a frozen network from four to twelve steps raised the number of accepted proposals from one to five. Neither horizon beat a matched Jacobi warm start on any of the 30 systems that both methods solved. Inference alone already cost more than the entire baseline solve in every such pair.

On two right-hand sides of one convection-diffusion matrix, the network reduced the initial residual by about 16% but added 60 and 25 GMRES iterations. This result motivates two separate tests for a learned start. Does it reduce the work left for the solver? Can the saved work pay for making the prediction?

### Paired CPU results

| Steps | Accepted | Solved | Fewer iterations | Faster | Median time ratio |
|---|---|---|---|---|---|
| 4 | 1 / 33 | 30 / 33 | 1 / 30 | 0 / 30 | 4.71× |
| 12 | 5 / 33 | 30 / 33 | 2 / 30 | 0 / 30 | 12.27× |

*Table 1. Both rows use the same weights. Each ratio compares total time for guarded inference and solution with total time for the Jacobi warm start on the same system. Values above 1 favor Jacobi.*

![Paired end-to-end times by horizon](timeplot.svg)

*Figure 1. Each dot is one jointly solved system. The horizontal axis is logarithmic. The bar marks the median of the 30 paired ratios. All dots lie to the right of parity.*

### Scope

The result applies to one checkpoint, small sparse operators and one CPU implementation. Repeated timings measure variability on the same problem. The 33 systems share 11 operators, including four shifts of one matrix. They cannot establish a population-wide success rate.

---

## What the benchmark measured

### Project history and model

The 30 October 2025 project introduced the data pipeline, recurrent graph solver (RGS), training and inference comparisons. The 17 December 2026 repository update archived a later CPU benchmark [6]. These dates identify commits. Neither trial archive records an execution date or Git revision. The audit verified each decision against the 0.85 threshold in the benchmark code.

The network updates a hidden vector at each node using messages along matrix entries, a gated recurrent unit and the current residual. A learned correction updates the estimate at each step. The [bundled checkpoint](model.md) contains 169,741 model parameters. Its full training history is unavailable in this checkout. Four steps are the primary setting. Twelve steps extend inference with the same weights.

### Systems and controls

| Operator group | Order | Matrices | Systems | Solver |
|---|---|---|---|---|
| Anisotropic Poisson | 384 | 1 | 3 | CG |
| Advection-diffusion and saddle point | 540, 288 | 2 | 6 | GMRES |
| Shifted weighted path Laplacian | 256 | 4 | 12 | CG |
| HB/bcsstk03 and HB/1138_bus | 112, 1,138 | 2 | 6 | CG |
| Bai/cdde2 and Rajat/rajat04 | 961, 1,041 | 2 | 6 | GMRES |

*Table 2. The last four matrices come from SuiteSparse [1]. For each operator A, three seeded standard Gaussian solutions x* give b = A x*. The seed is 42. Equal orders share draws by right-hand-side index.*

For each system, the benchmark compares a zero start without preconditioning, a zero start with Jacobi preconditioning, a Jacobi warm start and a guarded neural warm start. The last two use the same left preconditioner M. It inverts the diagonal of A and substitutes one for zero entries. The baseline guess is xJ = M b.

> Accept the proposal xN if its finite residual satisfies ||b - A xN||₂ ≤ 0.85 ||b - A xJ||₂. Otherwise use xJ. Both branches pay for constructing the graph and evaluating the network.

### Stopping rule and timing

Conjugate gradient (CG) handles symmetric positive-definite operators. Other cases use GMRES with restart 50. Each solve has a 1,500 inner-iteration limit. Success requires a zero SciPy exit code and a fresh relative residual at most 10⁻⁸ [2]. The unpreconditioned zero start solved 27 systems. Each other method solved 30. All four exhausted the budget on the three Rajat/rajat04 systems.

Each method receives one warm-up and five timed trials in rotating order. Time starts from a loaded sparse matrix and right-hand side. It includes preconditioner setup, any proposal and guard, solution and final residual verification. File input, checkpoint loading and forward-error diagnostics are excluded. For each system we divide the median guarded time by the median Jacobi time, then take the median over joint successes.

---

## What changed after acceptance

### Six accepted decisions across the two runs

At each horizon, six proposals reduced the initial residual relative to Jacobi. They came from the same three saddle-point systems and three Bai/cdde2 systems. The 15% residual reduction requirement retained one at four steps and five at twelve. The other 32 and 28 decisions, respectively, fell back to Jacobi.

| Steps | Matrix | RHS | Residual ratio | Iterations J / N | Change | Time ratio |
|---|---|---|---|---|---|---|
| 4 | Saddle point | 2 | 0.813 | 60 / 59 | -1 | 2.51× |
| 12 | Saddle point | 0 | 0.810 | 53 / 54 | +1 | 6.17× |
| 12 | Saddle point | 1 | 0.823 | 60 / 54 | -6 | 6.36× |
| 12 | Saddle point | 2 | 0.752 | 60 / 54 | -6 | 5.85× |
| 12 | Bai/cdde2 | 1 | 0.832 | 140 / 200 | +60 | 10.20× |
| 12 | Bai/cdde2 | 2 | 0.845 | 170 / 195 | +25 | 8.25× |

*Table 3. RHS denotes the zero-based right-hand-side index. Ratios divide neural by Jacobi values. The iteration change subtracts Jacobi from neural. Each row represents one decision across five repeats.*

At twelve steps the two six-iteration savings were outweighed by increases of 1, 60 and 25. The net change was 74 extra iterations across the 30 pairs. The median change was zero. The remaining Bai/cdde2 proposal just missed the cutoff at 0.853. Its raw GMRES outcome is absent from the archive, so the effect of relaxing the guard is unknown.

### Could a better guard alone make this faster?

![Inference time divided by Jacobi total time](costplot.svg)

*Figure 2. The three positions are the minimum, median and maximum of the system-level ratios of median inference time to median total Jacobi time. The vertical line at 1 marks the entire baseline budget.*

The smallest inference-to-baseline ratio was 1.40× the baseline at four steps and 4.68× at twelve. With these measured costs, a decision made after inference could not recover the gap even if the remaining solve were free. A practical policy would need to skip inference early, cut its cost, amortize it across systems or target more expensive baseline solves.

### Conditioning and the comparison method

The weighted path sweep at condition numbers 10, 100, 1,000 and 10,000 produced median CG counts of 25, 70, 180 and 256. The guard rejected all 12 proposals at each horizon. The sweep measures baseline sensitivity to conditioning. It provides no evidence that RGS improves it. At four steps, comparing against a preconditioned zero start yields 19 iteration wins. Matching the Jacobi initial guess leaves only one.

---

## Why the initial norm can mislead

### The vector that starts GMRES

Write r = b - A x for the initial residual. With a left preconditioner M, GMRES builds a search space from Mr, (MA)Mr and subsequent powers. Its within-cycle minimization uses the preconditioned residual [2, 3]. The guard sees only the magnitude of r. Two starts can therefore cross the acceptance threshold in one order and reach the stopping tolerance in the other.

For the archived Bai/cdde2 matrix, every diagonal entry is 3.970703125. Jacobi therefore multiplies every residual by the same scalar. Relative preconditioned and unpreconditioned residual norms coincide. A mismatch between those norms cannot account for the two observed reversals on this matrix. The trial logs do not identify the specific cause.

### A two-dimensional example

Consider the upper triangular matrix with rows (1, 1) and (0, 1), with b = (0, 1). Jacobi preconditioning is the identity. Use exact arithmetic and a GMRES restart of at least two. The following candidate is constructed by hand.

| Start | Initial guess | Residual | Norm | GMRES steps |
|---|---|---|---|---|
| Jacobi | (0, 1) | (-1, 0) | 1.00 | 1 |
| Candidate | (-1/2, 1/2) | (0, 1/2) | 0.50 | 2 |
| Matched control | (-1/2, 1) | (-1/2, 0) | 0.50 | 1 |

*Table 4. The last two guesses start with equal residual norms. The matched control uses the known exact solution and serves only as a diagnostic. The accompanying notebook verifies this example.*

The Jacobi residual is an eigenvector. A single correction along that vector solves the system. For the candidate, A r = (1/2, 1/2) is not parallel to r. The best first step leaves a residual norm of 1/(2√2). The second step finishes the solve. The candidate passes the guard with room to spare.

### Isolating direction in the next experiment

> Let s = ||rN||₂ / ||rJ||₂ and set xC = x* + s (xJ - x*). Then b - A xC = s rJ. This control keeps the Jacobi residual direction and matches the neural residual norm.

Comparing neural and matched starts tests the role of direction at equal magnitude. Comparing matched and ordinary Jacobi starts changes magnitude along a fixed direction. A fourth start scales xJ by the scalar that minimizes ||b - α A xJ||₂. This inexpensive control requires no exact solution and tests whether a single scalar adjustment can do as well as the network.

### Related evidence

Vigot and Cuenot [4] report that a recurrent network can speed up flexible GMRES despite a larger residual in a time-dependent Poisson application. Eshaghi et al. [5] report gains on their PDE tasks. Here the network is frozen, the right-hand sides are manufactured and even a rejected proposal incurs its full cost. These distinctions limit direct comparisons.

---

## A follow-up study in Colab

### Protocol for new experiments

The primary question is whether the twelve-step proposal takes more GMRES iterations than the matched control on Bai/cdde2 at restart 50 with fresh Gaussian solutions. Report every paired difference, the median and both convergence counts. Separate the original three right-hand sides from new draws. Treat other matrices, horizons, restarts and guard thresholds as exploratory.

| Profile | Question | Scope per device |
|---|---|---|
| check | Does the setup work? | 3 synthetic systems, 12 timed trials |
| replicate | Does the pilot pattern recur? | 33 systems, 2 horizons, 1,320 timed trials |
| explain | What happened on the two operators? | 6 original systems, 216 diagnostic solves |
| directions | Does the effect extend across the family? | 144 new systems, 5,184 diagnostic solves |
| timing | Does the guarded policy save time? | 144 new systems, 8,640 timed trials |

*Table 5. These are planned runs. No Colab results enter the preceding evidence. Each row has a separate output directory. Only the timed profiles measure end-to-end performance.*

The extension pairs 12 Gaussian solutions and 12 solutions with 48 nonzeros on each of Bai/cdde1 through cdde6. Seed 20261219 generates the draws and masks, which are reused across operators. The six matrices share order 961 and a constant diagonal within each matrix. The analysis varies steps (4, 8, 12) and GMRES restart (20, 50, 100). It solves each raw proposal, including those the original policy would reject.

Compare guard thresholds 0.70, 0.85, 0.95 and 1.00 with accepting every proposal. Count harms avoided and benefits missed, including losses of convergence. For timing, retain 0.85 and restart 50. Require a paired median time ratio below one and no losses of convergence to claim an acceleration. Report failures separately and keep CPU and GPU-assisted runs separate. A GPU assists inference while SciPy still solves on the CPU.

### Reproducibility and limitations

The archive used an Intel Core i9-9980HK, one PyTorch thread, Python 3.10.6, NumPy 1.25.1, SciPy 1.12.0 and PyTorch 2.2.2. The bundle contains the trial CSVs, summaries, original checkpoint and a checksum audit. The new matrices form a related sequence. Neither the right-hand sides nor the timing repeats supply independent matrix families. Before broader claims, test unseen families, larger orders and independently trained checkpoints.

### Sources and software

- [1] T. A. Davis and Y. Hu (2011). The University of Florida Sparse Matrix Collection. ACM TOMS 38. [Article](https://doi.org/10.1145/2049662.2049663) · [Bai sequence](https://sparse.tamu.edu/Bai/cdde1)
- [2] SciPy 1.12.0. Solver interfaces and stopping criteria. [CG](https://docs.scipy.org/doc/scipy-1.12.0/reference/generated/scipy.sparse.linalg.cg.html) · [GMRES](https://docs.scipy.org/doc/scipy-1.12.0/reference/generated/scipy.sparse.linalg.gmres.html)
- [3] Y. Saad and M. H. Schultz (1986). GMRES, a generalized minimal residual algorithm for solving nonsymmetric linear systems. SIAM J. Sci. Stat. Comput. 7, 856-869. [Article](https://doi.org/10.1137/0907058)
- [4] G. Vigot and B. Cuenot (2026). Unsupervised method to solve the Poisson equation on unstructured grid. Journal of Electric Propulsion 5, 16. [Article](https://doi.org/10.1007/s44205-026-00191-z)
- [5] M. S. Eshaghi et al. Neural Operator Warm Starts for Accelerating Iterative Solvers (NOWS). [Preprint, version 4](https://arxiv.org/abs/2511.02481v4)
- [6] Arshia. NLA_NN, private repository. [Original work, 30 Oct 2025](https://github.com/123456Arshia/NLA_NN/commit/d5cafd16242d0dd48ebe15b562f525dd1daf8333) · [Archived pilot, 17 Dec 2026](https://github.com/123456Arshia/NLA_NN/tree/d93844255e70c5abefb087bf58e49874581f365e)
