# NLANN benchmark report

This page describes the archived CPU experiment. See [the replication and diagnostic comparisons](verified_results.md) for the December follow-up.

NLANN evaluates a recurrent graph network as a warm start for sparse linear
systems. The network proposes an initial solution. Conjugate gradient (CG) or
GMRES then solves the original system to a fixed tolerance.

## Results

Each run covers 11 matrices, 33 matrix–RHS systems, and 660 timed trials. The
guarded method and matched Jacobi warm start each converged on 30 of 33 systems
at both horizons. The median time ratio pairs the methods on those 30 systems.

| RGS horizon | Proposals accepted | Systems with fewer Krylov iterations | Median total time relative to Jacobi warm start |
|---|---:|---:|---:|
| 4 steps (primary) | 1 | 1 | 4.71× |
| 12 steps | 5 | 2 | 12.27× |

The four-step proposal reduced the iteration count from 60 to 59 on one synthetic
saddle-point system. At both horizons, guarded RGS had higher median wall time
on each jointly converged system.

| SuiteSparse matrix | Order | κ₂ | Solver | Jacobi warm start converged | Four-step RGS converged | Four-step proposals accepted |
|---|---:|---:|---|---:|---:|---:|
| [HB/bcsstk03](https://sparse.tamu.edu/HB/bcsstk03) | 112 | 6.79 × 10⁶ | CG | 3/3 | 3/3 | 0/3 |
| [HB/1138_bus](https://sparse.tamu.edu/HB/1138_bus) | 1,138 | 8.57 × 10⁶ | CG | 3/3 | 3/3 | 0/3 |
| [Bai/cdde2](https://sparse.tamu.edu/Bai/cdde2) | 961 | 54.8 | GMRES | 3/3 | 3/3 | 0/3 |
| [Rajat/rajat04](https://sparse.tamu.edu/Rajat/rajat04) | 1,041 | 1.64 × 10⁸ | GMRES | 0/3 | 0/3 | 0/3 |

On the conditioning sweep, the median iteration count increased from 25 at
κ₂ = 10 to 256 at κ₂ = 10,000. Intermediate medians were 70 and 180
at κ₂ = 100 and 1,000. The guard used the Jacobi warm start on all
12 systems in the sweep, so both methods had identical iteration counts.

The 12-step run accepted two proposals on the SuiteSparse convection–diffusion
matrix. Both had lower initial residuals and required more GMRES iterations than
the matched Jacobi warm start.
All four methods reached the budget on the circuit matrix. These results
characterize one checkpoint at these matrix sizes and CPU settings.

## Experimental design

- **Generalisation** uses three synthetic operators (anisotropic Poisson,
  advection–diffusion, and an indefinite saddle-point system) and four public
  SuiteSparse matrices. The exact training split is unavailable in this checkout. Each SuiteSparse matrix uses manufactured right-hand sides. Matrix sources
  are listed in the results table. [Davis and Hu, *The University of Florida Sparse Matrix Collection* (2011)](https://doi.org/10.1145/2049662.2049663).
- **Conditioning** varies the diagonal shift of one 256 × 256 weighted path
  Laplacian. The four operators share the same sparsity pattern, weights, unit
  spectral norm and manufactured solutions. The condition numbers are computed
  from the extremal eigenvalues of each shifted matrix.
- **Efficiency** compares an unpreconditioned zero start, a Jacobi-preconditioned
  zero start, a Jacobi warm start with the same preconditioner, and a guarded RGS
  warm start with that preconditioner. The RGS policy uses one deterministic
  forward pass and accepts a proposal whose initial relative residual is at most
  85% of the Jacobi warm start’s. It uses the Jacobi warm start otherwise.

Each matrix has three seeded solutions drawn from a standard normal distribution,
with right-hand sides formed as `b = A @ x_true`. Each method and right-hand
side receives one untimed warm-up and five timed trials, with rotating method
order. Timed work starts with a loaded CSR matrix and RHS and includes
preconditioner construction, any graph construction and neural inference, the
fallback check, the Krylov solve, and verification of the final relative residual.
Matrix I/O, one-time model loading and forward-error diagnostics are outside
the timed interval.

CG is used for SPD operators and GMRES with restart 50 for all other operators.
Both methods have a 1,500-iteration budget and a target relative residual of
`1e-8`. A trial counts as converged only when SciPy reports convergence and a
fresh residual check confirms the tolerance. Timings are first summarized within
each right-hand side. Runtime ratios compare the same systems and include
systems on which both compared methods converged. [SciPy CG](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.cg.html), [SciPy GMRES](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.gmres.html).

## Reproduce the run

The pilot uses the bundled, preselected `models/rgs/best.pt` checkpoint. The [checkpoint](model.md) records epoch index 2. Its full training history is unavailable. The primary run uses four recurrent steps and the second uses twelve with the same weights. The trials ran on an Intel Core i9-9980HK CPU with one PyTorch thread.

```bash
source .venv/bin/activate
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python -m eval.run_experiments --horizon 4 --output-dir reports/experiments_h4
```

The [trial data](../reports/cv_benchmark_h4/timings.csv),
[aggregate results](../reports/cv_benchmark_h4/summary.json), and
[run metadata](../reports/cv_benchmark_h4/meta.json) accompany the primary run.
The 12-step run uses the same settings with `--horizon` omitted. Its
[trial data](../reports/cv_benchmark/timings.csv),
[aggregate results](../reports/cv_benchmark/summary.json), and
[run metadata](../reports/cv_benchmark/meta.json) are also available.
