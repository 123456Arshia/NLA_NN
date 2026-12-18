# NLANN · Neural Warm Starts for Sparse Linear Systems

NLANN tests whether a recurrent graph neural network can improve the starting
point for conjugate gradient (CG) and restarted GMRES. The network proposes an
initial solution from the sparse matrix and right-hand side. A residual check
selects either the proposal or a Jacobi warm start.

## Colab research edition

[Colab setup and protocol](docs/colab.md) · [Technical report](docs/technical_report.md)

The original project dates to October 2025. The December 2026 archive compares
two inference horizons of one checkpoint. This edition adds a trial audit and
a study of initial residual direction, GMRES restart and end-to-end cost.
The new experiment profiles are separate from the historical results.

## Benchmark results

The CPU benchmark covers **33 systems across 11 matrices**, including four
SuiteSparse problems and a condition-number sweep from **10 to 10,000**.
The four-step neural method and matched Jacobi warm start each converged on
**30 of 33 systems**. The neural method used one fewer Krylov iteration on one
system and had a **4.71× median paired runtime** relative to Jacobi, including
graph construction and neural inference.

[Experimental design and results](docs/cv_benchmark.md) ·
[Per-trial data](reports/cv_benchmark_h4/timings.csv) ·
[Aggregate results](reports/cv_benchmark_h4/summary.json)

## Quick start

Use Python 3.10 or later. Run the following from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m eval.run_experiments --suite synthetic --offline --horizon 4 \
  --rhs-count 1 --repeats 1 --warmups 0 --output-dir reports/smoke_test
```

The smoke run uses the bundled checkpoint and exercises both CG and GMRES on
three generated matrices. GitHub Actions runs this check on Linux.

## Reproduce the full benchmark

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python -m eval.run_experiments --horizon 4 --output-dir reports/experiments
```

The full run downloads the selected SuiteSparse matrices on first use and
caches them under `cache/suitesparse/`. It generates three right-hand sides per
matrix and records five timed trials per method and right-hand side. The
four-step horizon matches the curriculum stage that produced the checkpoint.

Use `--suite conditioning` for the offline condition-number sweep, `--offline`
to reuse cached matrices, or `--suitesparse GROUP/MATRIX` to select a
specific SuiteSparse problem. Each run writes `timings.csv`, `summary.json`,
and `meta.json` with solver settings, package versions, and the checkpoint
checksum. The report also includes the archived 12-step run.

## Code and data

- [Sparse matrix suites](eval/experiment_cases.py) generate the synthetic problems and load SuiteSparse matrices.
- [Benchmark runner](eval/run_experiments.py) records convergence, iterations, forward error, and total runtime.
- [Graph model](models/rgs.py) implements the recurrent warm start.
- [Dataset and training workflow](docs/training.md) covers synthetic generation, splitting, training, and local evaluations.
- [Bundled checkpoint](models/rgs/best.pt) is the same artifact used for both archived runs.

SuiteSparse matrices are downloaded from the original collection. The
[benchmark report](docs/cv_benchmark.md) links to each matrix and the archived
run records checksums for the downloaded Matrix Market files.
[Matrix sources](docs/phase1_curated_sources.md) · [SuiteSparse Matrix Collection](https://sparse.tamu.edu/about) ·
[Davis and Hu (2011)](https://doi.org/10.1145/2049662.2049663)
