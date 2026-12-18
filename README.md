# Neural warm starts and solution reuse for sparse linear systems

Can a better initial guess save more time than it costs to compute? The
[October 2025 project](https://github.com/123456Arshia/NLA_NN/commit/d5cafd16242d0dd48ebe15b562f525dd1daf8333)
built a recurrent graph network for conjugate gradient (CG) and restarted GMRES.
The [December 2026 benchmark archive](docs/cv_benchmark.md) lets us test that
question using one frozen checkpoint. A separate study asks when previous
solutions can accelerate a sequence of solves with a fixed matrix.

[Manuscript PDF](paper/manuscript.pdf) · [LaTeX source](paper/manuscript.tex) ·
[Colab notebook](notebooks/Neural_Warm_Starts_Study.ipynb) · [Study protocol](docs/protocol.md)

## Archived CPU evidence

The audit covers **1,320 timed trials on 33 systems across 11 matrices**.
Both the guarded network and the matched Jacobi warm start solved 30 systems
at each horizon. All three failures were on the circuit matrix Rajat/rajat04.

| Inference steps | Accepted | Fewer iterations | Faster solves | Median time relative to Jacobi |
|---|---:|---:|---:|---:|
| [4](reports/cv_benchmark_h4/timings.csv) | 1/33 | 1/30 | 0/30 | 4.71× |
| [12](reports/cv_benchmark/timings.csv) | 5/33 | 2/30 | 0/30 | 12.27× |

The guard requires at least a 15% reduction in initial residual relative to
Jacobi. Even rejected predictions incur the full inference cost. For each
jointly solved system we divide the median of five guarded timings by the corresponding Jacobi median, then
take the median of those ratios. Even inference alone exceeded the full
baseline time on every paired system at both horizons.

On two right-hand sides of Bai/cdde2, accepted twelve-step predictions
reduced the initial residual by about 16% yet raised GMRES iterations from
140 to 200 and from 170 to 195. The [technical report](docs/technical_report.md)
examines why the residual norm alone can mislead.

## Colab replication

The [new CPU run](reports/colab/replicate/timing_summary.csv) reproduced the acceptance counts, the three failures and zero faster solves. Median time ratios were 4.91× and 11.26×. In a [separate diagnostic](reports/colab/explain/pairs.csv), twelve-step neural proposals required 47, 61 and 32 more iterations than starts with matching residual norm on the three original Bai/cdde2 inputs at restart 50. The matched control uses the true solution and serves only to diagnose residual direction.

The 5,184-solve direction study tested six related matrices. On the 12 fresh Gaussian Bai/cdde2 inputs, the neural proposal always reduced the initial residual relative to Jacobi. It took more GMRES iterations than the norm-matched control on all twelve. The median penalty was 51 iterations at restart 50 and one at restart 100. On Bai/cdde5, both matched arms failed at twelve steps and restart 50 on all 24 inputs. These results are specific to the stated checkpoint, operators and solver settings.

The [evidence register](docs/evidence.md) lists verified runs, archive checksums and outstanding measurements.

## Sequence study

The [adaptive solver](eval/sequence_solvers.py) projects each new right-hand
side onto up to eight previous directly solved cases. It verifies the candidate
against the original system at relative tolerance `1e-8` and uses cached sparse
LU when necessary. After eight consecutive rejected projections, it bypasses
projection for eight solves.

The [held-out design](docs/protocol.md) compares 11 methods on 12 operators
across seven families. Four manufactured workloads, three seeds and 32 steps
give **4,608 systems** before timing repeats. The primary comparison uses
smoothly varying inputs. We charge setup once per sequence and compare with
the fastest competing method that solved every step in every repeat.
A speedup claim requires a median time ratio of at most 0.90, a 95% interval
entirely below 1, complete coverage, no lost convergence and independent
replication on a second Colab runtime.

## Quick start

In Colab, keep `Neural_Warm_Starts_Study.ipynb` and `nlann-study-v2.zip`
together in the study folder. Start with `sequence_check` on CPU. See the
[Colab guide](docs/colab.md). To rebuild the [bundle](scripts/build_colab_bundle.py)
from a committed checkout, run `python scripts/build_colab_bundle.py --fetch`
and use the matching SHA-256 in the notebook.

For a CPU check from the repository root, use Python 3.10 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m eval.audit_pilot
python -m unittest discover -s tests
python -m eval.sequence_study --profile sequence_check
```

The check exercises the solvers on small generated matrices. Use the
[analysis tool](eval/sequence_analysis.py) on completed runs to rebuild tables
and figures without rerunning the solvers. With pdfLaTeX installed,
`python paper/build.py` rebuilds the manuscript from the archive.
Run `python paper/build.py --help` for additional verified experiment inputs.

[Interrupted Colab runs](docs/recovery.md) · [Training workflow](docs/training.md) · [Model](models/rgs.py) ·
[Checkpoint](models/rgs/best.pt) · [Matrix sources and checksums](docs/matrix_sources.json) ·
[SuiteSparse collection](https://sparse.tamu.edu/about) ·
[Davis and Hu (2011)](https://doi.org/10.1145/2049662.2049663)
