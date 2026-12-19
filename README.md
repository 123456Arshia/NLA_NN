# Neural warm starts for sparse linear systems

**Arshia Taghavinejad** · Independent research · October 2025 – December 2026

[Technical report (PDF)](report/report.pdf) · [Methods](docs/methods.md) · [Paired results](docs/paired_results.csv) · [Reproduction guide](REPRODUCING.md) · [Model and training history](docs/model.md)

**Can a learned starting point save more time than it costs to predict?** A recurrent graph neural network proposed an initial solution for conjugate gradient (CG) or restarted GMRES. On the 30 systems solved by both methods, the guarded neural method never beat a Jacobi warm start in either CPU run. In the first run, inference alone took longer than the entire baseline solve on every one of those systems.

![Paired time ratios across the matrix suite, grouped by four or twelve recurrent steps and CPU environment. All ratios for jointly solved systems exceed one.](docs/figures/cpu-time.svg)

Each point represents one matrix and right-hand side. A ratio of 2 means the neural method took twice as long. The three inputs for `Rajat/rajat04` exhausted both solvers’ iteration budgets and have no time-to-solution ratio. Download [the interactive explorer](reports/benchmark.html) with GitHub’s **Download raw file** button and open it locally to filter the records and inspect failures.

## What changed when the network ran longer?

| CPU run | Recurrent steps | Proposals accepted | Faster than Jacobi | Median time ratio | Middle 50% |
|:--|--:|--:|--:|--:|--:|
| Original | 4 | 1/33 | 0/30 | 4.71 | 3.93–10.27 |
| Original | 12 | 5/33 | 0/30 | 12.27 | 9.72–31.07 |
| Colab | 4 | 1/33 | 0/30 | 4.91 | 3.90–12.23 |
| Colab | 12 | 5/33 | 0/30 | 11.26 | 8.74–32.97 |

The solver accepted a prediction when its initial residual norm was at most 85% of the Jacobi start’s. Longer inference increased acceptance, but solving still took more time. Both runs used the same checkpoint and 33 systems from 11 matrices. Each run comprised 1,320 timed trials. The [analysis](docs/verified_results.md) uses five repeats per method and system, then compares the paired medians. The Colab run tests a change of computing environment.

- **Cost of prediction.** On one Colab input, the four-step predictor saved one of 60 iterations. Median total time rose from 110.55 to 167.88 ms. [Cost breakdown](docs/verified_results.md#how-much-time-remains-for-the-solver)
- **Sensitivity to matrix choice.** Recomputing each median after excluding one solved matrix at a time left every ratio above 4.4. Removing all four related shifted Laplacians together gave medians from 4.07 to 11.58. [Exclusions and failed cases](docs/sensitivity.md)
- **Residual direction.** A second experiment compared starting points with equal initial residual norms. On twelve Gaussian inputs for `Bai/cdde2`, the raw neural start took a median of 51 extra iterations at GMRES restart 50 and one extra iteration at restart 100. This control requires the known solution. [All 5,184 follow-up solves](reports/direction_pairs/)

**Follow-up CPU check.** A [separate arm64 replay](validation/) reproduced the absence of runtime wins and the two headline restart medians. Convergence changed for 13 of 5,184 diagnostic solves, all on Bai/cdde3 at restart 20. The [paired differences](validation/convergence_changes.csv) include changes in both directions.

These measurements describe a single frozen model, CPU implementation and matrix suite. The original training split is unavailable. The study does not establish how a retrained model, cached graph or accelerator would perform.

## Quick start

**Check the evidence offline.** From the repository root, Python 3.10 or later can verify the saved measurements without installing packages, loading the model or downloading matrices.

```bash
python3 -I -B -S verify.py
python3 -I -B -S scripts/sensitivity.py --check
```

**Run new solves.** The following commands create a local environment and exercise all four methods on three synthetic systems. The example uses Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python rerun.py check
```

The [reproduction guide](REPRODUCING.md) covers fresh CPU measurements, matrix downloads, numerical tests and rebuilding the figures and tables. New measurements go under `runs/`. The [training workflow](docs/training.md) covers experiments with new weights.

## Evidence and attribution

| Question | Implementation | Recorded evidence |
|:--|:--|:--|
| How is the initial guess generated? | [Graph features](data/graph_loader.py) and [recurrent model](models/rgs.py) | [Saved checkpoint](models/rgs/best.pt) |
| What does each timer include? | [Timing and fallback](eval/benchmark_timing.py) | [Four steps](reports/cv_benchmark_h4/timings.csv) and [twelve steps](reports/cv_benchmark/timings.csv) |
| Did the result repeat? | [Study runner](eval/colab_study.py) | [Colab records](reports/colab/replicate/) |
| Why can a smaller residual cost more iterations? | [Matched controls](eval/direction_probe.py) | [Original diagnostic](reports/colab/explain/) and [expanded comparisons](reports/direction_pairs/pairs.csv) |

This is an independent technical report without peer review. The [report](report/report.pdf) records authorship, AI assistance, funding, competing interests and references. [Citation metadata](CITATION.cff) is provided. The [SuiteSparse Matrix Collection](https://sparse.tamu.edu/) hosts the external matrices. See the [input records and attribution](docs/phase1_curated_sources.md) for provenance.
