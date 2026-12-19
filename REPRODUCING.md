# Reproducing the CPU study

Use the repository root as the working directory. Two workflows answer different questions. The first checks calculations on the recorded trials. The second runs the solver and creates new measurements on your computer.

## Verify the archived results

These checks need Python 3.10 or later and its standard library only. They read the bundled bytes without loading the PyTorch checkpoint.

```bash
python3 -I -B -S verify.py
python3 -I -B -S scripts/sensitivity.py --check
python3 -I -B -S scripts/report_tables.py --check
python3 -B -S -m scripts.benchmark_view --check
```

- [verify.py](verify.py) checks the checkpoint and data against [SHA256SUMS](SHA256SUMS). It validates trial identities, repeats, convergence, fallback decisions and the [CPU results](docs/verified_results.md). It reconstructs 1,296 comparisons from 5,184 solves and checks the alternative acceptance policies.
- [sensitivity.py](scripts/sensitivity.py) reproduces the [system-level CSV](docs/paired_results.csv) and [matrix exclusion analysis](docs/sensitivity.md). Its 132 rows are 33 systems evaluated at two horizons in two environments. Twelve rows have blank time ratios because the same three systems failed in each comparison.
- [report_tables.py](scripts/report_tables.py) recomputes all three LaTeX tables. [benchmark_view.py](scripts/benchmark_view.py) checks the numerical inputs, saved plot fingerprints and offline HTML. See [report build instructions](report/README.md) to regenerate figures and compile the PDF.

An unmodified checkout should pass all four commands. Checksums detect accidental edits and file conversion. For a new experiment keep the original inputs, outputs and digest list intact.

## Run new measurements

Follow the [quick start](README.md#quick-start) to install dependencies. The default target is a CPU with one numerical thread and float64 arithmetic. The smallest run uses no external matrices.

```bash
python rerun.py check
python -m unittest discover -s tests -v
```

The first invocation exercises three synthetic systems and four methods, producing 12 timing rows. The full profiles below need external matrices. Use `--fetch` to download missing inputs into `cache/suitesparse/`. The runner checks the SHA-256 digest of each decompressed Matrix Market file against its recorded provenance before starting the study.

```bash
python rerun.py replicate --fetch
python rerun.py explain --fetch
python rerun.py directions --fetch
```

| Profile | Expected rows | What to compare |
|:--|--:|:--|
| `replicate` | 1,320 | In `timing_summary.csv`, use the two `ALL` rows. Inspect joint convergence, guard decisions, faster systems and paired median time ratios separately for each horizon. |
| `explain` | 216 | In `pairs.csv`, filter on Bai/cdde2, horizon 12 and restart 50. Compare the three raw and control iteration counts with Table 2. |
| `directions` | 5,184 | At horizon 12, compare Gaussian Bai/cdde2 inputs across restarts. Report failure counts with the median raw-minus-control difference. Check all six matrices against Table 3. |

For a preflight without solves, use `python rerun.py directions --fetch --inputs-only` and repeat for `replicate`. These two profiles cover all nine external matrices. For offline runs, omit `--fetch` and supply the [listed matrices](docs/phase1_curated_sources.md) under `cache/suitesparse/GROUP/NAME.tar.gz`, `NAME.mtx.gz` or `NAME.mtx`. Downloading is opt-in for [rerun.py](rerun.py). The older pilot command in [the original experiment](docs/cv_benchmark.md) has different defaults.

The runner prints the results directory under `runs/fresh/`. Set `--output PATH` to change its parent. It saves settings, matrix fingerprints, trial rows, summary tables and a completion record. Compatible blocks can be reused. To guarantee a fresh timing session, choose a new empty output directory. Keep records from different processors and sessions separate.

To validate a finished directory, pass its printed path to `python -m eval.colab_study --verify-only PATH`. This checks structure, hashes and outcomes. Fresh timings need not equal the archived numbers. Krylov iteration counts can also change with floating-point libraries, hardware or the handling of nearly converged cases.

## Check the follow-up comparison

The [arm64 validation](validation/) contains a separate run of the three full profiles. With the numerical dependencies installed, run `python -B validation/compare.py --check` to pair the saved trials with Colab and verify the convergence differences. This command runs no new solves.

## Recorded environments and provenance

| Measurement | Original CPU | Colab CPU |
|:--|:--|:--|
| Python | 3.10.6 | 3.13.18 |
| NumPy | 1.25.1 | 2.4.6 |
| SciPy | 1.12.0 | 1.16.3 |
| PyTorch | 2.2.2 | 2.14.1+cpu |
| Solver and model | CPU, float64 | CPU, float64 |
| Metadata | [4 steps](reports/cv_benchmark_h4/meta.json) and [12 steps](reports/cv_benchmark/meta.json) | [Replication](reports/colab/replicate/settings.json), [first probe](reports/colab/explain/settings.json), [expanded probe](reports/direction_pairs/settings.json) |

The original pilot metadata has no Git revision. Its exported trial files and checkpoint are identified by their digests. The later exports record a code base and bundle digest. The present runner hashes the evidence manifest and measurement sources to identify its own input bundle. A fresh run receives its own records.

The [model card](docs/model.md) describes the limits on reproducing training. To train a separate small model or test shorter inference horizons, use the [local workflow](docs/training.md). No training is required to evaluate the supplied checkpoint.
