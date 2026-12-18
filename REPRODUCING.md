# Reproducing the warm-start benchmark

Choose a workflow based on the evidence you need. All commands start at the repository root. The saved CPU evidence is independent of the unfinished sequence study.

| Task | Inputs | New measurements |
|---|---|---|
| [Check the CPU results](#verify-the-evidence) | Checkout and Python 3.10+ | None |
| [Explore all pairs](reports/benchmark.html) | Download the HTML and open it in a browser | None |
| [Rebuild the review PDF](paper/README.md) | Scientific Python, pdfLaTeX, two private archives | None |
| [Repeat the benchmark](docs/colab.md) | Colab CPU, study notebook and verified private bundle | New timing run |
| [Develop another model](docs/training.md) | Training data, split manifests, PyTorch | Separate experiment |

## Verify the evidence

```sh
python scripts/verify_results.py --check
python -m scripts.benchmark_view --check
python -m eval.audit_pilot
```

These commands require only the Python standard library. The first regenerates the [evidence note](docs/verified_results.md) in memory from the checkpoint digest, both pilots, the Colab replication and the 216-solve diagnostic. It fails on altered inputs or stale conclusions. The second validates the [paired direction extract](reports/direction_pairs/README.md), repeats the reductions and compares the committed SVG and standalone HTML to the rebuilt outputs. The last prints the archival audit as JSON with per-acceptance details and three baseline comparisons.

To intentionally rebuild generated files, omit `--check` from the first two commands and inspect the diff. Treat raw CSVs and original completion manifests as immutable. A checksum establishes byte identity with the recorded source. It cannot establish the independence of inputs or reconstruct missing training records.

## Read the paired data

The archived runs use [four](reports/cv_benchmark_h4/meta.json) and [twelve](reports/cv_benchmark/meta.json) inference steps. Each file has 660 rows. In the Colab [replication](reports/colab/replicate/settings.json) the `horizon` column separates the same two settings in one 1,320-row file.

- Index a timed row by run, horizon, case, right-hand-side index, method and repeat. Each method has five repeats per case and input. A repeated clock measurement does not create an independent system.
- The method `rgs_guarded` includes both outcomes of the decision. Use `used_rgs` to tell whether the neural start reached the solver. `proposal_residual` is measured before the guard and `initial_residual` describes the selected start.
- Require a zero exit code and verified relative residual at most 10⁻⁸. Include failures in the denominator for acceptance. Time comparisons require joint success.
- Use `total_ms`. For a single system, divide the median guarded time by the median `jacobi_warm` time. Aggregate these ratios across systems within a CPU run. Summing phase medians can give a different number. Ratios above one favor Jacobi.
- The direction study uses raw predictions even when the guard would reject them. Its matched control uses the exact solution. Keep its iteration contrasts separate from end-to-end timings.

## Test the implementation

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest discover -s tests -v
python -m eval.colab_study --verify-only reports/colab/replicate
python -m eval.colab_study --verify-only reports/colab/explain
```

Tests exercise tiny synthetic systems, failure accounting and recovery. The [CI workflow](.github/workflows/ci.yml) also runs synthetic smoke checks and rebuilds the recovery notebook. It never schedules a held-out comparison or accesses Drive. [Requirements](requirements.txt) describe supported dependencies. Consult the saved metadata for exact measured versions.

| Environment | Python | NumPy | SciPy | PyTorch |
|---|---|---|---|---|
| Archived CPU | 3.10.6 | 1.25.1 | 1.12.0 | 2.2.2 |
| Colab CPU replication | 3.13.18 | 2.4.6 | 1.16.3 | 2.14.1+cpu |

## Collect new measurements

Keep `nlann-study-v2.zip` and the [study notebook](notebooks/Neural_Warm_Starts_Study.ipynb) in the private study folder on Drive. Verify the digest against [evidence.sha256](docs/evidence.sha256). On a CPU runtime choose a new run label, then follow the [profile guide](docs/colab.md). Choose `replicate` for the timed comparison, `explain` for the original diagnostic or `directions` for the expanded diagnostic. Record the actual machine, settings, failures and completion manifest. Never overwrite a reference run. Different hardware can change timings even when numerical decisions agree.

The exact original packages are archived privately. A new archive built with `python scripts/build_colab_bundle.py --fetch` uses committed files and downloads the required public matrices. It has its own revision and digest. Use a separate notebook copy and record its digest for a new study. The [continuation notebook](docs/sessions.md) accepts only the original frozen package.

## Rebuild the paper

Follow the [paper guide](paper/README.md) for the full edition. The ZIPs named `nlann-directions-frozen01-cpu.zip` and `nlann-sequence_dev-study01-cpu.zip` must match [the private archive register](docs/evidence.sha256). The PDF can be read directly [here](paper/manuscript.pdf). A smaller archival edition builds from the checkout alone after installing the Python dependencies and TeX.

```sh
python paper/build.py --output paper/archive-only.pdf
```

## Scope of the draft

The original model project, two timed CPU comparisons and two residual diagnostics form the completed work. Full expanded timing, GPU comparison, ablation and the independent held-out sequence replication have no verified final result here. The [session amendment](docs/session_protocol.md) governs any future continuation. The original checkpoint stays fixed throughout the benchmark.
