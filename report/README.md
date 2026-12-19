# When Neural Warm Starts Fail to Accelerate Sparse Linear Solvers

**Arshia Taghavinejad** · Independent technical report · 19 December 2026

[Read the seven-page PDF](report.pdf) · [LaTeX source](report.tex) · [Inspect individual solves](../reports/benchmark.html)

The study compares the time to a verified solution from a guarded neural start and a Jacobi start. The two CPU benchmarks evaluate the same checkpoint on the same 33 systems. Neither neural setting beat the Jacobi start on any of the 30 jointly solved systems. The three failures remain in the archive. The diagnostic study uses known solutions to separate initial residual size from residual direction.

## Trace the results

| Report | Evidence |
| --- | --- |
| pp. 1–2 · Design and acceptance rule | [Checkpoint and architecture](../docs/model.md), [matrix construction](../eval/experiment_cases.py), [guard and timers](../eval/benchmark_timing.py) |
| p. 3 · Table 1 and Figure 2 | Original CPU timings at [4 steps](../reports/cv_benchmark_h4/timings.csv) and [12 steps](../reports/cv_benchmark/timings.csv), [Colab replication](../reports/colab/replicate/trials.csv), [matrix exclusions](../docs/sensitivity.md) |
| p. 4 · Figure 3 and iteration counts | [Prediction cost analysis](../docs/verified_results.md) and [per-system ratios](../docs/paired_results.csv) |
| p. 5 · Table 2 and Figure 4 | [216 original solves](../reports/colab/explain/trials.csv), [matched control](../eval/direction_probe.py), [restart comparisons](../reports/direction_pairs/pairs.csv) |
| pp. 6–7 · Table 3 and limits | [5,184 follow-up solves](../reports/direction_pairs/trials.csv), [diagnostic design](../reports/direction_pairs/settings.json), [matrix records](../reports/direction_pairs/matrices.json) |

## Check the evidence and build the PDF

Run these checks from the repository root with Python 3.10 or later. They read the archive offline and require only the standard library.

```sh
python3 -I -B -S verify.py
python3 -I -B -S scripts/report_tables.py --check
python3 -I -B -S scripts/sensitivity.py --check
python3 -B -S -m scripts.benchmark_view --check
```

The [table fragments](tables/) and [vector figures](figures/) are included. To regenerate them, run `python3 scripts/report_tables.py` and `python3 -m scripts.benchmark_view` from the repository root with the [Python dependencies](../requirements.txt) installed. The latter also rewrites the offline viewer. Plotting libraries can encode equivalent graphics differently.

The following shell commands build a separate copy in `tmp/report/` using pdfLaTeX with the New PX fonts. Two passes resolve the bookmarks. The reference build used TeX Live 2025 and a fixed date. Different TeX installations may produce different PDF bytes.

```sh
mkdir -p tmp/report
(
  cd report || exit 1
  export SOURCE_DATE_EPOCH=1797638400 FORCE_SOURCE_DATE=1 TZ=UTC
  for pass in 1 2; do
    pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode \
      -output-directory=../tmp/report report.tex || exit 1
  done
)
```

For fresh CPU measurements, see the [repository overview](../README.md) and [experiment runner](../rerun.py). Repeating the evaluation uses the supplied weights. The original training split and random state are unavailable.
