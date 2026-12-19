# When Neural Warm Starts Fail to Accelerate Sparse Linear Solvers

[Read the interim article](manuscript.pdf) · [Edit the LaTeX source](manuscript.tex) · [References](references.bib) · [Verified CPU results](../docs/verified_results.md)

**Private review draft · Study incomplete.** The article covers the October 2025 model project, the December 2026 benchmark, the CPU replication and both residual diagnostics. Four and twelve steps use the same checkpoint. The supplement gives the prediction cost per system and reports exploratory measurements for a separate, paused solution-reuse study. Partial evaluation runs are excluded. The draft uses the supplied Cog format. The author should confirm the affiliation and competing interests before submission. The template also requests an ORCID, which the author omitted, and a data access policy appropriate for publication.

## Check the saved evidence

Run from the repository root with Python 3.10 or newer. These commands use the standard library. They verify the checkpoint, pilot and Colab records, regenerate the four numerical table fragments in memory, and check the figure manifest, offline explorer, article structure and status. Neither command runs a solver.

~~~sh
python -S scripts/verify_results.py --check
python -S paper/review.py --check
~~~

## Build the Cog article

The tracked tables and vector figures are sufficient to compile the paper. Install pdfLaTeX and BibTeX with Latin Modern, authblk, setspace, geometry, graphicx, subcaption, amsmath, booktabs, microtype, placeins, lineno, hyperref, biblatex and [biblatex-nejm](https://ctan.org/pkg/biblatex-nejm). Run the following to create `paper/manuscript.pdf` in a temporary build environment with shell escape disabled.

~~~sh
python paper/review.py
~~~

If the NEJM style is missing, supply the unmodified CTAN ZIP with `--nejm-zip`. The build checks its SHA-256 before use. Add `--package` to make an editable ZIP with the TeX document, bibliography, generated tables, figures and the complete upstream style distribution. The package builds independently with pdfLaTeX, BibTeX and three more pdfLaTeX passes. No archive of experimental runs is required to typeset the source.

~~~sh
mkdir -p tmp
python paper/review.py --nejm-zip /path/to/biblatex-nejm.zip --package tmp/cog.zip
~~~

To regenerate the numbers and Matplotlib plots after an intentional change, install [the dependencies](../requirements.txt) and run the following. The last step rebuilds the article and checks every citation. Review figure changes visually before updating the tracked files. Rendering can vary with Matplotlib, font and TeX versions.

~~~sh
python scripts/verify_results.py
python paper/cog_tables.py
python -m scripts.benchmark_view --export tmp/plots
python paper/design_figure.py paper/figures/design.pdf
python paper/review.py
~~~

## Verify the private raw archives

For an additional audit, supply the private directory containing `nlann-directions-frozen01-cpu.zip` and `nlann-sequence_dev-study01-cpu.zip` under their original names, and install the project dependencies. The builder checks both files against [the archive register](../docs/evidence.sha256), verifies the 5,184 direction solves and compares the compact pairs and development summaries with the archived exports. The following command performs the audit without TeX. Drop `--check` to compile the verified edition.

~~~sh
python paper/review.py "/path/to/Execution and evidence" --check
~~~

## Earlier technical report

[The older technical report](technical_report.tex) and [its references](references.tex) remain available through `paper/build.py`. This separate builder defaults to `paper/technical_report.pdf`. Use it for archival comparisons and the original uninterrupted sequence protocol only. Follow [the session amendment](../docs/session_protocol.md) for split-session analyses.

~~~sh
python paper/build.py --output paper/archive-only.pdf
~~~

Rebuild just the pilot, its Colab replication, original diagnostics and descriptive development results with this command.

```sh
python paper/build.py --development --replicate reports/colab/replicate --explain reports/colab/explain
```

The `--development` option reads the compact twelve-sequence extract in [development.json](development.json). Regenerate it from the independent checksum-verified `nlann-sequence_dev-study01-cpu.zip` export after extracting that file into a fresh folder. The command below checks the full trial grid, recomputes the paired analysis and compares the result to the committed extract. It never reruns the solvers.

```sh
python paper/development.py "$DEV_DIR" > /tmp/nlann-development.json
diff -u paper/development.json /tmp/nlann-development.json
```

## Including completed experiments

Every input below is optional. Each path points to one **extracted run directory** with `complete.json` and every file listed in that manifest. Keep the full trial exports in private storage. The example uses environment variables for their paths.

```sh
python paper/build.py \
  --development --replicate "$PILOT_CPU" --explain "$PILOT_DIAGNOSTIC" \
  --directions "$BAI_DIRECTIONS" \
  --timing "$BAI_CPU" --timing "$BAI_CUDA" \
  --run "$PRIMARY" --replica "$FRESH_VM" --ablation "$ABLATION" \
  --output paper/technical_report.pdf
```

- `--replicate` adds the independent repeat of the archived comparison. `--explain` adds the three original matched diagnostic pairs on Bai/cdde2. `--directions` adds the twelve new pairs, restart sensitivity and related-matrix comparisons. Pass `--timing` once per device. The builder verifies v1 and v2 exports using `eval.colab_study.verify_legacy_run` and computes the reported contrasts from the raw trials.
- `--run` and `--replica` require `sequence_test` exports. Supply the primary run before a replication. `--ablation` requires an `ablation` export. The builder calls `eval.sequence_analysis.analyze`, which checks the manifest and trial grid and regenerates the `analysis/` subdirectory. The raw files remain unchanged.
- The earlier report omits missing experiments. The direct builder applies only the original eligibility checks to complete, uninterrupted runs. Do not pass partial blocks, recovered runs or split-session exports to `--run` or `--replica`. Split-session results require separate analysis under the amendment. A successful PDF build carries no scientific approval.
