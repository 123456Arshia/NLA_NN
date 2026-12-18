# Rebuilding the manuscript

[Read the PDF](manuscript.pdf) or edit [the article](manuscript.tex) and [its references](references.tex). The main report covers the October 2025 project, the December 2026 pilot, CPU replication and residual diagnostics. The two timed pilot settings use one frozen checkpoint at four and twelve recurrent steps. The diagnostics also test eight steps with the same weights.

The separate sequence study is paused. Its appendix reports descriptive development results, excludes partial held-out timings and distinguishes [the original design](../docs/protocol.md) from [the amendment for multiple CPU sessions](../docs/session_protocol.md). The amendment followed inspection of two blocks. Neither design has established acceleration.

## Review edition

The current edition uses two completed CPU ZIPs from [the evidence manifest](../docs/evidence.sha256), `nlann-directions-frozen01-cpu.zip` and `nlann-sequence_dev-study01-cpu.zip`. Keep the original filenames in one private directory. The review builder verifies both ZIPs and regenerates the development numbers from the trial records. The replication and original diagnostics use the checksummed tables in the repository. The compact direction pairs support inspection, while the full private archive supplies the 5,184 underlying solves for the paper. No cloud service or new experiment is needed if the archives are already available.

```sh
python paper/review.py "/path/to/Execution and evidence"
```

## Other editions

Run the builder from the repository root. Use Python 3.10 or later with [the repository dependencies](../requirements.txt) and a TeX installation providing `pdflatex`, Latin Modern, `amsmath`, `amssymb`, `graphicx`, `microtype`, `geometry`, `booktabs`, `xcolor`, `titlesec`, `fancyhdr`, `caption` and `hyperref`. A full TeX Live installation includes these packages.

```sh
python -m pip install -r requirements.txt
python paper/build.py --output paper/archive-only.pdf
```

This builds the archival paper offline. The script runs `eval.audit_pilot`, checks key numerical claims against the original trial rows, generates the tables and vector figure in a temporary directory, and compiles three times with shell escape disabled. The original reports and frozen checkpoint must be present. No experiments run during compilation. Omitting `--output` writes `paper/manuscript.pdf`.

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
  --output paper/manuscript.pdf
```

- `--replicate` adds the independent repeat of the archived comparison. `--explain` adds the three original matched diagnostic pairs on Bai/cdde2. `--directions` adds the twelve new pairs, restart sensitivity and related-matrix comparisons. Pass `--timing` once per device. The builder verifies v1 and v2 exports using `eval.colab_study.verify_legacy_run` and computes the reported contrasts from the raw trials.
- `--run` and `--replica` require `sequence_test` exports. Supply the primary run before a replication. `--ablation` requires an `ablation` export. The builder calls `eval.sequence_analysis.analyze`, which checks the manifest and trial grid and regenerates the `analysis/` subdirectory. The raw files remain unchanged.
- The article omits missing experiments. The direct builder applies only the original eligibility checks to complete, uninterrupted runs. Do not pass partial blocks, recovered runs or split-session exports to `--run` or `--replica`. Split-session results require separate analysis under the amendment. A successful PDF build carries no scientific approval.
