# Rebuilding the manuscript

[Read the PDF](manuscript.pdf) or edit [the article](manuscript.tex) and [its references](references.tex). The private research draft distinguishes the October 2025 project, the December 2026 archive and prospective sequence tests. The sequence decision follows [the frozen protocol](../docs/protocol.md).

## Review edition

For the current draft, collect the completed execution ZIPs named in [the evidence manifest](../docs/evidence.sha256) from the private Drive **Execution and evidence** folder. Preserve their filenames. The replication and original diagnostics are checked into the repository. The review builder verifies each required ZIP, recreates the development numbers from the trials and reads only the checksummed CSV and JSON files needed by the paper. Interrupted sessions remain separate.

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
- The article omits missing experiments. A successful build is independent of the scientific decision. Only the sequence analysis can permit an acceleration claim after checking both runs. Review the per-method failure counts, provenance, denominators and any protocol deviations before submission.
