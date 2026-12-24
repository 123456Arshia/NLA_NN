# Training and evaluating a new checkpoint

> For real training runs, build the [training dataset](dataset.md) and point `--dataset-root`,
> `--train-manifest` and `--val-manifest` at it. The small fixture below only checks the pipeline.

The [CPU benchmark](cv_benchmark.md) uses one [saved model](model.md). The
original training split, full logs and random state for those weights are
unavailable. The following exercise trains a **new** model on a tiny synthetic
dataset to check the pipeline. Its scores are separate from the reported
benchmark.

Use the [repository environment](../README.md) and run from the repository
root. Start with empty output directories. Existing samples can change the
split, and repeated training can replace logs and checkpoints.

## 1. Build an offline fixture

```bash
python -m scripts.generate_spd_stage1 --dataset-root dataset_root --poisson 8 --structured 8
python -m datasets.make_manifest --dataset-root dataset_root --output dataset_root/manifest.jsonl
python -m datasets.split_manifest --manifest dataset_root/manifest.jsonl --output-dir dataset_root/splits
```

The [Stage 1 generator](../scripts/generate_spd_stage1.py) uses historical
labels. Its `--poisson` option and `poisson_fd_stage1` metadata refer to
**diagonal** positive definite matrices with diagonal entries from 5 to 20.
There is no finite-difference stencil in those samples. The `--structured`
option produces banded positive definite matrices. The recorded condition
values are generator settings. Measure conditioning independently before
using these samples to study sensitivity. For actual finite-difference
problems see [synth_poisson.py](../datasets/synth_poisson.py) and the
[separate dry run](dry_run_instructions.md).

With these 16 samples the splitter gives seven training, four validation and
five test records. Several samples share a matrix and differ only in the
right-hand side. The splitter recognises matrices that are equal up to scale,
joins matrices from the same SuiteSparse group, and assigns each group to one
split. Training stops with an error if a matrix appears in both the training
and validation files. Rebuild manifests made before this check existed.

The split fractions count matrix groups within each domain. Use `--seed` to
draw another assignment. `--strategy legacy-size` reproduces the first
version, which can place one matrix in several splits when a domain has a
single size. Reserve the test set until model selection is complete.

## 2. Run the baselines and train

```bash
python bench_solvers.py --manifest dataset_root/splits/val.jsonl \
  --dataset-root dataset_root --output-dir reports/baselines_val
python -m train.train_rgs --dataset-root dataset_root --epochs 1 --batch-size 2 \
  --hidden 16 --max-horizon 12 --output-dir checkpoints/rgs_demo \
  --log-dir reports/train/demo
```

Training scales each system symmetrically so that its diagonal is one and no
entry is larger, so the network's input does not depend on the units of the
matrix or right-hand side. Pass
`--encoding legacy` for the archived checkpoint's encoding. The loss is the
weighted squared relative residual of the scaled system. Logged residual
ratios use the original units.

In a curriculum, `best.pt` holds the best epoch of the last stage reached.
The file records its stage, encoding and number of trained steps, and the
evaluators refuse to run more steps than were trained.

The training log directory includes per-epoch metrics, manifest fingerprints
and an environment snapshot. The validation baseline and test evaluation use
different samples, so compare methods within the same split.

## 3. Evaluate the new weights

```bash
python -m eval.eval_rgs --manifest dataset_root/splits/test.jsonl \
  --dataset-root dataset_root --checkpoint checkpoints/rgs_demo/best.pt \
  --output reports/eval/metrics.csv --horizon 4 --fallback-ratio 0.85 \
  --no-refine-line-search
```

This evaluates four steps using the first four of twelve stored step sizes.
Omitting `--horizon` uses the checkpoint's full horizon. To evaluate the
archived weights on your own data, pass `--checkpoint models/rgs/best.pt`
and a fresh output directory. The local evaluator uses the first column
when a sample has multiple right-hand sides.

- The example uses one unrefined proposal. It falls back to a Jacobi start
  unless its relative residual is at most 85% of Jacobi's. The optional
  `--refine-line-search --proposals 2 --alpha-jitter 0.10` experiment
  substitutes a different policy. Refinement is enabled by default.
- `metrics.csv` records final residuals and convergence flags. Iteration and
  time differences are baseline minus guarded result, blank if either solve
  failed. `summary.json` reports paired counts separately for each
  comparison and a null median when no pair succeeded. `meta.json` records
  the manifest and checkpoint digests.
- Local times cover only the Krylov call. The [benchmark runner](../eval/run_experiments.py)
  also measures graph construction, inference and verification. Use that
  runner for end-to-end comparisons.

## Larger experiments

The [curriculum](../curriculum.yaml) sets loss horizons of 4, 8 and 12 under
increasingly broad sample filters. Each filter selects from the data supplied.
Include harder and nonsymmetric examples before attempting that study. A
sample configuration for a larger dataset is

```bash
python -m train.train_rgs --dataset-root dataset_root --schedule curriculum.yaml \
  --batch-size 2 --hidden 128 --max-horizon 12 \
  --lr 1.5e-3 --weight-decay 1e-4 --grad-clip 1.0 \
  --monotone-weight 0.05 --cosine --cosine-min-lr 5e-5 \
  --early-stop 0 --output-dir checkpoints/rgs_full \
  --log-dir reports/train/full_curriculum
```

Evaluate this model with `--checkpoint checkpoints/rgs_full/best.pt`.
For exploratory ablations, the grid runner calls its evaluation input
`--test-manifest`. Pass the **validation** split for model selection.

```bash
python -m eval.ablate --dataset-root dataset_root \
  --test-manifest dataset_root/splits/val.jsonl \
  --grid 'gru=[0,1];edges=[dir,sym];T=[4,8,12]' \
  --epochs 3 --report reports/ablations.csv
```

Keep one experiment per work directory. The default is
`reports/ablations_runs/`. Record the selected configuration and evaluate
it once on untouched test data.
