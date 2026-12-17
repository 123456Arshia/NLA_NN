# Dataset and training workflow

Use the environment in the [quick start](../README.md#quick-start). Run all
commands from the repository root. The [benchmark](cv_benchmark.md) can be
reproduced directly with the bundled checkpoint.

## Generate a dataset

The dry run exercises dataset generation and QA with a small synthetic sample.
Use a fresh output directory to avoid mixing samples from different runs.

```bash
python dry_run.py --dataset-root tmp/dryrun --cache-dir cache --skip-curated
```

Each sample stores `A.mtx`, `b.npy`, `x_true.npy`, and `meta.json` with
provenance and solver diagnostics. See the [dry-run instructions](dry_run_instructions.md)
for more detail. Use the generators in `datasets/` to build a larger dataset.
The optional Stage 1 generator creates well-conditioned diagonal SPD systems.

```bash
PYTHONPATH=. python scripts/generate_spd_stage1.py --dataset-root dataset_root
```

After populating `dataset_root`, create a manifest and split it by family and size.

```bash
python -m datasets.make_manifest --dataset-root dataset_root \
  --output dataset_root/manifest.jsonl
python -m datasets.split_manifest --manifest dataset_root/manifest.jsonl \
  --output-dir dataset_root/splits
```

## Run the baselines

```bash
python bench_solvers.py --manifest dataset_root/splits/val.jsonl \
  --dataset-root dataset_root --output-dir reports/baselines_val
```

## Train the recurrent graph model

The [curriculum](../curriculum.yaml) progresses from well-conditioned SPD
systems to nonsymmetric and harder systems, with horizons of 4, 8, and 12.
Training writes new checkpoints under `checkpoints/`.

```bash
python -m train.train_rgs --dataset-root dataset_root --schedule curriculum.yaml \
  --batch-size 2 --hidden 128 --max-horizon 12 \
  --lr 1.5e-3 --weight-decay 1e-4 --grad-clip 1.0 \
  --monotone-weight 0.05 --cosine --cosine-min-lr 5e-5 \
  --early-stop 0 --output-dir checkpoints/rgs_full \
  --log-dir reports/train/full_curriculum
```

The training log directory includes per-epoch metrics, manifest fingerprints,
and a package snapshot. Check the stage and horizon of the selected checkpoint
before choosing an evaluation horizon.

## Evaluate the local test split

```bash
python -m eval.eval_rgs --manifest dataset_root/splits/test.jsonl \
  --dataset-root dataset_root --checkpoint models/rgs/best.pt \
  --output reports/eval/metrics.csv --horizon 4 --fallback-ratio 0.85 \
  --refine-line-search --proposals 2 --alpha-jitter 0.10
```

The local test-split evaluator reports initial residuals, Krylov iterations, and
solver time. Use [the benchmark runner](../eval/run_experiments.py) to measure
wall time including preprocessing and inference.

## Run ablations

```bash
python -m eval.ablate --dataset-root dataset_root \
  --test-manifest dataset_root/splits/test.jsonl \
  --grid 'gru=[0,1];edges=[dir,sym];T=[4,8,12]' \
  --epochs 3 --skip-existing --report reports/ablations.csv
```

Each configuration has its own checkpoint and evaluation output under
`reports/ablations_runs/`.
