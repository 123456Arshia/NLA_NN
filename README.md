# NLA_NN Phase 1 – Linear System Dataset & Recurrent Graph Solver

This repository bundles everything needed to generate research-grade linear
system datasets, compute solver baselines, and train/evaluate a
Recurrent Graph Solver (RGS) neural network that accelerates iterative
methods such as CG and GMRES.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Generate / refresh the dataset

All scripts operate on `dataset_root/` by default.

```bash
# optional: top up Stage-1 SPD coverage (guaranteed κ ≤ 1e2)
PYTHONPATH=. python scripts/generate_spd_stage1.py --dataset-root dataset_root

# rebuild manifest + κ-stratified splits
PYTHONPATH=. python -m datasets.make_manifest --dataset-root dataset_root \
  --output dataset_root/manifest.jsonl
PYTHONPATH=. python datasets/split_manifest.py --manifest dataset_root/manifest.jsonl \
  --output-dir dataset_root/splits
```

*Dry run*: exercise the whole pipeline on a tiny synthetic set (curated
downloads optional).

```bash
PYTHONPATH=. python dry_run.py --dataset-root tmp/dryrun --cache-dir tmp/cache \
  --skip-curated     # drop --skip-curated to try SuiteSparse mirrors
```

### 2. Baseline solvers (CG / GMRES)

```bash
PYTHONPATH=. python bench_solvers.py \
  --manifest dataset_root/splits/val.jsonl \
  --dataset-root dataset_root \
  --output-dir reports/baselines_val
```

Outputs per-sample CSV + summary statistics.

### 3. Train the Recurrent Graph Solver (RGS)

Curriculum stages are defined in `curriculum.yaml`. Disable early-stop to
run the full curriculum in one pass.

```bash
PYTHONPATH=. python train/train_rgs.py \
  --dataset-root dataset_root \
  --schedule curriculum.yaml \
  --batch-size 2 --hidden 128 --max-horizon 12 \
  --lr 1.5e-3 --weight-decay 1e-4 --grad-clip 1.0 \
  --monotone-weight 0.05 --cosine --cosine-min-lr 5e-5 \
  --early-stop 0 \
  --output-dir checkpoints/rgs_full \
  --save models/rgs/best.pt \
  --log-dir reports/train/full_curriculum
```

Progress logs include stage-level completion and ETA. Metadata (git SHA,
manifest hashes, command line, pip freeze) lands in
`reports/train/full_curriculum/meta.json` & `env.txt`.

### 4. Evaluate vs CG / GMRES baselines

```bash
PYTHONPATH=. python eval/eval_rgs.py \
  --manifest dataset_root/splits/test.jsonl \
  --dataset-root dataset_root \
  --checkpoint models/rgs/best.pt \
  --output reports/eval/metrics.csv \
  --hidden-dim 128 --horizon 12 \
  --fallback-ratio 0.85 \
  --refine-line-search \
  --proposals 2 --alpha-jitter 0.10   # best-of-2 proposals (optional)
```

Produces per-sample metrics, a domain/κ-bin summary, and run provenance.

### 5. Ablation grid (GRU, edge mode, horizon)

```bash
PYTHONPATH=. python eval/ablate.py \
  --dataset-root dataset_root \
  --test-manifest dataset_root/splits/test.jsonl \
  --grid "gru=[0,1];edges=[dir,sym];T=[4,8,12]" \
  --epochs 3 --skip-existing \
  --report reports/ablations.csv
```

Each configuration gets its own run folder (`reports/ablations_runs/<config>/`) with
checkpoints, evaluation metrics, meta, and environment snapshots.

### 5.1 Optional: proposal diversity without retraining

You can diversify proposals at inference without dropout by perturbing the per-step
step sizes with `--alpha-jitter`. Example: `--proposals 3 --alpha-jitter 0.1`.

### 6. Stress tests (optional)

Plan: hold out larger grid sizes (e.g., 128²) or high-κ subsets, retrain/test,
and log findings under `reports/stress_*`.

## Repository Structure

```
datasets/        # downloaders, synthetic generators, manifest helpers
data/            # graph loader + tensor conversion utilities
train/           # RGS training loop + curriculum logic
models/          # neural components (layers + RGS model)
eval/            # evaluation + ablation scripts
bench_solvers.py # CG / GMRES baselines for any manifest
scripts/         # auxiliary generation scripts (Stage-1 SPD booster)
docs/            # curated source notes, dry-run instructions
reports/         # (ignored) training/eval outputs
dataset_root/    # (ignored) generated dataset hierarchy
```

## Key Design Notes

- **Dataset layout** matches MatrixMarket + NumPy + JSON metadata per sample.
- **Metadata** includes spectrum stats (`kappa_est`, `sym_diff`), RNG seeds,
  provenance, checksums, and baseline solver iterations.
- **Curriculum** introduces progressively harder matrices:
  1. SPD κ ≤ 1e2 (Stage 1)
  2. +κ ≤ 1e3 & nonsymmetric (Stage 2)
  3. +κ ≤ 1e4 & KKT/random systems, horizons up to 12 (Stage 3)
- **Training loop** enforces Jacobi scaling, residual penalties to avoid
  regressions, cosine LR, grad clipping, and stage-aware early stopping.
- **Evaluation fallback** only accepts the neural initialiser if its residual
  beats Jacobi by the `fallback_ratio` threshold (default 0.85). A one-step line
  search refinement is applied before this check.
- **Reproducibility**: every training/eval run logs command line, git SHA,
  manifest hashes, and `pip freeze` snapshot.

## Reproducibility Checklist

1. Install exact dependencies (`requirements.txt`).
2. Download/generate dataset via scripts above.
3. Run baselines to establish iteration counts.
4. Train RGS using the curriculum schedule.
5. Evaluate on test manifest with fallback guard.
6. Run ablations/stress tests for sensitivity analysis.

For full Phase-1 work, populate the dataset to the target counts (see
`docs/phase1_curated_sources.md` for curated matrix references) and archive
reports alongside `meta.json`/`env.txt` for each run.

Happy solving!
