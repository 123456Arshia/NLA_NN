# Phase 1 Dry-Run Checklist

Run the miniature pipeline to check synthetic generators, QA, and manifest
creation using a small dataset.

## 1. Environment

Use the [project environment](../README.md#quick-start) and run from the
repository root. Choose a fresh dataset directory for each run.

## 2. Execute the dry run

```bash
python dry_run.py --dataset-root tmp/dryrun --cache-dir cache --skip-curated
```

Pass `--no-skip-curated` to try the optional SuiteSparse downloads.

What happens:

1. **Synthetic samples**
   - Poisson FD grids: 32², 64² (train/val), 128² (test, heterogeneous coefficients).
   - Convection–diffusion: two 64² cases (upwind/stabilised).
   - Random RLC+VS circuit (MNA).
   - Banded SPD Toeplitz matrices (512, 2048).
   - Random linear systems (dense SPD, sparse SPD, nonsymmetric, KKT variants).
2. **Optional curated SuiteSparse pulls**
   - `HB/bcsstk03`, `HB/bcsstk11`, `Bai/cdde2`, `Rajat/rajat04`.
   - Stored with multiple RHS vectors, metadata, solver stats.
3. **Manifest + QA**
   - Builds `manifest.json` (train/val/test by domain/size).
   - Prints residual ratios (`x=0`, Jacobi, `x_true`) and CG/GMRES iteration counts.

## 3. Expected artefacts

```
tmp/dryrun/
  domain=poisson/n=1024/id=000001/...
  domain=poisson/n=16384/id=000003/...
  domain=convecdiff/n=4096/id=000001/...
  domain=structured_spd/n=512/id=000001/...
  domain=random_linear/n=256/id=000001/...
  manifest.json
```

Each sample directory contains:
- `A.mtx`
- `b.npy` (multiple RHS stacked column-wise when applicable)
- `x_true.npy`
- `meta.json`

## 4. Next actions after the dry run

1. Inspect `meta.json` for provenance/licensing before scaling up downloads.
2. Run solver smoke tests on the generated samples to cross-check baselines.
3. Extend manifests or add new specs for future experiments (e.g., leave-out domains, difficulty tiers).
