# Training dataset

One collection of linear systems *Ax = b* for training and testing any network that predicts a starting guess. It does not assume a graph network: every sample stores the plain matrix, its loads and its solutions.

## Build it

```bash
python -m datasets.build_dataset --output dataset_root --profile standard
```

The dataset is a recipe, not a download, because it is too large for this repository. The same command always draws the same problems. With the same package versions, two builds were identical byte for byte.

| Profile | Matrices | Systems | Size | Time on 4 CPU cores |
|:--|--:|--:|--:|--:|
| `quick` | 269 | about 2,100 | 0.3 GB | under a minute |
| `standard` | 3,317 | 26,470 | 1.2 GB | about 2 minutes |
| `full` | 13,697 | about 109,500 | not measured | not measured |

The real matrices are downloaded once, about 240 MB in total. Add `--no-real` to work offline, or `--families poisson stokes` to build only some equations.

## Contents of the standard profile

Each generated family has 200 training, 30 validation, 30 test and 5 large test matrices.

| Family | Problem | Type | Typical condition number |
|:--|:--|:--|--:|
| `poisson` | Steady heat or potential, 2D and 3D, sometimes with a reaction term | SPD | 4 × 10² |
| `anisotropic` | Diffusion up to 1,000 times weaker along some axes | SPD | 5 × 10² |
| `darcy_smooth` | Flow through smoothly varying rock | SPD | 4 × 10⁴ |
| `darcy_jump` | Flow through two materials, contrast up to 10,000 | SPD | 3 × 10⁴ |
| `diffusion_3d` | 3D diffusion, smooth or jumping | SPD | 5 × 10³ |
| `unstructured` | Diffusion on random triangle meshes: square, L-shape, hole | SPD | 4 × 10³ |
| `elasticity` | Elastic plate with stiff and soft regions | SPD | 9 × 10³ |
| `heat_sequence` | Consecutive time steps with a moving source | SPD | 1 × 10² |
| `resistor_network` | Voltages in random electrical networks | SPD | 1 × 10⁴ |
| `convection_diffusion` | Transport by uniform, rotating or shearing flow | Nonsymmetric | 3 × 10² |
| `helmholtz` | Waves in a box | Symmetric indefinite | 4 × 10³ |
| `stokes` | Slow viscous flow | Saddle point | 3 × 10⁷ |
| `suitesparse` | 137 real matrices from 52 groups: structures, fluids, circuits, power grids and more | Mixed, 34 SPD | 2 × 10⁷ |

SPD means symmetric positive definite, the class solved with conjugate gradients. The condition number is an estimate in the 1-norm.

**Loads.** Each matrix has eight right-hand sides: three smooth, two localised, one uniform and two rough. Rough loads come from random solutions, as in the archived benchmark. In `heat_sequence` the eight loads are consecutive time steps. Of the real matrices, 41 use a load supplied with the matrix in place of one smooth load.

**Sizes.** Generated training, validation and test matrices have about 400 to 4,000 unknowns. `test_large` has 16,000 to 40,000, to test whether a network works on bigger problems than it saw. Real matrices range from 400 to 38,434.

## Splits

| Split | Matrices | Systems |
|:--|--:|--:|
| `train` | 2,465 | 19,696 |
| `val` | 372 | 2,976 |
| `test` | 420 | 3,318 |
| `test_large` | 60 | 480 |

- No matrix appears in two splits, even rescaled. The build stops if one does.
- Real matrices are split by source group. Groups used in this project's earlier experiments (HB, Bai and Rajat) are always training data. The 60 real test matrices come from 27 groups the project has not used before.
- **Do not look at `test` or `test_large` results while choosing a network.** Use `val`.
- To test on an equation that was never seen, leave a family out of training. Filter the training file by `domain`.

## Quality checks

- Solutions come from a sparse direct solver with refinement. The worst relative residual was 5 × 10⁻¹¹ for generated systems and 1 × 10⁻⁹ for real ones, and every system was read back and rechecked.
- A small residual does not make a solution exact. For badly conditioned matrices the stored solution can be off by roughly the condition number times the residual.
- Positive definiteness is measured from the factorisation, not assumed from the family.
- Singular matrices are rejected. The real selection keeps the 49 rejected matrices with their reasons.
- [`tests/test_dataset.py`](../tests/test_dataset.py) checks the physics: Stokes flow conserves mass, linear functions are exact on unstructured meshes, and heat steps follow each other.

## Files

```
dataset_root/
  manifest.jsonl, summary.json
  splits/train.jsonl, val.jsonl, test.jsonl, test_large.jsonl
  domain=<family>/n=<unknowns>/id=<name>/
    A_csr.npz     matrix, SciPy CSR
    b.npy         loads, one per column
    x_true.npy    solutions, one per column
    meta.json     parameters, load types, checksums
```

`meta.json` gives the grid shape under `parameters`, so grid-based networks can reshape the vectors. Real and unstructured problems have no grid.

```python
from datasets.io_utils import load_matrix
A = load_matrix("dataset_root/<path from the manifest>")
```

[`train/train_rgs.py`](training.md) reads this layout and treats every load as one training example.

## Limits

- Generated problems are simplified: boxes, zero boundary values and linear equations.
- Only 65 real matrices are for training, so results on real test matrices will mostly measure transfer from generated problems.
- Generated training matrices stay below about 4,000 unknowns to keep training fast. The published claims need larger problems, planned for the main runs.

## Source of the real matrices

The [SuiteSparse Matrix Collection](https://sparse.tamu.edu), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite T. A. Davis and Y. Hu, [*The University of Florida Sparse Matrix Collection*](https://doi.org/10.1145/2049662.2049663) (2011). [`datasets/real_matrices.json`](../datasets/real_matrices.json) lists every matrix with the checksum of its archive.
