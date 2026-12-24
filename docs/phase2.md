# Phase 2: a trial on one problem type

## Purpose

Find out whether properly trained networks give useful starting guesses at all, before spending money on every problem type. This is a trial, not a result for the paper. Poisson on a rectangle can be solved directly with a fast sine transform, so no network can be the best method here. The trial tests the networks, the training losses and the pipeline.

**Run it with [the notebook](../notebooks/Phase2_Colab.ipynb): [open it in Colab](https://colab.research.google.com/github/123456Arshia/NLA_NN/blob/main/notebooks/Phase2_Colab.ipynb).**

## Plan

Fixed on 24 December 2026, before any full training run. Four networks were first trained for 200 to 300 steps to check that they learn, and then tried on the report half and one large grid to check the report. Trials of the losses, described below, used only the selection half.

**Data.** 2D Poisson problems, half with a reaction term, from the [training dataset](dataset.md): 701 training matrices of about 400 to 4,000 unknowns with eight loads each. The 43 validation matrices are divided in two. One half chooses the loss for each network, and the other is used only for the report. Six larger grids of 16,000 to 40,000 unknowns test growth. The `test` and `test_large` splits stay closed.

**Networks**

| Name | Design | Sees the whole domain? |
|:--|:--|:--|
| `local_8`, `local_32`, `local_128` | The project's recurrent graph network, repaired, four steps, three widths | No, 7 hops |
| `multiscale` | Graph network over a hierarchy of merged nodes | Yes |
| `unet` | Convolutions on five grids | Yes, up to the training sizes |
| `fourier` | Fourier neural operator | Yes |

Every guess is multiplied by the factor that minimises its energy error. This costs one matrix product and removes the old limit on output size. The three networks that see the domain give zero for a zero load.

**Losses**

| Name | Meaning |
|:--|:--|
| `residual` | Relative residual. Needs no solutions |
| `energy` | Relative error in the energy norm |
| `solver_10` | Energy error left after ten CG iterations. U-Net only |
| `iterations` | Smooth count of CG iterations, after [Arisaka and Li](https://arxiv.org/abs/2206.08594), averaged over the tolerances 10⁻¹ to 10⁻⁸. U-Net only |

The last two put the solver inside training. They use `energy` for the first half. Trials on this data led to three changes, all made before any full run:

- **The published count did not train.** Counting iterations to a single tolerance of 10⁻⁸ made a U-Net worse at every learning rate tried, because the count changes erratically with the guess. Averaging over eight tolerances trains, but slowly.
- **Holding CG's step sizes fixed in the backward pass** gives the exact gradient of the energy error without the instability.
- **More solver steps inside the loss gave worse results.** A U-Net trained for 300 steps was continued for 360 more with each loss. The average share of iterations saved over the eight tolerances was 19% with `energy`, 17% with `solver_10`, 15% after 30 iterations (one seed) and 9% with the averaged count (two seeds each otherwise). These are short trials of one network, scored on the selection half. Only the U-Net repeats the comparison at full length.

**Training.** 6,000 steps, four matrices per step. Half of the loads are random mixtures of two stored loads. The final weights are used, with no early stopping. First every network is trained once with each of its losses (14 runs). Then the loss that saves the most iterations on the selection half is repeated with two more seeds (12 runs).

**Comparisons.** Starts: zero, Jacobi, 12 Jacobi sweeps, a coarse solve, and projection onto 64 patterns taken from the same training solutions (POD). Solvers: CG with Jacobi or multigrid, a sparse direct solver, and the sine transform. All stop at the same true residual. Times cover everything from the original matrix to the solution, for one load, on one CPU thread. On the GPU, networks are compared with CG on the same GPU.

## Decisions

1. **Gate.** A network passes if its residual is smaller than the Jacobi start's on at least 90% of report loads, for each of three seeds. If at least one passes, Phase 3 can begin. If none does, find out why before scaling up.
2. **Local networks.** Phase 1 predicts that the three `local` networks save at most about eight iterations. A mean saving above ten iterations on the report half would contradict it.
3. **Loss.** Report which loss saves the most iterations on the selection half, and whether the two solver losses still trail `energy` for the U-Net at full length. This compares single runs, so it is a hint only.
4. **Sample size.** The spread between seeds sets the number of seeds and matrices in Phase 3.
5. **Time.** Reported for planning. No claim about speed will be made from this trial.

## Reproduce without Colab

```bash
pip install -r requirements-research.txt
python -m datasets.build_dataset --output dataset_phase2 --profile full --families poisson --no-real
python -m train.phase2 --data dataset_phase2 --output runs/phase2 --stage screen
python -m train.phase2 --data dataset_phase2 --output runs/phase2 --stage seeds
python -m eval.phase2 --data dataset_phase2 --runs runs/phase2
```

Repeat a training command after an interruption and it continues where it stopped.
