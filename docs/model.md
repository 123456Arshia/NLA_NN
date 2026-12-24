# The recurrent graph solver

The [October 2025 project](../models/rgs.py) implements the network and a training pipeline. The [December benchmark archive](cv_benchmark.md) supplies a trained checkpoint. Every result in the CPU comparison uses that single file.

| Item | Value |
|---|---|
| Artifact | [models/rgs/best.pt](../models/rgs/best.pt) |
| SHA-256 | `3703f0b4dbfac78bcdb37c177bb75f5799d5ee75676ce9d1c5f7e73f8a55c1dc` |
| Saved fields | Model state, optimizer state, epoch index 2 and validation loss approximately 5.94 × 10⁻⁷ |
| Timing settings | 4 and 12 steps, float64, CPU |
| Diagnostic settings | 4, 8 and 12 steps |
| Numerical target | Verified relative residual at most 10⁻⁸ after the Krylov solve |

## How the prediction enters a solve

[Graph construction](../data/graph_loader.py) encodes sparse matrix entries as directed edges. The [network](../models/rgs.py) updates node states with messages and a gated recurrent unit. At each step it uses the residual and predicts a correction. [The checkpoint loader](../eval/benchmark_timing.py) constructs one network from the saved weights, switches to evaluation mode and applies the requested number of recurrent steps. Changing that number changes inference work without optimization.

The benchmark compares the new guess to a Jacobi warm start, keeps the lower-cost fallback available and checks the original system after solving. A smaller initial residual can change the direction seen by a restarted Krylov method. The [matched-control experiment](../eval/direction_probe.py) examines that difference on manufactured systems.

## What was this checkpoint trained on?

The saved optimizer state answers part of this question. **Only the first four of the twelve step sizes were ever trained.** The other eight have zero accumulated gradient after 1,740 optimizer steps.

The saved learning rate, 0.0014562771500697836, exactly matches epoch 2 of an 18-epoch cosine schedule from 1.5 × 10⁻³ to 5 × 10⁻⁵. That is the length of the full [curriculum](../curriculum.yaml), whose first stage covers epochs 0 to 2 with four steps on well-conditioned symmetric positive definite systems. The original training code compared validation losses across stages, although each stage used different data and step counts. The evidence therefore points to a checkpoint from the end of the easiest stage, with later training discarded.

Two consequences follow.

- The twelve-step measurements run eight steps beyond the trained depth. Differences between four and twelve steps do not show the effect of a longer *trained* network.
- The saved validation loss divides by the norm of the original right-hand side twice. It is not a squared relative residual.

The timings and iteration counts remain valid measurements of this file. Training code from Phase 0 of the [research plan](research_plan.md) fixes both problems and records the trained depth in new checkpoints.

## What can be reproduced?

The checkpoint identifies the weights exactly. The training code saves a zero-based epoch index when a checkpoint is selected. This index does not establish the total training duration. The original training data split, full logs and random state for this particular file are unavailable in this checkout. The saved validation loss is a training metric and cannot predict wall-clock speedup.

Use the [training workflow](training.md) for a new experiment. Preserve the original file, save new weights and split manifests separately, and compare them on untouched operators. For the current evaluation, loading the supplied checkpoint suffices. There is no independently trained replicate.
