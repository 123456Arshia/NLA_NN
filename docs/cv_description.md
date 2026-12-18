# CV entry

## Neural warm starts for sparse linear systems
*Research project · Model development, October 2025 · Benchmark and replication, December 2026*

- Built a recurrent graph neural network in PyTorch to initialize conjugate gradient and GMRES, with residual verification and a Jacobi fallback.
- Benchmarked 33 systems across 11 sparse matrices in 1,320 CPU trials and replicated the experiment on Colab. Extending inference from 4 to 12 steps raised acceptance from 1/33 to 5/33, while median runtime rose from 4.71× to 12.27× Jacobi in the original run.
- Ran 5,184 diagnostic solves. On 12 fresh inputs for a convection–diffusion matrix, neural guesses required a median of 51 more GMRES iterations than a control matched for initial residual norm at restart 50.

## Short version

Benchmarked graph neural network warm starts for CG and GMRES on 33 sparse systems and replicated the results on Colab. Neither inference setting beat Jacobi on any of the 30 jointly solved systems. Identified two cases where smaller initial residuals added 60 and 25 GMRES iterations.

## Evidence and attribution

The [verified CPU comparisons](verified_results.md), [expanded diagnostics](../reports/direction_pairs/README.md) and [technical manuscript](../paper/manuscript.pdf) support these statements. The development and evaluation dates describe distinct stages. Both timed settings use one trained checkpoint. The manuscript is a research draft. The paused solver extension has no verified held-out speedup.
