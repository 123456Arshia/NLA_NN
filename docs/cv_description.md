## Neural warm starts for sparse linear systems

**October 2025 · Model development**

- Built a recurrent graph neural network in PyTorch to initialize CG and GMRES, with a residual check that falls back to a Jacobi warm start.

**December 2026 · Benchmark audit and follow-up study**

- Audited 1,320 CPU trials on 33 systems across 11 matrices. Increasing inference from four to twelve steps raised acceptance from 1/33 to 5/33 and median paired runtime from 4.71× to 12.27× the Jacobi baseline.
- Replicated all 1,320 trials on Colab. Both models again recorded zero runtime wins among 30 jointly solved systems. Ran 5,184 diagnostic solves to separate the effect of residual direction from its norm.
- Identified two cases where smaller initial residuals added 60 and 25 GMRES iterations. Implemented an alternative that reuses previous solutions with explicit residual verification and cached sparse LU.

[Benchmark evidence](cv_benchmark.md) · [Research manuscript](../paper/manuscript.pdf) · [Sequence protocol](protocol.md)
