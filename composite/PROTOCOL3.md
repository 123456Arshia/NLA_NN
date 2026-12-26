# Protocol for the 3D network

Written before the long training, so before any 3D result exists that could shape the rules. Settings marked *chosen* were fixed by Claude, not by Arshia.

**Question.** On 100-step simulations of 64 × 64 × 64 composites, does CG with a learned box multigrid need less total time than CG with the best standard conditioner?

**Yes** means the same as in 2D: median iterations and median total time are both at least 10% below the baseline, and every solve converged. The first 2D test ended in a narrow no, and that stays on record.

| Setting | Value |
|:--|:--|
| Problems | `problems3.py`: jumps of 10² to 10⁶, five patterns, held-out pattern "mesh". Backward Euler with a fixed matrix |
| Solves | *chosen:* true relative residual 10⁻⁸, float64, guess extrapolated from the last three solutions |
| Hardware | One CPU thread for every method, network included. The GPU is for training only. Timings are repeated on a second machine |
| Baseline | The fastest on validation layouts among our box multigrid (cycles, sweeps, relaxation) and hypre (PFMG, BoomerAMG). Iterations are compared with the same method |
| Also reported | Sparse Cholesky, reused for all steps. A standard conditioner chosen by trial on early steps. Constants tuned without a network. Training time |

**Order of work**

1. Train a medium and a large network on small blocks, as in the Colab notebook. The large one learns more but costs more to run: about 440 ms per matrix against 170 to 190 ms, which is 5% and 2% of a 9.1 s simulation. The one with the lower total time on validation layouts 100 to 114 continues on whole layouts. Both are charged the same time per iteration, because they run the same cycle. Judge the result on validation layouts 0 to 29.
2. **Stop rule.** If that network saves less than 5% of total time on 30 validation layouts, against the baseline, no more networks of this design are trained and the answer is reported as no. No test layout is opened for it. *(chosen)*
3. Otherwise train at least three networks, better five, that differ only in their random start.
4. Fix the number of test layouts from the spread on validation layouts, so that the 95% interval of the time saving is about ±2.5 points. Write it here before the test.
5. Open the test layouts, the mesh layouts and one larger grid once. Report every network, not the best one. Intervals resample layouts and random starts together.

Main numbers are medians, as in the first brief. The geometric mean of the ratio per layout is reported next to them, because it is far less noisy.
