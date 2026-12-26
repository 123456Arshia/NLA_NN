# 3D composites: is there room for a network?

A feasibility check on validation layouts, before any long training. No test layout was opened. 64 × 64 × 64 cells, tolerance 10⁻⁸ on the true residual, one CPU thread, guess extrapolated from the last three solutions. Same material family as in 2D (`problems3.py`).

**Finding: probably not enough for a 10% time saving with this design.** Even numbers tuned separately for each matrix save about 11% of the iterations on average. A trained network reached about 2.5%.

## Why 3D

In 2D a reused sparse Cholesky factorisation (CHOLMOD) beats both multigrid and the learned multigrid. Validation layouts from number 500, medians, 100 steps scaled up from 40, 24 and 16 measured steps:

| Grid | Layouts | Cholesky | Baseline multigrid | Learned multigrid by trial |
|:--|--:|--:|--:|--:|
| 256 × 256 | 12 | 0.41 s | 1.01 s | 1.00 s |
| 512 × 512 | 6 | 2.9 s | 4.5 s | 4.6 s |
| 1024 × 1024 | 3 | 22.7 s | 20.5 s | 20.7 s |

In 3D it does not. One 64³ layout took 80 s to factorise and 0.3 s per solve.

## Standard conditioners in 3D

15 validation layouts, 4 time steps each after 3 warm-up steps, totals scaled to 100 steps. Timings on this shared machine varied: the box multigrid took 9.8 ms per iteration in one quiet run and 13.9 ms in this one.

| Conditioner for CG | Iterations per step, median | ms per iteration | Set-up ms | 100 steps, s |
|:--|--:|--:|--:|--:|
| hypre PFMG, red-black Gauss-Seidel | 14.0 | 7.2 | 8 | 10.2 |
| our box multigrid, V-cycle | 10.0 | 13.9 | 168 | 14.9 |
| our box multigrid, W-cycle from grid 3 | 9.5 | 15.5 | 168 | 15.2 |
| hypre BoomerAMG, threshold 0.25 | 6.8 | 32.0 | 587 | 23.4 |

A second run on the same layouts, with the machine quieter and 3 time steps each, gave PFMG 8.9 s, our V-cycle 10.5 s, our W-cycle 10.4 s and BoomerAMG 18.1 s (`results/three/hypre-second-run.md`). PFMG was fastest both times. Our code has since become faster than PFMG, see the last section.

On the three fibre layouts (first run) PFMG needs 63 to 79 iterations and the box multigrid 19 to 37, against 7 to 9 for BoomerAMG.

## Room for a network

The network would choose all interpolation factors and relaxations of the box V-cycle, as in 2D. `ceiling3.py` tunes the same numbers freely for each matrix on random errors, and scores them on errors from real simulations.

| | Matrices | Fewer iterations, mean | median | range |
|:--|--:|--:|--:|--:|
| tuned per matrix, 32³ windows | 18 | 11% | 8% | 1% to 27% |
| tuned per matrix, whole 64³ layouts | 2 | 12% | | 10% and 15% |
| trained network (400 steps, 1,200 windows), validation windows | 40 | 2.5% | 1.9% | −3% to 12% |
| the same network on 40 of its training windows | 40 | 3.2% | 1.9% | −1% to 25% |

The savings are predicted from the convergence rate over 8 CG steps, not from timed simulations. Tuning by gradient descent may miss better numbers, so 11% is what was reached, not a proven bound. The network does no better on its own training windows, so more data alone would not help. A larger network or longer training might.

## Before the long training

Short trials on 32³ windows, batch 4, checked on 40 validation windows. The number is the error factor per CG step, lower is better, and the standard recipe gives 0.1753.

| Variant | After 100 steps | After 200 |
|:--|--:|--:|
| 68 constants, no network | 0.1725 | 0.1720 |
| medium network, four times the learning rate | 0.1719 | stopped at 150: 0.1721 |
| large network | 0.1709 | 0.1710 |
| medium network, W-cycle from grid 3 (standard recipe: 0.1655) | 0.1640 | stopped |

So after a short training the networks do little more than a few tuned constants. They can learn more than that: trained on three fixed validation windows for 75 steps, the large network cut the predicted iterations by 22%, 5% and 5%, and the medium one by 17%, 4% and 4%. That shows capacity, not generalisation. The large network also costs more to run, about 440 ms per matrix against 170 to 190 ms. The long run therefore trains both sizes on blocks, keeps the one with the lower total time, and continues it on whole layouts.

### The standard box multigrid is now the one to beat

Our box multigrid was rewritten to skip zero weights and to merge the loops of CG. Its iterations did not change. The table compares the old code, the new code and hypre PFMG on 15 validation layouts of 64³. For each layout the three took turns three times, and the fastest turn counts. Each turn solves 4 steps after 3 warm-up steps, scaled to 100 (`results/three/faster-box.md`).

| Conditioner for CG | Iterations per step | ms per iteration | Set-up ms | 100 steps, s |
|:--|--:|--:|--:|--:|
| box, W from grid 3, before | 9.5 | 12.7 | 142 | 12.7 |
| box, W from grid 3, now | 9.5 | 9.2 | 135 | 9.1 |
| hypre PFMG, red-black Gauss-Seidel | 14.0 | 7.1 | 8 | 10.3 |

The new code is faster than PFMG on 13 of the 15 layouts, and by 30% in the geometric mean, mostly because PFMG needs 60 to 80 iterations on fibres. The baseline for the trained network is therefore the new box W-cycle, unless the second machine says otherwise.
