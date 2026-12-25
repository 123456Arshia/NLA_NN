# Can a network beat CG with the best multigrid on composite materials?

**Verdict: NO, by a narrow margin.** On the 100-step test simulations the best design needs 18.5% fewer iterations but only 9.3% less total time. "Yes" needed at least 10% on both. Every solve converged. The time limit was missed by about 10 ms out of 1,346 ms, which is inside the uncertainty (95% interval 3.6% to 19.9%), so the test neither proves nor rules out a true 10% saving.

The same design passed both thresholds on the two held-out sets. Those do not decide the verdict.

## Final runs, one per set

100 time steps, one CPU thread, float64, true residual ‖b − Ax‖ / ‖b‖ ≤ 10⁻⁸ checked after every solve (largest seen: 9.9 × 10⁻⁹).

| Set | Layouts | Baseline: iterations per step, total ms | Best design: iterations per step, total ms | Fewer iterations | Less time | Failed solves | Break-even | Both ≥ 10%? |
|:--|--:|--:|--:|--:|--:|--:|--:|:--|
| **Test, 256 × 256** | 60, timed twice | 7.58, 1346 (1059 to 2048) | 6.18, 1221 (1095 to 1535) | 18.5% [10.6, 23.5] | **9.3%** [3.6, 19.9] | 0 | 24 steps | **no** |
| Held-out pattern (mesh), 256 × 256 | 40 | 16.54, 3356 (2058 to 6277) | 11.19, 2601 (1650 to 4687) | 32.4% [22.0, 42.4] | 22.5% [2.1, 32.8] | 0 | 6 steps | yes |
| Held-out size, 512 × 512 | 30 | 7.17, 5684 (4507 to 7201) | 5.88, 4953 (4471 to 6496) | 18.0% [5.4, 26.3] | 12.9% [0.4, 17.0] | 0 | 18 steps | yes |

Times are medians with the 25th to 75th percentile. Square brackets are 95% bootstrap intervals over layouts. The break-even count divides the extra time before the first step by the median time saved per step.

- The gain is uneven. The third of test layouts that is hardest for the baseline runs 20% faster, the middle third 10%, and the easiest third 2% slower (geometric means). The design was faster on 41 of 60 test layouts, 31 of 40 mesh layouts and 23 of 30 large ones.
- Part of the iteration saving needs no network. Choosing between two standard cycles by trial saves 8.5% of the iterations on the test set, but no time (−0.7%). Against that reference the design saves 10.9% of iterations and 9.9% of time.

## What is blocking a yes

The network's one run and the second set-up cost about 40 ms per matrix, or 3% of the baseline's time. Without them the time saving would be about 12%. For the same reason a 1000-step simulation should save about 12% (an extrapolation, not a measurement). The next step would be a network that needs under about 25 ms, tested on **new** layouts, because these test layouts are now used up.

## The design

CG with a box multigrid conditioner whose numbers come from a network (99,102 parameters, two small convolutional nets, one for the finest grid and one shared by the coarser grids). For every 2 × 2 block of cells it returns four relaxations (a learned smoother) and factors for the eight interpolation weights (a learned grid transfer). It runs once per matrix. The conditioner is symmetric positive definite for any network output, because relaxations stay between 0 and 2, restriction is the transpose of interpolation, and coarse matrices are Galerkin products. Plain CG therefore stays valid.

Time steps 4 to 7 try the standard and the learned conditioner, each with two cycle types, and the fastest is kept. The learned one was kept on 53 of 60 test layouts, 35 of 40 mesh layouts and 27 of 30 large ones.

## Setting

Problems, data sets and rules are in `PROTOCOL.md`. Set by Claude, not by the brief: tolerance 10⁻⁸, regular grid 256 × 256, larger grid 512 × 512, held-out pattern "mesh". No GPU was used, so there is no data transfer.

**Baseline.** 39 standard conditioners were screened on validation layouts (`results/baseline-screening.md`), then the best four on 100-step simulations (`results/baseline-finalists.md`). Winner: box multigrid with a W-cycle from the fourth grid down. It takes 3 ms to set up. Smoothed aggregation and classical algebraic multigrid took 2.5 and 3.5 times as long in total, although classical needed slightly fewer iterations.

**Starting guess** (30 validation layouts). Extrapolation from the last three solutions won and is used by every method.

| Guess | Iterations per step, median | ms per step |
|:--|--:|--:|
| zero | 12.06 | 21.0 |
| previous solution | 10.98 | 18.6 |
| extrapolated from 2 | 9.26 | 15.7 |
| **extrapolated from 3** | **8.18** | **13.8** |

**Budget:** the most time in ms that a network may use and still finish 10% ahead, by the share of iterations it saves.

| Steps | Baseline ms | saves 10% | saves 15% | saves 20% | saves 30% | saves 50% |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 17 | none | 0 | 1 | 2 | 5 |
| 10 | 142 | none | 7 | 14 | 27 | 55 |
| 100 | 1387 | none | 69 | 138 | 276 | 553 |
| 1000 | 13844 | none | 692 | 1384 | 2768 | 5536 |

**Network starting guess: not tried.** It would run at every step, and one iteration costs 1.7 ms. The guess network from the earlier study took 22 ms on a 64 × 64 grid, so it would have to remove 13 iterations per step, and there are only about 8. Guess-only and combined results are therefore not reported.

## Experiments, all on validation layouts

40 layouts, 256 × 256. Savings are against the baseline of the same run. Single timed runs, so differences of a few percent are noise.

| # | Design | Bottleneck it addressed | Iterations per step | ms per iteration | Network ms | Total ms | Fewer iterations | Less time |
|--:|:--|:--|--:|--:|--:|--:|--:|--:|
| | baseline, first run | | 8.45 | 1.69 | 0 | 1463 | | |
| 1 | settings per grid, medium net | iterations | 8.30 | 1.69 | 34 | 1456 | +1.8% | +0.4% |
| 2 | 30 tuned constants, no net | is a net needed? | 8.53 | 1.69 | 7 | 1459 | −0.9% | +0.2% |
| 3 | learned smoother, medium | iterations | 8.20 | 1.70 | 34 | 1436 | +3.0% | +1.9% |
| 4 | learned grid transfer, medium | iterations | 7.75 | 1.71 | 35 | 1362 | +8.3% | +6.9% |
| 5 | smoother and transfer, medium | iterations | 8.03 | 1.70 | 35 | 1412 | +5.0% | +3.5% |
| 6 | as 5, and heat capacity in the weights, small | network time | 8.45 | 1.70 | 11 | 1459 | 0.0% | +0.2% |
| 7 | as 6, medium | iterations | 8.12 | 1.72 | 35 | 1456 | +3.8% | +0.4% |
| 8 | as 6, large | iterations | 8.40 | 1.71 | 200 | 1681 | +0.6% | −14.9% |
| 9 | weights fitted to slow errors found by probing, no net | iterations | 1.6 to 14 times more | | | not timed | worse | worse |
| | baseline, second run | | 7.75 | 1.72 | 0 | 1500 | | |
| 10 | 4 trained on whole layouts | small training windows | not timed | | | | | |
| 11 | 5 trained on whole layouts, fallback by trial | small training windows, bad layouts | 7.10 | 1.84 | 34 | 1393 | +8.4% | +7.1% |
| 12 | 11 trained longer with more coarse work, no fallback | iterations | 6.43 | 1.97 | 36 | 1319 | +17.1% | +12.0% |
| **13** | **12 with fallback by trial** | bad layouts | 6.85 | 1.87 | 36 | **1266** | +11.6% | **+15.6%** |
| | standard cycles by trial, no net | reference | 7.54 | 1.75 | 0 | 1396 | +2.7% | +6.9% |

Design 13 was picked by a rule written down before the last validation run: the lowest median total time on these 40 layouts. Design 10 was dropped because it did worse than 11 in the training check. Before design 1, compiling the network's inputs and outputs cut the medium network from about 67 to 35 ms.

**Training time, not counted above:** 50 minutes for the final network on 2 to 4 CPU cores (6 + 14 + 31), plus making the training matrices.

## Problems found on the way

- **The first baseline was flawed.** A first round of 12 networks seemed to save about 15% of the iterations. Their weights showed that they had mostly repaired one mistake in our standard multigrid, which ignored heat lost through held sides. The mistake was fixed in the baseline, the search was repeated, and all networks were trained again. In the final network, weights change as much inside the square as beside its sides (0.078 against 0.075 on average).
- **The first warm-up was too small.** Compilation was still counted in the first layout of each set, for all methods. Only that layout was timed again in the three final sets, with identical iteration counts. The original timings are kept in the result files. No median iteration count, median total time or verdict changed.

## Limits

- One training seed. How much the result varies between seeds is unknown.
- 13 designs were compared on the same 40 validation layouts, so the validation savings are likely optimistic. The test set is the fair measure.
- Timings come from one shared cloud machine, and the mesh and 512 × 512 layouts were timed once each.
- The brief's cap of 80 turns was reached, by our count, around the final runs. They were finished because they had already started.

## Reproduce

    python -m composite.budget
    python -m composite.train --data DATA --train 3000 --smallest 4 --output runs/both-try --learn both --rate 0.005 --steps 400 --batch 3 --workers 2
    python -m composite.train --data DATA --window 256 --train 400 --checks 24 --start runs/both-try --output runs/f-both --learn both --rate 0.002 --steps 400 --batch 2 --workers 2
    python -m composite.train --data DATA --window 256 --train 1000 --checks 24 --twice-from 2 --start runs/f-both --output runs/long-both --learn both --rate 0.002 --steps 700 --batch 2 --workers 4
    python -m composite.evaluate --split test --count 60 --repeats 2 --steps 100 --standard-choice --fallback runs/long-both --output composite/results/test.json
    python -m composite.verdict composite/results/test.json --method "long-both or standard, by trial"
    python -m pytest composite heat

All 50 tests passed. Raw results are in `results/`.
