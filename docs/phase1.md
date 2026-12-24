# Phase 1: theory and cheap tests

## Protocol

Frozen on 24 December 2026, before any held-out problem was solved. The commit that adds this section fixes the code, problems and decision rules. Results are added below in later commits.

### What was explored first

The three tuning problems (2D Poisson, anisotropic diffusion, mild lognormal diffusion, 1,600 unknowns each) were used freely to choose the measures. Poisson grids up to 256 × 256 were used to explore the local limits. Break-even code was tried on grids up to 64 × 64.

On the tuning problems:

- For starts available in practice, slow error alone ranked savings about as well as the residual did (mean rank correlation 0.81 against 0.80).
- The best simple measure was the **larger of the preconditioned residual and the slow error**, both relative to a zero start (0.83). We call it the *paired* measure.
- The digits rule with the paired measure had a median error of 0.016 in the saved share.

So H1 already looks weak. The test below was designed knowing that.

### Test 1. Does an error measure beat the residual? (H1)

- **Problems:** eight held-out matrices in [`eval/error_study.py`](../eval/error_study.py): 3D Poisson, strong lognormal diffusion, jumping coefficients in 2D and 3D, elasticity, and three finite-element matrices from PyAMG.
- **Solver:** CG with no, Jacobi, symmetric Gauss–Seidel and multigrid preconditioning.
- **Loads:** rough, smooth and sparse, three seeds each. Twelve practical starts per load, including previous solutions, projection, a coarse solve and a linear map learned from 40 samples.
- **Slow error:** the energy of the error in modes below the geometric mean of the extreme eigenvalues of *M⁻¹A*.
- **Score:** rank correlation between the measure and the saved iterations over the starts of one load, averaged per matrix. Tolerance 10⁻⁸.
- **Decision:** compare the paired measure with the preconditioned residual, the better residual measure on the tuning problems. The interval resamples matrices.
  - Interval includes zero: H1 is dropped.
  - Interval above zero, mean gain below 0.05: H1 is dropped as a headline.
  - Interval above zero, mean gain at least 0.05: H1 is kept.

### Test 2. Does the digits rule hold?

It holds if, for practical starts on the held-out problems at 10⁻⁸, the median error is at most 0.04 and at least 75% of errors are below 0.10. Other tolerances are reported without a pass mark.

### Test 3. Is a local start worth one iteration per hop? (H2)

- **Held-out matrices:** the most accurate 1-, 2- and 4-hop guesses for rough solutions, which know *A* everywhere. Supported if the median saving is at most 1.25 iterations per hop, counting the unknown itself as the first, on every matrix.
- **Growing grids:** the best 7- and 23-hop filters on Poisson grids from 32² to 256², with the most favourable error weighting chosen after the fact. Supported if the saved share falls as the grid grows.

### Test 4. Can wins and losses be predicted? (H4 pilot)

Costs and iteration counts are fitted on 32², 48² and 64² grids, then used to predict 128², 192² and 256². Networks contribute their real running time. Constructed errors stand in for their accuracy, so this tests the rule and not any trained network. The pilot passes if at least 90% of clear cases (more than 10% faster or slower) are predicted correctly. With fewer than ten clear wins or ten clear losses, it is uninformative.

### Reproduce

Install [the extra package](../requirements-research.txt), then run:

```bash
python -m eval.error_study --split heldout --output reports/phase1/heldout.csv
python -m eval.error_analysis reports/phase1/heldout.csv
python -m eval.local_limits --operators poisson_3d lognormal_strong_2d jump_2d jump_3d elasticity_2d airfoil elastic_bar local_dg --hops 1 2 4
python -m eval.local_limits --typical --grids 32 64 128 256 --hops 7 23
python -m eval.break_even --fit 32 48 64 --test 128 192 256 --tolerances 1e-4 1e-6 1e-8
```

## Results

The held-out problems were run once, on 24 December 2026, with the code frozen in commit `a7e17d6`. All 7,488 solves reached the tolerance. Data are in [`reports/phase1/`](../reports/phase1/).

| Test | Outcome |
|:--|:--|
| 1. An error measure beats the residual (H1) | **No. H1 is dropped** |
| 2. The digits rule holds | **Yes**, but the pass mark was too easy (below) |
| 3. A local start is worth about one iteration per hop (H2) | **Six of eight matrices.** Failed as frozen, because every matrix had to pass |
| 4. Wins and losses can be predicted (H4 pilot) | **Passed as frozen, but the test was too easy to count** (below) |

### Test 1. No single error measure is clearly better than the residual

The paired measure ranked practical starts at 0.840 against 0.822 for the preconditioned residual. The mean gain was 0.018, with a 95% interval of −0.005 to 0.040. It was worse on two of the eight matrices. Slow error alone scored 0.802, below both residual measures.

The pilot in the plan removed slow error exactly and saved 88% of iterations. That contrast is real but artificial. Practical starts rarely shrink slow error without also shrinking the residual, so either number ranks them about equally well.

### Test 2. Digits gained over digits required

Predicted against actual share of iterations saved, median over held-out problems at 10⁻⁸:

| Start | Rule with the residual only | Rule with the paired measure | Actual |
|:--|--:|--:|--:|
| 12 Jacobi sweeps | 0.095 | 0.007 | 0.029 |
| Best 4-hop local guess | 0.051 | 0.013 | 0.037 |
| 10 earlier CG iterations | 0.226 | 0.106 | 0.092 |
| Previous solution | 0.095 | 0.089 | 0.066 |
| Extrapolation from two solutions | 0.176 | 0.170 | 0.134 |
| Projection onto eight solutions | 0.888 | 0.892 | 0.962 |

- The median error was 0.022, and 88% of errors were below 0.10. At 10⁻⁴ these were 0.038 and 71%.
- **The pass mark was too easy.** Most practical starts save little, so always predicting *no saving* gives a median error of 0.040 and gets 72% within 0.10. We noticed this only after seeing the results. Among the 1,388 starts that saved more than 5%, the rule's median error was 0.045 against 0.139 for predicting no saving, so it does carry information.
- **Digits gained by smoothing barely count.** Sweeps, local guesses and a few CG iterations cut the residual without touching slow error. The residual alone overstates their value by 1.4 to 3.3 times in the table above.
- **Smooth loads are harder.** There, 19% of practical starts *cost* iterations, against 8% for rough loads and 2% for sparse ones. Previous solutions saved about two-thirds of the predicted amount.

### Test 3. One hop, one iteration

| Held-out matrix | Median iterations saved with 1 / 2 / 4 hops | Per hop | Widest distance in the graph |
|:--|:--|:--|--:|
| 3D Poisson | 2 / 3 / 5 | 1.0 | 33 |
| Strong lognormal | 2 / 3 / 5 | 1.0 | 82 |
| 2D jumps | 2 / 3 / 4 | 0.8–1.0 | 80 |
| 3D jumps | 2 / 3 / 6 | 1.0–1.2 | 33 |
| 2D elasticity | 2 / 3 / 6 | 1.0–1.2 | 27 |
| Airfoil | 2 / 3 / 5 | 1.0 | 17 |
| Elastic bar | 2 / 4 / 10 | **1.0–2.0** | 7 |
| Discontinuous Galerkin | 7 / 15 / 41 | **3.5–8.2** | 10 |

Distances are measured from the first unknown. The two exceptions are small meshes where four hops already see 81% and 46% of all unknowns, so those guesses are hardly local. That is an explanation found afterwards, and it does not fully account for the 3.5 per hop at a single hop. Larger meshes of the same kinds should settle it. Switching to block Jacobi did not remove the effect.

On growing Poisson grids, the most favourable filters saved:

| Grid | 7 hops, rough | 23 hops, rough | 7 hops, smooth | 23 hops, smooth |
|--:|--:|--:|--:|--:|
| 32² | 9 of 93 (9.7%) | 23 (24.7%) | 2 of 101 (2.0%) | 10 (9.9%) |
| 64² | 8 of 174 (4.6%) | 25 (14.4%) | 7 of 202 (3.5%) | 8 (4.0%) |
| 128² | 8 of 317 (2.5%) | 25 (7.9%) | 8 of 403 (2.0%) | 6 (1.5%) |
| 256² | 8 of 551 (1.5%) | 25 (4.5%) | 8 of 814 (1.0%) | 19 (2.3%) |

The saved share falls at every step for rough loads. For smooth loads it falls from the smallest grid to the largest, but not at every step.

**Worst case.** [Theorem 2](theory.md) gives a hard limit for particular loads. On a 256² grid with a load at one corner, CG from zero takes 628 iterations. No 7-hop start can need fewer than 498, and no 23-hop start fewer than 482, whatever its training.

### Test 4. The break-even pass is not informative

The rule got 76 of 77 clear cases right, with 12 wins and 65 losses. That meets the frozen mark, but we do not count it as support for H4:

- **A trivial rule does as well.** "Only the free start wins" also gets 76 of 77. Eleven of the 12 wins were the previous solution, which costs nothing to make.
- **The one network win was the one mistake.** On the 256² grid at 10⁻⁴, the operator network with 0.5% error took 0.86 of the baseline time. The rule predicted 2.35.
- **The cost fit was poor for operator networks.** It overestimated their total time about 2.5-fold, because their fixed cost dominates on the small grids used for fitting.

A fair test needs many cases close to break-even, larger grids, and a fit that includes at least one large size. It also needs trained networks.

The measured times are still useful (one CPU thread, Jacobi-CG, no trained networks):

| Start | Time relative to a zero start, 128² | 192² | 256² |
|:--|--:|--:|--:|
| Graph network, width 8, best possible 7-hop guess | 1.73–2.22 | 1.82–2.15 | 1.76–2.05 |
| Graph network, width 128, same guess | 22.5–36.9 | 19.7–28.0 | 14.4–20.4 |
| Operator network, 5% error | 1.48–1.71 | 1.16–1.22 | 1.00–1.09 |
| Operator network, 0.5% error | 1.44–1.62 | 1.02–1.11 | 0.86–0.95 |
| Previous solution, 5% error | 0.86–1.02 | 0.86–0.93 | 0.85–0.97 |

Ranges cover the tolerances 10⁻⁴, 10⁻⁶ and 10⁻⁸. With multigrid, no network start won at any size.

**One message-passing step cost as much as 2,175 to 2,834 CG iterations at width 128, and 75 to 156 at width 8.** It can save about two. For a single solve on these problems, no amount of training closes that gap.

## What this changes

- **H1 is dropped** and leaves the paper as a headline.
- **The digits rule is not ours.** After the tests we found it in [Sun et al. (2026)](https://arxiv.org/abs/2607.17318), and as a bound in [Cao and Song (2026)](https://arxiv.org/abs/2611.14574), who credit [Wang et al. (2026)](https://arxiv.org/abs/2601.03086) for the underlying argument. Sun et al.'s own table shows it can fail: at 10⁻⁴ it predicts that plain CG saves 42%, and they measured 4%. What we can add is a broad test of when it holds, and the finding that digits gained by smoothing barely count.
- **The limits on local starts are the strongest result so far.** We have not found them stated for arbitrary trained starts.
- **Phase 2 should put its effort into networks that see the whole domain.** The local graph network stays as the test of the predicted failure.
- **H4 needs a harder test**, designed around cases close to break-even.
