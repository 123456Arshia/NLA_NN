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
