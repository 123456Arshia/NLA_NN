# Protocol: can a perfect network win?

Fixed on 25 December 2026, before the measured run. No network is trained.

The values come from the draft study rules. Most were suggested by Claude and are defaults, not values Arshia has confirmed.

## Question

Give the solver the true solution plus a known error. How little time may a network take to produce that guess and still win?

## Settings

| Item | Value |
|:--|:--|
| Matrices | Poisson in 2D, then diffusion with smooth or two-valued coefficients in 2D (127², 255², 511²), and smooth coefficients in 3D (31³, 47³, 63³). Validation split only. The test split stays closed |
| Matrices per case | 10, 8 and 5 in 2D, and 8, 8 and 5 in 3D, from small to large. Poisson has one matrix per size, so its repeats are loads |
| Loads | Smooth random fields, one per matrix |
| Tolerances | 10⁻⁴, 10⁻⁶ and 10⁻⁸, relative to ‖b‖. 10⁻² is exploratory |
| Loads per matrix, R | 1, 10 and 100. Setup is counted once. Totals are setup + R × one solve |
| Baseline guesses | Zero, 12 Jacobi sweeps, POD (64 patterns from 100 solutions of 50 training matrices), and the previous solution when loads change by 10% or 1% |
| Baseline solvers | Jacobi-CG, classical algebraic multigrid-CG (PyAMG), sparse Cholesky (CHOLMOD in 2D, PARDISO in both) |
| Guess error | 10%, 1% and 0.1% of the solution, in the energy norm |
| Error shapes | Proportional to the solution, smooth random, and rough random |
| Verification | b − Ax is recomputed after every solve, and its time is counted |
| Timing | One thread on one machine, nothing else running. Median of 5 to 10 runs after a warm-up run. Jacobi-CG gets 5, 3 and 1 runs from small to large in 2D, and 5, 5 and 3 in 3D. 3D factorisations are timed once |
| Network cost | A real U-Net with random weights, width 8 or 16, run with ONNX Runtime on the same thread |

3D is an addition to the plan. Direct solvers scale worse there, so it is the kindest setting for a learned guess that this test can include.

## Budget

For each matrix, with *T* the total of the best baseline for that case (chosen by its mean over matrices):

> budget per guess = (0.9 *T* − setup) / R − solve time from the guess − verification

The 0.9 is the 10% win margin. The guess may use Jacobi-CG or multigrid-CG, whichever leaves more. A network that takes longer than the budget cannot win. A negative budget means that even a free network loses.

## Decision

A case is **possible** if, with 1% error, the lower end of the 95% interval of the budget (bootstrap over matrices) is above the measured time of the width-8 U-Net, for both proportional and smooth errors.

- At least one possible case at 10⁻⁴, 10⁻⁶ or 10⁻⁸: training may go ahead, on those cases only.
- None: stop, as the plan says, and change the problem.

Results at 0.1% and 10% error and at 10⁻² are reported but do not decide.

## What was seen before this was fixed

The pipeline was tried on the first one or two validation matrices of three small cases (`smooth_2d-127`, `jump_2d-127`, `smooth_3d-31`). Solver choices came from separate tuning matrices. The old pilot's numbers were also known.
