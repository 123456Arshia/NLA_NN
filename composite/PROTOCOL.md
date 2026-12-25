# Protocol: a learned multigrid conditioner for composite materials

Written before the first measured run. The brief is Arshia's. The brief leaves some settings open. Those are marked *chosen* and were fixed by Claude here.

## Question

Can a neural network make conjugate gradient (CG) faster than CG with the best standard multigrid conditioner, in both iterations and total simulation time?

**Yes** means: on the 100-step test simulations, median iterations and median total time are both at least 10% lower than the baseline, and every solve converged.

## Problem

u_t = div(k grad u) + f on the unit square, backward Euler, cell-centred finite volumes with harmonic means. k and the time step are fixed, so A = I + dt L stays the same during a simulation.

| Setting | Value |
|:--|:--|
| Jump in k | log-uniform from 10² to 10⁶. Either phase may be the conducting one. Some layouts have a third material in between |
| Time step | *chosen:* log-uniform from 10⁻³ to 1, in units of side² / largest k |
| Sides | *chosen:* each is held at a temperature or insulated, at random |
| Forcing | *chosen:* two smooth or spot sources and the side temperatures, each oscillating with a period of 20 to 200 steps. This keeps the solution moving, so the previous solution is not trivially exact |
| Tolerance | *chosen:* true relative residual ‖b − Ax‖ / ‖b‖ at most 10⁻⁸, recomputed after every solve and inside the timed region |
| Precision | Float64 in every solver and conditioner. The network itself may run in float32, because its output is only a set of weights |
| Hardware | One CPU thread for everything, network included. No GPU, so no data transfer |

## Data

| Set | Patterns | Grid | Use |
|:--|:--|:--|:--|
| Train | discs, ellipses, laminate, grains, blobs | *chosen:* 128 × 128 windows cut from 256 × 256 layouts | training |
| Validation | the same five | *chosen:* 256 × 256 | tuning the baseline, choosing the guess and the design |
| Test | the same five | 256 × 256 | once, at the end. This set decides the verdict |
| Held-out pattern | *chosen:* mesh (thin crossing strands) | 256 × 256 | once, at the end |
| Held-out size | the same five | *chosen:* 512 × 512 | once, at the end |

Layouts come from separate seed ranges, so no layout is shared.

## Baseline

The fastest, by median total time of 100-step validation simulations, among CG with
geometric multigrid (two kinds: coarse grids by resistances in series, and operator-dependent interpolation with Galerkin coarse grids) and
algebraic multigrid (classical and smoothed aggregation). Each is tuned over sweeps, cycle type, relaxation and its own thresholds. Setup is reused for the whole simulation.
All of them run compiled, inside the same CG loop.

## Measuring

- Every method runs the whole simulation on its own solutions. Total time = setup + network + all CG solves with their checks.
- Warm-up first. Methods take turns. Each test simulation is timed several times, with at least 30 timed runs per method and set. Medians are over simulations, with the 25th to 75th percentile and a 95% bootstrap interval of the median saving.
- Training time is reported separately.
- Failures, if any, are listed.

## Amendments

All were made on validation data, before any test or held-out layout was opened.

1. **The first baseline was flawed, and was repaired.** Its interpolation weights left out the heat lost through held sides. The first round of networks seemed to save about 15% of the iterations, but the learned weights differed from the standard ones almost only beside those sides. Putting the loss into the standard weights ("keeps losses") gave the baseline the whole gain. The baseline was then searched again. First-round results are kept in `results/training/first-round-*.json`, and are not evidence for or against the networks.
2. **One more standard cycle was added to the search:** a W-cycle from the fourth grid down. It won, so it is the baseline.
3. **Networks are timed with compiled input and output code.** The network's choices are the same to within float32 rounding, which a test checks.
4. **Training on whole 256 × 256 layouts was added,** because gains on 128 × 128 windows did not carry over to whole validation layouts.
5. **A design that chooses by trial was added.** It tries the standard and the learned conditioner, each with two W-cycles, on time steps 4 to 7, then keeps the fastest. The two standard cycles chosen the same way, with no network, are reported as an extra reference.
6. **Rule for the final choice, fixed before the last validation run:** among all methods that use a network, take the one with the lowest median total time on validation layouts 0 to 39. Only that one is run on the test and held-out sets, once: 60 test layouts timed twice, 40 mesh layouts and 30 layouts of 512 × 512, all for 100 steps.
7. **After the final runs, the warm-up was corrected.** It had used a small grid, so compilation was still counted in the first layout of each set. Only that layout was timed again, for every method. No median iteration count or median total time changed.
