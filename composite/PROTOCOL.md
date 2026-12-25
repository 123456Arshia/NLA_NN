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
