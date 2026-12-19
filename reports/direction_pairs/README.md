# Residual-direction experiment

This directory contains every trial and paired comparison from the verified 5,184-solve CPU experiment. Each of the 1,296 rows in [pairs.csv](pairs.csv) records four starts on one system, horizon and restart setting. It includes failures.

| Factor | Values |
|---|---|
| Operator | Bai/cdde1 through Bai/cdde6 |
| Manufactured solution | 12 Gaussian and 12 sparse draws per operator, seed 20261219 |
| Inference steps | 4, 8, 12 |
| GMRES restart | 20, 50, 100 |
| Starts | Jacobi, forced neural, norm-matched control, scalar line search |

Equal-order matrices share draws. Neither the restart settings nor the multiple horizons are new independent inputs. The forced neural start includes predictions that the timed guard would reject.

## Read a row

- `case`, `rhs_type` and zero-based `rhs_index` identify a system. `horizon` and `restart` identify the experiment.
- `jacobi_*` describes the original Jacobi start. `raw_*` describes the unguarded neural prediction. `oracle_*` describes the control with Jacobi residual direction and neural residual norm. It requires the exact solution. `scalar_*` describes a line search along the Jacobi start.
- `residual_ratio` divides the raw initial residual norm by the Jacobi initial norm. `raw_oracle_delta` subtracts control iterations from neural iterations. Compare only jointly successful solves, and report failures for both arms.

## Main contrast

On Bai/cdde2 at 12 steps and restart 50, the neural residual was smaller than Jacobi’s for all 12 fresh Gaussian solutions. Both the raw and matched starts converged on all twelve. The raw-minus-control iteration differences in RHS order were **44, 21, 51, 10, 45, 45, 68, 64, 69, 60, 51, 55**. Their median was 51. Changing restart to 100 reduced this median to one. Treat other matrix and restart contrasts as exploratory. At 12 steps and restart 50, both arms failed on all 24 Bai/cdde5 cases.

## Provenance

[Settings](settings.json) · [Matrix identifiers](matrices.json) · [Completion record](complete.json) · [Raw trials](trials.csv) · [Policy comparisons](policies.csv)

Run `python3 -I -B -S verify.py` from the repository root. It checks file digests and the complete trial grid, then reconstructs both tables from the four starting vectors' recorded outcomes. Policy comparisons simulate changes in the acceptance rule using already recorded outcomes. They cannot establish runtimes for an alternative guard. See the [reproduction guide](../../REPRODUCING.md).
