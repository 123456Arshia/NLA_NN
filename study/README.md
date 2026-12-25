# Can a perfect network win?

**Under the rule fixed in advance, no.** With a 1% error left in the guess, no case at tolerances of 10⁻⁴, 10⁻⁶ or 10⁻⁸ leaves enough time to run even a very small U-Net. No network was trained. The guess was the true solution plus a known error.

![Time budget of a network](results/budget.png)

One load per matrix, one CPU thread. The budget is the longest a network may take and still finish at least 10% ahead of the best baseline. Each point is the worse of two error shapes, proportional and smooth. Bars are 95% intervals over 5 to 10 matrices. Points in the grey band are negative budgets, all drawn at one height.

## What decides it

- **Repeated solves rule it out.** With 10 or 100 loads per matrix, the small U-Net fits the budget nowhere: not at any tolerance, error size, error shape or problem tested. After its setup, sparse Cholesky takes about 10 ms per load at 65,025 unknowns in 2D, against 32 ms for the U-Net alone.
- **At 10⁻², a 0.1% guess wins in 2D.** It already meets the tolerance, so the network replaces the solver. For errors proportional to the solution, almost every 2D size needs about 0.9% error or less.
- **At 10⁻⁴ in 3D, the network is too slow.** With 1% error it would need to be about 6, 4 and 2 times as fast as the small U-Net at 29,791, 103,823 and 250,047 unknowns. The gap closes as size grows, so larger 3D problems are open.
- **The kind of error matters as much as its size.** If the 1% that remains is purely rough, one load per matrix at 10⁻⁴ passes in 7 of 12 cases. CG removes rough error quickly. The rule did not count this, because nobody knows yet what error a trained network leaves.

## Iterations saved, average over all cases

| Error left, proportional to the solution | 10⁻² | 10⁻⁴ | 10⁻⁶ | 10⁻⁸ |
|:--|--:|--:|--:|--:|
| Jacobi-CG, 10% | 28% | 14% | 10% | 7% |
| Jacobi-CG, 1% | 69% | 30% | 20% | 15% |
| Jacobi-CG, 0.1% | 100% | 50% | 31% | 23% |

These savings are smaller than the usual rule of thumb at the tight tolerances (25% for 1% error at 10⁻⁸). At 10⁻⁸, 12 Jacobi sweeps saved 3%, POD 3%, and the previous solution 15% when the load had changed by 1%.

## The old pilot

- Its tolerance was 10⁻⁸. The archive does not state this for the timing table, but the iteration counts published beside it reproduce only at 10⁻⁸: 313 iterations exactly, and a 16% saving from a tenfold smaller error, against 17% published. At 10⁻⁶ they would be about 200 and 50%.
- Its 106 ms for multigrid includes setup.
- The baselines here are stronger. On the same Poisson size and tolerance, sparse Cholesky took 99 ms in total, multigrid-CG 115 ms and Jacobi-CG 445 ms on this machine.

## Limits

- One CPU thread on a shared cloud machine. A GPU speeds up networks and solvers by different amounts, so it could move these results either way.
- Totals for 10 and 100 loads are setup plus that many times one measured solve.
- The U-Net has random weights, no normalisation and full resolution. A network on a coarser grid would be cheaper.
- At 261,121 unknowns, Jacobi-CG was timed once per guess, and there are only five matrices, as at 250,047 in 3D.
- On these regular grids, special solvers such as geometric multigrid would be faster still.
- Smooth random loads only. Training time is not counted.

## Files and use

| File | Purpose |
|:--|:--|
| [PROTOCOL.md](PROTOCOL.md) | Settings and decision rule, committed before the measured run |
| `problems.py`, `solvers.py`, `network_cost.py` | Matrices and splits, baselines and guesses, U-Net timing |
| `run.py`, `analyse.py`, `figure.py` | Measure, compute budgets, draw |
| `results/raw/`, `results/budgets.csv` | Every timing, and every budget |

```bash
pip install -r requirements.txt
python -m unittest test_study
python run.py --output results/raw      # about 75 minutes, skips finished cases
python analyse.py results/raw --output results
python figure.py results/budgets.csv --output results/budget.png
```
