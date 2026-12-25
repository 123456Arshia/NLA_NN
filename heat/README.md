# A learned starting guess for the heat equation

Each implicit time step of a heat equation is a sparse system **A x = b**, where x is the next temperature. Conjugate gradient (CG) can start from the previous temperature. The network here predicts a correction to it, so CG starts closer to the answer.

## The network

```
matrix A                ─►  matrix branch (nonlinear)  ──┐ sets the strengths, on 5 grid levels
                                                         ▼
r = b − A · previous    ─►  residual branch (linear U-Net)  ─►  4 directions V  ─►  tiny 4 × 4 solve  ─►  guess = previous + V c
```

- **It sees the whole square.** The U-Net halves the grid four times, so heat far away can affect the correction.
- **It sees the matrix, not the physics.** Its inputs are A, scaled to have no units, and the residual r.
- **It proposes directions, and a tiny exact solve mixes them.** The mix has the lowest energy error those directions allow.

Some properties hold for any weights, trained or not, and are tested: the guess is never worse than the previous temperature in the energy norm, changing units does not change the answer, flipping the sign of r flips the correction, and a zero r gives a zero correction.

Training minimises the logarithm of the energy error, because each tenfold drop saves about the same number of CG iterations.

## The equations

Every equation is a random 6-step simulation on a 64 × 64 grid. It draws its own material, time step, heat source, starting temperature, and behaviour at each side (fixed temperature, losing heat to the air, or insulated).

| Family | What varies |
|:--|:--|
| `uniform`, `smooth`, `two_materials`, `layers`, `inclusions`, `channels`, `directional` | The material. The matrix is the same at every step |
| `temperature`, `melting`, `moving` | The material changes over time, so the matrix changes at every step |

**Difficulty is measured.** It is the number of Jacobi-CG iterations for the first step from a zero start, at a relative residual of 10⁻⁶. The limits were set on 300 separate tuning equations.

| Easy | Medium | Hard |
|:--|:--|:--|
| up to 100 | 101 to 200 | more than 200 |

Each group has the same number of equations. Training, validation and test equations never overlap, and the test equations have not been used.

## Pilot result

A small network (width 16, 660,000 weights) was trained for 3,000 steps on 2,100 equations, in 22 minutes on two CPU threads. These are mean Jacobi-CG iterations at a tolerance of 10⁻⁴ on 180 validation equations:

| Starting guess | Easy | Medium | Hard |
|:--|--:|--:|--:|
| Zero | 35.9 | 101.4 | 209.0 |
| Previous temperature | 29.2 | 82.7 | 134.4 |
| Previous + 12 Jacobi sweeps | 19.9 | 71.8 | 124.5 |
| Previous + POD, 64 patterns | 24.4 | 65.6 | 129.2 |
| **Network** | **13.6** | **45.9** | **109.3** |

- **Fewer iterations: yes.** The network beat the best other guess in every group at 10⁻², 10⁻⁴ and 10⁻⁶, with 95% intervals above zero.
- **Less total time: no.** The network takes about 7 ms on one CPU thread, and a whole CG solve on this grid takes 0.7 to 3.3 ms from the previous temperature at 10⁻⁴. A reused sparse Cholesky factorisation takes 1.2 to 1.9 ms.
- **Four directions beat one.** The median energy error left on easy, medium and hard was 1.2%, 2.7% and 16% with four, and 2.0%, 4.4% and 20% with one.
- **The memory test nearly passed.** After 800 steps on ten systems, the easy and medium ones were at 0.4% error, but the hard ones were still at 9%.

[All tables](results/pilot.md)

**Limits.** This is one random start. The validation equations also chose the saved checkpoint and the number of directions, so the numbers are slightly optimistic. Only one grid size was tested, and no GPU.

## Use

Full training: open [the Colab notebook](https://colab.research.google.com/github/123456Arshia/NLA_NN/blob/claude/project-thread-lz48nu/notebooks/Heat_Warm_Start_Colab.ipynb). Or, from the repository root:

```bash
pip install torch numpy scipy pyamg cvxopt
python -m unittest heat.test_heat
python -m heat.dataset --output data/heat --train 700 --val 60
python -m heat.train --data data/heat --output runs/pilot --width 16 --steps 3000 --every 250
python -m heat.evaluate --data data/heat --runs runs/pilot --output runs/report
```

`solvers.py` is copied from the win test in `study/` on the branch `claude/project-thread-gt74ib`.
