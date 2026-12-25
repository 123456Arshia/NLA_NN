180 validation equations, 540 systems. 0 solves failed the final check.

### Tolerance 1e-02: mean Jacobi-CG iterations

| Starting guess | Easy | Medium | Hard |
|:--|--:|--:|--:|
| Zero | 18.5 | 52.9 | 92.1 |
| Previous temperature | 11.2 | 32.4 | 41.1 |
| Extrapolated from two steps | 10.4 | 34.8 | 58.3 |
| Previous + 12 Jacobi sweeps | 4.4 | 23.8 | 37.0 |
| Previous + POD, 64 patterns | 6.8 | 17.9 | 35.0 |
| Network with 1 direction | 1.0 | 9.2 | 28.8 |
| Network with 4 directions | 0.6 | 7.3 | 25.8 |
| *Saved by network with 1 direction against the best other guess, 95% interval* | +3.4 [+2.4, +4.5] vs sweeps | +8.7 [+6.3, +11.2] vs pod | +6.2 [+3.0, +9.8] vs pod |
| *Saved by network with 4 directions against the best other guess, 95% interval* | +3.8 [+2.6, +5.0] vs sweeps | +10.6 [+8.1, +13.5] vs pod | +9.2 [+5.3, +13.7] vs pod |

### Tolerance 1e-02: mean total time in ms, one CPU thread

| Method | Easy | Medium | Hard |
|:--|--:|--:|--:|
| Zero | 0.44 | 1.25 | 2.25 |
| Previous temperature | 0.28 | 0.78 | 1.04 |
| Extrapolated from two steps | 0.26 | 0.82 | 1.44 |
| Previous + 12 Jacobi sweeps | 0.32 | 0.78 | 1.15 |
| Previous + POD, 64 patterns | 2.06 | 2.38 | 2.89 |
| Network with 1 direction | 7.24 | 7.67 | 8.45 |
| Network with 4 directions | 7.22 | 7.70 | 8.43 |
| Multigrid-CG from previous, new setup | 5.19 | 5.22 | 5.23 |
| Sparse Cholesky, reused while the matrix is fixed | 1.90 | 1.56 | 1.21 |

### Tolerance 1e-04: mean Jacobi-CG iterations

| Starting guess | Easy | Medium | Hard |
|:--|--:|--:|--:|
| Zero | 35.9 | 101.4 | 209.0 |
| Previous temperature | 29.2 | 82.7 | 134.4 |
| Extrapolated from two steps | 28.3 | 84.5 | 152.1 |
| Previous + 12 Jacobi sweeps | 19.9 | 71.8 | 124.5 |
| Previous + POD, 64 patterns | 24.4 | 65.6 | 129.2 |
| Network with 1 direction | 15.9 | 51.3 | 114.2 |
| Network with 4 directions | 13.6 | 45.9 | 109.3 |
| *Saved by network with 1 direction against the best other guess, 95% interval* | +3.9 [+2.6, +5.3] vs sweeps | +14.3 [+11.5, +17.1] vs pod | +10.3 [+3.9, +16.4] vs sweeps |
| *Saved by network with 4 directions against the best other guess, 95% interval* | +6.2 [+4.6, +8.1] vs sweeps | +19.7 [+16.3, +23.0] vs pod | +15.2 [+8.5, +21.8] vs sweeps |

### Tolerance 1e-04: mean total time in ms, one CPU thread

| Method | Easy | Medium | Hard |
|:--|--:|--:|--:|
| Zero | 0.83 | 2.38 | 5.03 |
| Previous temperature | 0.69 | 1.95 | 3.31 |
| Extrapolated from two steps | 0.67 | 1.97 | 3.70 |
| Previous + 12 Jacobi sweeps | 0.68 | 1.90 | 3.32 |
| Previous + POD, 64 patterns | 2.51 | 3.56 | 5.18 |
| Network with 1 direction | 7.64 | 8.73 | 10.55 |
| Network with 4 directions | 7.57 | 8.68 | 10.48 |
| Multigrid-CG from previous, new setup | 5.64 | 5.85 | 6.08 |
| Sparse Cholesky, reused while the matrix is fixed | 1.90 | 1.56 | 1.21 |

### Tolerance 1e-06: mean Jacobi-CG iterations

| Starting guess | Easy | Medium | Hard |
|:--|--:|--:|--:|
| Zero | 52.7 | 144.5 | 281.8 |
| Previous temperature | 46.3 | 127.0 | 228.7 |
| Extrapolated from two steps | 45.5 | 130.3 | 246.1 |
| Previous + 12 Jacobi sweeps | 36.0 | 115.9 | 218.0 |
| Previous + POD, 64 patterns | 42.0 | 115.2 | 228.8 |
| Network with 1 direction | 33.6 | 100.7 | 216.6 |
| Network with 4 directions | 31.4 | 95.6 | 211.4 |
| *Saved by network with 1 direction against the best other guess, 95% interval* | +2.4 [+1.2, +3.7] vs sweeps | +14.5 [+12.2, +16.9] vs pod | +1.5 [-3.6, +6.5] vs sweeps |
| *Saved by network with 4 directions against the best other guess, 95% interval* | +4.5 [+3.0, +6.2] vs sweeps | +19.6 [+16.8, +22.5] vs pod | +6.7 [+1.3, +12.2] vs sweeps |

### Tolerance 1e-06: mean total time in ms, one CPU thread

| Method | Easy | Medium | Hard |
|:--|--:|--:|--:|
| Zero | 1.22 | 3.37 | 6.74 |
| Previous temperature | 1.08 | 3.00 | 5.57 |
| Extrapolated from two steps | 1.06 | 3.02 | 5.95 |
| Previous + 12 Jacobi sweeps | 1.04 | 2.92 | 5.57 |
| Previous + POD, 64 patterns | 2.96 | 4.77 | 7.58 |
| Network with 1 direction | 8.10 | 9.96 | 13.05 |
| Network with 4 directions | 8.03 | 9.92 | 12.97 |
| Multigrid-CG from previous, new setup | 6.17 | 6.48 | 7.03 |
| Sparse Cholesky, reused while the matrix is fixed | 1.90 | 1.56 | 1.21 |
