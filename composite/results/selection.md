val: 40 layouts, 256 x 256, 40 steps scaled to 100, 1 timed runs each
| Method | Iterations per step | ms per iteration | Network ms | Set-up ms | Total ms, median (25th to 75th) | Fewer iterations | Less time | Failed solves |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| baseline | 7.75 | 1.72 | 0.0 | 3.2 | 1500 (1178 to 2252) |  |  | 0 |
| box, keeps losses, W from grid 3, relax 1.0 | 7.17 | 1.95 | 0.0 | 3.2 | 1562 (1187 to 2123) | +7.4% [+2.2, +14.2] | -4.2% [-10.9, +7.1] | 0 |
| long-both | 6.43 | 1.97 | 35.9 | 4.0 | 1319 (1148 to 1869) | +17.1% [+10.8, +25.8] | +12.0% [-2.3, +18.8] | 0 |
| standard, cycle by trial | 7.54 | 1.75 | 0.0 | 3.6 | 1396 (1121 to 2343) | +2.7% [+0.0, +7.8] | +6.9% [-1.7, +17.0] | 0 |
| f-both or standard, by trial | 7.10 | 1.84 | 34.0 | 7.5 | 1393 (1133 to 2100) | +8.4% [+2.1, +15.2] | +7.1% [-0.7, +18.3] | 0 |
| long-both or standard, by trial | 6.85 | 1.87 | 36.1 | 7.2 | 1266 (1129 to 2087) | +11.6% [+5.2, +20.7] | +15.6% [+1.7, +22.0] | 0 |
