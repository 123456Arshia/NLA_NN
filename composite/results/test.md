test: 60 layouts, 256 x 256, 100 steps, 2 timed runs each
| Method | Iterations per step | ms per iteration | Network ms | Set-up ms | Total ms, median (25th to 75th) | Fewer iterations | Less time | Failed solves |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| baseline | 7.58 | 1.75 | 0.0 | 3.2 | 1346 (1059 to 2048) |  |  | 0 |
| standard, cycle by trial | 6.94 | 1.86 | 0.0 | 3.5 | 1355 (1110 to 1783) | +8.5% [+0.8, +13.9] | -0.7% [-3.9, +7.1] | 0 |
| long-both or standard, by trial | 6.18 | 1.88 | 36.0 | 7.1 | 1221 (1095 to 1535) | +18.5% [+10.6, +23.5] | +9.3% [+3.6, +19.9] | 0 |
