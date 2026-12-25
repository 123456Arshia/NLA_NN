pattern: 40 layouts, 256 x 256, 100 steps, 1 timed runs each
| Method | Iterations per step | ms per iteration | Network ms | Set-up ms | Total ms, median (25th to 75th) | Fewer iterations | Less time | Failed solves |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| baseline | 16.54 | 1.75 | 0.0 | 3.3 | 3356 (2058 to 6277) |  |  | 0 |
| standard, cycle by trial | 15.80 | 1.91 | 0.0 | 3.9 | 3376 (2026 to 6117) | +4.4% [+0.0, +18.1] | -0.6% [-16.4, +7.8] | 0 |
| long-both or standard, by trial | 11.19 | 1.97 | 36.3 | 7.4 | 2601 (1650 to 4687) | +32.4% [+22.0, +42.4] | +22.5% [+2.1, +32.8] | 0 |
