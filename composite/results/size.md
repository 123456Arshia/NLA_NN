size: 30 layouts, 512 x 512, 100 steps, 1 timed runs each
| Method | Iterations per step | ms per iteration | Network ms | Set-up ms | Total ms, median (25th to 75th) | Fewer iterations | Less time | Failed solves |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| baseline | 7.17 | 7.52 | 0.0 | 12.4 | 5684 (4507 to 7201) |  |  | 0 |
| standard, cycle by trial | 7.03 | 7.98 | 0.0 | 14.1 | 5589 (4528 to 6371) | +2.0% [+0.0, +12.6] | +1.7% [-3.8, +7.4] | 0 |
| long-both or standard, by trial | 5.88 | 8.07 | 147.3 | 27.3 | 4953 (4471 to 6496) | +18.0% [+5.4, +26.3] | +12.9% [+0.4, +17.0] | 0 |
