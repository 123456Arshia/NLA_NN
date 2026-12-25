| Starting guess | Iterations per step, median | mean | ms per step, median |
|:--|--:|--:|--:|
| zero | 12.06 | 15.02 | 21.0 |
| previous solution | 10.98 | 13.48 | 18.6 |
| extrapolated from 2 | 9.26 | 11.94 | 15.7 |
| extrapolated from 3 | 8.18 | 10.68 | 13.8 |

Best guess: extrapolated from 3. Baseline: 3.4 ms set-up, then 13.8 ms and 8.2 iterations per step.

Most time in ms that one network run may take and still finish 10% ahead, by the share of iterations it saves:

| Steps | Baseline ms | saves 10% | saves 15% | saves 20% | saves 30% | saves 50% | any network, at one iteration per step |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 17 | none | 0 | 1 | 2 | 5 | 10 |
| 10 | 142 | none | 7 | 14 | 27 | 55 | 107 |
| 100 | 1387 | none | 69 | 138 | 276 | 553 | 1076 |
| 1000 | 13844 | none | 692 | 1384 | 2768 | 5536 | 10764 |

A guess network runs at every step, so it must cost less than the iterations it removes: 1.7 ms for each one.
