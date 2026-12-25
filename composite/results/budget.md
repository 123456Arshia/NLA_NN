| Starting guess | Iterations per step, median | mean | ms per step, median |
|:--|--:|--:|--:|
| zero | 15.00 | 17.35 | 45.7 |
| previous solution | 12.55 | 15.46 | 24.7 |
| extrapolated from 2 | 11.45 | 13.78 | 23.5 |
| extrapolated from 3 | 10.60 | 12.11 | 20.6 |

Best guess: extrapolated from 3. Baseline: 2.8 ms set-up, then 20.6 ms and 10.6 iterations per step.

Most time in ms that one network run may take and still finish 10% ahead, by the share of iterations it saves:

| Steps | Baseline ms | saves 10% | saves 15% | saves 20% | saves 30% | saves 50% | any network, at one iteration per step |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 23 | none | 1 | 2 | 4 | 8 | 16 |
| 10 | 209 | none | 10 | 20 | 41 | 82 | 166 |
| 100 | 2064 | none | 103 | 206 | 412 | 824 | 1661 |
| 1000 | 20619 | none | 1031 | 2061 | 4123 | 8246 | 16610 |

A guess network runs at every step, so it must cost less than the iterations it removes: 1.9 ms for each one.
