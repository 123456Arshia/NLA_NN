Validation layouts 0 to 14, 64 x 64 x 64, one CPU thread, 2026-12-26. Columns: old box W, new box W, hypre PFMG. Fastest of three turns.

| Layout | Pattern | Iterations per step | 100 steps, s |
|--:|:--|:--|:--|
| 0 | spheres | 8.75, 8.75, 11.75 | 14.4, 8.8, 9.0 |
| 1 | fibres | 29.75, 29.75, 69.0 | 41.3, 25.1, 49.4 |
| 2 | laminate | 9.75, 9.75, 29.0 | 11.9, 9.1, 19.9 |
| 3 | grains | 8.75, 8.75, 10.75 | 12.3, 8.5, 8.3 |
| 4 | blobs | 8.5, 8.5, 21.75 | 14.4, 8.9, 15.4 |
| 5 | spheres | 10.0, 10.0, 14.0 | 14.6, 10.1, 10.3 |
| 6 | fibres | 17.75, 17.75, 78.5 | 22.6, 15.1, 53.3 |
| 7 | laminate | 7.5, 7.5, 11.0 | 9.5, 6.3, 7.9 |
| 8 | grains | 10.5, 10.5, 17.0 | 12.3, 9.4, 11.6 |
| 9 | blobs | 10.5, 10.5, 29.0 | 12.7, 9.1, 19.2 |
| 10 | spheres | 6.75, 6.75, 11.25 | 8.5, 6.3, 8.0 |
| 11 | fibres | 26.25, 26.25, 63.5 | 31.4, 23.3, 46.2 |
| 12 | laminate | 8.0, 8.0, 11.0 | 10.2, 7.2, 7.6 |
| 13 | grains | 8.75, 8.75, 12.75 | 11.3, 8.5, 8.9 |
| 14 | blobs | 9.5, 9.5, 11.5 | 13.8, 9.5, 9.1 |

A single run of `compare_hypre` just before gave: PFMG 10.6 s, BoomerAMG (0.25) 19.5 s, box V 11.2 s, box W from grid 3 9.8 s.
