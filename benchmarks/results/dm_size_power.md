# DM size + power

Monte-Carlo at alpha=0.05, 2000 sims/cell, seed=2026. Loss A = N(delta, 1) iid, Loss B = 0.

| n | delta | empirical rejection rate |
|---|-------|--------------------------|
| 50 | 0.00 | 0.0455 |
| 50 | 0.05 | 0.0615 |
| 50 | 0.10 | 0.1050 |
| 50 | 0.25 | 0.4030 |
| 50 | 0.50 | 0.9260 |
| 200 | 0.00 | 0.0485 |
| 200 | 0.05 | 0.1100 |
| 200 | 0.10 | 0.2910 |
| 200 | 0.25 | 0.9430 |
| 200 | 0.50 | 1.0000 |
| 800 | 0.00 | 0.0440 |
| 800 | 0.05 | 0.2915 |
| 800 | 0.10 | 0.7975 |
| 800 | 0.25 | 1.0000 |
| 800 | 0.50 | 1.0000 |

Interpretation: the `delta=0` rows should land near 0.05 (nominal size). Power should rise monotonically with `delta` and `n`.
