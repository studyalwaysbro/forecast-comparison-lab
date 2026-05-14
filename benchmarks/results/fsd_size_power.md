# FSD size + power + break localization

Monte-Carlo at alpha=0.05, 200 sims/cell, 200 stationary-bootstrap reps, seed=2026. Null: d_t ~ N(0,1) iid. Alt: piecewise mean shift of `effect` at n/2.

| n | effect | empirical rejection | mean break-localization error (fraction of n) |
|---|--------|---------------------|------------------------------------------------|
| 120 | 0.00 | 0.055 | n/a (null) |
| 120 | 0.50 | 0.595 | 0.1008 |
| 120 | 1.00 | 0.990 | 0.0300 |
| 240 | 0.00 | 0.035 | n/a (null) |
| 240 | 0.50 | 0.875 | 0.0531 |
| 240 | 1.00 | 1.000 | 0.0151 |

Interpretation: `effect=0` rows are size — should land near 0.05. Other rows are power and should rise with both `n` and `effect`. Localization error is the average absolute distance between the estimated break and the true break, normalized by `n`. Lower is better.
