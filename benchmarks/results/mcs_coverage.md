# MCS coverage

Hansen-Lunde-Nason (2011) model confidence set, alpha=0.05, 400 sims/scenario, 400 bootstrap reps, n=250 loss observations per model, seed=2026. Losses ~ N(mu_k, 1) iid; true best model = argmin mu_k.

| scenario | mu | true best in MCS (fraction) | mean MCS size |
|----------|----|-----------------------------|----------------|
| 4 models, well separated | [0.0, 0.3, 0.6, 0.9] | 1.000 | 1.08 |
| 4 models, tight cluster | [0.0, 0.05, 0.1, 0.15] | 1.000 | 3.75 |
| 6 models, mixed | [0.0, 0.05, 0.2, 0.4, 0.6, 0.8] | 0.995 | 2.48 |

Interpretation: coverage should land at or above `1 - alpha = 0.95`. Mean MCS size shrinks toward 1 as the spread between models grows and toward K as the spread shrinks.
