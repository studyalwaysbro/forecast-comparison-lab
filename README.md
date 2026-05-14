# forecast-compare

Statistical comparison of forecasting models, with the inference machinery
that most "we beat the baseline" claims quietly skip.

This package implements the small set of tests you actually need to compare
two forecasts on the same target series:

| Tool | Purpose |
| --- | --- |
| `dm_test` | Diebold-Mariano test for equal predictive accuracy, with the Harvey-Leybourne-Newbold (1997) small-sample correction |
| `newey_west_var` | Newey-West HAC long-run variance for serially correlated loss differentials |
| `paired_bootstrap_ci` | IID paired bootstrap CI on the mean loss difference |
| `cluster_bootstrap_ci` | Block / cluster bootstrap that resamples whole groups (days, panel units) to preserve within-group dependence |
| `bh_fdr` | Benjamini-Hochberg FDR correction for families of comparisons |
| `loss` | Common per-observation loss functions (squared, absolute, quantile, log loss, 0/1) |

## Why this exists

Comparing two forecasting models is an exercise in *inference*, not in
sorting accuracy numbers. Two failure modes are everywhere:

1. **Serial correlation in the loss differential** breaks naive paired
   t-tests. The Diebold-Mariano test with HAC variance fixes this; the HLN
   small-sample correction matters for typical out-of-sample windows.
2. **Multiplicity.** If you compare K models on the same metric (or one
   model on K metrics), some "p < 0.05" results will be noise. BH-FDR is
   the practical default.

This package keeps the surface small, the docstrings citation-heavy, and
the tests check both the statistical claims (e.g. AR(1) variance inflation)
and the textbook BH-1995 example.

## Install

```bash
pip install forecast-compare
# with the example notebooks
pip install "forecast-compare[examples]"
```

Requires Python 3.10+. Runtime deps are `numpy` and `scipy` only.

## Quick start

```python
import numpy as np
from forecast_compare import dm_test, paired_bootstrap_ci, bh_fdr
from forecast_compare.loss import squared_error

rng = np.random.default_rng(0)
y = rng.standard_normal(500)
pred_a = y + rng.standard_normal(500) * 1.2  # noisier
pred_b = y + rng.standard_normal(500) * 0.4  # tighter

la = squared_error(y, pred_a)
lb = squared_error(y, pred_b)

dm = dm_test(la, lb, h=1)
print(dm)
# DMResult(statistic=..., pvalue=..., n=500, h=1, alternative='two-sided')

ci = paired_bootstrap_ci(la, lb, n_bootstrap=10_000, seed=0)
print(ci)
# BootstrapResult(mean_diff=..., CI95=[..., ...], p=..., B=10000)
```

If you compare model B against several baselines on the same target, feed
the resulting p-values to `bh_fdr` to control the false-discovery rate
across the family.

## Worked example

`examples/sklearn_diabetes_compare.py` compares three regressors
(`LinearRegression`, `RandomForestRegressor`, `GradientBoostingRegressor`)
on the scikit-learn diabetes dataset using a leave-one-out style holdout,
runs pairwise DM tests on per-observation squared error, applies BH-FDR,
and reports bootstrap CIs.

```bash
pip install "forecast-compare[examples]"
python examples/sklearn_diabetes_compare.py
```

The dataset and models are deliberately mundane — the point is to show the
inference pipeline end-to-end on data anyone can reproduce.

## What's *not* in here (yet)

The roadmap below is the rest of the standard forecast-comparison toolkit.
PRs welcome.

- **Hansen (2005) Superior Predictive Ability test (SPA).** Multi-model
  test against a benchmark with bootstrap-based critical values.
- **Model Confidence Set (Hansen, Lunde, Nason 2011).** A set of models
  not significantly worse than the best, with FWER control.
- **White (2000) Reality Check.** Predecessor to SPA.
- **Stationary / circular block bootstrap (Politis & Romano 1994).**
  Currently the cluster bootstrap handles the panel case; the time-series
  block bootstrap is the right tool when there's no natural cluster label.

## Citations

If you use this in academic work please cite the underlying methods:

- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy.
  *Journal of Business & Economic Statistics*, 13(3), 253-263.
- Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of
  prediction mean squared errors. *International Journal of Forecasting*,
  13(2), 281-291.
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite,
  heteroskedasticity and autocorrelation consistent covariance matrix.
  *Econometrica*, 55(3), 703-708.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery
  rate: a practical and powerful approach to multiple testing. *JRSS-B*,
  57(1), 289-300.

## License

MIT.
