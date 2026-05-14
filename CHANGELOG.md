# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-05-14

### Added

- `compare_models()` — one-call pairwise comparison orchestrator returning a
  `ComparisonReport` with pairwise tests, bootstrap CIs, family-level
  adjustment, methodology warnings, and pandas/dict exports.
- `stationary_bootstrap_ci()` — Politis-Romano (1994) stationary block
  bootstrap with geometric block lengths, circular wrapping, and centered
  bootstrap p-values.
- `select_block_length()` — Politis-White (2004) automatic block-length
  selector for the stationary bootstrap.
- `gw_test()` — Giacomini-White (2006) conditional predictive ability test.
  Reduces to Diebold-Mariano when the instrument is constant.
- `stability_diagnostic()` — Andrews (1993) trimmed sup-F + CUSUM test on
  the cumulative loss differential with stationary-bootstrap p-values and
  pre/post-break regime summaries. The novel contribution of this release:
  answers "does Model A beat Model B everywhere, or only in certain regimes?"
- `model_confidence_set()` — Hansen-Lunde-Nason (2011) Model Confidence Set
  with sequential elimination and stationary bootstrap.
- Westfall-Young `maxT` stepdown family-level adjustment, available via
  `compare_models(..., family_method='maxT_stepdown')`.
- `missing={'raise','drop'}` policy on `dm_test`, `paired_bootstrap_ci`, and
  `cluster_bootstrap_ci`.
- `cluster_weighting={'observation','cluster'}` option on
  `cluster_bootstrap_ci` with documented estimands.
- Reference-value tests pinning DM and Newey-West variance against published
  examples.
- Headline example `examples/m4_or_air_passengers.py` (rolling-window
  forecasts on the AirPassengers series) replacing the IID-only example as
  the marquee usage.
- Secondary example `examples/cross_sectional_compare.py` (the previous
  scikit-learn diabetes flow).
- `benchmarks/` directory with reproducible Monte-Carlo size and power
  studies for DM, FSD, and MCS, with results committed to
  `benchmarks/results/`.
- CI workflow (`.github/workflows/test.yml`) running pytest on Python 3.10,
  3.11, and 3.12 plus a ruff lint job.

### Changed

- `dm_test` zero long-run-variance behavior corrected. A constantly *nonzero*
  loss differential now rejects the null with `pvalue=0.0`. Previously
  returned `pvalue=1.0` regardless of the mean.
- `dm_test` now validates `h < n` and raises on insufficient sample size.
- All bootstrap functions now compute *centered* bootstrap p-values for
  `H0: mean_diff = 0` instead of using the uncentered percentile heuristic.
- `bh_fdr` rejection boundary changed from `adj_p < alpha` to
  `adj_p <= alpha` (standard convention).
- Loss functions in `forecast_compare.loss` now require matching shapes and
  finite values (no implicit NumPy broadcasting). `log_loss` validates that
  `y_true` is binary.
- `n_bootstrap > 0` and finite p-values are validated explicitly.
- README rewritten to lead with `compare_models()` and
  `stability_diagnostic()`.

### Fixed

- Corrected the BH-1995 textbook example used in
  `tests/test_multiple_testing.py` (previous decimal errors caused the
  ordering test to pass against unrelated p-values). The corrected suite
  also pins adjusted p-value magnitudes against published values.
- Removed `numpy.typing.NDArray` import unused in `hac.py`.

## [0.1.0] - 2026-05-13

Initial scaffold: Diebold-Mariano test, paired + cluster bootstrap CIs,
Benjamini-Hochberg FDR, Newey-West HAC variance, common loss functions,
sklearn diabetes example, MIT license.
