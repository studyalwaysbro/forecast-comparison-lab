"""forecast-compare: statistical comparison of forecasting models.

Public API:
    - dm_test:               Diebold-Mariano test with HLN small-sample correction
    - paired_bootstrap_ci:   Paired bootstrap CI for loss differential
    - cluster_bootstrap_ci:  Cluster (block) bootstrap CI preserving within-block dependence
    - stationary_bootstrap_ci: Stationary block bootstrap for dependent loss differentials
    - compare_models:         One-call pairwise and family-level comparison
    - gw_test:                Giacomini-White conditional predictive ability test
    - stability_diagnostic:   Sup-F/CUSUM stability diagnostic for loss differentials
    - model_confidence_set:   Hansen-Lunde-Nason model confidence set
    - bh_fdr:                Benjamini-Hochberg FDR correction
    - newey_west_var:        Newey-West HAC variance estimator
    - loss:                  Common forecast loss functions

References:
    - Diebold & Mariano (1995), "Comparing Predictive Accuracy", JBES.
    - Harvey, Leybourne, Newbold (1997), "Testing the equality of prediction
      mean squared errors", International Journal of Forecasting.
    - Newey & West (1987), "A Simple, Positive Semi-Definite,
      Heteroskedasticity and Autocorrelation Consistent Covariance Matrix",
      Econometrica.
    - Benjamini & Hochberg (1995), "Controlling the False Discovery Rate",
      JRSS-B.
"""
from forecast_compare.dm import dm_test
from forecast_compare.bootstrap import paired_bootstrap_ci, cluster_bootstrap_ci
from forecast_compare.block_bootstrap import stationary_bootstrap_ci, select_block_length
from forecast_compare.comparison import compare_models, ComparisonReport
from forecast_compare.gw import gw_test, GWResult
from forecast_compare.stability import stability_diagnostic, StabilityResult
from forecast_compare.mcs import model_confidence_set, MCSResult
from forecast_compare.multiple_testing import bh_fdr
from forecast_compare.hac import newey_west_var
from forecast_compare import loss

__version__ = "0.2.0"

__all__ = [
    "dm_test",
    "paired_bootstrap_ci",
    "cluster_bootstrap_ci",
    "stationary_bootstrap_ci",
    "select_block_length",
    "compare_models",
    "ComparisonReport",
    "gw_test",
    "GWResult",
    "stability_diagnostic",
    "StabilityResult",
    "model_confidence_set",
    "MCSResult",
    "bh_fdr",
    "newey_west_var",
    "loss",
    "__version__",
]
