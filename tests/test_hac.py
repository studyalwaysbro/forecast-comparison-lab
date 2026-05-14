import numpy as np
import pytest

from forecast_compare.hac import newey_west_var


def test_iid_matches_sample_variance():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(5_000)
    s = newey_west_var(x, bandwidth=0)
    assert s == pytest.approx(np.var(x), rel=0.01)


def test_positive_autocorrelation_inflates_variance():
    rng = np.random.default_rng(1)
    n = 5_000
    eps = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = eps[0]
    for t in range(1, n):
        x[t] = 0.7 * x[t - 1] + eps[t]
    iid = newey_west_var(x, bandwidth=0)
    hac = newey_west_var(x, bandwidth=20)
    assert hac > iid * 2  # AR(1) phi=0.7 long-run var ~= 1/(1-0.7)^2 = 11.1


def test_short_series_returns_zero():
    assert newey_west_var([1.0]) == 0.0
    assert newey_west_var([]) == 0.0


def test_negative_bandwidth_rejected():
    with pytest.raises(ValueError):
        newey_west_var([1.0, 2.0, 3.0], bandwidth=-1)


def test_nan_and_inf_rejected():
    with pytest.raises(ValueError, match="NaN"):
        newey_west_var([1.0, np.nan, 2.0])
    with pytest.raises(ValueError, match="infinite"):
        newey_west_var([1.0, np.inf, 2.0])
