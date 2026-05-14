import numpy as np
import pytest

from forecast_compare.dm import dm_test
from forecast_compare.loss import squared_error


def test_identical_models_have_high_pvalue():
    rng = np.random.default_rng(0)
    n = 500
    y = rng.standard_normal(n)
    pred = y + rng.standard_normal(n) * 0.5
    la = squared_error(y, pred)
    res = dm_test(la, la.copy())
    assert res.statistic == pytest.approx(0.0, abs=1e-12)
    assert res.pvalue == pytest.approx(1.0)


def test_clearly_better_model_rejects_null():
    rng = np.random.default_rng(1)
    n = 400
    y = rng.standard_normal(n)
    bad = y + rng.standard_normal(n) * 1.5  # noisier
    good = y + rng.standard_normal(n) * 0.3  # tighter
    la = squared_error(y, bad)
    lb = squared_error(y, good)
    res = dm_test(la, lb)
    assert res.statistic > 0  # bad has higher loss
    assert res.pvalue < 0.001
    assert res.mean_loss_diff > 0


def test_one_sided_alternatives_consistent():
    rng = np.random.default_rng(2)
    n = 300
    y = rng.standard_normal(n)
    bad = y + rng.standard_normal(n) * 1.2
    good = y + rng.standard_normal(n) * 0.4
    la = squared_error(y, bad)
    lb = squared_error(y, good)

    two = dm_test(la, lb, alternative="two-sided")
    greater = dm_test(la, lb, alternative="greater")
    less = dm_test(la, lb, alternative="less")

    assert greater.pvalue < two.pvalue  # we expect statistic > 0
    assert less.pvalue > 0.5
    assert greater.pvalue + less.pvalue == pytest.approx(1.0, abs=1e-9)


def test_rejects_unequal_lengths():
    with pytest.raises(ValueError):
        dm_test(np.zeros(10), np.zeros(11))


def test_rejects_too_few_observations():
    with pytest.raises(ValueError):
        dm_test(np.zeros(4), np.zeros(4))


def test_horizon_validates():
    with pytest.raises(ValueError):
        dm_test(np.ones(20), np.ones(20) * 2, h=0)


def test_zero_long_run_variance_with_nonzero_mean_rejects():
    # constant nonzero loss differential -> no sampling uncertainty under H0
    la = np.full(50, 2.0)
    lb = np.full(50, 1.0)
    res = dm_test(la, lb)
    assert res.long_run_var == 0.0
    assert res.statistic == np.inf
    assert res.pvalue == 0.0


def test_zero_long_run_variance_with_zero_mean_has_pvalue_one():
    res = dm_test(np.ones(50), np.ones(50))
    assert res.long_run_var == 0.0
    assert res.statistic == 0.0
    assert res.pvalue == 1.0


def test_horizon_must_be_smaller_than_n():
    with pytest.raises(ValueError, match="h must be smaller"):
        dm_test(np.arange(10.0), np.zeros(10), h=10)


def test_missing_raise_and_drop_policy():
    a = np.arange(12.0)
    b = np.zeros(12)
    a[3] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        dm_test(a, b)

    res = dm_test(a, b, missing="drop")
    assert res.n == 11
