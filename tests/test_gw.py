import numpy as np
import pytest

from forecast_compare.dm import dm_test
from forecast_compare.gw import gw_test


def test_constant_only_gw_reduces_to_dm_squared():
    rng = np.random.default_rng(0)
    loss_a = rng.normal(loc=1.0, scale=0.4, size=120)
    loss_b = rng.normal(loc=0.95, scale=0.4, size=120)

    dm = dm_test(loss_a, loss_b, h=1, small_sample_correction=False)
    gw = gw_test(loss_a, loss_b, test_fn=lambda d: np.ones_like(d), h=1, bandwidth=0)

    assert gw.df == 1
    assert gw.statistic == pytest.approx(dm.statistic**2)


def test_gw_power_against_ar1_loss_differential():
    rng = np.random.default_rng(1)
    n = 500
    phi = 0.7
    eps = rng.standard_normal(n + 100)
    d = np.empty(n + 100)
    d[0] = eps[0]
    for t in range(1, n + 100):
        d[t] = phi * d[t - 1] + eps[t]
    d = d[100:]

    res = gw_test(d, np.zeros_like(d), h=1, bandwidth=5)

    assert res.df == 2
    assert res.pvalue < 0.01


def test_gw_one_sided_custom_constant():
    rng = np.random.default_rng(2)
    loss_a = rng.normal(loc=1.2, scale=0.2, size=100)
    loss_b = rng.normal(loc=1.0, scale=0.2, size=100)

    res = gw_test(
        loss_a,
        loss_b,
        test_fn=lambda d: np.ones(d.size),
        alternative="greater",
    )

    assert res.pvalue < 0.01


def test_gw_validates_custom_instruments_and_inputs():
    with pytest.raises(ValueError, match="not enough"):
        gw_test([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="NaN"):
        gw_test([1.0, np.nan, 2.0, 3.0, 4.0], [1.0, 2.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError, match="length"):
        gw_test(np.arange(10.0), np.zeros(10), test_fn=lambda d: np.ones(3))
    with pytest.raises(ValueError, match="one-column"):
        gw_test(
            np.arange(10.0),
            np.zeros(10),
            test_fn=lambda d: np.column_stack([np.ones_like(d), d]),
            alternative="greater",
        )
