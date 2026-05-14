import numpy as np
import pytest

from forecast_compare.dm import dm_test
from forecast_compare.hac import newey_west_var
from forecast_compare.loss import squared_error
from forecast_compare.multiple_testing import bh_fdr


def test_bh_1995_table_1_adjusted_pvalues():
    pvals = [
        ("p1", 0.0001),
        ("p2", 0.0004),
        ("p3", 0.0019),
        ("p4", 0.0095),
        ("p5", 0.0201),
        ("p6", 0.0278),
        ("p7", 0.0298),
        ("p8", 0.0344),
        ("p9", 0.0459),
        ("p10", 0.3240),
        ("p11", 0.4262),
        ("p12", 0.5719),
        ("p13", 0.6528),
        ("p14", 0.7590),
        ("p15", 1.0000),
    ]
    expected_adjusted = [
        0.0015,
        0.0030,
        0.0095,
        0.035625,
        0.0603,
        0.06385714285714285,
        0.06385714285714285,
        0.0645,
        0.0765,
        0.486,
        0.5811818181818181,
        0.714875,
        0.7532307692307693,
        0.8132142857142857,
        1.0,
    ]
    res = bh_fdr(pvals, alpha=0.05)
    assert [r.adjusted_p for r in res] == pytest.approx(expected_adjusted)
    assert [r.significant for r in res] == [True, True, True, True] + [False] * 11


def test_dm_reference_example_from_dieboldmariano_package_docs():
    # Example documented by the dieboldmariano Python package:
    # T=[10,20,30,40,50], F=[11,21,29,42,53], G=[13,26,24,40,59]
    # yields DM=-2.2229922805746782 and one-sided p=0.04515565862099125.
    actual = np.array([10, 20, 30, 40, 50], dtype=float)
    forecast_a = np.array([11, 21, 29, 42, 53], dtype=float)
    forecast_b = np.array([13, 26, 24, 40, 59], dtype=float)
    loss_a = squared_error(actual, forecast_a)
    loss_b = squared_error(actual, forecast_b)

    res = dm_test(loss_a, loss_b, alternative="less")

    assert res.statistic == pytest.approx(-2.2229922805746782)
    assert res.pvalue == pytest.approx(0.04515565862099125)


def test_newey_west_ar1_truncated_closed_form():
    rng = np.random.default_rng(123)
    phi = 0.5
    n = 50_000
    burn = 1_000
    eps = rng.standard_normal(n + burn)
    x = np.empty(n + burn)
    x[0] = eps[0] / np.sqrt(1.0 - phi**2)
    for t in range(1, n + burn):
        x[t] = phi * x[t - 1] + eps[t]
    x = x[burn:]

    bandwidth = 40
    gamma_0 = 1.0 / (1.0 - phi**2)
    expected = gamma_0 + 2.0 * sum(
        (1.0 - k / (bandwidth + 1.0)) * gamma_0 * phi**k
        for k in range(1, bandwidth + 1)
    )

    assert newey_west_var(x, bandwidth=bandwidth) == pytest.approx(expected, rel=0.04)
