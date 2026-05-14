import numpy as np
import pytest

from forecast_compare.stability import stability_diagnostic


def _ar1(phi: float, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal(n + 100)
    x = np.empty(n + 100)
    x[0] = eps[0]
    for t in range(1, n + 100):
        x[t] = phi * x[t - 1] + eps[t]
    return x[100:]


def test_stationary_differential_fails_to_reject():
    d = _ar1(phi=0.4, n=280, seed=0)
    res = stability_diagnostic(d, np.zeros_like(d), n_bootstrap=300, seed=10)

    assert res.bootstrap_pvalue > 0.05
    assert res.cusum_pvalue > 0.05
    assert len(res.regimes) == 2


def test_piecewise_constant_differential_rejects_and_localizes_break():
    rng = np.random.default_rng(4)
    n = 300
    d = np.r_[rng.normal(0.0, 0.5, n // 2), rng.normal(1.0, 0.5, n - n // 2)]

    res = stability_diagnostic(d, np.zeros_like(d), n_bootstrap=300, seed=5)

    assert res.bootstrap_pvalue < 0.05
    assert res.cusum_pvalue < 0.05
    assert abs(res.break_index - n // 2) <= 10


def test_sup_f_and_cusum_agree_directionally():
    rng = np.random.default_rng(6)
    n = 260
    d = np.r_[rng.normal(0.4, 0.4, n // 2), rng.normal(-0.4, 0.4, n - n // 2)]

    res = stability_diagnostic(d, np.zeros_like(d), n_bootstrap=300, seed=6)

    assert res.bootstrap_pvalue < 0.05
    assert res.cusum_pvalue < 0.05
    assert res.regimes[0]["mean_d"] > res.regimes[1]["mean_d"]
    assert "sup-F" in res.summary()


def test_stability_validates_inputs():
    with pytest.raises(ValueError, match="trim"):
        stability_diagnostic(np.arange(20.0), np.zeros(20), trim=0.6)
    with pytest.raises(ValueError, match="positive integer"):
        stability_diagnostic(np.arange(20.0), np.zeros(20), n_bootstrap=0)
    with pytest.raises(ValueError, match="NaN"):
        stability_diagnostic([1.0, np.nan] + list(range(12)), np.zeros(14))
