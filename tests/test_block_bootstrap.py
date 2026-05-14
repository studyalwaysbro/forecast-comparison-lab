import numpy as np
import pytest

from forecast_compare.block_bootstrap import (
    select_block_length,
    stationary_bootstrap_ci,
    stationary_bootstrap_indices,
)


def _ar1(phi: float, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal(n + 200)
    x = np.empty(n + 200)
    x[0] = eps[0] / np.sqrt(1.0 - phi**2)
    for t in range(1, n + 200):
        x[t] = phi * x[t - 1] + eps[t]
    return x[200:]


def test_stationary_bootstrap_indices_wrap_and_reproducible():
    rng = np.random.default_rng(0)
    idx = stationary_bootstrap_indices(n=5, mean_block_length=10.0, n_bootstrap=3, rng=rng)
    assert idx.shape == (3, 5)
    assert np.all((0 <= idx) & (idx < 5))

    rng = np.random.default_rng(0)
    idx2 = stationary_bootstrap_indices(n=5, mean_block_length=10.0, n_bootstrap=3, rng=rng)
    assert np.array_equal(idx, idx2)


def test_ci_widens_with_block_length_until_plateau_for_ar1():
    d = _ar1(phi=0.6, n=500, seed=3)
    zero = np.zeros_like(d)
    widths = []
    for block in [1, 4, 12, 24]:
        res = stationary_bootstrap_ci(
            d, zero, mean_block_length=block, n_bootstrap=2_000, seed=11
        )
        widths.append(res.ci_upper - res.ci_lower)

    assert widths[1] > widths[0] * 1.4
    assert widths[2] > widths[1]
    assert widths[3] >= widths[2] * 0.9


def test_auto_block_selector_known_dgps():
    rng = np.random.default_rng(0)
    white_noise = rng.standard_normal(600)
    ar = _ar1(phi=0.7, n=600, seed=1)

    assert 1.0 <= select_block_length(white_noise) <= 3.0
    assert select_block_length(ar) > 5.0


def test_centered_pvalues_right_sized_under_simulated_null():
    rejects = 0
    n_sims = 60
    for s in range(n_sims):
        d = _ar1(phi=0.4, n=260, seed=1_000 + s)
        res = stationary_bootstrap_ci(
            d,
            np.zeros_like(d),
            mean_block_length=8,
            n_bootstrap=300,
            seed=2_000 + s,
        )
        rejects += res.pvalue < 0.05

    rejection_rate = rejects / n_sims
    assert 0.0 <= rejection_rate <= 0.10


def test_centered_pvalue_rejects_constant_shift():
    rng = np.random.default_rng(5)
    d = rng.standard_normal(250) + 0.4
    res = stationary_bootstrap_ci(
        d, np.zeros_like(d), mean_block_length=1, n_bootstrap=1_000, seed=5
    )
    assert res.pvalue < 0.01
    assert res.ci_lower > 0


def test_stationary_bootstrap_validates_inputs():
    with pytest.raises(ValueError, match="positive integer"):
        stationary_bootstrap_ci([1, 2], [1, 2], mean_block_length=2, n_bootstrap=0)
    with pytest.raises(ValueError, match="positive"):
        stationary_bootstrap_ci([1, 2], [1, 2], mean_block_length=0)
    with pytest.raises(ValueError, match="NaN"):
        stationary_bootstrap_ci([1, np.nan], [1, 2], mean_block_length=2)
