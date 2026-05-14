"""Newey-West heteroskedasticity and autocorrelation consistent (HAC) variance.

Used by the Diebold-Mariano test when the loss differential exhibits serial
correlation (which it almost always does for h-step-ahead forecasts).
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from forecast_compare.validation import as_float_array


def newey_west_var(x: ArrayLike, bandwidth: int | None = None) -> float:
    """Newey-West (1987) long-run variance of a mean-zero (or centered) series.

    Returns the estimator of Var(sqrt(n) * x_bar) — i.e. it includes the
    sample size scaling. Use this as the variance of `mean(x)` after dividing
    by n (see `dm_test`).

    Parameters
    ----------
    x : 1-D array of observations.
    bandwidth : truncation lag for the Bartlett kernel.
        If None, uses floor(4 * (n/100)^(2/9)) per common practice.
        Pass 0 for plain (iid) variance.

    Returns
    -------
    float : long-run variance estimate (>= 0).
    """
    arr = as_float_array(x, "x").ravel()
    n = arr.size
    if n < 2:
        return 0.0
    if not np.all(np.isfinite(arr)):
        raise ValueError("x contains NaN or infinite values")

    d = arr - arr.mean()

    if bandwidth is None:
        bandwidth = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    if bandwidth < 0:
        raise ValueError("bandwidth must be >= 0")

    gamma_0 = float(np.dot(d, d) / n)
    s = gamma_0
    for k in range(1, bandwidth + 1):
        if k >= n:
            break
        gamma_k = float(np.dot(d[k:], d[:-k]) / n)
        weight = 1.0 - k / (bandwidth + 1.0)
        s += 2.0 * weight * gamma_k

    return max(s, 0.0)
