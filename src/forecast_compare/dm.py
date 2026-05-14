"""Diebold-Mariano test for equal predictive accuracy.

Implements the Diebold-Mariano (1995) test with the Harvey-Leybourne-Newbold
(1997) small-sample correction. Long-run variance is estimated via the
Newey-West Bartlett-kernel HAC.

Standard reference for the small-sample fix:
    Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of
    prediction mean squared errors. International Journal of Forecasting,
    13(2), 281-291.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats as scipy_stats

from forecast_compare.hac import newey_west_var
from forecast_compare.validation import paired_float_arrays


@dataclass(frozen=True)
class DMResult:
    statistic: float
    pvalue: float
    n: int
    horizon: int
    bandwidth: int
    mean_loss_diff: float
    long_run_var: float
    alternative: str

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return (
            f"DMResult(statistic={self.statistic:.4f}, pvalue={self.pvalue:.4g}, "
            f"n={self.n}, h={self.horizon}, alternative='{self.alternative}')"
        )


def dm_test(
    loss_a: ArrayLike,
    loss_b: ArrayLike,
    h: int = 1,
    bandwidth: int | None = None,
    alternative: str = "two-sided",
    small_sample_correction: bool = True,
    missing: Literal["raise", "drop"] = "raise",
) -> DMResult:
    """Diebold-Mariano test on a paired loss series.

    Tests H0: E[loss_a - loss_b] = 0 against the chosen alternative.

    A *positive* statistic means `loss_a` has higher mean loss — i.e. model B
    is better. A *negative* statistic means model A is better.

    Parameters
    ----------
    loss_a, loss_b : per-observation loss series of equal length, paired on the
        same target observations. Pass arrays from `forecast_compare.loss`.
    h : forecast horizon. The default Newey-West bandwidth uses `h - 1`,
        following Diebold & Mariano's original recommendation for h-step
        forecasts. If you pass `bandwidth` explicitly, `h` only affects the
        HLN small-sample factor.
    bandwidth : truncation lag for the Bartlett kernel. Defaults to `h - 1`
        (clipped to >= 0).
    alternative : 'two-sided' (default), 'less' (A better), or 'greater'
        (B better).
    small_sample_correction : apply the Harvey-Leybourne-Newbold (1997) small
        sample correction and use a t(n-1) reference distribution. Recommended.
    missing : 'raise' (default) rejects NaN/infinite values; 'drop' removes
        paired observations with non-finite values before testing.

    Returns
    -------
    DMResult
    """
    a, b = paired_float_arrays(loss_a, loss_b, missing=missing)
    if a.size < 5:
        raise ValueError("need at least 5 paired observations for a meaningful DM test")
    if h < 1:
        raise ValueError("h must be >= 1")
    if h >= a.size:
        raise ValueError("h must be smaller than the number of paired observations")
    if alternative not in {"two-sided", "less", "greater"}:
        raise ValueError("alternative must be 'two-sided', 'less', or 'greater'")

    d = a - b
    n = d.size
    d_bar = float(d.mean())

    if bandwidth is None:
        bandwidth = max(0, h - 1)
    if bandwidth < 0:
        raise ValueError("bandwidth must be >= 0")

    s = newey_west_var(d, bandwidth=bandwidth)
    if s <= 0.0:
        if np.isclose(d_bar, 0.0):
            stat = 0.0
            pvalue = 1.0
        else:
            stat = float(np.inf if d_bar > 0.0 else -np.inf)
            if alternative == "two-sided":
                pvalue = 0.0
            elif alternative == "greater":
                pvalue = 0.0 if stat > 0.0 else 1.0
            else:
                pvalue = 0.0 if stat < 0.0 else 1.0
        return DMResult(
            statistic=stat,
            pvalue=pvalue,
            n=n,
            horizon=h,
            bandwidth=bandwidth,
            mean_loss_diff=d_bar,
            long_run_var=s,
            alternative=alternative,
        )

    se = np.sqrt(s / n)
    stat = d_bar / se

    if small_sample_correction:
        factor = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
        stat = stat * factor
        dist = scipy_stats.t(df=n - 1)
    else:
        dist = scipy_stats.norm()

    if alternative == "two-sided":
        p = 2.0 * dist.sf(abs(stat))
    elif alternative == "greater":
        p = dist.sf(stat)
    else:  # 'less'
        p = dist.cdf(stat)

    return DMResult(
        statistic=float(stat),
        pvalue=float(min(max(p, 0.0), 1.0)),
        n=n,
        horizon=h,
        bandwidth=bandwidth,
        mean_loss_diff=d_bar,
        long_run_var=float(s),
        alternative=alternative,
    )
