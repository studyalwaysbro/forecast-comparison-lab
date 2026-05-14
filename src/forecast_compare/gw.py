"""Giacomini-White conditional predictive ability test."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats as scipy_stats

from forecast_compare.validation import paired_float_arrays


@dataclass(frozen=True)
class GWResult:
    statistic: float
    pvalue: float
    n: int
    horizon: int
    bandwidth: int
    df: int
    alternative: str
    mean_moments: tuple[float, ...]

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return (
            f"GWResult(statistic={self.statistic:.4f}, pvalue={self.pvalue:.4g}, "
            f"n={self.n}, df={self.df}, h={self.horizon})"
        )


def _hac_cov_matrix(x: NDArray[np.float64], bandwidth: int) -> NDArray[np.float64]:
    n, q = x.shape
    centered = x - x.mean(axis=0)
    omega = centered.T @ centered / n
    for k in range(1, bandwidth + 1):
        if k >= n:
            break
        gamma = centered[k:].T @ centered[:-k] / n
        weight = 1.0 - k / (bandwidth + 1.0)
        omega += weight * (gamma + gamma.T)
    return (omega + omega.T) / 2.0


def _default_instruments(d: NDArray[np.float64], h: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    y = d[h:]
    lagged = d[:-h]
    z = np.column_stack([np.ones_like(y), lagged])
    return y, z


def _custom_instruments(
    d: NDArray[np.float64], h: int, test_fn: Callable
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    try:
        raw = test_fn(d, h)
    except TypeError:
        raw = test_fn(d)
    z = np.asarray(raw, dtype=float)
    if z.ndim == 1:
        z = z[:, None]
    if z.ndim != 2:
        raise ValueError("test_fn must return a 1-D or 2-D numeric array")
    if not np.all(np.isfinite(z)):
        raise ValueError("test_fn output contains NaN or infinite values")

    if z.shape[0] == d.size:
        return d, z
    if z.shape[0] == d.size - h:
        return d[h:], z
    raise ValueError("test_fn output length must match len(d) or len(d)-h")


def gw_test(
    loss_a: ArrayLike,
    loss_b: ArrayLike,
    test_fn: Callable | None = None,
    h: int = 1,
    bandwidth: int | None = None,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
) -> GWResult:
    """Giacomini-White (2006) conditional predictive ability test.

    The unconditional DM test is the special case with a constant-only
    instrument. The default instrument matrix is ``[1, d[t-h]]``.
    """
    if h < 1:
        raise ValueError("h must be >= 1")
    if alternative not in {"two-sided", "less", "greater"}:
        raise ValueError("alternative must be 'two-sided', 'less', or 'greater'")
    if bandwidth is None:
        bandwidth = max(0, h - 1)
    if bandwidth < 0:
        raise ValueError("bandwidth must be >= 0")

    a, b = paired_float_arrays(loss_a, loss_b)
    d = a - b
    if d.size <= h + 2:
        raise ValueError("not enough observations for gw_test")

    if test_fn is None:
        aligned_d, z = _default_instruments(d, h)
    else:
        aligned_d, z = _custom_instruments(d, h, test_fn)

    if aligned_d.size != z.shape[0]:
        raise ValueError("instrument rows must align with loss differential")
    if z.shape[1] == 0:
        raise ValueError("test_fn must provide at least one instrument")

    moments = z * aligned_d[:, None]
    n_eff, q = moments.shape
    gbar = moments.mean(axis=0)
    omega = _hac_cov_matrix(moments, bandwidth)

    if not np.any(np.abs(gbar) > 0.0):
        return GWResult(0.0, 1.0, n_eff, h, bandwidth, q, alternative, tuple(gbar))

    inv = np.linalg.pinv(omega, hermitian=True)
    stat = float(n_eff * gbar @ inv @ gbar)
    stat = max(stat, 0.0)

    if not np.isfinite(stat):
        pvalue = 0.0
    elif alternative == "two-sided":
        pvalue = float(scipy_stats.chi2(df=q).sf(stat))
    else:
        if q != 1:
            raise ValueError("one-sided alternatives require a one-column test_fn")
        se = float(np.sqrt(omega[0, 0] / n_eff))
        if se <= 0.0:
            z_stat = np.inf if gbar[0] > 0.0 else -np.inf
        else:
            z_stat = float(gbar[0] / se)
        pvalue = float(scipy_stats.norm.sf(z_stat) if alternative == "greater" else scipy_stats.norm.cdf(z_stat))

    return GWResult(
        statistic=stat,
        pvalue=float(min(max(pvalue, 0.0), 1.0)),
        n=n_eff,
        horizon=h,
        bandwidth=bandwidth,
        df=q,
        alternative=alternative,
        mean_moments=tuple(float(x) for x in gbar),
    )
