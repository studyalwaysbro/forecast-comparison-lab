"""Stationary block bootstrap for dependent forecast loss differentials."""
from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from forecast_compare.bootstrap import BootstrapResult
from forecast_compare.validation import finite_1d_array, paired_float_arrays


def _validate_bootstrap_args(n_bootstrap: int, ci_level: float) -> None:
    if isinstance(n_bootstrap, bool) or int(n_bootstrap) != n_bootstrap or n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be a positive integer")
    if not 0.0 < ci_level < 1.0:
        raise ValueError("ci_level must be in (0, 1)")


def _percentile_ci(boot: NDArray[np.float64], ci_level: float) -> tuple[float, float]:
    alpha = 1.0 - ci_level
    return (
        float(np.percentile(boot, 100.0 * alpha / 2.0)),
        float(np.percentile(boot, 100.0 * (1.0 - alpha / 2.0))),
    )


def _centered_pvalue(
    boot: NDArray[np.float64], observed: float, alternative: Literal["two-sided", "less", "greater"]
) -> float:
    centered = boot - observed
    if alternative == "two-sided":
        p = float(np.mean(np.abs(centered) >= abs(observed)))
    elif alternative == "greater":
        p = float(np.mean(centered >= observed))
    else:
        p = float(np.mean(centered <= observed))
    return min(max(p, 0.0), 1.0)


def _resolve_block_length(mean_block_length: int | float | str, d: NDArray[np.float64]) -> float:
    if mean_block_length == "auto":
        return select_block_length(d)
    if isinstance(mean_block_length, str):
        raise ValueError("mean_block_length must be a positive number or 'auto'")
    block = float(mean_block_length)
    if not np.isfinite(block) or block <= 0.0:
        raise ValueError("mean_block_length must be positive")
    return block


def stationary_bootstrap_indices(
    n: int,
    mean_block_length: float,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> NDArray[np.int64]:
    """Generate Politis-Romano stationary-bootstrap indices.

    Blocks have geometric lengths with mean ``mean_block_length`` and wrap
    circularly at the sample boundary.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if mean_block_length <= 0.0 or not np.isfinite(mean_block_length):
        raise ValueError("mean_block_length must be positive")

    p = min(max(1.0 / mean_block_length, np.finfo(float).tiny), 1.0)
    idx = np.empty((n_bootstrap, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, size=n_bootstrap)
    starts = rng.random(size=(n_bootstrap, n - 1)) < p if n > 1 else np.empty((n_bootstrap, 0))
    fresh = rng.integers(0, n, size=(n_bootstrap, max(n - 1, 0)))
    for t in range(1, n):
        idx[:, t] = np.where(starts[:, t - 1], fresh[:, t - 1], (idx[:, t - 1] + 1) % n)
    return idx


def select_block_length(d: ArrayLike) -> float:
    """Automatic mean block length for the stationary bootstrap.

    This implements the Politis-White (2004) plug-in selector with the Patton,
    Politis, and White (2009) correction for choosing the autocovariance window.
    The returned value is the stationary-bootstrap mean block length.
    """
    x = finite_1d_array(d, "d")
    n = x.size
    if n < 2:
        return 1.0

    eps = x - x.mean()
    denom0 = float(eps @ eps)
    if denom0 <= 0.0:
        return 1.0

    b_max = float(np.ceil(min(3.0 * np.sqrt(n), n / 3.0)))
    kn = max(5, int(np.log10(n)))
    m_max = int(np.ceil(np.sqrt(n))) + kn
    m_max = min(m_max, n - 1)
    if m_max < 1:
        return 1.0

    cv = 2.0 * np.sqrt(np.log10(n) / n)
    acv = np.empty(m_max + 1, dtype=float)
    abs_acorr = np.empty(m_max + 1, dtype=float)
    opt_m: int | None = None

    for i in range(m_max + 1):
        cross_prod = float(eps[i:] @ eps[: n - i])
        acv[i] = cross_prod / n
        if i == 0:
            abs_acorr[i] = 1.0
        else:
            v1 = float(eps[i:] @ eps[i:])
            v2 = float(eps[: n - i] @ eps[: n - i])
            abs_acorr[i] = abs(cross_prod) / np.sqrt(v1 * v2) if v1 > 0.0 and v2 > 0.0 else 0.0
        if i >= kn and opt_m is None and np.all(abs_acorr[i - kn : i] < cv):
            opt_m = i - kn

    m = 2 * max(opt_m, 1) if opt_m is not None else m_max
    m = min(m, m_max)

    g = 0.0
    lr_acv = float(acv[0])
    for k in range(1, m + 1):
        lam = 1.0 if k / m <= 0.5 else 2.0 * (1.0 - k / m)
        g += 2.0 * lam * k * float(acv[k])
        lr_acv += 2.0 * lam * float(acv[k])

    d_sb = 2.0 * lr_acv**2
    if d_sb <= 0.0 or not np.isfinite(d_sb) or not np.isfinite(g):
        return 1.0

    b_sb = ((2.0 * g**2) / d_sb) ** (1.0 / 3.0) * n ** (1.0 / 3.0)
    if not np.isfinite(b_sb):
        return 1.0
    return float(min(max(b_sb, 1.0), b_max))


def stationary_bootstrap_ci(
    loss_a: ArrayLike,
    loss_b: ArrayLike,
    mean_block_length: int | float | str,
    n_bootstrap: int = 10_000,
    ci_level: float = 0.95,
    seed: int | None = 42,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
) -> BootstrapResult:
    """Stationary block-bootstrap CI for mean(loss_a - loss_b).

    The p-value is centered under ``H0: E[loss_a - loss_b] = 0`` by using the
    bootstrap distribution of ``mean(d*) - mean(d)``.
    """
    if alternative not in {"two-sided", "less", "greater"}:
        raise ValueError("alternative must be 'two-sided', 'less', or 'greater'")
    _validate_bootstrap_args(n_bootstrap, ci_level)

    a, b = paired_float_arrays(loss_a, loss_b)
    if a.size == 0:
        raise ValueError("empty inputs")

    d = a - b
    observed = float(d.mean())
    block = _resolve_block_length(mean_block_length, d)

    if d.size == 1:
        return BootstrapResult(observed, observed, observed, 1.0, n_bootstrap, ci_level)

    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(d.size, block, n_bootstrap, rng)
    boot = d[idx].mean(axis=1)

    lo, hi = _percentile_ci(boot, ci_level)
    pvalue = _centered_pvalue(boot, observed, alternative)
    return BootstrapResult(observed, lo, hi, pvalue, n_bootstrap, ci_level)
