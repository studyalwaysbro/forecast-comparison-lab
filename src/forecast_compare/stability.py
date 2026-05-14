"""Forecast stability diagnostic for loss-differential regime changes."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from forecast_compare.block_bootstrap import select_block_length, stationary_bootstrap_indices
from forecast_compare.validation import paired_float_arrays


@dataclass(frozen=True)
class StabilityResult:
    sup_f_stat: float
    break_index: int
    bootstrap_pvalue: float
    cusum_stat: float
    cusum_pvalue: float
    regimes: list[dict[str, float | int]]

    def summary(self) -> str:
        rows = [
            "Forecast stability diagnostic",
            f"sup-F={self.sup_f_stat:.4g}, p={self.bootstrap_pvalue:.4g}, break={self.break_index}",
            f"CUSUM={self.cusum_stat:.4g}, p={self.cusum_pvalue:.4g}",
            "regimes:",
        ]
        for regime in self.regimes:
            rows.append(
                "  "
                f"[{regime['start']}, {regime['end']}): "
                f"mean_d={float(regime['mean_d']):.6g}, n={regime['n']}"
            )
        return "\n".join(rows)


def _validate_trim(trim: float) -> None:
    if not 0.0 < trim < 0.5:
        raise ValueError("trim must be in (0, 0.5)")


def _candidate_breaks(n: int, trim: float) -> NDArray[np.int64]:
    lo = int(np.ceil(trim * n))
    hi = int(np.floor((1.0 - trim) * n))
    if lo < 2 or hi > n - 2 or lo > hi:
        raise ValueError("not enough observations after trimming")
    return np.arange(lo, hi + 1, dtype=np.int64)


def _sup_f(d: NDArray[np.float64], trim: float) -> tuple[float, int]:
    n = d.size
    candidates = _candidate_breaks(n, trim)
    csum = np.cumsum(d)
    csum2 = np.cumsum(d**2)
    total = float(csum[-1])
    total2 = float(csum2[-1])

    best_stat = -np.inf
    best_break = int(candidates[0])
    for k in candidates:
        left_n = int(k)
        right_n = n - left_n
        left_sum = float(csum[left_n - 1])
        right_sum = total - left_sum
        left_sse = float(csum2[left_n - 1]) - left_sum**2 / left_n
        right_sse = (total2 - float(csum2[left_n - 1])) - right_sum**2 / right_n
        pooled_sse = max(left_sse + right_sse, 0.0)
        left_mean = left_sum / left_n
        right_mean = right_sum / right_n
        between = (left_n * right_n / n) * (left_mean - right_mean) ** 2
        if pooled_sse <= np.finfo(float).eps:
            stat = np.inf if between > 0.0 else 0.0
        else:
            stat = between / (pooled_sse / (n - 2))
        if stat > best_stat:
            best_stat = float(stat)
            best_break = left_n
    return best_stat, best_break


def _cusum(d: NDArray[np.float64]) -> float:
    centered = d - d.mean()
    scale = float(np.sqrt(np.mean(centered**2)) * np.sqrt(centered.size))
    if scale <= 0.0:
        return 0.0
    return float(np.max(np.abs(np.cumsum(centered))) / scale)


def _regimes(d: NDArray[np.float64], break_index: int) -> list[dict[str, float | int]]:
    out: list[dict[str, float | int]] = []
    for start, end in [(0, break_index), (break_index, d.size)]:
        segment = d[start:end]
        out.append(
            {
                "start": start,
                "end": end,
                "mean_d": float(segment.mean()) if segment.size else np.nan,
                "n": int(segment.size),
            }
        )
    return out


def stability_diagnostic(
    loss_a: ArrayLike,
    loss_b: ArrayLike,
    trim: float = 0.15,
    n_bootstrap: int = 1000,
    seed: int | None = 42,
) -> StabilityResult:
    """Detect instability in the mean loss differential.

    The sup-F component scans Andrews-style trimmed break points. The p-values
    use a stationary block bootstrap of centered loss differentials to impose
    the no-break null while preserving serial dependence.
    """
    _validate_trim(trim)
    if isinstance(n_bootstrap, bool) or int(n_bootstrap) != n_bootstrap or n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be a positive integer")

    a, b = paired_float_arrays(loss_a, loss_b)
    d = a - b
    if d.size < 12:
        raise ValueError("need at least 12 paired observations for stability_diagnostic")

    sup_f_stat, break_index = _sup_f(d, trim)
    cusum_stat = _cusum(d)

    centered = d - d.mean()
    block = select_block_length(centered)
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(d.size, block, n_bootstrap, rng)

    boot_sup = np.empty(n_bootstrap, dtype=float)
    boot_cusum = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        sample = centered[idx[i]]
        boot_sup[i], _ = _sup_f(sample, trim)
        boot_cusum[i] = _cusum(sample)

    sup_p = float(np.mean(boot_sup >= sup_f_stat))
    cusum_p = float(np.mean(boot_cusum >= cusum_stat))

    return StabilityResult(
        sup_f_stat=float(sup_f_stat),
        break_index=int(break_index),
        bootstrap_pvalue=min(max(sup_p, 0.0), 1.0),
        cusum_stat=float(cusum_stat),
        cusum_pvalue=min(max(cusum_p, 0.0), 1.0),
        regimes=_regimes(d, break_index),
    )
