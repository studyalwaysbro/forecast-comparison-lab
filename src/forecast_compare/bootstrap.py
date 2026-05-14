"""Bootstrap confidence intervals for paired forecast comparisons.

`paired_bootstrap_ci`  — iid bootstrap over paired observations.
`cluster_bootstrap_ci` — block / cluster bootstrap that resamples whole
                        groups (e.g. days, panels) to preserve within-group
                        dependence. Use this for time-series with cross-
                        sectional clustering (panel forecasts).

Both return a percentile CI and a two-sided bootstrap p-value for H0: mean
difference = 0.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Hashable, Sequence

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class BootstrapResult:
    mean_diff: float
    ci_lower: float
    ci_upper: float
    pvalue: float
    n_bootstrap: int
    ci_level: float

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return (
            f"BootstrapResult(mean_diff={self.mean_diff:.4f}, "
            f"CI{int(self.ci_level * 100)}=[{self.ci_lower:.4f}, {self.ci_upper:.4f}], "
            f"p={self.pvalue:.4g}, B={self.n_bootstrap})"
        )


def _percentile_ci(boot: np.ndarray, ci_level: float) -> tuple[float, float]:
    alpha = 1.0 - ci_level
    lo = float(np.percentile(boot, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boot, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def _two_sided_pvalue(boot: np.ndarray, observed: float) -> float:
    if observed >= 0.0:
        p = float(np.mean(boot <= 0.0)) * 2.0
    else:
        p = float(np.mean(boot >= 0.0)) * 2.0
    return min(p, 1.0)


def paired_bootstrap_ci(
    loss_a: ArrayLike,
    loss_b: ArrayLike,
    n_bootstrap: int = 10_000,
    ci_level: float = 0.95,
    seed: int | None = 42,
) -> BootstrapResult:
    """IID paired bootstrap CI for mean(loss_a - loss_b).

    Resamples paired observations with replacement. Appropriate when the
    paired loss differential is approximately iid; for serially correlated
    or clustered data prefer `cluster_bootstrap_ci`.
    """
    a = np.asarray(loss_a, dtype=float).ravel()
    b = np.asarray(loss_b, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError("loss arrays must have the same shape")
    if a.size == 0:
        raise ValueError("empty inputs")
    if not 0.0 < ci_level < 1.0:
        raise ValueError("ci_level must be in (0, 1)")

    d = a - b
    obs = float(d.mean())

    if d.size == 1:
        return BootstrapResult(obs, obs, obs, 1.0, n_bootstrap, ci_level)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_bootstrap, d.size))
    boot = d[idx].mean(axis=1)

    lo, hi = _percentile_ci(boot, ci_level)
    p = _two_sided_pvalue(boot, obs)

    return BootstrapResult(obs, lo, hi, p, n_bootstrap, ci_level)


def cluster_bootstrap_ci(
    loss_a: ArrayLike,
    loss_b: ArrayLike,
    cluster: Sequence[Hashable],
    n_bootstrap: int = 10_000,
    ci_level: float = 0.95,
    seed: int | None = 42,
) -> BootstrapResult:
    """Cluster (block) bootstrap CI for mean(loss_a - loss_b).

    Resamples whole *clusters* with replacement. Use when observations within
    the same cluster (e.g. same day across many series, or same panel unit)
    are not independent.

    Parameters
    ----------
    cluster : sequence of cluster labels, same length as loss arrays.
        Anything hashable: integers, strings, datetimes.
    """
    a = np.asarray(loss_a, dtype=float).ravel()
    b = np.asarray(loss_b, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError("loss arrays must have the same shape")
    if len(cluster) != a.size:
        raise ValueError("cluster length must match loss arrays")
    if a.size == 0:
        raise ValueError("empty inputs")
    if not 0.0 < ci_level < 1.0:
        raise ValueError("ci_level must be in (0, 1)")

    d = a - b
    by_cluster: dict[Hashable, list[float]] = defaultdict(list)
    for diff, lbl in zip(d, cluster):
        by_cluster[lbl].append(float(diff))

    labels = list(by_cluster.keys())
    obs = float(d.mean())

    if len(labels) < 2:
        return BootstrapResult(obs, obs, obs, 1.0, n_bootstrap, ci_level)

    arrs = [np.asarray(by_cluster[lbl], dtype=float) for lbl in labels]

    rng = np.random.default_rng(seed)
    boot = np.empty(n_bootstrap, dtype=float)
    n_clusters = len(labels)
    for i in range(n_bootstrap):
        pick = rng.integers(0, n_clusters, size=n_clusters)
        total = 0.0
        count = 0
        for j in pick:
            arr = arrs[j]
            total += float(arr.sum())
            count += arr.size
        boot[i] = total / count if count else 0.0

    lo, hi = _percentile_ci(boot, ci_level)
    p = _two_sided_pvalue(boot, obs)

    return BootstrapResult(obs, lo, hi, p, n_bootstrap, ci_level)
