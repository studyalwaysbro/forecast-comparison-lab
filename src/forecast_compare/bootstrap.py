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
from typing import Hashable, Literal, Sequence

import numpy as np
from numpy.typing import ArrayLike

from forecast_compare.validation import as_float_array, paired_float_arrays, validate_missing_policy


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


def _validate_bootstrap_args(n_bootstrap: int, ci_level: float) -> None:
    if int(n_bootstrap) != n_bootstrap or n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be a positive integer")
    if not 0.0 < ci_level < 1.0:
        raise ValueError("ci_level must be in (0, 1)")


def _centered_two_sided_pvalue(boot: np.ndarray, observed: float) -> float:
    centered = boot - observed
    p = float(np.mean(np.abs(centered) >= abs(observed)))
    return min(max(p, 0.0), 1.0)


def paired_bootstrap_ci(
    loss_a: ArrayLike,
    loss_b: ArrayLike,
    n_bootstrap: int = 10_000,
    ci_level: float = 0.95,
    seed: int | None = 42,
    missing: Literal["raise", "drop"] = "raise",
) -> BootstrapResult:
    """IID paired bootstrap CI for mean(loss_a - loss_b).

    Resamples paired observations with replacement. Appropriate when the
    paired loss differential is approximately iid; for serially correlated
    or clustered data prefer `cluster_bootstrap_ci`.
    """
    _validate_bootstrap_args(n_bootstrap, ci_level)
    a, b = paired_float_arrays(loss_a, loss_b, missing=missing)
    if a.size == 0:
        raise ValueError("empty inputs")

    d = a - b
    obs = float(d.mean())

    if d.size == 1:
        return BootstrapResult(obs, obs, obs, 1.0, n_bootstrap, ci_level)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_bootstrap, d.size))
    boot = d[idx].mean(axis=1)

    lo, hi = _percentile_ci(boot, ci_level)
    p = _centered_two_sided_pvalue(boot, obs)

    return BootstrapResult(obs, lo, hi, p, n_bootstrap, ci_level)


def cluster_bootstrap_ci(
    loss_a: ArrayLike,
    loss_b: ArrayLike,
    cluster: Sequence[Hashable],
    n_bootstrap: int = 10_000,
    ci_level: float = 0.95,
    seed: int | None = 42,
    missing: Literal["raise", "drop"] = "raise",
    cluster_weighting: Literal["observation", "cluster"] = "observation",
) -> BootstrapResult:
    """Cluster (block) bootstrap CI for mean(loss_a - loss_b).

    Resamples whole *clusters* with replacement. Use when observations within
    the same cluster (e.g. same day across many series, or same panel unit)
    are not independent.

    Parameters
    ----------
    cluster : sequence of cluster labels, same length as loss arrays.
        Anything hashable: integers, strings, datetimes.
    missing : 'raise' (default) rejects NaN/infinite values; 'drop' removes
        paired observations with non-finite loss values and their cluster
        labels before resampling.
    cluster_weighting : 'observation' (default) estimates the observation-
        weighted mean loss difference, matching the full-sample mean even
        when clusters have unequal sizes. 'cluster' estimates the equally
        weighted mean of cluster means.
    """
    _validate_bootstrap_args(n_bootstrap, ci_level)
    validate_missing_policy(missing)
    if cluster_weighting not in {"observation", "cluster"}:
        raise ValueError("cluster_weighting must be 'observation' or 'cluster'")

    a = as_float_array(loss_a, "loss_a").ravel()
    b = as_float_array(loss_b, "loss_b").ravel()
    if a.shape != b.shape:
        raise ValueError("loss arrays must have the same shape")
    if len(cluster) != a.size:
        raise ValueError("cluster length must match loss arrays")
    labels_for_obs = np.asarray(list(cluster), dtype=object)
    finite = np.isfinite(a) & np.isfinite(b)
    if not np.all(finite):
        if missing == "raise":
            raise ValueError("inputs contain NaN or infinite values")
        a = a[finite]
        b = b[finite]
        labels_for_obs = labels_for_obs[finite]
    if a.size == 0:
        raise ValueError("empty inputs")

    d = a - b
    by_cluster: dict[Hashable, list[float]] = defaultdict(list)
    for diff, lbl in zip(d, labels_for_obs):
        by_cluster[lbl].append(float(diff))

    labels = list(by_cluster.keys())
    obs = float(d.mean())

    if len(labels) < 2:
        return BootstrapResult(obs, obs, obs, 1.0, n_bootstrap, ci_level)

    arrs = [np.asarray(by_cluster[lbl], dtype=float) for lbl in labels]
    means = np.asarray([float(arr.mean()) for arr in arrs], dtype=float)
    if cluster_weighting == "cluster":
        obs = float(means.mean())

    rng = np.random.default_rng(seed)
    boot = np.empty(n_bootstrap, dtype=float)
    n_clusters = len(labels)
    for i in range(n_bootstrap):
        pick = rng.integers(0, n_clusters, size=n_clusters)
        if cluster_weighting == "cluster":
            boot[i] = float(means[pick].mean())
        else:
            total = 0.0
            count = 0
            for j in pick:
                arr = arrs[j]
                total += float(arr.sum())
                count += arr.size
            boot[i] = total / count if count else 0.0

    lo, hi = _percentile_ci(boot, ci_level)
    p = _centered_two_sided_pvalue(boot, obs)

    return BootstrapResult(obs, lo, hi, p, n_bootstrap, ci_level)
