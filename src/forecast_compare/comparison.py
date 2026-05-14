"""One-call model comparison orchestration."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Literal, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from forecast_compare.block_bootstrap import (
    select_block_length,
    stationary_bootstrap_ci,
    stationary_bootstrap_indices,
)
from forecast_compare.bootstrap import cluster_bootstrap_ci, paired_bootstrap_ci
from forecast_compare.dm import dm_test
from forecast_compare.multiple_testing import bh_fdr
from forecast_compare.validation import as_float_array, validate_missing_policy


PairwiseRow = dict[str, object]


@dataclass
class ComparisonReport:
    pairwise: list[PairwiseRow]
    family_method: str
    mcs_set: list[str] | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "pairwise": [dict(row) for row in self.pairwise],
            "family_method": self.family_method,
            "mcs_set": None if self.mcs_set is None else list(self.mcs_set),
            "warnings": list(self.warnings),
        }

    def as_dict(self) -> dict[str, object]:
        return self.to_dict()

    def to_pandas(self):  # type: ignore[no-untyped-def]
        try:
            import pandas as pd  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError("pandas is optional; use ComparisonReport.as_dict() instead") from exc
        return pd.DataFrame(self.pairwise)

    def summary(self) -> str:
        if not self.pairwise:
            return "No pairwise comparisons."
        cols = ["model_a", "model_b", "mean_diff", "dm_p", "boot_p", "adjusted_p", "significant"]
        widths = {col: len(col) for col in cols}
        formatted_rows: list[dict[str, str]] = []
        for row in self.pairwise:
            formatted = {
                "model_a": str(row["model_a"]),
                "model_b": str(row["model_b"]),
                "mean_diff": f"{float(row['mean_diff']):.6g}",
                "dm_p": f"{float(row['dm_p']):.4g}",
                "boot_p": f"{float(row['boot_p']):.4g}",
                "adjusted_p": f"{float(row['adjusted_p']):.4g}",
                "significant": str(bool(row["significant"])),
            }
            for col, value in formatted.items():
                widths[col] = max(widths[col], len(value))
            formatted_rows.append(formatted)
        header = "  ".join(col.ljust(widths[col]) for col in cols)
        sep = "  ".join("-" * widths[col] for col in cols)
        body = [
            "  ".join(row[col].ljust(widths[col]) for col in cols) for row in formatted_rows
        ]
        return "\n".join([header, sep, *body])


def _clean_losses(
    losses: dict[str, ArrayLike],
    missing: Literal["raise", "drop"],
    cluster: Sequence[object] | None = None,
) -> tuple[dict[str, NDArray[np.float64]], list[object] | None]:
    validate_missing_policy(missing)
    if len(losses) < 2:
        raise ValueError("losses must contain at least two models")

    arrays: dict[str, NDArray[np.float64]] = {}
    expected_shape: tuple[int, ...] | None = None
    for name, values in losses.items():
        if not name:
            raise ValueError("model names must be non-empty")
        arr = as_float_array(values, f"losses[{name!r}]").ravel()
        if expected_shape is None:
            expected_shape = arr.shape
        elif arr.shape != expected_shape:
            raise ValueError("all loss arrays must have the same length")
        arrays[str(name)] = arr.astype(float, copy=False)

    if expected_shape is None:
        raise ValueError("losses must contain at least two models")
    n = expected_shape[0]
    cluster_out: list[object] | None = None
    if cluster is not None:
        if len(cluster) != n:
            raise ValueError("cluster length must match loss arrays")
        cluster_out = list(cluster)

    finite = np.ones(n, dtype=bool)
    for arr in arrays.values():
        finite &= np.isfinite(arr)
    if not np.all(finite):
        if missing == "raise":
            raise ValueError("losses contain NaN or infinite values")
        arrays = {name: arr[finite] for name, arr in arrays.items()}
        if cluster_out is not None:
            cluster_out = [label for label, keep in zip(cluster_out, finite) if keep]

    if not arrays or next(iter(arrays.values())).size == 0:
        raise ValueError("empty inputs after missing-value handling")
    return arrays, cluster_out


def _pairs(model_names: list[str], baseline: str | None) -> list[tuple[str, str]]:
    if baseline is None:
        return list(combinations(model_names, 2))
    if baseline not in model_names:
        raise ValueError(f"baseline {baseline!r} is not in losses")
    return [(name, baseline) for name in model_names if name != baseline]


def _bootstrap_for_pair(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    *,
    dependence: Literal["iid", "cluster", "stationary"],
    cluster: Sequence[object] | None,
    block_length: int | str | None,
    n_bootstrap: int,
    seed: int | None,
):
    if dependence == "iid":
        return paired_bootstrap_ci(a, b, n_bootstrap=n_bootstrap, seed=seed)
    if dependence == "cluster":
        if cluster is None:
            raise ValueError("cluster labels are required when dependence='cluster'")
        return cluster_bootstrap_ci(a, b, cluster=cluster, n_bootstrap=n_bootstrap, seed=seed)
    block = "auto" if block_length is None else block_length
    return stationary_bootstrap_ci(
        a,
        b,
        mean_block_length=block,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )


def _studentized_stats(diffs: NDArray[np.float64]) -> NDArray[np.float64]:
    mean = diffs.mean(axis=0)
    centered = diffs - mean
    se = np.sqrt(np.mean(centered**2, axis=0) / diffs.shape[0])
    out = np.zeros_like(mean, dtype=float)
    nonzero = se > 0.0
    out[nonzero] = mean[nonzero] / se[nonzero]
    out[~nonzero & (np.abs(mean) > 0.0)] = np.sign(mean[~nonzero & (np.abs(mean) > 0.0)]) * np.inf
    return out


def _max_t_stepdown(
    diffs: NDArray[np.float64],
    pair_names: list[str],
    *,
    block_length: int | str | None,
    n_bootstrap: int,
    seed: int | None,
) -> dict[str, float]:
    n, m = diffs.shape
    if m == 0:
        return {}
    observed = np.abs(_studentized_stats(diffs))
    if np.all(observed == 0.0):
        return {name: 1.0 for name in pair_names}

    centered = diffs - diffs.mean(axis=0)
    se = np.sqrt(np.mean(centered**2, axis=0) / n)
    se[se <= 0.0] = np.inf
    if block_length == "auto" or block_length is None:
        blocks = [select_block_length(centered[:, j]) for j in range(m)]
        block = float(np.median(blocks)) if blocks else 1.0
    else:
        block = float(block_length)
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(n, block, n_bootstrap, rng)
    boot_means = centered[idx].mean(axis=1)
    boot_t = np.abs(boot_means / se)

    order = np.argsort(-observed)
    adjusted_sorted = np.empty(m, dtype=float)
    running = 0.0
    for step, original_idx in enumerate(order):
        remaining = order[step:]
        max_remaining = boot_t[:, remaining].max(axis=1)
        p = float(np.mean(max_remaining >= observed[original_idx]))
        running = max(running, p)
        adjusted_sorted[step] = min(running, 1.0)

    adjusted = np.empty(m, dtype=float)
    for step, original_idx in enumerate(order):
        adjusted[original_idx] = adjusted_sorted[step]
    return {name: float(p) for name, p in zip(pair_names, adjusted)}


def compare_models(
    losses: dict[str, ArrayLike],
    baseline: str | None = None,
    h: int = 1,
    dependence: Literal["iid", "cluster", "stationary"] = "iid",
    cluster: Sequence[object] | None = None,
    block_length: int | str | None = None,
    n_bootstrap: int = 10_000,
    alpha: float = 0.05,
    family_method: Literal["none", "bh_fdr", "maxT_stepdown", "mcs"] = "maxT_stepdown",
    missing: Literal["raise", "drop"] = "raise",
    seed: int | None = 42,
) -> ComparisonReport:
    """Compare model loss series pairwise and optionally adjust a family."""
    if dependence not in {"iid", "cluster", "stationary"}:
        raise ValueError("dependence must be 'iid', 'cluster', or 'stationary'")
    if family_method not in {"none", "bh_fdr", "maxT_stepdown", "mcs"}:
        raise ValueError("family_method must be 'none', 'bh_fdr', 'maxT_stepdown', or 'mcs'")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")

    arrays, clean_cluster = _clean_losses(losses, missing, cluster)
    model_names = list(arrays.keys())
    pair_defs = _pairs(model_names, baseline)
    warnings: list[str] = []
    if h > 1 and dependence == "iid":
        warnings.append("h>1 with dependence='iid' is usually mis-specified; consider 'stationary'")
    if dependence == "cluster" and clean_cluster is None:
        raise ValueError("cluster labels are required when dependence='cluster'")
    if dependence == "stationary" and block_length is None:
        warnings.append("dependence='stationary' with block_length=None uses automatic selection")

    rows: list[PairwiseRow] = []
    diff_columns: list[NDArray[np.float64]] = []
    pair_names: list[str] = []

    for idx, (model_a, model_b) in enumerate(pair_defs):
        a = arrays[model_a]
        b = arrays[model_b]
        pair_seed = None if seed is None else seed + idx
        dm = dm_test(a, b, h=h, missing="raise")
        boot = _bootstrap_for_pair(
            a,
            b,
            dependence=dependence,
            cluster=clean_cluster,
            block_length=block_length,
            n_bootstrap=n_bootstrap,
            seed=pair_seed,
        )
        pair_name = f"{model_a}|{model_b}"
        pair_names.append(pair_name)
        diff_columns.append(a - b)
        rows.append(
            {
                "model_a": model_a,
                "model_b": model_b,
                "mean_diff": dm.mean_loss_diff,
                "dm_stat": dm.statistic,
                "dm_p": dm.pvalue,
                "ci_lower": boot.ci_lower,
                "ci_upper": boot.ci_upper,
                "boot_p": boot.pvalue,
                "adjusted_p": dm.pvalue,
                "significant": dm.pvalue <= alpha,
            }
        )

    mcs_set: list[str] | None = None
    if family_method == "bh_fdr":
        adjusted = bh_fdr([(name, float(row["dm_p"])) for name, row in zip(pair_names, rows)], alpha)
        for row, adj in zip(rows, adjusted):
            row["adjusted_p"] = adj.adjusted_p
            row["significant"] = adj.significant
    elif family_method == "maxT_stepdown":
        diffs = np.column_stack(diff_columns)
        adjusted_map = _max_t_stepdown(
            diffs,
            pair_names,
            block_length=1 if dependence == "iid" else block_length,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        for row, name in zip(rows, pair_names):
            adj = adjusted_map[name]
            row["adjusted_p"] = adj
            row["significant"] = adj <= alpha
    elif family_method == "mcs":
        try:
            from forecast_compare.mcs import model_confidence_set
        except ImportError as exc:  # pragma: no cover - module added in later layer
            raise ImportError("family_method='mcs' requires forecast_compare.mcs") from exc
        block = "auto" if block_length is None else block_length
        mcs = model_confidence_set(
            arrays, alpha=alpha, n_bootstrap=n_bootstrap, block_length=block, seed=seed
        )
        mcs_set = list(mcs.included)

    return ComparisonReport(rows, family_method=family_method, mcs_set=mcs_set, warnings=warnings)
