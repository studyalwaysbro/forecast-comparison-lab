"""Model Confidence Set procedure."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from forecast_compare.block_bootstrap import select_block_length, stationary_bootstrap_indices
from forecast_compare.validation import as_float_array


@dataclass(frozen=True)
class MCSResult:
    included: list[str]
    eliminated: list[str]
    pvalues: list[float]
    alpha: float
    test_statistic: str
    history: list[dict[str, object]] = field(default_factory=list)

    def summary(self) -> str:
        included = ", ".join(self.included)
        eliminated = ", ".join(self.eliminated) if self.eliminated else "none"
        return (
            f"Model Confidence Set ({self.test_statistic}, alpha={self.alpha:g})\n"
            f"included: {included}\n"
            f"eliminated: {eliminated}"
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "included": list(self.included),
            "eliminated": list(self.eliminated),
            "pvalues": list(self.pvalues),
            "alpha": self.alpha,
            "test_statistic": self.test_statistic,
            "history": [dict(item) for item in self.history],
        }


def _validate_args(alpha: float, n_bootstrap: int, test_statistic: str) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if isinstance(n_bootstrap, bool) or int(n_bootstrap) != n_bootstrap or n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be a positive integer")
    if test_statistic not in {"T_max", "T_R"}:
        raise ValueError("test_statistic must be 'T_max' or 'T_R'")


def _loss_matrix(losses: dict[str, ArrayLike]) -> tuple[list[str], NDArray[np.float64]]:
    if len(losses) < 2:
        raise ValueError("losses must contain at least two models")
    names: list[str] = []
    arrays: list[NDArray[np.float64]] = []
    n: int | None = None
    for name, values in losses.items():
        arr = as_float_array(values, f"losses[{name!r}]").ravel()
        if not np.all(np.isfinite(arr)):
            raise ValueError("losses contain NaN or infinite values")
        if n is None:
            n = arr.size
        elif arr.size != n:
            raise ValueError("all loss arrays must have the same length")
        names.append(str(name))
        arrays.append(arr)
    if n is None or n == 0:
        raise ValueError("empty inputs")
    return names, np.column_stack(arrays)


def _resolve_block_length(block_length: int | float | str, centered: NDArray[np.float64]) -> float:
    if block_length == "auto":
        blocks = [select_block_length(centered[:, j]) for j in range(centered.shape[1])]
        return float(np.median(blocks)) if blocks else 1.0
    if isinstance(block_length, str):
        raise ValueError("block_length must be a positive number or 'auto'")
    block = float(block_length)
    if not np.isfinite(block) or block <= 0.0:
        raise ValueError("block_length must be positive")
    return block


def _relative_loss_means(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return (x - x.mean(axis=1, keepdims=True)).mean(axis=0)


def _mcs_stat(
    rel_mean: NDArray[np.float64], se: NDArray[np.float64], test_statistic: Literal["T_max", "T_R"]
) -> float:
    safe_se = np.where(se > 0.0, se, np.inf)
    t = rel_mean / safe_se
    if test_statistic == "T_max":
        return float(np.max(t))
    return float(np.max(t) - np.min(t))


def model_confidence_set(
    losses: dict[str, ArrayLike],
    alpha: float = 0.05,
    n_bootstrap: int = 10_000,
    block_length: int | str = "auto",
    test_statistic: Literal["T_max", "T_R"] = "T_max",
    seed: int | None = 42,
) -> MCSResult:
    """Sequentially eliminate inferior models until EPA is not rejected.

    The implementation uses relative losses, stationary block resampling, and
    centered bootstrap samples to impose equal predictive ability in each
    active set.
    """
    _validate_args(alpha, n_bootstrap, test_statistic)
    names, matrix = _loss_matrix(losses)

    rng = np.random.default_rng(seed)
    active = list(range(len(names)))
    eliminated: list[str] = []
    pvalues: list[float] = []
    history: list[dict[str, object]] = []

    while len(active) > 1:
        x = matrix[:, active]
        rel_mean = _relative_loss_means(x)
        centered = x - x.mean(axis=0, keepdims=True)
        block = _resolve_block_length(block_length, centered)
        idx = stationary_bootstrap_indices(x.shape[0], block, n_bootstrap, rng)

        boot_rel = np.empty((n_bootstrap, len(active)), dtype=float)
        for b in range(n_bootstrap):
            sample = centered[idx[b]]
            boot_rel[b] = _relative_loss_means(sample)
        se = boot_rel.std(axis=0, ddof=1)
        obs_stat = _mcs_stat(rel_mean, se, test_statistic)
        boot_stats = np.array([_mcs_stat(boot_rel[b], se, test_statistic) for b in range(n_bootstrap)])
        pvalue = float(np.mean(boot_stats >= obs_stat))

        active_names = [names[i] for i in active]
        worst_local = int(np.argmax(rel_mean))
        worst_name = active_names[worst_local]
        history.append(
            {
                "active": active_names,
                "statistic": obs_stat,
                "pvalue": pvalue,
                "elimination_candidate": worst_name,
            }
        )
        pvalues.append(pvalue)

        if pvalue >= alpha:
            break
        eliminated.append(worst_name)
        del active[worst_local]

    included = [names[i] for i in active]
    return MCSResult(
        included=included,
        eliminated=eliminated,
        pvalues=pvalues,
        alpha=alpha,
        test_statistic=test_statistic,
        history=history,
    )
