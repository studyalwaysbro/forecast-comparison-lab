"""Multiple-testing correction for families of forecast comparisons.

When you DM-test the same model pair on K metrics (or K models against a
baseline on the same metric), you must correct for multiplicity or your
"significant" findings are a function of K.

Implemented:
    - bh_fdr: Benjamini-Hochberg step-up FDR control.

Reference:
    Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery
    rate: a practical and powerful approach to multiple testing.
    J. R. Stat. Soc. B, 57(1), 289-300.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class BHResult:
    name: str
    raw_p: float
    adjusted_p: float
    bh_threshold: float
    significant: bool


def bh_fdr(
    p_values: Sequence[tuple[str, float]] | Sequence[float],
    alpha: float = 0.05,
) -> list[BHResult]:
    """Benjamini-Hochberg FDR correction.

    Parameters
    ----------
    p_values : either a sequence of (name, p) tuples or a bare sequence of
        floats (in which case names default to 'p0', 'p1', ...).
    alpha : target FDR.

    Returns
    -------
    list of BHResult, ordered as input (not sorted by p).
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if len(p_values) == 0:
        return []

    if isinstance(p_values[0], tuple):
        items = [(str(name), float(p)) for name, p in p_values]  # type: ignore[misc]
    else:
        items = [(f"p{i}", float(p)) for i, p in enumerate(p_values)]  # type: ignore[arg-type]

    for name, p in items:
        if not np.isfinite(p) or not (0.0 <= p <= 1.0):
            raise ValueError(f"p-value out of range for {name}: {p}")

    m = len(items)
    order = sorted(range(m), key=lambda i: items[i][1])
    sorted_items = [items[i] for i in order]

    raw_adj = [min(p * m / (rank + 1), 1.0) for rank, (_, p) in enumerate(sorted_items)]
    # enforce monotonicity from the bottom: q_(k) <= q_(k+1)
    for k in range(m - 2, -1, -1):
        raw_adj[k] = min(raw_adj[k], raw_adj[k + 1])

    bh_thresholds = [alpha * (rank + 1) / m for rank in range(m)]

    sorted_results = [
        BHResult(
            name=name,
            raw_p=float(p),
            adjusted_p=float(adj),
            bh_threshold=float(thr),
            significant=adj <= alpha,
        )
        for (name, p), adj, thr in zip(sorted_items, raw_adj, bh_thresholds)
    ]

    # restore original input order
    out = [None] * m  # type: ignore[var-annotated]
    for sorted_idx, original_idx in enumerate(order):
        out[original_idx] = sorted_results[sorted_idx]
    return out  # type: ignore[return-value]
