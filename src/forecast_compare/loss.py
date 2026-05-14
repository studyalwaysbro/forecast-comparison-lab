"""Common forecast loss functions.

Each function returns a per-observation loss array of the same length as the
inputs; tests like Diebold-Mariano consume the loss *differential* between
two forecasts on the same target.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def squared_error(y_true: ArrayLike, y_pred: ArrayLike) -> NDArray[np.float64]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return (y_true - y_pred) ** 2


def absolute_error(y_true: ArrayLike, y_pred: ArrayLike) -> NDArray[np.float64]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return np.abs(y_true - y_pred)


def quantile_loss(y_true: ArrayLike, y_pred: ArrayLike, q: float) -> NDArray[np.float64]:
    if not 0.0 < q < 1.0:
        raise ValueError("q must be in (0, 1)")
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    return np.maximum(q * err, (q - 1.0) * err)


def log_loss(
    y_true: ArrayLike, y_proba: ArrayLike, eps: float = 1e-15
) -> NDArray[np.float64]:
    """Binary log loss (cross-entropy) per observation.

    y_true must be 0/1; y_proba is P(y=1).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_proba = np.clip(np.asarray(y_proba, dtype=float), eps, 1.0 - eps)
    return -(y_true * np.log(y_proba) + (1.0 - y_true) * np.log(1.0 - y_proba))


def zero_one_loss(y_true: ArrayLike, y_pred: ArrayLike) -> NDArray[np.float64]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return (y_true != y_pred).astype(float)
