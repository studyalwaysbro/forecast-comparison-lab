"""Common forecast loss functions.

Each function returns a per-observation loss array of the same length as the
inputs; tests like Diebold-Mariano consume the loss *differential* between
two forecasts on the same target.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from forecast_compare.validation import require_finite_array


def _paired_numeric_inputs(
    y_true: ArrayLike, y_pred: ArrayLike, pred_name: str = "y_pred"
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    yt = require_finite_array(y_true, "y_true")
    yp = require_finite_array(y_pred, pred_name)
    if yt.shape != yp.shape:
        raise ValueError(
            f"y_true and {pred_name} must have the same shape, "
            f"got {yt.shape} vs {yp.shape}"
        )
    return yt, yp


def _is_missing_or_infinite(arr: np.ndarray) -> bool:
    if np.issubdtype(arr.dtype, np.number):
        return bool(np.any(~np.isfinite(arr.astype(float, copy=False))))
    for value in arr.ravel():
        if value is None:
            return True
        try:
            if not np.isfinite(float(value)):
                return True
        except (TypeError, ValueError):
            continue
    return False


def _paired_label_inputs(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.shape != yp.shape:
        raise ValueError(
            f"y_true and y_pred must have the same shape, got {yt.shape} vs {yp.shape}"
        )
    if _is_missing_or_infinite(yt) or _is_missing_or_infinite(yp):
        raise ValueError("y_true and y_pred must not contain NaN or infinite values")
    return yt, yp


def squared_error(y_true: ArrayLike, y_pred: ArrayLike) -> NDArray[np.float64]:
    y_true, y_pred = _paired_numeric_inputs(y_true, y_pred)
    return (y_true - y_pred) ** 2


def absolute_error(y_true: ArrayLike, y_pred: ArrayLike) -> NDArray[np.float64]:
    y_true, y_pred = _paired_numeric_inputs(y_true, y_pred)
    return np.abs(y_true - y_pred)


def quantile_loss(y_true: ArrayLike, y_pred: ArrayLike, q: float) -> NDArray[np.float64]:
    if not 0.0 < q < 1.0:
        raise ValueError("q must be in (0, 1)")
    y_true, y_pred = _paired_numeric_inputs(y_true, y_pred)
    err = y_true - y_pred
    return np.maximum(q * err, (q - 1.0) * err)


def log_loss(
    y_true: ArrayLike, y_proba: ArrayLike, eps: float = 1e-15
) -> NDArray[np.float64]:
    """Binary log loss (cross-entropy) per observation.

    y_true must be 0/1; y_proba is P(y=1).
    """
    if not 0.0 < eps < 0.5:
        raise ValueError("eps must be in (0, 0.5)")
    y_true, y_proba = _paired_numeric_inputs(y_true, y_proba, "y_proba")
    if not np.all((y_true == 0.0) | (y_true == 1.0)):
        raise ValueError("y_true must contain only 0/1 values for log_loss")
    y_proba = np.clip(y_proba, eps, 1.0 - eps)
    return -(y_true * np.log(y_proba) + (1.0 - y_true) * np.log(1.0 - y_proba))


def zero_one_loss(y_true: ArrayLike, y_pred: ArrayLike) -> NDArray[np.float64]:
    y_true, y_pred = _paired_label_inputs(y_true, y_pred)
    return (y_true != y_pred).astype(float)
