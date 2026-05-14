"""Shared validation helpers for paired forecast-comparison inputs."""
from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

MissingPolicy = Literal["raise", "drop"]


def validate_missing_policy(missing: str) -> None:
    if missing not in {"raise", "drop"}:
        raise ValueError("missing must be 'raise' or 'drop'")


def as_float_array(x: ArrayLike, name: str) -> NDArray[np.float64]:
    try:
        return np.asarray(x, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc


def paired_float_arrays(
    a: ArrayLike,
    b: ArrayLike,
    *,
    name_a: str = "loss_a",
    name_b: str = "loss_b",
    missing: MissingPolicy = "raise",
    ravel: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return paired numeric arrays with explicit missing-value handling.

    With ``missing='raise'`` any NaN or infinite value raises. With
    ``missing='drop'`` paired rows/elements containing non-finite values are
    removed from both arrays before returning.
    """
    validate_missing_policy(missing)
    arr_a = as_float_array(a, name_a)
    arr_b = as_float_array(b, name_b)
    if arr_a.shape != arr_b.shape:
        raise ValueError(
            f"{name_a} and {name_b} must have the same shape, "
            f"got {arr_a.shape} vs {arr_b.shape}"
        )

    if ravel:
        arr_a = arr_a.ravel()
        arr_b = arr_b.ravel()

    finite = np.isfinite(arr_a) & np.isfinite(arr_b)
    if not np.all(finite):
        if missing == "raise":
            raise ValueError("inputs contain NaN or infinite values")
        arr_a = arr_a[finite]
        arr_b = arr_b[finite]

    return arr_a.astype(float, copy=False), arr_b.astype(float, copy=False)


def finite_1d_array(x: ArrayLike, name: str, *, missing: MissingPolicy = "raise") -> NDArray[np.float64]:
    validate_missing_policy(missing)
    arr = as_float_array(x, name).ravel()
    finite = np.isfinite(arr)
    if not np.all(finite):
        if missing == "raise":
            raise ValueError(f"{name} contains NaN or infinite values")
        arr = arr[finite]
    return arr.astype(float, copy=False)


def require_finite_array(x: ArrayLike, name: str) -> NDArray[np.float64]:
    arr = as_float_array(x, name)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return arr.astype(float, copy=False)
