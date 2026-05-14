import numpy as np
import pytest

from forecast_compare.loss import (
    absolute_error,
    log_loss,
    quantile_loss,
    squared_error,
    zero_one_loss,
)


@pytest.mark.parametrize(
    "fn,args",
    [
        (squared_error, ()),
        (absolute_error, ()),
        (quantile_loss, (0.5,)),
        (zero_one_loss, ()),
    ],
)
def test_loss_rejects_broadcasting_shapes(fn, args):
    y_true = np.arange(4.0).reshape(4, 1)
    y_pred = np.arange(4.0)
    with pytest.raises(ValueError, match="same shape"):
        fn(y_true, y_pred, *args)


@pytest.mark.parametrize(
    "fn,args",
    [
        (squared_error, ()),
        (absolute_error, ()),
        (quantile_loss, (0.5,)),
    ],
)
def test_numeric_losses_reject_nan_and_inf(fn, args):
    with pytest.raises(ValueError, match="NaN"):
        fn([1.0, np.nan], [1.0, 2.0], *args)
    with pytest.raises(ValueError, match="infinite"):
        fn([1.0, 2.0], [1.0, np.inf], *args)


def test_losses_preserve_matching_shape_without_broadcasting():
    y_true = np.array([[1.0, 2.0], [3.0, 4.0]])
    y_pred = np.ones((2, 2))
    out = squared_error(y_true, y_pred)
    assert out.shape == (2, 2)
    assert out.tolist() == [[0.0, 1.0], [4.0, 9.0]]


def test_log_loss_validates_binary_targets_shape_and_probabilities():
    with pytest.raises(ValueError, match="0/1"):
        log_loss([0, 2], [0.2, 0.8])
    with pytest.raises(ValueError, match="same shape"):
        log_loss(np.zeros((3, 1)), np.zeros(3))
    with pytest.raises(ValueError, match="NaN"):
        log_loss([0, 1], [0.2, np.nan])

    out = log_loss([0, 1], [0.25, 0.75])
    assert out == pytest.approx([-np.log(0.75), -np.log(0.75)])


def test_zero_one_loss_allows_non_numeric_labels_but_rejects_missing():
    out = zero_one_loss(["a", "b", "c"], ["a", "x", "c"])
    assert out.tolist() == [0.0, 1.0, 0.0]
    with pytest.raises(ValueError, match="NaN"):
        zero_one_loss(["a", np.nan], ["a", "b"])
