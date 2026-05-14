import numpy as np
import pytest

from forecast_compare.comparison import compare_models
from forecast_compare.mcs import model_confidence_set


def test_model_confidence_set_removes_strictly_dominated_model():
    rng = np.random.default_rng(0)
    n = 160
    base = rng.normal(loc=1.0, scale=0.15, size=n)
    losses = {
        "m0": base + rng.normal(scale=0.05, size=n),
        "m1": base + rng.normal(scale=0.05, size=n),
        "m2": base + rng.normal(scale=0.05, size=n),
        "m3": base + 0.6 + rng.normal(scale=0.05, size=n),
    }

    res = model_confidence_set(losses, n_bootstrap=500, block_length=1, seed=0)

    assert res.included == ["m0", "m1", "m2"]
    assert res.eliminated == ["m3"]
    assert res.pvalues[0] < 0.05
    assert res.pvalues[-1] >= 0.05
    assert "included: m0, m1, m2" in res.summary()


def test_compare_models_populates_mcs_set():
    rng = np.random.default_rng(1)
    n = 120
    base = rng.normal(size=n)
    losses = {
        "a": base + rng.normal(scale=0.05, size=n),
        "b": base + rng.normal(scale=0.05, size=n),
        "c": base + 0.5 + rng.normal(scale=0.05, size=n),
    }

    report = compare_models(
        losses,
        family_method="mcs",
        n_bootstrap=400,
        block_length=1,
        seed=1,
    )

    assert report.family_method == "mcs"
    assert report.mcs_set == ["a", "b"]


def test_model_confidence_set_validates_inputs():
    with pytest.raises(ValueError, match="at least two"):
        model_confidence_set({"a": [1.0, 2.0]})
    with pytest.raises(ValueError, match="positive integer"):
        model_confidence_set({"a": [1, 2], "b": [1, 2]}, n_bootstrap=0)
    with pytest.raises(ValueError, match="same length"):
        model_confidence_set({"a": [1, 2], "b": [1, 2, 3]})
    with pytest.raises(ValueError, match="NaN"):
        model_confidence_set({"a": [1.0, np.nan], "b": [1.0, 2.0]})
    with pytest.raises(ValueError, match="test_statistic"):
        model_confidence_set({"a": [1, 2], "b": [1, 2]}, test_statistic="bad")
