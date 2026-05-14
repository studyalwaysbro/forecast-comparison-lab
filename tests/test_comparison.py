import numpy as np
import pytest

from forecast_compare.comparison import compare_models


def _losses() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    base = rng.normal(loc=1.0, scale=0.2, size=80)
    return {
        "m1": base,
        "m2": base + 0.10 + rng.normal(scale=0.05, size=80),
        "m3": base - 0.05 + rng.normal(scale=0.05, size=80),
    }


def test_compare_models_all_pairs_and_baseline_pairs():
    losses = _losses()

    all_pairs = compare_models(losses, family_method="none", n_bootstrap=200, seed=0)
    assert len(all_pairs.pairwise) == 3
    assert {(r["model_a"], r["model_b"]) for r in all_pairs.pairwise} == {
        ("m1", "m2"),
        ("m1", "m3"),
        ("m2", "m3"),
    }

    baseline = compare_models(
        losses, baseline="m1", family_method="none", n_bootstrap=200, seed=0
    )
    assert len(baseline.pairwise) == 2
    assert {(r["model_a"], r["model_b"]) for r in baseline.pairwise} == {
        ("m2", "m1"),
        ("m3", "m1"),
    }


def test_compare_models_warnings_fire_correctly():
    losses = _losses()
    iid = compare_models(losses, h=4, family_method="none", n_bootstrap=100)
    assert any("h>1" in warning for warning in iid.warnings)

    stationary = compare_models(
        losses, dependence="stationary", family_method="none", n_bootstrap=100, seed=1
    )
    assert any("automatic selection" in warning for warning in stationary.warnings)


def test_compare_models_to_pandas_schema_or_soft_import_message():
    report = compare_models(_losses(), family_method="bh_fdr", n_bootstrap=100, seed=0)
    expected = [
        "model_a",
        "model_b",
        "mean_diff",
        "dm_stat",
        "dm_p",
        "ci_lower",
        "ci_upper",
        "boot_p",
        "adjusted_p",
        "significant",
    ]
    try:
        df = report.to_pandas()
    except ImportError as exc:
        assert "as_dict" in str(exc)
    else:
        assert list(df.columns) == expected

    as_dict = report.to_dict()
    assert list(as_dict["pairwise"][0]) == expected
    assert report.summary().splitlines()[0].startswith("model_a")


def test_compare_models_missing_drop_common_rows_and_cluster_validation():
    losses = _losses()
    losses["m2"][3] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        compare_models(losses, family_method="none", n_bootstrap=50)

    report = compare_models(losses, missing="drop", family_method="none", n_bootstrap=50)
    assert len(report.pairwise) == 3

    with pytest.raises(ValueError, match="cluster labels"):
        compare_models(_losses(), dependence="cluster", family_method="none", n_bootstrap=50)


def test_compare_models_default_max_t_stepdown_runs():
    report = compare_models(_losses(), n_bootstrap=200, seed=3)
    assert report.family_method == "maxT_stepdown"
    assert len(report.pairwise) == 3
    for row in report.pairwise:
        assert 0.0 <= row["adjusted_p"] <= 1.0
