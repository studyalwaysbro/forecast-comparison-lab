import numpy as np

from forecast_compare.comparison import compare_models


def test_max_t_all_identical_models_have_equal_adjusted_pvalues():
    rng = np.random.default_rng(0)
    base = rng.normal(size=90)
    losses = {f"m{i}": base.copy() for i in range(4)}

    report = compare_models(losses, n_bootstrap=200, alpha=0.05, seed=0)
    adjusted = [row["adjusted_p"] for row in report.pairwise]

    assert adjusted == [1.0] * 6
    assert not any(row["significant"] for row in report.pairwise)


def test_max_t_family_error_control_under_equal_means():
    family_rejections = 0
    n_sims = 25
    for seed in range(500, 500 + n_sims):
        rng = np.random.default_rng(seed)
        base = rng.normal(loc=1.0, scale=0.5, size=80)
        losses = {f"m{i}": base + rng.normal(scale=0.2, size=80) for i in range(4)}
        report = compare_models(losses, n_bootstrap=150, alpha=0.05, seed=seed)
        family_rejections += any(row["significant"] for row in report.pairwise)

    assert family_rejections / n_sims <= 0.12


def test_max_t_detects_clear_best_model_without_loser_pair_rejections():
    rng = np.random.default_rng(10)
    n = 120
    base = rng.normal(loc=1.0, scale=0.2, size=n)
    losses = {"m0": base - 0.7 + rng.normal(scale=0.05, size=n)}
    for i in range(1, 5):
        losses[f"m{i}"] = base + rng.normal(scale=0.06, size=n)

    report = compare_models(losses, n_bootstrap=500, alpha=0.05, seed=10)

    with_best = [
        row for row in report.pairwise if row["model_a"] == "m0" or row["model_b"] == "m0"
    ]
    without_best = [
        row for row in report.pairwise if row["model_a"] != "m0" and row["model_b"] != "m0"
    ]
    assert len(with_best) == 4
    assert all(row["significant"] for row in with_best)
    assert sum(row["significant"] for row in without_best) <= 1
