import numpy as np
import pytest

from forecast_compare.bootstrap import paired_bootstrap_ci, cluster_bootstrap_ci


def test_paired_zero_diff_includes_zero():
    rng = np.random.default_rng(0)
    a = rng.standard_normal(500)
    b = a + rng.standard_normal(500) * 0.01  # essentially equal
    res = paired_bootstrap_ci(a, b, n_bootstrap=2000, seed=0)
    assert res.ci_lower < 0 < res.ci_upper
    assert res.pvalue > 0.05


def test_paired_clear_diff_excludes_zero():
    rng = np.random.default_rng(1)
    a = rng.standard_normal(500) + 1.0
    b = rng.standard_normal(500)
    res = paired_bootstrap_ci(a, b, n_bootstrap=2000, seed=1)
    assert res.ci_lower > 0
    assert res.pvalue < 0.05
    assert res.mean_diff == pytest.approx((a - b).mean())


def test_paired_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        paired_bootstrap_ci(np.zeros(5), np.zeros(6))


def test_paired_validates_n_bootstrap_and_missing_policy():
    with pytest.raises(ValueError, match="positive integer"):
        paired_bootstrap_ci([1.0, 2.0], [0.0, 0.0], n_bootstrap=0)

    with pytest.raises(ValueError, match="NaN"):
        paired_bootstrap_ci([1.0, np.nan, 2.0], [0.0, 0.0, 0.0])

    res = paired_bootstrap_ci(
        [1.0, np.nan, 2.0],
        [0.0, 0.0, 0.0],
        n_bootstrap=50,
        missing="drop",
        seed=0,
    )
    assert res.mean_diff == pytest.approx(1.5)


def test_cluster_preserves_within_cluster_dependence():
    # Construct strong within-day correlation in the LOSS DIFFERENTIAL: each
    # day's differential shares a common shock, so iid bootstrap will
    # underestimate the variance of the mean.
    rng = np.random.default_rng(2)
    n_days = 40
    per_day = 50
    a, b, cluster = [], [], []
    for d in range(n_days):
        shock = rng.standard_normal()  # shock affects only `a`, not `b`
        a.extend([shock + rng.standard_normal() * 0.1 + 0.05 for _ in range(per_day)])
        b.extend([rng.standard_normal() * 0.1 for _ in range(per_day)])
        cluster.extend([d] * per_day)
    a = np.asarray(a)
    b = np.asarray(b)
    iid = paired_bootstrap_ci(a, b, n_bootstrap=2000, seed=0)
    clus = cluster_bootstrap_ci(a, b, cluster=cluster, n_bootstrap=2000, seed=0)
    iid_width = iid.ci_upper - iid.ci_lower
    clus_width = clus.ci_upper - clus.ci_lower
    # cluster CI should be substantially wider since iid bootstrap ignores
    # within-day dependence in the differential
    assert clus_width > iid_width * 3


def test_cluster_requires_matching_label_length():
    with pytest.raises(ValueError):
        cluster_bootstrap_ci([1.0, 2.0], [1.0, 2.0], cluster=[1])


def test_cluster_weighting_options_differ_with_unequal_sizes():
    a = np.array([1.0, 1.0, 10.0])
    b = np.zeros(3)
    cluster = ["small", "small", "large"]

    obs = cluster_bootstrap_ci(
        a, b, cluster=cluster, n_bootstrap=100, seed=0, cluster_weighting="observation"
    )
    clus = cluster_bootstrap_ci(
        a, b, cluster=cluster, n_bootstrap=100, seed=0, cluster_weighting="cluster"
    )

    assert obs.mean_diff == pytest.approx(4.0)
    assert clus.mean_diff == pytest.approx(5.5)


def test_seed_reproducible():
    rng = np.random.default_rng(3)
    a = rng.standard_normal(100)
    b = rng.standard_normal(100)
    r1 = paired_bootstrap_ci(a, b, n_bootstrap=500, seed=42)
    r2 = paired_bootstrap_ci(a, b, n_bootstrap=500, seed=42)
    assert r1.ci_lower == r2.ci_lower
    assert r1.ci_upper == r2.ci_upper
    assert r1.pvalue == r2.pvalue
