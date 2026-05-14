import pytest

from forecast_compare.multiple_testing import bh_fdr


def test_empty_input_returns_empty():
    assert bh_fdr([]) == []


def test_all_significant_smallp():
    res = bh_fdr([("a", 0.001), ("b", 0.002), ("c", 0.003)], alpha=0.05)
    assert all(r.significant for r in res)
    # adjusted should be >= raw
    for r in res:
        assert r.adjusted_p >= r.raw_p


def test_none_significant_largep():
    res = bh_fdr([("a", 0.4), ("b", 0.5), ("c", 0.6)], alpha=0.05)
    assert not any(r.significant for r in res)


def test_classic_bh_example():
    # Benjamini-Hochberg's textbook 1995 example values
    pvals = [
        ("p1", 0.0001),
        ("p2", 0.0004),
        ("p3", 0.0019),
        ("p4", 0.0095),
        ("p5", 0.0201),
        ("p6", 0.0278),
        ("p7", 0.0298),
        ("p8", 0.3440),
        ("p9", 0.4590),
        ("p10", 0.3240),
        ("p11", 0.4262),
        ("p12", 0.5719),
        ("p13", 0.6528),
        ("p14", 0.7590),
        ("p15", 1.0000),
    ]
    res = bh_fdr(pvals, alpha=0.05)
    by_name = {r.name: r for r in res}
    # Top 4 are clearly < 0.05/m * rank
    for name in ["p1", "p2", "p3", "p4"]:
        assert by_name[name].significant, f"{name} should be significant"
    for name in ["p8", "p9", "p10", "p15"]:
        assert not by_name[name].significant, f"{name} should not be significant"


def test_monotonicity_enforced():
    # Construct a case where naive correction would break monotonicity
    res = bh_fdr([("a", 0.04), ("b", 0.05), ("c", 0.06)], alpha=0.10)
    # adjusted_p should be non-decreasing with raw_p
    sorted_by_raw = sorted(res, key=lambda r: r.raw_p)
    for i in range(len(sorted_by_raw) - 1):
        assert sorted_by_raw[i].adjusted_p <= sorted_by_raw[i + 1].adjusted_p


def test_input_order_preserved():
    res = bh_fdr([("z", 0.5), ("a", 0.001), ("m", 0.05)], alpha=0.05)
    assert [r.name for r in res] == ["z", "a", "m"]


def test_invalid_pvalue_rejected():
    with pytest.raises(ValueError):
        bh_fdr([("a", 1.5)])


def test_invalid_alpha_rejected():
    with pytest.raises(ValueError):
        bh_fdr([("a", 0.01)], alpha=0)


def test_bare_float_input_works():
    res = bh_fdr([0.001, 0.5, 0.9], alpha=0.05)
    assert len(res) == 3
    assert res[0].significant
    assert not res[1].significant
