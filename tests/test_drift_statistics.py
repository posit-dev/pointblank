import sys

import polars as pl
import pytest

import pointblank as pb
from pointblank.datascan import (
    DataScan,
    DataScanDiff,
    _compute_ks_statistic,
    _compute_psi_categorical,
    _compute_psi_numeric,
    _homogeneity_p_value,
)


# ── PSI numeric ─────────────────────────────────────────────────────────────


def test_psi_numeric_identical():
    vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    psi = _compute_psi_numeric(vals, vals)
    assert psi is not None
    assert psi == pytest.approx(0.0, abs=1e-3)


def test_psi_numeric_slight_shift():
    base = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    cur = [1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5]
    psi = _compute_psi_numeric(base, cur)
    assert psi is not None
    assert psi < 0.25


def test_psi_numeric_major_shift():
    base = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    cur = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0]
    psi = _compute_psi_numeric(base, cur)
    assert psi is not None
    assert psi > 0.25


@pytest.mark.parametrize("scale", [1.0, 1e9])
def test_psi_numeric_values_outside_the_baseline_range(scale):
    base = [v * scale for v in range(100)]
    # The highest tenth of the values moves below the range, or the lowest tenth moves above it
    below = _compute_psi_numeric(base, base[:90] + [-5.0 * scale] * 10)
    above = _compute_psi_numeric(base, base[10:] + [200.0 * scale] * 10)
    assert below is not None
    assert below > 0.25
    assert above == pytest.approx(below)


@pytest.mark.parametrize(
    "low, high",
    [
        (1.0, 2.0),
        (1_000_000.0, 2_000_000.0),
        (-20e9, -10e9),
        (0.0, sys.float_info.max),
    ],
)
def test_psi_numeric_two_values_at_any_scale(low, high):
    # From 2**20, adding 1e-10 to a float doesn't change it, so the maximum needs its own bin
    psi = _compute_psi_numeric([low] * 80 + [high] * 20, [low] * 20 + [high] * 80)
    assert psi == pytest.approx(1.663553)


@pytest.mark.parametrize("scale", [1.0, 1_000_000.0])
def test_psi_numeric_three_values_at_any_scale(scale):
    # Only the two highest values change, so the PSI is 0 if they share a bin
    low, mid, high = scale, 2 * scale, 3 * scale
    base = [low] * 34 + [mid] * 33 + [high] * 33
    cur = [low] * 34 + [mid] * 3 + [high] * 63
    assert _compute_psi_numeric(base, cur) == pytest.approx(0.913357)


@pytest.mark.parametrize("value", [5.0, 5e9, -5e9])
def test_psi_numeric_constant(value):
    assert _compute_psi_numeric([value] * 20, [value] * 20) is None


@pytest.mark.parametrize(
    "base, cur",
    [
        ({0: 95, 1: 5}, {0: 50, 1: 50}),  # A flag that's rarely 1
        ({0: 5, 1: 95}, {0: 50, 1: 50}),  # A flag that's rarely 0
        ({-1: 3, 0: 94, 1: 3}, {-1: 3, 0: 47, 1: 50}),
        ({0: 85, 1: 4, 2: 11}, {0: 45, 1: 44, 2: 11}),
        ({0: 95, 1: 5}, {-1: 50, 0: 45, 1: 5}),
        ({5: 100}, {900: 100}),
        ({5: 100}, {1: 100}),
        ({0: 95, 1: 5}, {0: 95, 1: 5}),
    ],
)
@pytest.mark.parametrize("scale", [1.0, 1e9])
def test_psi_numeric_repeated_values(base, cur, scale):
    # With a few repeated values, the PSI is the same as that of the values as categories
    base_vals = [value * scale for value, n in base.items() for _ in range(n)]
    cur_vals = [value * scale for value, n in cur.items() for _ in range(n)]
    assert _compute_psi_numeric(base_vals, cur_vals) == pytest.approx(
        _compute_psi_categorical(base, cur)
    )


def test_psi_numeric_mostly_zero():
    base = [0.0] * 92 + [10.0 + i for i in range(8)]
    cur = [0.0] * 40 + [1.0 + i / 60 for i in range(60)]
    # 92% and 40% of the values are 0, and 8% and 60% are above it
    expected = _compute_psi_categorical({"0": 92, "above": 8}, {"0": 40, "above": 60})
    assert _compute_psi_numeric(base, cur) == pytest.approx(expected)


def test_psi_numeric_repeated_values_in_a_small_column():
    # The values above each repeated value start the next bin, so no (empty) bins are added
    base = [2.0, 3.0, 6.0, 2.0, 8.0, 4.0, 7.0, 4.0, 3.0, 3.0, 4.0]
    cur = [*base, 2.0, 1.0]
    psi = _compute_psi_numeric(base, cur)
    assert psi is not None
    assert psi < 0.1


def test_rare_flag_drift_is_an_issue():
    base = pl.DataFrame({"id": range(100), "flag": [0] * 95 + [1] * 5})
    cur = pl.DataFrame({"id": range(100, 200), "flag": [0] * 50 + [1] * 50})

    diff = DataScan(data=cur).compare(DataScan(data=base))
    flag_diff = next(d for d in diff.column_diffs if d.colname == "flag")
    assert flag_diff.drift_scores["psi"] == pytest.approx(1.324998)

    splits = pb.check_splits(train=base, test=cur, columns="id", drift_columns="flag")
    assert splits.drift[0]["level"] == "major"
    assert not splits.ok

    synthetic = pb.check_synthetic(cur, seed=base, fidelity_columns="flag")
    assert synthetic.fidelity[0]["level"] == "major"


def test_psi_numeric_too_few_values():
    assert _compute_psi_numeric([1.0, 2.0], [3.0, 4.0]) is None
    assert _compute_psi_numeric([1e9], [2e9]) is None


def test_psi_numeric_empty():
    assert _compute_psi_numeric([], []) is None


# ── PSI categorical ─────────────────────────────────────────────────────────


def test_psi_categorical_identical():
    freqs = {"a": 50, "b": 30, "c": 20}
    psi = _compute_psi_categorical(freqs, freqs)
    assert psi is not None
    assert psi == pytest.approx(0.0, abs=1e-6)


def test_psi_categorical_shifted():
    base = {"a": 50, "b": 30, "c": 20}
    cur = {"a": 20, "b": 30, "c": 50}
    psi = _compute_psi_categorical(base, cur)
    assert psi is not None
    assert psi > 0.0


def test_psi_categorical_new_category():
    base = {"a": 50, "b": 50}
    cur = {"a": 40, "b": 40, "c": 20}
    psi = _compute_psi_categorical(base, cur)
    assert psi is not None
    assert psi > 0.0


def test_psi_categorical_empty():
    assert _compute_psi_categorical({}, {}) is None


# ── KS statistic ────────────────────────────────────────────────────────────


def test_ks_identical():
    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    result = _compute_ks_statistic(vals, vals)
    assert result is not None
    assert result["statistic"] == 0.0
    assert result["p_value"] == 1.0


def test_ks_different_distributions():
    base = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    cur = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0]
    result = _compute_ks_statistic(base, cur)
    assert result is not None
    assert result["statistic"] == 1.0
    assert result["p_value"] < 0.05


def test_ks_too_few_values():
    assert _compute_ks_statistic([1.0], [2.0]) is None


# ── Integration: DataScanDiff with drift scores ─────────────────────────────


def test_drift_scores_numeric_column():
    base = pl.DataFrame({"x": list(range(100))})
    cur = pl.DataFrame({"x": list(range(50, 150))})

    diff = DataScan(data=cur).compare(DataScan(data=base))
    x_diff = next(d for d in diff.column_diffs if d.colname == "x")

    assert "psi" in x_diff.drift_scores
    assert "ks_statistic" in x_diff.drift_scores
    assert "ks_p_value" in x_diff.drift_scores
    assert x_diff.drift_scores["psi"] > 0.0


def test_drift_of_large_values():
    base = pl.DataFrame({"x": [1_000_000] * 80 + [2_000_000] * 20})
    cur = pl.DataFrame({"x": [1_000_000] * 20 + [2_000_000] * 80})

    diff = DataScan(data=cur).compare(DataScan(data=base))
    assert diff.column_diffs[0].drift_scores["psi"] == pytest.approx(1.663553)

    splits = pb.check_splits(train=base, test=cur, drift_columns="x")
    synthetic = pb.check_synthetic(cur, base, fidelity_columns="x")
    for row in (splits.drift[0], synthetic.fidelity[0]):
        assert row["kind"] == "numeric"
        assert row["psi"] == pytest.approx(1.663553)
        assert row["level"] == "major"


def test_drift_scores_categorical_column():
    base = pl.DataFrame({"cat": ["a"] * 50 + ["b"] * 30 + ["c"] * 20})
    cur = pl.DataFrame({"cat": ["a"] * 20 + ["b"] * 30 + ["c"] * 50})

    diff = DataScan(data=cur).compare(DataScan(data=base))
    cat_diff = next(d for d in diff.column_diffs if d.colname == "cat")

    assert "psi" in cat_diff.drift_scores
    assert "ks_statistic" not in cat_diff.drift_scores


def test_drift_scores_identical_data():
    df = pl.DataFrame({"x": list(range(20)), "y": ["a"] * 10 + ["b"] * 10})
    scan = DataScan(data=df)
    diff = scan.compare(scan)

    for d in diff.column_diffs:
        assert d.drift_scores == {}, f"{d.colname} has unexpected drift scores"
    assert not diff.has_changes


def test_drift_scores_no_raw_data():
    df = pl.DataFrame({"x": list(range(20))})
    scan = DataScan(data=df)
    restored = DataScan.from_dict(scan.to_dict())

    diff_data = DataScan(data=pl.DataFrame({"x": list(range(50, 70))}))
    diff = diff_data.compare(restored)

    x_diff = next(d for d in diff.column_diffs if d.colname == "x")
    assert "ks_statistic" not in x_diff.drift_scores
    assert "psi" not in x_diff.drift_scores


def test_drift_scores_in_to_dict():
    base = pl.DataFrame({"x": list(range(100))})
    cur = pl.DataFrame({"x": list(range(50, 150))})

    diff = DataScan(data=cur).compare(DataScan(data=base))
    d = diff.to_dict()

    assert "drift_scores" in d
    assert "x" in d["drift_scores"]
    assert "psi" in d["drift_scores"]["x"]


def test_drift_scores_in_tabular_report():
    from great_tables import GT

    base = pl.DataFrame({"x": list(range(100))})
    cur = pl.DataFrame({"x": list(range(50, 150))})

    diff = DataScan(data=cur).compare(DataScan(data=base))
    report = diff.get_tabular_report()
    assert isinstance(report, GT)


def test_drift_scores_not_in_report_when_absent():
    from great_tables import GT

    scan = DataScan.from_dict(
        {
            "metadata": {"row_count": 5, "columns": ["x"]},
            "columns": [
                {"colname": "x", "coltype": "Int64", "statistics": {}, "sample_data": []},
            ],
        }
    )
    diff = scan.compare(scan)
    report = diff.get_tabular_report()
    assert isinstance(report, GT)


def test_drift_type_changed_no_scores():
    base = pl.DataFrame({"x": [1, 2, 3]})
    cur = pl.DataFrame({"x": ["a", "b", "c"]})

    diff = DataScan(data=cur).compare(DataScan(data=base))
    x_diff = next(d for d in diff.column_diffs if d.colname == "x")
    assert x_diff.status == "type_changed"
    assert x_diff.drift_scores == {}


def test_drift_added_removed_no_scores():
    base = pl.DataFrame({"a": [1, 2]})
    cur = pl.DataFrame({"b": [3, 4]})

    diff = DataScan(data=cur).compare(DataScan(data=base))
    for d in diff.column_diffs:
        assert d.drift_scores == {}


# ── PSI interpretation thresholds ────────────────────────────────────────────


def test_psi_no_drift_threshold():
    """PSI < 0.1 indicates no significant drift."""
    base = list(range(100))
    cur = [x + 1 for x in base]
    base_f = [float(x) for x in base]
    cur_f = [float(x) for x in cur]
    psi = _compute_psi_numeric(base_f, cur_f)
    assert psi is not None
    assert psi < 0.1


def test_psi_major_drift_threshold():
    """PSI > 0.25 indicates significant population shift."""
    import random

    random.seed(42)
    base = [random.gauss(0, 1) for _ in range(200)]
    cur = [random.gauss(5, 1) for _ in range(200)]
    psi = _compute_psi_numeric(base, cur)
    assert psi is not None
    assert psi > 0.25


def test_boolean_column_drift():
    base = pl.DataFrame({"flag": [True] * 80 + [False] * 20})
    cur = pl.DataFrame({"flag": [True] * 50 + [False] * 50})

    diff = DataScan(data=cur).compare(DataScan(data=base))
    flag_diff = next(d for d in diff.column_diffs if d.colname == "flag")
    assert "psi" in flag_diff.drift_scores
    assert flag_diff.drift_scores["psi"] > 0.0


# ── Edge cases ───────────────────────────────────────────────────────────────


def test_nulls_in_numeric_column():
    base = pl.DataFrame({"x": [1.0, 2.0, None, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]})
    cur = pl.DataFrame(
        {
            "x": [
                100.0,
                None,
                300.0,
                400.0,
                500.0,
                600.0,
                700.0,
                800.0,
                900.0,
                1000.0,
                1100.0,
                1200.0,
            ]
        }
    )

    diff = DataScan(data=cur).compare(DataScan(data=base))
    x_diff = next(d for d in diff.column_diffs if d.colname == "x")
    assert "psi" in x_diff.drift_scores
    assert x_diff.drift_scores["psi"] > 0.0


@pytest.mark.parametrize("backend", ["polars", "pandas", "pyarrow"])
def test_nan_in_numeric_column(backend):
    # NaN is left out of the drift scores, as with a null, so every backend gives the same scores
    base = pl.DataFrame({"x": [float(i) for i in range(20)]})
    cur = pl.DataFrame({"x": [float(i) * 1.5 for i in range(20)] + [float("nan")] * 5})
    if backend == "pandas":
        base, cur = base.to_pandas(), cur.to_pandas()
    elif backend == "pyarrow":
        base, cur = base.to_arrow(), cur.to_arrow()

    diff = DataScan(data=cur).compare(DataScan(data=base))
    x_diff = next(d for d in diff.column_diffs if d.colname == "x")
    assert x_diff.drift_scores["psi"] == pytest.approx(0.623832)
    assert x_diff.drift_scores["ks_statistic"] == pytest.approx(0.35)
    assert x_diff.drift_scores["ks_p_value"] == pytest.approx(0.174533)


def test_nulls_in_categorical_column():
    base = pl.DataFrame({"cat": ["a", "a", "b", None, "b", "a", "b", "a", "b", "a"]})
    cur = pl.DataFrame({"cat": ["c", "c", "c", None, None, "c", "a", "a", "a", "a"]})

    diff = DataScan(data=cur).compare(DataScan(data=base))
    cat_diff = next(d for d in diff.column_diffs if d.colname == "cat")
    assert "psi" in cat_diff.drift_scores


def test_all_null_column():
    base = pl.DataFrame({"x": pl.Series([None, None, None], dtype=pl.Float64)})
    cur = pl.DataFrame({"x": pl.Series([None, None, None], dtype=pl.Float64)})

    diff = DataScan(data=cur).compare(DataScan(data=base))
    x_diff = next(d for d in diff.column_diffs if d.colname == "x")
    assert x_diff.drift_scores == {}


def test_constant_numeric_column():
    base = pl.DataFrame({"x": [5.0] * 20})
    cur = pl.DataFrame({"x": [5.0] * 20})

    diff = DataScan(data=cur).compare(DataScan(data=base))
    x_diff = next(d for d in diff.column_diffs if d.colname == "x")
    assert "psi" not in x_diff.drift_scores


def test_single_category():
    base = pl.DataFrame({"cat": ["a"] * 20})
    cur = pl.DataFrame({"cat": ["a"] * 20})

    diff = DataScan(data=cur).compare(DataScan(data=base))
    cat_diff = next(d for d in diff.column_diffs if d.colname == "cat")
    assert cat_diff.drift_scores == {}


def test_category_disappears():
    base = {"a": 50, "b": 30, "c": 20}
    cur = {"a": 80, "b": 20}
    psi = _compute_psi_categorical(base, cur)
    assert psi is not None
    assert psi > 0.0


def test_category_appears():
    base = {"a": 80, "b": 20}
    cur = {"a": 50, "b": 30, "c": 20}
    psi = _compute_psi_categorical(base, cur)
    assert psi is not None
    assert psi > 0.0


def test_asymmetric_sizes():
    base = pl.DataFrame({"x": list(range(20))})
    cur = pl.DataFrame({"x": list(range(1000))})

    diff = DataScan(data=cur).compare(DataScan(data=base))
    x_diff = next(d for d in diff.column_diffs if d.colname == "x")
    assert "psi" in x_diff.drift_scores
    assert "ks_statistic" in x_diff.drift_scores


def test_negative_and_zero_values():
    base = pl.DataFrame({"x": [-10.0, -5.0, 0.0, 5.0, 10.0, -8.0, -3.0, 2.0, 7.0, 12.0]})
    cur = pl.DataFrame({"x": [-100.0, -50.0, 0.0, 50.0, 100.0, -80.0, -30.0, 20.0, 70.0, 120.0]})

    diff = DataScan(data=cur).compare(DataScan(data=base))
    x_diff = next(d for d in diff.column_diffs if d.colname == "x")
    assert "psi" in x_diff.drift_scores
    assert x_diff.drift_scores["psi"] > 0.0


def test_psi_is_non_negative():
    import random

    random.seed(99)
    for _ in range(10):
        base = [random.gauss(0, 1) for _ in range(100)]
        cur = [random.gauss(random.uniform(-2, 2), 1) for _ in range(100)]
        psi = _compute_psi_numeric(base, cur)
        if psi is not None:
            assert psi >= 0.0, f"PSI should be non-negative, got {psi}"


def test_ks_overlapping_distributions():
    import random

    random.seed(42)
    base = [random.gauss(0, 1) for _ in range(100)]
    cur = [random.gauss(0.5, 1) for _ in range(100)]
    result = _compute_ks_statistic(base, cur)
    assert result is not None
    assert 0.0 < result["statistic"] < 1.0
    assert 0.0 < result["p_value"] < 1.0


def test_mixed_column_types():
    base = pl.DataFrame(
        {
            "num": list(range(20)),
            "cat": ["a"] * 10 + ["b"] * 10,
            "flag": [True] * 15 + [False] * 5,
        }
    )
    cur = pl.DataFrame(
        {
            "num": list(range(50, 70)),
            "cat": ["a"] * 5 + ["b"] * 10 + ["c"] * 5,
            "flag": [True] * 10 + [False] * 10,
        }
    )

    diff = DataScan(data=cur).compare(DataScan(data=base))

    num_diff = next(d for d in diff.column_diffs if d.colname == "num")
    assert "psi" in num_diff.drift_scores
    assert "ks_statistic" in num_diff.drift_scores

    cat_diff = next(d for d in diff.column_diffs if d.colname == "cat")
    assert "psi" in cat_diff.drift_scores
    assert "ks_statistic" not in cat_diff.drift_scores

    flag_diff = next(d for d in diff.column_diffs if d.colname == "flag")
    assert "psi" in flag_diff.drift_scores


@pytest.mark.parametrize(
    "base, cur, p_value",
    [
        # (the p-values of `scipy.stats.chi2_contingency(correction=False)`)
        ([50, 50], [63, 37], 0.0637),
        ([20, 30, 50], [35, 30, 35], 0.0344),
        ([20, 30, 50, 0], [35, 30, 35, 0], 0.0344),
    ],
)
def test_homogeneity_p_value(base, cur, p_value):
    assert _homogeneity_p_value(base, cur) == pytest.approx(p_value, abs=0.005)
    assert _homogeneity_p_value(cur, base) == pytest.approx(p_value, abs=0.005)


def test_homogeneity_p_value_with_nothing_to_compare():
    assert _homogeneity_p_value([], []) == 1.0
    assert _homogeneity_p_value([10], [20]) == 1.0
    assert _homogeneity_p_value([1, 2], [0, 0]) == 1.0
    assert _homogeneity_p_value([500, 500], [500, 500]) > 0.9
