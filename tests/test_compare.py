from __future__ import annotations

import datetime
import json
import subprocess
import sys
from decimal import Decimal

import ibis
import narwhals as nw
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import pointblank as pb
from pointblank import _compare, _interrogation
from pointblank._compare import Comparison, SchemaDiff, compare


# Source and target tables covering every row status: ids 1 and 4 match (4 via NaN == null),
# id 2 changed, id 3 missing, id 5 extra, id 6 duplicated in the source, and one null key per side
SOURCE = {
    "id": [1, 2, 3, 4, 6, 6, None],
    "amount": [10.0, 20.0, 30.0, float("nan"), 1.0, 2.0, 9.0],
    "region": ["N", "S", "E", "W", "x", "y", "z"],
}
TARGET = {
    "id": [1, 2, 4, 5, 6, None],
    "amount": [10.0, 20.5, None, 50.0, 1.0, 8.0],
    "region": ["N", "S", "W", "N", "x", "q"],
}

EXPECTED_COUNTS = {"match": 2, "changed": 1, "missing": 2, "extra": 2, "dup_key": 2}


def _make(backend: str, data: dict, name: str):
    df = pl.DataFrame(data)
    if backend == "polars":
        return df
    if backend == "pandas":
        return df.to_pandas()
    if backend == "polars_lazy":
        return df.lazy()
    if backend == "duckdb":
        con = _make.con  # one connection so both tables can be joined in DuckDB
        return con.create_table(name, df, overwrite=True)
    raise ValueError(backend)


_make.con = ibis.duckdb.connect()

BACKENDS = ["polars", "pandas", "polars_lazy", "duckdb"]


def _native_rows(frame) -> list[dict]:
    return nw.from_native(frame).rows(named=True)


# ----------------------------------------------------------------------------------------------
# Row statuses and counts
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_keyed_status_counts_across_backends(backend):
    cmp = compare(_make(backend, SOURCE, "s"), _make(backend, TARGET, "t"), keys="id")

    assert isinstance(cmp, Comparison)
    assert cmp.status_counts == EXPECTED_COUNTS
    assert cmp.column_mismatches == {"amount": 1, "region": 0}
    assert cmp.n_source_rows == 7
    assert cmp.n_target_rows == 6
    assert cmp.n == 9
    assert cmp.n_passed == 2
    assert cmp.n_failed == 7
    assert not cmp.identical
    assert not bool(cmp)


@pytest.mark.parametrize("backend", BACKENDS)
def test_keyed_samples_across_backends(backend):
    cmp = compare(_make(backend, SOURCE, "s"), _make(backend, TARGET, "t"), keys="id")

    changed = _native_rows(cmp.rows("changed"))
    assert changed == [
        {
            "id": 2,
            "amount_source": 20.0,
            "amount_target": 20.5,
            "region_source": "S",
            "region_target": "S",
        }
    ]

    missing = _native_rows(cmp.rows("missing"))
    assert {r["region"] for r in missing} == {"E", "z"}  # id 3, plus the null-key source row

    extra = _native_rows(cmp.rows("extra"))
    assert {r["region"] for r in extra} == {"N", "q"}  # id 5, plus the null-key target row

    dup = _native_rows(cmp.rows("dup_key"))
    assert dup == [{"id": 6, "n_source": 2, "n_target": 1}]

    assert {r["id"] for r in _native_rows(cmp.rows("match"))} == {1, 4}


def test_samples_keep_eager_input_type():
    s, t = pl.DataFrame(SOURCE), pl.DataFrame(TARGET)
    assert isinstance(compare(s, t, keys="id").rows("changed"), pl.DataFrame)
    assert isinstance(
        compare(s.to_pandas(), t.to_pandas(), keys="id").rows("changed"), pd.DataFrame
    )
    # Lazy database backends are collected to Polars
    assert isinstance(
        compare(_make("duckdb", SOURCE, "s"), _make("duckdb", TARGET, "t"), keys="id").rows(
            "missing"
        ),
        pl.DataFrame,
    )


def test_mixed_backends_are_aligned():
    # A Pandas source (with a float key, because of the null) against a Polars lazy target
    cmp = compare(pl.DataFrame(SOURCE).to_pandas(), pl.DataFrame(TARGET).lazy(), keys="id")
    assert cmp.status_counts == EXPECTED_COUNTS


def test_identical_tables():
    df = pl.DataFrame({"id": [1, 2, 3], "x": ["a", "b", None]})
    cmp = compare(df, df.clone(), keys="id")

    assert cmp.identical
    assert bool(cmp)
    assert cmp.status_counts == {"match": 3, "changed": 0, "missing": 0, "extra": 0, "dup_key": 0}
    assert cmp.n_failed == 0
    assert len(cmp.rows("changed")) == 0


def test_empty_tables():
    df = pl.DataFrame({"id": [], "x": []}, schema={"id": pl.Int64, "x": pl.String})
    cmp = compare(df, df, keys="id")
    assert cmp.n == 0
    assert cmp.identical


def test_composite_keys():
    s = pl.DataFrame({"k1": [1, 1, 2], "k2": ["a", "b", "a"], "v": [1, 2, 3]})
    t = pl.DataFrame({"k1": [1, 1, 2], "k2": ["a", "b", "b"], "v": [1, 5, 3]})
    cmp = compare(s, t, keys=["k1", "k2"])

    assert cmp.status_counts == {"match": 1, "changed": 1, "missing": 1, "extra": 1, "dup_key": 0}
    assert _native_rows(cmp.rows("changed")) == [{"k1": 1, "k2": "b", "v_source": 2, "v_target": 5}]


def test_rows_limit_and_cache():
    s = pl.DataFrame({"id": list(range(100)), "v": [0] * 100})
    t = pl.DataFrame({"id": list(range(100)), "v": [1] * 100})
    cmp = compare(s, t, keys="id")

    assert cmp.n_changed == 100
    assert len(cmp.rows("changed", limit=5)) == 5
    assert cmp.rows("changed", limit=5) is cmp.rows("changed", limit=5)

    with pytest.raises(ValueError, match="status"):
        cmp.rows("bogus")


# ----------------------------------------------------------------------------------------------
# Duplicate and null keys
# ----------------------------------------------------------------------------------------------


def test_dup_key_units_use_larger_occurrence_count():
    s = pl.DataFrame({"id": [1, 1, 1, 2], "v": [1, 1, 1, 2]})
    t = pl.DataFrame({"id": [1, 1, 2, 3, 3], "v": [1, 1, 2, 3, 3]})
    cmp = compare(s, t, keys="id")

    # key 1: max(3, 2) = 3 units; key 3: max(0, 2) = 2 units
    assert cmp.n_dup_key == 5
    assert cmp.n_dup_key_values == 2
    assert cmp.n_match == 1
    assert cmp.n_source_rows == 4
    assert cmp.n_target_rows == 5
    dup = sorted(_native_rows(cmp.rows("dup_key")), key=lambda r: r["id"])
    assert dup == [{"id": 1, "n_source": 3, "n_target": 2}, {"id": 3, "n_source": 0, "n_target": 2}]


def test_dup_keys_compare_mode_reports_pairwise_differences():
    s = pl.DataFrame({"id": [1, 1, 2, 2], "a": [1, 1, 5, 5], "b": ["x", "x", "y", "y"]})
    t = pl.DataFrame({"id": [1, 2], "a": [1, 6], "b": ["x", "y"]})
    cmp = compare(s, t, keys="id", dup_keys="compare")

    # Status counts are the same as with "flag"
    assert cmp.n_dup_key == 4
    html = cmp.get_tabular_report().as_raw_html()
    assert "all pairs identical" in html  # key 1
    assert "pairs differ in" in html  # key 2 (column a)


def test_dup_keys_compare_with_composite_keys_only_uses_duplicated_keys():
    s = pl.DataFrame({"k1": [1, 1, 2], "k2": ["a", "a", "b"], "v": [1, 1, 1]})
    t = pl.DataFrame({"k1": [1, 2, 1], "k2": ["a", "b", "b"], "v": [2, 1, 1]})
    cmp = compare(s, t, keys=["k1", "k2"], dup_keys="compare")
    pairs = cmp._dup_pairs(limit=10)
    assert {(r["k1"], r["k2"]) for r in pairs.rows(named=True)} == {(1, "a")}


def test_null_keys_count_as_missing_and_extra():
    s = pl.DataFrame({"id": [1, None, None], "v": [1, 2, 3]})
    t = pl.DataFrame({"id": [1, None], "v": [1, 2]})
    cmp = compare(s, t, keys="id")
    assert cmp.status_counts == {"match": 1, "changed": 0, "missing": 2, "extra": 1, "dup_key": 0}


# ----------------------------------------------------------------------------------------------
# Positional mode
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["polars", "pandas", "polars_lazy"])
def test_positional_mode(backend):
    s = {"a": [1, 2, 3, 4], "b": ["w", "x", "y", "z"]}
    t = {"a": [1, 2, 9], "b": ["w", "X", "y"]}
    cmp = compare(_make(backend, s, "s"), _make(backend, t, "t"))

    assert cmp.mode == "positional"
    assert cmp.status_counts == {"match": 1, "changed": 2, "missing": 1, "extra": 0, "dup_key": 0}
    changed = _native_rows(cmp.rows("changed"))
    assert sorted(r["_row_num_"] for r in changed) == [2, 3]
    assert _native_rows(cmp.rows("missing"))[0]["_row_num_"] == 4


def test_positional_mode_requires_order_on_unordered_backends():
    s = _make("duckdb", {"a": [1, 2]}, "ps")
    t = _make("duckdb", {"a": [1, 3]}, "pt")
    with pytest.raises(ValueError, match="no defined row order"):
        compare(s, t)

    cmp = compare(s, t, order_by="a")
    assert cmp.status_counts["match"] == 1
    assert cmp.status_counts["changed"] == 1


# ----------------------------------------------------------------------------------------------
# Value comparison: nulls, NaN, tolerance, normalization, dtype differences
# ----------------------------------------------------------------------------------------------


def test_null_equal():
    s = pl.DataFrame({"id": [1, 2], "v": [None, 1]})
    t = pl.DataFrame({"id": [1, 2], "v": [None, None]})
    assert compare(s, t, keys="id").status_counts["changed"] == 1
    assert compare(s, t, keys="id", null_equal=False).status_counts["changed"] == 2


def test_nan_is_treated_as_null():
    s = pl.DataFrame({"id": [1, 2], "v": [float("nan"), float("nan")]})
    t = pl.DataFrame({"id": [1, 2], "v": [None, float("nan")]})
    assert compare(s, t, keys="id").identical


@pytest.mark.parametrize(
    "tolerance, n_changed",
    [
        # diffs: 1.0 -> 1.4 (0.4), 100.0 -> 100.9 (0.9), 5.0 -> 5.6 (0.6)
        (None, 3),
        (0.5, 2),  # global absolute tolerance: covers 0.4 only
        ({"atol": 0.5}, 2),
        ({"rtol": 0.01}, 2),  # 1% of |source|: covers 100 -> 100.9 only
        ({"atol": 0.5, "rtol": 0.01}, 1),  # bounds 0.51, 1.5, 0.55: only 5.0 -> 5.6 differs
        ({"v": 0.5}, 2),  # per-column
        ({"v": {"rtol": 0.01}}, 2),
    ],
)
def test_numeric_tolerance(tolerance, n_changed):
    s = pl.DataFrame({"id": [1, 2, 3], "v": [1.0, 100.0, 5.0]})
    t = pl.DataFrame({"id": [1, 2, 3], "v": [1.4, 100.9, 5.6]})
    assert compare(s, t, keys="id", tolerance=tolerance).n_changed == n_changed


@pytest.mark.parametrize("backend", [*BACKENDS, "pyarrow", "pandas_pyarrow"])
@pytest.mark.parametrize("dtype", [pl.UInt8, pl.UInt32, pl.UInt64])
@pytest.mark.parametrize("tolerance, n_changed", [(1, 1), (2, 0), ({"rtol": 0.25}, 0)])
def test_numeric_tolerance_with_unsigned_integers(backend, dtype, tolerance, n_changed):
    # `a - b` wraps around (or overflows) for unsigned integers when a source value is the smaller
    def make(values, name):
        df = pl.DataFrame({"id": [1, 2], "v": pl.Series(values, dtype=dtype)})
        if backend == "pyarrow":
            return df.to_arrow()
        if backend == "pandas_pyarrow":
            return df.to_pandas(use_pyarrow_extension_array=True)
        return _make(backend, df.to_dict(), name)

    s, t = make([5, 9], "s_unsigned"), make([6, 7], "t_unsigned")
    assert compare(s, t, keys="id", tolerance=tolerance).n_changed == n_changed


@pytest.mark.parametrize("backend", [*BACKENDS, "pyarrow", "pandas_pyarrow"])
@pytest.mark.parametrize(
    "dtype, low, high",
    [
        (pl.Int8, -120, 120),
        (pl.Int16, -32000, 32000),
        (pl.Int32, -2_000_000_000, 2_000_000_000),
        (pl.UInt8, 1, 255),
    ],
    ids=["int8", "int16", "int32", "uint8"],
)
def test_numeric_tolerance_with_narrow_integers(backend, dtype, low, high):
    # The values are further apart than their type can hold, so `a - b` wraps around to a small
    # number (or raises) unless they're widened first
    def make(values, name):
        df = pl.DataFrame({"id": [1, 2], "v": pl.Series(values, dtype=dtype)})
        if backend == "pyarrow":
            return df.to_arrow()
        if backend == "pandas_pyarrow":
            return df.to_pandas(use_pyarrow_extension_array=True)
        return _make(backend, df.to_dict(), name)

    s, t = make([high, low], "s_narrow"), make([low, high], "t_narrow")
    assert compare(s, t, keys="id", tolerance=20).n_changed == 2


@pytest.mark.parametrize("backend", [*BACKENDS, "pyarrow", "pandas_pyarrow"])
def test_numeric_tolerance_with_int64_extremes(backend):
    low, high = -(2**63), 2**63 - 1

    def make(values, name):
        df = pl.DataFrame({"id": [1, 2, 3, 4], "v": pl.Series(values, dtype=pl.Int64)})
        if backend == "pyarrow":
            return df.to_arrow()
        if backend == "pandas_pyarrow":
            return df.to_pandas(use_pyarrow_extension_array=True)
        return _make(backend, df.to_dict(), name)

    # (The last values are within the tolerance, and too large to be told apart as floats)
    s = make([high, low, 2**62 + 5, 2**62 + 1], "s_int64")
    t = make([low, high, 2**62, 2**62], "t_int64")
    assert compare(s, t, keys="id", tolerance=1).n_changed == 3


@pytest.mark.parametrize("backend", [*BACKENDS, "pyarrow", "pandas_pyarrow"])
@pytest.mark.parametrize("dtype", [pl.Int8, pl.Int64, pl.UInt32, pl.Float64])
@pytest.mark.parametrize("tolerance", [1, {"rtol": 0.5}])
def test_numeric_tolerance_with_a_null_on_one_side(backend, dtype, tolerance):
    # A null (or a NaN, which is read as one) is never within the tolerance of a value
    def make(values, name):
        df = pl.DataFrame({"id": [1, 2, 3], "v": pl.Series(values, dtype=dtype)})
        if dtype == pl.Float64:
            df = df.with_columns(pl.col("v").fill_null(float("nan")))
        if backend == "pyarrow":
            return df.to_arrow()
        if backend == "pandas_pyarrow":
            return df.to_pandas(use_pyarrow_extension_array=True)
        return _make(backend, df.to_dict(), name)

    s, t = make([None, 5, 7], "s_null"), make([5, None, 7], "t_null")
    assert compare(s, t, keys="id", tolerance=tolerance).n_changed == 2


@pytest.mark.parametrize("backend", ["polars", "pyarrow", "pandas_pyarrow"])
@pytest.mark.parametrize("dtype", [pl.UInt8, pl.UInt64])
@pytest.mark.parametrize("tolerance", [2, {"rtol": 0.5}])
def test_numeric_tolerance_with_unsigned_integers_and_floats(backend, dtype, tolerance):
    def make(values, dtype):
        df = pl.DataFrame({"id": [1, 2, 3], "v": pl.Series(values, dtype=dtype)})
        if backend == "pyarrow":
            return df.to_arrow()
        if backend == "pandas_pyarrow":
            return df.to_pandas(use_pyarrow_extension_array=True)
        return df

    # Differences of 0.25, 2, and 19
    unsigned, floats = make([5, 9, 1], dtype), make([5.25, 7.0, 20.0], pl.Float64)
    assert compare(unsigned, floats, keys="id", tolerance=tolerance).n_changed == 1
    assert compare(floats, unsigned, keys="id", tolerance=tolerance).n_changed == 1


@pytest.mark.parametrize("backend", ["pyarrow", "pandas_pyarrow"])
@pytest.mark.parametrize(
    "dtype",
    [pa.decimal128(10, 2), pa.decimal128(12, 2), pa.decimal128(10, 4), pa.float64(), pa.int64()],
    ids=str,
)
@pytest.mark.parametrize(
    "tolerance, n_changed",
    [(0.25, 3), (0.5, 2), (1, 1), ({"rtol": 0.125}, 3), ({"rtol": 0.25}, 1)],
)
def test_numeric_tolerance_with_arrow_decimals(backend, dtype, tolerance, n_changed):
    def make(values, dtype):
        values = pa.array([None if v is None else Decimal(v) for v in values], pa.decimal128(10, 2))
        tbl = pa.table({"id": [1, 2, 3, 4], "v": values.cast(dtype)})
        return tbl.to_pandas(types_mapper=pd.ArrowDtype) if backend == "pandas_pyarrow" else tbl

    # Differences of exactly 0.25, 0.5, and 1, and a null on one side (never within a tolerance)
    decimals = make(["1.25", "2.50", "8.00", None], pa.decimal128(10, 2))
    others = make(["1", "2", "9", "1"], dtype)
    assert compare(decimals, others, keys="id", tolerance=tolerance).n_changed == n_changed
    assert compare(others, decimals, keys="id", tolerance=tolerance).n_changed == n_changed


@pytest.mark.parametrize("dtype", [pa.int64(), pa.decimal128(12, 2)], ids=str)
@pytest.mark.parametrize("tolerance", [0.5, {"rtol": 0.25}])
def test_numeric_tolerance_with_wide_arrow_decimals_in_pandas(dtype, tolerance):
    # Subtracting these types raises, since the result could have more than 38 digits
    def make(values, dtype):
        values = pa.array([Decimal(v) for v in values], pa.decimal128(10, 2)).cast(dtype)
        return pa.table({"id": [1, 2, 3], "v": values}).to_pandas(types_mapper=pd.ArrowDtype)

    wide = make(["1.25", "2.50", "8.00"], pa.decimal128(38, 2))
    others = make(["1", "2", "20"], dtype)
    assert compare(wide, others, keys="id", tolerance=tolerance).n_changed == 1
    assert compare(others, wide, keys="id", tolerance=tolerance).n_changed == 1


@pytest.mark.parametrize("dtype", ["Float64", "Float32"])
@pytest.mark.parametrize("tolerance", [0.5, {"rtol": 0.25}])
def test_numeric_tolerance_with_arrow_decimals_and_nullable_pandas_floats(dtype, tolerance):
    decimals = pd.array(
        [Decimal("1.25"), Decimal("2.50"), Decimal("8.00"), None],
        dtype=pd.ArrowDtype(pa.decimal128(10, 2)),
    )
    s = pd.DataFrame({"id": [1, 2, 3, 4], "v": decimals})
    t = pd.DataFrame({"id": [1, 2, 3, 4], "v": pd.array([1, 2, 20, 1], dtype=dtype)})
    # Only the last two differ: 8.00 and 20, and a null on one side
    assert compare(s, t, keys="id", tolerance=tolerance).n_changed == 2
    assert compare(t, s, keys="id", tolerance=tolerance).n_changed == 2


def test_global_tolerance_skips_non_numeric_columns():
    s = pl.DataFrame({"id": [1], "v": [1.0], "s": ["a"]})
    t = pl.DataFrame({"id": [1], "v": [1.2], "s": ["b"]})
    cmp = compare(s, t, keys="id", tolerance=0.5)
    assert cmp.column_mismatches == {"v": 0, "s": 1}


@pytest.mark.parametrize("backend", ["polars", "pandas", "duckdb"])
@pytest.mark.parametrize("tol", ["2s", datetime.timedelta(seconds=2), {"atol": "2s"}])
def test_datetime_tolerance(backend, tol):
    base = datetime.datetime(2024, 1, 1)
    s = {"id": [1, 2], "ts": [base, base]}
    t = {
        "id": [1, 2],
        "ts": [base + datetime.timedelta(seconds=1), base + datetime.timedelta(seconds=5)],
    }
    cmp = compare(
        _make(backend, s, "ts_s"), _make(backend, t, "ts_t"), keys="id", tolerance={"ts": tol}
    )
    assert cmp.n_changed == 1


def _duckdb_pair(kind: str, source: str, target: str, time_zone: str = "UTC"):
    """The results of two queries as tables of one new DuckDB connection (so they're joined there)."""
    if kind == "ibis":
        con = ibis.duckdb.connect()
        execute = con.raw_sql
    else:
        import duckdb

        con = duckdb.connect()
        execute = con.execute
        _DUCKDB_CONNECTIONS.append(con)
    execute(f"SET TimeZone = '{time_zone}'")
    execute(f"CREATE TABLE s AS {source}")
    execute(f"CREATE TABLE t AS {target}")
    return con.table("s"), con.table("t")


def _changed_ids(cmp: Comparison) -> list[int]:
    return sorted(nw.from_native(cmp.rows("changed")).lazy().collect("polars")["id"].to_list())


@pytest.mark.parametrize("kind", ["ibis", "duckdb"])
@pytest.mark.parametrize(
    "tol",
    [
        "0d",
        "1us",
        "12h",
        "1d",
        "1.5d",
        "36h",
        datetime.timedelta(days=1, seconds=3, microseconds=7),
        datetime.timedelta.max,
    ],
)
def test_time_tolerance_in_duckdb_is_the_same_as_in_polars(kind, tol):
    gaps = [
        "0 days",
        "1 microsecond",
        "12 hours",
        "86399999999 microseconds",
        "1 day",
        "86403000007 microseconds",
        "86403000008 microseconds",
        "36 hours",
        "2 days",
    ]
    # Each gap from midnight in both directions, and then a null on one side and on both
    rows = [
        f"({i}, '2024-03-01'::TIMESTAMP, '2024-03-01'::TIMESTAMP {sign} INTERVAL '{gap}')"
        for i, (gap, sign) in enumerate((gap, sign) for gap in gaps for sign in "+-")
    ]
    rows += ["(100, '2024-03-01', NULL)", "(101, NULL, NULL)"]
    query = (
        "SELECT id, {0} AS ts, {0}::DATE AS day, {0}::TIMESTAMP_NS AS ns, "
        "{0}::TIMESTAMPTZ AS tz FROM (VALUES " + ", ".join(rows) + ") AS v(id, a, b)"
    )
    s, t = _duckdb_pair(kind, query.format("a"), query.format("b"))
    s_pl, t_pl = (nw.from_native(x).collect("polars").to_native() for x in (s, t))

    for col in ("ts", "day", "ns", "tz"):
        settings = dict(keys="id", columns=[col], tolerance=tol)
        expected = _changed_ids(compare(s_pl, t_pl, **settings))
        assert 100 in expected and 101 not in expected
        assert _changed_ids(compare(s, t, **settings)) == expected, col


@pytest.mark.parametrize("kind", ["ibis", "duckdb"])
def test_time_tolerance_in_duckdb_is_elapsed_time_when_the_clocks_change(kind):
    # Noon to noon is 25 hours in id 1, and noon to 1 pm is 24 hours in id 2
    query = "SELECT * FROM (VALUES (1, '{}'::TIMESTAMPTZ), (2, '{}'::TIMESTAMPTZ)) AS v(id, ts)"
    s, t = _duckdb_pair(
        kind,
        query.format("2024-11-02 12:00:00", "2024-03-09 12:00:00"),
        query.format("2024-11-03 12:00:00", "2024-03-10 13:00:00"),
        time_zone="America/New_York",
    )
    assert _changed_ids(compare(s, t, keys="id", tolerance="1d")) == [1]
    assert _changed_ids(compare(t, s, keys="id", tolerance="1d")) == [1]
    assert compare(s, t, keys="id", tolerance="25h").n_changed == 0


@pytest.mark.parametrize("kind", ["ibis", "duckdb"])
def test_time_tolerance_in_duckdb_with_extreme_values(kind):
    # These dates don't fit in a timestamp, and the timestamps in id 2 are over 2**63
    # microseconds apart
    query = (
        "SELECT * FROM (VALUES (1, '{}'::DATE, '{}'::TIMESTAMP), (2, '{}'::DATE, '{}'::TIMESTAMP),"
        " (3, '{}'::DATE, '{}'::TIMESTAMP)) AS v(id, day, ts)"
    )
    latest, earliest = "294247-01-10 04:00:54", "290309-12-22 (BC) 00:00:00"
    s, t = _duckdb_pair(
        kind,
        query.format("300000-01-01", latest, "5881580-07-10", latest, "infinity", "infinity"),
        query.format(
            "300000-01-02",
            "294247-01-10 04:00:53",
            "5877642-06-25 (BC)",
            earliest,
            "2024-01-01",
            "2024-01-01",
        ),
    )
    assert compare(s, t, keys="id", tolerance="1d").column_mismatches == {"day": 2, "ts": 2}
    assert compare(s, t, keys="id", tolerance="12h").column_mismatches == {"day": 3, "ts": 2}


@pytest.mark.parametrize("kind", ["ibis", "duckdb"])
@pytest.mark.parametrize("dtype", ["TIMESTAMP", "TIMESTAMPTZ"])
def test_time_tolerance_in_duckdb_between_a_date_and_a_datetime(kind, dtype):
    s, t = _duckdb_pair(
        kind,
        "SELECT * FROM (VALUES (1, '2024-01-01'::DATE), (2, '2024-01-01'::DATE)) AS v(id, x)",
        f"SELECT * FROM (VALUES (1, '2024-01-02 00:00:00'::{dtype}), "
        f"(2, '2024-01-02 00:00:01'::{dtype})) AS v(id, x)",
    )
    assert _changed_ids(compare(s, t, keys="id", tolerance="1d")) == [2]
    assert _changed_ids(compare(t, s, keys="id", tolerance="1d")) == [2]


@pytest.mark.parametrize("kind", ["ibis", "duckdb"])
def test_time_tolerance_in_duckdb_for_duplicated_keys_and_tbl_match(kind):
    query = (
        "SELECT * FROM (VALUES (1, '{0}'::DATE, '{0}'::TIMESTAMP), (1, '{0}'::DATE, '{0}'::TIMESTAMP),"
        " (2, '{0}'::DATE, '{0}'::TIMESTAMP)) AS v(id, \"the day\", ts)"
    )
    s, t = _duckdb_pair(kind, query.format("2024-01-01"), query.format("2024-01-02"))

    pairs = compare(s, t, keys="id", dup_keys="compare", tolerance="1d")._dup_pairs(limit=10)
    assert pairs.columns == ["id", "__pb_d_0", "__pb_d_1"]
    assert pairs.rows() == [(1, False, False)] * 4
    pairs = compare(s, t, keys="id", dup_keys="compare", tolerance="23h")._dup_pairs(limit=10)
    assert pairs.rows() == [(1, True, True)] * 4

    for tol, n_failed in (("1d", 0), ("23h", 1)):
        s2, t2 = (nw.from_native(x).filter(nw.col("id") == 2).to_native() for x in (s, t))
        validation = pb.Validate(s2).tbl_match(t2, keys="id", tolerance=tol).interrogate()
        assert validation.n_failed(i=1, scalar=True) == n_failed


@pytest.mark.parametrize("kind", ["ibis", "duckdb"])
@pytest.mark.parametrize("name", ["__pb_w0", "__PB_W0"])
def test_time_tolerance_in_duckdb_with_a_column_named_like_a_check(kind, name):
    # (`v` is the first column compared, so its check would be named `__pb_w0`)
    query = "SELECT unnest([1, 2, 2]) AS id, '2024-01-01 00:00:0{}'::TIMESTAMP AS v, true AS {}"
    s, t = _duckdb_pair(kind, query.format(0, name), query.format(2, name))

    for tol, n_changed in (("1s", 1), ("2s", 0)):
        cmp = compare(s, t, keys="id", dup_keys="compare", tolerance=tol)
        assert cmp.n_changed == n_changed
        assert cmp.column_mismatches == {"v": n_changed, name: 0}
        assert cmp._dup_pairs(limit=10).rows() == [(2, n_changed == 1, False)] * 4


def test_invalid_tolerance():
    s = pl.DataFrame({"id": [1], "v": [1.0]})
    with pytest.raises(ValueError, match="duration"):
        compare(s, s, keys="id", tolerance={"v": "soon"})
    with pytest.raises(ValueError, match="duration"):
        compare(s, s, keys="id", tolerance="1d 12h")
    with pytest.raises(ValueError, match="Unknown tolerance"):
        compare(s, s, keys="id", tolerance={"v": {"abs": 1}})
    with pytest.raises(ValueError, match="isn't in the source"):
        compare(s, s, keys="id", tolerance={"nope": 1})


@pytest.mark.parametrize("backend", ["polars", "pandas", "duckdb"])
def test_normalize(backend):
    s = {"id": [1, 2, 3], "name": [" Alice ", "BOB", "c  d"], "x": [1.234, 2.0, 3.0]}
    t = {"id": [1, 2, 3], "name": ["alice", "bob", "c d"], "x": [1.23, 2.0, 3.0]}
    S, T = _make(backend, s, "ns"), _make(backend, t, "nt")

    assert compare(S, T, keys="id").n_changed == 3
    cmp = compare(
        S,
        T,
        keys="id",
        normalize={"name": ["strip", "lower", "collapse_whitespace"], "x": {"round": 2}},
    )
    assert cmp.n_changed == 0
    # Only lowercasing fixes "BOB"; reported values are the original (unnormalized) ones
    lowered = compare(S, T, keys="id", normalize={"name": "lower"})
    assert lowered.n_changed == 2
    names = {r["name_source"] for r in _native_rows(lowered.rows("changed"))}
    assert names == {" Alice ", "c  d"}


def test_invalid_normalize():
    s = pl.DataFrame({"id": [1], "v": ["a"]})
    with pytest.raises(ValueError, match="Unknown normalization"):
        compare(s, s, keys="id", normalize={"v": ["squash"]})
    with pytest.raises(ValueError, match="number of digits"):
        compare(s, s, keys="id", normalize={"v": ["round"]})


def test_values_compared_across_dtypes():
    # Integer vs float compares numerically; string vs integer compares as strings
    s = pl.DataFrame({"id": [1, 2], "n": [1, 2], "code": ["1", "2"]})
    t = pl.DataFrame({"id": [1, 2], "n": [1.0, 2.5], "code": [1, 3]})
    cmp = compare(s, t, keys="id", schema="common")
    assert cmp.column_mismatches == {"n": 1, "code": 1}


@pytest.mark.parametrize("keys", ["id", None])
@pytest.mark.parametrize("dtype", ["int32", "uint8"])
def test_pandas_integers_of_different_widths_with_unmatched_rows(dtype, keys):
    s = pd.DataFrame({"id": [1, 2, 3], "n": [10, 20, 30]})
    t = pd.DataFrame({"id": [1, 2], "n": pd.Series([10, 21], dtype=dtype)})
    counts = compare(s, t, keys=keys, schema="common").status_counts
    assert counts == {"match": 1, "changed": 1, "missing": 1, "extra": 0, "dup_key": 0}
    counts = compare(t, s, keys=keys, schema="common").status_counts
    assert counts == {"match": 1, "changed": 1, "missing": 0, "extra": 1, "dup_key": 0}


def test_pandas_integers_stay_exact_with_unmatched_rows():
    # 2**53 and 2**53 + 1 are the same number as floats
    big = 2**53
    s = pd.DataFrame({"id": [1, 2], "n": [big + 1, 5]})
    t = pd.DataFrame({"id": [1, 3], "n": [big, 6]})
    cmp = compare(s, t, keys="id")
    assert cmp.status_counts == {"match": 0, "changed": 1, "missing": 1, "extra": 1, "dup_key": 0}
    assert _native_rows(cmp.rows("changed")) == [{"id": 1, "n_source": big + 1, "n_target": big}]

    # A duplicated key doesn't take in the key next to it
    s = pd.DataFrame({"id": [big, big, big + 1, 5], "n": [1, 1, 2, 3]})
    t = pd.DataFrame({"id": [big, big + 1, 6], "n": [1, 2, 3]})
    cmp = compare(s, t, keys="id")
    assert cmp.status_counts == {"match": 1, "changed": 0, "missing": 1, "extra": 1, "dup_key": 2}


def test_pandas_samples_keep_integers():
    s = pd.DataFrame({"id": [1, 2], "n": [10, 20]})
    t = pd.DataFrame({"id": [1, 3], "n": [10, 30]})
    cmp = compare(s, t, keys="id")
    for status in ("missing", "extra"):
        assert all(pd.api.types.is_integer_dtype(d) for d in cmp.rows(status).dtypes)
    assert json.loads(cmp.to_json())["samples"]["missing"] == [{"id": 2, "n": 20}]


# ----------------------------------------------------------------------------------------------
# Schema handling
# ----------------------------------------------------------------------------------------------


def test_schema_diff_and_strict_mode():
    s = pl.DataFrame({"id": [1, 2], "a": [1, 2], "b": ["x", "y"], "Gone": [0, 0]})
    t = pl.DataFrame(
        {"id": [1, 2], "b": ["x", "y"], "a": [1.0, 2.0], "gone": [0, 0], "new": [1, 1]}
    )
    cmp = compare(s, t, keys="id")

    diff = cmp.schema_diff
    assert isinstance(diff, SchemaDiff)
    assert diff.only_in_source == ["Gone"]
    assert diff.only_in_target == ["gone", "new"]
    assert diff.dtype_changed == [("a", "Int64", "Float64")]
    assert diff.case_only == [("Gone", "gone")]
    assert diff.reordered
    assert not diff.matches

    # Values of shared columns all match, but the strict schema check fails every row
    assert cmp.n_match == 2
    assert cmp.n_passed == 0
    assert cmp.n_failed == 2
    assert not cmp.identical

    common = compare(s, t, keys="id", schema="common")
    assert common.n_passed == 2
    assert common.identical


def test_column_map():
    s = pl.DataFrame({"id": [1, 2], "cust_nm": ["a", "b"]})
    t = pl.DataFrame({"cust_id": [1, 2], "customer_name": ["a", "c"]})
    cmp = compare(s, t, keys="id", column_map={"id": "cust_id", "cust_nm": "customer_name"})

    assert cmp.schema_diff.matches
    assert cmp.schema_diff.renamed == [("id", "cust_id"), ("cust_nm", "customer_name")]
    assert cmp.n_changed == 1
    assert _native_rows(cmp.rows("changed")) == [
        {"id": 2, "cust_nm_source": "b", "cust_nm_target": "c"}
    ]
    extra = compare(
        s,
        pl.DataFrame({"cust_id": [3], "customer_name": ["z"]}),
        keys="id",
        column_map={"id": "cust_id", "cust_nm": "customer_name"},
    ).rows("extra")
    assert _native_rows(extra) == [{"id": 3, "customer_name": "z"}]


def test_columns_subset_limits_comparison_and_schema_scope():
    s = pl.DataFrame({"id": [1], "a": [1], "b": [1], "only_s": [1]})
    t = pl.DataFrame({"id": [1], "a": [1], "b": [2], "only_t": [1]})
    cmp = compare(s, t, keys="id", columns=["a"])

    assert cmp.compared_columns == ["a"]
    assert cmp.schema_diff.matches
    assert cmp.identical


def test_argument_errors():
    s = pl.DataFrame({"id": [1], "v": [1]})
    t = pl.DataFrame({"key": [1], "v": [1]})
    with pytest.raises(ValueError, match="isn't in the target"):
        compare(s, t, keys="id")
    with pytest.raises(ValueError, match="isn't in the source"):
        compare(s, s, keys="nope")
    with pytest.raises(ValueError, match="column_map"):
        compare(s, t, keys="id", column_map={"nope": "key"})
    with pytest.raises(ValueError, match="column_map"):
        compare(s, t, keys="id", column_map={"id": "nope"})
    with pytest.raises(ValueError, match="columns="):
        compare(s, s, keys="id", columns=["nope"])
    with pytest.raises(ValueError, match="schema="):
        compare(s, s, keys="id", schema="loose")
    with pytest.raises(ValueError, match="dup_keys="):
        compare(s, s, keys="id", dup_keys="drop")


# ----------------------------------------------------------------------------------------------
# Inputs: callables and files (lazily scanned)
# ----------------------------------------------------------------------------------------------


def test_callable_inputs():
    cmp = compare(lambda: pl.DataFrame(SOURCE), lambda: pl.DataFrame(TARGET), keys="id")
    assert cmp.status_counts == EXPECTED_COUNTS


def test_csv_and_parquet_paths_are_scanned_lazily(tmp_path):
    src_csv = tmp_path / "source.csv"
    tgt_parquet = tmp_path / "target.parquet"
    pl.DataFrame(SOURCE).write_csv(src_csv)
    pl.DataFrame(TARGET).write_parquet(tgt_parquet)

    cmp = compare(str(src_csv), str(tgt_parquet), keys="id")
    assert cmp.status_counts == EXPECTED_COUNTS
    assert cmp.source_name == str(src_csv)
    assert isinstance(cmp._src.to_native(), pl.LazyFrame)

    # Positional mode works on lazily scanned files, which keep their row order
    assert compare(str(src_csv), str(src_csv)).identical


def test_validate_ingest_stays_eager(tmp_path):
    from pointblank.validate import _process_data

    path = tmp_path / "data.csv"
    pl.DataFrame({"a": [1]}).write_csv(path)
    assert isinstance(_process_data(str(path)), pl.DataFrame)
    assert isinstance(_process_data(str(path), lazy=True), pl.LazyFrame)

    pq_dir = tmp_path / "pq"
    pq_dir.mkdir()
    pl.DataFrame({"a": [1]}).write_parquet(pq_dir / "one.parquet")
    pl.DataFrame({"a": [2]}).write_parquet(pq_dir / "two.parquet")
    lazy = _process_data(str(pq_dir / "*.parquet"), lazy=True)
    assert isinstance(lazy, pl.LazyFrame)
    assert lazy.collect().height == 2
    assert isinstance(_process_data(str(pq_dir), lazy=True), pl.LazyFrame)


# ----------------------------------------------------------------------------------------------
# Summaries, export, and report
# ----------------------------------------------------------------------------------------------


def test_column_summary():
    cmp = compare(pl.DataFrame(SOURCE), pl.DataFrame(TARGET), keys="id")
    summary = cmp.column_summary()
    assert summary.columns == [
        "column",
        "target_column",
        "dtype_source",
        "dtype_target",
        "n_mismatch",
        "f_mismatch",
    ]
    rows = {r["column"]: r for r in summary.iter_rows(named=True)}
    assert rows["amount"]["n_mismatch"] == 1
    assert rows["amount"]["f_mismatch"] == pytest.approx(1 / 3)
    assert rows["region"]["n_mismatch"] == 0


def test_to_dict_and_json():
    cmp = compare(pl.DataFrame(SOURCE), pl.DataFrame(TARGET), keys="id")

    d = cmp.to_dict(limit=1)
    assert d["status_counts"] == EXPECTED_COUNTS
    assert d["schema_diff"]["matches"] is True
    assert set(d["samples"]) == {"changed", "missing", "extra", "dup_key"}
    assert all(len(v) == 1 for v in d["samples"].values())
    assert d["samples"]["changed"][0]["amount_target"] == 20.5

    # Samples can be left out (e.g., when data may contain PII)
    assert "samples" not in cmp.to_dict(samples=False)

    parsed = json.loads(cmp.to_json())
    assert parsed["n"] == 9


def test_to_json_handles_temporal_values():
    s = pl.DataFrame({"id": [1], "ts": [datetime.datetime(2024, 1, 1)]})
    t = pl.DataFrame({"id": [1], "ts": [datetime.datetime(2024, 1, 2)]})
    parsed = json.loads(compare(s, t, keys="id").to_json())
    assert parsed["samples"]["changed"][0]["ts_source"] == "2024-01-01T00:00:00"


def test_report_sections():
    cmp = compare(
        pl.DataFrame(SOURCE),
        pl.DataFrame(TARGET),
        keys="id",
        source_name="orders_src",
        target_name="orders_tgt",
    )
    html = cmp.get_tabular_report().as_raw_html()

    for text in [
        "Table Comparison",
        "orders_src",
        "orders_tgt",
        "DIFFERENT",
        "Column mismatches (1 of 2 columns)",
        "Changed rows (1 row)",
        "Missing from target (2 rows)",
        "Extra in target (2 rows)",
        "Duplicate keys (1 key)",
        "(+0.5)",
        "null key",
    ]:
        assert text in html, text

    assert "Changed rows (1 row)" in cmp._repr_html_()


def test_report_sampling_label_and_title():
    s = pl.DataFrame({"id": list(range(30)), "v": [0] * 30})
    t = pl.DataFrame({"id": list(range(30)), "v": [1] * 30})
    html = compare(s, t, keys="id").get_tabular_report(limit=5, title="My diff").as_raw_html()
    assert "Changed rows (showing 5 of 30 rows)" in html
    assert "My diff" in html


def test_report_identical_and_schema_sections():
    df = pl.DataFrame({"id": [1, 2], "v": [1, 2]})
    html = compare(df, df, keys="id").get_tabular_report().as_raw_html()
    assert "IDENTICAL" in html
    assert "All 2 rows match." in html

    t = pl.DataFrame({"id": [1, 2], "w": [1, 2], "v": [1.0, 2.0]})
    html = compare(df, t, keys="id").get_tabular_report().as_raw_html()
    assert "Schema differences" in html
    assert "SCHEMA DIFFERS" in html
    assert "only in target" in html


def test_repr():
    cmp = compare(pl.DataFrame(SOURCE), pl.DataFrame(TARGET), keys="id")
    assert repr(cmp).startswith("Comparison('source' vs 'target': match=2, changed=1")


def test_public_exports():
    assert pb.compare is compare
    assert pb.Comparison is Comparison
    assert pb.SchemaDiff is SchemaDiff


# ----------------------------------------------------------------------------------------------
# Real file and connection-string inputs (ported from the tests of the former `Compare` stub)
# ----------------------------------------------------------------------------------------------


def test_compare_csv_file_with_itself():
    cmp = compare("data_raw/small_table.csv", "data_raw/small_table.csv")
    assert cmp.identical
    assert cmp.n == 13


def test_compare_parquet_file_with_itself():
    cmp = compare("tests/tbl_files/tbl_xyz.parquet", "tests/tbl_files/tbl_xyz.parquet")
    assert cmp.identical


def test_compare_connection_strings_across_backends():
    import os

    from pointblank.validate import get_data_path

    sqlite_path = os.path.abspath("tests/tbl_files/tbl_xyz.sqlite")
    parquet_path = "tests/tbl_files/tbl_xyz.parquet"

    # SQLite vs Parquet: different backends are brought onto a common one
    cmp = compare(f"sqlite:///{sqlite_path}::tbl_xyz", parquet_path, order_by=["x", "y", "z"])
    assert cmp.identical
    assert cmp.n_match == cmp.n_source_rows == cmp.n_target_rows

    # DuckDB connection string vs the same table as CSV
    duckdb_path = get_data_path("small_table", "duckdb")
    cmp = compare(
        f"duckdb:///{duckdb_path}::small_table",
        "data_raw/small_table.csv",
        keys=["date_time", "a", "b"],
        schema="common",
    )
    assert cmp.n_source_rows == 13
    assert cmp.n_target_rows == 13
    # All values agree; `small_table` has one fully duplicated row, flagged on both sides
    assert cmp.status_counts == {"match": 11, "changed": 0, "missing": 0, "extra": 0, "dup_key": 2}
    assert all(n == 0 for n in cmp.column_mismatches.values())


def test_compare_mixed_file_types():
    cmp = compare("data_raw/small_table.csv", "tests/tbl_files/tbl_xyz.parquet", schema="common")
    assert not cmp.schema_diff.matches
    assert cmp.compared_columns == []
    # Positional rows with nothing to compare can't pass
    assert cmp.n_passed == 0
    assert not cmp.identical


@pytest.mark.parametrize("schema", ["strict", "common"])
@pytest.mark.parametrize("keys", [None, "*"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_compare_without_common_columns_never_passes(backend, keys, schema):
    if backend == "duckdb" and keys is None:
        pytest.skip("positional alignment of database tables needs `order_by=`")
    src = _make(backend, {"id": [1, 2, 3], "name": ["a", "b", "c"]}, "nc_src")
    tgt = _make(backend, {"sku": ["A", "B", "C"], "price": [1.0, 2.0, 3.0]}, "nc_tgt")

    cmp = compare(src, tgt, keys=keys, schema=schema)

    assert cmp.compared_columns == []
    # The rows keep their statuses, but none of them pass
    assert cmp.status_counts["match"] == 3
    assert (cmp.n, cmp.n_passed, cmp.n_failed) == (3, 0, 3)
    assert not cmp.identical
    assert not cmp
    assert cmp.to_dict()["identical"] is False


def test_compare_empty_tables_without_common_columns_are_not_identical():
    src = pl.DataFrame({"id": []}, schema={"id": pl.Int64})
    tgt = pl.DataFrame({"sku": []}, schema={"sku": pl.String})
    for keys in (None, "*"):
        cmp = compare(src, tgt, keys=keys, schema="common")
        assert cmp.n == 0
        assert not cmp.identical


def test_compare_keyed_with_only_the_keys_in_common_still_passes():
    # With keys, the comparison still checks which keys are present in both tables
    src = pl.DataFrame({"id": [1, 2, 3], "name": ["a", "b", "c"]})
    tgt = pl.DataFrame({"id": [1, 2, 3], "sku": ["A", "B", "C"]})

    cmp = compare(src, tgt, keys="id", schema="common")

    assert cmp.compared_columns == []
    assert cmp.n_passed == 3
    assert cmp.identical

    partial = compare(src, tgt.head(2), keys="id", schema="common")
    assert (partial.n_passed, partial.n_missing) == (2, 1)


# ----------------------------------------------------------------------------------------------
# Partitioned comparison (`partitions=`)
# ----------------------------------------------------------------------------------------------


_DUCKDB_CONNECTIONS: list = []  # keep connections alive for the relations' lifetime


def _duckdb_relations(s: dict, t: dict):
    import duckdb

    con = duckdb.connect()
    _DUCKDB_CONNECTIONS.append(con)
    s_df, t_df = pl.DataFrame(s), pl.DataFrame(t)  # noqa: F841 (referenced by name in SQL)
    return con.sql("select * from s_df"), con.sql("select * from t_df")


@pytest.mark.parametrize("backend", ["polars", "polars_lazy", "duckdb", "duckdb_relation"])
@pytest.mark.parametrize("partitions", [2, 5])
def test_partitioned_results_equal_single_pass(backend, partitions):
    target = {**TARGET, "cid": TARGET["id"]}
    target = {k: v for k, v in target.items() if k != "id"}
    if backend == "duckdb_relation":
        s, t = _duckdb_relations(SOURCE, target)
    else:
        s, t = _make(backend, SOURCE, "ps"), _make(backend, target, "pt")
    kwargs = dict(keys="id", column_map={"id": "cid"}, dup_keys="compare")

    single = compare(s, t, **kwargs)
    parted = compare(s, t, partitions=partitions, **kwargs)

    assert parted.partitions == partitions
    assert parted.status_counts == single.status_counts == EXPECTED_COUNTS
    assert parted.column_mismatches == single.column_mismatches
    assert (parted.n_source_rows, parted.n_target_rows) == (7, 6)
    for status in ("changed", "missing", "extra", "dup_key"):
        assert len(parted.rows(status)) == len(single.rows(status))
    # (one extract row per duplicated key value)
    assert len(nw.from_native(parted._failing_rows(100))) == len(
        nw.from_native(single._failing_rows(100))
    )
    assert parted._target_pass_table() is None
    assert "duplicate keys compared pairwise" in parted.get_tabular_report().as_raw_html()
    assert parted.to_dict()["partitions"] == partitions


def test_partitioned_composite_keys_and_sample_limit():
    s = pl.DataFrame({"k1": [i // 2 for i in range(80)], "k2": ["a", "b"] * 40, "v": [0] * 80})
    t = s.with_columns(v=pl.lit(1))
    cmp = compare(s, t, keys=["k1", "k2"], partitions=4)
    assert cmp.n_changed == 80
    assert len(cmp.rows("changed", limit=25)) == 25
    assert len(nw.from_native(cmp._failing_rows(30))) == 30


def test_partitions_argument_errors():
    s = pl.DataFrame({"id": [1], "v": [1]})
    with pytest.raises(ValueError, match="requires `keys=`"):
        compare(s, s, partitions=2)
    with pytest.raises(ValueError, match="requires `keys=`"):
        compare(s, s, keys="*", partitions=2)
    with pytest.raises(ValueError, match="positive integer"):
        compare(s, s, keys="id", partitions=0)
    with pytest.raises(ValueError, match="supported for Polars, DuckDB, and Ibis"):
        compare(s.to_pandas(), s.to_pandas(), keys="id", partitions=2)
    with pytest.raises(ValueError, match="isn't in the target"):
        compare(s, s.rename({"id": "x"}), keys="id", partitions=2)
    # A single partition is an ordinary comparison
    assert compare(s, s, keys="id", partitions=1).partitions == 1


def test_path_objects_name_the_tables(tmp_path):
    path = tmp_path / "source.csv"
    pl.DataFrame({"id": [1]}).write_csv(path)
    cmp = compare(path, path, keys="id")
    assert cmp.source_name == cmp.target_name == str(path)


def test_normalizers_skip_columns_of_other_types():
    # String operations leave non-string columns alone (and `round` non-numeric ones), e.g. a
    # date column that's parsed as a date rather than read as text
    s = pl.DataFrame(
        {
            "id": [1, 2],
            "day": [datetime.date(2024, 1, 1)] * 2,
            "name": [" a", "B"],
            "x": [1.234, 2.0],
        }
    )
    t = s.with_columns(name=pl.Series(["A", "b "]), x=pl.Series([1.23, 2.0]))
    cmp = compare(
        s,
        t,
        keys="id",
        normalize={
            "day": ["strip", "lower"],
            "name": ["strip", "lower", {"round": 2}],
            "x": ["lower", {"round": 2}],
        },
    )
    assert cmp.identical


def _fake_polars_panic():
    # Polars panics surface as `pyo3_runtime.PanicException`, a `BaseException` subclass
    return type("PanicException", (BaseException,), {"__module__": "pyo3_runtime"})


@pytest.mark.parametrize(
    "n_panics, expected_engines",
    [
        (1, ["streaming", "streaming"]),  # retried once with the streaming engine
        (2, ["streaming", "streaming", None]),  # then falls back to the default engine
    ],
)
def test_collect_recovers_from_polars_streaming_panics(monkeypatch, n_panics, expected_engines):
    import narwhals.dataframe as nw_dataframe

    from pointblank._compare import _collect

    panic = _fake_polars_panic()
    original = nw_dataframe.LazyFrame.collect
    engines = []

    def flaky_collect(self, backend=None, **kwargs):
        engines.append(kwargs.get("engine"))
        if kwargs.get("engine") == "streaming" and len(engines) <= n_panics:
            raise panic("invalid SlotMap key used")
        return original(self, backend, **kwargs)

    monkeypatch.setattr(nw_dataframe.LazyFrame, "collect", flaky_collect)
    result = _collect(nw.from_native(pl.LazyFrame({"a": [1, 2]})))

    assert result["a"].to_list() == [1, 2]
    assert engines == expected_engines


def test_collect_does_not_swallow_other_errors(monkeypatch):
    import narwhals.dataframe as nw_dataframe

    from pointblank._compare import _collect

    def failing_collect(self, backend=None, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(nw_dataframe.LazyFrame, "collect", failing_collect)
    with pytest.raises(KeyboardInterrupt):
        _collect(nw.from_native(pl.LazyFrame({"a": [1]})))


# ----------------------------------------------------------------------------------------------
# Types, tolerances, and backends (BUGS.md #201 to #209)
# ----------------------------------------------------------------------------------------------

_T0 = datetime.datetime(2024, 1, 1)
_T1 = datetime.datetime(2024, 1, 1, 0, 0, 1)


def test_table_wide_duration_tolerance_applies_to_datetime_columns():
    src = pl.DataFrame({"id": [1, 2], "x": [1.0, 2.0], "t": [_T0, _T0]})
    tgt = pl.DataFrame({"id": [1, 2], "x": [1.0, 2.5], "t": [_T1, _T1]})

    # (the duration applies to `t`, not to the numeric `x`)
    cmp = compare(src, tgt, keys="id", tolerance="1s")
    assert cmp.status_counts["changed"] == 1
    assert cmp.column_mismatches == {"x": 1, "t": 0}
    assert compare(src, tgt, keys="id", tolerance={"atol": "1s"}).column_mismatches["t"] == 0
    assert compare(src, tgt, keys="id", tolerance="500ms").column_mismatches["t"] == 2


@pytest.mark.parametrize(
    "tolerance, match",
    [
        ({"x": "1s"}, "is a duration, but the column is Float64"),
        ({"t": 5}, "is a number, but the column is Datetime"),
        ({"s": 1}, "so it can't have a tolerance"),
        ({"id": 1}, "is a key"),
        (-1, "can't be negative or NaN"),
        (float("nan"), "can't be negative or NaN"),
        ({"rtol": -0.1}, "can't be negative or NaN"),
        ({"atol": "1s", "rtol": 0.1}, "can't have an `rtol`"),
        ({"rtol": "a lot"}, "must be a number"),
        (datetime.timedelta(seconds=-1), "can't be negative"),
    ],
)
def test_tolerance_that_does_not_fit_is_an_error(tolerance, match):
    src = pl.DataFrame({"id": [1], "x": [1.0], "t": [_T0], "s": ["a"]})
    with pytest.raises(ValueError, match=match):
        compare(src, src, keys="id", tolerance=tolerance)


@pytest.mark.parametrize("unit", ["ns", "ms"])
@pytest.mark.parametrize("keys", ["t", "*", "id"])
def test_datetimes_in_different_time_units_are_equal(unit, keys):
    src = pl.DataFrame({"id": [1, 2], "t": [_T0, _T1]})
    tgt = src.with_columns(pl.col("t").dt.cast_time_unit(unit))
    assert compare(src, tgt, keys=keys).status_counts["match"] == 2


def test_datetime_keys_from_polars_and_pandas_match():
    # (here, Polars datetimes in microseconds and Pandas ones in nanoseconds)
    src = pl.DataFrame({"t": [_T0, _T1], "v": [1, 2]})
    tgt = pd.DataFrame({"t": pd.to_datetime([_T0, _T1]).astype("datetime64[ns]"), "v": [1, 2]})
    assert compare(src, tgt, keys="t").status_counts["match"] == 2


@pytest.mark.parametrize("keys", ["t", "*", "id"])
def test_datetimes_in_different_time_zones_are_compared_as_instants(keys):
    src = pl.DataFrame({"id": [1], "t": [datetime.datetime(2024, 1, 1, 12)]}).with_columns(
        pl.col("t").dt.replace_time_zone("America/New_York")
    )
    tgt = src.with_columns(pl.col("t").dt.convert_time_zone("UTC"))
    assert compare(src, tgt, keys=keys).status_counts["match"] == 1


def test_datetimes_with_and_without_a_time_zone():
    src = pl.DataFrame({"id": [1], "t": [_T0]})
    tgt = src.with_columns(pl.col("t").dt.replace_time_zone("UTC"))
    cmp = compare(src, tgt, keys="id")
    assert cmp.status_counts["changed"] == 1
    assert cmp.schema_diff.dtype_changed


def test_large_integers_of_different_types_stay_distinct():
    big = 2**53
    values = [big, big + 1, big + 2]
    src = pl.DataFrame({"k": pl.Series(values, dtype=pl.Int64), "v": [1, 2, 3]})
    tgt = pl.DataFrame({"k": pl.Series(values, dtype=pl.UInt64), "v": [1, 2, 3]})
    assert compare(src, tgt, keys="k").status_counts["match"] == 3

    src = pl.DataFrame({"id": [1], "v": pl.Series([big + 1], dtype=pl.Int64)})
    tgt = pl.DataFrame({"id": [1], "v": pl.Series([big], dtype=pl.UInt64)})
    assert compare(src, tgt, keys="id").status_counts["changed"] == 1
    assert compare(src, tgt, keys="*").status_counts["match"] == 0


def test_infinite_values_do_not_match_through_a_relative_tolerance():
    src = pl.DataFrame({"id": [1, 2, 3], "x": [float("inf"), float("inf"), float("-inf")]})
    tgt = pl.DataFrame({"id": [1, 2, 3], "x": [5.0, float("-inf"), float("-inf")]})
    cmp = compare(src, tgt, keys="id", tolerance={"atol": 0.1, "rtol": 0.01})
    assert cmp.status_counts["changed"] == 2
    assert cmp.status_counts["match"] == 1


@pytest.mark.parametrize("backend", ["polars", "pandas", "polars_lazy"])
def test_normalize_applies_to_categorical_columns(backend):
    def categorical(data, name):
        frame = _make(backend, data, name)
        if backend == "pandas":
            frame["s"] = frame["s"].astype("category")
            return frame
        return frame.with_columns(pl.col("s").cast(pl.Categorical))

    src = categorical({"id": [1, 2], "s": ["  A", "b "]}, "norm_cat_s")
    tgt = categorical({"id": [1, 2], "s": ["a", "B"]}, "norm_cat_t")
    cmp = compare(src, tgt, keys="id", normalize={"s": ["strip", "lower"]})
    assert cmp.status_counts["match"] == 2


def test_multiset_on_ibis_duckdb_keeps_nulls_apart_from_values():
    con = ibis.duckdb.connect()
    src = con.create_table("ms_s", pl.DataFrame({"a": [1, 1, None], "b": ["x", None, "y"]}))
    tgt = con.create_table("ms_t", pl.DataFrame({"a": [1, None, 2], "b": ["x", "y", None]}))
    cmp = compare(src, tgt, keys="*")
    assert cmp.status_counts == {"match": 2, "changed": 0, "missing": 1, "extra": 1, "dup_key": 0}
    assert _native_rows(cmp.rows("missing")) == [
        {"a": "1", "b": None, "n_source": 1, "n_target": 0}
    ]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("status", ["changed", "dup_key"])
def test_multiset_has_no_changed_or_dup_key_rows(backend, status):
    src = _make(backend, {"a": [1, 2, 2]}, "multiset_source")
    tgt = _make(backend, {"a": [1, 2, 3]}, "multiset_target")
    rows = nw.from_native(compare(src, tgt, keys="*").rows(status), eager_only=True)
    assert rows.columns == ["a", "n_source", "n_target"]
    assert len(rows) == 0


def test_multiset_null_is_not_a_string_value():
    src = pl.DataFrame({"v": [None, ""]}, schema={"v": pl.String})
    tgt = pl.DataFrame({"v": ["", "\x00__pb_null__"]})
    cmp = compare(src, tgt, keys="*")
    assert cmp.status_counts["match"] == 1
    assert cmp.status_counts["missing"] == 1
    assert cmp.status_counts["extra"] == 1


def test_sqlite_tables_with_float_columns():
    con = ibis.sqlite.connect()
    src = con.create_table("s", pl.DataFrame({"id": [1, 2, 3], "x": [1.0, 2.0, None]}))
    tgt = con.create_table("t", pl.DataFrame({"id": [1, 2, 3], "x": [1.0, 2.5, None]}))
    assert compare(src, tgt, keys="id").status_counts["changed"] == 1
    assert compare(src, tgt, keys="id", tolerance=1).status_counts["match"] == 3
    assert compare(src, tgt, keys="*").status_counts["match"] == 2
    with pytest.raises(ValueError, match="needs a hash function"):
        compare(src, tgt, keys="id", partitions=2)


def test_extra_rows_when_a_mapped_key_has_a_target_namesake():
    # (the source key `id` is the target's `key`; the target's own `id` is another column)
    src = pl.DataFrame({"id": [1, 2], "v": [1, 2]})
    tgt = pl.DataFrame({"key": [1, 3], "id": [10, 30], "v": [1, 3]})
    cmp = compare(src, tgt, keys="id", column_map={"id": "key"}, schema="common")
    assert _native_rows(cmp.rows("extra")) == [{"id": 3, "id_target": 30, "v": 3}]
    assert cmp.to_dict()["samples"]["extra"] == [{"id": 3, "id_target": 30, "v": 3}]
    assert cmp.get_tabular_report().as_raw_html()
    assert repr(cmp)


@pytest.mark.parametrize(
    "normalize, match",
    [
        ({"x": {"round": -1}}, "not -1"),
        ({"x": {"round": 1.5}}, "not 1.5"),
        ({"x": {"round": "two"}}, "not 'two'"),
        ({"x": {"round": True}}, "not True"),
        ({"*": "strip"}, "'\\*' given in"),
    ],
)
def test_normalize_arguments_are_checked(normalize, match):
    src = pl.DataFrame({"id": [1], "x": [1.25]})
    with pytest.raises(ValueError, match=match):
        compare(src, src, keys="id", normalize=normalize)


def test_repeated_keys_and_columns_are_used_once():
    src = pl.DataFrame({"id": [1, 2], "x": [1, 2]})
    tgt = pl.DataFrame({"id": [1, 2], "x": [1, 3]})
    cmp = compare(src, tgt, keys=["id", "id"], columns=["x", "x"])
    assert cmp.keys == ["id"]
    assert cmp.compared_columns == ["x"]
    assert cmp.status_counts["changed"] == 1


@pytest.mark.parametrize("backend", BACKENDS)
def test_numeric_summary_uses_only_finite_aligned_pairs(backend):
    source = {
        "id": [1, 2, 3, 4, 5, 6, 6, 7, 8, 9, 10],
        "amount": [
            10.0,
            20.0,
            30.0,
            None,
            100.0,
            80.0,
            81.0,
            float("inf"),
            float("nan"),
            -1e308,
            15.0,
        ],
        "category": ["A"] * 11,
    }
    target = {
        "id": [9, 8, 7, 6, 5, 4, 3, 2, 1, 11],
        "charge": [1e308, 1000.0, 2.0, 90.0, 100.0, 50.0, 30.0, 19.0, 12.0, 200.0],
        "category": ["B"] * 10,
    }
    cmp = compare(
        _make(backend, source, "numeric_source"),
        _make(backend, target, "numeric_target"),
        keys="id",
        column_map={"amount": "charge"},
        tolerance={"amount": 2},
    )
    [row] = _native_rows(cmp.numeric_summary())
    assert row["column"] == "amount"
    assert row["target_column"] == "charge"
    assert row["n_pairs"] == 4
    assert row["n_skipped"] == 4
    assert row["source_min"] == 10
    assert row["source_max"] == 100
    assert row["source_mean"] == pytest.approx(40)
    assert row["target_min"] == 12
    assert row["target_max"] == 100
    assert row["target_mean"] == pytest.approx(40.25)
    assert row["mean_delta"] == pytest.approx(0.25)
    assert row["mean_abs_delta"] == pytest.approx(0.75)
    assert row["max_abs_delta"] == 2


@pytest.mark.parametrize("backend", ["polars_lazy", "duckdb"])
def test_numeric_summary_weights_partitions_by_usable_pairs(backend):
    source = {"id": list(range(25)), "amount": [float(i) for i in range(25)]}
    target = {
        "id": list(range(25)),
        "amount": [None if i % 5 == 0 else float(i + i % 7) for i in range(25)],
    }
    src = _make(backend, source, "numeric_partition_source")
    tgt = _make(backend, target, "numeric_partition_target")
    plain = _native_rows(compare(src, tgt, keys="id").numeric_summary())
    chunked = _native_rows(compare(src, tgt, keys="id", partitions=4).numeric_summary())
    assert len(plain) == len(chunked) == 1
    for name, value in plain[0].items():
        assert chunked[0][name] == (pytest.approx(value) if isinstance(value, float) else value)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("partitions", [None, 2])
def test_numeric_summary_means_of_values_near_the_float_limit_are_finite(backend, partitions):
    if partitions and backend == "pandas":
        pytest.skip("partitions aren't supported for Pandas")
    source = {"id": [1, 2, 3], "value": [1e308, 1e308, 1e308]}
    target = {"id": [1, 2, 3], "value": [1.5e308, 1e308, 1.7e308]}
    cmp = compare(
        _make(backend, source, "numeric_large_source"),
        _make(backend, target, "numeric_large_target"),
        keys="id",
        partitions=partitions,
    )
    [row] = _native_rows(cmp.numeric_summary())
    assert row["n_pairs"] == 3
    assert row["source_mean"] == pytest.approx(1e308)
    assert row["target_mean"] == pytest.approx(1.4e308)
    assert row["mean_delta"] == pytest.approx(0.4e308)
    assert row["mean_abs_delta"] == pytest.approx(0.4e308)
    assert row["max_abs_delta"] == pytest.approx(0.7e308)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("aligned", [False, True])
def test_numeric_summary_has_null_statistics_when_no_pairs_are_usable(backend, aligned):
    src = _make(backend, {"id": [1], "value": [3.0]}, "numeric_empty_source")
    tgt = _make(
        backend, {"id": [1 if aligned else 2], "value": [float("inf")]}, "numeric_empty_target"
    )
    [row] = _native_rows(compare(src, tgt, keys="id").numeric_summary())
    assert row["n_pairs"] == 0
    assert row["n_skipped"] == int(aligned)
    assert all(
        value is None for key, value in row.items() if key.endswith(("min", "max", "mean", "delta"))
    )


def test_numeric_summary_supports_positional_and_selected_columns():
    src = pl.DataFrame({"a": [1, 2], "b": [10, 20]})
    tgt = pl.DataFrame({"a": [2, 1], "b": [0, 20]})
    [row] = _native_rows(compare(src, tgt, columns="a").numeric_summary())
    assert row["column"] == "a"
    assert row["n_pairs"] == 2
    assert row["mean_delta"] == 0
    assert row["mean_abs_delta"] == 1


def test_numeric_summary_requires_pairing_and_skips_nonnumeric_columns():
    src = pl.DataFrame({"category": ["A"]})
    assert _native_rows(compare(src, src).numeric_summary()) == []
    with pytest.raises(ValueError, match="requires aligned rows"):
        compare(src, src, keys="*").numeric_summary()


@pytest.mark.parametrize("backend", BACKENDS)
def test_numeric_summary_counts_are_per_column_and_precede_normalization(backend):
    source = {"id": [1, 2], "weight": [1.01, 2.0], "cost": [None, 7.0]}
    target = {"id": [1, 2], "weight": [1.04, 2.0], "cost": [5.0, 5.0]}
    cmp = compare(
        _make(backend, source, "numeric_columns_source"),
        _make(backend, target, "numeric_columns_target"),
        keys="id",
        normalize={"weight": {"round": 1}},
    )
    assert cmp.column_mismatches["weight"] == 0
    by_name = {row["column"]: row for row in _native_rows(cmp.numeric_summary())}
    weight, cost = by_name["weight"], by_name["cost"]
    assert (weight["n_pairs"], weight["n_skipped"]) == (2, 0)
    assert weight["mean_delta"] == pytest.approx(0.015)
    assert (cost["n_pairs"], cost["n_skipped"]) == (1, 1)
    assert cost["mean_delta"] == -2


def test_numeric_summary_when_first_usable_column_is_after_100_null_columns():
    columns = {f"x{i}": pl.Series([None], dtype=pl.Float64) for i in range(100)}
    source = pl.DataFrame({**columns, "amount": [10.0]})
    target = pl.DataFrame({**columns, "amount": [15.0]})
    rows = _native_rows(compare(source, target).numeric_summary())
    assert len(rows) == 101
    assert rows[0]["mean_delta"] is None
    assert rows[-1]["mean_delta"] == 5.0


LARGE = 2**53  # a float can't hold every integer above this one


def _from_arrow(backend: str, tbl: pa.Table, name: str):
    if backend == "pyarrow":
        return tbl
    if backend == "pandas_pyarrow":
        return tbl.to_pandas(types_mapper=pd.ArrowDtype)
    if backend == "pandas":
        return tbl.to_pandas()
    if backend == "duckdb":
        return _make.con.create_table(name, tbl, overwrite=True)
    return pl.from_arrow(tbl)


@pytest.mark.parametrize("backend", ["pyarrow", "pandas_pyarrow"])
@pytest.mark.parametrize(
    "dtype, old, new, delta",
    [
        (pa.int64(), LARGE + 1, LARGE + 5, 4),
        (pa.int64(), -(LARGE + 1), -(LARGE + 5), -4),
        (pa.uint64(), LARGE + 1, LARGE + 5, 4),
        (pa.uint64(), 2**64 - 1, 2**63 + 1, -(2**63)),
    ],
    ids=["int64", "negative", "uint64", "uint64_max"],
)
def test_numeric_summary_with_large_arrow_integers(backend, dtype, old, new, delta):
    # Row 3 has a null, and rows 4 and 5 are only in one table
    source = pa.table({"id": [1, 2, 3, 4], "amount": pa.array([old, 5, old, old], dtype)})
    target = pa.table({"id": [1, 2, 3, 5], "charge": pa.array([new, 5, None, new], dtype)})
    cmp = compare(
        _from_arrow(backend, source, "large_source"),
        _from_arrow(backend, target, "large_target"),
        keys="id",
        column_map={"amount": "charge"},
    )
    [row] = _native_rows(cmp.numeric_summary())
    assert (row["column"], row["target_column"]) == ("amount", "charge")
    assert (row["n_pairs"], row["n_skipped"]) == (2, 1)
    assert (row["source_min"], row["source_max"]) == (min(float(old), 5), max(float(old), 5))
    assert (row["target_min"], row["target_max"]) == (min(float(new), 5), max(float(new), 5))
    assert row["mean_delta"] == delta / 2
    assert row["mean_abs_delta"] == abs(delta) / 2
    assert row["max_abs_delta"] == abs(delta)


@pytest.mark.parametrize("aligned", [True, False])
@pytest.mark.parametrize("arrow_side", ["source", "target"])
@pytest.mark.parametrize("dtype", ["int64", "uint64", "Int64", "UInt64"])
def test_numeric_summary_with_large_arrow_integers_in_one_pandas_table(dtype, arrow_side, aligned):
    # An unmatched row turns a NumPy integer column into floats, and adds nulls to the others
    arrow = f"{dtype.lower()}[pyarrow]"
    source = pd.DataFrame({"id": [1, 2, 3], "v": [LARGE + 1, 5, 7]})
    target = pd.DataFrame({"id": [1, 2, 3 if aligned else 4], "v": [LARGE + 5, 5, 7]})
    cmp = compare(
        source.astype({"v": arrow if arrow_side == "source" else dtype}),
        target.astype({"v": arrow if arrow_side == "target" else dtype}),
        keys="id",
    )
    [row] = _native_rows(cmp.numeric_summary())
    assert (row["n_pairs"], row["n_skipped"]) == (3 if aligned else 2, 0)
    assert (row["source_max"], row["target_max"]) == (float(LARGE + 1), float(LARGE + 5))
    assert row["max_abs_delta"] == 4


def test_numeric_summary_with_large_arrow_integers_and_a_shared_target():
    # `b` and the target aren't Arrow, but the target is also paired with `a`
    source = pd.DataFrame({"id": [1, 2], "a": [LARGE + 1, 5], "b": [7, 8]})
    target = pd.DataFrame({"id": [1, 3], "x": [LARGE + 5, 8]})
    source = source.astype({"a": "int64[pyarrow]"})
    cmp = compare(source, target, keys="id", column_map={"a": "x", "b": "x"})
    a, b = _native_rows(cmp.numeric_summary())
    assert (a["n_pairs"], a["max_abs_delta"]) == (1, 4)
    assert (b["n_pairs"], b["max_abs_delta"]) == (1, float(LARGE + 5) - 7)


@pytest.mark.skipif(
    np.dtype(np.longdouble) != np.dtype("float64"),
    reason="Narwhals only supports `np.longdouble` where it's the same size as a `float64`",
)
@pytest.mark.parametrize(
    "target_ids, b, a_counts, b_counts",
    [
        ([1, 2, 3], [2, 4, 9], (3, 0), (3, 0)),
        ([1, 2, 3], [2, np.nan, 9], (3, 0), (2, 1)),
        ([1, 2, 4], [2, np.nan, 9], (2, 0), (1, 1)),
    ],
    ids=["aligned", "aligned_nan", "unaligned_nan"],
)
def test_numeric_summary_with_a_long_double_and_a_shared_target(target_ids, b, a_counts, b_counts):
    # `compare()` can't yet compare a float target with these source columns (on pandas 2 or 3),
    # so the target has integers
    x = [6, 4, 9]

    # pandas caches dtypes by equality, so a long double can later be used in place of a `float64`.
    # A separate process keeps that away from the other tests.
    code = """
import json, sys
import narwhals as nw, numpy as np, pandas as pd
from pointblank import compare

target_ids, x, b = json.loads(sys.argv[1])
target = pd.DataFrame({"id": target_ids, "x": x})
a = pd.array([3, 5, 7], dtype="int64[pyarrow]")
source = pd.DataFrame({"id": [1, 2, 3], "a": a, "b": np.array(b, dtype=np.longdouble)})
cmp = compare(source, target, keys="id", column_map={"a": "x", "b": "x"})
print(json.dumps(nw.from_native(cmp.numeric_summary()).rows(named=True)))
"""
    args = [sys.executable, "-c", code, json.dumps([target_ids, x, b])]
    result = subprocess.run(args, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    rows = json.loads(result.stdout)
    assert [(row["n_pairs"], row["n_skipped"]) for row in rows] == [a_counts, b_counts]
    assert [row["max_abs_delta"] for row in rows] == [3.0, 4.0]


@pytest.mark.parametrize("backend", ["pyarrow", "pandas_pyarrow"])
def test_numeric_summary_skips_nan_and_infinity_next_to_large_arrow_integers(backend):
    ids = [1, 2, 3, 4]
    source = pa.table({"id": ids, "n": [LARGE + 1, None, 5, 6], "x": [1, 2, 3, 4]})
    floats = [float("nan"), float("inf"), None, 4.5]
    target = pa.table({"id": ids, "n": [LARGE + 5, 4, 5, 6], "x": floats})
    cmp = compare(
        _from_arrow(backend, source, "nan_source"),
        _from_arrow(backend, target, "nan_target"),
        keys="id",
    )
    n, x = _native_rows(cmp.numeric_summary())
    assert (n["n_pairs"], n["n_skipped"], n["max_abs_delta"]) == (3, 1, 4)
    assert (x["n_pairs"], x["n_skipped"], x["max_abs_delta"]) == (1, 3, 0.5)


@pytest.mark.parametrize("backend", ["pyarrow", "pandas_pyarrow"])
@pytest.mark.parametrize("aligned", [False, True])
def test_numeric_summary_with_large_arrow_integers_and_no_usable_pairs(backend, aligned):
    source = pa.table({"id": [1], "v": [LARGE + 1]})
    target = pa.table({"id": [1 if aligned else 2], "v": pa.array([None], pa.int64())})
    cmp = compare(
        _from_arrow(backend, source, "unusable_source"),
        _from_arrow(backend, target, "unusable_target"),
        keys="id",
    )
    [row] = _native_rows(cmp.numeric_summary())
    assert (row["n_pairs"], row["n_skipped"]) == (0, int(aligned))
    assert row["source_max"] is None
    assert row["max_abs_delta"] is None


@pytest.mark.parametrize("backend", ["pyarrow", "pandas_pyarrow"])
def test_numeric_summary_leaves_large_arrow_integers_exact_elsewhere(backend):
    cmp = compare(
        _from_arrow(backend, pa.table({"id": [1, 2], "v": [LARGE, 5]}), "exact_source"),
        _from_arrow(backend, pa.table({"id": [1, 2], "v": [LARGE + 1, 5]}), "exact_target"),
        keys="id",
    )
    [row] = _native_rows(cmp.numeric_summary())
    # Both integers round to the same float, so the summary has no difference...
    assert (row["n_pairs"], row["max_abs_delta"]) == (2, 0)

    # ...but they still count as a change, and are shown as they are
    changed = {"id": 1, "v_source": LARGE, "v_target": LARGE + 1}
    assert cmp.n_changed == 1
    assert cmp.column_mismatches == {"v": 1}
    assert [r["n_mismatch"] for r in _native_rows(cmp.column_summary())] == [1]
    assert _native_rows(cmp.rows("changed")) == [changed]
    assert cmp.to_dict()["samples"]["changed"] == [changed]
    assert str(LARGE + 1) in cmp.get_tabular_report().as_raw_html().replace(",", "")


@pytest.mark.parametrize(
    "source_backend, target_backend, partitions, lazy",
    [
        ("pandas", "pandas", None, False),
        ("pyarrow", "polars", None, False),
        ("duckdb", "duckdb", 2, True),
        ("duckdb", "pyarrow", None, True),
    ],
)
def test_numeric_summary_with_large_integers_in_other_tables(
    monkeypatch, source_backend, target_backend, partitions, lazy
):
    # These already round, so nothing is converted and only the statistics are collected
    def not_needed(integers):
        raise AssertionError("only Arrow integers need to be converted")

    collected = []

    def record(frame):
        collected.append((isinstance(frame, nw.LazyFrame), collect(frame)))
        return collected[-1][1]

    source = pa.table({"id": [1, 2, 3], "v": [LARGE + 1, 5, LARGE + 1]})
    target = pa.table({"id": [1, 2, 4], "v": [LARGE + 5, 5, LARGE + 5]})
    cmp = compare(
        _from_arrow(source_backend, source, "other_source"),
        _from_arrow(target_backend, target, "other_target"),
        keys="id",
        partitions=partitions,
    )
    collect = _compare._collect
    monkeypatch.setattr(_compare, "_collect", record)
    monkeypatch.setattr(_interrogation, "_arrow_floats", not_needed)
    [row] = _native_rows(cmp.numeric_summary())
    assert (row["n_pairs"], row["n_skipped"], row["max_abs_delta"]) == (2, 0, 4)
    assert collected
    assert all(was_lazy == lazy and len(result) == 1 for was_lazy, result in collected)


def _nested_table(tbl_type: str, values: list):
    tbl = pa.table({"id": [1, 2, 3], "v": pa.array(values)})
    if tbl_type == "polars":
        return pl.from_arrow(tbl)
    if tbl_type == "pandas":
        # (a list column has NumPy arrays, as when it's read from a Parquet file)
        return tbl.to_pandas()
    if tbl_type == "pandas_pyarrow":
        return tbl.to_pandas(types_mapper=pd.ArrowDtype)
    return tbl


@pytest.mark.parametrize("keys", ["id", None])
@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "pandas_pyarrow", "pyarrow"])
@pytest.mark.parametrize(
    "values, changed",
    [
        ([[1], None, [2, 3]], [[1], None, [2, 4]]),
        ([[1], None, [2, 3]], [[1], None, [2]]),
        ([[1, None], [], None], [[1, 5], [], None]),
        ([["a"], ["b", "c"], None], [["a"], ["b", "d"], None]),
        ([[[1]], [[2], [3]], None], [[[1]], [[2], [4]], None]),
        ([{"x": 1}, None, {"x": 2}], [{"x": 1}, None, {"x": 3}]),
        ([[{"x": 1}], [], None], [[{"x": 2}], [], None]),
        ([{"x": [1]}, None, {"x": [2, 3]}], [{"x": [1]}, None, {"x": [2, 4]}]),
    ],
)
def test_nested_columns(tbl_type, keys, values, changed):
    # Before, equal values were an error, or counted as changed for PyArrow-backed pandas columns
    same = pb.compare(_nested_table(tbl_type, values), _nested_table(tbl_type, values), keys=keys)
    assert same.identical
    assert same.n_changed == 0

    other = pb.compare(_nested_table(tbl_type, values), _nested_table(tbl_type, changed), keys=keys)
    assert not other.identical
    assert other.n_changed == 1
    assert len(other.rows("changed")) == 1


def test_nested_columns_with_nan_pandas():
    # A list with a NaN isn't equal to an equal list (with another NaN) in Python
    def make(last):
        return pd.DataFrame({"id": [1, 2], "v": [[1.0, float("nan")], [last]]})

    assert pb.compare(make(2.0), make(2.0), keys="id").identical
    assert pb.compare(make(2.0), make(3.0), keys="id").n_changed == 1


def test_null_type_column_pyarrow():
    tbl = pa.table({"id": [1, 2], "v": pa.nulls(2)})

    assert pb.compare(tbl, tbl, keys="id").identical
    assert pb.Validate(tbl).tbl_match(tbl).interrogate().all_passed()


DECIMALS = [Decimal("0.35"), Decimal("2.50"), Decimal("10.00"), Decimal("7.25"), None]


def _decimal_table(tbl_type):
    tbl = pa.table({"id": range(5), "price": pa.array(DECIMALS, pa.decimal128(10, 2))})
    if tbl_type == "pandas_object":
        return tbl.to_pandas()
    if tbl_type == "pandas_arrow":
        return tbl.to_pandas(types_mapper=pd.ArrowDtype)
    return pl.from_arrow(tbl) if tbl_type == "polars" else tbl


def _number_table(tbl_type, prices):
    if tbl_type == "polars":
        return pl.DataFrame({"id": range(5), "price": prices})
    tbl = pa.table({"id": range(5), "price": prices})
    if tbl_type == "pandas_arrow":
        return tbl.to_pandas(types_mapper=pd.ArrowDtype)
    return tbl if tbl_type == "pyarrow" else tbl.to_pandas()


@pytest.mark.parametrize("tbl_type", ["pandas_object", "pandas_arrow", "pyarrow", "polars"])
@pytest.mark.parametrize(
    "prices, tolerance, changed",
    [
        # (PyArrow converts the decimal `0.35` to the float `0.35000000000000003`)
        ([0.35, 2.5, 10.0, 7.25, None], None, []),
        ([0.35, 2.5, 10.0, 7.5, 1.0], None, [3, 4]),
        ([0.35, 2.5, 10.0, 7.5, 1.0], 0.3, [4]),
        ([0.35, 2.5, 10.0, 7.5, 1.0], {"price": 0.2}, [3, 4]),
        ([0, 2, 10, 7, None], None, [0, 1, 3]),
        ([0, 2, 10, 7, None], 0.5, []),
    ],
)
def test_decimals_with_other_numbers(tbl_type, prices, tolerance, changed):
    decimals, numbers = _decimal_table(tbl_type), _number_table(tbl_type, prices)

    for source, target in ((decimals, numbers), (numbers, decimals)):
        comparison = compare(source, target, keys="id", schema="common", tolerance=tolerance)
        assert comparison.n_match == 5 - len(changed)
        assert comparison.n_changed == len(changed)
        rows = nw.from_native(comparison.rows("changed"), eager_only=True)
        assert sorted(rows["id"].to_list()) == changed


def test_pandas_decimal_objects_with_tolerance():
    def make(*prices):
        return pd.DataFrame({"id": range(len(prices)), "price": [Decimal(p) for p in prices]})

    source, target = make("1.00", "2.5", "100"), make("1.004", "2.75", "100.00")

    # The number of digits of the values isn't a difference in the type of the column
    assert compare(source, make("1", "2.50", "100.000"), keys="id").identical
    assert compare(source, target, keys="id").n_changed == 2
    assert compare(source, target, keys="id", tolerance=0.01).n_changed == 1
    assert compare(source, target, keys="id", tolerance={"price": 0.25}).identical


@pytest.mark.parametrize("tbl_type", ["pandas_object", "pandas_arrow", "pyarrow"])
def test_decimals_with_32_bit_floats(tbl_type):
    tbl = pa.table({"id": range(3), "price": pa.array([0.35, 2.5, 0.1], pa.float32())})
    decimals = pa.table({"id": range(3), "price": [Decimal(p) for p in ("0.35", "2.50", "0.10")]})
    if tbl_type != "pyarrow":
        types_mapper = pd.ArrowDtype if tbl_type == "pandas_arrow" else None
        tbl, decimals = (t.to_pandas(types_mapper=types_mapper) for t in (tbl, decimals))

    assert compare(tbl, decimals, keys="id", schema="common").identical


def test_pandas_decimal_objects_with_mixed_values():
    # A column with other values than decimals is compared value by value
    source = pd.DataFrame({"id": [1, 2], "price": [Decimal("2.50"), Decimal("7.25")]})
    target = pd.DataFrame({"id": [1, 2], "price": pd.Series([2.5, Decimal("7.25")], dtype=object)})

    assert compare(source, target, keys="id").identical


def test_pandas_decimal_objects_with_infinity():
    # PyArrow can't hold an infinite decimal, so the column is compared value by value
    def make(*prices):
        return pd.DataFrame({"id": range(len(prices)), "price": [Decimal(p) for p in prices]})

    source = make("Infinity", "-Infinity", "1.5")

    assert compare(source, make("Infinity", "-Infinity", "1.50"), keys="id").identical
    assert compare(source, make("Infinity", "-Infinity", "2"), keys="id").n_changed == 1
