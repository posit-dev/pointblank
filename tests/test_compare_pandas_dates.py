"""
Duration tolerances for pandas `object` columns of `datetime.date` values, which have no date type.
"""

from __future__ import annotations

import datetime
from datetime import date
from decimal import Decimal

import narwhals as nw
import numpy as np
import pandas as pd
import polars as pl
import pytest

import pointblank as pb
from pointblank._compare import compare

KINDS = ["object", "object_nat", "arrow_date", "arrow_datetime", "numpy_datetime"]
OBJECT_PAIRS = [(s, t) for s in KINDS for t in KINDS if "object" in s or "object" in t]


def _dates(values, kind="object"):
    if kind == "object_nat":
        values = [pd.NaT if value is None else value for value in values]
    column = pd.Series(values, dtype=object)
    if kind == "arrow_date":
        return column.astype("date32[pyarrow]")
    if kind == "arrow_datetime":
        return column.astype("datetime64[us]").astype("timestamp[us][pyarrow]")
    if kind == "numpy_datetime":
        return column.astype("datetime64[us]")
    return column


def _table(ids, values, kind="object", name="d"):
    return pd.DataFrame({"id": ids, name: _dates(values, kind)})


def _ids(cmp, status="changed"):
    return nw.from_native(cmp.rows(status))["id"].to_list()


def _n_failed(s, t, tolerance, keys="id", **options):
    step = pb.Validate(s).tbl_match(t, keys=keys, schema="common", tolerance=tolerance, **options)
    validation = step.interrogate()
    assert not validation.validation_info[0].eval_error
    return validation.n_failed(i=1, scalar=True)


@pytest.mark.parametrize("s_kind, t_kind", OBJECT_PAIRS)
@pytest.mark.parametrize("null_equal", [True, False])
@pytest.mark.parametrize("tolerance", ["0s", "1d", {"d": "1d"}])
def test_object_dates_match_polars(s_kind, t_kind, null_equal, tolerance):
    # One row is only in the source and one only in the target, so the join adds missing values
    day, s_ids, t_ids = date(2024, 1, 1), [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 7]
    s_values = [day, day, None, None, date(2024, 1, 3), day]
    t_values = [day, date(2024, 1, 2), None, day, day, day]

    options = {"keys": "id", "tolerance": tolerance, "null_equal": null_equal}
    result = compare(_table(s_ids, s_values, s_kind), _table(t_ids, t_values, t_kind), **options)
    expected = compare(
        pl.DataFrame({"id": s_ids, "d": s_values}),
        pl.DataFrame({"id": t_ids, "d": t_values}),
        **options,
    )
    assert _ids(result) == _ids(expected)
    assert result.status_counts == expected.status_counts


@pytest.mark.parametrize("swap", [False, True])
def test_object_dates_keep_their_displayed_values(swap):
    tables = [
        _table([1, 2, 3], [date(2024, 1, 1), date(2024, 1, 1), date(2024, 1, 5)]),
        _table([1, 2, 4], [date(2024, 1, 2), date(2024, 1, 9), date(2024, 1, 6)], "arrow_date"),
    ]
    s, t = reversed(tables) if swap else tables
    cmp = compare(s, t, keys="id", tolerance="1d")
    exact = compare(s, t, keys="id")

    assert _ids(cmp) == [2]
    changed, exact_changed = cmp.rows("changed"), exact.rows("changed")
    values = [date(2024, 1, 9), date(2024, 1, 1)] if swap else [date(2024, 1, 1), date(2024, 1, 9)]
    assert [str(changed[c].iloc[0]) for c in ("d_source", "d_target")] == [str(v) for v in values]
    for c in ("d_source", "d_target"):
        assert changed[c].dtype == exact_changed[c].dtype
        assert type(changed[c].iloc[0]) is date
    for status in ("missing", "extra"):
        pd.testing.assert_frame_equal(cmp.rows(status), exact.rows(status))
    assert "2024-01-09" in cmp.to_json()
    assert "00:00:00" not in cmp.to_json() + cmp.get_tabular_report().as_raw_html()


@pytest.mark.parametrize("t_kind", KINDS)
@pytest.mark.parametrize("tolerance, differs", [("1d", False), ("23h", True)])
def test_object_dates_with_duplicated_keys_and_positions(t_kind, tolerance, differs):
    s = _table([1, 1, 2], [date(2024, 1, 1)] * 3)
    t = _table([1, 1, 2], [date(2024, 1, 2)] * 3, t_kind, name="day")
    options = {"column_map": {"d": "day"}, "tolerance": tolerance}

    keyed = compare(s, t, keys="id", dup_keys="compare", **options)
    assert keyed.n_changed == int(differs)
    assert keyed._dup_pairs(limit=10).rows() == [(1, differs)] * 4
    assert compare(s, t, **options).column_mismatches["d"] == 3 * differs


@pytest.mark.parametrize("t_kind", KINDS)
@pytest.mark.parametrize("keys", ["id", None])
@pytest.mark.parametrize("tolerance, n_failed", [("1d", 0), ("23h", 1)])
def test_object_dates_in_tbl_match(t_kind, keys, tolerance, n_failed):
    s = _table([1, 2], [date(2024, 1, 1), None])
    t = _table([1, 2], [date(2024, 1, 2), None], t_kind)

    assert _n_failed(s, t, tolerance, keys) == n_failed


@pytest.mark.parametrize("t_kind", KINDS)
def test_object_dates_outside_the_nanosecond_range(t_kind):
    first, last = date(1, 1, 1), date(9999, 12, 31)
    s = _table([1, 2, 3], [first, last, first])
    t = _table([1, 2, 3], [date(1, 1, 2), date(9999, 12, 30), last], t_kind)

    assert _ids(compare(s, t, keys="id", tolerance="1d")) == [3]
    assert _ids(compare(t, s, keys="id", tolerance="1d")) == [3]
    assert compare(s, t, keys="id", tolerance=datetime.timedelta.max).n_changed == 0


@pytest.mark.parametrize("dtype", ["datetime64[ns]", "timestamp[ns][pyarrow]"])
def test_object_dates_and_nanoseconds(dtype):
    # The third time is a nanosecond too late, which is lost if it's converted to microseconds
    times = ["2023-12-31", "2024-01-02", "2024-01-02 00:00:00.000000001", None]
    times = pd.Series(pd.to_datetime(times, format="ISO8601")).astype(dtype)
    t = pd.DataFrame({"id": [1, 2, 3, 4], "d": times})
    s = _table([1, 2, 3, 4], [date(2024, 1, 1)] * 4)

    assert _ids(compare(s, t, keys="id", tolerance="1d")) == [3, 4]
    assert _ids(compare(t, s, keys="id", tolerance="1d")) == [3, 4]


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("tolerance", ["1d", {"d": "1d"}])
def test_object_dates_and_arrow_date64(swap, tolerance):
    # (Narwhals has no type for a `date64`)
    s = _table([1, 2, 3, 4], [date(2024, 1, 1), date(1960, 1, 2), date(2024, 1, 1), None])
    t = _table([1, 2, 3, 4], [date(2024, 1, 2), date(1960, 1, 1), date(2024, 1, 3), None])
    t["d"] = t["d"].astype("date64[pyarrow]")
    if swap:
        s, t = t, s

    cmp = compare(s, t, keys="id", tolerance=tolerance)
    assert _ids(cmp) == [3]
    assert _n_failed(s, t, tolerance) == 1
    changed = cmp.rows("changed")
    assert [changed["d_source"].dtype, changed["d_target"].dtype] == [s["d"].dtype, t["d"].dtype]
    shown = [str(changed[c].iloc[0]) for c in ("d_source", "d_target")]
    assert shown == [str(s["d"].iloc[2]), str(t["d"].iloc[2])]
    assert sorted(shown) == ["2024-01-01", "2024-01-03"]


@pytest.mark.parametrize("dtype", ["datetime64[ns]", "timestamp[ns][pyarrow]"])
def test_object_dates_with_a_tolerance_in_nanoseconds(dtype):
    # Times 1 and 2 nanoseconds after and before midnight, of a day after and one before 1970
    days, offsets = [date(2024, 1, 1), date(1960, 1, 1)], [0, 1, -1, 2, -2]
    ids = list(range(10))
    s = _table(ids, [day for day in days for _ in offsets])
    times = [
        pd.Timestamp(day).as_unit("ns") + pd.Timedelta(n, "ns") for day in days for n in offsets
    ]
    t = pd.DataFrame({"id": ids, "d": pd.Series(times, dtype="datetime64[ns]").astype(dtype)})

    for tolerance, changed in (
        (pd.Timedelta(1, "ns"), [3, 4, 8, 9]),
        (pd.Timedelta(2, "ns"), []),
        (datetime.timedelta(0), [1, 2, 3, 4, 6, 7, 8, 9]),
    ):
        assert _ids(compare(s, t, keys="id", tolerance=tolerance)) == changed
        assert _ids(compare(t, s, keys="id", tolerance=tolerance)) == changed
        assert _n_failed(s, t, tolerance) == len(changed)


@pytest.mark.parametrize("unit", ["s", "ms", "us"])
@pytest.mark.parametrize("arrow", [False, True])
def test_object_dates_and_times_far_from_them(unit, arrow):
    # The last two are the limits of 64-bit integers, which are only within the largest tolerance
    # (2.7 million years) in microseconds. An ordinary first row keeps pandas 2's concat from
    # calling `as_py()` on an out-of-range Arrow timestamp when checking `values[0]`.
    limit = 2**63 - 1
    far = np.array(["2024-01-01", "40000-01-01", "-30000-01-01"], f"datetime64[{unit}]").astype(
        "int64"
    )
    times = pd.Series(np.array([*far, limit, -limit]).view(f"datetime64[{unit}]"))
    if arrow:
        times = times.astype(f"timestamp[{unit}][pyarrow]")
    s = _table(
        [1, 2, 3, 4, 5],
        [date(2024, 1, 1), date(9999, 12, 31), date(1, 1, 1), date(9999, 12, 31), date(1, 1, 1)],
    )
    t = pd.DataFrame({"id": [1, 2, 3, 4, 5], "d": times})

    # (the changed rows aren't read, since Python has no dates for them)
    largest = datetime.timedelta.max
    n_changed = 0 if unit == "us" else 2
    assert compare(s, t, keys="id", tolerance=largest).n_changed == n_changed
    assert compare(t, s, keys="id", tolerance=largest).n_changed == n_changed
    assert compare(s, t, keys="id", tolerance="10000000d").n_changed == 4
    assert _n_failed(s[:3], t[:3], largest) == 0


@pytest.mark.parametrize("dtype", ["datetime64[us, UTC]", "timestamp[us, tz=UTC][pyarrow]"])
def test_object_dates_and_a_time_zone_are_compared_without_the_tolerance(dtype):
    # (as for a datetime without a time zone)
    s = _table([1], [date(2024, 1, 1)])
    t = pd.DataFrame({"id": [1], "d": _dates([date(2024, 1, 2)], "numpy_datetime")})
    t["d"] = t["d"].dt.tz_localize("UTC").astype(dtype)

    for tolerance in ("1d", {"d": "1d"}):
        assert compare(s, t, keys="id", tolerance=tolerance).n_changed == 1
        assert compare(t, s, keys="id", tolerance=tolerance).n_changed == 1


@pytest.mark.parametrize("other", ["text", 5, datetime.datetime(2024, 1, 1)])
def test_mixed_object_columns_are_not_dates(other):
    # The mixed value comes last, and only in a row that isn't matched
    mixed = _table([1, 2], [date(2024, 1, 1), other])
    dates = _table([1, 3], [date(2024, 1, 2), date(2024, 1, 1)])

    assert compare(mixed, dates, keys="id", tolerance="1d").n_changed == 1
    assert compare(dates, mixed, keys="id", tolerance="1d").n_changed == 1
    with pytest.raises(ValueError, match="tolerance for column 'd' is a duration"):
        compare(mixed, dates, keys="id", tolerance={"d": "1d"})


def test_object_dates_and_a_column_without_values():
    dates, nulls = _table([1, 2], [date(2024, 1, 1), None]), _table([1, 2], [None, None])

    for tolerance in ("1d", {"d": "1d"}):
        assert _ids(compare(dates, nulls, keys="id", tolerance=tolerance)) == [1]
        assert _ids(compare(nulls, dates, keys="id", tolerance=tolerance)) == [1]
        assert compare(dates, nulls[:0], keys="id", tolerance=tolerance).n_missing == 2


def test_object_dates_with_a_numeric_tolerance():
    s, t = _table([1], [date(2024, 1, 1)]), _table([1], [date(2024, 1, 2)])

    assert compare(s, t, keys="id", tolerance=5).n_changed == 1
    with pytest.raises(ValueError, match="can't have a tolerance"):
        compare(s, t, keys="id", tolerance={"d": 5})


def test_object_dates_with_a_column_named_like_a_check():
    # (`d` is the first column compared, so its check would be named `__pb_w0`)
    s = _table([1, 2, 2], [date(2024, 1, 1)] * 3).assign(__pb_w0=True)
    t = _table([1, 2, 2], [date(2024, 1, 3)] * 3).assign(__pb_w0=True)

    for tolerance, n_changed in (("1d", 1), ("2d", 0)):
        cmp = compare(s, t, keys="id", dup_keys="compare", tolerance=tolerance)
        assert cmp.column_mismatches == {"d": n_changed, "__pb_w0": 0}
        assert cmp._dup_pairs(limit=10).rows() == [(2, n_changed == 1, False)] * 4


@pytest.mark.parametrize("day", ["1d", pd.Timedelta(1, "D")])
def test_object_dates_and_object_decimals_with_tolerances(day):
    # (the `Decimal` values become Arrow decimals before the dates are checked)
    s = _table([1, 2, 3, 4], [date(2024, 1, 1)] * 3 + [None])
    t = _table([1, 2, 3, 4], [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 1), None])
    s["amount"] = pd.Series([Decimal("2.50"), Decimal("1.00"), Decimal("1.00"), None], dtype=object)
    t["amount"] = pd.Series([Decimal("2.6"), Decimal("1.0"), Decimal("1.5"), None], dtype=object)

    for tolerance, mismatches in (
        ({"d": day, "amount": 0.1}, {"d": 1, "amount": 1}),
        ({"d": day, "amount": 0.5}, {"d": 1, "amount": 0}),
        (day, {"d": 1, "amount": 2}),
        (0.1, {"d": 2, "amount": 1}),
    ):
        cmp = compare(s, t, keys="id", tolerance=tolerance)
        assert cmp.column_mismatches == mismatches
        assert _n_failed(s, t, tolerance) == cmp.n_changed
    assert type(cmp.rows("changed")["d_source"].iloc[0]) is date


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("keys", ["id", None])
@pytest.mark.parametrize("null_equal", [True, False])
def test_object_dates_and_missing_decimals(mixed, keys, null_equal):
    # (pandas treats `Decimal("NaN")` as missing, but can't convert it to a datetime)
    s, t = _table([1], [Decimal("NaN")]), _table([1], [date(2024, 1, 1)])
    n_changed = 1
    if mixed:
        s = _table([1, 2], [Decimal("NaN"), date(2024, 1, 2)])
        t = _table([1, 2], [None, date(2024, 1, 1)])
        n_changed = int(not null_equal)

    options = {"tolerance": "1d", "keys": keys, "null_equal": null_equal}
    for source, target in ((s, t), (t, s)):
        assert compare(source, target, **options).column_mismatches["d"] == n_changed
        assert _n_failed(source, target, **options) == n_changed
