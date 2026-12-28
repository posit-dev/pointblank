"""Tests for comparing large integers with floats on PyArrow and Arrow-backed pandas."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from pointblank import Validate, col

# A float can't hold every integer that's larger than this
_BIG = 2**53

_STORAGE = ["pyarrow", "pandas", "pandas-integers", "pandas-floats"]


def _arrow_table(storage: str, data: dict[str, list]) -> pa.Table | pd.DataFrame:
    # The integers and floats are both in PyArrow, or only one of them is (in a pandas table)
    tbl = pa.table(data)
    # (in two chunks, like a table read from a file)
    tbl = pa.concat_tables([tbl.slice(0, 2), tbl.slice(2)])
    if storage == "pyarrow":
        return tbl
    # (a repeated index shouldn't matter)
    df = tbl.to_pandas(types_mapper=pd.ArrowDtype).set_axis([0] * len(tbl))
    # (built from the lists, as `astype()` may convert the integers to floats and back)
    if storage == "pandas-floats":
        df["i"] = pd.array(data["i"], dtype="Int64")
    if storage == "pandas-integers":
        df["f"] = pd.array(data["f"], dtype="Float64")
    return df


def _as_arrow(tbl) -> pa.Table:
    return tbl if isinstance(tbl, pa.Table) else pa.table(dict(tbl))


def _assert_rows_pass(validation, tbl, rows: list[int], n_rows: int) -> None:
    n_passed = validation.n_passed(i=1, scalar=True)
    assert (n_passed, validation.n_failed(i=1, scalar=True)) == (len(rows), n_rows - len(rows))

    # The extracts have the integers of the table, not the floats they're compared as
    extract = validation.get_data_extracts(i=1, frame=True)
    assert type(extract) is type(tbl)
    failed = [row for row in range(n_rows) if row not in rows]
    tbl, extract = _as_arrow(tbl), _as_arrow(extract)
    assert extract["row"].to_pylist() == failed
    assert extract["i"].type == tbl["i"].type
    assert extract["i"].to_pylist() == [tbl["i"].to_pylist()[row] for row in failed]

    # The step didn't stop the interrogation
    assert validation.n_passed(i=2, scalar=True) == 1


@pytest.mark.parametrize("na_pass", [False, True])
@pytest.mark.parametrize("storage", _STORAGE)
@pytest.mark.parametrize(
    "op, reverse_op, rows",
    [
        ("gt", "lt", [3, 8]),
        ("ge", "le", [1, 2, 3, 4, 5, 6, 8]),
        ("lt", "gt", [0, 7]),
        ("le", "ge", [0, 1, 2, 4, 5, 6, 7]),
        ("eq", "eq", [1, 2, 4, 5, 6]),
        ("ne", "ne", [0, 3, 7, 8]),
    ],
)
def test_comparison_large_arrow_integer_and_float_columns(
    storage, op, reverse_op, rows, na_pass
) -> None:
    # PyArrow raised an error for an integer over 2**53. It's rounded to a float, as on Polars, so
    # 2**53 + 1 is equal to the float 2**53 (rows 2 and 5)
    big, inf = float(_BIG), float("inf")
    data = {
        "row": list(range(12)),
        "i": [_BIG - 1, _BIG, _BIG + 1, 1 - _BIG, -_BIG, -_BIG - 1, 5, 5, 5, 5, None, 5],
        "j": [0] * 12,
        "f": [big, big, big, -big, -big, -big, 5.0, inf, -inf, float("nan"), 1.0, None],
    }
    tbl = _arrow_table(storage, data)
    rows = rows + [9, 10, 11] * na_pass

    for method, column, other in ((op, "i", "f"), (reverse_op, "f", "i")):
        validation = getattr(Validate(tbl), f"col_vals_{method}")(
            column, col(other), na_pass=na_pass
        )
        _assert_rows_pass(validation.col_exists("i").interrogate(), tbl, rows, 12)


@pytest.mark.parametrize("storage", _STORAGE)
@pytest.mark.parametrize(
    "value, expected",
    [
        # Only a float rounds the integers
        (float(_BIG), {"gt": [], "ge": [1, 2], "lt": [0, 3, 5], "eq": [1, 2], "ne": [0, 3, 5]}),
        (_BIG, {"gt": [2], "ge": [1, 2], "lt": [0, 3, 5], "eq": [1], "ne": [0, 2, 3, 5]}),
        (-float(_BIG), {"gt": [0, 1, 2, 3], "ge": [0, 1, 2, 3, 5], "lt": [], "eq": [5]}),
        (-_BIG, {"ge": [0, 1, 2, 3], "lt": [5], "eq": []}),
        (np.float32(_BIG), {"gt": [], "le": [0, 1, 2, 3, 5], "eq": [1, 2]}),
        (4.5, {"gt": [0, 1, 2, 3], "lt": [5], "eq": []}),
        (float("inf"), {"ge": [], "lt": [0, 1, 2, 3, 5], "ne": [0, 1, 2, 3, 5]}),
        (float("-inf"), {"gt": [0, 1, 2, 3, 5], "le": [], "eq": []}),
        (float("nan"), {"ge": [], "le": [], "eq": []}),
    ],
)
def test_comparison_large_arrow_integers_and_value(storage, value, expected) -> None:
    data = {
        "row": list(range(6)),
        "i": [_BIG - 1, _BIG, _BIG + 1, 5, None, -_BIG - 1],
        "j": [0] * 6,
        "f": [0.0] * 6,
    }
    tbl = _arrow_table(storage, data)

    for op, rows in expected.items():
        validation = getattr(Validate(tbl), f"col_vals_{op}")("i", value).col_exists("i")
        _assert_rows_pass(validation.interrogate(), tbl, rows, 6)


@pytest.mark.parametrize("storage", _STORAGE)
@pytest.mark.parametrize(
    "column, low, high, inclusive, between, outside",
    [
        ("i", float(_BIG), float(_BIG), (True, True), [1, 2], [0]),
        ("i", float(_BIG), float(_BIG), (False, False), [], [0, 1, 2]),
        # A float as one bound doesn't round the integers for the other one
        ("i", float(_BIG), _BIG, (True, True), [1], [0, 2]),
        ("i", _BIG + 1, float(_BIG), (True, True), [2], [0, 1]),
        ("i", col("f"), col("j"), (True, True), [1], [0, 2]),
        ("i", col("f"), _BIG, (True, True), [1], [0, 2]),
        ("i", col("j"), float(_BIG), (True, False), [], [0, 1, 2]),
        ("i", _BIG, _BIG, (True, True), [1], [0, 2]),
        ("f", col("i"), float("inf"), (True, True), [0, 1, 2], []),
        ("f", col("i"), float("inf"), (False, True), [0], [1, 2]),
        ("f", 0, _BIG + 1, (True, True), [0, 1, 2], []),
        ("f", 0, _BIG + 1, (True, False), [], [0, 1, 2]),
    ],
)
def test_range_large_arrow_integers_and_floats(
    storage, column, low, high, inclusive, between, outside
) -> None:
    data = {
        "row": list(range(4)),
        "i": [_BIG - 1, _BIG, _BIG + 1, None],
        "j": [_BIG] * 4,
        "f": [float(_BIG)] * 3 + [None],
    }
    tbl = _arrow_table(storage, data)

    for method, rows in (("between", between), ("outside", outside)):
        for na_pass in (False, True):
            validation = getattr(Validate(tbl), f"col_vals_{method}")(
                column, low, high, inclusive=inclusive, na_pass=na_pass
            )
            _assert_rows_pass(
                validation.col_exists("i").interrogate(), tbl, rows + [3] * na_pass, 4
            )


@pytest.mark.parametrize("storage", ["pyarrow", "pandas"])
def test_comparison_large_unsigned_arrow_integers_and_floats(storage) -> None:
    data = {
        "i": pa.array([2**64 - 1, 2**63 + 1, 0], pa.uint64()),
        "f": pa.array([2.0**64, 2.0**63, 1.0], pa.float32()),
    }
    tbl = _arrow_table(storage, data)

    validation = (
        Validate(tbl)
        .col_vals_eq("i", col("f"))
        .col_vals_lt("f", col("i"))
        .col_vals_ge("i", 2.0**64)
        .col_vals_between("i", 2.0**63, col("f"))
        .interrogate()
    )

    assert validation.n_passed(scalar=False) == {1: 2, 2: 0, 3: 1, 4: 2}
    extract = _as_arrow(validation.get_data_extracts(i=3, frame=True))
    assert extract["i"].type == pa.uint64()
    assert extract["i"].to_pylist() == [2**63 + 1, 0]


@pytest.mark.parametrize("na_pass", [False, True])
@pytest.mark.parametrize("convert", [pa.table, pd.DataFrame, pl.DataFrame])
@pytest.mark.parametrize(
    "op, column, value",
    [
        ("gt", "pb_is_good_3", 2.0),
        ("gt", "pb_is_good_3", col("f")),
        ("lt", "f", col("pb_is_good_3")),
    ],
)
def test_comparison_column_named_like_internal_column(convert, op, column, value, na_pass) -> None:
    # The comparison replaced this column before its missing values were looked up
    tbl = convert({"pb_is_good_3": [1.0, 3.0, None, float("nan")], "f": [2.0] * 4})

    validation = getattr(Validate(tbl), f"col_vals_{op}")(column, value, na_pass=na_pass)
    validation.interrogate()

    n_passed = 3 if na_pass else 1
    assert validation.n_passed(i=1, scalar=True) == n_passed
    assert validation.n_failed(i=1, scalar=True) == 4 - n_passed
