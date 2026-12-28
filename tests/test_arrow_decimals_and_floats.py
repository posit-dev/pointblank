"""Tests for comparing decimals with floats on PyArrow and Arrow-backed pandas."""

from __future__ import annotations

from decimal import Decimal

import pandas as pd
import pyarrow as pa
import pytest

import pointblank as pb

# PyArrow converts the first three with a rounding error (e.g., to `0.35000000000000003`)
_FLOATS = [0.35, 0.57, 1.15, 0.5, -0.35, None]
_N = len(_FLOATS)

_BACKENDS = ["pyarrow", "pandas_arrow", "pandas_mixed", "pandas_object"]


def _table(backend: str, dtype: pa.DataType = pa.decimal128(10, 2)):
    decimals = [None if value is None else Decimal(str(value)) for value in _FLOATS]
    tbl = pa.table(
        {"id": list(range(_N)), "price": pa.array(decimals, type=dtype), "paid": _FLOATS}
    )
    if backend == "pyarrow":
        return tbl
    if backend == "pandas_object":
        return tbl.to_pandas()
    df = tbl.to_pandas(types_mapper=pd.ArrowDtype)
    if backend == "pandas_mixed":
        df["paid"] = pd.array(_FLOATS, dtype="Float64")
    # (a repeated index shouldn't matter)
    return df.set_axis([0] * _N)


def _n_passed(validation: pb.Validate) -> list[int]:
    validation = validation.interrogate()
    assert all(step.eval_error is None for step in validation.validation_info)
    return list(validation.n_passed().values())


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("dtype", [pa.decimal128(10, 2), pa.decimal128(38, 4)], ids=str)
def test_decimal_and_float_columns(backend: str, dtype: pa.DataType) -> None:
    validation = pb.Validate(_table(backend, dtype))
    for column, other in (("price", "paid"), ("paid", "price")):
        value = pb.col(other)
        validation = (
            validation.col_vals_eq(column, value)
            .col_vals_ge(column, value)
            .col_vals_le(column, value)
            .col_vals_between(column, value, value)
            .col_vals_ne(column, value)
            .col_vals_gt(column, value)
            .col_vals_lt(column, value)
            .col_vals_outside(column, value, value)
        )

    assert _n_passed(validation) == [5, 5, 5, 5, 0, 0, 0, 0] * 2


@pytest.mark.parametrize("backend", _BACKENDS)
def test_decimal_column_and_float_value(backend: str) -> None:
    validation = (
        pb.Validate(_table(backend))
        .col_vals_eq("price", 0.35)
        .col_vals_ne("price", 0.35)
        .col_vals_gt("price", 0.35)
        .col_vals_le("price", 0.35)
        .col_vals_between("price", 0.35, 0.57)
        .col_vals_between("price", 0.35, 0.57, inclusive=(False, False))
        .col_vals_outside("price", 0.35, 0.57)
    )

    assert _n_passed(validation) == [1, 4, 3, 2, 3, 1, 2]


@pytest.mark.parametrize("backend", _BACKENDS)
def test_decimal_column_in_set_of_floats(backend: str) -> None:
    validation = (
        pb.Validate(_table(backend))
        .col_vals_in_set("price", [0.35, 0.57, 9.99])
        .col_vals_not_in_set("price", [0.35, 0.57, 9.99])
        .col_missing_only_coded(
            "price", pb.MissingSpec({0.35: "refused"}, null_is_missing=False), max_val=-0.35
        )
        .col_missing_only_coded(
            "price", pb.MissingSpec({9.99: "refused"}, null_is_missing=False), max_val=0.57
        )
    )

    assert _n_passed(validation) == [2, 3, 2, 4]


@pytest.mark.parametrize("backend", _BACKENDS)
def test_segments_of_decimal_column_given_as_floats(backend: str) -> None:
    validation = pb.Validate(_table(backend)).col_vals_ge("id", 0, segments=("price", [0.35, 1.15]))

    assert _n_passed(validation) == [1, 1]


@pytest.mark.parametrize("backend", ["pyarrow", "pandas_arrow"])
def test_decimal_keys_in_table_with_floats(backend: str) -> None:
    tbl = _table(backend)
    validation = (
        pb.Validate(tbl)
        .col_vals_in_table("price", ref_table=tbl, ref_column="paid")
        .col_vals_in_table(["id", "price"], ref_table=tbl, ref_column=["id", "paid"])
        .col_vals_in_table(["id", "paid"], ref_table=tbl, ref_column=["id", "price"])
    )

    assert _n_passed(validation) == [5, 5, 5]
