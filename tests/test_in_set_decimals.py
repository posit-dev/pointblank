from decimal import Decimal

import narwhals as nw
import pandas as pd
import polars as pl
import pytest

import pointblank as pb
from pointblank import MissingSpec, Validate, seg_group
from pointblank._utils import _is_in

duckdb = pytest.importorskip("duckdb")
pa = pytest.importorskip("pyarrow")

ARROW_BACKENDS = ["pyarrow", "pandas_arrow"]
BACKENDS = [*ARROW_BACKENDS, "pandas_object", "polars", "duckdb"]

VALUES = [Decimal("5.00"), Decimal("7.25"), Decimal("-5.00"), None]


def _table(backend, values, dtype):
    return _from_arrow(backend, pa.table({"x": pa.array(values, dtype)}))


def _from_arrow(backend, tbl):
    if backend == "pandas_arrow":
        return tbl.to_pandas(types_mapper=pd.ArrowDtype)
    if backend == "pandas_object":
        return tbl.to_pandas()
    if backend == "polars":
        return pl.from_arrow(tbl)
    if backend == "duckdb":
        return duckdb.from_arrow(tbl)
    return tbl


def _check(tbl, values, set_values):
    """Check both membership methods against the exact comparisons of Python."""
    n_in = sum(v is not None and v in set_values for v in values)
    n_missing = values.count(None)

    in_set = Validate(tbl).col_vals_in_set("x", set=set_values).interrogate()
    not_in_set = Validate(tbl).col_vals_not_in_set("x", set=set_values).interrogate()

    assert in_set.validation_info[0].eval_error is None
    assert not_in_set.validation_info[0].eval_error is None
    assert in_set.n_passed(i=1, scalar=True) == n_in
    assert in_set.n_failed(i=1, scalar=True) == len(values) - n_in
    assert not_in_set.n_passed(i=1, scalar=True) == len(values) - n_in - n_missing
    assert not_in_set.n_failed(i=1, scalar=True) == n_in + n_missing


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "set_values", [[5, 10], [-5, 5], [100], [5, 100], [5, 10**15], []], ids=str
)
def test_decimal_column_with_integer_set(backend, set_values) -> None:
    # PyArrow cast the column to integers, which failed due to the `7.25`
    _check(_table(backend, VALUES, pa.decimal128(4, 2)), VALUES, set_values)


@pytest.mark.parametrize("backend", ARROW_BACKENDS)
@pytest.mark.parametrize(
    "dtype, values, set_values",
    [
        (pa.decimal256(4, 2), VALUES, [5, 100]),
        (pa.decimal256(4, 2), VALUES, [100]),
        # Integers above the 64-bit range, that do and don't fit in the type of the column
        (pa.decimal128(4, 2), VALUES, [-5, 10**40]),
        (pa.decimal128(38, 0), [Decimal(10**37), None], [10**37, 10**38]),
        (pa.decimal256(60, 2), [Decimal(-(10**57)), Decimal("0.01")], [-(10**57), 10**58]),
    ],
    ids=str,
)
def test_arrow_decimal_column_with_integer_set(backend, dtype, values, set_values) -> None:
    _check(_table(backend, values, dtype), values, set_values)


@pytest.mark.parametrize("backend", ARROW_BACKENDS)
@pytest.mark.parametrize(
    "dtype, values, set_values, expected",
    [
        # Only the multiples of 100 up to 999900 fit in this type
        (pa.decimal128(4, -2), [500, -999900, None], [500, -999900], [True, True, False]),
        (pa.decimal128(4, -2), [500, 600, None], [550, 600, 10**6], [False, True, False]),
        # Only 0 is an integer in this type
        (pa.decimal128(2, 3), [0, Decimal("0.012"), None], [0, 1], [True, False, False]),
    ],
    ids=str,
)
def test_is_in_arrow_decimal_scales(backend, dtype, values, set_values, expected) -> None:
    # (newer versions of Narwhals have no dtype for a decimal with a negative scale, so this can't
    # go through `Validate`)
    unscaled = [None if v is None else int(Decimal(v).scaleb(dtype.scale)) for v in values]
    column = pa.array(unscaled, pa.decimal128(dtype.precision, 0)).view(dtype)
    native = pa.table({"x": column})
    if backend == "pandas_arrow":
        native = pd.DataFrame({"x": pd.arrays.ArrowExtensionArray(column)})
    tbl = nw.from_native(native)

    result = tbl.select(_is_in("x", set_values, None, tbl).fill_null(False))

    assert result["x"].to_list() == expected


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("set_values, n_passed", [([5, None], 2), ([100, None], 1)], ids=str)
def test_decimal_column_with_integers_and_none(backend, set_values, n_passed) -> None:
    tbl = _table(backend, VALUES, pa.decimal128(4, 2))
    validation = Validate(tbl).col_vals_in_set("x", set=set_values).interrogate()

    assert validation.n_passed(i=1, scalar=True) == n_passed
    assert validation.n_failed(i=1, scalar=True) == 4 - n_passed


@pytest.mark.parametrize("backend", BACKENDS)
def test_decimal_column_with_integer_missing_codes(backend) -> None:
    # The row with the code of -5 (and the null) isn't checked against the set; -999 can't be held
    spec = MissingSpec(reasons={-5: "refused", -999: "not_asked"})
    tbl = _table(backend, VALUES, pa.decimal128(4, 2))
    validation = (
        Validate(tbl)
        .col_vals_in_set("x", set=[5], missing=spec)
        .col_vals_not_in_set("x", set=[5], missing=spec)
        .interrogate()
    )

    assert [step.eval_error for step in validation.validation_info] == [None, None]
    assert validation.n_failed(scalar=False) == {1: 1, 2: 1}


@pytest.mark.parametrize("backend", ARROW_BACKENDS)
@pytest.mark.parametrize(
    "set_values, n_passed", [([5, 7.25], 2), ([5.0, float("nan")], 1)], ids=str
)
def test_arrow_decimal_column_with_floats(backend, set_values, n_passed) -> None:
    # (without the null, as older versions of pandas match it to a `NaN` in the set)
    tbl = _table(backend, VALUES[:-1], pa.decimal128(4, 2))
    validation = Validate(tbl).col_vals_in_set("x", set=set_values).interrogate()

    assert validation.n_passed(i=1, scalar=True) == n_passed


@pytest.mark.parametrize("backend", ARROW_BACKENDS)
def test_arrow_decimal_column_with_booleans_is_an_error(backend) -> None:
    tbl = _table(backend, VALUES, pa.decimal128(4, 2))
    validation = Validate(tbl).col_vals_in_set("x", set=[True, 5]).interrogate()

    assert validation.validation_info[0].eval_error is True


# The other methods that check a column against integers (missing codes, the values of another
# table and segments) fail the same way without the table of the column
SPEC = MissingSpec(reasons={-5: "refused"})


@pytest.mark.parametrize("backend", [*ARROW_BACKENDS, "polars"])
@pytest.mark.parametrize("max_pct, n_passed", [(0.6, 1), (0.4, 0)])
def test_decimal_column_pct_missing_with_integer_codes(backend, max_pct, n_passed) -> None:
    # The code of -5 and the null are half of the rows
    tbl = _table(backend, VALUES, pa.decimal128(4, 2))
    validation = Validate(tbl).col_pct_missing("x", missing=SPEC, max_pct=max_pct).interrogate()

    assert validation.validation_info[0].eval_error is None
    assert validation.n_passed(i=1, scalar=True) == n_passed


@pytest.mark.parametrize("backend", [*ARROW_BACKENDS, "polars"])
def test_decimal_column_missing_only_coded_with_integers(backend) -> None:
    tbl = _table(backend, VALUES, pa.decimal128(4, 2))
    validation = Validate(tbl).col_missing_only_coded("x", missing=SPEC, allowed=[5]).interrogate()

    assert validation.validation_info[0].eval_error is None
    assert validation.n_failed(i=1, scalar=True) == 1


@pytest.mark.parametrize("backend", [*ARROW_BACKENDS, "polars"])
def test_decimal_columns_missing_consistent_with_integer_codes(backend) -> None:
    # Only the second row has the code in one of the columns
    y = [Decimal("1.00"), Decimal("-5.00"), Decimal("-5.00"), Decimal("3.00")]
    dtype = pa.decimal128(4, 2)
    tbl = _from_arrow(backend, pa.table({"x": pa.array(VALUES, dtype), "y": pa.array(y, dtype)}))
    validation = (
        Validate(tbl)
        .col_missing_consistent(["x", "y"], missing=SPEC, when_reason="refused")
        .interrogate()
    )

    assert validation.validation_info[0].eval_error is None
    assert validation.n_failed(i=1, scalar=True) == 1


@pytest.mark.parametrize("backend", [*ARROW_BACKENDS, "polars"])
def test_decimal_column_in_table_with_integer_column(backend) -> None:
    tbl = _table(backend, VALUES, pa.decimal128(4, 2))
    ref = _from_arrow(backend, pa.table({"x": [5, 6]}))
    validation = Validate(tbl).col_vals_in_table("x", ref, "x").interrogate()

    assert validation.validation_info[0].eval_error is None
    assert validation.n_passed(i=1, scalar=True) == 1


@pytest.mark.parametrize("backend", [*ARROW_BACKENDS, "polars"])
def test_decimal_column_missing_vals_tbl_with_integer_codes(backend) -> None:
    tbl = _table(backend, VALUES, pa.decimal128(4, 2))
    report = pb.missing_vals_tbl(tbl, missing={"x": SPEC})

    assert list(report._tbl_data["refused"]) == ["1 (25%)"]


@pytest.mark.parametrize("backend", [*ARROW_BACKENDS, "polars"])
@pytest.mark.parametrize("group, n", [([5], 1), ([5, -5], 2)], ids=str)
def test_decimal_column_segments_with_integer_group(backend, group, n) -> None:
    tbl = _table(backend, VALUES, pa.decimal128(4, 2))
    validation = (
        Validate(tbl).col_vals_not_null("x", segments=("x", seg_group(group))).interrogate()
    )

    assert validation.validation_info[0].eval_error is None
    assert validation.validation_info[0].n == n
