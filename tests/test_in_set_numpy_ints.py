import json
import numbers
from decimal import Decimal
from enum import Enum

import duckdb
import ibis
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import pointblank as pb

BACKENDS = ["pandas", "polars", "pyarrow", "duckdb", "ibis_duckdb"]
METHODS = ["col_vals_in_set", "col_vals_not_in_set"]
INT_TYPES = [
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
]


# A DuckDB relation doesn't keep its connection open, so one is shared by the tests
DUCKDB = duckdb.connect()


class NumPyCode(Enum):
    LOW = np.int64(1)
    HIGH = np.uint8(3)


class Code(int):
    """An `int` with a different value when it is converted with `int()`."""

    def __int__(self) -> int:
        return 6


@numbers.Integral.register
class NotAnIndex:
    """A registered `Integral` that can't be converted to a Python integer."""

    __index__ = None


def _table(backend: str, values: list, dtype=np.int64):
    """A table with the values in column `a`."""
    data = np.array(values, dtype=dtype)
    if backend == "pandas":
        return pd.DataFrame({"a": data})
    if backend == "polars":
        return pl.DataFrame({"a": data})
    if backend == "pyarrow":
        return pa.table({"a": data})
    if backend == "duckdb":
        return DUCKDB.from_arrow(pa.table({"a": data}))
    if backend == "ibis_duckdb":
        return ibis.duckdb.connect().create_table("tbl", pa.table({"a": data}))
    raise ValueError(backend)


def _counts(tbl, method: str, set_values) -> tuple[int, int]:
    """The numbers of passing and failing test units of a step."""
    validation = getattr(pb.Validate(tbl), method)(columns="a", set=set_values).interrogate()
    return validation.n_passed(i=1, scalar=True), validation.n_failed(i=1, scalar=True)


def _step_values(method: str, set_values) -> list:
    """The set of values that is kept in a step."""
    validation = getattr(pb.Validate(pd.DataFrame({"a": [1]})), method)(columns="a", set=set_values)
    return validation.validation_info[0].values


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("int_type", INT_TYPES)
def test_numpy_integers_in_set(backend, int_type) -> None:
    largest = min(np.iinfo(int_type).max, np.iinfo(np.int64).max)
    tbl = _table(backend, [1, 2, 3, largest], dtype=int_type)
    set_values = [int_type(1), int_type(2), int_type(largest)]

    assert _counts(tbl, "col_vals_in_set", set_values) == (3, 1)
    assert _counts(tbl, "col_vals_not_in_set", set_values) == (1, 3)


@pytest.mark.parametrize("backend", BACKENDS)
def test_unique_values_of_a_pandas_series_in_set(backend) -> None:
    set_values = list(pd.Series([1, -2, 1]).unique())
    assert all(isinstance(value, np.int64) for value in set_values)
    tbl = _table(backend, [1, -2, 3, 1])

    assert _counts(tbl, "col_vals_in_set", set_values) == (3, 1)
    assert _counts(tbl, "col_vals_not_in_set", set_values) == (1, 3)


# (Polars < 2.0 compares a `UInt64` column with Python integers of this size as floats)
@pytest.mark.parametrize(
    "backend, int_type",
    [(backend, np.int64) for backend in BACKENDS]
    + [(backend, np.uint64) for backend in BACKENDS if backend != "polars"],
)
def test_numpy_integers_above_2_53_are_exact(backend, int_type) -> None:
    # As floats, the first two values would be equal
    tbl = _table(backend, [2**53, 2**53 + 1, 2**53 + 2], dtype=int_type)
    set_values = [int_type(2**53 + 1)]

    assert _counts(tbl, "col_vals_in_set", set_values) == (1, 2)
    assert _counts(tbl, "col_vals_not_in_set", set_values) == (2, 1)


# PyArrow and Ibis can't look for a Python integer above the largest `int64` either
@pytest.mark.parametrize("backend", ["pandas", "polars", "duckdb"])
def test_largest_numpy_uint64_in_set(backend) -> None:
    tbl = _table(backend, [2**64 - 1, 2**64 - 2, 5], dtype=np.uint64)
    set_values = [np.uint64(2**64 - 1)]

    assert _counts(tbl, "col_vals_in_set", set_values) == (1, 2)
    assert _counts(tbl, "col_vals_not_in_set", set_values) == (2, 1)


@pytest.mark.parametrize("backend", ["polars", "duckdb"])
@pytest.mark.parametrize("set_values", [NumPyCode, list(NumPyCode), [NumPyCode.LOW, np.int16(3)]])
def test_enums_with_numpy_integers_in_set(backend, set_values) -> None:
    tbl = _table(backend, [1, 2, 3])

    assert _counts(tbl, "col_vals_in_set", set_values) == (2, 1)
    assert _counts(tbl, "col_vals_not_in_set", set_values) == (1, 2)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "set_values, expected",
    [
        ([np.int8(1), np.uint64(2**64 - 1)], [1, 2**64 - 1]),
        (np.array([1, 2], dtype=np.int32), [1, 2]),
        (np.int64(1), [1]),
        (NumPyCode, [1, 3]),
        ([NumPyCode.HIGH, 2, 2.5], [3, 2, 2.5]),
        ([np.float64(1.5), "x"], [1.5, "x"]),
    ],
)
def test_numpy_integers_are_kept_as_python_integers(method, set_values, expected) -> None:
    values = _step_values(method, set_values)

    assert values == expected
    assert not any(isinstance(value, np.integer) for value in values)


@pytest.mark.parametrize(
    "method, counts", [("col_vals_in_set", (2, 1)), ("col_vals_not_in_set", (1, 2))]
)
def test_int_subclasses_in_set_are_unchanged(method, counts) -> None:
    code = Code(5)

    assert _counts(pl.DataFrame({"a": [5, 5, 6]}), method, [code]) == counts
    assert _step_values(method, [code])[0] is code


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "pyarrow", "duckdb"])
def test_none_with_numpy_integers_in_set(tbl_type) -> None:
    arrow_tbl = pa.table({"a": [1, None, 2]})
    tbl = {
        "pandas": lambda: pd.DataFrame({"a": pd.array([1, None, 2], dtype="Int64")}),
        "polars": lambda: pl.DataFrame({"a": [1, None, 2]}),
        "pyarrow": lambda: arrow_tbl,
        "duckdb": lambda: DUCKDB.from_arrow(arrow_tbl),
    }[tbl_type]()

    assert _counts(tbl, "col_vals_in_set", [np.int64(1), None]) == (2, 1)
    assert _counts(tbl, "col_vals_in_set", [np.int64(1)]) == (1, 2)
    with pytest.raises(ValueError, match="can't contain `None`"):
        pb.Validate(tbl).col_vals_not_in_set(columns="a", set=[np.int64(1), None])


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "value",
    [
        np.bool_(True),
        Decimal("1"),
        1 + 0j,
        np.complex128(1),
        np.float32(1),
        NotAnIndex(),
        object(),
    ],
    ids=lambda value: type(value).__name__,
)
def test_other_types_are_still_rejected_in_set(method, value) -> None:
    with pytest.raises(ValueError, match="must be a list of floats, integers, or strings"):
        _step_values(method, [1, value])


# (NumPy registers its timedeltas as integers, and newer versions deprecate the unitless ones)
@pytest.mark.filterwarnings("ignore:The 'generic' unit:DeprecationWarning")
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("unit", [("D",), ()], ids=["days", "unitless"])
def test_numpy_timedeltas_are_still_rejected_in_set(method, unit) -> None:
    with pytest.raises(ValueError, match="must be a list of floats, integers, or strings"):
        _step_values(method, [1, np.timedelta64(5, *unit)])


def test_python_booleans_in_set_are_unchanged() -> None:
    values = _step_values("col_vals_in_set", [True, False])
    assert values[0] is True and values[1] is False

    with pytest.raises(ValueError, match="must not contain boolean values"):
        _step_values("col_vals_not_in_set", [True])


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow", "ibis_duckdb"])
def test_sundered_data_and_extracts_with_numpy_integers(backend) -> None:
    def values(tbl) -> list[int]:
        if isinstance(tbl, ibis.Table):
            tbl = tbl.to_pyarrow()
        return sorted(tbl["a"].to_numpy().tolist())

    validation = (
        pb.Validate(_table(backend, [1, 2, 3, 4]))
        .col_vals_in_set(columns="a", set=[np.int64(1), np.int64(2)])
        .interrogate()
    )

    assert values(validation.get_sundered_data(type="pass")) == [1, 2]
    assert values(validation.get_sundered_data(type="fail")) == [3, 4]
    assert values(validation.get_data_extracts(i=1, frame=True)) == [3, 4]


@pytest.mark.parametrize("method", METHODS)
def test_numpy_integers_in_set_are_written_to_json_and_yaml(method) -> None:
    tbl = pl.DataFrame({"a": [1, 2, 2**53 + 1]})

    def validate(set_values):
        return getattr(pb.Validate(tbl), method)(columns="a", set=set_values).interrogate()

    numpy_step = validate([np.int64(1), np.uint64(2**53 + 1)])
    python_step = validate([1, 2**53 + 1])

    report = json.loads(numpy_step.get_json_report(use_fields=["values"]))
    assert report == json.loads(python_step.get_json_report(use_fields=["values"]))
    assert report[0]["values"] == [1, 2**53 + 1]

    yaml = numpy_step.to_yaml()
    assert yaml == python_step.to_yaml()
    read_back = pb.yaml_interrogate(yaml, set_tbl=tbl)
    assert read_back.validation_info[0].values == [1, 2**53 + 1]
    assert read_back.n_passed(i=1) == numpy_step.n_passed(i=1)
