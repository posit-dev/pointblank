import datetime
from decimal import Decimal

import narwhals as nw
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import pointblank as pb


# ── Single-column FK ──────────────────────────────────────────────────────────


def test_single_col_all_pass():
    ref = pl.DataFrame({"id": [1, 2, 3, 4, 5]})
    tbl = pl.DataFrame({"customer_id": [1, 2, 3]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns="customer_id", ref_table=ref, ref_column="id")
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 3
    assert v.n_failed(i=1, scalar=True) == 0


def test_single_col_some_fail():
    ref = pl.DataFrame({"id": [1, 2, 3]})
    tbl = pl.DataFrame({"customer_id": [1, 2, 99, 100]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns="customer_id", ref_table=ref, ref_column="id")
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 2
    assert v.n_failed(i=1, scalar=True) == 2


def test_single_col_all_fail():
    ref = pl.DataFrame({"id": [1, 2, 3]})
    tbl = pl.DataFrame({"customer_id": [10, 20, 30]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns="customer_id", ref_table=ref, ref_column="id")
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 0
    assert v.n_failed(i=1, scalar=True) == 3


def test_single_col_string_values():
    ref = pl.DataFrame({"code": ["A", "B", "C"]})
    tbl = pl.DataFrame({"product_code": ["A", "B", "D"]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns="product_code", ref_table=ref, ref_column="code")
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 2
    assert v.n_failed(i=1, scalar=True) == 1


def test_same_column_name():
    ref = pl.DataFrame({"id": [1, 2, 3]})
    tbl = pl.DataFrame({"id": [1, 2, 99]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns="id", ref_table=ref, ref_column="id")
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 2
    assert v.n_failed(i=1, scalar=True) == 1


# ── na_pass behavior ─────────────────────────────────────────────────────────


def test_na_pass_false_nulls_fail():
    ref = pl.DataFrame({"id": [1, 2, 3]})
    tbl = pl.DataFrame({"fk": [1, None, 3]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns="fk", ref_table=ref, ref_column="id", na_pass=False)
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 2
    assert v.n_failed(i=1, scalar=True) == 1


def test_na_pass_true_nulls_pass():
    ref = pl.DataFrame({"id": [1, 2, 3]})
    tbl = pl.DataFrame({"fk": [1, None, 3]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns="fk", ref_table=ref, ref_column="id", na_pass=True)
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 3
    assert v.n_failed(i=1, scalar=True) == 0


def test_na_pass_true_with_failing_rows():
    ref = pl.DataFrame({"id": [1, 2, 3]})
    tbl = pl.DataFrame({"fk": [1, None, 99]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns="fk", ref_table=ref, ref_column="id", na_pass=True)
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 2
    assert v.n_failed(i=1, scalar=True) == 1


# ── Composite keys ───────────────────────────────────────────────────────────


def test_composite_key_all_pass():
    ref = pl.DataFrame({"region": ["US", "US", "EU"], "sku": ["A1", "B2", "A1"]})
    tbl = pl.DataFrame({"region": ["US", "EU"], "sku": ["A1", "A1"]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(
            columns=["region", "sku"],
            ref_table=ref,
            ref_column=["region", "sku"],
        )
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 2
    assert v.n_failed(i=1, scalar=True) == 0


def test_composite_key_some_fail():
    ref = pl.DataFrame({"region": ["US", "US", "EU"], "sku": ["A1", "B2", "A1"]})
    tbl = pl.DataFrame({"region": ["US", "EU", "US"], "sku": ["A1", "A1", "C3"]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(
            columns=["region", "sku"],
            ref_table=ref,
            ref_column=["region", "sku"],
        )
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 2
    assert v.n_failed(i=1, scalar=True) == 1


def test_composite_key_different_column_names():
    ref = pl.DataFrame({"r": ["US", "EU"], "s": ["A1", "A1"]})
    tbl = pl.DataFrame({"region": ["US", "EU", "US"], "sku": ["A1", "A1", "B2"]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(
            columns=["region", "sku"],
            ref_table=ref,
            ref_column=["r", "s"],
        )
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 2
    assert v.n_failed(i=1, scalar=True) == 1


def test_composite_key_na_pass_true():
    ref = pl.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    tbl = pl.DataFrame({"a": [1, None, 3], "b": ["x", None, "z"]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(
            columns=["a", "b"],
            ref_table=ref,
            ref_column=["a", "b"],
            na_pass=True,
        )
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 2
    assert v.n_failed(i=1, scalar=True) == 1


# ── Callable ref_table ────────────────────────────────────────────────────────


def test_callable_ref_table():
    def get_ref():
        return pl.DataFrame({"id": [10, 20, 30]})

    tbl = pl.DataFrame({"fk": [10, 20, 99]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns="fk", ref_table=get_ref, ref_column="id")
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 2
    assert v.n_failed(i=1, scalar=True) == 1


# ── Cross-backend: Polars ↔ Pandas ───────────────────────────────────────────


def test_polars_tbl_pandas_ref():
    ref = pd.DataFrame({"id": [1, 2, 3]})
    tbl = pl.DataFrame({"fk": [1, 2, 99]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns="fk", ref_table=ref, ref_column="id")
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 2
    assert v.n_failed(i=1, scalar=True) == 1


def test_pandas_tbl_polars_ref():
    ref = pl.DataFrame({"id": [1, 2, 3]})
    tbl = pd.DataFrame({"fk": [1, 2, 99]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns="fk", ref_table=ref, ref_column="id")
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 2
    assert v.n_failed(i=1, scalar=True) == 1


# ── Cross-backend: DuckDB ────────────────────────────────────────────────────


@pytest.fixture
def duckdb_connection():
    duckdb = pytest.importorskip("duckdb")
    conn = duckdb.connect()
    yield conn
    conn.close()


def test_polars_tbl_duckdb_ref(duckdb_connection):
    ibis = pytest.importorskip("ibis")
    conn = ibis.duckdb.from_connection(duckdb_connection)
    ref = conn.create_table("ref_ids", obj=pd.DataFrame({"id": [1, 2, 3]}))

    tbl = pl.DataFrame({"fk": [1, 2, 99]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns="fk", ref_table=ref, ref_column="id")
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 2
    assert v.n_failed(i=1, scalar=True) == 1


def test_duckdb_tbl_polars_ref(duckdb_connection):
    ibis = pytest.importorskip("ibis")
    conn = ibis.duckdb.from_connection(duckdb_connection)
    tbl = conn.create_table("orders", obj=pd.DataFrame({"fk": [1, 2, 99]}))

    ref = pl.DataFrame({"id": [1, 2, 3]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns="fk", ref_table=ref, ref_column="id")
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 2
    assert v.n_failed(i=1, scalar=True) == 1


# ── Duplicate ref values don't inflate results ───────────────────────────────


def test_ref_duplicates_handled():
    ref = pl.DataFrame({"id": [1, 1, 2, 2, 3, 3]})
    tbl = pl.DataFrame({"fk": [1, 2, 3]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns="fk", ref_table=ref, ref_column="id")
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 3
    assert v.n_failed(i=1, scalar=True) == 0


# ── Empty tables ──────────────────────────────────────────────────────────────


def test_empty_data_table():
    ref = pl.DataFrame({"id": [1, 2, 3]})
    tbl = pl.DataFrame({"fk": pl.Series([], dtype=pl.Int64)})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns="fk", ref_table=ref, ref_column="id")
        .interrogate()
    )

    assert v.n(i=1, scalar=True) == 0


def test_empty_ref_table_all_fail():
    ref = pl.DataFrame({"id": pl.Series([], dtype=pl.Int64)})
    tbl = pl.DataFrame({"fk": [1, 2]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns="fk", ref_table=ref, ref_column="id")
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 0
    assert v.n_failed(i=1, scalar=True) == 2


# ── Validation errors ────────────────────────────────────────────────────────


def test_mismatched_column_counts():
    ref = pl.DataFrame({"a": [1], "b": [2]})
    tbl = pl.DataFrame({"x": [1]})

    with pytest.raises(ValueError, match="same length"):
        pb.Validate(data=tbl).col_vals_in_table(
            columns="x",
            ref_table=ref,
            ref_column=["a", "b"],
        )


# ── Thresholds ────────────────────────────────────────────────────────────────


def test_threshold_warn():
    ref = pl.DataFrame({"id": [1, 2, 3]})
    tbl = pl.DataFrame({"fk": [1, 2, 99, 100]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(
            columns="fk",
            ref_table=ref,
            ref_column="id",
            thresholds=pb.Thresholds(warning=0.3),
        )
        .interrogate()
    )

    assert v.n_failed(i=1, scalar=True) == 2
    assert v.all_passed() is False


# ── Multiple steps ────────────────────────────────────────────────────────────


def test_multiple_in_table_steps():
    customers = pl.DataFrame({"id": [1, 2, 3]})
    products = pl.DataFrame({"sku": ["A", "B", "C"]})

    orders = pl.DataFrame(
        {
            "customer_id": [1, 2, 99],
            "product_sku": ["A", "B", "D"],
        }
    )

    v = (
        pb.Validate(data=orders)
        .col_vals_in_table(columns="customer_id", ref_table=customers, ref_column="id")
        .col_vals_in_table(columns="product_sku", ref_table=products, ref_column="sku")
        .interrogate()
    )

    assert v.n_failed(i=1, scalar=True) == 1
    assert v.n_failed(i=2, scalar=True) == 1


# ── Method chaining ──────────────────────────────────────────────────────────


def test_chaining_with_other_validations():
    ref = pl.DataFrame({"id": [1, 2, 3]})
    tbl = pl.DataFrame({"fk": [1, 2, 3], "value": [10, 20, 30]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns="fk", ref_table=ref, ref_column="id")
        .col_vals_gt(columns="value", value=0)
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 3
    assert v.n_passed(i=2, scalar=True) == 3


@pytest.mark.parametrize(
    "tbl_values, ref_values",
    [([1.0, 2.0, 99.0], [1, 2, 3]), ([1, 2, 99], [1.0, 2.0, 3.0])],
    ids=["float_tbl_int_ref", "int_tbl_float_ref"],
)
def test_single_col_int_float_mismatch(tbl_values, ref_values):
    # Polars >= 2.0 no longer coerces between integers and floats in `is_in()`
    ref = pl.DataFrame({"id": ref_values})
    tbl = pl.DataFrame({"fk": tbl_values})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns="fk", ref_table=ref, ref_column="id")
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 2
    assert v.n_failed(i=1, scalar=True) == 1


# ── Composite keys across backends and key dtypes ────────────────────────────


def _to_backend(df: pl.DataFrame, backend: str):
    if backend == "pandas":
        return df.to_pandas()
    if backend == "duckdb":
        ibis = pytest.importorskip("ibis")
        return ibis.memtable(df.to_arrow())
    if backend == "lazy":
        return df.lazy()
    if backend == "pyarrow":
        return df.to_arrow()
    return df


@pytest.mark.parametrize("backend", ["polars", "pandas", "duckdb"])
def test_composite_key_backends(backend):
    ref = _to_backend(pl.DataFrame({"a": [1, 2, 9], "b": ["x", "y", "z"]}), backend)
    tbl = _to_backend(pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}), backend)

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns=["a", "b"], ref_table=ref, ref_column=["a", "b"])
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 2
    assert v.n_failed(i=1, scalar=True) == 1


@pytest.mark.parametrize("ref_backend", ["polars", "lazy", "pandas", "pyarrow", "duckdb"])
@pytest.mark.parametrize("tbl_backend", ["polars", "lazy", "pandas", "pyarrow", "duckdb"])
def test_keys_of_different_backends(tbl_backend, ref_backend):
    dates = [datetime.date(2024, 1, day) for day in (1, 2, 3)]
    ref = pl.DataFrame({"a": [1, 2, 9], "b": ["x", "y", "z"], "c": dates[:2] + [None]})
    tbl = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"], "c": dates})

    v = (
        pb.Validate(data=_to_backend(tbl, tbl_backend))
        .col_vals_in_table(
            columns=["a", "b", "c"],
            ref_table=_to_backend(ref, ref_backend),
            ref_column=["a", "b", "c"],
        )
        .col_vals_in_table(columns="c", ref_table=_to_backend(ref, ref_backend), ref_column="c")
        .interrogate()
    )

    assert v.n_passed() == {1: 2, 2: 2}
    assert v.n_failed() == {1: 1, 2: 1}


def test_other_reference_columns_are_not_converted():
    ref = pd.DataFrame({"a": [1, 2], "other": [1, "x"]})  # (Arrow has no type for `other`)
    tbl = pl.DataFrame({"a": [1, 2, 3]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns="a", ref_table=ref, ref_column="a")
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 2


def test_composite_key_pyarrow_string_types():
    ref = pa.table({"a": [1, 2], "b": pa.array(["x", "y"], pa.large_string())})
    tbl = pa.table({"a": [1, 2, 3], "b": pa.array(["x", "y", "z"], pa.string())})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns=["a", "b"], ref_table=ref, ref_column=["a", "b"])
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 2
    assert v.n_failed(i=1, scalar=True) == 1


def test_date_key_with_missing_datetimes_in_pandas():
    dates = [datetime.date(2024, 1, 1), datetime.date(2024, 1, 2), None]
    tbl = pd.DataFrame({"k": pd.Series(dates, dtype=pd.ArrowDtype(pa.date32()))})
    ref = pd.DataFrame({"k": pd.to_datetime(["2024-01-01", None])})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns="k", ref_table=ref, ref_column="k")
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 1


def test_date_key_matches_datetime_at_midnight_only():
    dates = pl.DataFrame({"k": [datetime.date(2024, 1, 1), datetime.date(2024, 1, 2)]})
    datetimes = pl.DataFrame(
        {"k": [datetime.datetime(2024, 1, 1), datetime.datetime(2024, 1, 2, 12)]}
    )

    for tbl, ref in [(dates, datetimes), (datetimes, dates)]:
        for columns in ("k", ["k"]):
            v = (
                pb.Validate(data=tbl)
                .col_vals_in_table(columns=columns, ref_table=ref, ref_column=columns)
                .interrogate()
            )
            assert v.n_passed(i=1, scalar=True) == 1


@pytest.mark.parametrize("backend", ["polars", "pandas", "duckdb"])
@pytest.mark.parametrize(
    "tbl_dtype, ref_values, ref_dtype, n_passed",
    [
        (pl.Int64, [1.0, 2.0, 9.0], pl.Float64, 2),
        (pl.Int64, [1.0, 2.5, 9.0], pl.Float64, 1),  # 2.5 can't match an integer key
        (pl.Float64, [1, 2, 9], pl.Int64, 2),
        (pl.Int32, [1, 2, 9], pl.Int64, 2),
        (pl.UInt8, [1, 2, 9], pl.Int64, 2),
        (pl.Float32, [1.0, 2.0, 9.0], pl.Float64, 2),
    ],
    ids=["int_float", "int_float_fractional", "float_int", "int32_int64", "uint8_int64", "f32_f64"],
)
def test_composite_key_numeric_dtype_mismatch(backend, tbl_dtype, ref_values, ref_dtype, n_passed):
    ref = pl.DataFrame({"id": pl.Series(ref_values, dtype=ref_dtype), "k": ["x", "y", "z"]})
    tbl = pl.DataFrame({"fk": pl.Series([1, 2, 3], dtype=tbl_dtype), "k": ["x", "y", "z"]})

    v = (
        pb.Validate(data=_to_backend(tbl, backend))
        .col_vals_in_table(
            columns=["fk", "k"], ref_table=_to_backend(ref, backend), ref_column=["id", "k"]
        )
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == n_passed
    assert v.n_failed(i=1, scalar=True) == 3 - n_passed


def test_composite_key_decimal_float_mismatch():
    ref = pl.DataFrame({"id": [1.5, 2.0], "k": ["x", "y"]})
    tbl = pl.DataFrame({"fk": ["1.5", "2.0", "3.0"], "k": ["x", "y", "z"]}).with_columns(
        pl.col("fk").str.to_decimal(scale=1)
    )

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns=["fk", "k"], ref_table=ref, ref_column=["id", "k"])
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 2
    assert v.n_failed(i=1, scalar=True) == 1


@pytest.mark.parametrize("composite", [False, True])
@pytest.mark.parametrize("decimals_in_ref", [False, True])
def test_pandas_decimal_keys_match_numbers_as_written(decimals_in_ref, composite):
    """pandas compares a `Decimal` with the exact binary value of a float (`1.1` isn't 11/10)."""
    decimals = [Decimal("1.10"), Decimal("2.5"), None, Decimal("0.35"), Decimal("7")]
    floats = [1.1, 2.6, None, 0.35, 7.0]
    values, ref_values = (floats, decimals) if decimals_in_ref else (decimals, floats)
    # (the second key is a pair of an integer and a `Decimal` column)
    tbl = pd.DataFrame({"k": values, "n": range(5)})
    ref = pd.DataFrame({"k": ref_values, "n": [Decimal(i) for i in range(5)]})
    columns = ["k", "n"] if composite else "k"

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns=columns, ref_table=ref, ref_column=columns)
        .interrogate()
    )

    assert v.validation_info[0].eval_error is None
    assert v.n_passed(i=1, scalar=True) == 3
    assert v.get_data_extracts(i=1, frame=True)["n"].tolist() == [1, 2]
    passed = v.get_sundered_data("pass")["k"]
    assert passed.dtype == tbl["k"].dtype
    assert passed.tolist() == [values[0], values[3], values[4]]


def test_composite_key_cast_does_not_change_table():
    from pointblank._interrogation import interrogate_in_table

    ref = pl.DataFrame({"id": [1.0, 2.0], "k": ["x", "y"]})
    tbl = pl.DataFrame({"fk": [1, 2, 3], "k": ["x", "y", "z"]})

    result = interrogate_in_table(tbl, ["fk", "k"], ref, ["id", "k"], na_pass=False)

    assert result.schema["fk"] == pl.Int64
    assert result["pb_is_good_"].to_list() == [True, True, False]


@pytest.mark.parametrize("composite", [False, True])
@pytest.mark.parametrize("dates_in_ref", [False, True])
@pytest.mark.parametrize(
    "datetimes", ["datetime64[ns]", "datetime64[us]", "timestamp[us][pyarrow]"]
)
@pytest.mark.parametrize("dates", ["object", "date32[pyarrow]"])
def test_pandas_dates_match_datetimes_at_midnight(dates, datetimes, dates_in_ref, composite):
    """pandas doesn't find `date` objects among datetimes, and can't join the two."""
    days = [datetime.date(2024, 1, day) for day in (1, 2, 3)]
    times = pd.Series(["2024-01-01", "2024-01-02 12:00", None], dtype="datetime64[us]")
    tbl = pd.DataFrame({"k": pd.Series(days, dtype=dates), "n": [1, 2, 3]})
    ref = pd.DataFrame({"k": times.astype(datetimes), "n": [1, 2, 3]})
    if dates_in_ref:
        tbl, ref = ref, tbl
    columns = ["k", "n"] if composite else "k"

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns=columns, ref_table=ref, ref_column=columns)
        .interrogate()
    )

    assert v.validation_info[0].eval_error is None
    passed = v.get_sundered_data("pass")
    assert passed["n"].tolist() == [1]
    assert passed["k"].dtype == tbl["k"].dtype


@pytest.mark.parametrize("backend", ["polars", "pyarrow"])
@pytest.mark.parametrize("unit, ref_unit", [("us", "ns"), ("ns", "us"), ("ms", "us")])
def test_composite_key_time_units(backend, unit, ref_unit):
    """Polars and PyArrow can't join datetimes with different time units."""
    df = pl.DataFrame({"k": [datetime.datetime(2024, 1, day) for day in (1, 2)], "n": [1, 2]})
    tbl = df.with_columns(pl.col("k").cast(pl.Datetime(unit)))
    ref = df.with_columns(pl.col("k").cast(pl.Datetime(ref_unit)), n=1)

    v = (
        pb.Validate(data=_to_backend(tbl, backend))
        .col_vals_in_table(["k", "n"], ref_table=_to_backend(ref, backend), ref_column=["k", "n"])
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 1


@pytest.mark.parametrize("backend", ["polars", "pandas", "pyarrow"])
@pytest.mark.parametrize("unit, ref_unit", [("ns", "us"), ("us", "ns"), ("ns", "ms")])
def test_composite_key_time_units_are_exact(backend, unit, ref_unit):
    """A key isn't found in a reference table that only has it to within a time unit."""
    # (the first key of the table in nanoseconds is a nanosecond after the other table's)
    df = pl.DataFrame({"k": [datetime.datetime(2024, 1, 1)] * 2, "n": [1, 2]})
    off_by_one = df.with_columns(
        pl.col("k").cast(pl.Datetime("ns")) + pl.duration(nanoseconds=pl.Series([1, 0]))
    )
    tbl, ref = (
        off_by_one if u == "ns" else df.with_columns(pl.col("k").cast(pl.Datetime(u)))
        for u in (unit, ref_unit)
    )

    v = (
        pb.Validate(data=_to_backend(tbl, backend))
        .col_vals_in_table(["k", "n"], ref_table=_to_backend(ref, backend), ref_column=["k", "n"])
        .interrogate()
    )

    assert v.validation_info[0].eval_error is None
    assert v.n_passed(i=1, scalar=True) == 1


@pytest.mark.parametrize("backend", ["polars", "pyarrow"])
def test_composite_key_time_units_far_dates(backend):
    """A date that nanoseconds can't hold (after 2262) is still a key that can be looked for."""
    days = [datetime.datetime(3000, 1, 1), datetime.datetime(2024, 1, 1)]
    tbl = pl.DataFrame({"k": days, "n": [1, 2]}).with_columns(pl.col("k").cast(pl.Datetime("us")))
    ref = pl.DataFrame({"k": days[1:], "n": [2]}).with_columns(pl.col("k").cast(pl.Datetime("ns")))

    v = (
        pb.Validate(data=_to_backend(tbl, backend))
        .col_vals_in_table(["k", "n"], ref_table=_to_backend(ref, backend), ref_column=["k", "n"])
        .interrogate()
    )

    assert v.validation_info[0].eval_error is None
    assert v.n_passed(i=1, scalar=True) == 1  # (the 2024 key)


@pytest.mark.parametrize("backend", ["polars", "lazy", "pandas", "pyarrow", "duckdb"])
def test_composite_key_results_are_on_their_rows(backend):
    """The joins of PyArrow, which DuckDB tables are collected to, change the order of the rows."""
    tbl = pl.DataFrame({"a": [1, 2, 3, None], "b": ["x", "y", "z", "z"]})
    ref = pl.DataFrame({"a": [3], "b": ["z"]})

    v = (
        pb.Validate(data=_to_backend(tbl, backend))
        .col_vals_in_table(
            columns=["a", "b"], ref_table=_to_backend(ref, backend), ref_column=["a", "b"]
        )
        .interrogate()
    )

    assert v.n_passed(i=1, scalar=True) == 1
    extract = v.get_data_extracts(i=1, frame=True)
    assert nw.from_native(extract, eager_only=True)["_row_num_"].to_list() == [1, 2, 4]


def test_composite_key_pandas_non_default_index():
    from pointblank._interrogation import interrogate_in_table

    ref = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    tbl = pd.DataFrame({"a": [3, 1, 2, 1], "b": ["z", "x", "y", "q"]}, index=[10, 7, 99, 3])

    result = interrogate_in_table(tbl, ["a", "b"], ref, ["a", "b"], na_pass=False)

    assert result["pb_is_good_"].tolist() == [False, True, True, False]
    assert result.index.tolist() == [10, 7, 99, 3]


@pytest.mark.parametrize("backend", ["polars", "pandas", "duckdb"])
@pytest.mark.parametrize("composite", [False, True])
def test_incompatible_key_types_eval_error(backend, composite):
    ref = _to_backend(pl.DataFrame({"id": ["1", "2"], "k": ["x", "y"]}), backend)
    tbl = _to_backend(pl.DataFrame({"fk": [1, 2, 3], "k": ["x", "y", "z"]}), backend)

    columns, ref_column = (["fk", "k"], ["id", "k"]) if composite else ("fk", "id")

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns=columns, ref_table=ref, ref_column=ref_column)
        .interrogate()
    )

    assert v.validation_info[0].eval_error is True


# ── Mixed backends ────────────────────────────────────────────────────────────

_BACKEND_KINDS = ["polars", "pandas", "duckdb", "memtable"]


def _table_on(kind, df, name):
    import ibis

    if kind == "polars":
        return df
    if kind == "pandas":
        return df.to_pandas()
    if kind == "duckdb":
        return ibis.duckdb.connect().create_table(name, df)
    return ibis.memtable(df)


@pytest.mark.parametrize("ref_kind", _BACKEND_KINDS)
@pytest.mark.parametrize("tbl_kind", _BACKEND_KINDS)
def test_mixed_backends(tbl_kind, ref_kind):
    """Every pair of backends gives the same result (the null key fails)."""
    tbl = _table_on(tbl_kind, pl.DataFrame({"k": [1, 2, 3, None]}), "tbl")
    ref = _table_on(ref_kind, pl.DataFrame({"k": [1, 2]}), "ref")

    v = pb.Validate(data=tbl).col_vals_in_table(columns="k", ref_table=ref, ref_column="k")
    v = v.interrogate()

    assert v.n_passed(i=1, scalar=True) == 2
    assert v.n_failed(i=1, scalar=True) == 2


@pytest.mark.parametrize("na_pass, n_passed", [(False, 2), (True, 3)])
@pytest.mark.parametrize("ref_kind", _BACKEND_KINDS)
@pytest.mark.parametrize("tbl_kind", _BACKEND_KINDS)
def test_mixed_backends_null_in_ref(tbl_kind, ref_kind, na_pass, n_passed):
    """A null key isn't found in a reference column that has nulls too (it passes via `na_pass=`)."""
    tbl = _table_on(tbl_kind, pl.DataFrame({"k": [1, 2, 3, None]}), "tbl")
    ref = _table_on(ref_kind, pl.DataFrame({"k": [1, 2, None]}), "ref")

    v = pb.Validate(data=tbl).col_vals_in_table(
        columns="k", ref_table=ref, ref_column="k", na_pass=na_pass
    )
    v = v.interrogate()

    assert v.n_passed(i=1, scalar=True) == n_passed
    assert v.n_failed(i=1, scalar=True) == 4 - n_passed


@pytest.mark.parametrize("na_pass, n_passed", [(False, 2), (True, 3)])
@pytest.mark.parametrize("kind", _BACKEND_KINDS)
def test_null_string_key_with_null_in_ref(kind, na_pass, n_passed):
    tbl = _table_on(kind, pl.DataFrame({"k": ["a", "b", "c", None]}), "tbl")
    ref = _table_on(kind, pl.DataFrame({"k": ["a", "b", None]}), "ref")

    v = pb.Validate(data=tbl).col_vals_in_table(
        columns="k", ref_table=ref, ref_column="k", na_pass=na_pass
    )
    v = v.interrogate()

    assert v.n_passed(i=1, scalar=True) == n_passed
    assert v.n_failed(i=1, scalar=True) == 4 - n_passed


@pytest.mark.parametrize("na_pass, n_passed", [(False, 1), (True, 3)])
@pytest.mark.parametrize("kind", _BACKEND_KINDS)
def test_nan_key_is_missing(kind, na_pass, n_passed):
    """`NaN` is a missing key on every backend, as in the comparison methods (pandas stores nulls
    as `NaN`), so it isn't found even in a reference column that has a `NaN`."""
    tbl = _table_on(kind, pl.DataFrame({"k": [1.0, 2.0, float("nan"), None]}), "tbl")
    ref = _table_on(kind, pl.DataFrame({"k": [1.0, float("nan")]}), "ref")

    v = pb.Validate(data=tbl).col_vals_in_table(
        columns="k", ref_table=ref, ref_column="k", na_pass=na_pass
    )
    v = v.interrogate()

    assert v.n_passed(i=1, scalar=True) == n_passed
    assert v.n_failed(i=1, scalar=True) == 4 - n_passed


@pytest.mark.parametrize("na_pass, n_passed", [(False, 1), (True, 3)])
@pytest.mark.parametrize("kind", _BACKEND_KINDS)
def test_composite_key_nan_is_missing(kind, na_pass, n_passed):
    """A composite key with a `NaN` or null part isn't found; an all-missing key passes with
    `na_pass=True`."""
    nan = float("nan")
    df = pl.DataFrame({"a": [1.0, nan, nan, None, 5.0], "b": [1.0, nan, 2.0, None, None]})
    tbl = _table_on(kind, df, "tbl")
    ref = _table_on(kind, df, "ref")

    v = pb.Validate(data=tbl).col_vals_in_table(
        columns=["a", "b"], ref_table=ref, ref_column=["a", "b"], na_pass=na_pass
    )
    v = v.interrogate()

    assert v.n_passed(i=1, scalar=True) == n_passed
    assert v.n_failed(i=1, scalar=True) == 5 - n_passed


def test_failed_ref_conversion_is_eval_error():
    """A reference table that can't be materialized is an evaluation error, not a crash."""
    from unittest.mock import patch

    import ibis

    ref = ibis.memtable(pl.DataFrame({"k": [1]}))

    with patch.object(
        type(ref), "to_polars", side_effect=RuntimeError("connection lost"), autospec=True
    ):
        v = (
            pb.Validate(data=pl.DataFrame({"k": [1, 2]}))
            .col_vals_in_table(columns="k", ref_table=ref, ref_column="k")
            .col_vals_not_null(columns="k")
            .interrogate()
        )

    step = v.validation_info[0]
    assert step.eval_error is True
    assert "connection lost" in step.notes["eval_error"]["text"]
    assert v.n_passed(i=2, scalar=True) == 2


# ── Reference tables given as paths or connection strings ─────────────────────


@pytest.fixture
def ref_files(tmp_path):
    """The reference table `x = [1, 2]` as a CSV file, a Parquet file, and a DuckDB table."""
    import duckdb

    ref = pl.DataFrame({"x": [1, 2]})
    ref.write_csv(tmp_path / "ref.csv")
    ref.write_parquet(tmp_path / "ref.parquet")
    con = duckdb.connect(str(tmp_path / "ref.ddb"))
    con.execute("CREATE TABLE refs AS SELECT * FROM (VALUES (1), (2)) AS t(x)")
    con.close()
    return tmp_path


@pytest.mark.parametrize(
    "make_ref",
    [
        lambda d: str(d / "ref.csv"),
        lambda d: d / "ref.parquet",  # a pathlib.Path
        lambda d: f"duckdb:///{d / 'ref.ddb'}::refs",
        lambda d: lambda: str(d / "ref.csv"),  # a function returning a path
    ],
    ids=["csv", "parquet_path", "duckdb_connection", "callable"],
)
def test_ref_table_path_or_connection_string(ref_files, make_ref):
    v = (
        pb.Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
        .col_vals_in_table(columns="a", ref_table=make_ref(ref_files), ref_column="x")
        .interrogate()
    )

    assert v.validation_info[0].eval_error is not True
    assert v.n_passed(i=1, scalar=True) == 2
    assert v.n_failed(i=1, scalar=True) == 1


@pytest.mark.parametrize(
    "ref_table, note",
    [
        ("does_not_exist.csv", "couldn't be loaded"),
        (42, "must be a table, a file path, or a database connection string"),
        (lambda: 1 / 0, "The function for the reference table couldn't be called (ZeroDivision"),
    ],
    ids=["missing_file", "not_a_table", "raising_function"],
)
def test_ref_table_that_cannot_be_loaded_is_eval_error(ref_table, note):
    """Before, these crashed `interrogate()` (with a TypeError, or the function's error)."""
    v = (
        pb.Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
        .col_vals_in_table(columns="a", ref_table=ref_table, ref_column="x")
        .col_vals_not_null(columns="a")
        .interrogate()
    )

    step = v.validation_info[0]
    assert step.eval_error is True
    assert note in step.notes["eval_error"]["text"]
    assert v.n_passed(i=2, scalar=True) == 3


# ── Reports ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "columns, ref_column, badge, assertion",
    [
        ("k", "kk", "in:&nbsp;kk<", "k &isin; ref_table.kk<"),
        (["k", "j"], ["kk", "jj"], "in:&nbsp;kk,&nbsp;jj<", "(k, j) &isin; ref_table.(kk, jj)<"),
    ],
)
def test_reports_show_reference_columns(columns, ref_column, badge, assertion):
    """The VALUES cell and the step report's assertion name the reference table's columns."""
    tbl = pl.DataFrame({"k": ["x", "y", "z"], "j": [1, 2, 3]})
    ref = pl.DataFrame({"kk": ["x", "y"], "jj": [1, 2]})

    v = (
        pb.Validate(data=tbl)
        .col_vals_in_table(columns=columns, ref_table=ref, ref_column=ref_column)
        .interrogate()
    )

    report = v.get_tabular_report().as_raw_html()
    assert "EXTERNAL TABLE" + "<br/>" in report
    assert badge in report
    assert assertion in v.get_step_report(i=1).as_raw_html()
