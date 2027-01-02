import os
import pathlib
import sys

import pytest
from unittest.mock import patch

import narwhals as nw
from pointblank.schema import Schema, _check_schema_match
from pointblank.validate import Validate, load_dataset
from pointblank.field import float_field, string_field

import pandas as pd
import polars as pl
import pyarrow as pa
import ibis

# pandas 3 reads datetimes at microsecond resolution and gives strings its `str` dtype
PD3 = int(pd.__version__.split(".")[0]) >= 3
PD_STR = "str" if PD3 else "object"
PD_UNIT = "us" if PD3 else "ns"


TBL_LIST = [
    "tbl_pd",
    "tbl_pl",
    "tbl_parquet",
    "tbl_duckdb",
    "tbl_sqlite",
]


@pytest.fixture
def tbl_pd():
    return pd.DataFrame({"x": [1, 2, 3, 4], "y": [4, 5, 6, 7], "z": [8, 8, 8, 8]})


@pytest.fixture
def tbl_pl():
    return pl.DataFrame({"x": [1, 2, 3, 4], "y": [4, 5, 6, 7], "z": [8, 8, 8, 8]})


@pytest.fixture
def tbl_parquet():
    file_path = pathlib.Path.cwd() / "tests" / "tbl_files" / "tbl_xyz.parquet"
    return ibis.read_parquet(file_path)


@pytest.fixture
def tbl_duckdb():
    file_path = pathlib.Path.cwd() / "tests" / "tbl_files" / "tbl_xyz.ddb"
    return ibis.connect(f"duckdb://{file_path}").table("tbl_xyz")


@pytest.fixture
def tbl_sqlite():
    file_path = pathlib.Path.cwd() / "tests" / "tbl_files" / "tbl_xyz.sqlite"
    return ibis.sqlite.connect(file_path).table("tbl_xyz")


def test_schema_str(capfd):
    schema = Schema(columns=[("a", "int"), ("b", "str")])
    print(schema)
    captured = capfd.readouterr()
    expected_output = "Pointblank Schema\n  a: int\n  b: str\n"
    assert captured.out == expected_output


def test_schema_str_no_data_type(capfd):
    schema = Schema(columns=[("a",), ("b", "str")])
    print(schema)
    captured = capfd.readouterr()
    expected_output = "Pointblank Schema\n  a: <ANY>\n  b: str\n"
    assert captured.out == expected_output


def test_schema_repr():
    schema = Schema(columns=[("a", "int"), ("b", "str")])
    expected_repr = "Schema(columns=[('a', 'int'), ('b', 'str')])"
    assert repr(schema) == expected_repr


def test_equivalent_inputs():
    schema_1 = Schema(columns=[("a", "int"), ("b", "str")])
    schema_2 = Schema(columns={"a": "int", "b": "str"})
    schema_3 = Schema(a="int", b="str")

    assert schema_1.columns == schema_2.columns
    assert schema_2.columns == schema_3.columns


def test_schema_only_columns_equivalent_inputs():
    schema_1 = Schema(columns=["a", "b"])
    schema_2 = Schema(columns=[("a",), ("b",)])

    assert schema_1.columns == schema_2.columns


def test_schema_single_column_equivalent_inputs():
    schema_1 = Schema(columns=["a"])
    schema_2 = Schema(columns="a")
    schema_3 = Schema(columns=[("a",)])

    assert schema_1.columns == schema_2.columns
    assert schema_2.columns == schema_3.columns


def test_schema_from_pd_table():
    schema = Schema(tbl=load_dataset(dataset="small_table", tbl_type="pandas"))
    assert schema.columns == [
        ("date_time", f"datetime64[{PD_UNIT}]"),
        ("date", f"datetime64[{PD_UNIT}]"),
        ("a", "int64"),
        ("b", PD_STR),
        ("c", "float64"),
        ("d", "float64"),
        ("e", "bool"),
        ("f", PD_STR),
    ]

    assert isinstance(schema.tbl, pd.DataFrame)


def test_schema_from_pl_table():
    schema = Schema(tbl=load_dataset(dataset="small_table", tbl_type="polars"))
    assert schema.columns == [
        ("date_time", "Datetime(time_unit='us', time_zone=None)"),
        ("date", "Date"),
        ("a", "Int64"),
        ("b", "String"),
        ("c", "Int64"),
        ("d", "Float64"),
        ("e", "Boolean"),
        ("f", "String"),
    ]

    assert str(type(schema.tbl)) == "<class 'polars.dataframe.frame.DataFrame'>"


def test_schema_from_parquet_table(tbl_parquet):
    schema = Schema(tbl=tbl_parquet)

    assert schema.columns == [
        ("x", "int64"),
        ("y", "int64"),
        ("z", "int64"),
    ]

    assert str(type(schema.tbl)) == "<class 'ibis.expr.types.relations.Table'>"


def test_schema_from_duckdb_table():
    schema = Schema(tbl=load_dataset(dataset="small_table", tbl_type="duckdb"))

    target_types: dict[str, tuple[str | tuple[str, ...], ...]] = {
        "date_time": ("timestamp(6)", "timestamp"),
        "date": "date",
        "a": "int64",
        "b": "string",
        "c": "int64",
        "d": "float64",
        "e": "boolean",
        "f": "string",
    }

    for target, real in zip(target_types, schema.columns):
        # check if the column name is in the target_types dict
        if target in target_types:
            # check if the real type is in the expected types
            if isinstance(target_types[target], tuple):
                assert real[1] in target_types[target]
            else:
                assert real[1] == target_types[target]
        else:
            raise AssertionError

    assert str(type(schema.tbl)) == "<class 'ibis.expr.types.relations.Table'>"


def test_schema_from_sqlite_table(tbl_sqlite):
    schema = Schema(tbl=tbl_sqlite)

    assert schema.columns == [
        ("x", "int64"),
        ("y", "int64"),
        ("z", "int64"),
    ]

    assert str(type(schema.tbl)) == "<class 'ibis.expr.types.relations.Table'>"


def test_get_tbl_type_small_table():
    schema_pd = Schema(tbl=load_dataset(dataset="small_table", tbl_type="pandas"))
    schema_pl = Schema(tbl=load_dataset(dataset="small_table", tbl_type="polars"))
    schema_duckdb = Schema(tbl=load_dataset(dataset="small_table", tbl_type="duckdb"))

    assert schema_pd.get_tbl_type() == "pandas"
    assert schema_pl.get_tbl_type() == "polars"
    assert schema_duckdb.get_tbl_type() == "duckdb"


def test_get_column_list_small_table():
    schema_pd = Schema(tbl=load_dataset(dataset="small_table", tbl_type="pandas"))
    schema_pl = Schema(tbl=load_dataset(dataset="small_table", tbl_type="polars"))
    schema_duckdb = Schema(tbl=load_dataset(dataset="small_table", tbl_type="duckdb"))

    schemas = [schema_pd, schema_pl, schema_duckdb]

    for schema in schemas:
        assert schema.get_column_list() == [
            "date_time",
            "date",
            "a",
            "b",
            "c",
            "d",
            "e",
            "f",
        ]


def test_get_dtype_list_small_table_pd():
    schema = Schema(tbl=load_dataset(dataset="small_table", tbl_type="pandas"))

    assert schema.get_dtype_list() == [
        f"datetime64[{PD_UNIT}]",
        f"datetime64[{PD_UNIT}]",
        "int64",
        PD_STR,
        "float64",
        "float64",
        "bool",
        PD_STR,
    ]


def test_get_dtype_list_small_table_pl():
    schema = Schema(tbl=load_dataset(dataset="small_table", tbl_type="polars"))

    assert schema.get_dtype_list() == [
        "Datetime(time_unit='us', time_zone=None)",
        "Date",
        "Int64",
        "String",
        "Int64",
        "Float64",
        "Boolean",
        "String",
    ]


def test_get_dtype_list_small_table_duckdb():
    schema = Schema(tbl=load_dataset(dataset="small_table", tbl_type="duckdb"))

    target_types: tuple[str | tuple[str, ...], ...] = (
        ("timestamp(6)", "timestamp"),
        "date",
        "int64",
        "string",
        "int64",
        "float64",
        "boolean",
        "string",
    )

    for target, real in zip(target_types, schema.get_dtype_list()):
        if isinstance(target, tuple):
            assert real in target
        else:
            assert real == target


def test_get_dtype_list_game_revenue_pd():
    schema = Schema(tbl=load_dataset(dataset="game_revenue", tbl_type="pandas"))

    assert schema.get_dtype_list() == [
        PD_STR,
        PD_STR,
        f"datetime64[{PD_UNIT}, UTC]",
        f"datetime64[{PD_UNIT}, UTC]",
        PD_STR,
        PD_STR,
        "float64",
        "float64",
        f"datetime64[{PD_UNIT}]",
        PD_STR,
        PD_STR,
    ]


def test_get_dtype_list_game_revenue_pl():
    schema = Schema(tbl=load_dataset(dataset="game_revenue", tbl_type="polars"))

    assert schema.get_dtype_list() == [
        "String",
        "String",
        "Datetime(time_unit='us', time_zone='UTC')",
        "Datetime(time_unit='us', time_zone='UTC')",
        "String",
        "String",
        "Float64",
        "Float64",
        "Date",
        "String",
        "String",
    ]


def test_get_dtype_list_game_revenue_duckdb():
    schema = Schema(tbl=load_dataset(dataset="game_revenue", tbl_type="duckdb"))

    assert schema.get_dtype_list() == [
        "string",
        "string",
        "timestamp('UTC', 6)",
        "timestamp('UTC', 6)",
        "string",
        "string",
        "float64",
        "float64",
        "date",
        "string",
        "string",
    ]


def test_schema_coercion_pd_to_pl():
    schema_pd = Schema(tbl=load_dataset(dataset="small_table", tbl_type="pandas"))
    schema_pl = schema_pd.get_schema_coerced(to="polars")

    assert schema_pd.columns == [
        ("date_time", f"datetime64[{PD_UNIT}]"),
        ("date", f"datetime64[{PD_UNIT}]"),
        ("a", "int64"),
        ("b", PD_STR),
        ("c", "float64"),
        ("d", "float64"),
        ("e", "bool"),
        ("f", PD_STR),
    ]

    assert schema_pl.columns == [
        ("date_time", f"Datetime(time_unit='{PD_UNIT}', time_zone=None)"),
        ("date", f"Datetime(time_unit='{PD_UNIT}', time_zone=None)"),
        ("a", "Int64"),
        ("b", "String"),
        ("c", "Float64"),
        ("d", "Float64"),
        ("e", "Boolean"),
        ("f", "String"),
    ]

    assert str(type(schema_pl.tbl)) == "<class 'polars.dataframe.frame.DataFrame'>"


def test_schema_coercion_pl_to_pd():
    schema_pl = Schema(tbl=load_dataset(dataset="small_table", tbl_type="polars"))
    schema_pd = schema_pl.get_schema_coerced(to="pandas")

    assert schema_pl.columns == [
        ("date_time", "Datetime(time_unit='us', time_zone=None)"),
        ("date", "Date"),
        ("a", "Int64"),
        ("b", "String"),
        ("c", "Int64"),
        ("d", "Float64"),
        ("e", "Boolean"),
        ("f", "String"),
    ]

    assert schema_pd.columns == [
        ("date_time", "datetime64[us]"),
        ("date", "datetime64[ms]"),
        ("a", "int64"),
        ("b", PD_STR),
        ("c", "float64"),
        ("d", "float64"),
        ("e", "bool"),
        ("f", PD_STR),
    ]

    assert isinstance(schema_pd.tbl, pd.DataFrame)


def test_schema_coercion_raises_no_tbl():
    schema = Schema(columns=[("a", "int"), ("b", "str")])

    with pytest.raises(ValueError):
        schema.get_schema_coerced(to="polars")

    with pytest.raises(ValueError):
        schema.get_schema_coerced(to="pandas")


def test_schema_coercion_raises_no_lib():
    schema_pd = Schema(tbl=load_dataset(dataset="small_table", tbl_type="pandas"))
    schema_pl = Schema(tbl=load_dataset(dataset="small_table", tbl_type="polars"))

    # Mock the absence of the polars library
    with patch.dict(sys.modules, {"polars": None}):
        with pytest.raises(ImportError):
            schema_pd.get_schema_coerced(to="polars")

    # Mock the absence of the pandas library
    with patch.dict(sys.modules, {"pandas": None}):
        with pytest.raises(ImportError):
            schema_pl.get_schema_coerced(to="pandas")

    # Mock the absence of the pyarrow library
    with patch.dict(sys.modules, {"pyarrow": None}):
        with pytest.raises(ImportError):
            schema_pl.get_schema_coerced(to="pandas")


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_schema_input_errors(request, tbl_fixture):
    tbl = request.getfixturevalue(tbl_fixture)

    with pytest.raises(ValueError):
        Schema()

    with pytest.raises(ValueError):
        Schema(tbl=tbl, columns=[("a", "int")])

    with pytest.raises(ValueError):
        Schema(columns=1)

    with pytest.raises(ValueError):
        Schema(tbl=tbl, a="int")

    with pytest.raises(ValueError):
        Schema(columns=("a", "int", "extra"))

    with pytest.raises(ValueError):
        Schema(columns=[("a", "int"), ["b", "str"]])

    with pytest.raises(ValueError):
        Schema(columns=("a", "int"))

    with pytest.raises(ValueError):
        Schema(columns=(1, "int"))


def test_schema_from_narwhals_lazy_frame():
    """Test schema extraction from a Narwhals lazy frame."""
    # Create a polars lazy frame and convert to narwhals
    tbl_pl_lazy = pl.LazyFrame({"x": [1, 2, 3, 4], "y": [4, 5, 6, 7], "z": [8, 8, 8, 8]})
    tbl_nw_lazy = nw.from_native(tbl_pl_lazy)

    # Create schema from narwhals lazy frame
    schema = Schema(tbl=tbl_nw_lazy)

    assert schema.columns is not None
    assert len(schema.columns) == 3
    assert schema.columns[0][0] == "x"
    assert schema.columns[1][0] == "y"
    assert schema.columns[2][0] == "z"


def test_schema_from_narwhals_eager_frame():
    """Test schema extraction from a Narwhals eager/non-lazy frame."""
    tbl_pl = pl.DataFrame({"x": [1, 2, 3, 4], "y": [4, 5, 6, 7], "z": [8, 8, 8, 8]})
    tbl_nw = nw.from_native(tbl_pl)

    # Create schema from narwhals eager frame
    schema = Schema(tbl=tbl_nw)

    assert schema.columns is not None
    assert len(schema.columns) == 3
    assert schema.columns[0][0] == "x"
    assert schema.columns[1][0] == "y"
    assert schema.columns[2][0] == "z"


def test_schema_from_polars_lazy_frame():
    """Test schema extraction from a Polars LazyFrame directly."""
    tbl_pl_lazy = pl.LazyFrame({"x": [1, 2, 3, 4], "y": [4, 5, 6, 7], "z": [8, 8, 8, 8]})

    # Create schema from polars lazy frame
    schema = Schema(tbl=tbl_pl_lazy)

    assert schema.columns is not None
    assert len(schema.columns) == 3
    assert schema.columns[0][0] == "x"
    assert schema.columns[1][0] == "y"
    assert schema.columns[2][0] == "z"


def test_check_schema_match_basic():
    """Test the _check_schema_match() function with basic validation."""
    # Create a simple DataFrame
    tbl = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})

    # Create a matching schema - use actual pandas dtypes or partial match
    schema = Schema(columns=[("x", "int"), ("y", "int")])

    # Should pass with partial dtype matching (full_match_dtypes=False)
    assert _check_schema_match(data_tbl=tbl, schema=schema, full_match_dtypes=False) is True

    # Create a non-matching schema (wrong column name)
    schema_wrong = Schema(columns=[("x", "int"), ("z", "int")])
    assert _check_schema_match(data_tbl=tbl, schema=schema_wrong, full_match_dtypes=False) is False

    # Create a schema with wrong dtype
    schema_wrong_dtype = Schema(columns=[("x", "str"), ("y", "int")])
    assert (
        _check_schema_match(data_tbl=tbl, schema=schema_wrong_dtype, full_match_dtypes=False)
        is False
    )


def test_check_schema_match_complete_option():
    """Test the _check_schema_match() function with complete= parameter."""
    tbl = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6], "z": [7, 8, 9]})

    # Partial schema (only 2 of 3 columns)
    schema_partial = Schema(columns=[("x", "int"), ("y", "int")])

    # Should fail when complete=True
    assert (
        _check_schema_match(
            data_tbl=tbl, schema=schema_partial, complete=True, full_match_dtypes=False
        )
        is False
    )

    # Should pass when complete=False
    assert (
        _check_schema_match(
            data_tbl=tbl, schema=schema_partial, complete=False, full_match_dtypes=False
        )
        is True
    )


def test_check_schema_match_in_order_option():
    """Test the _check_schema_match() function with in_order= parameter."""
    tbl = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})

    # Schema with columns in different order
    schema_wrong_order = Schema(columns=[("y", "int"), ("x", "int")])

    # Should fail when in_order=True
    assert (
        _check_schema_match(
            data_tbl=tbl, schema=schema_wrong_order, in_order=True, full_match_dtypes=False
        )
        is False
    )

    # Should pass when in_order=False
    assert (
        _check_schema_match(
            data_tbl=tbl, schema=schema_wrong_order, in_order=False, full_match_dtypes=False
        )
        is True
    )


def test_get_column_list_none_columns():
    schema = Schema(columns=["a", "b"])
    schema.columns = None
    assert schema.get_column_list() == []


def test_get_dtype_list_none_columns():
    schema = Schema(columns=["a", "b"])
    schema.columns = None
    assert schema.get_dtype_list() == []


def test_schema_str_empty():
    schema = Schema(tbl=pl.DataFrame({"x": [1]}))
    schema.columns = None
    assert str(schema) == "Pointblank Schema (empty)"


def test_schema_repr():
    schema = Schema(columns=["a", "b"])
    r = repr(schema)
    assert "Schema" in r
    assert "columns" in r


def test_get_schema_coerced_unsupported_type():
    df = pl.DataFrame({"a": [1, 2, 3]})
    schema = Schema(tbl=df)
    with pytest.raises(ValueError, match="Cannot coerce schema"):
        schema.get_schema_coerced(to="dask")


@pytest.mark.parametrize(
    "schema",
    [
        Schema(a=pl.Float64, b=pl.String),
        Schema(a=pl.Float64(), b=pl.String()),
        Schema(a=[pl.Int64, pl.Float64], b="String"),
        Schema(columns=[("a", (pl.Int64, "Float64")), ("b", pl.String)]),
        Schema(a=float_field(), b=string_field()),
    ],
)
def test_col_schema_match_with_dtype_objects(schema):
    # Dtypes given as library dtype objects or `Field`s are compared by their string form
    tbl = pl.DataFrame({"a": [1.0], "b": ["x"]})
    assert Validate(tbl).col_schema_match(schema).interrogate().all_passed()


def test_col_schema_match_step_report_shows_field_dtypes():
    # The supplied schema below the step report gives a `Field`'s dtype, not all of its options
    tbl = pl.DataFrame({"a": [1.0], "b": ["x"], "c": [1]})
    schema = Schema(
        a=float_field(min_val=0, precision=2), b=string_field(preset="email"), c="Int64"
    )
    report = Validate(tbl).col_schema_match(schema).interrogate().get_step_report(i=1)
    html_text = report.as_raw_html()
    assert "[('a', 'Float64'), ('b', 'String'), ('c', 'Int64')]" in html_text
    assert "FloatField" not in html_text
    assert "preset" not in html_text


def test_col_schema_match_with_dtype_object_mismatch():
    tbl = pl.DataFrame({"a": [1.0], "b": ["x"]})
    schema = Schema(a=pl.Int64, b=pl.String)
    assert not Validate(tbl).col_schema_match(schema).interrogate().all_passed()


# The dtypes that Ibis gives this table on every backend
IBIS_TBL = pl.DataFrame(
    {
        "name": ["a", "b"],
        "tags": [["x"], ["y", "z"]],
        "n": [1, 2],
        "x": [1.5, 2.5],
        "flag": [True, False],
    }
)
IBIS_DTYPES = [
    ("name", "string"),
    ("tags", "array<string>"),
    ("n", "int64"),
    ("x", "float64"),
    ("flag", "boolean"),
]


def _spark_tbl(tbl: pl.DataFrame):
    if os.environ.get("SKIP_PYSPARK_TESTS", "").lower() in ("true", "1", "yes"):
        pytest.skip("PySpark tests disabled via SKIP_PYSPARK_TESTS environment variable")
    pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession

    try:
        spark = (
            SparkSession.builder.appName("PointblankSchemaTests")
            .master("local[1]")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "2")
            .getOrCreate()
        )
    except Exception:  # pragma: no cover
        pytest.skip("PySpark can't start")
    return spark.createDataFrame(
        tbl.rows(), schema="name string, tags array<string>, n long, x double, flag boolean"
    )


@pytest.mark.parametrize("backend", ["duckdb", "memtable", "polars"])
def test_schema_from_ibis_table_uses_ibis_dtypes(backend):
    # Ibis's Polars backend used to take the branch for Polars DataFrames and fail
    if backend == "memtable":
        tbl = ibis.memtable(IBIS_TBL)
    else:
        tbl = getattr(ibis, backend).connect().create_table("tbl", IBIS_TBL)

    assert Schema(tbl=tbl).columns == IBIS_DTYPES
    assert Validate(tbl).col_schema_match(Schema(columns=IBIS_DTYPES)).interrogate().all_passed()


def test_schema_from_ibis_pyspark_table_uses_ibis_dtypes():
    # An Ibis table on PySpark used to get the Narwhals dtypes of a PySpark DataFrame (`String`,
    # `List(String)`), so a schema from an Ibis table on another backend didn't match it
    spark_df = _spark_tbl(IBIS_TBL)
    spark_df.createOrReplaceTempView("ibis_schema_tbl")
    session = spark_df.sparkSession

    # Connecting Ibis sets the time zone of the session (shared by the other PySpark tests of
    # this worker) to UTC, so it's set back afterward
    time_zone = session.conf.get("spark.sql.session.timeZone")
    try:
        tbl = ibis.pyspark.connect(session).table("ibis_schema_tbl")

        assert Schema(tbl=tbl).columns == IBIS_DTYPES
        duckdb_schema = Schema(tbl=ibis.duckdb.connect().create_table("tbl", IBIS_TBL))
        assert Validate(tbl).col_schema_match(duckdb_schema).interrogate().all_passed()
    finally:
        session.conf.set("spark.sql.session.timeZone", time_zone)

    # A PySpark DataFrame keeps its Narwhals dtypes
    assert Schema(tbl=spark_df).columns[:2] == [("name", "String"), ("tags", "List(String)")]


def test_schema_from_pyarrow_table():
    """Test schema extraction from a PyArrow table (#619)."""
    tbl_pa = pa.table({"x": [1, 2, 3, 4], "y": [4.5, 5.5, 6.5, 7.5], "z": ["a", "b", "c", "d"]})

    schema = Schema(tbl=tbl_pa)

    assert schema.columns == [
        ("x", "Int64"),
        ("y", "Float64"),
        ("z", "String"),
    ]

    assert isinstance(schema.tbl, pa.Table)


def test_col_schema_match_pyarrow_table():
    """Test col_schema_match() on a PyArrow table (#619)."""
    tbl_pa = pa.table({"x": [1, 2, 3, 4], "y": [4.5, 5.5, 6.5, 7.5], "z": ["a", "b", "c", "d"]})

    # matching schema passes
    result = (
        Validate(tbl_pa)
        .col_schema_match(Schema(columns=[("x", "Int64"), ("y", "Float64"), ("z", "String")]))
        .interrogate()
    )
    assert result.all_passed()

    # a wrong dtype fails the step
    result_mismatch = (
        Validate(tbl_pa)
        .col_schema_match(Schema(columns=[("x", "Float64"), ("y", "Float64"), ("z", "String")]))
        .interrogate()
    )
    assert not result_mismatch.all_passed()

    # a partial match with complete=False passes
    result_partial = (
        Validate(tbl_pa)
        .col_schema_match(Schema(columns=[("x", "Int64")]), complete=False)
        .interrogate()
    )
    assert result_partial.all_passed()


def test_col_schema_match_pyarrow_table_with_nulls():
    # The example from #619: an integer column with a null keeps its dtype
    tbl_pa = pa.table({"a": [1, 2, None], "b": ["x", "y", "z"]})
    schema = Schema(columns=[("a", "Int64"), ("b", "String")])

    assert Schema(tbl=tbl_pa).columns == [("a", "Int64"), ("b", "String")]
    assert Validate(tbl_pa).col_schema_match(schema).interrogate().all_passed()

    # PyArrow's own dtype names only differ in case
    native = Schema(columns=[("a", "int64"), ("b", "string")])
    assert not Validate(tbl_pa).col_schema_match(native).interrogate().all_passed()
    assert (
        Validate(tbl_pa)
        .col_schema_match(native, case_sensitive_dtypes=False)
        .interrogate()
        .all_passed()
    )


def test_pyarrow_dtype_names_consistent_with_schema_from_tbl():
    """Schema(tbl=...) on PyArrow should give Narwhals dtype names, consistent with
    Schema.from_table()/schema_from_tbl() on other eager backends (#619)."""
    tbl_pa = pa.table({"x": [1, 2, 3, 4], "z": ["a", "b", "c", "d"]})
    tbl_pl = pl.DataFrame({"x": [1, 2, 3, 4], "z": ["a", "b", "c", "d"]})

    assert Schema(tbl=tbl_pa).columns == Schema(tbl=tbl_pl).columns

    # a schema collected from a PyArrow table validates an equivalent polars table
    schema_pa = Schema(tbl=tbl_pa)
    assert Validate(tbl_pl).col_schema_match(schema_pa).interrogate().all_passed()


def test_schema_from_duckdb_relation():
    """Test schema extraction from a raw DuckDB relation (#753)."""
    duckdb = pytest.importorskip("duckdb")
    rel = duckdb.sql("SELECT * FROM (VALUES (1, 'x'), (2, 'y')) AS v(a, b)")

    schema = Schema(tbl=rel)

    assert schema.columns == [("a", "Int32"), ("b", "String")]
    assert isinstance(schema.tbl, duckdb.DuckDBPyRelation)


@pytest.mark.parametrize("ibis_present", [True, False])
def test_col_schema_match_duckdb_relation(ibis_present):
    """Test col_schema_match() and value checks on a raw DuckDB relation (#753)."""
    duckdb = pytest.importorskip("duckdb")
    rel = duckdb.sql("SELECT * FROM (VALUES (1, 'x'), (2, 'y')) AS v(a, b)")
    matching = Schema(columns=[("a", "Int32"), ("b", "String")], complete=True)
    mismatch = Schema(columns=[("a", "Float64"), ("b", "String")], complete=True)

    with patch("pointblank._utils._is_lib_present", return_value=ibis_present):
        assert Validate(data=rel).col_schema_match(schema=matching).interrogate().all_passed()
        assert not Validate(data=rel).col_schema_match(schema=mismatch).interrogate().all_passed()
        val_check = Validate(data=rel).col_vals_gt(columns="a", value=0).interrogate()
        assert val_check.n_passed(i=1, scalar=True) == 2
        assert val_check.n_failed(i=1, scalar=True) == 0


@pytest.mark.parametrize("path_type", [str, pathlib.Path])
@pytest.mark.parametrize("extension", ["csv", "parquet"])
def test_schema_from_file_path(tmp_path, tbl_pl, extension, path_type):
    file_path = tmp_path / f"tbl.{extension}"
    getattr(tbl_pl, f"write_{extension}")(file_path)

    schema = Schema(tbl=path_type(file_path))

    assert schema.columns == Schema(tbl=tbl_pl).columns
    assert schema.tbl_type == "polars"

    validation = Validate(data=path_type(file_path)).col_schema_match(schema=schema).interrogate()
    assert validation.all_passed()


def test_schema_from_file_path_mismatch(tmp_path, tbl_pl):
    file_path = tmp_path / "tbl.parquet"
    tbl_pl.write_parquet(file_path)

    validation = (
        Validate(data=tbl_pl.rename({"z": "w"}))
        .col_schema_match(schema=Schema(tbl=file_path))
        .interrogate()
    )
    assert not validation.all_passed()


def test_schema_from_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        Schema(tbl=tmp_path / "missing.parquet")


def test_schema_from_unsupported_string():
    with pytest.raises(ValueError, match="`tbl=` is the string 'table.jsonl'"):
        Schema(tbl="table.jsonl")


@pytest.mark.parametrize("infer_constraints", [True, False])
def test_schema_from_table_with_a_file_path(tmp_path, tbl_pl, infer_constraints):
    file_path = tmp_path / "tbl.parquet"
    tbl_pl.write_parquet(file_path)

    schema = Schema.from_table(file_path, infer_constraints=infer_constraints)
    expected = Schema.from_table(tbl_pl, infer_constraints=infer_constraints)

    assert [name for name, _ in schema.columns] == [name for name, _ in expected.columns]
    if not infer_constraints:
        assert schema.columns == expected.columns


def test_schema_from_table_with_an_unsupported_string():
    with pytest.raises(ValueError, match="`tbl=` is the string 'table.jsonl'"):
        Schema.from_table("table.jsonl")
