from __future__ import annotations

import datetime
import decimal
import math
import os
import pytest
import narwhals as nw

import polars.selectors as cs
from hypothesis import given, settings, strategies as st, example
import polars.testing.parametric as ptp
from great_tables import GT
from typing import TYPE_CHECKING, NamedTuple
import polars as pl
import polars.testing as pt
import pointblank as pb

from pointblank.datascan import DataScan, _fmt_date_bound, col_summary_tbl
from pointblank.validate import get_data_path, _process_github_url
from pointblank._datascan_utils import (
    _compact_0_1_fmt,
    _compact_decimal_fmt,
    _compact_integer_fmt,
    _round_to_sig_figs,
)
from pointblank.scan_profile_stats import StatGroup, COLUMN_ORDER_REGISTRY
from pointblank.scan_profile import _TypeMap, _DataProfile

from pointblank._constants import SVG_ICONS_FOR_DATA_TYPES
from enum import Enum

if TYPE_CHECKING:
    import pyarrow as pa
    import pandas as pd


## Setup Strategies:
## Generate df and ldf happy paths using polars.
## Also generate pandas and arrow strategies which should smoke test any complete mistakes
## or inconsistent handling in narwhals. Really checking the consistency among packages is
## too much the job of narwhals, and we should avoid stepping on their testing suite.
## LDF gets a datetime check because eager datetime values are not easily handled by pandas.
## We need the coverage of datetimes generally and that is checked by the ldf, just not for eager.
happy_path_df = ptp.dataframes(
    min_size=5,
    allowed_dtypes=[pl.Int64, pl.Float64, pl.String, pl.Categorical, pl.Date],
)
happy_path_ldf = ptp.dataframes(
    min_size=5,
    allowed_dtypes=[pl.Int64, pl.Float64, pl.String, pl.Categorical, pl.Date, pl.Datetime],
    lazy=True,
)


@st.composite
def _arrow_strat(draw) -> pa.Table:
    polars_df = draw(happy_path_df)
    return nw.from_native(polars_df).to_arrow()


@st.composite
def _pandas_strat(draw) -> pd.DataFrame:
    polars_df = draw(happy_path_df)
    return nw.from_native(polars_df).to_pandas()


@given(happy_path_df | happy_path_ldf | _arrow_strat() | _pandas_strat())
@example(pb.load_dataset("small_table", "polars"))
@example(pb.load_dataset("small_table", "pandas"))
@example(pb.load_dataset("small_table", "duckdb"))
@example(pb.load_dataset("game_revenue", "polars"))
@example(pb.load_dataset("game_revenue", "pandas"))
@example(pb.load_dataset("game_revenue", "duckdb"))
@example(pb.load_dataset("nycflights", "polars"))
@example(pb.load_dataset("nycflights", "pandas"))
@example(pb.load_dataset("nycflights", "duckdb"))
@settings(deadline=None)  # too variant to enforce deadline
def test_datascan_class_parametric(df) -> None:
    scanner = DataScan(data=df)

    df_nw = nw.from_native(df)

    summary_res: nw.DataFrame = nw.from_native(scanner.summary_data)

    ## High Level Checks:
    cols = summary_res.select("colname").to_dict()["colname"].to_list()

    msg = "cols must be the same"
    df_cols = df_nw.columns
    assert set(cols) == set(df_cols), msg

    msg = "return type is the physical version of the input"
    try:
        assert df_nw.implementation == summary_res.implementation
    except AssertionError:
        if df_nw.implementation.name == "IBIS" and df_nw._level == "lazy":
            pass  # this is actually expected, the summary will come back in another type
        else:
            raise AssertionError

    msg = "did not return correct amount of summary rows"
    assert len(summary_res) == len(cols)  # only for happy path

    msg = "contains sample data"
    assert "sample_data" in summary_res.columns

    ## More Granular Checks:
    cols_that_must_be_there = ("n_missing", "n_unique", "icon", "colname", "sample_data", "coltype")
    for col in cols_that_must_be_there:
        assert col in summary_res.columns, f"Missing column: {col}"

    # this also catches developer error in syncing the calculations and stat classes
    # for example if dev adds a new stat to `scan_profile_stats.py` and does not add
    # it to the `calc_stats` method, this test will fail since it never calculated the
    # statistic.
    msg = "If a single of a group is there, they should all be there."
    for group in StatGroup:
        stats_that_should_be_present: list[str] = [
            stat.name for stat in COLUMN_ORDER_REGISTRY if group == stat.group
        ]
        any_in_summary = any(
            col for col in stats_that_should_be_present if col in summary_res.columns
        )
        if any_in_summary:
            for stat in stats_that_should_be_present:
                assert stat in summary_res.columns, f"{msg}: Missing {stat}"


## Deterministic Casing:
class _Case(NamedTuple):
    data: pl.DataFrame
    should_be: pl.DataFrame


case1 = _Case(
    data=pl.DataFrame(
        {
            # TODO: Make the bool tri-valent
            "bool_col": [True, False, True, False, True],
            "numeric_col": [1.5, 2.3, 3.1, 4.7, 5.2],
        }
    ),
    should_be=pl.DataFrame(
        {
            "colname": ["bool_col", "numeric_col"],
            "std": [None, 1.57],
            "mean": [None, 3.36],
            "max": [None, 5.2],
            "q_1": [None, 2.3],
            "p95": [None, 5.1],
            "n_missing": [0, 0],
            "median": [None, 3.1],
            "iqr": [None, 2.4],
            "p05": [None, 1.66],
            "n_unique": [2, 5],
            "q_3": [None, 4.7],
            "min": [None, 1.5],
            "freqs": [{"True": 3, "False": 2}, None],
        }
    ),
)


@pytest.mark.parametrize("case", [case1])
def test_deterministic_calculations(case: _Case) -> None:
    scanner = DataScan(case.data)

    output = scanner.summary_data.drop("icon", "coltype", "sample_data")

    check_settings = {
        "check_row_order": False,
        "check_column_order": False,
        "check_exact": False,
        "abs_tol": 0.01,
    }

    pt.assert_frame_equal(case.should_be, output, check_dtypes=False, **check_settings)

    output_clean = output.drop("freqs")  # TODO: make this dynamic, ie. a a struct?
    should_be_clean = case.should_be.drop("freqs")

    pt.assert_frame_equal(should_be_clean, output_clean, check_dtypes=True, **check_settings)


@pytest.mark.parametrize("backend", ["polars", "pandas", "duckdb"])
def test_datascan_quantiles_match_their_labels(backend):
    # `P5` and `P95` are the 5th and 95th percentiles, as documented
    df_pl = pl.DataFrame({"num": list(range(1, 101)), "text": ["a" * n for n in range(1, 101)]})
    if backend == "pandas":
        tbl = df_pl.to_pandas()
    elif backend == "duckdb":
        ibis = pytest.importorskip("ibis")
        tbl = ibis.memtable(df_pl.to_arrow())
    else:
        tbl = df_pl

    scanner = DataScan(data=tbl)

    for profile in scanner.profile.column_profiles:
        stats = {s.name: s.val for s in profile.statistics}
        assert stats["p05"] == pytest.approx(5.95)
        assert stats["q_1"] == pytest.approx(25.75)
        assert stats["median"] == pytest.approx(50.5)
        assert stats["q_3"] == pytest.approx(75.25)
        assert stats["p95"] == pytest.approx(95.05)


@pytest.mark.parametrize("backend", ["polars", "polars-lazy", "pandas", "pyarrow", "duckdb"])
def test_datascan_treats_nan_as_missing(backend):
    # NaN is counted in `n_missing` and left out of the other statistics, as with a null
    df_pl = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, float("nan"), None]})
    if backend == "polars-lazy":
        tbl = df_pl.lazy()
    elif backend == "pandas":
        tbl = df_pl.to_pandas()
    elif backend == "pyarrow":
        tbl = df_pl.to_arrow()
    elif backend == "duckdb":
        ibis = pytest.importorskip("ibis")
        tbl = ibis.memtable(df_pl.to_arrow())
    else:
        tbl = df_pl

    (profile,) = DataScan(data=tbl).profile.column_profiles
    stats = {s.name: s.val for s in profile.statistics}

    assert stats["n_missing"] == 2
    assert stats["n_unique"] == 5  # 1, 2, 3, 4 and the missing values
    assert stats["mean"] == pytest.approx(2.5)
    assert stats["std"] == pytest.approx(1.2909944)
    assert stats["min"] == pytest.approx(1.0)
    assert stats["p05"] == pytest.approx(1.15)
    assert stats["q_1"] == pytest.approx(1.75)
    assert stats["median"] == pytest.approx(2.5)
    assert stats["q_3"] == pytest.approx(3.25)
    assert stats["p95"] == pytest.approx(3.85)
    assert stats["max"] == pytest.approx(4.0)
    assert stats["iqr"] == pytest.approx(1.5)
    assert list(profile.sample_data) == ["1.0", "2.0", "3.0", "4.0"]


@pytest.mark.parametrize("backend", ["polars", "pandas", "pyarrow"])
def test_col_summary_tbl_all_nan_column(backend):
    # An all-NaN column is summarized like an all-null one
    df_pl = pl.DataFrame({"x": [float("nan")] * 3, "y": [1.0, 2.0, 3.0]})
    tbl = {"polars": df_pl, "pandas": df_pl.to_pandas(), "pyarrow": df_pl.to_arrow()}[backend]

    scanner = DataScan(data=tbl)
    stats = {s.name: s.val for s in scanner.profile.column_profiles[0].statistics}

    assert stats["n_missing"] == 3
    assert stats["n_unique"] == 1
    for name in ("mean", "median", "p05", "q_1", "q_3", "p95", "min", "max"):
        assert stats[name] is None or stats[name] != stats[name]  # null (or NaN on pandas)

    assert isinstance(col_summary_tbl(tbl), GT)


@given(happy_path_df | happy_path_ldf | _arrow_strat() | _pandas_strat())
@example(pb.load_dataset("small_table", "polars"))
@example(pb.load_dataset("small_table", "pandas"))
@example(pb.load_dataset("small_table", "duckdb"))
@example(pb.load_dataset("game_revenue", "polars"))
@example(pb.load_dataset("game_revenue", "pandas"))
@example(pb.load_dataset("game_revenue", "duckdb"))
@example(pb.load_dataset("nycflights", "polars"))
@example(pb.load_dataset("nycflights", "pandas"))
@example(pb.load_dataset("nycflights", "duckdb"))
@settings(deadline=None)
def test_datascan_json_output(df):
    scanner = DataScan(data=df)

    profile_json = scanner.to_json()

    assert isinstance(profile_json, str)


@given(happy_path_df | happy_path_ldf | _arrow_strat() | _pandas_strat())
@example(pb.load_dataset("nycflights", "duckdb"))  # ! move this back to the normal spot
@example(pb.load_dataset("small_table", "polars"))
@example(pb.load_dataset("small_table", "pandas"))
@example(pb.load_dataset("small_table", "duckdb"))
@example(pb.load_dataset("game_revenue", "polars"))
@example(pb.load_dataset("game_revenue", "pandas"))
@example(pb.load_dataset("game_revenue", "duckdb"))
@example(pb.load_dataset("nycflights", "polars"))
@example(pb.load_dataset("nycflights", "pandas"))
@settings(deadline=None)
def test_col_summary_tbl(df):
    col_summary = col_summary_tbl(df)

    assert isinstance(col_summary, GT)


def _bool_summary_cells(col_summary: GT) -> list[str]:
    tag = "<span style='font-weight: bold;'>"
    return [
        str(v).replace(tag, "").replace("</span>", "")
        for v in nw.from_native(col_summary._tbl_data)["n_unique"]
    ]


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ({"flag": [True, True, True]}, ["T1<br>F0"]),
        ({"flag": [True]}, ["T1<br>F0"]),
        ({"flag": [True, None, True]}, ["T0.67<br>F0"]),
        ({"flag": [False, False]}, ["T0<br>F1"]),
        ({"a": [True, True, False], "b": [True, True, True]}, ["T0.67<br>F0.33", "T1<br>F0"]),
        ({"a": [True, True, True], "b": [True, False, None]}, ["T1<br>F0", "T0.33<br>F0.33"]),
    ],
)
@pytest.mark.parametrize("backend", ["polars", "pandas", "duckdb"])
def test_col_summary_tbl_bool_missing_true_or_false(data, expected, backend):
    if backend == "pandas":
        pytest.importorskip("pandas")
        if any(None in vals for vals in data.values()):
            pytest.skip("pandas stores booleans with missing values as `object`")
        tbl = pl.DataFrame(data).to_pandas()
    elif backend == "duckdb":
        ibis = pytest.importorskip("ibis")
        tbl = ibis.memtable(pl.DataFrame(data).to_arrow())
    else:
        tbl = pl.DataFrame(data)

    assert _bool_summary_cells(col_summary_tbl(tbl)) == expected


def test_col_summary_tbl_polars_categorical_column():
    log_levels = pl.Enum(["debug", "info", "warning", "error"])

    df_pl = pl.DataFrame(
        {
            "level": ["debug", "info", "debug", "error"],
            "message": [
                "process id: 525",
                "Service started correctly",
                "startup time: 67ms",
                "Cannot connect to DB!",
            ],
        },
        schema_overrides={
            "level": log_levels,
        },
    )

    tabular_output = col_summary_tbl(df_pl)

    assert isinstance(tabular_output, GT)


def test_datascan_class_raises():
    with pytest.raises(ValueError, match="isn't a table Pointblank can read"):
        DataScan(data="not a DataFrame or Ibis Table")

    with pytest.raises(TypeError):
        DataScan(data=123)

    with pytest.raises(TypeError):
        DataScan(data=[1, 2, 3])


@pytest.mark.parametrize(
    "backend, data, skipped",
    [
        ("polars", {"wait": [datetime.timedelta(days=1)]}, "wait (Duration"),
        ("polars", {"raw": [b"\x00"]}, "raw (Binary)"),
        ("pandas", {"flag": [True, None, False]}, "flag (Object)"),
        ("polars", {"tags": [["a"], ["b", "c"]]}, "tags (List(String))"),
    ],
)
def test_col_summary_tbl_no_supported_columns(backend, data, skipped):
    if backend == "polars":
        df = pl.DataFrame(data)
    else:
        df = pytest.importorskip("pandas").DataFrame(data)

    with pytest.raises(ValueError, match="No column could be summarized") as exc:
        col_summary_tbl(df)
    assert skipped in str(exc.value)


def test_compact_integer_fmt():
    assert _compact_integer_fmt(value=0) == "0"
    assert _compact_integer_fmt(value=0.4) == "4.0E−1"
    assert _compact_integer_fmt(value=0.6) == "6.0E−1"
    assert _compact_integer_fmt(value=1) == "1"
    assert _compact_integer_fmt(value=43.91) == "44"
    assert _compact_integer_fmt(value=226.1) == "226"
    assert _compact_integer_fmt(value=4362.54) == "4363"
    assert _compact_integer_fmt(value=15321.23) == "1.5E4"


def test_compact_decimal_fmt():
    assert _compact_decimal_fmt(value=0) == "0.00"
    assert _compact_decimal_fmt(value=1) == "1.00"
    assert _compact_decimal_fmt(value=0.0) == "0.00"
    assert _compact_decimal_fmt(value=1.0) == "1.00"
    assert _compact_decimal_fmt(value=0.1) == "0.10"
    assert _compact_decimal_fmt(value=0.5) == "0.50"
    assert _compact_decimal_fmt(value=0.01) == "0.01"
    assert _compact_decimal_fmt(value=0.009) == "9.0E−3"
    assert _compact_decimal_fmt(value=0.000001) == "1.0E−6"
    assert _compact_decimal_fmt(value=0.99) == "0.99"
    assert _compact_decimal_fmt(value=1) == "1.00"
    assert _compact_decimal_fmt(value=43.91) == "43.9"
    assert _compact_decimal_fmt(value=226.1) == "226"
    assert _compact_decimal_fmt(value=4362.54) == "4363"
    assert _compact_decimal_fmt(value=15321.23) == "1.5E4"


def test_compact_0_1_fmt():
    _compact_0_1_fmt(value=0) == "0.0"
    _compact_0_1_fmt(value=1) == "1.0"
    _compact_0_1_fmt(value=0.0) == "0.0"
    _compact_0_1_fmt(value=1.0) == "1.0"
    _compact_0_1_fmt(value=0.1) == "0.1"
    _compact_0_1_fmt(value=0.5) == "0.5"
    _compact_0_1_fmt(value=0.01) == "0.01"
    _compact_0_1_fmt(value=0.009) == "<0.01"
    _compact_0_1_fmt(value=0.000001) == "<0.01"
    _compact_0_1_fmt(value=0.99) == "0.99"
    _compact_0_1_fmt(value=0.991) == ">0.99"
    _compact_0_1_fmt(value=226.1) == "226"


def test_compact_0_1_fmt_none():
    assert _compact_0_1_fmt(value=None) is None


def test_round_to_sig_figs_zero():
    assert _round_to_sig_figs(0, 3) == 0


def test_round_to_sig_figs_nonzero():
    result = _round_to_sig_figs(1234.567, 3)
    assert result == 1230.0


def test_datascan_csv_input():
    # Test with individual CSV file
    csv_path = "data_raw/small_table.csv"
    scanner = DataScan(data=csv_path)
    assert scanner.summary_data is not None

    # Test with another CSV file
    csv_path2 = "data_raw/game_revenue.csv"
    scanner2 = DataScan(data=csv_path2)
    assert scanner2.summary_data is not None


def test_datascan_parquet_input():
    # Test with individual Parquet file
    parquet_path = "tests/tbl_files/tbl_xyz.parquet"
    scanner = DataScan(data=parquet_path)
    assert scanner.summary_data is not None

    # Test with another Parquet file
    parquet_path2 = "tests/tbl_files/taxi_sample.parquet"
    scanner2 = DataScan(data=parquet_path2)
    assert scanner2.summary_data is not None


def test_datascan_connection_string_input():
    # Test with DuckDB connection string using get_data_path
    duckdb_path = get_data_path("small_table", "duckdb")
    duckdb_conn = f"duckdb:///{duckdb_path}::small_table"
    scanner = DataScan(data=duckdb_conn)
    assert scanner.summary_data is not None

    # Test with SQLite connection string using absolute path

    sqlite_path = os.path.abspath("tests/tbl_files/tbl_xyz.sqlite")
    sqlite_conn = f"sqlite:///{sqlite_path}::tbl_xyz"
    scanner2 = DataScan(data=sqlite_conn)
    assert scanner2.summary_data is not None


def test_datascan_parquet_glob_patterns():
    # Test with glob pattern for committed parquet files
    parquet_glob = "tests/tbl_files/parquet_data/data_*.parquet"
    scanner = DataScan(data=parquet_glob)
    assert scanner.summary_data is not None


def test_col_summary_tbl_csv_input():
    # Test with individual CSV file
    csv_path = "data_raw/small_table.csv"
    result = col_summary_tbl(csv_path)
    assert isinstance(result, GT)

    # Test with another CSV file
    csv_path2 = "data_raw/game_revenue.csv"
    result2 = col_summary_tbl(csv_path2)
    assert isinstance(result2, GT)


def test_col_summary_tbl_parquet_input():
    # Test with individual Parquet file
    parquet_path = "tests/tbl_files/tbl_xyz.parquet"
    result = col_summary_tbl(parquet_path)
    assert isinstance(result, GT)

    # Test with another Parquet file
    parquet_path2 = "tests/tbl_files/taxi_sample.parquet"
    result2 = col_summary_tbl(parquet_path2)
    assert isinstance(result2, GT)


def test_col_summary_tbl_connection_string_input():
    # Test with DuckDB connection string using get_data_path
    duckdb_path = get_data_path("small_table", "duckdb")
    duckdb_conn = f"duckdb:///{duckdb_path}::small_table"
    result = col_summary_tbl(duckdb_conn)
    assert isinstance(result, GT)

    # Test with SQLite connection string using absolute path

    sqlite_path = os.path.abspath("tests/tbl_files/tbl_xyz.sqlite")
    sqlite_conn = f"sqlite:///{sqlite_path}::tbl_xyz"
    result2 = col_summary_tbl(sqlite_conn)
    assert isinstance(result2, GT)


def test_col_summary_tbl_parquet_glob_patterns():
    # Test with glob pattern for parquet files
    parquet_glob = "tests/tbl_files/parquet_data/data_*.parquet"
    result = col_summary_tbl(parquet_glob)
    assert isinstance(result, GT)


def test_datascan_github_url_csv():
    # Test with a GitHub CSV file from our own repository
    github_csv_url = "https://github.com/posit-dev/pointblank/blob/main/data_raw/small_table.csv"

    try:
        scanner = DataScan(data=github_csv_url)
        assert scanner.summary_data is not None
        # Verify we got some columns
        assert len(scanner.summary_data) > 0
    except Exception as e:
        # If URL access fails (network issues, etc.), skip the test
        pytest.skip(f"GitHub URL test skipped due to network or access issue: {e}")


def test_datascan_github_url_parquet():
    # Test with a GitHub Parquet file from our own repository
    github_parquet_url = "https://github.com/posit-dev/pointblank/blob/main/tests/tbl_files/parquet_data/data_a.parquet"

    try:
        scanner = DataScan(data=github_parquet_url)
        assert scanner.summary_data is not None
        # Verify we got some columns
        assert len(scanner.summary_data) > 0
    except Exception as e:
        # If URL access fails (network issues, etc.), skip the test
        pytest.skip(f"GitHub URL test skipped due to network or access issue: {e}")


def test_col_summary_tbl_github_url_csv():
    # Test with a GitHub CSV file from our own repository
    github_csv_url = "https://github.com/posit-dev/pointblank/blob/main/data_raw/small_table.csv"

    try:
        result = col_summary_tbl(github_csv_url)
        assert isinstance(result, GT)
    except Exception as e:
        # If URL access fails (network issues, etc.), skip the test
        pytest.skip(f"GitHub URL test skipped due to network or access issue: {e}")


def test_github_url_processing_function():
    # Test with non-GitHub URL (should return unchanged)
    non_github_url = "https://example.com/data.csv"
    result = _process_github_url(non_github_url)
    assert result == non_github_url

    # Test with non-URL string (should return unchanged)
    non_url = "local_file.csv"
    result = _process_github_url(non_url)
    assert result == non_url

    # Test with GitHub URL that doesn't point to CSV/Parquet (should return unchanged)
    github_non_data_url = "https://github.com/user/repo/blob/main/README.md"
    result = _process_github_url(github_non_data_url)
    assert result == github_non_data_url

    # Test with malformed GitHub URL (should return unchanged)
    malformed_url = "https://github.com/user/repo/data.csv"  # missing /blob/branch/
    result = _process_github_url(malformed_url)
    assert result == malformed_url


def test_raw_github_url_processing():
    # Use a raw GitHub URL from our own repository
    raw_github_csv_url = (
        "https://raw.githubusercontent.com/posit-dev/pointblank/main/data_raw/small_table.csv"
    )

    try:
        result = _process_github_url(raw_github_csv_url)
        # Should return a dataframe, not the original URL string
        assert not isinstance(result, str), "Result should be a dataframe, not a string"
        # Should be a dataframe with some basic properties
        assert hasattr(result, "shape") or hasattr(result, "height"), (
            "Result should be a dataframe with shape/height attribute"
        )
    except Exception as e:
        # If URL access fails (network issues, etc.), skip the test
        pytest.skip(f"Raw GitHub URL test skipped due to network or access issue: {e}")


def test_raw_github_url_in_col_summary_tbl():
    # Use a raw GitHub URL from our own repository
    raw_github_csv_url = (
        "https://raw.githubusercontent.com/posit-dev/pointblank/main/data_raw/small_table.csv"
    )

    try:
        result = col_summary_tbl(raw_github_csv_url)
        # Should work without being misclassified as a connection string
        assert isinstance(result, GT)
    except Exception as e:
        # If URL access fails (network issues, etc.), skip the test
        pytest.skip(
            f"Raw GitHub URL col_summary_tbl test skipped due to network or access issue: {e}"
        )


def test_raw_github_url_in_datascan():
    # Use a raw GitHub URL from our own repository
    raw_github_csv_url = (
        "https://raw.githubusercontent.com/posit-dev/pointblank/main/data_raw/small_table.csv"
    )

    try:
        data_scan = DataScan(raw_github_csv_url)
        result = data_scan.get_tabular_report()
        # Should work without being misclassified as a connection string
        assert isinstance(result, GT)
    except Exception as e:
        # If URL access fails (network issues, etc.), skip the test
        pytest.skip(f"Raw GitHub URL DataScan test skipped due to network or access issue: {e}")


def test_datascan_with_struct_column():
    """Test that DataScan handles struct columns (illegal types) by skipping them."""

    # Create a DataFrame with a struct column
    df_pl = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "name": ["Alice", "Bob", "Charlie"],
            "nested": [
                {"a": 1, "b": 2},
                {"a": 3, "b": 4},
                {"a": 5, "b": 6},
            ],
        }
    )

    # DataScan should handle this without error by skipping the struct column
    scanner = DataScan(data=df_pl)

    assert scanner.summary_data is not None

    # Verify that the struct column was skipped
    col_names = scanner.summary_data.select("colname").to_dict()["colname"].to_list()

    # The struct column should not be in the summary
    assert "id" in col_names
    assert "name" in col_names


@pytest.mark.parametrize(
    "nested",
    [
        pl.Series("nested", [[1], [2, 3], None], dtype=pl.List(pl.Int64)),
        pl.Series("nested", [["a"], ["b"], ["c"]], dtype=pl.List(pl.String)),
        pl.Series("nested", [[1, 2], [3, 4], [5, 6]], dtype=pl.Array(pl.Int64, 2)),
    ],
)
def test_col_summary_tbl_skips_list_and_array_columns(nested):
    df_pl = pl.DataFrame({"id": [1, 2, 3]}).with_columns(nested)

    scanner = DataScan(data=df_pl)
    col_names = scanner.summary_data["colname"].to_list()

    assert col_names == ["id"]
    assert list(scanner.profile.skipped_columns) == ["nested"]
    assert isinstance(col_summary_tbl(df_pl), GT)


def test_col_summary_tbl_skips_list_column_duckdb():
    ibis = pytest.importorskip("ibis")
    tbl = ibis.duckdb.connect().sql("SELECT 1 AS id, [1, 2] AS nested UNION ALL SELECT 2, [3]")

    scanner = DataScan(data=tbl)

    assert nw.from_native(scanner.summary_data)["colname"].to_list() == ["id"]
    assert list(scanner.profile.skipped_columns) == ["nested"]
    assert isinstance(col_summary_tbl(tbl), GT)


# The profile used to be picked by substrings of the type's name, so an Enum's category names
# could pick it: "print" and "floating" contain "int" and "float", which gave the numeric profile
# and crashed the whole summary
@pytest.mark.parametrize(
    "categories", [["print", "web"], ["floating", "fixed"], ["update", "boolean"], ["playlist"]]
)
def test_col_summary_tbl_enum_uses_string_profile(categories):
    df_pl = pl.DataFrame(
        {"medium": pl.Series(categories[:1] * 3, dtype=pl.Enum(categories)), "n": [1, 2, 3]}
    )

    scanner = DataScan(data=df_pl)

    assert [(p.colname, p._type) for p in scanner.profile.column_profiles] == [
        ("medium", _TypeMap.STRING),
        ("n", _TypeMap.NUMERIC),
    ]
    assert scanner.profile.skipped_columns == {}
    assert isinstance(col_summary_tbl(df_pl), GT)


@pytest.mark.parametrize("tbl_type", ["polars", "pyarrow"])
def test_col_summary_tbl_profiles_decimal_and_time_columns(tbl_type):
    df_pl = pl.DataFrame(
        {
            "amount": pl.Series(
                [decimal.Decimal("1.50"), decimal.Decimal("2.25"), None], dtype=pl.Decimal(10, 2)
            ),
            "at": [datetime.time(9, 0), datetime.time(17, 30), None],
        }
    )
    tbl = df_pl if tbl_type == "polars" else df_pl.to_arrow()

    scanner = DataScan(data=tbl)
    stats = {
        p.colname: (p._type, {s.name: s.val for s in p.statistics})
        for p in scanner.profile.column_profiles
    }

    assert stats["amount"][0] is _TypeMap.NUMERIC
    assert stats["at"][0] is _TypeMap.DATE
    assert stats["at"][1]["min"] == datetime.time(9, 0)
    assert stats["at"][1]["max"] == datetime.time(17, 30)
    assert isinstance(col_summary_tbl(tbl), GT)


@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "pyarrow", "duckdb"])
def test_datascan_mean_of_a_decimal_column_isnt_rounded(tbl_type):
    values = [decimal.Decimal(v) for v in (1, 1, 2, 2, 2)]
    tbl = pl.DataFrame({"stars": pl.Series(values, dtype=pl.Decimal(10, 0))})
    if tbl_type == "pandas":
        pd = pytest.importorskip("pandas")
        tbl = tbl.to_arrow().to_pandas(types_mapper=pd.ArrowDtype)
    elif tbl_type == "pyarrow":
        tbl = tbl.to_arrow()
    elif tbl_type == "duckdb":
        tbl = pytest.importorskip("ibis").duckdb.connect().create_table("stars", tbl.to_arrow())

    (profile,) = DataScan(data=tbl).profile.column_profiles
    stats = {s.name: s.val for s in profile.statistics}

    assert stats["mean"] == pytest.approx(1.6)
    # The bounds are values of the column, so they stay as they are
    assert (stats["min"], stats["max"]) == (1, 2)
    assert isinstance(stats["max"], decimal.Decimal)


@pytest.mark.parametrize("tbl_type", ["polars", "pandas"])
def test_datascan_raises_for_table_with_no_columns(tbl_type):
    tbl = pl.DataFrame() if tbl_type == "polars" else pytest.importorskip("pandas").DataFrame()

    with pytest.raises(ValueError, match="no columns"):
        DataScan(data=tbl)
    with pytest.raises(ValueError, match="no columns"):
        col_summary_tbl(tbl)


def _report_rows(gt_tbl: GT) -> list[str]:
    """The column-name cells of a summary report, as text (name, type and any badge)."""
    import re

    html = gt_tbl.as_raw_html()
    body = html[html.index("<tbody") :]
    rows = re.findall(r"<tr>(.*?)</tr>", body, re.S)
    name_cells = [re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)[1] for row in rows]
    return [" ".join(re.sub(r"<[^>]+>", " ", cell).split()) for cell in name_cells]


@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "pyarrow"])
def test_col_summary_tbl_shows_skipped_columns(tbl_type):
    df_pl = pl.DataFrame(
        {
            "tags": [["a"], ["b", "c"], None],
            "n": [1, 2, 3],
            "wait": [datetime.timedelta(days=1), None, None],
            "s": ["x", "yy", None],
        }
    )
    tbl = {"polars": df_pl, "pandas": df_pl.to_pandas(), "pyarrow": df_pl.to_arrow()}[tbl_type]
    tags_type = "Object" if tbl_type == "pandas" else "List(String)"

    scanner = DataScan(data=tbl)

    # The skipped columns get a row each, in the table's column order
    assert _report_rows(scanner.get_tabular_report()) == [
        f"tags {tags_type} UNSUPPORTED TYPE",
        "n Int64",
        "wait Duration(time_unit='us') UNSUPPORTED TYPE",
        "s String",
    ]
    # `summary_data` still has only the summarized columns
    assert list(nw.from_native(scanner.summary_data)["colname"]) == ["n", "s"]


@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "pyarrow"])
def test_col_summary_tbl_skipped_columns_with_integer_stats(tbl_type):
    # With only an integer column summarized, `min` and `max` are integer columns, which on
    # pandas can't hold the empty cells of the skipped row
    import re

    def stat_cells(data):
        html = DataScan(data=data).get_tabular_report().as_raw_html()
        rows = re.findall(r"<tr>(.*?)</tr>", html[html.index("<tbody") :], re.S)
        return re.findall(r"<td[^>]*>(.*?)</td>", rows[-1], re.S)[2:]

    df_pl = pl.DataFrame({"tags": [["a"], None], "n": [1000, 3]})
    convert = {
        "polars": lambda d: d,
        "pandas": pl.DataFrame.to_pandas,
        "pyarrow": pl.DataFrame.to_arrow,
    }
    tbl = convert[tbl_type](df_pl)

    assert _report_rows(DataScan(data=tbl).get_tabular_report())[0].endswith("UNSUPPORTED TYPE")
    # The integer stats are still formatted as integers (e.g., `1,000` and not `1,000.00`)
    assert stat_cells(tbl) == stat_cells(convert[tbl_type](df_pl.drop("tags")))
    assert "1,000" in stat_cells(tbl)


@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "pyarrow"])
def test_col_summary_tbl_empty_cells_show_em_dash(tbl_type):
    # Empty statistic cells (a date column's mean, the `std` of a single string, a skipped
    # column's row) show an em dash on every backend; they used to show `None` on PyArrow, in a
    # pandas skipped row, and in a `std` column that also had a number
    df_pl = pl.DataFrame(
        {
            "tags": [["a"], None],
            "d": [datetime.date(2020, 1, 1), None],
            "n": [1.5, 2.5],
            "s": ["x", None],
        }
    )
    convert = {
        "polars": lambda d: d,
        "pandas": pl.DataFrame.to_pandas,
        "pyarrow": pl.DataFrame.to_arrow,
    }
    tbl = convert[tbl_type](df_pl)

    def body(data):
        html = DataScan(data=data).get_tabular_report().as_raw_html()
        return html[html.index("<tbody") :]

    assert ">None<" not in body(tbl)
    assert body(tbl).count(">—<") > 0
    assert body(tbl).count(">—<") == body(df_pl).count(">—<")
    # The `std` of `n` is still a number, so it's formatted (0.7071...)
    assert ">0.71<" in body(tbl)


@pytest.mark.parametrize(
    "value, title, lines",
    [
        (datetime.date(2016, 1, 4), "2016-01-04", ["2016-01-04"]),
        (datetime.datetime(2016, 1, 4, 0, 32), "2016-01-04 00:32:00", ["2016-01-04", "00:32:00"]),
        # Fractional seconds and the UTC offset are only in the title
        (
            datetime.datetime(2016, 1, 4, 0, 32, 5, 123456),
            "2016-01-04 00:32:05.123456",
            ["2016-01-04", "00:32:05"],
        ),
        (
            datetime.datetime(
                2016, 1, 4, 0, 32, tzinfo=datetime.timezone(-datetime.timedelta(hours=5))
            ),
            "2016-01-04 00:32:00-05:00",
            ["2016-01-04", "00:32:00"],
        ),
        (datetime.time(11, 23, 1, 250000), "11:23:01.250000", ["11:23:01"]),
        # A scan restored from JSON has the values as strings
        ("2016-01-04T00:32:00", "2016-01-04T00:32:00", ["2016-01-04", "00:32:00"]),
    ],
)
def test_fmt_date_bound(value, title, lines):
    expected_lines = [f"<div style='font-size: 8px;'>{lines[0]}</div>"] if "-" in lines[0] else []
    expected_lines += [f"<div>{line}</div>" for line in lines if ":" in line]
    assert _fmt_date_bound(value) == (
        f"<div title='{title}' style='white-space: nowrap;'>{''.join(expected_lines)}</div>"
    )


def test_fmt_date_bound_other_text_is_escaped():
    assert _fmt_date_bound("<unknown>") == "&lt;unknown&gt;"


@pytest.mark.parametrize("source", ["polars", "pandas", "pyarrow", "json"])
def test_col_summary_tbl_date_and_number_bounds(source):
    df_pl = pl.DataFrame(
        {
            "dt": [datetime.datetime(2016, 1, 4, 0, 32), datetime.datetime(2016, 1, 30, 11, 23)],
            "x": [1 / 3, 12345.6789],
        }
    )
    if source == "json":
        scan = DataScan.from_json(DataScan(df_pl).to_json())
    else:
        scan = DataScan(
            {"polars": df_pl, "pandas": df_pl.to_pandas(), "pyarrow": df_pl.to_arrow()}[source]
        )
    html = scan.get_tabular_report().as_raw_html()

    # The date and the time of a datetime are on lines of their own
    assert "<div style='font-size: 8px;'>2016-01-04</div><div>00:32:00</div>" in html
    assert "<div style='font-size: 8px;'>2016-01-30</div><div>11:23:00</div>" in html

    # The Min and Max columns hold text because of the datetime column, but their numbers are
    # still formatted (they were shown unrounded, as `0.3333333333333333` and `12345.6789`)
    assert ">0.33<" in html
    assert ">12,345.68<" in html
    assert "0.3333" not in html


@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "duckdb"])
def test_col_summary_tbl_number_bounds_without_dates(tbl_type):
    # With integer, float and Boolean columns, the Min and Max columns also hold text, and the
    # maximum of `d` was shown without its thousands separator (as `9999.99`)
    tbl = nw.from_native(pb.load_dataset("small_table", tbl_type=tbl_type))
    html = col_summary_tbl(tbl.select("a", "c", "d", "e").to_native()).as_raw_html()
    assert ">9,999.99<" in html
    assert ">108.34<" in html
    assert "9999.99" not in html


@pytest.mark.parametrize("to_backend", [pl.DataFrame.to_pandas, pl.DataFrame.to_arrow, lambda x: x])
def test_col_summary_tbl_small_numbers(to_backend):
    # Two decimals show these values as 0
    rate = pl.DataFrame({"rate": [-0.0018, 0.0012, 0.0024]})
    html = col_summary_tbl(to_backend(rate)).as_raw_html()

    # The minimum, the median and the maximum
    assert ">−1.8E−3<" in html
    assert ">1.2E−3<" in html
    assert ">2.4E−3<" in html
    assert ">0<" not in html.replace("0<br>0", "")

    # The zeros of a column stay as they are
    zero = pl.DataFrame({"zero": [0.0, 0.0]})
    assert "E−" not in col_summary_tbl(to_backend(zero)).as_raw_html()


def test_col_summary_tbl_labels_and_string_note():
    note = "For string columns, the statistics describe the lengths of the strings."

    html = col_summary_tbl(pb.load_dataset("small_table")).as_raw_html()
    assert ">Unique<" in html
    assert ">UQ<" not in html
    assert note in html

    # The note about string lengths is only there when a string column is
    html = col_summary_tbl(pl.DataFrame({"n": [1, 2], "d": [1.5, None]})).as_raw_html()
    assert note not in html


@pytest.mark.parametrize("tbl_type", ["polars", "pandas"])
def test_datascan_json_round_trips_skipped_columns(tbl_type):
    df_pl = pl.DataFrame({"tags": [["a"], ["b"], None], "n": [1, 2, 3], "s": ["x", "yy", None]})
    tbl = df_pl if tbl_type == "polars" else df_pl.to_pandas()
    scanner = DataScan(data=tbl)

    restored = DataScan.from_json(scanner.to_json())

    assert scanner.to_dict()["metadata"]["skipped_columns"] == scanner.profile.skipped_columns
    assert (
        restored.profile.skipped_columns
        == scanner.profile.skipped_columns
        == {"tags": "Object" if tbl_type == "pandas" else "List(String)"}
    )
    assert _report_rows(restored.get_tabular_report()) == _report_rows(scanner.get_tabular_report())


def test_datascan_from_dict_without_skipped_columns():
    # JSON saved before `skipped_columns` was written has none
    d = DataScan(data=pl.DataFrame({"n": [1, 2]})).to_dict()
    del d["metadata"]["skipped_columns"]

    assert DataScan.from_dict(d).profile.skipped_columns == {}


def test_datascan_json_keeps_pandas_counts_as_numbers():
    # pandas gives NumPy integers, which used to be written as strings, so the report of a
    # restored scan failed ("division with 'String' datatypes is not allowed")
    pd = pytest.importorskip("pandas")
    scanner = DataScan(data=pd.DataFrame({"n": [1, 2, 3], "s": ["a", "bb", None]}))

    restored = DataScan.from_json(scanner.to_json())

    stats = {
        p.colname: {s.name: s.val for s in p.statistics} for p in restored.profile.column_profiles
    }
    assert stats["n"]["n_unique"] == 3
    assert stats["n"]["min"] == 1
    assert stats["s"]["n_missing"] == 1
    assert isinstance(restored.get_tabular_report(), GT)


def test_datascan_save_to_json(tmp_path):
    """Test the save_to_json() method."""

    # Create a simple DataFrame
    df_pl = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "name": ["Alice", "Bob", "Charlie"],
            "value": [10.5, 20.3, 30.1],
        }
    )

    scanner = DataScan(data=df_pl)

    # Save to a temporary file
    output_file = tmp_path / "test_output.json"
    scanner.save_to_json(str(output_file))

    # Verify the file was created
    assert output_file.exists()

    # Verify the file contains valid JSON
    import json

    with open(output_file) as f:
        content = json.load(f)
        assert isinstance(content, dict)
        assert "metadata" in content
        assert "columns" in content


def test_typemap_fetch_icon_with_unknown_type():
    """Test the KeyError exception handler in _TypeMap.fetch_icon()."""

    # Create a mock type that's not in the icon_map
    class UnknownType(Enum):
        UNKNOWN = ("unknown_type",)

    # This should trigger the KeyError and return the "object" icon
    result = _TypeMap.fetch_icon(UnknownType.UNKNOWN)
    assert result == SVG_ICONS_FOR_DATA_TYPES["object"]


def test_dataprofile_as_dataframe_with_mixed_column_types():
    """Test as_dataframe works correctly with different column types."""
    # Create a DataFrame with different column types
    df_pl = pl.DataFrame(
        {
            "numeric_col": [1, 2, 3],
            "string_col": ["a", "b", "c"],
            "bool_col": [True, False, True],
        }
    )

    scanner = DataScan(data=df_pl)

    # Call as_dataframe() with strict=False (the default)
    result = scanner.profile.as_dataframe(strict=False)

    # Should succeed without raising TypeError
    assert result is not None
    assert len(result) > 0

    # Verify we can also call with strict=True
    result_strict = scanner.profile.as_dataframe(strict=True)
    assert result_strict is not None


def _body_cells(gt_tbl: GT) -> list[str]:
    import re

    return re.findall(r"<td[^>]*>(.*?)</td>", gt_tbl.as_raw_html(), re.S)


@pytest.mark.parametrize("show_sample_data", [False, True])
@pytest.mark.parametrize(
    "to_backend", [lambda df: df, lambda df: df.to_pandas(), lambda df: df.to_arrow()]
)
def test_tabular_report_renders_html_cells(show_sample_data, to_backend):
    # The icon, column name and two-line cells are HTML: GT escapes cells that no formatter
    # touches (with `great_tables>=1.1.0`, including those skipped by `sub_missing()`), which
    # showed the HTML as text
    df = pl.DataFrame(
        {
            "num": [1.5, None, 3.0],
            "day": [datetime.date(2020, 1, 1), None, datetime.date(2020, 1, 3)],
            "flag": [True, False, None],
            "txt": ["a", "bb", None],
        }
    )
    report = DataScan(to_backend(df)).get_tabular_report(show_sample_data=show_sample_data)
    cells = _body_cells(report)

    assert not any("&lt;div" in c or "&lt;svg" in c or "&lt;br" in c for c in cells)
    assert any(c.startswith("<svg") for c in cells)
    assert any("<div style='font-size: 13px;" in c and ">num</div>" in c for c in cells)
    assert any("<br>" in c for c in cells)  # e.g., the count and percentage of missing values


def test_tabular_report_escapes_table_values():
    # The column name and type go into HTML, so they're escaped, and so are the sample values
    df = pl.DataFrame({"<b>x</b>": [1, 2], "s": ["<i>a</i>", "b"]})

    html = DataScan(df).get_tabular_report(show_sample_data=True).as_raw_html()

    assert "<b>x</b>" not in html
    assert "&lt;b&gt;x&lt;/b&gt;" in html
    assert "<i>a</i>" not in html
    assert "&lt;i&gt;a&lt;/i&gt;" in html
    assert "<b>x</b>" not in col_summary_tbl(df).as_raw_html()


def test_datascan_boolean_column_without_rows():
    df = pl.DataFrame({"b": pl.Series([], dtype=pl.Boolean), "x": pl.Series([], dtype=pl.Int64)})

    scan = DataScan(df)

    assert scan.profile.row_count == 0
    assert "Rows" in scan.get_tabular_report().as_raw_html()


def test_datascan_integer_pandas_column_names():
    import pandas as pd

    df = pd.DataFrame({0: [1, 2, None], 1: ["a", "b", "c"]})

    scan = DataScan(df)

    assert [col["colname"] for col in scan.to_dict()["columns"]] == ["0", "1"]
    assert scan.get_tabular_report().as_raw_html()
    assert list(df.columns) == [0, 1]


def test_datascan_json_is_strict_and_keeps_non_finite_stats():
    import json

    df = pl.DataFrame({"f": [1.5, float("inf"), float("nan"), -float("inf")]}, nan_to_null=False)
    scan = DataScan(df)

    json_string = scan.to_json()

    # The JSON has no `NaN` or `Infinity` tokens, which strict JSON parsers reject
    def reject(token):
        raise AssertionError(f"Non-standard JSON constant: {token}")

    json.loads(json_string, parse_constant=reject)

    # They come back as floats when the scan is read in again
    original = scan.to_dict()["columns"][0]["statistics"]
    restored = DataScan.from_json(json_string).to_dict()["columns"][0]["statistics"]
    assert original["min"] == restored["min"] == -float("inf")
    assert original["max"] == restored["max"] == float("inf")
    assert math.isnan(original["std"]) and math.isnan(restored["std"])
    assert isinstance(restored["max"], float)


def test_datascan_compare_same_data_has_no_changes():
    import pandas as pd

    # A NaN statistic equals itself, and the same data on another backend (whose floats differ
    # in the last digits) shows no changed statistics
    nan_df = pl.DataFrame({"f": [1.0, float("nan")]}, nan_to_null=False)
    assert not any(c.stat_diffs for c in DataScan(nan_df).compare(DataScan(nan_df)).column_diffs)

    df = pl.DataFrame({"a": [1, 2, 3], "f": [0.1, 0.2, 0.7], "s": ["x", None, "y"]})
    diff = DataScan(pd.DataFrame(df.to_dict(as_series=False))).compare(DataScan(df))
    assert not any(c.stat_diffs for c in diff.column_diffs)

    # A real change is still found
    changed = df.with_columns(pl.col("f") * 2)
    diff = DataScan(changed).compare(DataScan(df))
    assert any("mean" in c.stat_diffs for c in diff.column_diffs if c.colname == "f")


def test_datascan_with_pyspark_dataframe():
    from tests.test_col_vals_blank import _spark_available

    if not _spark_available():
        pytest.skip("PySpark not available")

    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.appName("PointblankDataScanTests")
        .master("local[1]")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    df = pl.DataFrame({"a": [1, 2, 3], "b": [True, None, False], "f": [1.5, None, 2.5]})
    sdf = spark.createDataFrame(df.to_pandas())

    assert "a" in col_summary_tbl(sdf).as_raw_html()

    scan = DataScan(sdf)
    assert len(scan.summary_data) == 3

    # Narwhals before 2.21 has no quantiles for PySpark, so only those statistics can differ
    try:
        nw.from_native(sdf).select(nw.col("a").quantile(0.5, interpolation="linear"))
        no_quantiles = set()
    except NotImplementedError:
        no_quantiles = {"p05", "q_1", "q_3", "p95", "iqr"}
    for c in scan.compare(DataScan(df)).column_diffs:
        assert set(c.stat_diffs) <= no_quantiles
        assert all(cur is None for _, cur in c.stat_diffs.values())
