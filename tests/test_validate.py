from __future__ import annotations

import base64
import pathlib
import warnings
import pprint
import sys
import re
import json
import os
from unittest.mock import patch, Mock
import pytest
import random
import itertools
import tempfile
import shutil
import subprocess
from pathlib import Path
from functools import partial
import contextlib
import datetime
from decimal import Decimal
from enum import Enum, IntEnum
from zoneinfo import ZoneInfo


# Module-level function for testing (can be pickled)
def multiply_column_by_20(df):
    """Test preprocessing function that can be pickled."""
    import narwhals as nw

    return df.with_columns(nw.col("a") * 20)


def _strip_report_nondeterminism(html_str: str) -> str:
    """Strip non-deterministic content (timestamps, durations, footers) from report HTML."""
    # Remove great-tables' default stylesheet, which changes between great-tables releases
    html_str = re.sub(r"<style>.*?</style>", "", html_str, count=1, flags=re.DOTALL)
    # Remove tfoot-based sourcenotes (great_tables < 0.22)
    html_str = re.sub(r'<tfoot class="gt_sourcenotes">.*?</tfoot>', "", html_str, flags=re.DOTALL)
    # Remove tr-based sourcenotes (great_tables >= 0.22)
    html_str = re.sub(r'<tr class="gt_sourcenotes">.*?</tr>', "", html_str, flags=re.DOTALL)
    # Replace timestamps (e.g., "2026-06-12 12:35:50 UTC")
    html_str = re.sub(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} UTC", "TIMESTAMP", html_str)
    # Replace durations (e.g., "< 1 s" or "2.5 s")
    html_str = re.sub(r"(?:<|&lt;)\s*\d+\s*s|\d+\.?\d*\s*s", "DURATION", html_str)
    return html_str


# StrEnum was introduced in Python 3.11, so we use regular Enum for compatibility
try:
    from enum import StrEnum
except ImportError:
    # For Python < 3.11, create a StrEnum-like class
    class StrEnum(str, Enum):
        pass


import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
from polars.testing import assert_frame_equal
import pytz
import ibis

# PySpark import with environment setup for cross-platform compatibility
import os

PYSPARK_AVAILABLE = False

# Allow skipping PySpark tests via environment variable (check first to avoid slow Spark init)
if os.environ.get("SKIP_PYSPARK_TESTS", "").lower() not in ("true", "1", "yes"):
    try:
        # Set Java home for compatibility if not already set
        if "JAVA_HOME" not in os.environ:
            # Try common Java locations across platforms
            java_paths = [
                "/Library/Java/JavaVirtualMachines/temurin-11.jdk/Contents/Home",  # macOS
                "/usr/lib/jvm/java-11-openjdk-amd64",  # Ubuntu/Debian
                "/usr/lib/jvm/java-11-openjdk",  # CentOS/RHEL
                "/usr/lib/jvm/default-java",  # Generic Ubuntu
            ]

            for java_path in java_paths:
                if os.path.exists(java_path):
                    os.environ["JAVA_HOME"] = java_path
                    break

        from pyspark.sql import SparkSession
        from pyspark.sql.types import (
            BooleanType,
            DoubleType,
            IntegerType,
            StringType,
            StructField,
            StructType,
        )
        import pyspark.sql.functions as F

        # Verify Spark can actually start (catches Netty/Java runtime errors)
        import sys

        _check = subprocess.run(
            [
                sys.executable,
                "-c",
                "from pyspark.sql import SparkSession; "
                "s = SparkSession.builder.appName('check').master('local[1]')"
                ".config('spark.ui.enabled','false').getOrCreate(); s.stop()",
            ],
            capture_output=True,
            timeout=30,
        )
        if _check.returncode == 0:
            PYSPARK_AVAILABLE = True

    except (ImportError, subprocess.TimeoutExpired, OSError):
        pass
SQLITE_AVAILABLE = True
if os.environ.get("SKIP_SQLITE_TESTS", "").lower() in ("true", "1", "yes"):
    SQLITE_AVAILABLE = False
PARQUET_AVAILABLE = True
if os.environ.get("SKIP_PARQUET_TESTS", "").lower() in ("true", "1", "yes"):
    PARQUET_AVAILABLE = False

from great_tables import vals
import great_tables as GT
import narwhals as nw
import narwhals.selectors as ncs

import pointblank as pb

from pointblank._constants import DATASETS, REPORTING_LANGUAGES
from pointblank.missing import MissingSpec
from pointblank.validate import (
    Actions,
    FinalActions,
    config,
    connect_to_table,
    get_action_metadata,
    get_column_count,
    get_data_path,
    get_row_count,
    get_validation_summary,
    global_config,
    load_dataset,
    missing_vals_tbl,
    PointblankConfig,
    preview,
    print_database_tables,
    read_file,
    Validate,
    write_file,
    _create_label_html,
    _create_table_time_html,
    _create_table_type_html,
    _create_thresholds_html,
    _fmt_lg,
    _format_single_float_with_gt,
    _format_single_integer_with_gt,
    _format_single_number_with_gt,
    _normalize_reporting_language,
    _prep_column_text,
    _process_action_str,
    _process_brief,
    _process_connection_string,
    _process_csv_input,
    _process_data,
    _process_github_url,
    _process_parquet_input,
    _process_title_text,
    _ValidationInfo,
    _apply_segments,
    _is_string_date,
    _is_string_datetime,
    _convert_string_to_date,
    _convert_string_to_datetime,
    _string_date_dttm_conversion,
    _transform_test_units,
    _validate_columns_subset,
    _validation_info_as_dict,
    _create_local_threshold_note_text,
    _create_text_col_pct_null,
)
from pointblank.thresholds import Thresholds
from pointblank.schema import Schema, _get_schema_validation_info
from pointblank.segments import seg_group, Segment
from pointblank.column import (
    col,
    starts_with,
    ends_with,
    contains,
    matches,
    everything,
    first_n,
    last_n,
    expr_col,
)
from pointblank.inspect import has_columns

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any


# PySpark helper functions
def get_spark_session() -> SparkSession:
    """Get or create a Spark session for testing."""
    if not PYSPARK_AVAILABLE:
        pytest.skip("PySpark not available")

    # Allow skipping PySpark tests in CI if needed
    if os.environ.get("SKIP_PYSPARK_TESTS", "").lower() in ("true", "1", "yes"):
        pytest.skip("PySpark tests disabled via SKIP_PYSPARK_TESTS environment variable")

    return (
        SparkSession.builder.appName("PointblankTests")
        .master("local[1]")  # Use single thread for CI stability
        .config("spark.ui.enabled", "false")
        .config("spark.sql.execution.arrow.pyspark.enabled", "false")
        .config(
            "spark.sql.adaptive.enabled", "false"
        )  # Disable adaptive query execution for deterministic tests
        .config("spark.sql.adaptive.coalescePartitions.enabled", "false")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.driver.memory", "1g")  # Limit memory usage for CI
        .config("spark.driver.maxResultSize", "512m")
        .config("spark.sql.shuffle.partitions", "2")  # Reduce partitions for small test data
        .getOrCreate()
    )


TEST_DATA_DIR = Path("tests") / "tbl_files"

TBL_LIST = [
    "tbl_pd",
    "tbl_pl",
    "tbl_duckdb",
]

if PARQUET_AVAILABLE:
    TBL_LIST.append("tbl_parquet")

if SQLITE_AVAILABLE:
    TBL_LIST.append("tbl_sqlite")

if PYSPARK_AVAILABLE:
    TBL_LIST.append("tbl_pyspark")

TBL_MISSING_LIST = [
    "tbl_missing_pd",
    "tbl_missing_pl",
    "tbl_missing_parquet",
    "tbl_missing_duckdb",
    "tbl_missing_sqlite",
]

if PYSPARK_AVAILABLE:
    TBL_MISSING_LIST.append("tbl_missing_pyspark")

TBL_DATES_TIMES_TEXT_LIST = [
    "tbl_dates_times_text_pd",
    "tbl_dates_times_text_pl",
    "tbl_dates_times_text_parquet",
    "tbl_dates_times_text_duckdb",
    "tbl_dates_times_text_sqlite",
]

if PYSPARK_AVAILABLE:
    TBL_DATES_TIMES_TEXT_LIST.append("tbl_dates_times_text_pyspark")

TBL_TRUE_DATES_TIMES_LIST = [
    "tbl_true_dates_times_pd",
    "tbl_true_dates_times_pl",
    "tbl_true_dates_times_duckdb",
]

if PYSPARK_AVAILABLE:
    TBL_TRUE_DATES_TIMES_LIST.append("tbl_true_dates_times_pyspark")


@pytest.fixture
def tbl_pd():
    return pd.DataFrame({"x": [1, 2, 3, 4], "y": [4, 5, 6, 7], "z": [8, 8, 8, 8]})


@pytest.fixture
def tbl_missing_pd():
    return pd.DataFrame({"x": [1, 2, pd.NA, 4], "y": [4, pd.NA, 6, 7], "z": [8, pd.NA, 8, 8]})


@pytest.fixture
def tbl_dates_times_text_pd():
    return pd.DataFrame(
        {
            "date": ["2021-01-01", "2021-02-01", pd.NA],
            "dttm": ["2021-01-01 00:00:00", pd.NA, "2021-02-01 00:00:00"],
            "text": [pd.NA, "5-egh-163", "8-kdg-938"],
        }
    )


@pytest.fixture
def tbl_true_dates_times_pd() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "date_1": pd.to_datetime(["2021-01-01", "2021-02-01"]),
            "date_2": pd.to_datetime(["2021-02-01", "2021-03-01"]),
            "dttm_1": pd.to_datetime(["2021-01-01 02:30:00", "2021-02-01 02:30:00"]),
            "dttm_2": pd.to_datetime(["2021-02-01 03:30:00", "2021-03-01 03:30:00"]),
        }
    )

    df["date_1"] = df["date_1"].dt.date
    df["date_2"] = df["date_2"].dt.date

    return df


@pytest.fixture
def tbl_pl() -> pl.DataFrame:
    return pl.DataFrame({"x": [1, 2, 3, 4], "y": [4, 5, 6, 7], "z": [8, 8, 8, 8]})


@pytest.fixture
def tbl_missing_pl() -> pl.DataFrame:
    return pl.DataFrame({"x": [1, 2, None, 4], "y": [4, None, 6, 7], "z": [8, None, 8, 8]})


@pytest.fixture
def tbl_dates_times_text_pl():
    return pl.DataFrame(
        {
            "date": ["2021-01-01", "2021-02-01", None],
            "dttm": ["2021-01-01 00:00:00", None, "2021-02-01 00:00:00"],
            "text": [None, "5-egh-163", "8-kdg-938"],
        }
    )


@pytest.fixture
def tbl_true_dates_times_pl():
    pl_df = pl.DataFrame(
        {
            "date_1": ["2021-01-01", "2021-02-01"],
            "date_2": ["2021-02-01", "2021-03-01"],
            "dttm_1": ["2021-01-01 02:30:00", "2021-02-01 02:30:00"],
            "dttm_2": ["2021-02-01 03:30:00", "2021-03-01 03:30:00"],
        }
    )

    return pl_df.with_columns(
        [
            pl.col("date_1").str.to_date(),
            pl.col("date_2").str.to_date(),
            pl.col("dttm_1").str.to_datetime(),
            pl.col("dttm_2").str.to_datetime(),
        ]
    )


@pytest.fixture
def tbl_parquet() -> Table:
    file_path = pathlib.Path.cwd() / "tests" / "tbl_files" / "tbl_xyz.parquet"
    return ibis.read_parquet(file_path)


@pytest.fixture
def tbl_missing_parquet() -> Table:
    file_path = pathlib.Path.cwd() / "tests" / "tbl_files" / "tbl_xyz_missing.parquet"
    return ibis.read_parquet(file_path)


@pytest.fixture
def tbl_dates_times_text_parquet() -> Table:
    file_path = pathlib.Path.cwd() / "tests" / "tbl_files" / "tbl_dates_times_text.parquet"
    return ibis.read_parquet(file_path)


@pytest.fixture
def tbl_duckdb(tmp_path: Path) -> Table:
    file_path = pathlib.Path.cwd() / "tests" / "tbl_files" / "tbl_xyz.ddb"
    # Use pytest's `tmp_path` (not a `TemporaryDirectory()` that's removed on return) since
    # the returned table keeps the DuckDB file open, which prevents deletion on Windows
    fpath: Path = tmp_path / "tab.ddb"
    shutil.copy(file_path, fpath)
    return ibis.connect(f"duckdb://{fpath!s}").table("tbl_xyz")


@pytest.fixture
def tbl_missing_duckdb(tmp_path: Path) -> Table:
    file_path = pathlib.Path.cwd() / "tests" / "tbl_files" / "tbl_xyz_missing.ddb"
    # Use pytest's `tmp_path` (not a `TemporaryDirectory()` that's removed on return) since
    # the returned table keeps the DuckDB file open, which prevents deletion on Windows
    fpath: Path = tmp_path / "tab_missing.ddb"
    shutil.copy(file_path, fpath)
    return ibis.connect(f"duckdb://{fpath!s}").table("tbl_xyz_missing")


@pytest.fixture
def tbl_dates_times_text_duckdb(tmp_path: Path) -> Table:
    file_path = pathlib.Path.cwd() / "tests" / "tbl_files" / "tbl_dates_times_text.ddb"
    # Use pytest's `tmp_path` (not a `TemporaryDirectory()` that's removed on return) since
    # the returned table keeps the DuckDB file open, which prevents deletion on Windows
    fpath: Path = tmp_path / "tbl_dates_times_text.ddb"
    shutil.copy(file_path, fpath)
    return ibis.connect(f"duckdb://{fpath!s}").table("tbl_dates_times_text")


@pytest.fixture
def tbl_true_dates_times_duckdb(tmp_path: Path) -> Table:
    file_path = pathlib.Path.cwd() / "tests" / "tbl_files" / "tbl_true_dates_times.ddb"
    # Use pytest's `tmp_path` (not a `TemporaryDirectory()` that's removed on return) since
    # the returned table keeps the DuckDB file open, which prevents deletion on Windows
    fpath: Path = tmp_path / "tbl_true_dates_times.ddb"
    shutil.copy(file_path, fpath)
    return ibis.connect(f"duckdb://{fpath!s}").table("tbl_true_dates_times")


@pytest.fixture
def tbl_sqlite():
    file_path = pathlib.Path.cwd() / "tests" / "tbl_files" / "tbl_xyz.sqlite"
    return ibis.sqlite.connect(file_path).table("tbl_xyz")


@pytest.fixture
def tbl_missing_sqlite():
    file_path = pathlib.Path.cwd() / "tests" / "tbl_files" / "tbl_xyz_missing.sqlite"
    return ibis.sqlite.connect(file_path).table("tbl_xyz_missing")


@pytest.fixture
def tbl_dates_times_text_sqlite():
    file_path = pathlib.Path.cwd() / "tests" / "tbl_files" / "tbl_dates_times_text.sqlite"
    return ibis.sqlite.connect(file_path).table("tbl_dates_times_text")


@pytest.fixture
def tbl_pl_variable_names():
    return pl.DataFrame(
        {
            "word": ["apple", "banana"],
            "low_numbers": [1, 2],
            "high_numbers": [13500, 95000],
            "low_floats": [41.6, 41.2],
            "high_floats": [41.6, 41.2],
            "superhigh_floats": [23453.23, 32453532.33],
            "date": ["2021-01-01", "2021-01-02"],
            "datetime": ["2021-01-01 00:00:00", "2021-01-02 00:00:00"],
            "bools": [True, False],
        }
    )


@pytest.fixture
def tbl_pd_variable_names():
    return pd.DataFrame(
        {
            "word": ["apple", "banana"],
            "low_numbers": [1, 2],
            "high_numbers": [13500, 95000],
            "low_floats": [41.6, 41.2],
            "high_floats": [41.6, 41.2],
            "superhigh_floats": [23453.23, 32453532.33],
            "date": ["2021-01-01", "2021-01-02"],
            "datetime": ["2021-01-01 00:00:00", "2021-01-02 00:00:00"],
            "bools": [True, False],
        }
    )


@pytest.fixture
def tbl_memtable_variable_names() -> Table:
    return ibis.memtable(
        pd.DataFrame(
            {
                "word": ["apple", "banana"],
                "low_numbers": [1, 2],
                "high_numbers": [13500, 95000],
                "low_floats": [41.6, 41.2],
                "high_floats": [41.6, 41.2],
                "superhigh_floats": [23453.23, 32453532.33],
                "date": ["2021-01-01", "2021-01-02"],
                "datetime": ["2021-01-01 00:00:00", "2021-01-02 00:00:00"],
                "bools": [True, False],
            }
        )
    )


@pytest.fixture
def tbl_schema_tests():
    return pl.DataFrame(
        {
            "a": ["apple", "banana", "cherry", "date"],
            "b": [1, 6, 3, 5],
            "c": [1.1, 2.2, 3.3, 4.4],
        }
    )


# PySpark fixtures
@pytest.fixture
def tbl_pyspark():
    """Basic PySpark DataFrame fixture matching tbl_pd structure."""
    if not PYSPARK_AVAILABLE:
        pytest.skip("PySpark not available")

    spark = get_spark_session()
    data = [(1, 4, 8), (2, 5, 8), (3, 6, 8), (4, 7, 8)]
    columns = ["x", "y", "z"]
    return spark.createDataFrame(data, columns)


@pytest.fixture
def tbl_missing_pyspark():
    """PySpark DataFrame fixture with missing values matching tbl_missing_pd structure."""
    if not PYSPARK_AVAILABLE:
        pytest.skip("PySpark not available")

    spark = get_spark_session()
    data = [(1, 4, 8), (2, None, None), (None, 6, 8), (4, 7, 8)]
    columns = ["x", "y", "z"]
    return spark.createDataFrame(data, columns)


@pytest.fixture
def tbl_dates_times_text_pyspark():
    """PySpark DataFrame fixture with dates, times, and text matching tbl_dates_times_text_pd structure."""
    if not PYSPARK_AVAILABLE:
        pytest.skip("PySpark not available")

    spark = get_spark_session()
    data = [
        ("2021-01-01", "2021-01-01 00:00:00", None),
        ("2021-02-01", None, "5-egh-163"),
        (None, "2021-02-01 00:00:00", "8-kdg-938"),
    ]
    columns = ["date", "dttm", "text"]
    return spark.createDataFrame(data, columns)


@pytest.fixture
def tbl_true_dates_times_pyspark():
    """PySpark DataFrame fixture with proper datetime types matching tbl_true_dates_times_pd structure."""
    if not PYSPARK_AVAILABLE:
        pytest.skip("PySpark not available")

    spark = get_spark_session()

    # Create DataFrame with string dates/times first
    data = [
        ("2021-01-01", "2021-02-01", "2021-01-01 02:30:00", "2021-02-01 03:30:00"),
        ("2021-02-01", "2021-03-01", "2021-02-01 02:30:00", "2021-03-01 03:30:00"),
    ]
    columns = ["date_1", "date_2", "dttm_1", "dttm_2"]
    df = spark.createDataFrame(data, columns)

    # Convert to proper date and datetime types
    df = (
        df.withColumn("date_1", F.to_date(F.col("date_1"), "yyyy-MM-dd"))
        .withColumn("date_2", F.to_date(F.col("date_2"), "yyyy-MM-dd"))
        .withColumn("dttm_1", F.to_timestamp(F.col("dttm_1"), "yyyy-MM-dd HH:mm:ss"))
        .withColumn("dttm_2", F.to_timestamp(F.col("dttm_2"), "yyyy-MM-dd HH:mm:ss"))
    )

    return df


def test_normalize_reporting_language() -> None:
    assert _normalize_reporting_language(lang=None) == "en"
    assert _normalize_reporting_language(lang="en") == "en"
    assert _normalize_reporting_language(lang="IT") == "it"

    # Raise if `lang` value is invalid
    with pytest.raises(ValueError):
        _normalize_reporting_language(lang="invalid")
        _normalize_reporting_language(lang="fr-CA")


def test_validate_class() -> None:
    validate = Validate(tbl_pd)

    assert validate.data == tbl_pd
    assert validate.tbl_name is None
    assert validate.label is None
    assert validate.thresholds == Thresholds()
    assert validate.actions is None
    assert validate.lang == "en"
    assert validate.locale == "en"
    assert validate.time_start is None
    assert validate.time_end is None
    assert validate.validation_info == []


def test_validate_class_lang_locale() -> None:
    validate_1 = Validate(tbl_pd, lang="fr", locale="fr-CA")

    assert validate_1.lang == "fr"
    assert validate_1.locale == "fr-CA"

    validate_2 = Validate(tbl_pd, lang="de", locale=None)

    assert validate_2.lang == "de"
    assert validate_2.locale == "de"

    # Raise if `lang` value is invalid
    with pytest.raises(ValueError):
        Validate(tbl_pd, lang="invalid")


def test_validate_class_governance_params() -> None:
    """Test the governance parameters: owner, consumers, version."""
    # Test with all governance parameters
    validate = Validate(
        tbl_pd,
        owner="data-platform-team",
        consumers=["ml-team", "analytics"],
        version="2.1.0",
    )

    assert validate.owner == "data-platform-team"
    assert validate.consumers == ["ml-team", "analytics"]
    assert validate.version == "2.1.0"

    # Test with single consumer string (should be converted to list)
    validate_single_consumer = Validate(
        tbl_pd,
        consumers="ml-team",
    )
    assert validate_single_consumer.consumers == ["ml-team"]

    # Test with None values (defaults)
    validate_defaults = Validate(tbl_pd)
    assert validate_defaults.owner is None
    assert validate_defaults.consumers is None
    assert validate_defaults.version is None

    # Test invalid owner type
    with pytest.raises(TypeError, match="owner="):
        Validate(tbl_pd, owner=123)

    # Test invalid consumers type
    with pytest.raises(TypeError, match="consumers="):
        Validate(tbl_pd, consumers=123)

    # Test invalid consumers list with non-string elements
    with pytest.raises(TypeError, match="consumers="):
        Validate(tbl_pd, consumers=["ml-team", 123])

    # Test invalid version type
    with pytest.raises(TypeError, match="version="):
        Validate(tbl_pd, version=1.0)


def test_validate_governance_params_in_report(tbl_pd) -> None:
    """Test that governance metadata is displayed in the validation report."""
    validate = (
        Validate(
            tbl_pd,
            owner="data-platform-team",
            consumers=["ml-team", "analytics"],
            version="2.1.0",
        )
        .col_vals_gt(columns="x", value=0)
        .interrogate()
    )

    # Get the tabular report HTML
    report = validate.get_tabular_report()
    report_html = report.as_raw_html()

    # Check that governance metadata appears in the report
    assert "data-platform-team" in report_html
    assert "ml-team" in report_html
    assert "analytics" in report_html
    assert "2.1.0" in report_html
    assert "Owner:" in report_html
    assert "Consumers:" in report_html
    assert "Version:" in report_html


def test_validate_governance_params_not_in_report_when_none(tbl_pd) -> None:
    """Test that governance metadata is not displayed when all values are None."""
    validate = Validate(tbl_pd).col_vals_gt(columns="x", value=0).interrogate()

    # Get the tabular report HTML
    report = validate.get_tabular_report()
    report_html = report.as_raw_html()

    # Check that governance labels don't appear when no metadata is set
    assert "Owner:" not in report_html
    assert "Consumers:" not in report_html
    assert "Version:" not in report_html


@pytest.mark.parametrize(
    "data",
    (
        pl.from_dict({"foo": [1, 2, None], "bar": ["winston", "cat", None]}).to_pandas(),
        pl.from_dict({"foo": [1, 2, None], "bar": ["winston", "cat", None]}),
        ibis.memtable(pl.from_dict({"foo": [1, 2, None], "bar": ["winston", "cat", None]})),
    ),
)
def test_null_vals_in_set(data: Any) -> None:
    validate = (
        Validate(data)
        .col_vals_in_set(columns="foo", set=[1, 2, None])
        .col_vals_in_set(columns="bar", set=["winston", "cat", None])
        .interrogate()
    )

    validate.assert_passing()

    validate = Validate(data).col_vals_in_set(columns="foo", set=[1, 2]).interrogate()

    with pytest.raises(AssertionError):
        validate.assert_passing()


def test_validation_info() -> None:
    v = _ValidationInfo(
        i=1,
        i_o=1,
        step_id="col_vals_gt",
        sha1="a",
        assertion_type="col_vals_gt",
        column="x",
        values=0,
        inclusive=True,
        na_pass=False,
        pre=None,
        segments=None,
        thresholds=Thresholds(),
        actions=None,
        label=None,
        brief=None,
        autobrief=None,
        active=True,
        eval_error=False,
        all_passed=True,
        n=4,
        n_passed=4,
        n_failed=0,
        f_passed=1.0,
        f_failed=0.0,
        warning=None,
        error=None,
        critical=None,
        failure_text=None,
        tbl_checked=None,
        extract=None,
        val_info=None,
        time_processed="2021-08-01T00:00:00",
        proc_duration_s=0.0,
    )

    assert v.i == 1
    assert v.i_o == 1
    assert v.step_id == "col_vals_gt"
    assert v.sha1 == "a"
    assert v.assertion_type == "col_vals_gt"
    assert v.column == "x"
    assert v.values == 0
    assert v.inclusive is True
    assert v.na_pass is False
    assert v.pre is None
    assert v.segments is None
    assert v.thresholds == Thresholds()
    assert v.actions is None
    assert v.label is None
    assert v.brief is None
    assert v.autobrief is None
    assert v.active is True
    assert v.eval_error is False
    assert v.all_passed is True
    assert v.n == 4
    assert v.n_passed == 4
    assert v.n_failed == 0
    assert v.f_passed == 1.0
    assert v.f_failed == 0.0
    assert v.warning is None
    assert v.error is None
    assert v.critical is None
    assert v.failure_text is None
    assert v.tbl_checked is None
    assert v.extract is None
    assert v.val_info is None

    assert isinstance(v.time_processed, str)
    assert isinstance(v.proc_duration_s, float)


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_col_vals_all_passing(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    v = Validate(tbl).col_vals_gt(columns="x", value=0).interrogate()

    if tbl_fixture not in ["tbl_parquet", "tbl_duckdb", "tbl_sqlite", "tbl_pyspark"]:
        assert v.data.shape == (4, 3)
        assert str(v.data["x"].dtype).lower() == "int64"
        assert str(v.data["y"].dtype).lower() == "int64"
        assert str(v.data["z"].dtype).lower() == "int64"

    # There is a single validation check entry in the `validation_info` attribute
    assert len(v.validation_info) == 1

    # The single step had no failing test units so the `all_passed` attribute is `True`
    assert v.all_passed()

    # Test other validation types for all passing behavior in single steps
    assert Validate(tbl).col_vals_lt(columns="x", value=5).interrogate().all_passed()
    assert Validate(tbl).col_vals_eq(columns="z", value=8).interrogate().all_passed()
    assert Validate(tbl).col_vals_ge(columns="x", value=1).interrogate().all_passed()
    assert Validate(tbl).col_vals_le(columns="x", value=4).interrogate().all_passed()
    assert Validate(tbl).col_vals_between(columns="x", left=0, right=5).interrogate().all_passed()
    assert Validate(tbl).col_vals_outside(columns="x", left=-5, right=0).interrogate().all_passed()
    assert (
        Validate(tbl).col_vals_in_set(columns="x", set=[1, 2, 3, 4, 5]).interrogate().all_passed()
    )
    assert Validate(tbl).col_vals_not_in_set(columns="x", set=[5, 6, 7]).interrogate().all_passed()


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_plan_and_interrogation(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    # Create a validation plan
    v = Validate(tbl).col_vals_gt(columns="x", value=0)

    # A single validation step was added to the plan so `validation_info` has a single entry
    assert len(v.validation_info) == 1

    # Extract the `validation_info` object to check its attributes
    val_info = v.validation_info[0]

    assert [
        attr
        for attr in val_info.__dict__.keys()
        if not attr.startswith("__") and not attr.endswith("__")
    ] == [
        "i",
        "i_o",
        "step_id",
        "sha1",
        "assertion_type",
        "column",
        "column_spec",
        "values",
        "inclusive",
        "na_pass",
        "missing",
        "pre",
        "segments",
        "segments_spec",
        "thresholds",
        "actions",
        "label",
        "brief",
        "brief_spec",
        "autobrief",
        "dimension",
        "active",
        "active_spec",
        "expr_source",
        "eval_error",
        "all_passed",
        "n",
        "n_passed",
        "n_failed",
        "f_passed",
        "f_failed",
        "warning",
        "error",
        "critical",
        "failure_text",
        "tbl_checked",
        "row_index_map",
        "field_columns",
        "extract",
        "val_info",
        "time_processed",
        "proc_duration_s",
        "notes",
        "measure",
        "measure_key",
        "baseline",
        "trend",
    ]

    # Check the attributes of the `validation_info` object
    assert val_info.i is None
    assert val_info.i_o == 1
    assert val_info.assertion_type == "col_vals_gt"
    assert val_info.column == "x"
    assert val_info.column_spec is None
    assert val_info.values == 0
    assert val_info.na_pass is False
    assert val_info.thresholds == Thresholds()
    assert val_info.actions is None
    assert val_info.label is None
    assert val_info.brief is None
    assert val_info.brief_spec is None
    assert val_info.autobrief is None
    assert val_info.active is True
    assert val_info.active_spec is None
    assert val_info.eval_error is None
    assert val_info.all_passed is None
    assert val_info.n is None
    assert val_info.n_passed is None
    assert val_info.n_failed is None
    assert val_info.f_passed is None
    assert val_info.f_failed is None
    assert val_info.warning is None
    assert val_info.error is None
    assert val_info.critical is None
    assert val_info.failure_text is None
    assert val_info.tbl_checked is None
    assert val_info.row_index_map is None
    assert val_info.extract is None
    assert val_info.val_info is None
    assert val_info.time_processed is None
    assert val_info.proc_duration_s is None
    assert val_info.notes is None

    # Interrogate the validation plan
    v_int = v.interrogate()

    # The length of the validation info list is still 1
    assert len(v_int.validation_info) == 1

    # Extract the validation info object to check its attributes
    val_info_int = v.validation_info[0]

    # The attribute names of `validation_info` object are the same as before
    assert [
        attr
        for attr in val_info_int.__dict__.keys()
        if not attr.startswith("__") and not attr.endswith("__")
    ] == [
        "i",
        "i_o",
        "step_id",
        "sha1",
        "assertion_type",
        "column",
        "column_spec",
        "values",
        "inclusive",
        "na_pass",
        "missing",
        "pre",
        "segments",
        "segments_spec",
        "thresholds",
        "actions",
        "label",
        "brief",
        "brief_spec",
        "autobrief",
        "dimension",
        "active",
        "active_spec",
        "expr_source",
        "eval_error",
        "all_passed",
        "n",
        "n_passed",
        "n_failed",
        "f_passed",
        "f_failed",
        "warning",
        "error",
        "critical",
        "failure_text",
        "tbl_checked",
        "row_index_map",
        "field_columns",
        "extract",
        "val_info",
        "time_processed",
        "proc_duration_s",
        "notes",
        "measure",
        "measure_key",
        "baseline",
        "trend",
    ]

    # Check the attributes of the `validation_info` object
    assert val_info.i == 1
    assert val_info.assertion_type == "col_vals_gt"
    assert val_info.column == "x"
    assert val_info.values == 0
    assert val_info.na_pass is False
    assert val_info.pre is None
    assert val_info.segments is None
    assert val_info.thresholds == Thresholds()
    assert val_info.actions is None
    assert val_info.label is None
    assert val_info.brief is None
    assert val_info.brief_spec is None
    assert val_info.autobrief is not None
    assert val_info.active is True
    assert val_info.active_spec is True
    assert val_info.eval_error is None
    assert val_info.all_passed is True
    assert val_info.n == 4
    assert val_info.n_passed == 4
    assert val_info.n_failed == 0
    assert val_info.f_passed == 1.0
    assert val_info.f_failed == 0.0
    assert val_info.warning is None
    assert val_info.error is None
    assert val_info.critical is None
    assert val_info.failure_text is None
    assert val_info.tbl_checked is not None
    assert val_info.val_info is None
    assert isinstance(val_info.time_processed, str)
    assert val_info.proc_duration_s > 0.0
    assert val_info.notes is None


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_attr_getters(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    v = Validate(tbl).col_vals_gt(columns="x", value=0).interrogate()

    # Get the total number of test units as a dictionary
    n_dict = v.n()
    assert len(n_dict) == 1
    assert n_dict.keys() == {1}
    assert n_dict[1] == 4

    # Get the number of passing test units
    n_passed_dict = v.n_passed()
    assert len(n_passed_dict) == 1
    assert n_passed_dict.keys() == {1}
    assert n_passed_dict[1] == 4

    # Get the number of failing test units
    n_failed_dict = v.n_failed()
    assert len(n_failed_dict) == 1
    assert n_failed_dict.keys() == {1}
    assert n_failed_dict[1] == 0

    # Get the fraction of passing test units
    f_passed_dict = v.f_passed()
    assert len(f_passed_dict) == 1
    assert f_passed_dict.keys() == {1}
    assert f_passed_dict[1] == 1.0

    # Get the fraction of failing test units
    f_failed_dict = v.f_failed()
    assert len(f_failed_dict) == 1
    assert f_failed_dict.keys() == {1}
    assert f_failed_dict[1] == 0.0

    # Get the 'warning' status
    warning_dict = v.warning()
    assert len(warning_dict) == 1
    assert warning_dict.keys() == {1}
    assert warning_dict[1] is None

    # Get the 'error' status
    error_dict = v.error()
    assert len(error_dict) == 1
    assert error_dict.keys() == {1}
    assert error_dict[1] is None

    # Get the 'critical' status
    critical_dict = v.critical()
    assert len(critical_dict) == 1
    assert critical_dict.keys() == {1}
    assert critical_dict[1] is None


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_attr_getters_no_dict(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    v = Validate(tbl).col_vals_gt(columns="x", value=0).interrogate()

    # Get the total number of test units as a dictionary
    n_val = v.n(i=1, scalar=True)
    assert n_val == 4

    # Get the number of passing test units
    n_passed_val = v.n_passed(i=1, scalar=True)
    assert n_passed_val == 4

    # Get the number of failing test units
    n_failed_val = v.n_failed(i=1, scalar=True)
    assert n_failed_val == 0

    # Get the fraction of passing test units
    f_passed_val = v.f_passed(i=1, scalar=True)
    assert f_passed_val == 1.0

    # Get the fraction of failing test units
    f_failed_val = v.f_failed(i=1, scalar=True)
    assert f_failed_val == 0.0

    # Get the 'warning' status
    warning_val = v.warning(i=1, scalar=True)
    assert warning_val is None

    # Get the 'error' status
    error_val = v.error(i=1, scalar=True)
    assert error_val is None

    # Get the 'critical' status
    critical_val = v.critical(i=1, scalar=True)
    assert critical_val is None


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_get_json_report(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    v = Validate(tbl).col_vals_gt(columns="x", value=0).interrogate()

    assert v.get_json_report() != v.get_json_report(
        exclude_fields=["time_processed", "proc_duration_s"]
    )

    # A ValueError is raised when `use_fields=` includes invalid fields
    with pytest.raises(ValueError):
        v.get_json_report(use_fields=["invalid_field"])

    # A ValueError is raised when `exclude_fields=` includes invalid fields
    with pytest.raises(ValueError):
        v.get_json_report(exclude_fields=["invalid_field"])

    # A ValueError is raised `use_fields=` and `exclude_fields=` are both provided
    with pytest.raises(ValueError):
        v.get_json_report(use_fields=["i"], exclude_fields=["i_o"])


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_report_interrogate_snap(request, tbl_fixture, snapshot) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    report = (
        Validate(tbl)
        .col_vals_gt(columns="x", value=0)
        .interrogate()
        .get_json_report(exclude_fields=["time_processed", "proc_duration_s"])
    )

    # Use the snapshot fixture to create and save the snapshot
    snapshot.assert_match(report, "validation_report.json")


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_report_no_interrogate_snap(request, tbl_fixture, snapshot) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    report = (
        Validate(tbl)
        .col_vals_gt(columns="x", value=0)
        .get_json_report(exclude_fields=["time_processed", "proc_duration_s"])
    )

    # Use the snapshot fixture to create and save the snapshot
    snapshot.assert_match(report, "validation_report.json")


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_report_use_fields_snap(request, tbl_fixture, snapshot) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    report = (
        Validate(tbl)
        .col_vals_gt(columns="x", value=0)
        .get_json_report(
            use_fields=[
                "i",
                "assertion_type",
                "all_passed",
                "n",
                "f_passed",
                "f_failed",
            ]
        )
    )

    # Use the snapshot fixture to create and save the snapshot
    snapshot.assert_match(report, "validation_report.json")


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_report_json_no_steps(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    assert Validate(tbl).get_json_report() == "[]"
    assert Validate(tbl).interrogate().get_json_report() == "[]"


@pytest.mark.parametrize("lang", REPORTING_LANGUAGES)
def test_validation_langs_all_working(lang) -> None:
    validation = (
        Validate(
            data=load_dataset(dataset="small_table", tbl_type="polars"),
            thresholds=Thresholds(warning=1, error=0.10, critical=0.15),
            brief=True,
            lang=lang,
        )
        .col_vals_lt(columns="c", value=0)
        .col_vals_eq(columns="a", value=3)
        .col_vals_ne(columns="c", value=10)
        .col_vals_le(columns="a", value=7)
        .col_vals_ge(columns="d", value=500, na_pass=True)
        .col_vals_between(columns="c", left=0, right=5, na_pass=True)
        .col_vals_outside(columns="a", left=0, right=9, inclusive=(False, True))
        .col_vals_eq(columns="a", value=1)
        .col_vals_in_set(columns="f", set=["lows", "mids", "highs"])
        .col_vals_not_in_set(columns="f", set=["low", "mid", "high"])
        .col_vals_null(columns="c")
        .col_vals_not_null(columns="c")
        .col_vals_regex(columns="f", pattern=r"[0-9]-[a-z]{3}-[0-9]{3}")
        .col_exists(columns="z")
        .rows_distinct()
        .rows_distinct(columns_subset=["a", "b", "c"])
        .rows_complete()
        .rows_complete(columns_subset=["a", "b", "c"])
        .col_count_match(count=14)
        .row_count_match(count=20)
        .conjointly(
            lambda df: expr_col("d") > expr_col("a"),
            lambda df: expr_col("a") > 0,
            lambda df: expr_col("a") + expr_col("d") < 12000,
        )
        .specially(expr=lambda: [True, True])
        .interrogate()
    )

    assert isinstance(validation.get_tabular_report(), GT.GT)


def test_expectation_texts_differ_from_failure_texts() -> None:
    from pointblank._constants_translations import EXPECT_FAIL_TEXT

    # A step's brief (the expectation) mustn't be the text for its failure, in any language
    same = [
        (key, lang)
        for key, texts in EXPECT_FAIL_TEXT.items()
        if key.endswith("_expectation_text")
        for lang, text in texts.items()
        if EXPECT_FAIL_TEXT.get(key.replace("_expectation_text", "_failure_text"), {}).get(lang)
        == text
    ]

    assert same == []


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_check_column_input(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    # Raise a ValueError when `columns=` is not a string
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_gt(columns=9, value=0)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_lt(columns=9, value=0)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_eq(columns=9, value=0)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_ne(columns=9, value=0)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_ge(columns=9, value=0)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_le(columns=9, value=0)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_between(columns=9, left=0, right=5)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_outside(columns=9, left=-5, right=0)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_in_set(columns=9, set=[1, 2, 3, 4, 5])
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_not_in_set(columns=9, set=[5, 6, 7])
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_null(columns=9)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_not_null(columns=9)
    with pytest.raises(ValueError):
        Validate(tbl).col_exists(columns=9)


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_check_column_input_with_col(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    # Check that using `col(column_name)` in `columns=` is allowed and doesn't raise an error
    Validate(tbl).col_vals_gt(columns=col("x"), value=0).interrogate()
    Validate(tbl).col_vals_lt(columns=col("x"), value=0).interrogate()
    Validate(tbl).col_vals_eq(columns=col("x"), value=0).interrogate()
    Validate(tbl).col_vals_ne(columns=col("x"), value=0).interrogate()
    Validate(tbl).col_vals_ge(columns=col("x"), value=0).interrogate()
    Validate(tbl).col_vals_le(columns=col("x"), value=0).interrogate()
    Validate(tbl).col_vals_between(columns=col("x"), left=0, right=5).interrogate()
    Validate(tbl).col_vals_outside(columns=col("x"), left=-5, right=0).interrogate()
    Validate(tbl).col_vals_in_set(columns=col("x"), set=[1, 2, 3, 4, 5]).interrogate()
    Validate(tbl).col_vals_not_in_set(columns=col("x"), set=[5, 6, 7]).interrogate()
    Validate(tbl).col_vals_null(columns=col("x")).interrogate()
    Validate(tbl).col_vals_not_null(columns=col("x")).interrogate()
    Validate(tbl).col_exists(columns=col("x")).interrogate()


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_check_na_pass_input(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    # Raise a ValueError when `na_pass=` is not a boolean
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_gt(columns="x", value=0, na_pass=9)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_lt(columns="x", value=0, na_pass=9)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_eq(columns="x", value=0, na_pass=9)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_ne(columns="x", value=0, na_pass=9)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_ge(columns="x", value=0, na_pass=9)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_le(columns="x", value=0, na_pass=9)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_between(columns="x", left=0, right=5, na_pass=9)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_outside(columns="x", left=-5, right=0, na_pass=9)


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_check_thresholds_input(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    # Check that allowed forms for `thresholds=` don't raise an error
    Validate(tbl).col_vals_gt(columns="x", value=0, thresholds=1)
    Validate(tbl).col_vals_gt(columns="x", value=0, thresholds=0.1)
    Validate(tbl).col_vals_gt(columns="x", value=0, thresholds=(0.1))
    Validate(tbl).col_vals_gt(columns="x", value=0, thresholds=(0.1, 0.2))
    Validate(tbl).col_vals_gt(columns="x", value=0, thresholds=(0.1, 0.2, 0.3))
    Validate(tbl).col_vals_gt(columns="x", value=0, thresholds=(0.1, 2, 0.3))
    Validate(tbl).col_vals_gt(columns="x", value=0, thresholds=(1))
    Validate(tbl).col_vals_gt(columns="x", value=0, thresholds=(1, 2))
    Validate(tbl).col_vals_gt(columns="x", value=0, thresholds=(1, 3, 4))
    Validate(tbl).col_vals_gt(columns="x", value=0, thresholds=(1, 0.3, 4))
    Validate(tbl).col_vals_gt(columns="x", value=0, thresholds={"warning": 0.1})
    Validate(tbl).col_vals_gt(columns="x", value=0, thresholds={"error": 0.1})
    Validate(tbl).col_vals_gt(columns="x", value=0, thresholds={"critical": 0.1})
    Validate(tbl).col_vals_gt(columns="x", value=0, thresholds={"warning": 0.05, "critical": 0.1})
    Validate(tbl).col_vals_gt(columns="x", value=0, thresholds=Thresholds())
    Validate(tbl).col_vals_gt(
        columns="x", value=0, thresholds=Thresholds(warning=0.1, error=0.2, critical=0.3)
    )
    Validate(tbl).col_vals_gt(
        columns="x", value=0, thresholds=Thresholds(warning=1, error=2, critical=3)
    )

    # Raise a ValueError when `thresholds=` is not one of the allowed types
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_gt(columns="x", value=0, thresholds="invalid")
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_gt(columns="x", value=0, thresholds=[1, 2, 3])
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_gt(columns="x", value=0, thresholds=-2)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_gt(columns="x", value=0, thresholds=(1, 2, 3, 4))
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_gt(columns="x", value=0, thresholds=())
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_gt(columns="x", value=0, thresholds=(1, -2))
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_gt(columns="x", value=0, thresholds=(1, [2], 3))
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_gt(
            columns="x", value=0, thresholds={"warnings": 0.05, "critical": 0.1}
        )
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_gt(
            columns="x", value=0, thresholds={"warning": 0.05, "critical": -0.1}
        )
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_gt(
            columns="x", value=0, thresholds={"warning": "invalid", "critical": 3}
        )


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_check_active_input(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    # Raise a ValueError when `active=` is not a boolean
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_gt(columns="x", value=0, active=9)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_lt(columns="x", value=0, active=9)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_eq(columns="x", value=0, active=9)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_ne(columns="x", value=0, active=9)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_ge(columns="x", value=0, active=9)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_le(columns="x", value=0, active=9)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_between(columns="x", left=0, right=5, active=9)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_outside(columns="x", left=-5, right=0, active=9)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_in_set(columns="x", set=[1, 2, 3, 4, 5], active=9)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_not_in_set(columns="x", set=[5, 6, 7], active=9)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_null(columns="x", active=9)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_not_null(columns="x", active=9)
    with pytest.raises(ValueError):
        Validate(tbl).col_exists(columns="x", active=9)


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_check_thresholds_inherit(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    # Check that the `thresholds=` argument is inherited from Validate, in those steps where
    # it is not explicitly provided (is `None`)
    v = (
        Validate(tbl, thresholds=Thresholds(warning=1, error=2, critical=3))
        .col_vals_gt(columns="x", value=0)
        .col_vals_gt(columns="x", value=0, thresholds=0.5)
        .col_vals_lt(columns="x", value=2)
        .col_vals_lt(columns="x", value=2, thresholds=0.5)
        .col_vals_eq(columns="z", value=4)
        .col_vals_eq(columns="z", value=4, thresholds=0.5)
        .col_vals_ne(columns="z", value=6)
        .col_vals_ne(columns="z", value=6, thresholds=0.5)
        .col_vals_ge(columns="z", value=8)
        .col_vals_ge(columns="z", value=8, thresholds=0.5)
        .col_vals_le(columns="z", value=10)
        .col_vals_le(columns="z", value=10, thresholds=0.5)
        .col_vals_between(columns="x", left=0, right=5)
        .col_vals_between(columns="x", left=0, right=5, thresholds=0.5)
        .col_vals_outside(columns="x", left=-5, right=0)
        .col_vals_outside(columns="x", left=-5, right=0, thresholds=0.5)
        .col_vals_in_set(columns="x", set=[1, 2, 3, 4, 5])
        .col_vals_in_set(columns="x", set=[1, 2, 3, 4, 5], thresholds=0.5)
        .col_vals_not_in_set(columns="x", set=[5, 6, 7])
        .col_vals_not_in_set(columns="x", set=[5, 6, 7], thresholds=0.5)
        .col_vals_null(columns="x")
        .col_vals_null(columns="x", thresholds=0.5)
        .col_vals_not_null(columns="x")
        .col_vals_not_null(columns="x", thresholds=0.5)
        .col_exists(columns="x")
        .col_exists(columns="x", thresholds=0.5)
        .interrogate()
    )

    # `col_vals_gt()` - inherited
    assert v.validation_info[0].thresholds.warning == 1
    assert v.validation_info[0].thresholds.error == 2
    assert v.validation_info[0].thresholds.critical == 3

    # `col_vals_gt()` - overridden
    assert v.validation_info[1].thresholds.warning == 0.5
    assert v.validation_info[1].thresholds.error is None
    assert v.validation_info[1].thresholds.critical is None

    # `col_vals_lt()` - inherited
    assert v.validation_info[2].thresholds.warning == 1
    assert v.validation_info[2].thresholds.error == 2
    assert v.validation_info[2].thresholds.critical == 3

    # `col_vals_lt()` - overridden
    assert v.validation_info[3].thresholds.warning == 0.5
    assert v.validation_info[3].thresholds.error is None
    assert v.validation_info[3].thresholds.critical is None

    # `col_vals_eq()` - inherited
    assert v.validation_info[4].thresholds.warning == 1
    assert v.validation_info[4].thresholds.error == 2
    assert v.validation_info[4].thresholds.critical == 3

    # `col_vals_eq()` - overridden
    assert v.validation_info[5].thresholds.warning == 0.5
    assert v.validation_info[5].thresholds.error is None
    assert v.validation_info[5].thresholds.critical is None

    # `col_vals_ne()` - inherited
    assert v.validation_info[6].thresholds.warning == 1
    assert v.validation_info[6].thresholds.error == 2
    assert v.validation_info[6].thresholds.critical == 3

    # `col_vals_ne()` - overridden
    assert v.validation_info[7].thresholds.warning == 0.5
    assert v.validation_info[7].thresholds.error is None
    assert v.validation_info[7].thresholds.critical is None

    # `col_vals_ge()` - inherited
    assert v.validation_info[8].thresholds.warning == 1
    assert v.validation_info[8].thresholds.error == 2
    assert v.validation_info[8].thresholds.critical == 3

    # `col_vals_ge()` - overridden
    assert v.validation_info[9].thresholds.warning == 0.5
    assert v.validation_info[9].thresholds.error is None
    assert v.validation_info[9].thresholds.critical is None

    # `col_vals_le()` - inherited
    assert v.validation_info[10].thresholds.warning == 1
    assert v.validation_info[10].thresholds.error == 2
    assert v.validation_info[10].thresholds.critical == 3

    # `col_vals_le()` - overridden
    assert v.validation_info[11].thresholds.warning == 0.5
    assert v.validation_info[11].thresholds.error is None
    assert v.validation_info[11].thresholds.critical is None

    # `col_vals_between()` - inherited
    assert v.validation_info[12].thresholds.warning == 1
    assert v.validation_info[12].thresholds.error == 2
    assert v.validation_info[12].thresholds.critical == 3

    # `col_vals_between()` - overridden
    assert v.validation_info[13].thresholds.warning == 0.5
    assert v.validation_info[13].thresholds.error is None
    assert v.validation_info[13].thresholds.critical is None

    # `col_vals_outside()` - inherited
    assert v.validation_info[14].thresholds.warning == 1
    assert v.validation_info[14].thresholds.error == 2
    assert v.validation_info[14].thresholds.critical == 3

    # `col_vals_outside()` - overridden
    assert v.validation_info[15].thresholds.warning == 0.5
    assert v.validation_info[15].thresholds.error is None
    assert v.validation_info[15].thresholds.critical is None

    # `col_vals_in_set()` - inherited
    assert v.validation_info[16].thresholds.warning == 1
    assert v.validation_info[16].thresholds.error == 2
    assert v.validation_info[16].thresholds.critical == 3

    # `col_vals_in_set()` - overridden
    assert v.validation_info[17].thresholds.warning == 0.5
    assert v.validation_info[17].thresholds.error is None
    assert v.validation_info[17].thresholds.critical is None

    # `col_vals_not_in_set()` - inherited
    assert v.validation_info[18].thresholds.warning == 1
    assert v.validation_info[18].thresholds.error == 2
    assert v.validation_info[18].thresholds.critical == 3

    # `col_vals_not_in_set()` - overridden
    assert v.validation_info[19].thresholds.warning == 0.5
    assert v.validation_info[19].thresholds.error is None
    assert v.validation_info[19].thresholds.critical is None

    # `col_vals_null()` - inherited
    assert v.validation_info[20].thresholds.warning == 1
    assert v.validation_info[20].thresholds.error == 2
    assert v.validation_info[20].thresholds.critical == 3

    # `col_vals_null()` - overridden
    assert v.validation_info[21].thresholds.warning == 0.5
    assert v.validation_info[21].thresholds.error is None
    assert v.validation_info[21].thresholds.critical is None

    # `col_vals_not_null()` - inherited
    assert v.validation_info[22].thresholds.warning == 1
    assert v.validation_info[22].thresholds.error == 2
    assert v.validation_info[22].thresholds.critical == 3

    # `col_vals_not_null()` - overridden
    assert v.validation_info[23].thresholds.warning == 0.5
    assert v.validation_info[23].thresholds.error is None
    assert v.validation_info[23].thresholds.critical is None

    # `col_exists()` - inherited
    assert v.validation_info[24].thresholds.warning == 1
    assert v.validation_info[24].thresholds.error == 2
    assert v.validation_info[24].thresholds.critical == 3

    # `col_exists()` - overridden
    assert v.validation_info[25].thresholds.warning == 0.5
    assert v.validation_info[25].thresholds.error is None
    assert v.validation_info[25].thresholds.critical is None


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_briefs(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    schema = Schema(columns=["x", "y", "z"])
    brief_text = "Check of column `{col}`. Step {step}"

    # Perform every type of validation step and provide templated briefs for each
    v = (
        Validate(tbl)
        .col_vals_gt(columns="x", value=0, brief=brief_text)
        .col_vals_lt(columns="x", value=2, brief=brief_text)
        .col_vals_eq(columns="z", value=4, brief=brief_text)
        .col_vals_ne(columns="z", value=6, brief=brief_text)
        .col_vals_ge(columns="z", value=8, brief=brief_text)
        .col_vals_le(columns="z", value=10, brief=brief_text)
        .col_vals_between(columns="x", left=0, right=5, brief=brief_text)
        .col_vals_outside(columns="x", left=-5, right=0, brief=brief_text)
        .col_vals_in_set(columns="x", set=[1, 2], brief=brief_text)
        .col_vals_not_in_set(columns="x", set=[1, 2], brief=brief_text)
        .col_vals_null(columns="x", brief=brief_text)
        .col_vals_not_null(columns="x", brief=brief_text)
        .col_exists(columns="x", brief=brief_text)
        .rows_distinct(brief=brief_text)
        .rows_distinct(columns_subset=["x", "y"], brief=brief_text)
        .rows_complete(brief=brief_text)
        .rows_complete(columns_subset=["x", "y"], brief=brief_text)
        .col_schema_match(schema=schema, brief=brief_text)
        .row_count_match(count=5, brief=brief_text)
        .col_count_match(count=3, brief=brief_text)
        .interrogate()
    )

    # `col_vals_gt()`
    assert v.validation_info[0].brief == "Check of column `x`. Step 1"

    # `col_vals_lt()`
    assert v.validation_info[1].brief == "Check of column `x`. Step 2"

    # `col_vals_eq()`
    assert v.validation_info[2].brief == "Check of column `z`. Step 3"

    # `col_vals_ne()`
    assert v.validation_info[3].brief == "Check of column `z`. Step 4"

    # `col_vals_ge()`
    assert v.validation_info[4].brief == "Check of column `z`. Step 5"

    # `col_vals_le()`
    assert v.validation_info[5].brief == "Check of column `z`. Step 6"

    # `col_vals_between()`
    assert v.validation_info[6].brief == "Check of column `x`. Step 7"

    # `col_vals_outside()`
    assert v.validation_info[7].brief == "Check of column `x`. Step 8"

    # `col_vals_in_set()`
    assert v.validation_info[8].brief == "Check of column `x`. Step 9"

    # `col_vals_not_in_set()`
    assert v.validation_info[9].brief == "Check of column `x`. Step 10"

    # `col_vals_null()`
    assert v.validation_info[10].brief == "Check of column `x`. Step 11"

    # `col_vals_not_null()`
    assert v.validation_info[11].brief == "Check of column `x`. Step 12"

    # `col_exists()`
    assert v.validation_info[12].brief == "Check of column `x`. Step 13"

    # `rows_distinct()`
    assert v.validation_info[13].brief == "Check of column `all columns`. Step 14"

    # `rows_distinct()` - subset of columns
    assert v.validation_info[14].brief == "Check of column `x, y`. Step 15"

    # `rows_complete()`
    assert v.validation_info[15].brief == "Check of column `all columns`. Step 16"

    # `rows_complete()` - subset of columns
    assert v.validation_info[16].brief == "Check of column `x, y`. Step 17"

    # `col_schema_match()`
    assert v.validation_info[17].brief == "Check of column `the table`. Step 18"

    # `row_count_match()`
    assert v.validation_info[18].brief == "Check of column `the table`. Step 19"

    # `col_count_match()`
    assert v.validation_info[19].brief == "Check of column `the table`. Step 20"


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_autobriefs(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    schema = Schema(columns=["x", "y", "z"])

    # Perform every type of validation step in ways that exercise the autobriefs
    v = (
        Validate(tbl)
        .col_vals_gt(columns="x", value=0)
        .col_vals_gt(columns="x", value=col("y"))
        .col_vals_lt(columns="x", value=2)
        .col_vals_lt(columns="x", value=col("y"))
        .col_vals_eq(columns="z", value=4)
        .col_vals_eq(columns="z", value=col("y"))
        .col_vals_ne(columns="z", value=6)
        .col_vals_ne(columns="z", value=col("y"))
        .col_vals_ge(columns="z", value=8)
        .col_vals_ge(columns="z", value=col("y"))
        .col_vals_le(columns="z", value=10)
        .col_vals_le(columns="z", value=col("y"))
        .col_vals_between(columns="x", left=0, right=5)
        .col_vals_between(columns="x", left=col("y"), right=5)
        .col_vals_between(columns="x", left=0, right=col("z"))
        .col_vals_between(columns="x", left=col("y"), right=col("z"))
        .col_vals_outside(columns="x", left=-5, right=0)
        .col_vals_outside(columns="x", left=col("y"), right=0)
        .col_vals_outside(columns="x", left=-5, right=col("z"))
        .col_vals_outside(columns="x", left=col("y"), right=col("z"))
        .col_vals_in_set(columns="x", set=[1, 2])
        .col_vals_in_set(columns="x", set=[1, 2, 3])
        .col_vals_in_set(columns="x", set=[1, 2, 3, 4])
        .col_vals_in_set(columns="x", set=[1, 2, 3, 4, 5])
        .col_vals_not_in_set(columns="x", set=[1, 2])
        .col_vals_not_in_set(columns="x", set=[1, 2, 3])
        .col_vals_not_in_set(columns="x", set=[1, 2, 3, 4])
        .col_vals_not_in_set(columns="x", set=[1, 2, 3, 4, 5])
        .col_vals_null(columns="x")
        .col_vals_not_null(columns="x")
        .col_exists(columns="x")
        .rows_distinct()
        .rows_distinct(columns_subset=["x", "y"])
        .rows_complete()
        .rows_complete(columns_subset=["x", "y"])
        .col_schema_match(schema=schema)
        .row_count_match(count=5)
        .col_count_match(count=3)
        .interrogate()
    )

    # `col_vals_gt()`
    assert v.validation_info[0].autobrief == "Expect that values in `x` should be > `0`."

    # `col_vals_gt()`: column literal
    assert v.validation_info[1].autobrief == "Expect that values in `x` should be > `y`."

    # `col_vals_lt()`
    assert v.validation_info[2].autobrief == "Expect that values in `x` should be < `2`."

    # `col_vals_lt()`: column literal
    assert v.validation_info[3].autobrief == "Expect that values in `x` should be < `y`."

    # `col_vals_eq()`
    assert v.validation_info[4].autobrief == "Expect that values in `z` should be == `4`."

    # `col_vals_eq()`: column literal
    assert v.validation_info[5].autobrief == "Expect that values in `z` should be == `y`."

    # `col_vals_ne()`
    assert v.validation_info[6].autobrief == "Expect that values in `z` should be != `6`."

    # `col_vals_ne()`: column literal
    assert v.validation_info[7].autobrief == "Expect that values in `z` should be != `y`."

    # `col_vals_ge()`
    assert v.validation_info[8].autobrief == "Expect that values in `z` should be >= `8`."

    # `col_vals_ge()`: column literal
    assert v.validation_info[9].autobrief == "Expect that values in `z` should be >= `y`."

    # `col_vals_le()`
    assert v.validation_info[10].autobrief == "Expect that values in `z` should be <= `10`."

    # `col_vals_le()`: column literal
    assert v.validation_info[11].autobrief == "Expect that values in `z` should be <= `y`."

    # `col_vals_between()`
    assert (
        v.validation_info[12].autobrief
        == "Expect that values in `x` should be between `0` and `5`."
    )

    # `col_vals_between()`: left column literal
    assert (
        v.validation_info[13].autobrief
        == "Expect that values in `x` should be between `y` and `5`."
    )

    # `col_vals_between()`: right column literal
    assert (
        v.validation_info[14].autobrief
        == "Expect that values in `x` should be between `0` and `z`."
    )

    # `col_vals_between()`: left and right column literal
    assert (
        v.validation_info[15].autobrief
        == "Expect that values in `x` should be between `y` and `z`."
    )

    # `col_vals_outside()`
    assert (
        v.validation_info[16].autobrief
        == "Expect that values in `x` should not be between `-5` and `0`."
    )

    # `col_vals_outside()`: left column literal
    assert (
        v.validation_info[17].autobrief
        == "Expect that values in `x` should not be between `y` and `0`."
    )

    # `col_vals_outside()`: right column literal
    assert (
        v.validation_info[18].autobrief
        == "Expect that values in `x` should not be between `-5` and `z`."
    )

    # `col_vals_outside()`: left and right column literal
    assert (
        v.validation_info[19].autobrief
        == "Expect that values in `x` should not be between `y` and `z`."
    )

    # `col_vals_in_set()`: 2 elements
    assert (
        v.validation_info[20].autobrief
        == "Expect that values in `x` should be in the set of `1`, `2`."
    )

    # `col_vals_in_set()`: 3 elements
    assert (
        v.validation_info[21].autobrief
        == "Expect that values in `x` should be in the set of `1`, `2`, `3`."
    )

    # `col_vals_in_set()`: 4 elements
    assert (
        v.validation_info[22].autobrief
        == "Expect that values in `x` should be in the set of `1`, `2`, `3`, and 1 more."
    )

    # `col_vals_in_set()`: 5 elements
    assert (
        v.validation_info[23].autobrief
        == "Expect that values in `x` should be in the set of `1`, `2`, `3`, and 2 more."
    )

    # `col_vals_not_in_set()`: 2 elements
    assert (
        v.validation_info[24].autobrief
        == "Expect that values in `x` should not be in the set of `1`, `2`."
    )

    # `col_vals_not_in_set()`: 3 elements
    assert (
        v.validation_info[25].autobrief
        == "Expect that values in `x` should not be in the set of `1`, `2`, `3`."
    )

    # `col_vals_not_in_set()`: 4 elements
    assert (
        v.validation_info[26].autobrief
        == "Expect that values in `x` should not be in the set of `1`, `2`, `3`, and 1 more."
    )

    # `col_vals_not_in_set()`: 5 elements
    assert (
        v.validation_info[27].autobrief
        == "Expect that values in `x` should not be in the set of `1`, `2`, `3`, and 2 more."
    )

    # `col_vals_null()`
    assert v.validation_info[28].autobrief == "Expect that all values in `x` should be Null."

    # `col_vals_not_null()`
    assert v.validation_info[29].autobrief == "Expect that all values in `x` should not be Null."

    # `col_exists()`
    assert v.validation_info[30].autobrief == "Expect that column `x` exists."

    # `rows_distinct()`
    assert v.validation_info[31].autobrief == "Expect entirely distinct rows across all columns."

    # `rows_distinct()`: subset of columns
    assert v.validation_info[32].autobrief == "Expect entirely distinct rows across `x`, `y`."

    # `rows_complete()`
    assert v.validation_info[33].autobrief == "Expect entirely complete rows across all columns."

    # `rows_complete()`: subset of columns
    assert v.validation_info[34].autobrief == "Expect entirely complete rows across `x`, `y`."

    # `col_schema_match()`
    assert v.validation_info[35].autobrief == "Expect that column schemas match."

    # `row_count_match()`
    assert v.validation_info[36].autobrief == "Expect that the row count is exactly `5`."

    # `col_count_match()`
    assert v.validation_info[37].autobrief == "Expect that the column count is exactly `3`."


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_actions_inherit_case(request, tbl_fixture, capsys) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    # Check that the `actions=` argument is inherited from Validate
    (
        Validate(
            data=tbl,
            thresholds=Thresholds(warning=1, error=2, critical=3),
            actions=Actions(critical="notification"),
        )
        .col_vals_gt(columns="x", value=10000)
        .interrogate()
    )

    # Capture the output and verify that "notification" was printed to the console
    captured = capsys.readouterr()
    assert "notification" in captured.out


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_actions_override_case(request, tbl_fixture, capsys) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    # Check that the `actions=` argument is *not* inherited from Validate
    (
        Validate(
            data=tbl,
            thresholds=Thresholds(warning=1, error=2, critical=3),
            actions=Actions(critical="notification"),
        )
        .col_vals_gt(columns="x", value=10000, actions=Actions(critical="notification override"))
        .interrogate()
    )

    # Capture the output and verify that "notification override" was printed to the console
    captured = capsys.readouterr()
    assert "notification override" in captured.out


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_actions_multiple_actions_inherit(request, tbl_fixture, capsys) -> None:
    def notify() -> None:
        print("NOTIFIER")

    tbl = request.getfixturevalue(tbl_fixture)

    (
        Validate(
            data=tbl,
            thresholds=Thresholds(warning=1, error=2, critical=3),
            actions=Actions(critical=["notification", notify]),
        )
        .col_vals_gt(columns="x", value=10000)
        .interrogate()
    )

    # Capture the output and verify that "notification" was printed to the console
    captured = capsys.readouterr()
    assert "notification" in captured.out
    assert "NOTIFIER" in captured.out

    # Verify that "notification" is emitted before "NOTIFIER"
    notification_index = captured.out.index("notification")
    notifier_index = captured.out.index("NOTIFIER")
    assert notification_index < notifier_index


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_actions_multiple_actions_override(request, tbl_fixture, capsys) -> None:
    def notify() -> None:
        print("NOTIFIER")

    def notify_step() -> None:
        print("NOTIFY STEP")

    tbl = request.getfixturevalue(tbl_fixture)

    (
        Validate(
            data=tbl,
            thresholds=Thresholds(warning=1, error=2, critical=3),
            actions=Actions(critical=["notification", notify]),
        )
        .col_vals_gt(
            columns="x", value=10000, actions=Actions(critical=["step notify", notify_step])
        )
        .interrogate()
    )

    # Capture the output and verify that "notification" was printed to the console
    captured = capsys.readouterr()
    assert "step notify" in captured.out
    assert "NOTIFY STEP" in captured.out

    # Verify that "step notify" is emitted before "NOTIFY STEP"
    notification_index = captured.out.index("step notify")
    notifier_index = captured.out.index("NOTIFY STEP")
    assert notification_index < notifier_index


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_actions_multiple_actions_step_only(request, tbl_fixture, capsys) -> None:
    def notify_step() -> None:
        print("NOTIFY STEP")

    tbl = request.getfixturevalue(tbl_fixture)

    (
        Validate(
            data=tbl,
            thresholds=Thresholds(warning=1, error=2, critical=3),
        )
        .col_vals_gt(
            columns="x", value=10000, actions=Actions(critical=["step notify", notify_step])
        )
        .interrogate()
    )

    # Capture the output and verify that "notification" was printed to the console
    captured = capsys.readouterr()
    assert "step notify" in captured.out
    assert "NOTIFY STEP" in captured.out

    # Verify that "step notify" is emitted before "NOTIFY STEP"
    notification_index = captured.out.index("step notify")
    notifier_index = captured.out.index("NOTIFY STEP")
    assert notification_index < notifier_index


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_actions_inherit_none(request, tbl_fixture, capsys) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    (
        Validate(
            data=tbl,
            thresholds=Thresholds(warning=1, error=2, critical=3),
            actions=Actions(critical=None),
        )
        .col_vals_gt(columns="x", value=10000)
        .interrogate()
    )

    # Capture the output and verify that nothing was printed to the console
    captured = capsys.readouterr()
    assert captured.out == ""


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_actions_override_none(request, tbl_fixture, capsys) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    (
        Validate(
            data=tbl,
            thresholds=Thresholds(warning=1, error=2, critical=3),
            actions=Actions(critical=None),
        )
        .col_vals_gt(columns="x", value=10000, actions=Actions(critical=None))
        .interrogate()
    )

    # Capture the output and verify that nothing was printed to the console
    captured = capsys.readouterr()
    assert captured.out == ""


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_actions_step_only_none(request, tbl_fixture, capsys) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    (
        Validate(
            data=tbl,
            thresholds=Thresholds(warning=1, error=2, critical=3),
        )
        .col_vals_gt(columns="x", value=10000, actions=Actions(critical=None))
        .interrogate()
    )

    # Capture the output and verify that nothing was printed to the console
    captured = capsys.readouterr()
    assert captured.out == ""


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "duckdb"])
def test_validation_actions_global_highest(tbl_type, capsys) -> None:
    (
        Validate(
            data=load_dataset(dataset="small_table", tbl_type=tbl_type),
            thresholds=Thresholds(warning=1, error=2, critical=3),
            actions=Actions(
                warning="W_global", error="E_global", critical="C_global", highest_only=True
            ),
        )
        .col_vals_gt(columns="d", value=10000)
        .interrogate()
    )

    # Capture the output and verify that only the highest priority level
    # message printed to the console
    captured = capsys.readouterr()
    assert "C_global" in captured.out
    assert "E_global" not in captured.out
    assert "W_global" not in captured.out


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "duckdb"])
def test_validation_actions_global_all(tbl_type, capsys) -> None:
    (
        Validate(
            data=load_dataset(dataset="small_table", tbl_type=tbl_type),
            thresholds=Thresholds(warning=1, error=2, critical=3),
            actions=Actions(
                warning="W_global", error="E_global", critical="C_global", highest_only=False
            ),
        )
        .col_vals_gt(columns="d", value=10000)
        .interrogate()
    )

    # Capture the output and verify that all three level messages are printed to the console
    captured = capsys.readouterr()
    assert "C_global" in captured.out
    assert "E_global" in captured.out
    assert "W_global" in captured.out


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "duckdb"])
def test_validation_actions_local_highest(tbl_type, capsys) -> None:
    (
        Validate(
            data=load_dataset(dataset="small_table", tbl_type=tbl_type),
            thresholds=Thresholds(warning=1, error=2, critical=3),
            actions=Actions(
                warning="W_global", error="E_global", critical="C_global", highest_only=False
            ),
        )
        .col_vals_gt(
            columns="d",
            value=10000,
            actions=Actions(
                warning="W_local", error="E_local", critical="C_local", highest_only=True
            ),
        )
        .interrogate()
    )

    # Capture the output and verify that only the highest priority level
    # message printed to the console
    captured = capsys.readouterr()
    assert "C_local" in captured.out
    assert "E_local" not in captured.out
    assert "W_local" not in captured.out


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "duckdb"])
def test_validation_actions_local_all(tbl_type, capsys) -> None:
    (
        Validate(
            data=load_dataset(dataset="small_table", tbl_type=tbl_type),
            thresholds=Thresholds(warning=1, error=2, critical=3),
            actions=Actions(
                warning="W_global", error="E_global", critical="C_global", highest_only=True
            ),
        )
        .col_vals_gt(
            columns="d",
            value=10000,
            actions=Actions(
                warning="W_local", error="E_local", critical="C_local", highest_only=False
            ),
        )
        .interrogate()
    )

    # Capture the output and verify that all three level messages are printed to the console
    captured = capsys.readouterr()
    assert "C_local" in captured.out
    assert "E_local" in captured.out
    assert "W_local" in captured.out


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "duckdb"])
def test_validation_actions_default_global(tbl_type, capsys) -> None:
    (
        Validate(
            data=load_dataset(dataset="small_table", tbl_type=tbl_type),
            thresholds=Thresholds(warning=1, error=2, critical=3),
            actions=Actions(default="{level} default_action", highest_only=False),
        )
        .col_vals_gt(columns="d", value=10000)
        .interrogate()
    )

    # Capture the output and verify that all three level messages are printed to the console
    captured = capsys.readouterr()
    assert "critical default_action" in captured.out
    assert "error default_action" in captured.out
    assert "warning default_action" in captured.out


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "duckdb"])
def test_validation_actions_default_global_override(tbl_type, capsys) -> None:
    (
        Validate(
            data=load_dataset(dataset="small_table", tbl_type=tbl_type),
            thresholds=Thresholds(warning=1, error=2, critical=3),
            actions=Actions(
                warning="warning override", default="{level} default_action", highest_only=False
            ),
        )
        .col_vals_gt(columns="d", value=10000)
        .interrogate()
    )

    # Capture the output and verify that all three level messages are printed to the console
    captured = capsys.readouterr()
    assert "critical default_action" in captured.out
    assert "error default_action" in captured.out
    assert "warning override" in captured.out


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "duckdb"])
def test_validation_actions_default_local(tbl_type, capsys) -> None:
    (
        Validate(
            data=load_dataset(dataset="small_table", tbl_type=tbl_type),
            thresholds=Thresholds(warning=1, error=2, critical=3),
            actions=Actions(default="{level} default_action_global", highest_only=False),
        )
        .col_vals_gt(
            columns="d",
            value=10000,
            actions=Actions(default="{level} default_action_local", highest_only=False),
        )
        .interrogate()
    )

    # Capture the output and verify that all three level messages are printed to the console
    captured = capsys.readouterr()
    assert "critical default_action_local" in captured.out
    assert "error default_action_local" in captured.out
    assert "warning default_action_local" in captured.out


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "duckdb"])
def test_validation_actions_default_local_override(tbl_type, capsys) -> None:
    (
        Validate(
            data=load_dataset(dataset="small_table", tbl_type=tbl_type),
            thresholds=Thresholds(warning=1, error=2, critical=3),
            actions=Actions(
                warning="warning override_global",
                default="{level} default_action_global",
                highest_only=False,
            ),
        )
        .col_vals_gt(
            columns="d",
            value=10000,
            actions=Actions(
                warning="warning override_local",
                default="{level} default_action_local",
                highest_only=False,
            ),
        )
        .interrogate()
    )

    # Capture the output and verify that all three level messages are printed to the console
    captured = capsys.readouterr()
    assert "critical default_action_local" in captured.out
    assert "error default_action_local" in captured.out
    assert "warning override_local" in captured.out


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "duckdb"])
def test_validation_actions_get_action_metadata(tbl_type, capsys) -> None:
    def log_issue() -> None:
        metadata = get_action_metadata()
        print(f"Step: {metadata['step']}, Type: {metadata['type']}, Column: {metadata['column']}, ")

    (
        Validate(
            data=load_dataset(dataset="small_table", tbl_type=tbl_type),
            thresholds=Thresholds(warning=1, error=0.10, critical=0.15),
            actions=Actions(warning=log_issue),
        )
        .col_vals_lt(columns="c", value=0)  # 1
        .col_vals_eq(columns="a", value=3)  # 2
        .col_vals_ne(columns="c", value=10)  # 3
        .col_vals_le(columns="a", value=7)  # 4
        .col_vals_ge(columns="d", value=500, na_pass=True)  # 5
        .col_vals_between(columns="c", left=0, right=5, na_pass=True)  # 6
        .col_vals_outside(columns="a", left=0, right=9, inclusive=(False, True))  # 7
        .col_vals_eq(columns="a", value=1)  # 8
        .col_vals_in_set(columns="f", set=["lows", "mids", "highs"])  # 9
        .col_vals_not_in_set(columns="f", set=["low", "mid", "high"])  # 10
        .col_vals_null(columns="c")  # 11
        .col_vals_not_null(columns="c")  # 12
        .col_vals_regex(columns="f", pattern=r"[0-9]-[a-z]{3}-[0-9]{3}")  # 13
        .col_exists(columns="z")  # 14
        .rows_distinct()  # 15
        .rows_distinct(columns_subset=["a", "b", "c"])  # 16
        .rows_complete()  # 17
        .rows_complete(columns_subset=["a", "b", "c"])  # 18
        .col_count_match(count=14)  # 19
        .row_count_match(count=20)  # 20
        .interrogate()
    )

    # Capture the output and verify that several lines were printed to the console
    captured = capsys.readouterr()
    assert "Step: 1, Type: col_vals_lt, Column: c" in captured.out
    assert "Step: 2, Type: col_vals_eq, Column: a" in captured.out
    assert "Step: 3, Type: col_vals_ne, Column: c" in captured.out
    assert "Step: 4, Type: col_vals_le, Column: a" in captured.out
    assert "Step: 5, Type: col_vals_ge, Column: d" in captured.out
    assert "Step: 6, Type: col_vals_between, Column: c" in captured.out
    assert "Step: 7, Type: col_vals_outside, Column: a" in captured.out
    assert "Step: 8, Type: col_vals_eq, Column: a" in captured.out
    assert "Step: 9, Type: col_vals_in_set, Column: f" in captured.out
    assert "Step: 10, Type: col_vals_not_in_set, Column: f" in captured.out
    assert "Step: 11, Type: col_vals_null, Column: c" in captured.out
    assert "Step: 12, Type: col_vals_not_null, Column: c" in captured.out
    assert "Step: 13, Type: col_vals_regex, Column: f" in captured.out
    assert "Step: 14, Type: col_exists, Column: z" in captured.out
    assert "Step: 15, Type: rows_distinct, Column: None" in captured.out
    assert "Step: 16, Type: rows_distinct, Column: ['a', 'b', 'c']" in captured.out
    assert "Step: 17, Type: rows_complete, Column: None" in captured.out
    assert "Step: 18, Type: rows_complete, Column: ['a', 'b', 'c']" in captured.out
    assert "Step: 19, Type: col_count_match, Column: None" in captured.out
    assert "Step: 20, Type: row_count_match, Column: None" in captured.out


def test_col_vals_regex_expectation_and_failure_text() -> None:
    """Test that col_vals_regex generates correct expectation and failure text for both normal and inverse patterns."""

    # Create simple test data that will create predictable scenarios
    # Use pandas for simplicity since it's the most straightforward
    import pandas as pd

    test_data = pd.DataFrame(
        {
            "letters": ["abc", "def", "ghi"],  # Only contains letters
            "numbers": ["123", "456", "789"],  # Only contains numbers
            "mixed": ["abc123", "def456", "ghi789"],  # Contains both
        }
    )

    # Test 1: Normal regex expectation text (should pass)
    validation_normal_pass = (
        Validate(data=test_data)
        .col_vals_regex(columns="letters", pattern=r"^[a-z]+$", inverse=False)
        .interrogate()
    )

    # Check expectation text (autobrief) for normal regex
    step_info = validation_normal_pass.validation_info[0]
    assert (
        step_info.autobrief
        == "Expect that values in `letters` should match the regular expression: ^[a-z]+$."
    )
    assert step_info.failure_text is None  # Should be None when validation passes

    # Test 2: Inverse regex expectation text (should pass)
    validation_inverse_pass = (
        Validate(data=test_data)
        .col_vals_regex(columns="letters", pattern=r"^[0-9]+$", inverse=True)
        .interrogate()
    )

    # Check expectation text (autobrief) for inverse regex
    step_info = validation_inverse_pass.validation_info[0]
    assert (
        step_info.autobrief
        == "Expect that values in `letters` should not match the regular expression: ^[0-9]+$."
    )
    assert step_info.failure_text is None  # Should be None when validation passes

    # Test 3: Normal regex failure text (should fail and generate failure text)
    validation_normal_fail = (
        Validate(data=test_data)
        .col_vals_regex(columns="letters", pattern=r"^[0-9]+$", inverse=False, thresholds=0.1)
        .interrogate()
    )

    # Check failure text for normal regex
    step_info = validation_normal_fail.validation_info[0]
    assert (
        step_info.autobrief
        == "Expect that values in `letters` should match the regular expression: ^[0-9]+$."
    )
    assert (
        step_info.failure_text
        == "Exceedance of failed test units where values in `letters` should have matched the regular expression: ^[0-9]+$."
    )

    # Test 4: Inverse regex failure text (should fail and generate failure text)
    validation_inverse_fail = (
        Validate(data=test_data)
        .col_vals_regex(columns="numbers", pattern=r"^[0-9]+$", inverse=True, thresholds=0.1)
        .interrogate()
    )

    # Check failure text for inverse regex
    step_info = validation_inverse_fail.validation_info[0]
    assert (
        step_info.autobrief
        == "Expect that values in `numbers` should not match the regular expression: ^[0-9]+$."
    )
    assert (
        step_info.failure_text
        == "Exceedance of failed test units where values in `numbers` should not have matched the regular expression: ^[0-9]+$."
    )


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "duckdb"])
def test_validation_with_final_actions_callable(tbl_type, capsys) -> None:
    def final_info() -> None:
        summary = get_validation_summary()

        passing_steps = summary["list_passing_steps"]
        failing_steps = summary["list_failing_steps"]
        n_units_per_step = summary["dict_n"]

        print(
            f"Validation completed with the highest severity being: {summary['highest_severity']}"
        )
        print(
            f"Steps: {summary['n_steps']} total, {summary['n_passing_steps']} passing, {summary['n_failing_steps']} failing"
        )
        print(
            f"Severity: {summary['n_warning_steps']} warnings, {summary['n_error_steps']} errors, {summary['n_critical_steps']} critical"
        )
        print(f"Passing steps: {passing_steps}")
        print(f"Failing steps: {failing_steps}")
        print(f"Test units per step: {n_units_per_step}")
        print(
            f"Table: {summary['tbl_name']} ({summary['tbl_row_count']} rows, {summary['tbl_column_count']} columns)"
        )

        if summary["highest_severity"] in ["ERROR", "CRITICAL"]:
            print("IMPORTANT: Critical validation failures detected!")

        print(f"Validation process took {summary['validation_duration']}s.")

    (
        Validate(
            data=load_dataset(dataset="game_revenue", tbl_type=tbl_type),
            tbl_name="game_revenue",
            label="Comprehensive validation example",
            thresholds=Thresholds(warning=0.10, error=0.25, critical=0.35),
            final_actions=FinalActions(final_info),
        )
        .col_vals_in_set(columns="item_type", set=["iap", "ad"])
        .rows_distinct(columns_subset=["player_id", "session_id", "time"])
        .col_vals_in_set(columns="acquisition", set=["google", "facebook", "organic"])
        .col_vals_gt(columns="session_duration", value=20)
        .col_vals_ge(columns="item_revenue", value=0.5)
        .interrogate()
    )

    # Capture the output and verify that several lines were printed to the console
    captured = capsys.readouterr()
    assert "Validation completed with the highest severity being: critical" in captured.out

    assert "Steps: 5 total, 1 passing, 4 failing" in captured.out
    assert "Severity: 3 warnings, 2 errors, 1 critical" in captured.out
    assert "Passing steps: [1]" in captured.out
    assert "Failing steps: [2, 3, 4, 5]" in captured.out
    assert "Test units per step: {1: 2000, 2: 2000, 3: 2000, 4: 2000, 5: 2000}" in captured.out
    assert "Table: game_revenue (2000 rows, 11 columns)" in captured.out
    assert "Validation process took " in captured.out


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "duckdb"])
def test_validation_with_final_actions_str(tbl_type, capsys) -> None:
    (
        Validate(
            data=load_dataset(dataset="game_revenue", tbl_type=tbl_type),
            tbl_name="game_revenue",
            label="Comprehensive validation example",
            thresholds=Thresholds(warning=0.10, error=0.25, critical=0.35),
            final_actions=FinalActions("The validation process is complete."),
        )
        .col_vals_in_set(columns="item_type", set=["iap", "ad"])
        .interrogate()
    )

    # Capture the output and verify the line printed to the console
    captured = capsys.readouterr()
    assert "The validation process is complete." in captured.out


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "duckdb"])
def test_validation_with_final_actions_list_str_callable(tbl_type, capsys) -> None:
    def final_msg() -> None:
        print(f"This final message comes from a function.")

    (
        Validate(
            data=load_dataset(dataset="game_revenue", tbl_type=tbl_type),
            tbl_name="game_revenue",
            label="Comprehensive validation example",
            thresholds=Thresholds(warning=0.10, error=0.25, critical=0.35),
            final_actions=FinalActions("This is the first part of the message.", final_msg),
        )
        .col_vals_in_set(columns="item_type", set=["iap", "ad"])
        .interrogate()
    )

    # Capture the output and verify that several lines were printed to the console
    captured = capsys.readouterr()
    assert "This is the first part of the message." in captured.out
    assert "This final message comes from a function." in captured.out


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "duckdb"])
def test_validation_with_final_actions_highest_severity_all_passed(tbl_type, capsys) -> None:
    def highest_severity() -> None:
        summary = get_validation_summary()
        print(summary["highest_severity"])

    (
        Validate(
            data=load_dataset(dataset="game_revenue", tbl_type=tbl_type),
            tbl_name="game_revenue",
            label="Comprehensive validation example",
            thresholds=Thresholds(warning=0.10, error=0.25, critical=0.35),
            final_actions=FinalActions(highest_severity),
        )
        .col_vals_in_set(columns="item_type", set=["iap", "ad"])
        .interrogate()
    )

    # Capture the output and verify the line printed to the console
    captured = capsys.readouterr()
    assert "all passed" in captured.out


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "duckdb"])
def test_validation_with_final_actions_highest_severity_some_failing(tbl_type, capsys) -> None:
    def highest_severity() -> None:
        summary = get_validation_summary()
        print(summary["highest_severity"])

    (
        Validate(
            data=load_dataset(dataset="game_revenue", tbl_type=tbl_type),
            tbl_name="game_revenue",
            label="Comprehensive validation example",
            thresholds=Thresholds(warning=0.10, error=0.25, critical=0.35),
            final_actions=FinalActions(highest_severity),
        )
        .col_vals_in_set(columns="item_type", set=["iap", "ad"])
        .rows_distinct(columns_subset=["player_id", "session_id", "time"])
        .interrogate()
    )

    # Capture the output and verify the line printed to the console
    captured = capsys.readouterr()
    assert "some failing" in captured.out


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "duckdb"])
def test_validation_with_final_actions_highest_severity_warning(tbl_type, capsys) -> None:
    def highest_severity() -> None:
        summary = get_validation_summary()
        print(summary["highest_severity"])

    (
        Validate(
            data=load_dataset(dataset="game_revenue", tbl_type=tbl_type),
            tbl_name="game_revenue",
            label="Comprehensive validation example",
            thresholds=Thresholds(warning=0.10, error=0.25, critical=0.35),
            final_actions=FinalActions(highest_severity),
        )
        .col_vals_in_set(columns="item_type", set=["iap", "ad"])
        .rows_distinct(columns_subset=["player_id", "session_id", "time"])
        .col_vals_in_set(columns="acquisition", set=["google", "facebook", "organic"])
        .interrogate()
    )

    # Capture the output and verify the line printed to the console
    captured = capsys.readouterr()
    assert "warning" in captured.out


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "duckdb"])
def test_validation_with_final_actions_highest_severity_error(tbl_type, capsys) -> None:
    def highest_severity() -> None:
        summary = get_validation_summary()
        print(summary["highest_severity"])

    (
        Validate(
            data=load_dataset(dataset="game_revenue", tbl_type=tbl_type),
            tbl_name="game_revenue",
            label="Comprehensive validation example",
            thresholds=Thresholds(warning=0.10, error=0.25, critical=0.35),
            final_actions=FinalActions(highest_severity),
        )
        .col_vals_in_set(columns="item_type", set=["iap", "ad"])
        .rows_distinct(columns_subset=["player_id", "session_id", "time"])
        .col_vals_in_set(columns="acquisition", set=["google", "facebook", "organic"])
        .col_vals_gt(columns="session_duration", value=20)
        .interrogate()
    )

    # Capture the output and verify the line printed to the console
    captured = capsys.readouterr()
    assert "error" in captured.out


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "duckdb"])
def test_validation_with_final_actions_highest_severity_critical(tbl_type, capsys) -> None:
    def highest_severity() -> None:
        summary = get_validation_summary()
        print(summary["highest_severity"])

    (
        Validate(
            data=load_dataset(dataset="game_revenue", tbl_type=tbl_type),
            tbl_name="game_revenue",
            label="Comprehensive validation example",
            thresholds=Thresholds(warning=0.10, error=0.25, critical=0.35),
            final_actions=FinalActions(highest_severity),
        )
        .col_vals_in_set(columns="item_type", set=["iap", "ad"])
        .rows_distinct(columns_subset=["player_id", "session_id", "time"])
        .col_vals_in_set(columns="acquisition", set=["google", "facebook", "organic"])
        .col_vals_gt(columns="session_duration", value=20)
        .col_vals_ge(columns="item_revenue", value=0.5)
        .interrogate()
    )

    # Capture the output and verify the line printed to the console
    captured = capsys.readouterr()
    assert "critical" in captured.out


def test_final_actions_lists_run_in_order(tbl_pd, capsys) -> None:
    final_actions = FinalActions(
        ["first", lambda: print("second")], "third", [lambda: print("fourth")]
    )

    Validate(tbl_pd, final_actions=final_actions).col_exists(columns="x").interrogate()

    assert capsys.readouterr().out.splitlines() == ["first", "second", "third", "fourth"]


def test_final_actions_type_error() -> None:
    # Expect a TypeError when passing an invalid type to FinalActions
    with pytest.raises(TypeError):
        FinalActions(3)


def test_final_actions_repr() -> None:
    # Test `FinalActions` with a list of strings
    actions = FinalActions(["action1", "action2"])
    assert repr(actions) == "FinalActions(['action1', 'action2'])"
    # Test with a single string
    actions = FinalActions("action1")
    assert repr(actions) == "FinalActions('action1')"
    # Test with nothing provided
    actions = FinalActions()
    assert repr(actions) == "FinalActions([])"

    # Test with a callable
    def dummy_function() -> None:
        pass

    actions = FinalActions(dummy_function)
    assert repr(actions) == "FinalActions(dummy_function)"


def test_final_actions_str() -> None:
    # Test string method of FinalActions
    actions = FinalActions(["action1", "action2"])
    assert str(actions) == "FinalActions(['action1', 'action2'])"


def test_validation_with_preprocessing_pd(tbl_pd) -> None:
    v = (
        Validate(tbl_pd)
        .col_vals_eq(columns="z", value=8)
        .col_vals_eq(columns="z", value=16, pre=lambda df: df.assign(z=df["z"] * 2))
        .interrogate()
    )

    assert v.n_passed()[1] == 4
    assert v.n_passed()[2] == 4


def test_validation_with_preprocessing_pd_use_nw(tbl_pd) -> None:
    v = (
        Validate(tbl_pd)
        .col_vals_eq(columns="z", value=8)
        .col_vals_eq(columns="z", value=16, pre=lambda dfn: dfn.with_columns(z=nw.col("z") * 2))
        .interrogate()
    )

    assert v.n_passed()[1] == 4
    assert v.n_passed()[2] == 4


def test_validation_with_preprocessing_with_fn_pd(tbl_pd) -> None:
    def multiply_z_by_two(df):
        return df.assign(z=df["z"] * 2)

    v = (
        Validate(tbl_pd)
        .col_vals_eq(columns="z", value=8)
        .col_vals_eq(columns="z", value=16, pre=multiply_z_by_two)
        .interrogate()
    )

    assert v.n_passed()[1] == 4
    assert v.n_passed()[2] == 4


def test_validation_with_preprocessing_pl(tbl_pl) -> None:
    v = (
        Validate(tbl_pl)
        .col_vals_eq(columns="z", value=8)
        .col_vals_eq(columns="z", value=16, pre=lambda df: df.with_columns(z=pl.col("z") * 2))
        .interrogate()
    )

    assert v.n_passed()[1] == 4
    assert v.n_passed()[2] == 4


def test_validation_with_preprocessing_pl_use_nw(tbl_pl) -> None:
    v = (
        Validate(tbl_pl)
        .col_vals_eq(columns="z", value=8)
        .col_vals_eq(columns="z", value=16, pre=lambda dfn: dfn.with_columns(z=nw.col("z") * 2))
        .interrogate()
    )

    assert v.n_passed()[1] == 4
    assert v.n_passed()[2] == 4


def test_validation_with_preprocessing_with_fn_pl(tbl_pl) -> None:
    def multiply_z_by_two(df):
        return df.with_columns(z=pl.col("z") * 2)

    v = (
        Validate(tbl_pl)
        .col_vals_eq(columns="z", value=8)
        .col_vals_eq(columns="z", value=16, pre=multiply_z_by_two)
        .interrogate()
    )

    assert v.n_passed()[1] == 4
    assert v.n_passed()[2] == 4


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_validation_with_preprocessing_pyspark(tbl_pyspark) -> None:
    v = (
        Validate(tbl_pyspark)
        .col_vals_eq(columns="z", value=8)
        .col_vals_eq(columns="z", value=16, pre=lambda df: df.withColumn("z", F.col("z") * 2))
        .interrogate()
    )

    assert v.n_passed()[1] == 4
    assert v.n_passed()[2] == 4


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_validation_with_preprocessing_pyspark_use_nw(tbl_pyspark) -> None:
    v = (
        Validate(tbl_pyspark)
        .col_vals_eq(columns="z", value=8)
        .col_vals_eq(columns="z", value=16, pre=lambda dfn: dfn.with_columns(z=nw.col("z") * 2))
        .interrogate()
    )

    assert v.n_passed()[1] == 4
    assert v.n_passed()[2] == 4


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_validation_with_preprocessing_with_fn_pyspark(tbl_pyspark) -> None:
    def multiply_z_by_two(df):
        return df.withColumn("z", F.col("z") * 2)

    v = (
        Validate(tbl_pyspark)
        .col_vals_eq(columns="z", value=8)
        .col_vals_eq(columns="z", value=16, pre=multiply_z_by_two)
        .interrogate()
    )

    assert v.n_passed()[1] == 4
    assert v.n_passed()[2] == 4


@pytest.mark.parametrize("tbl_fixture", TBL_MISSING_LIST)
def test_col_vals_gt(request, tbl_fixture) -> None:
    pl.DataFrame({"x": [1, 2, None, 4], "y": [4, None, 6, 7], "z": [8, None, 8, 8]})

    tbl = request.getfixturevalue(tbl_fixture)

    validation_1 = Validate(tbl).col_vals_gt(columns="x", value=0).interrogate()

    assert validation_1.n_passed(i=1, scalar=True) == 3
    assert validation_1.n_failed(i=1, scalar=True) == 1

    validation_2 = Validate(tbl).col_vals_gt(columns="x", value=0, na_pass=True).interrogate()

    assert validation_2.n_passed(i=1, scalar=True) == 4
    assert validation_2.n_failed(i=1, scalar=True) == 0


@pytest.mark.parametrize(
    "step",
    [
        lambda v, na_pass: v.col_vals_gt(columns="x", value=0, na_pass=na_pass),
        lambda v, na_pass: v.col_vals_between(columns="x", left=0, right=1, na_pass=na_pass),
    ],
    ids=["col_vals_gt", "col_vals_between"],
)
@pytest.mark.parametrize("na_pass", [False, True])
def test_numeric_check_counts_the_nulls_in_an_all_null_object_column(step, na_pass) -> None:
    # Narwhals reports a pandas `object` column with no non-null values as a string column, but
    # the column holds no values at all, so its nulls are counted as they are for a float column
    df = pd.DataFrame({"x": [None, None]})

    info = step(Validate(df), na_pass).interrogate().validation_info[0]

    assert info.eval_error is None
    assert info.n == 2
    assert info.n_passed == (2 if na_pass else 0)
    assert info.n_failed == (0 if na_pass else 2)


def test_numeric_check_still_refuses_an_object_column_of_strings() -> None:
    df = pd.DataFrame({"x": ["a", "b"]})

    info = Validate(df).col_vals_gt(columns="x", value=0).interrogate().validation_info[0]

    assert info.eval_error is True
    assert info.active is False
    assert info.n_passed is None


@pytest.mark.parametrize("tbl_fixture", TBL_MISSING_LIST)
def test_col_vals_lt(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    validation_1 = Validate(tbl).col_vals_lt(columns="x", value=10).interrogate()

    assert validation_1.n_passed(i=1, scalar=True) == 3
    assert validation_1.n_failed(i=1, scalar=True) == 1

    validation_2 = Validate(tbl).col_vals_lt(columns="x", value=10, na_pass=True).interrogate()

    assert validation_2.n_passed(i=1, scalar=True) == 4
    assert validation_2.n_failed(i=1, scalar=True) == 0


@pytest.mark.parametrize("tbl_fixture", TBL_MISSING_LIST)
def test_col_vals_eq(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    validation_1 = Validate(tbl).col_vals_eq(columns="z", value=8).interrogate()

    assert validation_1.n_passed(i=1, scalar=True) == 3
    assert validation_1.n_failed(i=1, scalar=True) == 1

    validation_2 = Validate(tbl).col_vals_eq(columns="z", value=8, na_pass=True).interrogate()

    assert validation_2.n_passed(i=1, scalar=True) == 4
    assert validation_2.n_failed(i=1, scalar=True) == 0


@pytest.mark.parametrize("tbl_fixture", TBL_MISSING_LIST)
def test_col_vals_ne(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    validation_1 = Validate(tbl).col_vals_ne(columns="z", value=7).interrogate()

    assert validation_1.n_passed(i=1, scalar=True) == 3
    assert validation_1.n_failed(i=1, scalar=True) == 1

    validation_2 = Validate(tbl).col_vals_ne(columns="z", value=7, na_pass=True).interrogate()

    assert validation_2.n_passed(i=1, scalar=True) == 4
    assert validation_2.n_failed(i=1, scalar=True) == 0


def _type_mismatch_table(tbl_type: str):
    tbl = pl.DataFrame(
        {
            "a": [1, 2, 3],
            "s": ["x", "y", "z"],
            "d": [datetime.date(2024, 1, day) for day in (1, 2, 3)],
            "f": [1.5, 2.5, 3.5],
        }
    )
    if tbl_type == "polars_lazy":
        return tbl.lazy()
    if tbl_type == "pandas":
        return tbl.to_pandas()
    if tbl_type == "duckdb":
        return ibis.duckdb.connect().create_table("tbl", tbl)
    if tbl_type == "memtable":
        return ibis.memtable(tbl)
    return tbl


TYPE_MISMATCH_TBL_TYPES = ["polars", "polars_lazy", "pandas", "duckdb", "memtable"]


@pytest.mark.parametrize("tbl_type", TYPE_MISMATCH_TBL_TYPES)
@pytest.mark.parametrize(
    "method, kwargs, note",
    [
        # A column compared with a column of another type
        ("col_vals_eq", {"columns": "a", "value": col("s")}, "can't be compared with column 's'"),
        ("col_vals_ne", {"columns": "s", "value": col("a")}, "can't be compared with column 'a'"),
        (
            "col_vals_between",
            {"columns": "a", "left": col("s"), "right": 10},
            "can't be compared with column 's'",
        ),
        # A column compared with a value of another type
        ("col_vals_gt", {"columns": "d", "value": 5}, "can't be compared with the value 5"),
        ("col_vals_eq", {"columns": "s", "value": 5}, "can't be compared with the value 5"),
        # A column checked against a set with a value of another type
        ("col_vals_in_set", {"columns": "a", "set": [1, "2"]}, "the value '2' in the set"),
        ("col_vals_not_in_set", {"columns": "s", "set": ["x", 1]}, "the value 1 in the set"),
        # A column of a type the method can't check
        ("col_vals_lt", {"columns": "s", "value": 5}, "which col_vals_lt() can't check"),
    ],
)
def test_comparison_type_mismatch_is_eval_error(tbl_type, method, kwargs, note) -> None:
    # Instead of crashing `interrogate()` (lazy Polars, DuckDB, Ibis) or silently giving wrong
    # results (pandas, and Polars for dates vs. numbers), the step can't be evaluated
    validation = getattr(Validate(_type_mismatch_table(tbl_type)), method)(**kwargs)
    validation = validation.col_vals_not_null(columns="a").interrogate()

    step = validation.validation_info[0]
    assert step.eval_error is True
    assert step.n_passed is None
    assert note in step.notes["eval_error"]["text"]

    # The other steps are still interrogated
    assert validation.n_passed(i=2, scalar=True) == 3


@pytest.mark.parametrize(
    "method, kwargs",
    [
        ("col_vals_gt", {"value": 5}),
        ("col_vals_between", {"left": 5, "right": datetime.date(2024, 1, 9)}),
        ("col_vals_between", {"left": datetime.date(2024, 1, 1), "right": 5}),
        ("col_vals_outside", {"left": 5, "right": datetime.date(2024, 1, 9)}),
        ("col_vals_outside", {"left": datetime.date(2024, 1, 1), "right": 5}),
    ],
)
def test_object_date_column_type_mismatch_is_eval_error(method, kwargs) -> None:
    # A pandas column built from `datetime.date` values that has a missing value is an object
    # column, so it has no dtype for `_check_comparable()` to classify. pandas then raised a bare
    # `TypeError` on the comparison, which stopped the whole interrogation instead of recording
    # the step as one that can't be evaluated, as the other backends do.
    tbl = pd.DataFrame(
        {
            "d": pd.Series(
                [datetime.date(2024, 1, day) for day in (1, 2, 3)] + [None], dtype="object"
            )
        }
    )
    validation = getattr(Validate(tbl), method)(columns="d", **kwargs)
    validation = validation.col_vals_not_null(columns="d").interrogate()

    step = validation.validation_info[0]
    assert step.eval_error is True
    assert step.n_passed is None
    assert "can't be compared with the value 5" in step.notes["eval_error"]["text"]

    # The other steps are still interrogated
    assert validation.n_passed(i=2, scalar=True) == 3


@pytest.mark.parametrize("tbl_type", TYPE_MISMATCH_TBL_TYPES)
@pytest.mark.parametrize(
    "method, kwargs, n_passed",
    [
        ("col_vals_gt", {"columns": "d", "value": datetime.date(2024, 1, 1)}, 2),
        # Date and datetime columns can be compared with date strings
        ("col_vals_gt", {"columns": "d", "value": "2024-01-01"}, 2),
        # Integers and floats are both numeric
        ("col_vals_gt", {"columns": "a", "value": 1.5}, 2),
        ("col_vals_lt", {"columns": "a", "value": col("f")}, 3),
        ("col_vals_between", {"columns": "a", "left": 0, "right": col("f")}, 3),
        ("col_vals_in_set", {"columns": "a", "set": [1.0, 2.5, None]}, 1),
        ("col_vals_not_in_set", {"columns": "s", "set": ["x"]}, 2),
    ],
)
def test_comparison_compatible_types(tbl_type, method, kwargs, n_passed) -> None:
    validation = getattr(Validate(_type_mismatch_table(tbl_type)), method)(**kwargs).interrogate()

    assert validation.validation_info[0].eval_error is not True
    assert validation.n_passed(i=1, scalar=True) == n_passed


_STRING_STEPS = [
    ("col_vals_regex", {"pattern": "a"}),
    ("col_vals_within_spec", {"spec": "email"}),
    ("col_vals_str_len", {"min_val": 1}),
]


def _arrow_table_as(tbl_type: str, tbl: pa.Table):
    if tbl_type == "polars":
        return pl.from_arrow(tbl)
    if tbl_type == "polars_lazy":
        return pl.from_arrow(tbl).lazy()
    if tbl_type == "pandas_pyarrow":
        return tbl.to_pandas(types_mapper=pd.ArrowDtype)
    if tbl_type == "duckdb":
        return ibis.memtable(tbl)
    return tbl


@pytest.mark.parametrize("tbl_type", ["polars", "polars_lazy", "pandas_pyarrow", "pyarrow"])
@pytest.mark.parametrize("method, kwargs", _STRING_STEPS)
def test_string_steps_count_the_nulls_of_a_null_type_column(tbl_type, method, kwargs) -> None:
    # A column without any values has the null type, which has no string methods; before, these
    # steps crashed `interrogate()`
    tbl = _arrow_table_as(tbl_type, pa.table({"c": pa.nulls(3)}))

    validation = Validate(tbl)
    validation = getattr(validation, method)(columns="c", **kwargs)
    validation = getattr(validation, method)(columns="c", na_pass=True, **kwargs)
    validation = validation.interrogate()

    assert not any(step.eval_error for step in validation.validation_info)
    assert validation.n_passed() == {1: 0, 2: 3}
    assert validation.n_failed() == {1: 3, 2: 0}


@pytest.mark.parametrize(
    "tbl_type", ["polars", "polars_lazy", "pandas_pyarrow", "pyarrow", "duckdb"]
)
@pytest.mark.parametrize("method, kwargs", _STRING_STEPS)
def test_string_steps_on_a_time_column_are_eval_errors(tbl_type, method, kwargs) -> None:
    times = pa.array([datetime.time(9, 30), None], type=pa.time64("us"))
    tbl = _arrow_table_as(tbl_type, pa.table({"c": times}))

    validation = (
        getattr(Validate(tbl), method)(columns="c", **kwargs)
        .col_vals_not_null(columns="c")
        .interrogate()
    )

    step = validation.validation_info[0]
    assert step.eval_error is True
    assert f"is a time, which {method}() can't check" in step.notes["eval_error"]["text"]
    assert validation.n_passed(i=2, scalar=True) == 1


def _categorical_column(categories: str, tbl_type: str):
    values = ["1", "2", "x"] if categories == "strings" else [1, 2, 3]
    if tbl_type == "polars":
        return pl.DataFrame({"c": pl.Series(values, dtype=pl.Categorical)})
    if tbl_type == "polars_enum":
        return pl.DataFrame({"c": pl.Series(values, dtype=pl.Enum(values))})
    if tbl_type == "pandas":
        return pd.DataFrame({"c": pd.Categorical(values)})
    column = pa.array(values).dictionary_encode()
    if tbl_type == "pandas_pyarrow":
        return pd.DataFrame({"c": pd.Series(column, dtype=pd.ArrowDtype(column.type))})
    return pa.table({"c": column})


@pytest.mark.parametrize(
    "categories, tbl_type",
    [
        ("strings", "polars"),
        ("strings", "polars_enum"),
        ("strings", "pandas"),
        ("strings", "pandas_pyarrow"),
        ("strings", "pyarrow"),
        ("numbers", "pandas"),
        ("numbers", "pandas_pyarrow"),
        ("numbers", "pyarrow"),
    ],
)
@pytest.mark.parametrize("method", ["col_vals_in_set", "col_vals_not_in_set"])
def test_set_of_another_type_on_a_categorical_column_is_eval_error(
    categories, tbl_type, method
) -> None:
    # A categorical column has the type of its categories; before, a set of another type crashed
    # `interrogate()` on Polars and PyArrow (and on pandas, no value matched)
    tbl = _categorical_column(categories, tbl_type)
    good_set, bad_set = (["1", "2"], [1, 2]) if categories == "strings" else ([1, 2], ["1", "2"])

    validation = (
        getattr(Validate(tbl), method)(columns="c", set=bad_set)
        .col_vals_not_null(columns="c")
        .interrogate()
    )
    step = validation.validation_info[0]
    assert step.eval_error is True
    message = step.notes["eval_error"]["text"]
    assert f"can't be compared with the value {bad_set[0]!r} in the set" in message
    assert validation.n_passed(i=2, scalar=True) == 3

    validation = getattr(Validate(tbl), method)(columns="c", set=good_set).interrogate()
    assert validation.validation_info[0].eval_error is not True
    assert validation.n_passed(i=1, scalar=True) == (2 if method == "col_vals_in_set" else 1)


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_set_of_another_type_on_pyspark_is_eval_error() -> None:
    tbl = get_spark_session().createDataFrame([("1",), ("2",), ("x",)], ["c"])

    validation = Validate(tbl).col_vals_in_set(columns="c", set=[1, 2]).interrogate()

    step = validation.validation_info[0]
    assert step.eval_error is True
    assert "can't be compared with the value 1 in the set" in step.notes["eval_error"]["text"]


def _decimal_time_table(tbl_type: str):
    # A decimal column (e.g., a `DECIMAL(10, 2)` database column), float and integer columns, and
    # a time column (with microsecond precision, as in a database)
    tbl = pa.table(
        {
            "amt": pa.array(
                [Decimal("1.10"), Decimal("2.25"), None, Decimal("4.00")], pa.decimal128(10, 2)
            ),
            "f": pa.array([1.5, 2.5, None, 4.5], pa.float64()),
            "a": pa.array([1, 2, None, 4], pa.int64()),
            "t": pa.array(
                [datetime.time(9, 0), datetime.time(10, 30), None, datetime.time(12, 0)],
                pa.time64("us"),
            ),
        }
    )
    if tbl_type == "polars":
        return pl.from_arrow(tbl)
    if tbl_type == "polars_lazy":
        return pl.from_arrow(tbl).lazy()
    if tbl_type == "pandas":
        return tbl.to_pandas()
    if tbl_type == "duckdb":
        return ibis.duckdb.connect().create_table("tbl", tbl)
    return ibis.memtable(tbl)


@pytest.mark.parametrize("tbl_type", TYPE_MISMATCH_TBL_TYPES)
@pytest.mark.parametrize(
    "method, kwargs, n_passed, brief",
    [
        # `Decimal` values against decimal, float, and integer columns
        (
            "col_vals_gt",
            {"columns": "amt", "value": Decimal("2.2")},
            2,
            "Expect that values in `amt` should be > `2.2`.",
        ),
        (
            "col_vals_le",
            {"columns": "f", "value": Decimal("2.5")},
            2,
            "Expect that values in `f` should be <= `2.5`.",
        ),
        (
            "col_vals_eq",
            {"columns": "a", "value": Decimal("2")},
            1,
            "Expect that values in `a` should be == `2`.",
        ),
        (
            "col_vals_between",
            {"columns": "amt", "left": Decimal("1.1"), "right": Decimal("4.0")},
            3,
            "Expect that values in `amt` should be between `1.1` and `4.0`.",
        ),
        (
            "col_vals_outside",
            {"columns": "f", "left": Decimal("2"), "right": Decimal("4")},
            2,
            "Expect that values in `f` should not be between `2` and `4`.",
        ),
        # `time` values against a time column
        (
            "col_vals_gt",
            {"columns": "t", "value": datetime.time(10, 0)},
            2,
            "Expect that values in `t` should be > `10:00:00`.",
        ),
        (
            "col_vals_between",
            {"columns": "t", "left": datetime.time(9, 0), "right": datetime.time(11, 0)},
            2,
            "Expect that values in `t` should be between `09:00:00` and `11:00:00`.",
        ),
    ],
)
def test_comparison_decimal_and_time_values(tbl_type, method, kwargs, n_passed, brief) -> None:
    # A `Decimal` or `time` value used to crash `interrogate()` when the autobrief was written
    # (and, for a pandas float column with missing values, when compared with a `Decimal`)
    validation = getattr(Validate(_decimal_time_table(tbl_type)), method)(**kwargs).interrogate()

    step = validation.validation_info[0]
    assert step.eval_error is not True
    assert step.autobrief == brief
    assert validation.n_passed(i=1, scalar=True) == n_passed
    assert validation.n_failed(i=1, scalar=True) == 4 - n_passed


@pytest.mark.parametrize(
    "method, kwargs, n_passed",
    [
        ("col_vals_eq", {"value": 2}, 1),
        ("col_vals_ne", {"value": 2}, 1),
        ("col_vals_gt", {"value": 1}, 2),
        ("col_vals_gt", {"value": 1.5}, 1),
        ("col_vals_ge", {"value": 2}, 1),
        ("col_vals_lt", {"value": 2}, 1),
        ("col_vals_le", {"value": np.int64(2)}, 2),
        ("col_vals_between", {"left": 2, "right": 3}, 1),
        ("col_vals_outside", {"left": 2, "right": 3}, 1),
    ],
)
def test_comparison_integer_pandas_decimal_column(method, kwargs, n_passed) -> None:
    # pandas reads a Parquet decimal column as an `object` column of `Decimal` values. Comparing
    # them with an integer gave `False` for every `==` and raised a `TypeError` for `<` and `>`.
    tbl = pa.table(
        {"amt": pa.array([None, Decimal("1.50"), Decimal("2.00")], pa.decimal128(10, 2))}
    ).to_pandas()
    assert tbl["amt"].dtype == object

    validation = getattr(Validate(tbl), method)(columns="amt", **kwargs).interrogate()

    assert validation.n_passed(i=1, scalar=True) == n_passed
    assert validation.n_failed(i=1, scalar=True) == 3 - n_passed


@pytest.mark.parametrize("tbl_type", ["pandas", "polars"])
@pytest.mark.parametrize(
    "method, args, n_passed",
    [
        ("col_vals_eq", (1.1,), 1),
        ("col_vals_ne", (1.1,), 1),
        ("col_vals_gt", (1.1,), 1),
        ("col_vals_ge", (1.1,), 2),
        ("col_vals_lt", (2.2,), 1),
        ("col_vals_le", (2.2,), 2),
        ("col_vals_ge", (np.float64(1.1),), 2),
        ("col_vals_between", (1.1, 2.2), 2),
        ("col_vals_outside", (1.1, 2.2), 0),
        ("col_vals_in_set", ([1.1, 2.2],), 2),
        ("col_vals_in_set", ([1, 2.2, None],), 2),
        ("col_vals_not_in_set", ([1.1],), 1),
    ],
)
def test_comparison_float_decimal_column(tbl_type, method, args, n_passed) -> None:
    # `Decimal("1.1")` isn't equal to the float `1.1`, which is slightly larger, so pandas `object`
    # columns gave a different result than the other backends
    data = {"amt": [None, Decimal("1.1"), Decimal("2.2")]}
    tbl = pd.DataFrame(data) if tbl_type == "pandas" else pl.DataFrame(data)

    validation = getattr(Validate(tbl), method)("amt", *args).interrogate()

    assert validation.n_passed(i=1, scalar=True) == n_passed
    assert validation.n_failed(i=1, scalar=True) == 3 - n_passed


def test_comparison_infinity_pandas_decimal_column() -> None:
    # (not tested with Polars, whose version 1.33 doesn't compare decimals with infinity)
    tbl = pd.DataFrame({"amt": [None, Decimal("1.1"), Decimal("2.2")]})

    validation = Validate(tbl).col_vals_lt(columns="amt", value=float("inf")).interrogate()

    assert validation.n_passed(i=1, scalar=True) == 2


def _decimal_and_float_columns() -> dict[str, list]:
    # Equal, smaller, larger, and missing on either side
    return {
        "net": [Decimal("1.10"), Decimal("2.20"), Decimal("3.35"), None, Decimal("5.50")],
        "gross": [1.1, 2.3, 3.3, 4.4, float("nan")],
        "cap": [
            Decimal("1.10"),
            Decimal("9.00"),
            Decimal("9.00"),
            Decimal("9.00"),
            Decimal("9.00"),
        ],
    }


@pytest.mark.parametrize("na_pass", [False, True])
@pytest.mark.parametrize(
    "method, args, inclusive, n_passed",
    [
        ("col_vals_eq", ("net", col("gross")), None, 1),
        ("col_vals_ne", ("net", col("gross")), None, 2),
        ("col_vals_ge", ("net", col("gross")), None, 2),
        ("col_vals_le", ("net", col("gross")), None, 2),
        ("col_vals_gt", ("net", col("gross")), None, 1),
        ("col_vals_lt", ("net", col("gross")), None, 1),
        ("col_vals_eq", ("gross", col("net")), None, 1),
        ("col_vals_ne", ("gross", col("net")), None, 2),
        ("col_vals_ge", ("gross", col("net")), None, 2),
        ("col_vals_le", ("gross", col("net")), None, 2),
        ("col_vals_gt", ("gross", col("net")), None, 1),
        ("col_vals_lt", ("gross", col("net")), None, 1),
        ("col_vals_between", ("net", col("gross"), 9.9), (True, True), 2),
        ("col_vals_between", ("net", col("gross"), 9.9), (False, True), 1),
        ("col_vals_between", ("net", 1.1, col("gross")), (True, True), 2),
        ("col_vals_between", ("net", 1.1, col("gross")), (True, False), 1),
        ("col_vals_between", ("net", col("gross"), col("cap")), (True, True), 2),
        ("col_vals_between", ("net", col("gross"), col("cap")), (True, False), 1),
        ("col_vals_between", ("gross", col("net"), 9), (True, True), 2),
        ("col_vals_outside", ("net", col("gross"), 9.9), (True, True), 1),
        ("col_vals_outside", ("net", col("gross"), 9.9), (False, True), 2),
        ("col_vals_outside", ("net", col("gross"), col("cap")), (True, True), 1),
        ("col_vals_outside", ("gross", col("net"), 9), (True, True), 1),
    ],
)
def test_comparison_pandas_decimal_and_float_columns(
    na_pass, method, args, inclusive, n_passed
) -> None:
    # pandas compared the `Decimal` objects with the exact binary value of the floats, so `1.10`
    # wasn't equal to `1.1`, and a missing value could raise `decimal.InvalidOperation`
    tbl = pd.DataFrame(_decimal_and_float_columns())
    kwargs = {} if inclusive is None else {"inclusive": inclusive}

    validation = getattr(Validate(tbl), method)(*args, na_pass=na_pass, **kwargs).interrogate()

    # The last two rows have a missing value
    n_expected = n_passed + 2 * na_pass
    assert validation.n_passed(i=1, scalar=True) == n_expected
    assert validation.n_failed(i=1, scalar=True) == 5 - n_expected

    # The extracts have the values of the table, not the floats they're compared as
    extract = validation.get_data_extracts(i=1, frame=True)
    assert len(extract) == 5 - n_expected
    for name in ("net", "cap"):
        assert extract[name].tolist() == tbl[name].loc[extract.index].tolist()
        assert all(value is None or isinstance(value, Decimal) for value in extract[name])


def test_comparison_decimal_and_float_columns_same_as_polars() -> None:
    data = _decimal_and_float_columns()

    n_passed = [
        Validate(tbl)
        .col_vals_eq("net", col("gross"))
        .col_vals_lt("gross", col("net"), na_pass=True)
        .col_vals_between("net", col("gross"), col("cap"), inclusive=(True, False))
        .col_vals_outside("net", col("gross"), 9.9)
        .interrogate()
        .n_passed(scalar=False)
        for tbl in (pd.DataFrame(data), pl.DataFrame(data))
    ]

    assert n_passed[0] == n_passed[1] == {1: 1, 2: 3, 3: 1, 4: 1}


@pytest.mark.parametrize("dtype", ["int64", "Int64"])
def test_comparison_integer_and_pandas_decimal_column_with_missing(dtype) -> None:
    # pandas can't order integers and an `object` column that has a missing value
    prices = [Decimal("1.50"), Decimal("2.00"), Decimal("2.50"), None]
    tbl = pd.DataFrame({"qty": pd.array([1, 2, 3, 4], dtype=dtype), "price": prices})

    validation = (
        Validate(tbl)
        .col_vals_lt("qty", col("price"))
        .col_vals_ge("qty", col("price"), na_pass=True)
        .col_vals_le("price", col("qty"))
        .col_vals_ne("qty", col("price"))
        .col_vals_between("qty", col("price"), 3)
        .col_vals_outside("qty", 0, col("price"))
        .interrogate()
    )

    assert validation.n_passed(scalar=False) == {1: 1, 2: 3, 3: 2, 4: 2, 5: 2, 6: 1}
    assert validation.get_data_extracts(i=1, frame=True)["qty"].dtype == dtype


@pytest.mark.parametrize("missing", [None, pd.NA, float("nan"), np.float32("nan"), Decimal("NaN")])
@pytest.mark.parametrize("dtype", ["float64", "Float64", "object"])
@pytest.mark.parametrize("column, other", [("net", "gross"), ("gross", "net")])
def test_comparison_missing_and_infinite_pandas_decimal_column(
    missing, dtype, column, other
) -> None:
    inf = float("inf")
    tbl = pd.DataFrame(
        {
            "net": [Decimal("1.1"), missing, Decimal("Infinity"), Decimal("-Infinity")],
            "gross": pd.Series([1.1, 2.2, inf, -inf], dtype=dtype),
        }
    )

    validation = (
        Validate(tbl)
        .col_vals_eq(column, col(other))
        .col_vals_ne(column, col(other))
        .col_vals_ge(column, col(other))
        .col_vals_lt(column, col(other))
        .col_vals_between(column, col(other), inf)
        .col_vals_outside(column, col(other), inf)
        .interrogate()
    )

    assert validation.n_passed(scalar=False) == {1: 3, 2: 0, 3: 3, 4: 0, 5: 3, 6: 0}


@pytest.mark.parametrize(
    "value, other, n_passed",
    [
        (2**53 + 1, float(2**53), 1),  # as a float, 2**53 + 1 is the same as 2**53
        (np.int64(2), 2.0, 2),
        (True, 1.0, 2),
        ("a", 2.0, 1),
    ],
)
def test_comparison_mixed_pandas_decimal_column(value, other, n_passed) -> None:
    # Only a column of nothing but `Decimal` and missing values is compared as floats
    tbl = pd.DataFrame({"x": pd.Series([Decimal("1.5"), value], dtype=object), "y": [1.5, other]})

    validation = Validate(tbl).col_vals_eq("x", col("y")).col_vals_eq("y", col("x")).interrogate()

    assert validation.n_passed(scalar=False) == {1: n_passed, 2: n_passed}
    extract = validation.get_data_extracts(i=1, frame=True)
    assert [type(v) for v in extract["x"]] == [type(value)] * (2 - n_passed)


@pytest.mark.parametrize(
    "values", [[Decimal("1.1"), Decimal("2.2"), None], pd.Series([1, 2, pd.NA], dtype=object)]
)
def test_comparison_pandas_object_column_named_self(values) -> None:
    # A column of this name can't be passed to the `assign()` method of a pandas DataFrame
    tbl = pd.DataFrame({"self": values, "low": [1.1, 2.3, 3.3]})
    n_equal = int(tbl["self"][0] == Decimal("1.1"))

    validation = (
        Validate(tbl)
        .col_vals_eq("self", col("low"))
        .col_vals_between("self", col("low"), 9)
        .col_vals_outside("self", col("low"), 9)
        .interrogate()
    )

    assert validation.n_passed(scalar=False) == {1: n_equal, 2: n_equal, 3: 2 - n_equal}


def test_comparison_large_values_pandas_decimal_column() -> None:
    # Only the comparison with the float column is made with floats, where 2**53 + 1 is 2**53
    tbl = pd.DataFrame(
        {
            "id": [Decimal(2**53 + 1)],
            "id_float": [float(2**53)],
            "id_int": [2**53],
            "id_decimal": [Decimal(2**53)],
        }
    )

    validation = (
        Validate(tbl)
        .col_vals_eq("id", col("id_float"))
        .col_vals_eq("id", col("id_int"))
        .col_vals_eq("id", col("id_decimal"))
        .col_vals_between("id", col("id_float"), col("id_int"))
        .col_vals_between("id", col("id_float"), col("id_decimal"))
        .col_vals_between("id", col("id_float"), 2**53)
        .interrogate()
    )

    assert validation.n_passed(scalar=False) == {1: 1, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0}


@pytest.mark.parametrize("tbl_type", ["pandas", "polars"])
@pytest.mark.parametrize(
    "kwargs",
    [
        {"allowed": [1.1, 2.2]},
        {"allowed": [1.1], "min_val": 2.2, "max_val": 2.2},
        {"min_val": 1.1, "max_val": 2.2},
    ],
)
def test_missing_only_coded_float_decimal_column(tbl_type, kwargs) -> None:
    # The missing codes and the allowed values are compared as written as well
    data = {"amt": [None, Decimal("1.1"), Decimal("2.2"), Decimal("-9.9"), Decimal("3.3")]}
    tbl = pd.DataFrame(data) if tbl_type == "pandas" else pl.DataFrame(data)
    missing = MissingSpec(reasons={-9.9: "refused"})

    validation = (
        Validate(tbl).col_missing_only_coded(columns="amt", missing=missing, **kwargs).interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 4


def test_comparison_large_integer_pandas_decimal_column() -> None:
    # as a `float`, 2**53 + 1 is the same as 2**53
    tbl = pd.DataFrame({"id": [Decimal(2**53)]})

    validation = Validate(tbl).col_vals_eq(columns="id", value=2**53 + 1).interrogate()

    assert validation.n_passed(i=1, scalar=True) == 0


@pytest.mark.parametrize("n_missing", [0, 100])
def test_integer_segment_and_range_pandas_decimal_column(n_missing) -> None:
    # with 100 missing values at the start, Narwhals reports a string column
    amt = [None] * n_missing + [Decimal("1.50"), Decimal("2.00"), Decimal("-99")]
    tbl = pd.DataFrame({"amt": amt, "x": range(len(amt))})

    validation = (
        Validate(tbl)
        .col_vals_not_null(columns="x", segments=("amt", 2))
        .col_missing_only_coded(
            columns="amt", missing=MissingSpec(reasons={-99: "refused"}), min_val=0, max_val=10
        )
        .interrogate()
    )

    assert validation.n_passed(scalar=False) == {1: 1, 2: n_missing + 3}


# Columns `a` and `b` with nulls in `a` only, in `b` only, or in both, and the expected
# (n_passed, n_failed) for `col_vals_eq()`/`col_vals_ne()` with `na_pass=False`/`True`. A row with
# a missing value on either side fails (or passes with `na_pass=True`); the others are compared.
COLUMN_COMPARISON_NULL_CASES = {
    "a_only": (
        {"a": [1, 2, None, 5, 2, 7], "b": [1, 3, 3, 4, 2, 7]},
        {("eq", False): (3, 3), ("eq", True): (4, 2), ("ne", False): (2, 4), ("ne", True): (3, 3)},
    ),
    "b_only": (
        {"a": [1, 2, 3, 4, 2, 7], "b": [1, None, 4, None, 2, 8]},
        {("eq", False): (2, 4), ("eq", True): (4, 2), ("ne", False): (2, 4), ("ne", True): (4, 2)},
    ),
    "both": (
        {"a": [1, 2, None, 5, 2, None], "b": [1, None, 3, 4, 2, None]},
        {("eq", False): (2, 4), ("eq", True): (5, 1), ("ne", False): (1, 5), ("ne", True): (4, 2)},
    ),
}


@pytest.mark.parametrize(
    "tbl_type",
    ["polars", "polars_lazy", "pandas", "pandas_nullable", "pandas_object", "duckdb", "memtable"],
)
@pytest.mark.parametrize("nulls", list(COLUMN_COMPARISON_NULL_CASES))
@pytest.mark.parametrize("method", ["eq", "ne"])
@pytest.mark.parametrize("na_pass", [False, True])
def test_col_vals_eq_ne_column_missing_values(tbl_type, nulls, method, na_pass) -> None:
    data, expected = COLUMN_COMPARISON_NULL_CASES[nulls]

    tbl = pl.DataFrame(data)
    if tbl_type == "polars_lazy":
        tbl = tbl.lazy()
    elif tbl_type == "pandas":
        # Nulls become NaN in float64 columns
        tbl = tbl.to_pandas()
    elif tbl_type == "pandas_nullable":
        # `Int64` columns, where comparisons with `<NA>` give `<NA>`
        tbl = tbl.to_pandas().convert_dtypes()
    elif tbl_type == "pandas_object":
        # `object` columns holding `pd.NA` (a column without nulls stays `int64`)
        tbl = pd.DataFrame(
            {
                k: pd.Series([pd.NA if x is None else x for x in v], dtype=object)
                if None in v
                else v
                for k, v in data.items()
            }
        )
    elif tbl_type == "duckdb":
        tbl = ibis.duckdb.connect().create_table("tbl", tbl)
    elif tbl_type == "memtable":
        tbl = ibis.memtable(tbl)

    validation = getattr(Validate(tbl), f"col_vals_{method}")(
        columns="a", value=col("b"), na_pass=na_pass
    ).interrogate()

    assert (
        validation.n_passed(i=1, scalar=True),
        validation.n_failed(i=1, scalar=True),
    ) == expected[(method, na_pass)]


@pytest.mark.parametrize("tbl_fixture", TBL_MISSING_LIST)
def test_col_vals_eq_string(request, tbl_fixture) -> None:
    """Test `col_vals_eq()` with string values (numeric columns cast to string)."""
    import narwhals as nw

    tbl = request.getfixturevalue(tbl_fixture)

    # Convert numeric column to string for string comparison testing
    tbl_nw = nw.from_native(tbl)
    tbl_str = tbl_nw.with_columns(z_str=nw.col("z").cast(nw.String))
    tbl_with_str = nw.to_native(tbl_str)

    # Test string equality: `z` column has values [8, None, 8, 8], so `8` should match 3 rows
    validation_1 = Validate(tbl_with_str).col_vals_eq(columns="z_str", value="8").interrogate()

    # Check that validation runs successfully
    assert validation_1.validation_info[0].active is True
    assert validation_1.validation_info[0].eval_error is None
    assert validation_1.n_passed(i=1, scalar=True) == 3  # Three "8"s match
    assert validation_1.n_failed(i=1, scalar=True) == 1  # One non-matching value

    # Test string equality with `na_pass=True`: behavior may vary by backend
    validation_2 = (
        Validate(tbl_with_str).col_vals_eq(columns="z_str", value="8", na_pass=True).interrogate()
    )

    # Check that validation runs successfully
    assert validation_2.validation_info[0].active is True
    assert validation_2.validation_info[0].eval_error is None
    # Note: na_pass behavior may differ between backends for string casting
    assert validation_2.n_passed(i=1, scalar=True) >= 3  # At least the three `8`s should pass


@pytest.mark.parametrize("tbl_fixture", TBL_MISSING_LIST)
def test_col_vals_ne_string(request, tbl_fixture) -> None:
    """Test `col_vals_ne()` with string values (numeric columns cast to string)."""
    import narwhals as nw

    tbl = request.getfixturevalue(tbl_fixture)

    # Convert numeric column to string for string comparison testing
    tbl_nw = nw.from_native(tbl)
    tbl_str = tbl_nw.with_columns(z_str=nw.col("z").cast(nw.String))
    tbl_with_str = nw.to_native(tbl_str)

    # Test string inequality: `z` column has values [8, None, 8, 8], so `9` != should
    # match all non-Null rows
    validation_1 = Validate(tbl_with_str).col_vals_ne(columns="z_str", value="9").interrogate()

    # Check that validation runs successfully
    assert validation_1.validation_info[0].active is True
    assert validation_1.validation_info[0].eval_error is None
    assert validation_1.n_passed(i=1, scalar=True) >= 3  # At least the three `8`s are != `9`
    assert validation_1.n_failed(i=1, scalar=True) <= 1  # At most one failing value

    # Test string inequality with na_pass=True
    validation_2 = (
        Validate(tbl_with_str).col_vals_ne(columns="z_str", value="9", na_pass=True).interrogate()
    )

    # Check that validation runs successfully
    assert validation_2.validation_info[0].active is True
    assert validation_2.validation_info[0].eval_error is None
    assert validation_2.n_passed(i=1, scalar=True) >= 3  # At least the three `8`s should pass
    assert validation_2.n_failed(i=1, scalar=True) <= 1  # At most one failure


@pytest.mark.parametrize("tbl_fixture", TBL_MISSING_LIST)
def test_col_vals_ge(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    validation_1 = Validate(tbl).col_vals_ge(columns="x", value=1).interrogate()

    assert validation_1.n_passed(i=1, scalar=True) == 3
    assert validation_1.n_failed(i=1, scalar=True) == 1

    validation_2 = Validate(tbl).col_vals_ge(columns="x", value=1, na_pass=True).interrogate()

    assert validation_2.n_passed(i=1, scalar=True) == 4


@pytest.mark.parametrize("tbl_fixture", TBL_MISSING_LIST)
def test_col_vals_le(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    validation_1 = Validate(tbl).col_vals_le(columns="x", value=4).interrogate()

    assert validation_1.n_passed(i=1, scalar=True) == 3
    assert validation_1.n_failed(i=1, scalar=True) == 1

    validation_2 = Validate(tbl).col_vals_le(columns="x", value=4, na_pass=True).interrogate()

    assert validation_2.n_passed(i=1, scalar=True) == 4
    assert validation_2.n_failed(i=1, scalar=True) == 0


@pytest.mark.parametrize("tbl_fixture", TBL_MISSING_LIST)
def test_col_vals_between(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    validation_1 = Validate(tbl).col_vals_between(columns="x", left=1, right=4).interrogate()

    assert validation_1.n_passed(i=1, scalar=True) == 3
    assert validation_1.n_failed(i=1, scalar=True) == 1

    validation_2 = (
        Validate(tbl).col_vals_between(columns="x", left=1, right=4, na_pass=True).interrogate()
    )

    assert validation_2.n_passed(i=1, scalar=True) == 4
    assert validation_2.n_failed(i=1, scalar=True) == 0

    validation_3 = (
        Validate(tbl).col_vals_between(columns="x", left=11, right=14, na_pass=False).interrogate()
    )

    assert validation_3.n_passed(i=1, scalar=True) == 0
    assert validation_3.n_failed(i=1, scalar=True) == 4

    validation_4 = (
        Validate(tbl).col_vals_between(columns="x", left=11, right=14, na_pass=True).interrogate()
    )

    assert validation_4.n_passed(i=1, scalar=True) == 1
    assert validation_4.n_failed(i=1, scalar=True) == 3

    validtion_5 = (
        Validate(tbl)
        .col_vals_between(columns="x", left=1, right=4, inclusive=(False, True), na_pass=True)
        .interrogate()
    )

    assert validtion_5.n_passed(i=1, scalar=True) == 3
    assert validtion_5.n_failed(i=1, scalar=True) == 1

    validation_6 = (
        Validate(tbl)
        .col_vals_between(columns="x", left=1, right=4, inclusive=(True, False), na_pass=True)
        .interrogate()
    )

    assert validation_6.n_passed(i=1, scalar=True) == 3
    assert validation_6.n_failed(i=1, scalar=True) == 1

    validation_7 = (
        Validate(tbl)
        .col_vals_between(columns="x", left=1, right=4, inclusive=(False, False), na_pass=True)
        .interrogate()
    )

    assert validation_7.n_passed(i=1, scalar=True) == 2
    assert validation_7.n_failed(i=1, scalar=True) == 2

    validation_8 = (
        Validate(tbl)
        .col_vals_between(columns="x", left=1, right=4, inclusive=(False, False), na_pass=False)
        .interrogate()
    )

    assert validation_8.n_passed(i=1, scalar=True) == 1
    assert validation_8.n_failed(i=1, scalar=True) == 3


@pytest.mark.parametrize("tbl_fixture", TBL_MISSING_LIST)
def test_col_vals_outside(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    validation_1 = Validate(tbl).col_vals_outside(columns="x", left=5, right=8).interrogate()

    assert validation_1.n_passed(i=1, scalar=True) == 3
    assert validation_1.n_failed(i=1, scalar=True) == 1

    validation_2 = (
        Validate(tbl).col_vals_outside(columns="x", left=5, right=8, na_pass=True).interrogate()
    )

    assert validation_2.n_passed(i=1, scalar=True) == 4
    assert validation_2.n_failed(i=1, scalar=True) == 0

    validation_3 = (
        Validate(tbl).col_vals_outside(columns="x", left=4, right=8, na_pass=False).interrogate()
    )

    assert validation_3.n_passed(i=1, scalar=True) == 2
    assert validation_3.n_failed(i=1, scalar=True) == 2

    validation_4 = (
        Validate(tbl).col_vals_outside(columns="x", left=-4, right=1, na_pass=False).interrogate()
    )

    assert validation_4.n_passed(i=1, scalar=True) == 2
    assert validation_4.n_failed(i=1, scalar=True) == 2

    validation_5 = (
        Validate(tbl)
        .col_vals_outside(columns="x", left=1, right=4, inclusive=(True, True), na_pass=False)
        .interrogate()
    )

    assert validation_5.n_passed(i=1, scalar=True) == 0
    assert validation_5.n_failed(i=1, scalar=True) == 4

    validation_6 = (
        Validate(tbl)
        .col_vals_outside(columns="x", left=1, right=4, inclusive=(True, True), na_pass=True)
        .interrogate()
    )

    assert validation_6.n_passed(i=1, scalar=True) == 1
    assert validation_6.n_failed(i=1, scalar=True) == 3

    validation_7 = (
        Validate(tbl)
        .col_vals_outside(columns="x", left=4, right=8, inclusive=(False, True), na_pass=False)
        .interrogate()
    )

    assert validation_7.n_passed(i=1, scalar=True) == 3
    assert validation_7.n_failed(i=1, scalar=True) == 1

    validation_8 = (
        Validate(tbl)
        .col_vals_outside(columns="x", left=-4, right=1, inclusive=(True, False), na_pass=False)
        .interrogate()
    )

    assert validation_8.n_passed(i=1, scalar=True) == 3
    assert validation_8.n_failed(i=1, scalar=True) == 1

    validation_9 = (
        Validate(tbl)
        .col_vals_outside(columns="x", left=1, right=4, inclusive=(False, False), na_pass=True)
        .interrogate()
    )

    assert validation_9.n_passed(i=1, scalar=True) == 3
    assert validation_9.n_failed(i=1, scalar=True) == 1

    validation_10 = (
        Validate(tbl)
        .col_vals_outside(columns="x", left=1, right=4, inclusive=(False, False), na_pass=False)
        .interrogate()
    )

    assert validation_10.n_passed(i=1, scalar=True) == 2
    assert validation_10.n_failed(i=1, scalar=True) == 2


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_col_vals_in_set(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    validation_1 = Validate(tbl).col_vals_in_set(columns="x", set=[1, 2, 3, 4]).interrogate()

    assert validation_1.n_passed(i=1, scalar=True) == 4
    assert validation_1.n_failed(i=1, scalar=True) == 0

    validation_2 = Validate(tbl).col_vals_in_set(columns="x", set=[1, 2, 3]).interrogate()

    assert validation_2.n_passed(i=1, scalar=True) == 3
    assert validation_2.n_failed(i=1, scalar=True) == 1


def test_validation_with_pre_function_returning_different_type() -> None:
    tbl = pl.DataFrame({"numbers": [1, 2, 3, 4, 5]})

    # Pre function that converts to string representation
    def convert_to_string(df):
        return df.with_columns(pl.col("numbers").cast(pl.String).alias("numbers_str"))

    validation = (
        Validate(tbl)
        .col_vals_regex(columns="numbers_str", pattern=r"^\d+$", pre=convert_to_string)
        .interrogate()
    )

    # Should pass since all numbers become valid string digits
    assert validation.all_passed()


def test_validation_with_segments_and_pre() -> None:
    tbl = pl.DataFrame(
        {"category": ["A", "A", "B", "B"], "value": [10, 20, 30, 40], "multiplier": [2, 3, 4, 5]}
    )

    # Pre function that creates a new column
    def add_computed_col(df):
        return df.with_columns((pl.col("value") * pl.col("multiplier")).alias("computed"))

    validation = (
        Validate(tbl)
        .col_vals_gt(
            columns="computed",
            value=50,
            pre=add_computed_col,
            segments=[("category", "A"), ("category", "B")],
        )
        .interrogate()
    )

    # Should have run validation for both segments
    assert len(validation.validation_info) == 2


def test_validation_error_handling_in_pre() -> None:
    tbl = pl.DataFrame({"values": [1, 2, 3]})

    def failing_pre(df):
        raise ValueError("Pre function failed")

    validation = Validate(tbl).col_vals_gt(columns="values", value=0, pre=failing_pre).interrogate()

    # Should handle the error gracefully
    assert len(validation.validation_info) == 1
    # The step should be marked as having an eval_error
    assert validation.validation_info[0].eval_error is True


def test_validation_pre_zero_rows() -> None:
    """Test that validation handles zero-row tables from preconditions gracefully."""
    tbl = pl.DataFrame({"a": [1, 2, 3, 4, 5]})

    def keep_big_values(df):
        return df.filter(pl.col("a") > 10)

    validation = (
        Validate(tbl).col_vals_lt(columns="a", value=100, pre=keep_big_values).interrogate()
    )

    # Should handle zero-row table gracefully
    assert len(validation.validation_info) == 1

    # The step should be marked as having an eval_error
    assert validation.validation_info[0].eval_error is True

    # The step should be marked as inactive
    assert validation.validation_info[0].active is False

    # The validation should have processed timing information
    assert validation.validation_info[0].proc_duration_s is not None
    assert validation.validation_info[0].time_processed is not None


def test_validation_pre_zero_rows_with_multiple_steps() -> None:
    """Test that zero-row precondition doesn't affect subsequent validation steps."""
    tbl = pl.DataFrame({"a": [1, 2, 3, 4, 5], "b": [10, 20, 30, 40, 50]})

    def keep_big_values(df):
        return df.filter(pl.col("a") > 10)

    validation = (
        Validate(tbl)
        .col_vals_lt(columns="a", value=100, pre=keep_big_values)
        .col_vals_gt(columns="b", value=0)  # This should still run
        .interrogate()
    )

    # Should have two validation steps
    assert len(validation.validation_info) == 2

    # First step should have eval_error due to zero rows
    assert validation.validation_info[0].eval_error is True
    assert validation.validation_info[0].active is False

    # Second step should run successfully
    assert validation.validation_info[1].eval_error is None
    assert validation.validation_info[1].active is True
    assert validation.validation_info[1].all_passed is True


def test_validation_segments_zero_rows() -> None:
    """Test that validation handles zero-row tables from segmentation gracefully."""

    tbl = pl.DataFrame({"a": [1, 2, 3, 4, 5], "category": ["A", "A", "B", "B", "B"]})

    # Segment by a category that doesn't exist
    validation = (
        Validate(tbl).col_vals_lt(columns="a", value=100, segments=("category", "C")).interrogate()
    )

    # Should handle zero-row segment gracefully
    assert len(validation.validation_info) == 1

    # The step should be marked as having an eval_error
    assert validation.validation_info[0].eval_error is True

    # The step should be marked as inactive
    assert validation.validation_info[0].active is False


def test_validation_table_level_assertions_zero_rows() -> None:
    """Test that table-level assertions work correctly with zero-row preconditions.

    Table-level assertions (col_schema_match(), row_count_match(), col_count_match(), etc.) should
    still execute even when preprocessing results in zero rows, since they operate on the table
    structure rather than row content. This is different from row-based validations which should
    error when there are no rows to validate.
    """

    tbl = pl.DataFrame({"a": [1, 2, 3, 4, 5], "b": [10, 20, 30, 40, 50]})

    def filter_to_zero_rows(df):
        return df.filter(pl.col("a") > 100)

    # Test col_schema_match: should work on zero-row table
    schema = Schema(columns=[("a", "Int64"), ("b", "Int64")])
    validation = (
        Validate(tbl).col_schema_match(schema=schema, pre=filter_to_zero_rows).interrogate()
    )
    assert validation.validation_info[0].eval_error is None
    assert validation.validation_info[0].active is True
    assert validation.validation_info[0].all_passed is True
    assert validation.validation_info[0].n == 1

    # Test row_count_match: should work on zero-row table
    # When we expect 0 rows, it should pass
    validation = Validate(tbl).row_count_match(count=0, pre=filter_to_zero_rows).interrogate()
    assert validation.validation_info[0].eval_error is None
    assert validation.validation_info[0].active is True
    assert validation.validation_info[0].all_passed is True
    assert validation.validation_info[0].n == 1

    # Test row_count_match with non-zero count: should fail but not error
    validation = Validate(tbl).row_count_match(count=5, pre=filter_to_zero_rows).interrogate()
    assert validation.validation_info[0].eval_error is None
    assert validation.validation_info[0].active is True
    assert validation.validation_info[0].all_passed is False
    assert validation.validation_info[0].n == 1

    # Test col_count_match: should work on zero-row table
    validation = Validate(tbl).col_count_match(count=2, pre=filter_to_zero_rows).interrogate()
    assert validation.validation_info[0].eval_error is None
    assert validation.validation_info[0].active is True
    assert validation.validation_info[0].all_passed is True
    assert validation.validation_info[0].n == 1


def test_conjointly_with_empty_expressions() -> None:
    tbl = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})

    # Test with minimal expressions
    validation = Validate(tbl).conjointly(lambda df: df["a"] > 0).interrogate()

    # Should pass as all values in 'a' are > 0
    assert validation.all_passed()


def test_specially_with_complex_return_values() -> None:
    tbl = pl.DataFrame({"values": [1, 2, 3, 4, 5]})

    # Function returning list of mixed boolean/non-boolean (should fail)
    def mixed_return() -> list[bool | str]:
        return [True, False, "not_boolean"]

    with pytest.raises(TypeError):
        Validate(tbl).specially(expr=mixed_return).interrogate()

    # Function returning single non-boolean (should fail)
    def non_boolean_return() -> str:
        return "not_boolean"

    with pytest.raises(TypeError):
        Validate(tbl).specially(expr=non_boolean_return).interrogate()


def test_col_vals_between_with_column_references() -> None:
    tbl = pl.DataFrame(
        {"value": [5, 10, 15, 20], "lower": [1, 8, 12, 18], "upper": [10, 15, 20, 25]}
    )

    validation = (
        Validate(tbl)
        .col_vals_between(columns="value", left=col("lower"), right=col("upper"))
        .interrogate()
    )

    # All values should be within their respective bounds
    assert validation.all_passed()


def test_col_vals_outside_with_datetime_bounds() -> None:
    tbl = pl.DataFrame(
        {
            "timestamp": [
                datetime.datetime(2023, 1, 1),
                datetime.datetime(2023, 6, 1),
                datetime.datetime(2023, 12, 1),
            ]
        }
    )

    # Values outside the middle of the year
    validation = (
        Validate(tbl)
        .col_vals_outside(
            columns="timestamp",
            left=datetime.datetime(2023, 4, 1),
            right=datetime.datetime(2023, 8, 1),
        )
        .interrogate()
    )

    # First and third values should be outside the range
    assert validation.n_passed(i=1, scalar=True) == 2


def test_validation_with_segments_and_pre_pandas() -> None:
    tbl = pd.DataFrame(
        {"category": ["A", "A", "B", "B"], "value": [10, 20, 30, 40], "multiplier": [2, 3, 4, 5]}
    )

    # Pre function that creates a new column
    def add_computed_col(df):
        return df.assign(computed=df["value"] * df["multiplier"])

    validation = (
        Validate(tbl)
        .col_vals_gt(
            columns="computed",
            value=50,
            pre=add_computed_col,
            segments=[("category", "A"), ("category", "B")],
        )
        .interrogate()
    )

    # Should have run validation for both segments
    assert len(validation.validation_info) == 2


def _segment_counts(validation: Validate) -> list[tuple[int, int, bool | None]]:
    return [(i.n, i.n_passed, i.eval_error) for i in validation.validation_info]


@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "pyarrow"])
def test_validation_segments_match_across_tables(tbl_type) -> None:
    data = {"n": [1, 2, 3, 4, 5], "seg": ["a", "a", "b", "b", None]}
    tbl = {
        "polars": lambda: pl.DataFrame(data),
        "pandas": lambda: pd.DataFrame(data),
        "pyarrow": lambda: pa.table(data),
    }[tbl_type]()

    by_column = Validate(tbl).col_vals_gt(columns="n", value=2, segments="seg").interrogate()
    assert _segment_counts(by_column) == [(2, 0, None), (2, 2, None), (1, 1, None)]

    by_value = Validate(tbl).col_vals_gt(columns="n", value=2, segments=("seg", "b")).interrogate()
    assert _segment_counts(by_value) == [(2, 2, None)]

    by_group = (
        Validate(tbl).col_vals_gt(columns="n", value=2, segments=("seg", ["a", "b"])).interrogate()
    )
    assert _segment_counts(by_group) == [(2, 0, None), (2, 2, None)]

    by_missing = (
        Validate(tbl).col_vals_gt(columns="n", value=2, segments=("seg", None)).interrogate()
    )
    assert _segment_counts(by_missing) == [(1, 1, None)]


def test_validation_pre_with_pyarrow_table() -> None:
    tbl = pa.table({"n": [1, 2, 3, 4], "m": [10, 20, 30, 40]})

    def add_column(t):
        return t.append_column("computed", pc.multiply(t["n"], t["m"]))

    validation = (
        Validate(tbl).col_vals_gt(columns="computed", value=50, pre=add_column).interrogate()
    )

    step = validation.validation_info[0]
    assert step.eval_error is None
    assert (step.n, step.n_passed) == (4, 2)
    assert "syn_target_col" in step.notes


def test_validation_with_segments_pyarrow_without_ibis(monkeypatch) -> None:
    # Without Ibis (e.g., in Pyodide), PyArrow tables were typed as "unknown" and segmented steps
    # failed with an evaluation error
    from pointblank import _utils

    is_lib_present = _utils._is_lib_present
    monkeypatch.setattr(
        "pointblank._utils._is_lib_present",
        lambda lib_name: lib_name != "ibis" and is_lib_present(lib_name=lib_name),
    )

    tbl = pa.table({"a": [1, 2, 3, 4], "b": ["x", "y", "x", "z"]})
    validation = Validate(tbl).col_vals_gt(columns="a", value=1, segments="b").interrogate()

    assert [(step.segments, step.n, step.n_passed) for step in validation.validation_info] == [
        (("b", "x"), 2, 1),
        (("b", "y"), 1, 1),
        (("b", "z"), 1, 1),
    ]
    assert all(step.eval_error is None for step in validation.validation_info)


def test_apply_segments_unsupported_table_type_raises(monkeypatch) -> None:
    monkeypatch.setattr("pointblank.validate._get_tbl_type", lambda data: "unknown")

    with pytest.raises(ValueError, match="Unsupported table type: unknown"):
        _apply_segments(pl.DataFrame({"seg": ["a", "b"]}), ("seg", "a"))


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_validation_with_segments_and_pre_pyspark() -> None:
    spark = get_spark_session()
    tbl = spark.createDataFrame(
        [("A", 10, 2), ("A", 20, 3), ("B", 30, 4), ("B", 40, 5)],
        ["category", "value", "multiplier"],
    )

    # Pre function that creates a new column
    def add_computed_col(df):
        return df.withColumn("computed", F.col("value") * F.col("multiplier"))

    validation = (
        Validate(tbl)
        .col_vals_gt(
            columns="computed",
            value=50,
            pre=add_computed_col,
            segments=[("category", "A"), ("category", "B")],
        )
        .interrogate()
    )

    # Should have run validation for both segments
    assert len(validation.validation_info) == 2


def test_validation_error_handling_in_pre_pandas() -> None:
    tbl = pd.DataFrame({"values": [1, 2, 3]})

    def failing_pre(df):
        raise ValueError("Pre function failed")

    validation = Validate(tbl).col_vals_gt(columns="values", value=0, pre=failing_pre).interrogate()

    # Should handle the error gracefully
    assert len(validation.validation_info) == 1
    # The step should be marked as having an eval_error
    assert validation.validation_info[0].eval_error is True


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_validation_error_handling_in_pre_pyspark() -> None:
    spark = get_spark_session()
    tbl = spark.createDataFrame([(1,), (2,), (3,)], ["values"])

    def failing_pre(df):
        raise ValueError("Pre function failed")

    validation = Validate(tbl).col_vals_gt(columns="values", value=0, pre=failing_pre).interrogate()

    # Should handle the error gracefully
    assert len(validation.validation_info) == 1
    # The step should be marked as having an eval_error
    assert validation.validation_info[0].eval_error is True


# Polars expressions backward compatibility tests for segments
def test_polars_datetime_expression_with_warning() -> None:
    """Test that pl.datetime() expressions are converted with a deprecation warning."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")

        validation = (
            Validate(data=load_dataset(dataset="small_table", tbl_type="polars"))
            .col_vals_gt(
                columns="d",
                value=100,
                segments=("date", (pl.datetime(2016, 1, 4), pl.datetime(2016, 1, 5))),
            )
            .interrogate()
        )

        # Check that we got the expected warning
        assert len(w) >= 1
        warning_messages = [str(warning.message) for warning in w]
        deprecation_warnings = [
            msg
            for msg in warning_messages
            if "Polars expressions in segments are deprecated" in msg
        ]
        assert len(deprecation_warnings) >= 1

        # Check that the warning mentions the correct alternative
        assert "datetime.date(2016, 1, 4)" in deprecation_warnings[0]
        assert "pl.datetime(2016, 1, 4)" in deprecation_warnings[0]

        # Check that the validation still works correctly
        assert validation.n_passed(i=1, scalar=True) == 2
        assert validation.n_passed(i=2, scalar=True) == 1


def test_polars_datetime_expression_single_segment_with_warning() -> None:
    """Test single Polars datetime expression in segments."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")

        validation = (
            Validate(data=load_dataset(dataset="small_table", tbl_type="polars"))
            .col_vals_gt(
                columns="d",
                value=100,
                segments=("date", pl.datetime(2016, 1, 4)),
            )
            .interrogate()
        )

        # Check that we got a deprecation warning
        assert len(w) >= 1
        deprecation_warnings = [
            warning
            for warning in w
            if warning.category == DeprecationWarning
            and "Polars expressions in segments are deprecated" in str(warning.message)
        ]
        assert len(deprecation_warnings) >= 1

        # Validation should work
        assert validation.n_passed(i=1, scalar=True) == 2


@pytest.mark.xfail
def test_polars_datetime_non_midnight_conversion() -> None:
    """Test that non-midnight datetime expressions are converted to datetime objects."""
    # Create a datetime expression that's not at midnight but use a more realistic approach
    # We'll test the conversion logic without requiring it to match actual data

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")

        # Use a valid date that exists in the data but with a time component
        # This will test our conversion logic while still having data to validate
        validation = (
            Validate(data=load_dataset(dataset="small_table", tbl_type="polars"))
            .col_vals_gt(
                columns="d",
                value=100,
                segments=(
                    "date",
                    pl.lit(datetime.datetime(2016, 1, 4, 0, 0, 1)),
                ),  # 1 second after midnight
            )
            .interrogate()
        )

        # If successful, check results (if it has data)
        # Otherwise, it should have an eval_error if no rows match the segment
        if validation.validation_info[0].eval_error:
            # This is expected if the datetime doesn't match any data (zero rows)
            assert validation.validation_info[0].active is False
        else:
            # If it has data, check that n_passed is valid
            assert validation.n_passed(i=1, scalar=True) >= 0

        # Check that we got a deprecation warning
        deprecation_warnings = [
            warning
            for warning in w
            if warning.category == DeprecationWarning
            and "Polars expressions in segments are deprecated" in str(warning.message)
        ]
        assert len(deprecation_warnings) >= 1


def test_polars_lit_expression_with_warning() -> None:
    """Test that pl.lit() datetime expressions are handled with warnings."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")

        validation = (
            Validate(data=load_dataset(dataset="small_table", tbl_type="polars"))
            .col_vals_gt(
                columns="d",
                value=100,
                segments=("date", pl.lit(datetime.date(2016, 1, 4))),
            )
            .interrogate()
        )

        # Check that we got a deprecation warning
        deprecation_warnings = [
            warning
            for warning in w
            if warning.category == DeprecationWarning
            and "Polars expressions in segments are deprecated" in str(warning.message)
        ]
        assert len(deprecation_warnings) >= 1

        # Validation should work
        assert validation.n_passed(i=1, scalar=True) == 2


def test_native_python_types_no_warning() -> None:
    """Test that native Python types don't trigger warnings."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")

        validation = (
            Validate(data=load_dataset(dataset="small_table", tbl_type="polars"))
            .col_vals_gt(
                columns="d",
                value=100,
                segments=("date", (datetime.date(2016, 1, 4), datetime.date(2016, 1, 5))),
            )
            .interrogate()
        )

        # Check that we didn't get any deprecation warnings about Polars expressions
        deprecation_warnings = [
            warning
            for warning in w
            if warning.category == DeprecationWarning
            and "Polars expressions in segments are deprecated" in str(warning.message)
        ]
        assert len(deprecation_warnings) == 0

        # Validation should work
        assert validation.n_passed(i=1, scalar=True) == 2
        assert validation.n_passed(i=2, scalar=True) == 1


def test_polars_expression_parsing_failure_fallback() -> None:
    """Test that parsing failures don't crash but fall back gracefully."""

    # Create a mock Polars expression that will fail parsing
    class MockPolarsExpr:
        def __init__(self) -> None:
            self.__class__.__module__ = "polars.expr.expr"
            self.__class__.__name__ = "Expr"

        def __str__(self) -> str:
            return "invalid_datetime_format.alias('datetime')"

    mock_expr = MockPolarsExpr()

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")

        # This should trigger the warning but fail parsing and fall back
        try:
            validation = (
                Validate(data=load_dataset(dataset="small_table", tbl_type="polars"))
                .col_vals_gt(
                    columns="d",
                    value=100,
                    segments=("date", mock_expr),
                )
                .interrogate()
            )
        except Exception:
            # We expect this might fail due to the invalid expression,
            # but it shouldn't crash during the conversion attempt
            pass

        # Check that we got a deprecation warning
        deprecation_warnings = [
            warning
            for warning in w
            if warning.category == DeprecationWarning
            and "Polars expressions in segments are deprecated" in str(warning.message)
        ]
        assert len(deprecation_warnings) >= 1


def test_non_datetime_polars_expression() -> None:
    """Test that non-datetime Polars expressions still trigger warnings."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")

        # This might fail during validation but should trigger the warning
        try:
            validation = (
                Validate(data=load_dataset(dataset="small_table", tbl_type="polars"))
                .col_vals_gt(
                    columns="d",
                    value=100,
                    segments=("f", pl.lit("high")),  # String literal expression
                )
                .interrogate()
            )
        except Exception:
            # We expect this might fail, but the warning should still be triggered
            pass

        # Check that we got a deprecation warning
        deprecation_warnings = [
            warning
            for warning in w
            if warning.category == DeprecationWarning
            and "Polars expressions in segments are deprecated" in str(warning.message)
        ]
        assert len(deprecation_warnings) >= 1


def test_polars_segments_warning_stacklevel() -> None:
    """Test that the warning points to the correct location in the call stack."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")

        validation = (
            Validate(data=load_dataset(dataset="small_table", tbl_type="polars"))
            .col_vals_gt(
                columns="d",
                value=100,
                segments=("date", pl.datetime(2016, 1, 4)),
            )
            .interrogate()
        )

        # Find the deprecation warning
        deprecation_warnings = [
            warning
            for warning in w
            if warning.category == DeprecationWarning
            and "Polars expressions in segments are deprecated" in str(warning.message)
        ]
        assert len(deprecation_warnings) >= 1

        # Check that the warning has the correct stacklevel (should point to user code)
        warning = deprecation_warnings[0]
        # The filename should be this test file, not the internal validate.py
        assert "test_validate.py" in warning.filename


def test_polars_segments_comparison_with_native_types() -> None:
    """Test that converted expressions produce the same results as native types."""
    # Test with Polars expressions (should produce warning)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")

        validation_polars = (
            Validate(data=load_dataset(dataset="small_table", tbl_type="polars"))
            .col_vals_gt(
                columns="d",
                value=100,
                segments=("date", (pl.datetime(2016, 1, 4), pl.datetime(2016, 1, 5))),
            )
            .interrogate()
        )

    # Test with native types (should not produce warning)
    validation_native = (
        Validate(data=load_dataset(dataset="small_table", tbl_type="polars"))
        .col_vals_gt(
            columns="d",
            value=100,
            segments=("date", (datetime.date(2016, 1, 4), datetime.date(2016, 1, 5))),
        )
        .interrogate()
    )

    # Results should be identical
    assert validation_polars.n_passed(i=1, scalar=True) == validation_native.n_passed(
        i=1, scalar=True
    )
    assert validation_polars.n_passed(i=2, scalar=True) == validation_native.n_passed(
        i=2, scalar=True
    )
    assert validation_polars.n_failed(i=1, scalar=True) == validation_native.n_failed(
        i=1, scalar=True
    )
    assert validation_polars.n_failed(i=2, scalar=True) == validation_native.n_failed(
        i=2, scalar=True
    )


def test_polars_expr_detection() -> None:
    """Test that the code correctly identifies Polars expressions."""
    dt_expr = pl.datetime(2016, 1, 4)

    # This mimics the detection logic in the actual code
    is_polars_expr = (
        hasattr(dt_expr, "__class__")
        and "polars" in dt_expr.__class__.__module__
        and hasattr(dt_expr, "__class__")
        and dt_expr.__class__.__name__ == "Expr"
    )

    assert is_polars_expr is True


def test_native_type_detection() -> None:
    """Test that native types are not detected as Polars expressions."""
    native_date = datetime.date(2016, 1, 4)
    native_datetime = datetime.datetime(2016, 1, 4)
    native_string = "2016-01-04"
    native_int = 42

    for value in [native_date, native_datetime, native_string, native_int]:
        is_polars_expr = (
            hasattr(value, "__class__")
            and "polars" in value.__class__.__module__
            and hasattr(value, "__class__")
            and value.__class__.__name__ == "Expr"
        )

        assert is_polars_expr is False


def test_datetime_string_parsing() -> None:
    """Test the datetime string parsing logic."""
    dt_expr = pl.datetime(2016, 1, 4)
    segment_str = str(dt_expr)

    # Should contain datetime and alias
    assert "datetime" in segment_str
    assert '.alias("datetime")' in segment_str

    # Test the parsing logic
    datetime_part = segment_str.split('.alias("datetime")')[0]
    parsed_dt = datetime.datetime.fromisoformat(datetime_part)

    assert parsed_dt == datetime.datetime(2016, 1, 4)
    assert parsed_dt.time() == datetime.datetime.min.time()  # Should be midnight

    # Should convert to date
    converted = parsed_dt.date()
    assert converted == datetime.date(2016, 1, 4)


def test_datetime_conversion_logic_midnight() -> None:
    """Test the specific conversion logic for midnight datetimes."""
    # Test midnight datetime (should convert to date)
    midnight_str = "2016-01-04 00:00:00"
    parsed_dt = datetime.datetime.fromisoformat(midnight_str)

    if parsed_dt.time() == datetime.datetime.min.time():
        result = parsed_dt.date()
    else:
        result = parsed_dt

    assert result == datetime.date(2016, 1, 4)
    assert isinstance(result, datetime.date)
    assert not isinstance(result, datetime.datetime)


def test_datetime_conversion_logic_non_midnight() -> None:
    """Test the specific conversion logic for non-midnight datetimes."""
    # Test non-midnight datetime (should remain as datetime)
    non_midnight_str = "2016-01-04 12:30:45"
    parsed_dt = datetime.datetime.fromisoformat(non_midnight_str)

    if parsed_dt.time() == datetime.datetime.min.time():
        result = parsed_dt.date()
    else:
        result = parsed_dt

    assert result == datetime.datetime(2016, 1, 4, 12, 30, 45)
    assert isinstance(result, datetime.datetime)


def test_polars_expression_string_representation() -> None:
    """Test various Polars expression string representations."""
    # Test different Polars expressions and their string representations
    expressions = [
        pl.datetime(2016, 1, 4),
        pl.lit(datetime.datetime(2016, 1, 4)),
        pl.lit(datetime.date(2016, 1, 4)),
    ]

    for expr in expressions:
        expr_str = str(expr)
        # All should be identified as Polars expressions
        is_polars_expr = (
            hasattr(expr, "__class__")
            and "polars" in expr.__class__.__module__
            and hasattr(expr, "__class__")
            and expr.__class__.__name__ == "Expr"
        )
        assert is_polars_expr is True

        # Should contain some recognizable pattern
        assert isinstance(expr_str, str)
        assert len(expr_str) > 0


def test_conjointly_with_empty_expressions_pandas() -> None:
    tbl = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})

    # Test with minimal expressions
    validation = Validate(tbl).conjointly(lambda df: df["a"] > 0).interrogate()

    # Should pass as all values in 'a' are > 0
    assert validation.all_passed()


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_conjointly_with_empty_expressions_pyspark() -> None:
    spark = get_spark_session()
    tbl = spark.createDataFrame([(1, 4), (2, 5), (3, 6)], ["a", "b"])

    # Test with minimal expressions
    validation = Validate(tbl).conjointly(lambda df: df["a"] > 0).interrogate()

    # Should pass as all values in 'a' are > 0
    assert validation.all_passed()


def test_specially_with_complex_return_values_pandas() -> None:
    tbl = pd.DataFrame({"values": [1, 2, 3, 4, 5]})

    # Function returning list of mixed boolean/non-boolean (should fail)
    def mixed_return() -> list[bool | str]:
        return [True, False, "not_boolean"]

    with pytest.raises(TypeError):
        Validate(tbl).specially(expr=mixed_return).interrogate()

    # Function returning single non-boolean (should fail)
    def non_boolean_return() -> str:
        return "not_boolean"

    with pytest.raises(TypeError):
        Validate(tbl).specially(expr=non_boolean_return).interrogate()


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_specially_with_complex_return_values_pyspark() -> None:
    spark = get_spark_session()
    tbl = spark.createDataFrame([(1,), (2,), (3,), (4,), (5,)], ["values"])

    # Function returning list of mixed boolean/non-boolean (should fail)
    def mixed_return() -> list[bool | str]:
        return [True, False, "not_boolean"]

    with pytest.raises(TypeError):
        Validate(tbl).specially(expr=mixed_return).interrogate()

    # Function returning single non-boolean (should fail)
    def non_boolean_return() -> str:
        return "not_boolean"

    with pytest.raises(TypeError):
        Validate(tbl).specially(expr=non_boolean_return).interrogate()


def test_col_vals_between_with_column_references_pandas() -> None:
    tbl = pd.DataFrame(
        {"value": [5, 10, 15, 20], "lower": [1, 8, 12, 18], "upper": [10, 15, 20, 25]}
    )

    validation = (
        Validate(tbl)
        .col_vals_between(columns="value", left=col("lower"), right=col("upper"))
        .interrogate()
    )

    # All values should be within their respective bounds
    assert validation.all_passed()


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_col_vals_between_with_column_references_pyspark() -> None:
    spark = get_spark_session()
    tbl = spark.createDataFrame(
        [(5, 1, 10), (10, 8, 15), (15, 12, 20), (20, 18, 25)], ["value", "lower", "upper"]
    )

    validation = (
        Validate(tbl)
        .col_vals_between(columns="value", left=col("lower"), right=col("upper"))
        .interrogate()
    )

    # All values should be within their respective bounds
    assert validation.all_passed()


def test_col_vals_outside_with_datetime_bounds_pandas() -> None:
    tbl = pd.DataFrame(
        {
            "timestamp": [
                datetime.datetime(2023, 1, 1),
                datetime.datetime(2023, 6, 1),
                datetime.datetime(2023, 12, 1),
            ]
        }
    )

    # Values outside the middle of the year
    validation = (
        Validate(tbl)
        .col_vals_outside(
            columns="timestamp",
            left=datetime.datetime(2023, 4, 1),
            right=datetime.datetime(2023, 8, 1),
        )
        .interrogate()
    )

    # First and third values should be outside the range
    assert validation.n_passed(i=1, scalar=True) == 2


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_col_vals_outside_with_datetime_bounds_pyspark() -> None:
    spark = get_spark_session()
    tbl = spark.createDataFrame(
        [
            (datetime.datetime(2023, 1, 1),),
            (datetime.datetime(2023, 6, 1),),
            (datetime.datetime(2023, 12, 1),),
        ],
        ["timestamp"],
    )

    # Values outside the middle of the year
    validation = (
        Validate(tbl)
        .col_vals_outside(
            columns="timestamp",
            left=datetime.datetime(2023, 4, 1),
            right=datetime.datetime(2023, 8, 1),
        )
        .interrogate()
    )

    # First and third values should be outside the range
    assert validation.n_passed(i=1, scalar=True) == 2


def test_validation_with_very_large_dataset() -> None:
    # Create a larger dataset to test performance
    n_rows = 10000
    tbl = pl.DataFrame(
        {
            "id": range(n_rows),
            "value": [i % 100 for i in range(n_rows)],
            "category": [f"cat_{i % 10}" for i in range(n_rows)],
        }
    )

    validation = (
        Validate(tbl)
        .col_vals_between(columns="value", left=0, right=99)
        .col_vals_not_null(["id", "category"])
        .interrogate()
    )

    # Should handle large dataset without issues
    assert validation.all_passed()
    assert validation.n(i=1, scalar=True) == n_rows


def test_validation_report_with_unicode_content() -> None:
    tbl = pl.DataFrame(
        {
            "名前": ["太郎", "花子", "一郎"],  # Japanese names
            "値": [1, 2, 3],  # Japanese for "value"
            "émojis": ["😀", "😂", "🎉"],  # Emoji!
        }
    )

    validation = (
        Validate(tbl, tbl_name="ユニコードテーブル")  # Unicode table name
        .col_exists(["名前", "値", "émojis"])
        .col_vals_not_null(["名前"])
        .interrogate()
    )

    # Should handle unicode content properly
    assert validation.all_passed()

    # Should be able to generate report with unicode content
    report = validation.get_tabular_report()

    assert report is not None


def test_validation_report_with_unicode_content_pandas() -> None:
    tbl = pd.DataFrame(
        {
            "名前": ["太郎", "花子", "一郎"],  # Japanese names
            "値": [1, 2, 3],  # Japanese for "value"
            "émojis": ["😀", "😂", "🎉"],  # Emoji!
        }
    )

    validation = (
        Validate(tbl, tbl_name="ユニコードテーブル")  # Unicode table name
        .col_exists(["名前", "値", "émojis"])
        .col_vals_not_null(["名前"])
        .interrogate()
    )

    # Should handle unicode content properly
    assert validation.all_passed()

    # Should be able to generate report with unicode content
    report = validation.get_tabular_report()

    assert report is not None


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_validation_report_with_unicode_content_pyspark() -> None:
    spark = get_spark_session()
    tbl = spark.createDataFrame(
        [("太郎", 1, "😀"), ("花子", 2, "😂"), ("一郎", 3, "🎉")], ["名前", "値", "émojis"]
    )

    validation = (
        Validate(tbl, tbl_name="ユニコードテーブル")  # Unicode table name
        .col_exists(["名前", "値", "émojis"])
        .col_vals_not_null(["名前"])
        .interrogate()
    )

    # Should handle unicode content properly
    assert validation.all_passed()

    # Should be able to generate report with unicode content
    report = validation.get_tabular_report()

    assert report is not None


def test_row_count_match_with_tolerance() -> None:
    tbl = pl.DataFrame({"col": range(100)})  # 100 rows

    # Test exact match
    validation_exact = Validate(tbl).row_count_match(count=100).interrogate()

    assert validation_exact.all_passed()

    # Test with tolerance
    validation_tolerance = Validate(tbl).row_count_match(count=95, tol=5).interrogate()

    assert validation_tolerance.all_passed()

    # Test exceeding tolerance
    validation_fail = Validate(tbl).row_count_match(count=80, tol=5).interrogate()

    assert not validation_fail.all_passed()


def test_row_count_match_with_tolerance_pandas() -> None:
    tbl = pd.DataFrame({"col": range(100)})  # 100 rows

    # Test exact match
    validation_exact = Validate(tbl).row_count_match(count=100).interrogate()

    assert validation_exact.all_passed()

    # Test with tolerance
    validation_tolerance = Validate(tbl).row_count_match(count=95, tol=5).interrogate()

    assert validation_tolerance.all_passed()

    # Test exceeding tolerance
    validation_fail = Validate(tbl).row_count_match(count=80, tol=5).interrogate()

    assert not validation_fail.all_passed()


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_row_count_match_with_tolerance_pyspark() -> None:
    spark = get_spark_session()
    # Create 100 rows
    tbl = spark.range(100).toDF("col")

    # Test exact match
    validation_exact = Validate(tbl).row_count_match(count=100).interrogate()

    assert validation_exact.all_passed()

    # Test with tolerance
    validation_tolerance = Validate(tbl).row_count_match(count=95, tol=5).interrogate()

    assert validation_tolerance.all_passed()

    # Test exceeding tolerance
    validation_fail = Validate(tbl).row_count_match(count=80, tol=5).interrogate()

    assert not validation_fail.all_passed()


def test_validation_with_all_validation_types() -> None:
    tbl = pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "name": ["Alice", "Bob", "Charlie", "Diana", "Eve"],
            "age": [25, 30, 35, 28, 32],
            "email": [
                "alice@test.com",
                "bob@test.com",
                "charlie@test.com",
                "diana@test.com",
                "eve@test.com",
            ],
            "score": [85.5, 92.0, 78.5, 88.0, 91.5],
            "active": [True, True, False, True, True],
            "category": ["A", "B", "A", "C", "B"],
            "created_date": ["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04", "2023-01-05"],
            "optional_field": [
                None,
                "value1",
                None,
                "value2",
                None,
            ],  # Column with nulls for testing
        }
    )

    validation = (
        Validate(tbl, label="Comprehensive validation test")
        # Column value validations
        .col_vals_gt(columns="age", value=18)
        .col_vals_lt(columns="age", value=65)
        .col_vals_between(columns="score", left=0, right=100)
        .col_vals_in_set(columns="category", set=["A", "B", "C"])
        .col_vals_not_in_set(columns="category", set=["D", "E"])
        .col_vals_regex(columns="email", pattern=r"^[\w\.-]+@[\w\.-]+\.\w+$")
        .col_vals_not_null(["id", "name", "email"])
        .col_pct_null(columns="optional_field", p=0.6)  # Test pct_null validation (60% nulls)
        # Column existence
        .col_exists(["id", "name", "age", "email"])
        # Row-level validations
        .rows_distinct()
        .rows_complete(
            columns_subset=[
                "id",
                "name",
                "age",
                "email",
                "score",
                "active",
                "category",
                "created_date",
            ]
        )
        # Table-level validations
        .row_count_match(count=5)
        .col_count_match(count=9)  # Updated to match new column count
        # Expression validation
        .col_vals_expr(expr=pl.col("age") > 20)
        # Conjoint validation
        .conjointly(lambda df: df["age"] > 20, lambda df: df["score"] > 50)
        # Special validation
        .specially(expr=lambda: [True, True])
        .interrogate()
    )

    # Most validations should pass
    passed_count = sum(1 for info in validation.validation_info if info.all_passed)
    total_count = len(validation.validation_info)

    # At least 90% should pass
    assert passed_count / total_count >= 0.9


def test_validation_with_all_validation_types_pandas() -> None:
    tbl = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "name": ["Alice", "Bob", "Charlie", "Diana", "Eve"],
            "age": [25, 30, 35, 28, 32],
            "email": [
                "alice@test.com",
                "bob@test.com",
                "charlie@test.com",
                "diana@test.com",
                "eve@test.com",
            ],
            "score": [85.5, 92.0, 78.5, 88.0, 91.5],
            "active": [True, True, False, True, True],
            "category": ["A", "B", "A", "C", "B"],
            "created_date": ["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04", "2023-01-05"],
            "optional_field": [
                None,
                "value1",
                None,
                "value2",
                None,
            ],  # Column with nulls for testing
        }
    )

    validation = (
        Validate(tbl, label="Comprehensive validation test")
        # Column value validations
        .col_vals_gt(columns="age", value=18)
        .col_vals_lt(columns="age", value=65)
        .col_vals_between(columns="score", left=0, right=100)
        .col_vals_in_set(columns="category", set=["A", "B", "C"])
        .col_vals_not_in_set(columns="category", set=["D", "E"])
        .col_vals_regex(columns="email", pattern=r"^[\w\.-]+@[\w\.-]+\.\w+$")
        .col_vals_not_null(["id", "name", "email"])
        .col_pct_null(columns="optional_field", p=0.6)  # Test pct_null validation (60% nulls)
        # Column existence
        .col_exists(["id", "name", "age", "email"])
        # Row-level validations
        .rows_distinct()
        .rows_complete(
            columns_subset=[
                "id",
                "name",
                "age",
                "email",
                "score",
                "active",
                "category",
                "created_date",
            ]
        )
        # Table-level validations
        .row_count_match(count=5)
        .col_count_match(count=9)  # Updated to match new column count
        # Expression validation
        .col_vals_expr(expr=tbl["age"] > 20)  # Use pandas-style expression
        # Conjoint validation
        .conjointly(lambda df: df["age"] > 20, lambda df: df["score"] > 50)
        # Special validation
        .specially(expr=lambda: [True, True])
        .interrogate()
    )

    # Most validations should pass
    passed_count = sum(1 for info in validation.validation_info if info.all_passed)
    total_count = len(validation.validation_info)

    # At least 90% should pass
    assert passed_count / total_count >= 0.9


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_validation_with_all_validation_types_pyspark() -> None:
    spark = get_spark_session()

    # Create the schema first
    schema = StructType(
        [
            StructField("id", IntegerType(), True),
            StructField("name", StringType(), True),
            StructField("age", IntegerType(), True),
            StructField("email", StringType(), True),
            StructField("score", DoubleType(), True),
            StructField("active", BooleanType(), True),
            StructField("category", StringType(), True),
            StructField("created_date", StringType(), True),
            StructField("optional_field", StringType(), True),
        ]
    )

    tbl = spark.createDataFrame(
        [
            (1, "Alice", 25, "alice@test.com", 85.5, True, "A", "2023-01-01", None),
            (2, "Bob", 30, "bob@test.com", 92.0, True, "B", "2023-01-02", "value1"),
            (3, "Charlie", 35, "charlie@test.com", 78.5, False, "A", "2023-01-03", None),
            (4, "Diana", 28, "diana@test.com", 88.0, True, "C", "2023-01-04", "value2"),
            (5, "Eve", 32, "eve@test.com", 91.5, True, "B", "2023-01-05", None),
        ],
        schema,
    )

    validation = (
        Validate(tbl, label="Comprehensive validation test")
        # Column value validations
        .col_vals_gt(columns="age", value=18)
        .col_vals_lt(columns="age", value=65)
        .col_vals_between(columns="score", left=0, right=100)
        .col_vals_in_set(columns="category", set=["A", "B", "C"])
        .col_vals_not_in_set(columns="category", set=["D", "E"])
        .col_vals_regex(columns="email", pattern=r"^[\w\.-]+@[\w\.-]+\.\w+$")
        .col_vals_not_null(["id", "name", "email"])
        .col_pct_null(columns="optional_field", p=0.6)  # Test pct_null validation (60% nulls)
        # Column existence
        .col_exists(["id", "name", "age", "email"])
        # Row-level validations
        .rows_distinct()
        .rows_complete(
            columns_subset=[
                "id",
                "name",
                "age",
                "email",
                "score",
                "active",
                "category",
                "created_date",
            ]
        )
        # Table-level validations
        .row_count_match(count=5)
        .col_count_match(count=9)  # Updated to match new column count
        # Conjoint validation
        .conjointly(lambda df: df["age"] > 20, lambda df: df["score"] > 50)
        # Special validation
        .specially(expr=lambda: [True, True])
        .interrogate()
    )

    # Most validations should pass
    passed_count = sum(1 for info in validation.validation_info if info.all_passed)
    total_count = len(validation.validation_info)

    # At least 90% should pass
    assert passed_count / total_count >= 0.9


def test_validation_info_string_representation() -> None:
    tbl = pl.DataFrame({"col": [1, 2, 3]})

    validation = Validate(tbl).col_vals_gt(columns="col", value=0).interrogate()

    val_info = validation.validation_info[0]

    # Should have meaningful string representation
    str_repr = str(val_info)

    assert "col_vals_gt" in str_repr
    assert "col" in str_repr


def test_validation_info_string_representation_pandas() -> None:
    tbl = pd.DataFrame({"col": [1, 2, 3]})

    validation = Validate(tbl).col_vals_gt(columns="col", value=0).interrogate()

    val_info = validation.validation_info[0]

    # Should have meaningful string representation
    str_repr = str(val_info)

    assert "col_vals_gt" in str_repr
    assert "col" in str_repr


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_validation_info_string_representation_pyspark() -> None:
    spark = get_spark_session()
    tbl = spark.createDataFrame([(1,), (2,), (3,)], ["col"])

    validation = Validate(tbl).col_vals_gt(columns="col", value=0).interrogate()

    val_info = validation.validation_info[0]

    # Should have meaningful string representation
    str_repr = str(val_info)

    assert "col_vals_gt" in str_repr
    assert "col" in str_repr


def test_validation_with_mixed_na_pass_values() -> None:
    tbl = pl.DataFrame({"col1": [1, 2, None, 4], "col2": [None, 2, 3, 4]})

    validation = (
        Validate(tbl)
        .col_vals_gt(columns="col1", value=0, na_pass=True)  # Should pass NULL
        .col_vals_gt(columns="col2", value=0, na_pass=False)  # Should fail NULL
        .interrogate()
    )

    # First validation should pass all (including NULL)
    assert validation.n_passed(i=1, scalar=True) == 4

    # Second validation should fail the NULL value
    assert validation.n_failed(i=2, scalar=True) == 1


def test_validation_with_mixed_na_pass_values_pandas() -> None:
    tbl = pd.DataFrame({"col1": [1, 2, None, 4], "col2": [None, 2, 3, 4]})

    validation = (
        Validate(tbl)
        .col_vals_gt(columns="col1", value=0, na_pass=True)  # Should pass NULL
        .col_vals_gt(columns="col2", value=0, na_pass=False)  # Should fail NULL
        .interrogate()
    )

    # First validation should pass all (including NULL)
    assert validation.n_passed(i=1, scalar=True) == 4

    # Second validation should fail the NULL value
    assert validation.n_failed(i=2, scalar=True) == 1


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_validation_with_mixed_na_pass_values_pyspark() -> None:
    spark = get_spark_session()
    tbl = spark.createDataFrame([(1, None), (2, 2), (None, 3), (4, 4)], ["col1", "col2"])

    validation = (
        Validate(tbl)
        .col_vals_gt(columns="col1", value=0, na_pass=True)  # Should pass NULL
        .col_vals_gt(columns="col2", value=0, na_pass=False)  # Should fail NULL
        .interrogate()
    )

    # First validation should pass all (including NULL)
    assert validation.n_passed(i=1, scalar=True) == 4

    # Second validation should fail the NULL value
    assert validation.n_failed(i=2, scalar=True) == 1


def test_nan_none_null_handling_comprehensive_polars() -> None:
    """Test comprehensive NaN/None/Null handling across all comparison methods with Polars."""

    # Test data with different types of missing values
    df = pl.DataFrame(
        {
            "float_col": [1.0, 2.0, float("nan"), None, 5.0],  # NaN and None
            "int_col": [1, 2, None, 4, 5],  # None only (int can't have NaN)
            "str_col": ["a", "b", None, "d", "e"],  # None only (str can't have NaN)
        }
    )

    # Test `col_vals_gt()` with `na_pass=False`, both NaN and None should fail
    validation_gt_false = (
        Validate(df).col_vals_gt(columns="float_col", value=0, na_pass=False).interrogate()
    )

    # Should have 3 passes (1.0, 2.0, 5.0) and 2 fails (NaN, None)
    assert validation_gt_false.n_passed(i=1, scalar=True) == 3
    assert validation_gt_false.n_failed(i=1, scalar=True) == 2

    # Test `col_vals_gt()` with `na_pass=True`, NaN and None should pass
    validation_gt_true = (
        Validate(df).col_vals_gt(columns="float_col", value=0, na_pass=True).interrogate()
    )

    # Should have 5 passes (all values pass)
    assert validation_gt_true.n_passed(i=1, scalar=True) == 5
    assert validation_gt_true.n_failed(i=1, scalar=True) == 0

    # Test `col_vals_ge()` with `na_pass=False`
    validation_ge_false = (
        Validate(df).col_vals_ge(columns="float_col", value=1, na_pass=False).interrogate()
    )

    assert validation_ge_false.n_passed(i=1, scalar=True) == 3  # 1.0, 2.0, 5.0
    assert validation_ge_false.n_failed(i=1, scalar=True) == 2  # NaN, None

    # Test `col_vals_lt()` with `na_pass=False`
    validation_lt_false = (
        Validate(df).col_vals_lt(columns="float_col", value=10, na_pass=False).interrogate()
    )

    assert validation_lt_false.n_passed(i=1, scalar=True) == 3  # 1.0, 2.0, 5.0
    assert validation_lt_false.n_failed(i=1, scalar=True) == 2  # NaN, None

    # Test `col_vals_le()` with `na_pass=False`
    validation_le_false = (
        Validate(df).col_vals_le(columns="float_col", value=5, na_pass=False).interrogate()
    )

    assert validation_le_false.n_passed(i=1, scalar=True) == 3  # 1.0, 2.0, 5.0
    assert validation_le_false.n_failed(i=1, scalar=True) == 2  # NaN, None

    # Test integer column with None (no NaN possible)
    validation_int_false = (
        Validate(df).col_vals_gt(columns="int_col", value=0, na_pass=False).interrogate()
    )

    assert validation_int_false.n_passed(i=1, scalar=True) == 4  # 1, 2, 4, 5
    assert validation_int_false.n_failed(i=1, scalar=True) == 1  # None


def test_nan_none_null_handling_comprehensive_pandas() -> None:
    """Test comprehensive NaN/None/Null handling across all comparison methods with Pandas."""

    # Test data with different types of missing values
    df = pd.DataFrame(
        {
            "float_col": [
                1.0,
                2.0,
                float("nan"),
                None,
                5.0,
            ],  # NaN and None (both become NaN in Pandas)
            "int_col": [1, 2, None, 4, 5],  # None becomes NaN in Pandas
            "str_col": ["a", "b", None, "d", "e"],  # None stays None in Pandas
        }
    )

    # Test `col_vals_gt()` with `na_pass=False`, both NaN values should fail
    validation_gt_false = (
        Validate(df).col_vals_gt(columns="float_col", value=0, na_pass=False).interrogate()
    )

    # Should have 3 passes (1.0, 2.0, 5.0) and 2 fails (two NaN values from `float("nan")` and None)
    assert validation_gt_false.n_passed(i=1, scalar=True) == 3
    assert validation_gt_false.n_failed(i=1, scalar=True) == 2

    # Test `col_vals_gt()` with `na_pass=True`, NaN values should pass
    validation_gt_true = (
        Validate(df).col_vals_gt(columns="float_col", value=0, na_pass=True).interrogate()
    )

    assert validation_gt_true.n_passed(i=1, scalar=True) == 5
    assert validation_gt_true.n_failed(i=1, scalar=True) == 0

    # Test all comparison methods with na_pass=False
    for method_name, method_args in [
        ("col_vals_ge", {"value": 1}),
        ("col_vals_lt", {"value": 10}),
        ("col_vals_le", {"value": 5}),
    ]:
        validation = getattr(Validate(df), method_name)(
            columns="float_col", na_pass=False, **method_args
        ).interrogate()

        assert validation.n_passed(i=1, scalar=True) == 3  # 1.0, 2.0, 5.0
        assert validation.n_failed(i=1, scalar=True) == 2  # NaN values


def test_nan_none_null_handling_ibis_sqlite() -> None:
    """Test NaN/None/Null handling with Ibis SQLite backend."""
    import tempfile
    import os

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp_file:
        temp_db_path = tmp_file.name

    try:
        # Create SQLite database with test data
        conn = ibis.sqlite.connect(temp_db_path)

        test_data = pl.DataFrame(
            {
                "float_col": [
                    1.0,
                    2.0,
                    None,
                    4.0,
                    5.0,
                ],  # Use None instead of NaN for SQLite compatibility
                "int_col": [1, 2, None, 4, 5],
            }
        )

        ibis_table = ibis.memtable(test_data.to_pandas())
        conn.create_table("test_data", ibis_table, overwrite=True)
        conn.disconnect()

        # Test using connection string (this triggers our backend detection logic)
        table_ref = f"sqlite:///{temp_db_path}::test_data"

        # Test `col_vals_gt()` with `na_pass=False`: NULL should fail
        validation_false = (
            Validate(table_ref)
            .col_vals_gt(columns="float_col", value=0, na_pass=False)
            .interrogate()
        )

        assert validation_false.n_passed(i=1, scalar=True) == 4  # 1.0, 2.0, 4.0, 5.0
        assert validation_false.n_failed(i=1, scalar=True) == 1  # NULL

        # Test that all comparison methods work with this Ibis backend
        for method_name, method_args in [
            ("col_vals_ge", {"value": 1}),
            ("col_vals_lt", {"value": 10}),
            ("col_vals_le", {"value": 5}),
        ]:
            validation = getattr(Validate(table_ref), method_name)(
                columns="float_col", na_pass=False, **method_args
            ).interrogate()

            # Should not raise "IsNan operation not defined" error
            assert validation.n_passed(i=1, scalar=True) == 4
            assert validation.n_failed(i=1, scalar=True) == 1

    finally:
        if os.path.exists(temp_db_path):
            os.unlink(temp_db_path)


def test_nan_none_null_handling_ibis_duckdb() -> None:
    """NaN is a missing value in comparison steps on DuckDB tables, as it is with Polars."""

    df = pl.DataFrame(
        {
            "float_col": [1.0, 2.0, float("nan"), None, 5.0],
            "int_col": [1, 1, 1, 1, 1],
        }
    )
    tbl = ibis.duckdb.connect().create_table("nan_tbl", df.to_arrow())

    for data in [df, tbl]:
        # With `na_pass=False`, NaN and None both fail (DuckDB treats NaN as larger than any
        # number, so without the NaN check `NaN > 0` would pass)
        for method_name, method_args in [
            ("col_vals_gt", {"value": 0}),
            ("col_vals_ge", {"value": 1}),
            ("col_vals_lt", {"value": 10}),
            ("col_vals_le", {"value": 5}),
            ("col_vals_ne", {"value": 3}),
            ("col_vals_ge", {"value": col("int_col")}),
        ]:
            validation = getattr(Validate(data), method_name)(
                columns="float_col", na_pass=False, **method_args
            ).interrogate()

            assert validation.n_passed(i=1, scalar=True) == 3  # 1.0, 2.0, 5.0
            assert validation.n_failed(i=1, scalar=True) == 2  # NaN, None

        # With `na_pass=True`, NaN and None both pass
        validation = Validate(data).col_vals_lt(columns="float_col", value=0, na_pass=True)
        validation = validation.interrogate()

        assert validation.n_passed(i=1, scalar=True) == 2  # NaN, None
        assert validation.n_failed(i=1, scalar=True) == 3  # 1.0, 2.0, 5.0

        # A NaN in the comparison column is also a missing value
        validation = (
            Validate(data)
            .col_vals_gt(columns="int_col", value=col("float_col"), na_pass=True)
            .interrogate()
        )

        assert validation.n_passed(i=1, scalar=True) == 2  # NaN, None
        assert validation.n_failed(i=1, scalar=True) == 3  # 1.0, 2.0, 5.0


def test_edge_case_nan_vs_none_distinction() -> None:
    """Test edge cases around NaN vs None distinction."""

    # Test specifically the use of `float("nan")` with `na_pass=False`
    df = pl.DataFrame(
        {
            "values": [1.0, 2.0, float("nan"), 4.0, 5.0]  # Explicit float("nan")
        }
    )

    # This was the original failing case, NaN should fail with `na_pass=False`
    validation = Validate(df).col_vals_ge(columns="values", value=0, na_pass=False).interrogate()

    assert validation.n_passed(i=1, scalar=True) == 4  # 1.0, 2.0, 4.0, 5.0
    assert validation.n_failed(i=1, scalar=True) == 1  # float("nan")

    # Also test `col_vals_le()` (the method that was working in the original issue)
    validation_le = (
        Validate(df).col_vals_le(columns="values", value=10, na_pass=False).interrogate()
    )

    assert validation_le.n_passed(i=1, scalar=True) == 4  # 1.0, 2.0, 4.0, 5.0
    assert validation_le.n_failed(i=1, scalar=True) == 1  # float("nan")

    # Test mixed None and NaN values in column
    df_mixed = pl.DataFrame(
        {
            "values": [1.0, None, float("nan"), 4.0]  # Both None and NaN
        }
    )

    validation_mixed = (
        Validate(df_mixed).col_vals_gt(columns="values", value=0, na_pass=False).interrogate()
    )

    assert validation_mixed.n_passed(i=1, scalar=True) == 2  # 1.0, 4.0
    assert validation_mixed.n_failed(i=1, scalar=True) == 2  # None, float("nan")


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_col_vals_in_set_comprehensive(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    assert (
        Validate(tbl)
        .col_vals_in_set(columns="x", set=[1, 2, 3, 4])
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 4
    )
    assert (
        Validate(tbl)
        .col_vals_in_set(columns="x", set=[0, 1, 2, 3, 4, 5, 6])
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 4
    )
    assert (
        Validate(tbl)
        .col_vals_in_set(columns="x", set=[1.0, 2.0, 3.0, 4.0])
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 4
    )
    assert (
        Validate(tbl)
        .col_vals_in_set(columns="x", set=[1.00001, 2.00001, 3.00001, 4.00001])
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(tbl)
        .col_vals_in_set(columns="x", set=[-1, -2, -3, -4])
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_col_vals_not_in_set(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    validation_1 = Validate(tbl).col_vals_not_in_set(columns="x", set=[5, 6, 7]).interrogate()

    assert validation_1.n_passed(i=1, scalar=True) == 4
    assert validation_1.n_failed(i=1, scalar=True) == 0

    validation_2 = Validate(tbl).col_vals_not_in_set(columns="x", set=[4, 5, 6, 7]).interrogate()

    assert validation_2.n_passed(i=1, scalar=True) == 3
    assert validation_2.n_failed(i=1, scalar=True) == 1


def _not_in_set_test_table(tbl_type: str):
    """A column with values `x`, missing, `y`, `z` (or 1, missing, 2, 3), for `set=` `["x"]`/`[1]`."""
    strings = ["x", None, "y", "z"]
    if tbl_type == "polars_float":
        return pl.DataFrame({"a": [1.0, None, 2.0, 3.0]}), [1.0]
    if tbl_type == "polars_lazy":
        return pl.LazyFrame({"a": strings}), ["x"]
    if tbl_type == "polars_enum":
        return pl.DataFrame({"a": strings}, schema={"a": pl.Enum(["x", "y", "z"])}), ["x"]
    if tbl_type == "pandas_float":
        return pd.DataFrame({"a": [1.0, None, 2.0, 3.0]}), [1.0]
    if tbl_type == "pandas_object":
        return pd.DataFrame({"a": strings}), ["x"]
    if tbl_type == "pandas_string_pyarrow":
        return pd.DataFrame({"a": pd.array(strings, dtype="string[pyarrow]")}), ["x"]
    if tbl_type == "pandas_Int64":
        return pd.DataFrame({"a": pd.array([1, None, 2, 3], dtype="Int64")}), [1]
    if tbl_type == "duckdb":
        return ibis.duckdb.connect().create_table("tbl", pl.DataFrame({"a": strings})), ["x"]


NOT_IN_SET_TBL_TYPES = [
    "polars_float",
    "polars_lazy",
    "polars_enum",
    "pandas_float",
    "pandas_object",
    "pandas_string_pyarrow",
    "pandas_Int64",
    "duckdb",
]


@pytest.mark.parametrize("tbl_type", NOT_IN_SET_TBL_TYPES)
@pytest.mark.parametrize("na_pass, expected", [(False, (2, 2)), (True, (3, 1))])
def test_col_vals_not_in_set_missing_values(tbl_type, na_pass, expected) -> None:
    # The missing value fails unless `na_pass=True`, and every row counts as passing or failing
    tbl, set_values = _not_in_set_test_table(tbl_type)

    validation = (
        Validate(tbl)
        .col_vals_not_in_set(columns="a", set=set_values, na_pass=na_pass)
        .interrogate()
    )

    assert (
        validation.n_passed(i=1, scalar=True),
        validation.n_failed(i=1, scalar=True),
    ) == expected


@pytest.mark.parametrize("tbl_type", NOT_IN_SET_TBL_TYPES)
@pytest.mark.parametrize("null_is_missing, expected", [(False, (3, 1)), (True, (4, 0))])
def test_col_vals_not_in_set_missing_spec(tbl_type, null_is_missing, expected) -> None:
    # The value in the set is declared a sentinel, so it passes as a documented missing value;
    # the null passes only with `null_is_missing=True`
    tbl, set_values = _not_in_set_test_table(tbl_type)
    spec = MissingSpec(reasons={set_values[0]: "refused"}, null_is_missing=null_is_missing)

    validation = (
        Validate(tbl).col_vals_not_in_set(columns="a", set=set_values, missing=spec).interrogate()
    )

    assert (
        validation.n_passed(i=1, scalar=True),
        validation.n_failed(i=1, scalar=True),
    ) == expected


def test_col_vals_not_in_set_nan() -> None:
    # `NaN` counts as missing on every backend, so it fails unless `na_pass=True`
    data = {"a": [1.0, float("nan"), 2.0]}

    for tbl in [pd.DataFrame(data), pl.DataFrame(data)]:
        for na_pass, expected in [(False, (1, 2)), (True, (2, 1))]:
            validation = (
                Validate(tbl)
                .col_vals_not_in_set(columns="a", set=[1.0], na_pass=na_pass)
                .interrogate()
            )
            assert (
                validation.n_passed(i=1, scalar=True),
                validation.n_failed(i=1, scalar=True),
            ) == expected


def test_col_vals_not_in_set_none_in_set_raises() -> None:
    with pytest.raises(ValueError, match="na_pass=True"):
        Validate(pl.DataFrame({"a": [1]})).col_vals_not_in_set(columns="a", set=[1, None])


def test_col_vals_not_in_set_na_pass_round_trips() -> None:
    validation = Validate(pl.DataFrame({"a": [1]})).col_vals_not_in_set(
        columns="a", set=[2], na_pass=True
    )

    assert "na_pass=True" in validation.to_code()


@pytest.mark.parametrize("tbl_type", ["polars", "polars_lazy", "pandas", "duckdb"])
@pytest.mark.parametrize(
    "x, set_values, n_in_set",
    [
        ([1.0, 2.0, 3.0], [1, 2, 3], 3),  # float column, integer set
        ([1.0, 2.0, 3.5, 4.0], [1, 3.5], 2),  # float column, mixed set
        ([1, 2, 3, 4], [1.0, 2.0], 2),  # integer column, float set
        ([1, 2, 3, 4], [1, 2.5], 1),  # integer column, mixed set
        ([1, 2, 3, 4], [2.5, 3], 1),  # integer column, mixed set (float first)
        ([1, 2, 3, 4], [None, 4.0], 1),  # integer column, float set with `None`
    ],
)
def test_col_vals_in_set_int_float_mismatch(tbl_type, x, set_values, n_in_set) -> None:
    # Polars >= 2.0 no longer coerces between integers and floats in `is_in()`
    tbl = pl.DataFrame({"x": x})
    if tbl_type == "polars_lazy":
        tbl = tbl.lazy()
    elif tbl_type == "pandas":
        tbl = tbl.to_pandas()
    elif tbl_type == "duckdb":
        tbl = ibis.memtable(tbl.to_pandas())

    validation_in = Validate(tbl).col_vals_in_set(columns="x", set=set_values).interrogate()

    assert validation_in.n_passed(i=1, scalar=True) == n_in_set

    # `col_vals_not_in_set()` doesn't accept `None` in `set=`
    if None not in set_values:
        validation_not_in = (
            Validate(tbl).col_vals_not_in_set(columns="x", set=set_values).interrogate()
        )

        assert validation_not_in.n_passed(i=1, scalar=True) == len(x) - n_in_set


@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "pandas_pyarrow", "pyarrow", "duckdb"])
def test_col_vals_in_set_negative_zero(tbl_type) -> None:
    # `-0.0` (e.g., a small negative value rounded to `0`) is equal to `0`, so it's in a set with
    # `0` (PyArrow's `is_in()` tells them apart)
    x = [round(-0.004, 2), 0.0, 0.5, 1.0]
    if tbl_type == "pandas_pyarrow":
        tbl = pd.DataFrame({"x": pd.array(x, dtype="double[pyarrow]")})
    elif tbl_type == "pyarrow":
        tbl = pa.table({"x": x})
    else:
        tbl = pl.DataFrame({"x": x})
        if tbl_type == "pandas":
            tbl = tbl.to_pandas()
        elif tbl_type == "duckdb":
            tbl = ibis.memtable(tbl.to_pandas())

    validation = (
        Validate(tbl)
        .col_vals_in_set(columns="x", set=[0, 0.5, 1])
        .col_vals_not_in_set(columns="x", set=[0])
        .col_vals_in_set(columns="x", set=[-0.0])
        .interrogate()
    )

    assert [(step.n_passed, step.n_failed) for step in validation.validation_info] == [
        (4, 0),
        (2, 2),
        (2, 2),
    ]


def test_schema_validation_with_case_sensitivity() -> None:
    tbl = pl.DataFrame({"Column_A": [1, 2, 3], "COLUMN_B": ["x", "y", "z"]})

    # Test case-sensitive column names (should fail)
    schema_case_sensitive = Schema(columns=[("column_a", "Int64"), ("column_b", "String")])
    validation_case_sens = (
        Validate(tbl)
        .col_schema_match(schema=schema_case_sensitive, case_sensitive_colnames=True)
        .interrogate()
    )

    assert not validation_case_sens.all_passed()

    # Test case-insensitive column names (should pass)
    validation_case_insens = (
        Validate(tbl)
        .col_schema_match(schema=schema_case_sensitive, case_sensitive_colnames=False)
        .interrogate()
    )

    assert validation_case_insens.all_passed()


def test_schema_validation_with_dtype_case_sensitivity() -> None:
    tbl = pl.DataFrame({"col": [1, 2, 3]})

    # Test with mixed case dtype
    schema = Schema(columns=[("col", "int64")])  # lowercase

    # Case-sensitive dtype matching (should fail)
    validation_case_sens = (
        Validate(tbl).col_schema_match(schema=schema, case_sensitive_dtypes=True).interrogate()
    )

    assert not validation_case_sens.all_passed()

    # Case-insensitive dtype matching (should pass)
    validation_case_insens = (
        Validate(tbl).col_schema_match(schema=schema, case_sensitive_dtypes=False).interrogate()
    )

    assert validation_case_insens.all_passed()

    # Case-insensitive dtype matching (should pass)
    validation_case_insens = (
        Validate(tbl).col_schema_match(schema=schema, case_sensitive_dtypes=False).interrogate()
    )

    assert validation_case_insens.all_passed()


def test_schema_validation_partial_dtype_matching() -> None:
    tbl = pl.DataFrame({"col": [1, 2, 3]})  # Int64

    # Schema with partial dtype (e.g., just "Int" instead of "Int64")
    schema = Schema(columns=[("col", "Int")])

    # Full match required (should fail)
    validation_full = (
        Validate(tbl).col_schema_match(schema=schema, full_match_dtypes=True).interrogate()
    )

    assert not validation_full.all_passed()

    # Partial match allowed (should pass)
    validation_partial = (
        Validate(tbl).col_schema_match(schema=schema, full_match_dtypes=False).interrogate()
    )

    assert validation_partial.all_passed()


def test_schema_validation_order_sensitivity() -> None:
    tbl = pl.DataFrame({"b": [1, 2, 3], "a": ["x", "y", "z"]})  # columns in b, a order

    schema = Schema(columns=[("a", "String"), ("b", "Int64")])  # expects a, b order

    # Order required (should fail)
    validation_ordered = Validate(tbl).col_schema_match(schema=schema, in_order=True).interrogate()

    assert not validation_ordered.all_passed()

    # Order not required (should pass)
    validation_unordered = (
        Validate(tbl).col_schema_match(schema=schema, in_order=False).interrogate()
    )

    assert validation_unordered.all_passed()


def test_schema_validation_completeness() -> None:
    tbl = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"], "c": [1.0, 2.0, 3.0]})

    # Schema with subset of columns
    schema = Schema(columns=[("a", "Int64"), ("b", "String")])

    # Complete match required (should fail: missing column c in schema)
    validation_complete = Validate(tbl).col_schema_match(schema=schema, complete=True).interrogate()

    assert not validation_complete.all_passed()

    # Subset match allowed (should pass)
    validation_subset = Validate(tbl).col_schema_match(schema=schema, complete=False).interrogate()

    assert validation_subset.all_passed()


def test_col_schema_match_with_duplicate_column_in_schema() -> None:
    """Test schema match with duplicate column specification (edge case)."""
    tbl = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})

    # Schema with duplicate column - edge case
    schema = Schema(columns=["a", "a", "b"])
    validation = Validate(data=tbl).col_schema_match(schema=schema).interrogate()

    # The duplicate should be flagged
    assert validation.n_failed(i=1, scalar=True) >= 1


def test_date_time_validation_with_string_conversion() -> None:
    tbl = pl.DataFrame(
        {
            "date_str": ["2023-01-01", "2023-06-15", "2023-12-31"],
            "datetime_str": ["2023-01-01 10:30:00", "2023-06-15 14:45:30", "2023-12-31 23:59:59"],
        }
    ).with_columns(
        [
            pl.col("date_str").str.to_date().alias("date_col"),
            pl.col("datetime_str").str.to_datetime().alias("datetime_col"),
        ]
    )

    # Test date comparisons with actual date columns
    validation_date = (
        Validate(tbl)
        .col_vals_gt(columns="date_col", value=datetime.date(2023, 1, 1))
        .col_vals_lt(columns="date_col", value=datetime.date(2024, 1, 1))
        .interrogate()
    )

    # Should handle date comparisons
    assert validation_date.n_passed(i=1, scalar=True) == 2  # Two dates after 2023-01-01
    assert validation_date.n_passed(i=2, scalar=True) == 3  # All dates before 2024-01-01

    # Test datetime comparisons with actual datetime columns
    validation_datetime = (
        Validate(tbl)
        .col_vals_between(
            columns="datetime_col",
            left=datetime.datetime(2023, 1, 1, 0, 0, 0),
            right=datetime.datetime(2023, 12, 31, 23, 59, 59),
        )
        .interrogate()
    )

    assert validation_datetime.all_passed()


def test_date_time_validation_with_string_conversion_pandas() -> None:
    tbl = pd.DataFrame(
        {
            "date_str": ["2023-01-01", "2023-06-15", "2023-12-31"],
            "datetime_str": ["2023-01-01 10:30:00", "2023-06-15 14:45:30", "2023-12-31 23:59:59"],
        }
    )
    # Convert string columns to datetime
    tbl["date_col"] = pd.to_datetime(tbl["date_str"]).dt.date
    tbl["datetime_col"] = pd.to_datetime(tbl["datetime_str"])

    # Test date comparisons with actual date columns
    validation_date = (
        Validate(tbl)
        .col_vals_gt(columns="date_col", value=datetime.date(2023, 1, 1))
        .col_vals_lt(columns="date_col", value=datetime.date(2024, 1, 1))
        .interrogate()
    )

    # Should handle date comparisons
    assert validation_date.n_passed(i=1, scalar=True) == 2  # Two dates after 2023-01-01
    assert validation_date.n_passed(i=2, scalar=True) == 3  # All dates before 2024-01-01

    # Test datetime comparisons with actual datetime columns
    validation_datetime = (
        Validate(tbl)
        .col_vals_between(
            columns="datetime_col",
            left=datetime.datetime(2023, 1, 1, 0, 0, 0),
            right=datetime.datetime(2023, 12, 31, 23, 59, 59),
        )
        .interrogate()
    )

    assert validation_datetime.all_passed()


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_date_time_validation_with_string_conversion_pyspark() -> None:
    spark = get_spark_session()

    # Create DataFrame with string date/datetime columns
    schema = StructType(
        [
            StructField("date_str", StringType(), True),
            StructField("datetime_str", StringType(), True),
        ]
    )

    data = [
        ("2023-01-01", "2023-01-01 10:30:00"),
        ("2023-06-15", "2023-06-15 14:45:30"),
        ("2023-12-31", "2023-12-31 23:59:59"),
    ]

    tbl = spark.createDataFrame(data, schema)

    # Convert string columns to date/timestamp
    tbl = tbl.withColumn("date_col", F.to_date(F.col("date_str"), "yyyy-MM-dd"))
    tbl = tbl.withColumn(
        "datetime_col", F.to_timestamp(F.col("datetime_str"), "yyyy-MM-dd HH:mm:ss")
    )

    # Test date comparisons with actual date columns
    validation_date = (
        Validate(tbl)
        .col_vals_gt(columns="date_col", value=datetime.date(2023, 1, 1))
        .col_vals_lt(columns="date_col", value=datetime.date(2024, 1, 1))
        .interrogate()
    )

    # Should handle date comparisons
    assert validation_date.n_passed(i=1, scalar=True) == 2  # Two dates after 2023-01-01
    assert validation_date.n_passed(i=2, scalar=True) == 3  # All dates before 2024-01-01

    # Test datetime comparisons with actual datetime columns
    validation_datetime = (
        Validate(tbl)
        .col_vals_between(
            columns="datetime_col",
            left=datetime.datetime(2023, 1, 1, 0, 0, 0),
            right=datetime.datetime(2023, 12, 31, 23, 59, 59),
        )
        .interrogate()
    )

    assert validation_datetime.all_passed()


def test_validation_with_custom_actions() -> None:
    captured_metadata = []

    def custom_action() -> str:
        metadata = get_action_metadata()
        if metadata:
            captured_metadata.append(metadata)
        return "Custom action triggered"

    tbl = pl.DataFrame({"values": [1, 2, 3, 4, 5]})

    # Create validation that will trigger action on failure
    validation = (
        Validate(tbl, thresholds=Thresholds(warning=0.1), actions=Actions(warning=custom_action))
        .col_vals_gt(columns="values", value=3)  # 2/5 pass, 3/5 fail (60% failure > 10% warning)
        .interrogate()
    )

    # Action should have been triggered due to exceeding warning threshold
    assert len(captured_metadata) > 0


def test_validation_with_final_actions() -> None:
    captured_summary = []

    def final_action() -> str:
        summary = get_validation_summary()
        if summary:
            captured_summary.append(summary)
        return "Final action completed"

    tbl = pl.DataFrame({"values": [1, 2, 3, 4, 5]})

    validation = (
        Validate(tbl, final_actions=FinalActions(final_action))
        .col_vals_gt(columns="values", value=0)
        .col_vals_lt(columns="values", value=10)
        .interrogate()
    )

    # Final action should have captured validation summary
    assert len(captured_summary) > 0
    assert captured_summary[0] is not None


def test_validation_with_complex_pre_function() -> None:
    tbl = pl.DataFrame(
        {
            "first_name": ["John", "Jane", "Bob"],
            "last_name": ["Doe", "Smith", "Johnson"],
            "age": [25, 30, 35],
        }
    )

    def complex_pre(df):
        # Create full name and age category
        return df.with_columns(
            [
                pl.concat_str([pl.col("first_name"), pl.col("last_name")], separator=" ").alias(
                    "full_name"
                ),
                pl.when(pl.col("age") < 30)
                .then(pl.lit("Young"))
                .otherwise(pl.lit("Adult"))
                .alias("age_category"),
            ]
        )

    validation = (
        Validate(tbl)
        .col_vals_regex(columns="full_name", pattern=r"^[A-Za-z\s]+$", pre=complex_pre)
        .col_vals_in_set(columns="age_category", set=["Young", "Adult"], pre=complex_pre)
        .interrogate()
    )

    # Both validations should pass
    assert validation.all_passed()


def test_pointblank_config_modifications() -> None:
    # Test with all options disabled
    config_minimal = PointblankConfig(
        report_incl_header=False, report_incl_footer=False, preview_incl_header=False
    )

    assert config_minimal.report_incl_header is False
    assert config_minimal.report_incl_footer is False
    assert config_minimal.preview_incl_header is False

    # Test string representation
    str_repr = str(config_minimal)

    assert "False" in str_repr
    assert "PointblankConfig" in str_repr


def test_preview_with_extreme_values() -> None:
    tbl = pl.DataFrame({"col": range(100)})

    # Test with very large head/tail values
    try:
        preview(tbl, n_head=1000, n_tail=1000, limit=2500)
        # Should not raise error if limit is sufficient
    except ValueError:
        # Expected if total exceeds limit
        pass

    # Test with zero values
    preview(tbl, n_head=0, n_tail=0)  # Should show middle section

    # Test with unequal head/tail
    preview(tbl, n_head=10, n_tail=5)


@pytest.mark.parametrize("tbl_fixture", TBL_DATES_TIMES_TEXT_LIST)
def test_col_vals_regex(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    assert (
        Validate(tbl)
        .col_vals_regex(columns="text", pattern=r"[0-9]-[a-z]{3}-[0-9]{3}")
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )
    assert (
        Validate(tbl)
        .col_vals_regex(columns="text", pattern=r"[0-9]-[a-z]{3}-[0-9]{3}", na_pass=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 3
    )
    assert (
        Validate(tbl)
        .col_vals_regex(columns="text", pattern=r"^[0-9]-[a-z]{3}-[0-9]{3}$", na_pass=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 3
    )


@pytest.mark.parametrize("tbl_fixture", TBL_DATES_TIMES_TEXT_LIST)
def test_col_vals_regex_inverse(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    # Test inverse=False (default behavior, should match existing tests)
    assert (
        Validate(tbl)
        .col_vals_regex(columns="text", pattern=r"[0-9]-[a-z]{3}-[0-9]{3}", inverse=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    # Test inverse=True (should fail where pattern matches)
    # Data: [None, "5-egh-163", "8-kdg-938"] (pattern= matches the 2 strings)
    # Inverse=True means we want values that DON'T match the pattern
    # The 2 strings that match the pattern now fail with inverse=True
    # None is missing and na_pass=False, so it fails too
    # So no values pass
    assert (
        Validate(tbl)
        .col_vals_regex(columns="text", pattern=r"[0-9]-[a-z]{3}-[0-9]{3}", inverse=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Test inverse=True with na_pass=True
    # None doesn't match pattern AND na_pass=True, so None passes
    # The 2 strings match the pattern, so with inverse=True they fail
    # Result: 1 pass (None)
    assert (
        Validate(tbl)
        .col_vals_regex(
            columns="text", pattern=r"[0-9]-[a-z]{3}-[0-9]{3}", inverse=True, na_pass=True
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Test inverse=True with a pattern that doesn't match anything
    # If pattern doesn't match any values, then inverse=True should pass all non-null values
    # With na_pass=True, should pass all 3 values
    assert (
        Validate(tbl)
        .col_vals_regex(columns="text", pattern=r"xyz", inverse=True, na_pass=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 3
    )


def test_col_vals_expr_polars_tbl() -> None:
    df = load_dataset(tbl_type="polars")

    pl_expr = (pl.col("c") > pl.col("a")) & (pl.col("d") > pl.col("c"))
    nw_expr = (nw.col("c") > nw.col("a")) & (nw.col("d") > nw.col("c"))

    assert (
        Validate(data=df).col_vals_expr(expr=pl_expr).interrogate().n_passed(i=1, scalar=True) == 6
    )
    assert (
        Validate(data=df).col_vals_expr(expr=pl_expr).interrogate().n_failed(i=1, scalar=True) == 7
    )

    assert (
        Validate(data=df).col_vals_expr(expr=nw_expr).interrogate().n_passed(i=1, scalar=True) == 6
    )
    assert (
        Validate(data=df).col_vals_expr(expr=nw_expr).interrogate().n_failed(i=1, scalar=True) == 7
    )


def test_col_vals_expr_null_results_fail() -> None:
    """Test that rows where the expression gives a null fail on every backend."""
    data = {"a": [1.0, 2.0, None, 5.0, 2.0]}

    tbls_exprs = [
        (pl.DataFrame(data), pl.col("a") > 1),
        (pl.DataFrame(data), nw.col("a") > 1),
        (pl.LazyFrame(data), pl.col("a") > 1),
        (pd.DataFrame(data), lambda df: df["a"] > 1),
        (pd.DataFrame(data), nw.col("a") > 1),
        (pd.DataFrame({"a": pd.array([1, 2, None, 5, 2], dtype="Int64")}), lambda df: df["a"] > 1),
    ]

    for tbl, expr in tbls_exprs:
        validation = Validate(data=tbl).col_vals_expr(expr=expr).interrogate()

        assert validation.n_passed(i=1, scalar=True) == 3
        assert validation.n_failed(i=1, scalar=True) == 2
        assert validation.n(i=1, scalar=True) == 5

        extract = validation.get_data_extracts(i=1, frame=True)
        assert list(extract["_row_num_"]) == [1, 3]


def _expr_test_tables(data: dict) -> dict:
    """The same data as Polars, pandas (NumPy and nullable dtypes), PyArrow, and Ibis tables."""
    tbl_pl = pl.DataFrame(data)
    return {
        "polars": tbl_pl,
        "polars_lazy": tbl_pl.lazy(),
        "pandas": tbl_pl.to_pandas(),
        "pandas_nullable": tbl_pl.to_pandas().convert_dtypes(),
        "pyarrow": tbl_pl.to_arrow(),
        "duckdb": ibis.duckdb.connect().create_table("tbl", tbl_pl),
        "memtable": ibis.memtable(tbl_pl),
    }


EXPR_TEST_DATA = {"a": [1, 2, 3, 4], "c": [5, None, 1, 9]}


@pytest.mark.parametrize("tbl_name", list(_expr_test_tables(EXPR_TEST_DATA)))
def test_col_vals_expr_narwhals_every_backend(tbl_name) -> None:
    """A Narwhals expression runs on every backend, and its null result (row 2) fails."""
    tbl = _expr_test_tables(EXPR_TEST_DATA)[tbl_name]

    validation = Validate(data=tbl).col_vals_expr(expr=nw.col("c") > 2).interrogate()

    assert validation.n_passed(i=1, scalar=True) == 2
    assert validation.n_failed(i=1, scalar=True) == 2


def test_col_vals_expr_ibis_native() -> None:
    tbl = _expr_test_tables(EXPR_TEST_DATA)["duckdb"]

    for expr in [lambda t: t.c > 2, ibis._.c > 2]:
        validation = Validate(data=tbl).col_vals_expr(expr=expr).interrogate()

        assert validation.n_passed(i=1, scalar=True) == 2
        assert validation.n_failed(i=1, scalar=True) == 2


def test_col_vals_expr_function_on_polars() -> None:
    """A function is given the table, so pandas-style lambdas also work on Polars tables."""
    tbl = pl.DataFrame(EXPR_TEST_DATA)

    validation = Validate(data=tbl).col_vals_expr(expr=lambda df: df["c"] > 2).interrogate()

    assert validation.n_passed(i=1, scalar=True) == 2
    assert validation.n_failed(i=1, scalar=True) == 2


def test_col_vals_expr_pandas_object_booleans() -> None:
    """pandas gives an `object` column for booleans mixed with nulls; the nulls fail."""
    tbl = pd.DataFrame({"s": ["apple", None, "banana", "cherry"]})

    validation = (
        Validate(data=tbl).col_vals_expr(expr=lambda df: df["s"].str.contains("an")).interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1
    assert validation.n_failed(i=1, scalar=True) == 3


@pytest.mark.parametrize(
    "tbl, expr, note",
    [
        # Non-boolean results
        (pl.DataFrame(EXPR_TEST_DATA), pl.col("a").cast(pl.Int64), "the Int64 type"),
        (pl.DataFrame(EXPR_TEST_DATA), pl.col("a").cast(pl.String), "the String type"),
        (pd.DataFrame(EXPR_TEST_DATA), lambda df: df["a"] - 1, "the Int64 type"),
        # Expressions referencing a missing column
        (pl.DataFrame(EXPR_TEST_DATA), pl.col("zzz") > 1, "zzz"),
        (pl.LazyFrame(EXPR_TEST_DATA), pl.col("zzz") > 1, "zzz"),
        (pd.DataFrame(EXPR_TEST_DATA), lambda df: df["zzz"] > 1, "zzz"),
        (ibis.memtable(EXPR_TEST_DATA), nw.col("zzz") > 1, "zzz"),
        # An expression from a library that doesn't match the table
        (pd.DataFrame(EXPR_TEST_DATA), pl.col("a") > 1, "polars Expr"),
        (ibis.memtable(EXPR_TEST_DATA), pl.col("a") > 1, "polars Expr"),
    ],
)
def test_col_vals_expr_eval_error(tbl, expr, note) -> None:
    """An expression that can't be evaluated is an evaluation error, not a crash or a pass."""
    validation = (
        Validate(data=tbl).col_vals_expr(expr=expr).col_vals_gt(columns="a", value=0).interrogate()
    )

    step = validation.validation_info[0]
    assert step.eval_error is True
    assert step.n_passed is None
    assert note in step.notes["eval_error"]["text"]

    # The other steps are still interrogated
    assert validation.n_passed(i=2, scalar=True) == 4


def test_col_vals_expr_pandas_tbl() -> None:
    df = load_dataset(tbl_type="pandas")

    pd_expr = lambda df: (df["c"] > df["a"]) & (df["d"] > df["c"])  # noqa
    nw_expr = (nw.col("c") > nw.col("a")) & (nw.col("d") > nw.col("c"))

    assert (
        Validate(data=df).col_vals_expr(expr=pd_expr).interrogate().n_passed(i=1, scalar=True) == 6
    )
    assert (
        Validate(data=df).col_vals_expr(expr=pd_expr).interrogate().n_failed(i=1, scalar=True) == 7
    )

    assert (
        Validate(data=df).col_vals_expr(expr=nw_expr).interrogate().n_passed(i=1, scalar=True) == 6
    )
    assert (
        Validate(data=df).col_vals_expr(expr=nw_expr).interrogate().n_failed(i=1, scalar=True) == 7
    )


def test_col_vals_expr_step_report() -> None:
    """Test that `get_step_report()` works for `col_vals_expr()` validations."""

    # Polars test
    df_pl = pl.DataFrame({"a": ["foo"], "b": ["bar"]})
    validation_pl = Validate(data=df_pl).col_vals_expr(pl.col("a") == pl.col("b")).interrogate()

    # This should not throw an exception (the original issue)
    result_pl = validation_pl.get_step_report(1)

    assert result_pl is not None

    # Check that the expression is shown in the report
    html_pl = result_pl.as_raw_html()

    assert "The following column expression holds:" in html_pl

    # Pandas test
    df_pd = pd.DataFrame({"a": ["foo"], "b": ["bar"]})
    validation_pd = Validate(data=df_pd).col_vals_expr(lambda df: df["a"] == df["b"]).interrogate()

    # This should not throw an exception
    result_pd = validation_pd.get_step_report(1)

    assert result_pd is not None


def test_col_schema_match_step_report_without_polars(monkeypatch) -> None:
    """A schema step report doesn't need polars, which is an optional dependency."""

    class BlockPolars:
        def find_spec(self, name, path=None, target=None):
            if name == "polars" or name.startswith("polars."):
                raise ModuleNotFoundError("No module named 'polars'")
            return None

    monkeypatch.delitem(sys.modules, "polars", raising=False)
    monkeypatch.setattr(sys, "meta_path", [BlockPolars(), *sys.meta_path])

    df = pd.DataFrame({"a": [1, 2, 3]})
    validation = Validate(data=df).col_schema_match(Schema(columns=["a"])).interrogate()

    assert validation.all_passed()
    assert validation.get_step_report(1) is not None

    # (a column without a match has no index, and the others are still shown as integers)
    validation = Validate(data=df).col_schema_match(Schema(columns=["a", "b"])).interrogate()
    report_df = validation.get_step_report(-99)

    assert str(report_df["index_target"].dtype) == "Int64"
    assert str(report_df["index_exp"].dtype) == "Int64"
    assert report_df["index_exp"].tolist() == [1, 2]
    assert report_df["index_target"].isna().tolist() == [False, True]


def test_col_vals_expr_display_text_formatting() -> None:
    """Test that `col_vals_expr()` step reports don't show 'IN COLUMN None' text."""

    # Create test data where expression will fail for some rows
    df = pl.DataFrame(
        {
            "a": [1, 2, 3, 4, 5, 6],
            "b": [2, 3, 4, 5, 6, 7],
        }
    )

    # Test failing case, which should not show "IN COLUMN None"
    validator_fail = Validate(df).col_vals_expr(pl.col("a") > pl.col("b")).interrogate()
    report_html_fail = validator_fail.get_step_report(i=1).as_raw_html()

    # Main assertions: no column references for expression validations
    assert "IN COLUMN None" not in report_html_fail
    assert "IN COLUMN" not in report_html_fail

    # Verify it has the basic failure structure
    assert "TEST UNIT FAILURES" in report_html_fail


def test_col_vals_expr_tabular_report_columns_and_alias() -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "b": [0, 1, 2]})

    validation = (
        Validate(df)
        .col_vals_expr(expr=pl.col("a") > pl.col("b"))
        .col_vals_expr(expr=(pl.col("b") % 1 == 0).alias("b_<is>_int"))
        .col_vals_expr(expr=lambda df: df["a"] > 0)
        .interrogate()
    )

    report_html = validation.get_tabular_report().as_raw_html()

    # The columns referenced in each expression are shown in the COLUMNS cell
    assert ">a, b</td>" in report_html
    assert ">b</td>" in report_html

    # The columns of a function can't be determined, so an em dash is used
    assert ">&mdash;</td>" in report_html

    # Steps without an alias keep the plain step text
    assert report_html.count("col_vals_expr()") == 2

    # The alias of an expression is shown (escaped) in the step text
    assert "col_vals_expr(<span title='b_&lt;is&gt;_int'" in report_html
    assert ">b_&lt;is&gt;_int</span>)" in report_html


@pytest.mark.skipif(sys.version_info < (3, 11), reason="requires exact call positions")
def test_col_vals_expr_expression_source_note() -> None:
    import html as html_lib

    df = pl.DataFrame({"a": [1, 2, 3], "b": [0, 1, 2]})

    validation = (
        Validate(df)
        .col_vals_expr(expr=pl.col("a") * 2 > pl.col("b"))
        .col_vals_expr(
            expr=(
                (pl.col("a") > 0)
                & (pl.col("b") >= 0)
                & pl.col("a").cast(pl.String).str.contains(r"^[0-9_]+$")
            )
        )
        .interrogate()
    )

    # The expression is stored as written by the user, along with a plain-text note
    assert validation.validation_info[0].expr_source == 'pl.col("a") * 2 > pl.col("b")'
    assert validation.get_note(i=1, key="expr", format="text") == (
        'Expression: pl.col("a") * 2 > pl.col("b")'
    )
    assert validation.validation_info[1].expr_source.startswith("(\n    (pl.col")

    report_html = validation.get_tabular_report().as_raw_html()

    # A short expression is shown in full, with Markdown-sensitive characters kept
    assert ">pl.col(&quot;a&quot;) * 2 &gt; pl.col(&quot;b&quot;)</code>" in report_html

    # A long expression gets a truncated preview and a disclosure with its full text
    assert report_html.count("<details") == 1
    assert ">Expression</summary>" in report_html
    assert "…</code>" in report_html
    assert 'str.contains(r"^[0-9_]+$")\n)</pre>' in html_lib.unescape(report_html)


def test_col_vals_expr_no_expression_source_note_without_source() -> None:
    # Without the source text (here, a validation built through `exec()`), no note is made
    namespace = {"Validate": Validate, "pl": pl, "df": pl.DataFrame({"a": [1, 2, 3]})}
    exec('validation = Validate(df).col_vals_expr(expr=pl.col("a") > 0).interrogate()', namespace)
    validation = namespace["validation"]

    assert validation.validation_info[0].expr_source is None
    assert validation.get_note(i=1, key="expr") is None
    assert "(expr)" not in validation.get_tabular_report().as_raw_html()


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_rows_distinct(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    assert Validate(tbl).rows_distinct().interrogate().n_passed(i=1, scalar=True) == 4
    assert (
        Validate(tbl)
        .rows_distinct(columns_subset=["x", "y"])
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 4
    )
    assert (
        Validate(tbl)
        .rows_distinct(columns_subset=["y", "z"])
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 4
    )
    assert (
        Validate(tbl)
        .rows_distinct(columns_subset=["x", "z"])
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 4
    )
    assert (
        Validate(tbl).rows_distinct(columns_subset="x").interrogate().n_passed(i=1, scalar=True)
        == 4
    )
    assert (
        Validate(tbl).rows_distinct(columns_subset="y").interrogate().n_passed(i=1, scalar=True)
        == 4
    )
    assert (
        Validate(tbl).rows_distinct(columns_subset="z").interrogate().n_passed(i=1, scalar=True)
        == 0
    )


@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "duckdb"])
def test_rows_distinct_complete_column_selectors(tbl_type) -> None:
    """A `columns_subset=` selector gives the columns that one step uses together."""
    tbl = pl.DataFrame({"a1": [1, 1, 2, None], "a2": [2, 2, 3, 4], "b": [1, 2, 3, 4]})
    if tbl_type == "pandas":
        tbl = tbl.to_pandas()
    elif tbl_type == "duckdb":
        tbl = ibis.memtable(tbl)

    validation = (
        Validate(tbl)
        .rows_distinct(columns_subset=starts_with("a"))
        .rows_complete(columns_subset=starts_with("a"))
        .rows_distinct(columns_subset=col(starts_with("a") | matches("^b$")))
        .rows_distinct(columns_subset=ncs.numeric())
        .interrogate()
    )

    steps = validation.validation_info
    assert [step.column for step in steps] == [
        ["a1", "a2"],
        ["a1", "a2"],
        ["a1", "a2", "b"],
        ["a1", "a2", "b"],
    ]
    assert [step.n_failed for step in steps] == [2, 1, 0, 0]
    assert not any(step.eval_error for step in steps)


@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "duckdb"])
def test_rows_distinct_complete_tuple_columns_subset(tbl_type) -> None:
    """A tuple of names in `columns_subset=` works like a list."""
    tbl = pl.DataFrame({"k": [1, 2, 2], "b": [3, 4, 4], "c": [None, 1, 2]})
    if tbl_type == "pandas":
        tbl = tbl.to_pandas()
    elif tbl_type == "duckdb":
        tbl = ibis.memtable(tbl)

    validation = (
        Validate(tbl)
        .rows_distinct(columns_subset=("k", "b"))
        .rows_complete(columns_subset=("b", "c"))
        .interrogate()
    )

    steps = validation.validation_info
    assert [step.column for step in steps] == [["k", "b"], ["b", "c"]]
    assert [step.n_failed for step in steps] == [2, 1]
    assert not any(step.eval_error for step in steps)
    # The extract of duplicate rows is limited to the subset (this used to raise)
    assert len(validation.get_data_extracts(i=1, frame=True)) == 2


def test_rows_distinct_column_selector_resolution() -> None:
    """A `columns_subset=` selector is resolved after `pre=`, and kept for a new table."""
    tbl = pl.DataFrame({"a1": [1, 1], "a2": [2, 2], "b": [1, 2]})

    # The selector is resolved against the table that `pre=` gives
    step = (
        Validate(tbl)
        .rows_distinct(
            columns_subset=starts_with("x"), pre=lambda df: df.rename({"a1": "x1", "a2": "x2"})
        )
        .interrogate()
        .validation_info[0]
    )
    assert step.column == ["x1", "x2"]
    assert step.n_failed == 2

    # A selector that matches no columns is an evaluation error, with a note
    validation = Validate(tbl).rows_complete(columns_subset=starts_with("z")).interrogate()
    assert validation.validation_info[0].eval_error
    assert validation.get_note(i=1, key="no_columns_resolved") is not None

    # After interrogation, `to_code()` writes the columns that the selector resolved to
    validation = Validate(tbl).rows_distinct(columns_subset=starts_with("a")).interrogate()
    assert '.rows_distinct(columns_subset=["a1", "a2"])' in validation.to_code()
    assert [step.column for step in validation.interrogate().validation_info] == [["a1", "a2"]]

    # `add_steps()` keeps the selector, which is resolved against the new table
    new_tbl = pl.DataFrame({"a1": [1, 2], "a3": [2, 2], "a4": [5, 5]})
    step = Validate(new_tbl).add_steps(validation).interrogate().validation_info[0]
    assert step.column == ["a1", "a3", "a4"]
    assert step.n_failed == 0


@pytest.mark.parametrize(
    "tbl_type",
    ["polars", "pandas"],
)
def test_rows_distinct_with_nulls(tbl_type) -> None:
    """Test that rows_distinct correctly handles rows containing null values (GH#397)."""
    if tbl_type == "polars":
        import polars as pl

        df = pl.DataFrame(
            {"id": ["A", "B", "C"], "name": ["Alice", "Bob", "Charlie"], "score": [100, None, 100]}
        )
    else:
        import pandas as pd

        df = pd.DataFrame(
            {"id": ["A", "B", "C"], "name": ["Alice", "Bob", "Charlie"], "score": [100, None, 100]}
        )

    # All 3 rows are distinct — null should not cause exclusion
    v = Validate(df).rows_distinct().interrogate()
    assert v.n_passed(i=1, scalar=True) == 3
    assert v.n_failed(i=1, scalar=True) == 0

    # Column subset without nulls
    v2 = Validate(df).rows_distinct(columns_subset=["id"]).interrogate()
    assert v2.n_passed(i=1, scalar=True) == 3
    assert v2.n_failed(i=1, scalar=True) == 0

    # Actual duplicates with nulls should still be detected
    if tbl_type == "polars":
        df_dup = pl.DataFrame(
            {
                "id": ["A", "A", "C"],
                "name": ["Alice", "Alice", "Charlie"],
                "score": [None, None, 100],
            }
        )
    else:
        df_dup = pd.DataFrame(
            {
                "id": ["A", "A", "C"],
                "name": ["Alice", "Alice", "Charlie"],
                "score": [None, None, 100],
            }
        )

    v3 = Validate(df_dup).rows_distinct().interrogate()
    assert v3.n_passed(i=1, scalar=True) == 1
    assert v3.n_failed(i=1, scalar=True) == 2


def test_conjointly_polars_native() -> None:
    tbl = load_dataset(dataset="small_table", tbl_type="polars")

    validation = (
        Validate(data=tbl)
        .conjointly(
            lambda df: pl.col("d") > pl.col("a"),
            lambda df: pl.col("a") > 0,
            lambda df: pl.col("a") + pl.col("d") < 12000,
        )
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 13


def test_conjointly_polars_expr_col() -> None:
    tbl = load_dataset(dataset="small_table", tbl_type="polars")

    validation = (
        Validate(data=tbl)
        .conjointly(
            lambda df: expr_col("d") > expr_col("a"),
            lambda df: expr_col("a") > 0,
            lambda df: expr_col("a") + expr_col("d") < 12000,
        )
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 13


def test_conjointly_pandas_native() -> None:
    tbl = load_dataset(dataset="small_table", tbl_type="pandas")

    validation = (
        Validate(data=tbl)
        .conjointly(
            lambda df: df["d"] > df["a"],
            lambda df: df["a"] > 0,
            lambda df: df["a"] + df["d"] < 12000,
        )
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 13


def test_conjointly_pandas_expr_col() -> None:
    tbl = load_dataset(dataset="small_table", tbl_type="pandas")

    validation = (
        Validate(data=tbl)
        .conjointly(
            lambda df: expr_col("d") > expr_col("a"),
            lambda df: expr_col("a") > 0,
            lambda df: expr_col("a") + expr_col("d") < 12000,
        )
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 13


def test_conjointly_duckdb_native() -> None:
    tbl = load_dataset(dataset="small_table", tbl_type="duckdb")

    validation = (
        Validate(data=tbl)
        .conjointly(
            lambda df: df["d"] > df["a"],
            lambda df: df["a"] > 0,
            lambda df: df["a"] + df["d"] < 12000,
        )
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 13


def test_conjointly_duckdb_expr_col() -> None:
    tbl = load_dataset(dataset="small_table", tbl_type="duckdb")

    validation = (
        Validate(data=tbl)
        .conjointly(
            lambda df: expr_col("d") > expr_col("a"),
            lambda df: expr_col("a") > 0,
            lambda df: expr_col("a") + expr_col("d") < 12000,
        )
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 13


@pytest.mark.parametrize("tbl_type", ["duckdb", "memtable"])
def test_conjointly_ibis_failing_rows(tbl_type) -> None:
    if tbl_type == "memtable":
        tbl = ibis.memtable(load_dataset(dataset="small_table", tbl_type="polars").to_pandas())
    else:
        tbl = load_dataset(dataset="small_table", tbl_type="duckdb")

    # Only 3 of the 13 rows have `a > 3` and `d > 1000`
    for exprs in [
        (lambda df: df["a"] > 3, lambda df: df["d"] > 1000),
        (lambda df: expr_col("a") > 3, lambda df: expr_col("d") > 1000),
    ]:
        validation = Validate(data=tbl).conjointly(*exprs).interrogate()

        assert validation.n_passed(i=1, scalar=True) == 3
        assert validation.n_failed(i=1, scalar=True) == 10


def test_conjointly_error_no_expr() -> None:
    tbl = load_dataset(dataset="small_table", tbl_type="polars")

    with pytest.raises(ValueError):
        Validate(data=tbl).conjointly()


@pytest.mark.parametrize("tbl_name", list(_expr_test_tables(EXPR_TEST_DATA)))
def test_conjointly_null_results_fail(tbl_name) -> None:
    """A comparison on a null (row 2) fails rather than going uncounted."""
    tbl = _expr_test_tables(EXPR_TEST_DATA)[tbl_name]

    validation = (
        Validate(data=tbl)
        .conjointly(lambda df: expr_col("a") > 1, lambda df: expr_col("c") > 2)
        .interrogate()
    )

    assert validation.n(i=1, scalar=True) == 4
    assert validation.n_passed(i=1, scalar=True) == 1
    assert validation.n_failed(i=1, scalar=True) == 3


@pytest.mark.parametrize("tbl_name", list(_expr_test_tables(EXPR_TEST_DATA)))
@pytest.mark.parametrize("n_good", [0, 1])
def test_conjointly_broken_expression_is_eval_error(tbl_name, n_good) -> None:
    """A broken expression is an evaluation error, rather than being dropped (passing every row)."""
    tbl = _expr_test_tables(EXPR_TEST_DATA)[tbl_name]
    exprs = [lambda df: expr_col("a") > 1] * n_good + [lambda df: expr_col("zzz") > 1]

    validation = (
        Validate(data=tbl).conjointly(*exprs).col_vals_gt(columns="a", value=0).interrogate()
    )

    step = validation.validation_info[0]
    assert step.eval_error is True
    assert step.n_passed is None
    assert f"Expression {n_good + 1} passed to conjointly()" in step.notes["eval_error"]["text"]
    assert "zzz" in step.notes["eval_error"]["text"]

    # The other steps are still interrogated
    assert validation.n_passed(i=2, scalar=True) == 4


def test_conjointly_pyarrow_native() -> None:
    tbl = pa.table(EXPR_TEST_DATA)

    validation = (
        Validate(data=tbl)
        .conjointly(
            lambda t: pc.greater(t["a"], 1),
            lambda t: pa.array([True, True, False, True]),
            lambda t: expr_col("c").is_not_null(),
        )
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1
    assert validation.n_failed(i=1, scalar=True) == 3
    assert validation.get_data_extracts(i=1, frame=True)["_row_num_"].to_pylist() == [1, 2, 3]


def test_conjointly_non_boolean_is_eval_error() -> None:
    tbl = pl.DataFrame(EXPR_TEST_DATA)

    validation = Validate(data=tbl).conjointly(lambda df: pl.col("a") * 2).interrogate()

    step = validation.validation_info[0]
    assert step.eval_error is True
    assert "must evaluate to boolean values" in step.notes["eval_error"]["text"]


def test_conjointly_combination_error_is_eval_error() -> None:
    """An error when combining the results (e.g., a Series of the wrong length) is reported."""
    tbl = pl.DataFrame(EXPR_TEST_DATA)

    validation = Validate(data=tbl).conjointly(lambda df: pl.Series([True, False])).interrogate()

    step = validation.validation_info[0]
    assert step.eval_error is True
    assert "conjointly() expressions couldn't be evaluated" in step.notes["eval_error"]["text"]


def test_specially_simple_validation_polars() -> None:
    tbl = load_dataset(dataset="small_table", tbl_type="polars")

    # Create simple function that validates directly on the table
    def validate_sum_positive(data):
        return data.select(pl.col("a") + pl.col("d") > 0)

    validation = Validate(data=tbl).specially(expr=validate_sum_positive, brief=True).interrogate()

    assert validation.n(i=1, scalar=True) == 13
    assert validation.n_passed(i=1, scalar=True) == 13
    assert validation.n_failed(i=1, scalar=True) == 0


def test_specially_simple_validation_pandas() -> None:
    tbl = load_dataset(dataset="small_table", tbl_type="pandas")

    # Create simple function that validates directly on the table
    def validate_sum_positive(data):
        return data.assign(sum_positive=data["a"] + data["d"] > 0)

    validation = Validate(data=tbl).specially(expr=validate_sum_positive, brief=True).interrogate()

    assert validation.n(i=1, scalar=True) == 13
    assert validation.n_passed(i=1, scalar=True) == 13
    assert validation.n_failed(i=1, scalar=True) == 0


def test_specially_simple_validation_duckdb() -> None:
    tbl = load_dataset(dataset="small_table", tbl_type="duckdb")

    # Create simple function that validates directly on the table
    def validate_sum_positive(data):
        return data.mutate(sum_positive=data["a"] + data["d"] > 0)

    validation = Validate(data=tbl).specially(expr=validate_sum_positive, brief=True).interrogate()

    assert validation.n(i=1, scalar=True) == 13
    assert validation.n_passed(i=1, scalar=True) == 13
    assert validation.n_failed(i=1, scalar=True) == 0


def test_specially_null_results_fail() -> None:
    """A row where the returned boolean column is null fails, as in `col_vals_expr()`."""
    data = {"a": [1.0, 2.0, None, 5.0, 2.0]}

    tbls_fns = [
        (pl.DataFrame(data), lambda df: df.select(pl.col("a") > 1)),
        (pl.LazyFrame(data), lambda df: df.select(pl.col("a") > 1)),
        (pl.DataFrame(data), lambda df: nw.from_native(df).select(nw.col("a") > 1).to_native()),
        (
            pd.DataFrame({"a": pd.array(data["a"], dtype="Float64")}),
            lambda df: df.assign(ok=df["a"] > 1),
        ),
        (
            pd.DataFrame({"a": pd.array([1, 2, None, 5, 2], dtype="Int64")}),
            lambda df: df[["a"]] > 1,
        ),
        (
            ibis.duckdb.connect().create_table("tbl", pl.DataFrame(data)),
            lambda t: t.mutate(ok=t.a > 1),
        ),
        (ibis.memtable(pl.DataFrame(data)), lambda t: t.select(ok=t.a > 1)),
        (pa.table(data), lambda t: t.append_column("ok", pc.greater(t["a"], 1))),
        (pa.table(data), lambda t: pa.table({"ok": pc.greater(t["a"], 1)})),
    ]

    for tbl, fn in tbls_fns:
        validation = Validate(data=tbl).specially(expr=fn).interrogate()

        assert validation.n(i=1, scalar=True) == 5
        assert validation.n_passed(i=1, scalar=True) == 3
        assert validation.n_failed(i=1, scalar=True) == 2
        assert validation.f_passed(i=1, scalar=True) == pytest.approx(0.6)
        assert validation.f_failed(i=1, scalar=True) == pytest.approx(0.4)

    # Where the null results are the only ones that aren't `True`, the step isn't a pass
    tbl = pl.DataFrame({"a": [5.0, 6.0, None]})
    validation = (
        Validate(data=tbl)
        .specially(expr=lambda df: df.select(pl.col("a") > 1), thresholds=1)
        .interrogate()
    )

    assert validation.n_failed(i=1, scalar=True) == 1
    assert not validation.all_passed()
    assert validation.warning(i=1, scalar=True)

    # Allowing for the nulls in the function itself lets those rows pass
    validation = (
        Validate(data=tbl)
        .specially(expr=lambda df: df.select((pl.col("a") > 1) | pl.col("a").is_null()))
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 3
    assert validation.all_passed()


@pytest.mark.parametrize(
    "fn", [lambda t: pc.greater(t["a"], 1), lambda t: pa.array([True, False, True])]
)
def test_specially_pyarrow_array_is_not_a_table(fn) -> None:
    tbl = pa.table({"a": [5.0, 0.0, None]})

    with pytest.raises(TypeError, match="not a DataFrame or a list of booleans"):
        Validate(data=tbl).specially(expr=fn).interrogate()


def test_specially_advanced_validation() -> None:
    tbl = pl.DataFrame({"a": [5, 7, 1, 3, 9, 4], "b": [6, 3, 0, 5, 8, 2]})

    # Create a parameterized validation function using closures
    def make_column_ratio_validator(col1, col2, min_ratio):
        def validate_column_ratio(data):
            return data.select((pl.col(col1) / pl.col(col2)) > min_ratio)

        return validate_column_ratio

    validation = (
        Validate(data=tbl)
        .specially(expr=make_column_ratio_validator(col1="a", col2="b", min_ratio=0.5))
        .interrogate()
    )

    assert validation.n(i=1, scalar=True) == 6
    assert validation.n_passed(i=1, scalar=True) == 6
    assert validation.n_failed(i=1, scalar=True) == 0


def test_specially_function_with_no_data_argument() -> None:
    tbl = pl.DataFrame({"a": [5, 7, 1, 3, 9, 4], "b": [6, 3, 0, 5, 8, 2]})

    def return_list_bools() -> list[bool]:
        return [True, True]

    validation = Validate(data=tbl).specially(expr=return_list_bools).interrogate()

    assert validation.n(i=1, scalar=True) == 2
    assert validation.n_passed(i=1, scalar=True) == 2
    assert validation.n_failed(i=1, scalar=True) == 0


def test_specially_function_with_multiple_data_args_fails() -> None:
    tbl = pl.DataFrame({"a": [5, 7, 1, 3, 9, 4], "b": [6, 3, 0, 5, 8, 2]})

    def return_list_bools(a, b) -> list[bool]:
        return [True, True]

    with pytest.raises(ValueError):
        Validate(data=tbl).specially(expr=return_list_bools).interrogate()


def test_specially_function_with_list_non_boolean_fails() -> None:
    tbl = pl.DataFrame({"a": [5, 7, 1, 3, 9, 4], "b": [6, 3, 0, 5, 8, 2]})

    def return_list_non_bools() -> list[str]:
        return ["not a bool", "not a bool"]

    with pytest.raises(TypeError):
        Validate(data=tbl).specially(expr=return_list_non_bools).interrogate()


def test_specially_return_single_bool() -> None:
    tbl = pl.DataFrame({"a": [5, 7, 1, 3, 9, 4], "b": [6, 3, 0, 5, 8, 2]})

    def validate_table_properties(data):
        # Check if table has at least one row with column 'a' > 10
        has_large_values = data.filter(pl.col("a") > 10).height > 0

        # Check if mean of column 'b' is positive
        has_positive_mean = data.select(pl.mean("b")).item() > 0

        # Return a single boolean for the entire table
        return has_large_values and has_positive_mean

    validation = Validate(data=tbl).specially(expr=validate_table_properties).interrogate()

    assert validation.n(i=1, scalar=True) == 1
    assert validation.n_passed(i=1, scalar=True) == 0
    assert validation.n_failed(i=1, scalar=True) == 1


def test_col_schema_match() -> None:
    tbl = pl.DataFrame(
        {
            "a": ["apple", "banana", "cherry", "date"],
            "b": [1, 6, 3, 5],
            "c": [1.1, 2.2, 3.3, 4.4],
        }
    )

    # Completely correct schema supplied to `columns=`
    schema = Schema(columns=[("a", "String"), ("b", "Int64"), ("c", "Float64")])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Completely correct schema supplied to `columns=` (using dictionary)
    schema = Schema(columns={"a": "String", "b": "Int64", "c": "Float64"})

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Completely correct schema (using kwargs)
    schema = Schema(columns={"a": "String", "b": "Int64", "c": "Float64"})

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Schema produced using the tbl object (supplied to `tbl=`)
    schema = Schema(tbl=tbl)

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Having an incorrect dtype in supplied schema
    schema = Schema(columns=[("a", "wrong"), ("b", "Int64"), ("c", "Float64")])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Schema expressed in a different order (yet complete)
    schema = Schema(columns=[("b", "Int64"), ("c", "Float64"), ("a", "String")])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Schema expressed in a different order (yet complete): wrong column name
    schema = Schema(columns=[("b", "Int64"), ("c", "Float64"), ("wrong", "String")])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Schema has duplicate column/dtype
    schema = Schema(columns=[("a", "String"), ("a", "String"), ("b", "Int64"), ("c", "Float64")])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Schema has duplicate column/dtype: wrong column name
    schema = Schema(
        columns=[("a", "String"), ("a", "String"), ("wrong", "Int64"), ("c", "Float64")]
    )

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Supplied schema is a subset of the actual schema (in the correct order)
    schema = Schema(columns=[("b", "Int64"), ("c", "Float64")])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Supplied schema is a subset of the actual schema (in the correct order): wrong column name
    schema = Schema(columns=[("wrong", "Int64"), ("c", "Float64")])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Supplied schema is a subset of the actual schema but in a different order
    schema = Schema(columns=[("c", "Float64"), ("b", "Int64")])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Supplied schema is a subset of the actual schema but in a different order: wrong column name
    schema = Schema(columns=[("wrong", "Float64"), ("b", "Int64")])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Completely correct schema supplied to `columns=` except for the case mismatch in colnames
    schema = Schema(columns=[("a", "String"), ("B", "Int64"), ("C", "Float64")])

    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, case_sensitive_colnames=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema, complete=True, in_order=False, case_sensitive_colnames=False
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema, complete=False, in_order=True, case_sensitive_colnames=False
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema, complete=False, in_order=False, case_sensitive_colnames=False
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Completely correct schema supplied to `columns=` except for the case mismatch in dtypes
    schema = Schema(columns=[("a", "string"), ("b", "INT64"), ("c", "FloaT64")])

    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, case_sensitive_dtypes=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, complete=True, in_order=False, case_sensitive_dtypes=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, complete=False, in_order=True, case_sensitive_dtypes=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema, complete=False, in_order=False, case_sensitive_dtypes=False
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Completely correct schema supplied to `columns=` except for the case mismatch in
    # colnames and dtypes
    schema = Schema(columns=[("A", "string"), ("b", "INT64"), ("C", "FloaT64")])

    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, case_sensitive_colnames=False, case_sensitive_dtypes=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema,
            complete=True,
            in_order=False,
            case_sensitive_colnames=False,
            case_sensitive_dtypes=False,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema,
            complete=False,
            in_order=True,
            case_sensitive_colnames=False,
            case_sensitive_dtypes=False,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema,
            complete=False,
            in_order=False,
            case_sensitive_colnames=False,
            case_sensitive_dtypes=False,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Matching dtypes with substrings in the supplied schema (`full_match_dtypes=False` case)
    schema = Schema(columns=[("a", "Str"), ("b", "Int"), ("c", "Float64")])

    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, full_match_dtypes=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, complete=True, in_order=False, full_match_dtypes=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, complete=False, in_order=True, full_match_dtypes=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, complete=False, in_order=False, full_match_dtypes=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Matching dtypes with substrings in the supplied schema (`full_match_dtypes=True` case)
    schema = Schema(columns=[("a", "Str"), ("b", "Int"), ("c", "Float64")])

    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, full_match_dtypes=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, complete=True, in_order=False, full_match_dtypes=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, complete=False, in_order=True, full_match_dtypes=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, complete=False, in_order=False, full_match_dtypes=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Matching dtypes with substrings in the supplied schema and using case-insensitive matching
    schema = Schema(columns=[("a", "str"), ("b", "Int"), ("c", "float64")])

    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, case_sensitive_dtypes=False, full_match_dtypes=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema,
            complete=True,
            in_order=False,
            case_sensitive_dtypes=False,
            full_match_dtypes=False,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema,
            complete=False,
            in_order=True,
            case_sensitive_dtypes=False,
            full_match_dtypes=False,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema,
            complete=False,
            in_order=False,
            case_sensitive_dtypes=False,
            full_match_dtypes=False,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Matching dtypes with substrings in the supplied schema and using case-insensitive matching
    # (`case_sensitive_dtypes=True` case)
    schema = Schema(columns=[("a", "str"), ("b", "Int"), ("c", "float64")])

    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, case_sensitive_dtypes=True, full_match_dtypes=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema,
            complete=True,
            in_order=False,
            case_sensitive_dtypes=True,
            full_match_dtypes=False,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema,
            complete=False,
            in_order=True,
            case_sensitive_dtypes=True,
            full_match_dtypes=False,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema,
            complete=False,
            in_order=False,
            case_sensitive_dtypes=True,
            full_match_dtypes=False,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_row_count_match(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    assert Validate(tbl).row_count_match(count=4).interrogate().n_passed(i=1, scalar=True) == 1

    assert (
        Validate(tbl)
        .row_count_match(count=3, inverse=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    assert Validate(tbl).row_count_match(count=tbl).interrogate().n_passed(i=1, scalar=True) == 1


@pytest.mark.parametrize(
    ("val", "e", "exc"),
    [
        ((-1, 5), ValueError, "Tolerance must be non-negative"),
        ([100, 5], TypeError, "Tolerance must be a number or a tuple of numbers"),
        ((5, -1), ValueError, "Tolerance must be non-negative"),
        ((None, 0.05), TypeError, "Tolerance must be a number or a tuple of numbers"),
        (("fooval", 100), TypeError, "Tolerance must be a number or a tuple of numbers"),
        (-1, ValueError, "Tolerance must be non-negative"),
    ],
)
def test_invalid_row_count_tol(val: Any, e: Exception, exc: str) -> None:
    data = pl.DataFrame({"foocol": [1, 2, 3]})

    with pytest.raises(expected_exception=e, match=exc):
        Validate(data=data).row_count_match(count=3, tol=val)


def test_row_count_example_tol() -> None:
    small_table = load_dataset("small_table")

    smaller_small_table = small_table.sample(n=12)  # within the lower bound

    (
        Validate(data=smaller_small_table)
        .row_count_match(count=13, tol=(2, 0))  # minus 2 but plus 0, ie. 11-13
        .interrogate()
        .assert_passing()
    )

    (
        Validate(data=smaller_small_table)
        .row_count_match(count=13, tol=0.5)  # .50% tolerance of 13
        .interrogate()
        .assert_passing()
    )

    even_smaller_table = small_table.sample(n=2)

    with pytest.raises(AssertionError):
        (
            Validate(data=even_smaller_table)
            .row_count_match(count=13, tol=5)  # plus or minus 5; this test will fail
            .interrogate()
            .assert_passing()
        )


@pytest.mark.parametrize(
    ("nrows", "target_count", "tol", "should_pass"),
    [
        (98, 100, 0.05, True),
        (98, 100, 5, True),
        (104, 100, (5, 5), True),
        (0, 100, 0.05, False),
        (0, 100, 5, False),
        (0, 100, (5, 5), False),
        (98, 100, 0.95, True),
    ],
)
def test_row_count_tol(
    nrows: int, target_count: int, tol: float | tuple[int, int], should_pass: bool
) -> None:
    data = pl.DataFrame({"foocol": [random.random()] * nrows})

    catcher = (
        contextlib.nullcontext
        if should_pass
        else partial(pytest.raises, AssertionError, match="The following assertions failed")
    )

    with catcher():
        Validate(data=data).row_count_match(
            count=target_count, tol=tol
        ).interrogate().assert_passing()


@pytest.mark.parametrize("method", ["row_count_match", "col_count_match"])
def test_count_match_with_pyarrow_table(method) -> None:
    tbl = pa.table({"a": [1, 2, 3], "b": [4, 5, 6]})
    other = pa.table({"a": [1, 2, 3, 4]})

    for count_tbl, is_equal in [(tbl, True), (other, False)]:
        validation = getattr(Validate(tbl), method)(count=count_tbl)
        validation = getattr(validation, method)(count=count_tbl, inverse=True).interrogate()

        assert validation.n_passed(i=1, scalar=True) == int(is_equal)
        assert validation.n_passed(i=2, scalar=True) == int(not is_equal)


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_col_count_match(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    assert Validate(tbl).col_count_match(count=3).interrogate().n_passed(i=1, scalar=True) == 1

    assert (
        Validate(tbl)
        .col_count_match(count=8, inverse=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    assert Validate(tbl).col_count_match(count=tbl).interrogate().n_passed(i=1, scalar=True) == 1


def test_col_schema_match_list_of_dtypes() -> None:
    tbl = pl.DataFrame(
        {
            "a": ["apple", "banana", "cherry", "date"],
            "b": [1, 6, 3, 5],
            "c": [1.1, 2.2, 3.3, 4.4],
        }
    )

    # Completely correct schema supplied, using 1-element lists for dtypes
    schema = Schema(columns=[("a", ["String"]), ("b", ["Int64"]), ("c", ["Float64"])])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Completely correct schema supplied, using 1-element lists for dtypes (using dict for schema)
    schema = Schema(columns={"a": ["String"], "b": ["Int64"], "c": ["Float64"]})

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Completely correct schema supplied, using 1-element lists for dtypes (using kwargs for schema)
    schema = Schema(a=["String"], b=["Int64"], c=["Float64"])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Having one of two dtypes being correct in 2-element lists for dtypes
    schema = Schema(
        columns=[("a", ["str", "String"]), ("b", ["Int64", "Int"]), ("c", ["Float64", "float"])]
    )

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Having one of two dtypes being correct in 2-element lists for dtypes (using dict for schema)
    schema = Schema(
        columns={"a": ["str", "String"], "b": ["Int64", "Int"], "c": ["Float64", "float"]}
    )

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Having one of two dtypes being correct in 2-element lists for dtypes (using kwargs for schema)
    schema = Schema(a=["str", "String"], b=["Int64", "Int"], c=["Float64", "float"])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Having mix of scalars and lists for dtypes
    schema = Schema(columns=[("a", "String"), ("b", ["Int64"]), ("c", ["float", "Float64"])])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Having duplicate items in dtype lists is allowed
    schema = Schema(
        columns=[
            ("a", ["str", "String", "str"]),
            ("b", ["Int64", "Int64"]),
            ("c", ["Float64", "Float64", "float"]),
        ]
    )

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Having all incorrect dtypes in a list of dtypes
    schema = Schema(
        columns=[
            ("a", ["wrong", "incorrect"]),
            ("b", ["Int64", "int"]),
            ("c", ["float", "Float64"]),
        ]
    )

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Schema expressed in a different order (yet complete)
    schema = Schema(columns=[("b", ["Int64", "int"]), ("c", ["float", "Float64"]), ("a", "String")])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Schema expressed in a different order (yet complete): wrong column name
    schema = Schema(
        columns=[("b", ["int", "Int64"]), ("c", ["float", "Float64"]), ("wrong", ["String", "str"])]
    )

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Schema has duplicate column/dtype
    schema = Schema(
        columns=[
            ("a", ["String", "str"]),
            ("a", ["str", "String"]),
            ("b", ["Int64", "int"]),
            ("c", ["Float64", "float"]),
        ]
    )

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Schema has duplicate column/dtype: wrong dtypes in one case
    schema = Schema(
        columns=[
            ("a", ["String", "str"]),
            ("a", ["wrong", "Wrong"]),
            ("b", ["Int64", "int"]),
            ("c", ["Float64", "float"]),
        ]
    )
    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Schema has duplicate column/dtype: wrong dtypes in both cases
    schema = Schema(
        columns=[
            ("a", ["wrong", "Wrong"]),
            ("a", ["wrong", "Wrong"]),
            ("b", ["Int64", "int"]),
            ("c", ["Float64", "float"]),
        ]
    )

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Schema has duplicate column/dtype: wrong column name
    schema = Schema(
        columns=[
            ("a", ["String", "str"]),
            ("a", ["str", "String"]),
            ("wrong", ["Int64", "int"]),
            ("c", ["Float64", "float"]),
        ]
    )

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Supplied schema is a subset of the actual schema (in the correct order)
    schema = Schema(columns=[("b", ["Int64", "int"]), ("c", ["float", "Float64"])])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Supplied schema is a subset of the actual schema (in the correct order): wrong column name
    schema = Schema(columns=[("wrong", ["Int64", "int"]), ("c", ["Float64", "float"])])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Supplied schema is a subset of the actual schema but in a different order
    schema = Schema(columns=[("c", ["float", "Float64"]), ("b", ["Int64", "int"])])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Supplied schema is a subset of the actual schema but in a different order: wrong column name
    schema = Schema(columns=[("wrong", ["float", "Float64"]), ("b", ["Int64", "int"])])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Completely correct schema supplied to `columns=` except for the case mismatch in colnames
    schema = Schema(
        columns=[("a", ["String", "str"]), ("B", ["int", "Int64"]), ("C", ["float", "Float64"])]
    )

    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, case_sensitive_colnames=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema, complete=True, in_order=False, case_sensitive_colnames=False
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema, complete=False, in_order=True, case_sensitive_colnames=False
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema, complete=False, in_order=False, case_sensitive_colnames=False
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Completely correct schema supplied to `columns=` except for the case mismatch in dtypes
    schema = Schema(
        columns=[("a", ["string", "STR"]), ("b", ["INT64", "INT"]), ("c", ["FloaT64", "float"])]
    )

    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, case_sensitive_dtypes=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, complete=True, in_order=False, case_sensitive_dtypes=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, complete=False, in_order=True, case_sensitive_dtypes=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema, complete=False, in_order=False, case_sensitive_dtypes=False
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Completely correct schema supplied to `columns=` except for the case mismatch in
    # colnames and dtypes
    schema = Schema(
        columns=[("A", ["string", "STR"]), ("b", ["INT64", "int"]), ("C", ["FloaT64", "float"])]
    )

    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, case_sensitive_colnames=False, case_sensitive_dtypes=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema,
            complete=True,
            in_order=False,
            case_sensitive_colnames=False,
            case_sensitive_dtypes=False,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema,
            complete=False,
            in_order=True,
            case_sensitive_colnames=False,
            case_sensitive_dtypes=False,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema,
            complete=False,
            in_order=False,
            case_sensitive_colnames=False,
            case_sensitive_dtypes=False,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Matching dtypes with substrings in the supplied schema (`full_match_dtypes=False` case)
    schema = Schema(
        columns=[("a", ["Str", "num"]), ("b", ["Int", "string"]), ("c", ["Float64", "real"])]
    )

    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, full_match_dtypes=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, complete=True, in_order=False, full_match_dtypes=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, complete=False, in_order=True, full_match_dtypes=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, complete=False, in_order=False, full_match_dtypes=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Matching dtypes with substrings in the supplied schema (`full_match_dtypes=True` case)
    schema = Schema(
        columns=[("a", ["Str", "St"]), ("b", ["Int", "In"]), ("c", ["Float64", "Floa"])]
    )

    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, full_match_dtypes=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, complete=True, in_order=False, full_match_dtypes=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, complete=False, in_order=True, full_match_dtypes=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, complete=False, in_order=False, full_match_dtypes=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Matching dtypes with substrings in the supplied schema and using case-insensitive matching
    schema = Schema(
        columns=[("a", ["str", "s"]), ("b", ["Int", "num"]), ("c", ["float64", "float80"])]
    )

    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, case_sensitive_dtypes=False, full_match_dtypes=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema,
            complete=True,
            in_order=False,
            case_sensitive_dtypes=False,
            full_match_dtypes=False,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema,
            complete=False,
            in_order=True,
            case_sensitive_dtypes=False,
            full_match_dtypes=False,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema,
            complete=False,
            in_order=False,
            case_sensitive_dtypes=False,
            full_match_dtypes=False,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Matching dtypes with substrings in the supplied schema and using case-insensitive matching
    # (`case_sensitive_dtypes=True` case)
    schema = Schema(
        columns=[("a", ["str", "str2"]), ("b", ["Int", "Inte"]), ("c", "float64", "float")]
    )

    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, case_sensitive_dtypes=True, full_match_dtypes=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema,
            complete=True,
            in_order=False,
            case_sensitive_dtypes=True,
            full_match_dtypes=False,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema,
            complete=False,
            in_order=True,
            case_sensitive_dtypes=True,
            full_match_dtypes=False,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema,
            complete=False,
            in_order=False,
            case_sensitive_dtypes=True,
            full_match_dtypes=False,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )


def test_col_schema_match_columns_only() -> None:
    tbl = pl.DataFrame(
        {
            "a": ["apple", "banana", "cherry", "date"],
            "b": [1, 6, 3, 5],
            "c": [1.1, 2.2, 3.3, 4.4],
        }
    )

    # Completely correct schema supplied to `columns=` as a list of strings
    schema = Schema(columns=["a", "b", "c"])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Completely correct schema supplied to `columns=` as a list of 1-element tuples
    schema = Schema(columns=[("a",), ("b",), ("c",)])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Schema columns expressed in a different order (yet complete)
    schema = Schema(columns=["b", "c", "a"])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Schema columns expressed in a different order (yet complete): wrong column name
    schema = Schema(columns=["b", "c", "wrong"])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Schema of columns has a duplicate column
    schema = Schema(columns=["a", "a", "b", "c"])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Schema columns has duplicate column and a wrong column name
    schema = Schema(columns=["a", "a", "wrong", "c"])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Supplied columns are a subset of the actual columns (but in the correct order)
    schema = Schema(columns=["b", "c"])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Supplied columns are a subset of the actual column (in correct order): has wrong column name
    schema = Schema(columns=["wrong", "c"])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Supplied columns are a subset of the actual schema but in a different order
    schema = Schema(columns=["c", "b"])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Supplied columns are a subset of actual columns but in a different order: wrong column name
    schema = Schema(columns=["wrong", "b"])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=True, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, in_order=False, complete=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    # Completely correct column names except for case mismatches
    schema = Schema(columns=["a", "B", "C"])

    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, case_sensitive_colnames=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema, complete=True, in_order=False, case_sensitive_colnames=False
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema, complete=False, in_order=True, case_sensitive_colnames=False
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(
            schema=schema, complete=False, in_order=False, case_sensitive_colnames=False
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Single (but correct) column supplied to `columns=` as a string
    schema = Schema(columns="a")

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, complete=True, in_order=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, complete=False, in_order=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, complete=False, in_order=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    # Single (but correct) column supplied to `columns=` as a tuple within a list
    schema = Schema(columns=[("a",)])

    assert (
        Validate(data=tbl).col_schema_match(schema=schema).interrogate().n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, complete=True, in_order=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, complete=False, in_order=True)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )
    assert (
        Validate(data=tbl)
        .col_schema_match(schema=schema, complete=False, in_order=False)
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )


def test_comprehensive_validation_with_polars_lazyframe() -> None:
    # Create a lazyframe from the small_table dataset
    small_table_lazy = load_dataset(dataset="small_table", tbl_type="polars").lazy()

    validation = (
        Validate(
            data=small_table_lazy,
            tbl_name="small_table",
            label="Validation example with Polars LazyFrame",
            thresholds=Thresholds(warning=0.10, error=0.25, critical=0.35),
        )
        .col_vals_gt(columns="d", value=100)
        .col_vals_lt(columns="c", value=5)
        .col_vals_eq(columns="a", value=3)
        .col_vals_ne(columns="c", value=10, na_pass=True)
        .col_vals_le(columns="a", value=7)
        .col_vals_ge(columns="d", value=500, na_pass=True)
        .col_vals_between(columns="c", left=0, right=10, na_pass=True)
        .col_vals_outside(columns="a", left=8, right=9, inclusive=(False, True))
        .col_vals_eq(columns="a", value=10, active=False)
        .col_vals_ge(columns="a", value=20, pre=lambda dfn: dfn.with_columns(nw.col("a") * 20))
        .col_vals_gt(
            columns="new", value=20, pre=lambda dfn: dfn.with_columns(new=nw.col("a") * 15)
        )
        .col_vals_in_set(columns="f", set=["low", "mid", "high"])
        .col_vals_not_in_set(columns="f", set=["l", "h", "m"])
        .col_vals_null(columns="c")
        .col_vals_not_null(columns="date_time")
        .col_vals_regex(columns="b", pattern=r"[0-9]-[a-z]{3}-[0-9]{3}")
        .col_exists(columns="z")
        .col_schema_match(schema=Schema(columns=[("a", "Int64")]), complete=False, in_order=False)
        .row_count_match(count=13)
        .row_count_match(count=2, inverse=True)
        .col_count_match(count=8)
        .col_count_match(count=2, inverse=True)
        .rows_distinct()
        .rows_distinct(columns_subset=["a", "b", "c"])
        .rows_complete()
        .rows_complete(columns_subset=["a", "b", "c"])
        .col_vals_expr(expr=pl.col("d") > pl.col("a"))
        .conjointly(
            lambda df: pl.col("d") > pl.col("a"),
            lambda df: pl.col("a") > 0,
            lambda df: pl.col("a") + pl.col("d") < 12000,
        )
        .specially(expr=lambda: [True, True])
        .interrogate()
    )

    # Assert that the validation completed successfully
    assert validation is not None

    # Assert that some validation steps were performed
    assert len(validation.validation_info) > 0


def test_comprehensive_validation_with_narwhals_dataframe() -> None:
    # Create a Narwhals DF from the small_table dataset
    small_table_nw = nw.from_native(load_dataset(dataset="small_table", tbl_type="polars"))

    validation = (
        Validate(
            data=small_table_nw,
            tbl_name="small_table",
            label="Validation example with Narwhals DataFrame (from Polars DF)",
            thresholds=Thresholds(warning=0.10, error=0.25, critical=0.35),
        )
        .col_vals_gt(columns="d", value=100)
        .col_vals_lt(columns="c", value=5)
        .col_vals_eq(columns="a", value=3)
        .col_vals_ne(columns="c", value=10, na_pass=True)
        .col_vals_le(columns="a", value=7)
        .col_vals_ge(columns="d", value=500, na_pass=True)
        .col_vals_between(columns="c", left=0, right=10, na_pass=True)
        .col_vals_outside(columns="a", left=8, right=9, inclusive=(False, True))
        .col_vals_eq(columns="a", value=10, active=False)
        .col_vals_ge(columns="a", value=20, pre=lambda dfn: dfn.with_columns(nw.col("a") * 20))
        .col_vals_gt(
            columns="new", value=20, pre=lambda dfn: dfn.with_columns(new=nw.col("a") * 15)
        )
        .col_vals_in_set(columns="f", set=["low", "mid", "high"])
        .col_vals_not_in_set(columns="f", set=["l", "h", "m"])
        .col_vals_null(columns="c")
        .col_vals_not_null(columns="date_time")
        .col_vals_regex(columns="b", pattern=r"[0-9]-[a-z]{3}-[0-9]{3}")
        .col_exists(columns="z")
        .col_schema_match(schema=Schema(columns=[("a", "Int64")]), complete=False, in_order=False)
        .row_count_match(count=13)
        .row_count_match(count=2, inverse=True)
        .col_count_match(count=8)
        .col_count_match(count=2, inverse=True)
        .rows_distinct()
        .rows_distinct(columns_subset=["a", "b", "c"])
        .rows_complete()
        .rows_complete(columns_subset=["a", "b", "c"])
        .col_vals_expr(expr=nw.col("d") > nw.col("a"))
        .specially(expr=lambda: [True, True])
        .interrogate()
    )

    # Assert that the validation completed successfully
    assert validation is not None

    # Assert that some validation steps were performed
    assert len(validation.validation_info) > 0


@pytest.mark.parametrize("tbl_fixture", TBL_TRUE_DATES_TIMES_LIST)
def test_date_validation_across_cols(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    assert (
        Validate(data=tbl)
        .col_vals_gt(
            columns="date_2",
            value=col("date_1"),
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_ge(
            columns="date_2",
            value=col("date_1"),
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_eq(
            columns="date_2",
            value=col("date_1"),
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    assert (
        Validate(data=tbl)
        .col_vals_ne(
            columns="date_2",
            value=col("date_1"),
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_lt(
            columns="date_1",
            value=col("date_2"),
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_le(
            columns="date_1",
            value=col("date_2"),
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )


@pytest.mark.parametrize(
    "date_values",
    [
        # Test with datetime.date objects
        {
            "left": datetime.date(2021, 1, 1),
            "right": datetime.date(2021, 3, 1),
            "format": "date_obj",
        },
        # Test with string dates
        {"left": "2021-01-01", "right": "2021-03-01", "format": "string"},
    ],
    ids=["date_objects", "string_dates"],
)
@pytest.mark.parametrize("tbl_fixture", TBL_TRUE_DATES_TIMES_LIST)
def test_date_validation_fixed_date(request, tbl_fixture, date_values) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    date_left = date_values["left"]
    date_right = date_values["right"]

    assert (
        Validate(data=tbl)
        .col_vals_gt(
            columns="date_1",
            value=date_left,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    assert (
        Validate(data=tbl)
        .col_vals_ge(
            columns="date_1",
            value=date_left,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_eq(
            columns="date_1",
            value=date_left,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    assert (
        Validate(data=tbl)
        .col_vals_ne(
            columns="date_1",
            value=date_left,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    assert (
        Validate(data=tbl)
        .col_vals_lt(
            columns="date_1",
            value=date_left,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    assert (
        Validate(data=tbl)
        .col_vals_le(
            columns="date_1",
            value=date_left,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    assert (
        Validate(data=tbl)
        .col_vals_between(
            columns="date_1",
            left=date_left,
            right=date_right,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_between(
            columns="date_1",
            left=date_left,
            right=date_right,
            inclusive=(False, False),
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    assert (
        Validate(data=tbl)
        .col_vals_outside(
            columns="date_1",
            left=date_left,
            right=date_right,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    assert (
        Validate(data=tbl)
        .col_vals_outside(
            columns="date_1",
            left=date_left,
            right=date_right,
            inclusive=(False, False),
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )


@pytest.mark.parametrize(
    "datetime_values",
    [
        # Test with datetime.datetime objects
        {
            "left": datetime.datetime(2021, 1, 1, 0, 0, 0),
            "right": datetime.datetime(2021, 3, 1, 0, 0, 0),
            "format": "datetime_obj",
        },
        # Test with string datetimes
        {"left": "2021-01-01 00:00:00", "right": "2021-03-01 00:00:00", "format": "string"},
    ],
    ids=["datetime_objects", "string_datetimes"],
)
@pytest.mark.parametrize("tbl_fixture", TBL_TRUE_DATES_TIMES_LIST)
def test_date_validation_fixed_datetime(request, tbl_fixture, datetime_values) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    datetime_left = datetime_values["left"]
    datetime_right = datetime_values["right"]

    assert (
        Validate(data=tbl)
        .col_vals_gt(
            columns="dttm_1",
            value=datetime_left,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_ge(
            columns="dttm_1",
            value=datetime_left,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_eq(
            columns="dttm_1",
            value=datetime_left,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    assert (
        Validate(data=tbl)
        .col_vals_ne(
            columns="dttm_1",
            value=datetime_left,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_lt(
            columns="dttm_1",
            value=datetime_right,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_le(
            columns="dttm_1",
            value=datetime_right,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_between(
            columns="dttm_1",
            left=datetime_left,
            right=datetime_right,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_outside(
            columns="dttm_1",
            left=datetime_left,
            right=datetime_right,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )


@pytest.mark.parametrize("tbl_fixture", TBL_TRUE_DATES_TIMES_LIST)
def test_date_validation_fixed_date_ddtm_col(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    date_left = datetime.date(2021, 1, 1)
    date_right = datetime.date(2021, 3, 1)

    assert (
        Validate(data=tbl)
        .col_vals_gt(
            columns="dttm_1",
            value=date_left,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_ge(
            columns="dttm_1",
            value=date_left,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_eq(
            columns="dttm_1",
            value=date_left,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    assert (
        Validate(data=tbl)
        .col_vals_ne(
            columns="dttm_1",
            value=date_left,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_lt(
            columns="dttm_1",
            value=date_left,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    assert (
        Validate(data=tbl)
        .col_vals_lt(
            columns="dttm_1",
            value=date_right,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_le(
            columns="dttm_1",
            value=date_left,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    assert (
        Validate(data=tbl)
        .col_vals_le(
            columns="dttm_1",
            value=date_right,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_between(
            columns="dttm_1",
            left=date_left,
            right=date_right,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_between(
            columns="dttm_1",
            left=date_left,
            right=date_right,
            inclusive=(False, False),
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_outside(
            columns="dttm_1",
            left=date_left,
            right=date_right,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    assert (
        Validate(data=tbl)
        .col_vals_outside(
            columns="dttm_1",
            left=date_left,
            right=date_right,
            inclusive=(False, False),
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )


# Times in New York: 22:00 on 2024-02-29 there is before midnight on 2024-03-01 there
_NEW_YORK = ZoneInfo("America/New_York")
_NEW_YORK_TIMES = [
    datetime.datetime(2024, 1, 15, 9, 0, tzinfo=_NEW_YORK),
    datetime.datetime(2024, 2, 29, 22, 0, tzinfo=_NEW_YORK),
    datetime.datetime(2024, 3, 1, 0, 0, tzinfo=_NEW_YORK),
    datetime.datetime(2024, 6, 10, 12, 30, tzinfo=_NEW_YORK),
]


def _datetime_table(backend: str, times: list) -> Any:
    if backend == "polars":
        return pl.DataFrame({"ts": times})
    if backend == "lazy":
        return pl.DataFrame({"ts": times}).lazy()
    if backend == "pandas":
        return pd.DataFrame({"ts": pd.Series(times)})
    return pa.table({"ts": pd.Series(times)})


_FIVE_THIRTY = datetime.timezone(datetime.timedelta(hours=5, minutes=30))


@pytest.mark.parametrize("backend", ["polars", "lazy", "pandas", "pyarrow"])
@pytest.mark.parametrize(
    "value",
    [
        "2024-03-01",
        datetime.date(2024, 3, 1),
        "2024-03-01 00:00:00",
        datetime.datetime(2024, 3, 1),
        datetime.datetime(2024, 3, 1, tzinfo=_NEW_YORK),
        datetime.datetime(2024, 3, 1, 5, tzinfo=datetime.timezone.utc),
    ],
)
def test_dates_and_datetimes_compared_with_a_column_with_a_time_zone(backend, value) -> None:
    # A value without a time zone (a date is midnight) is taken to be in the column's time zone,
    # and a value with one is the same time in New York
    validation = (
        Validate(data=_datetime_table(backend, _NEW_YORK_TIMES))
        .col_vals_ge(columns="ts", value=value)
        .col_vals_lt(columns="ts", value=value)
        .col_vals_eq(columns="ts", value=value)
        .col_vals_between(columns="ts", left=value, right=datetime.date(2024, 12, 31))
        .col_vals_outside(columns="ts", left=value, right=datetime.date(2024, 12, 31))
        .interrogate()
    )

    assert [info.eval_error for info in validation.validation_info] == [None] * 5
    assert [validation.n_passed(i=i, scalar=True) for i in range(1, 6)] == [2, 2, 1, 2, 2]


@pytest.mark.parametrize(
    "tbl",
    [
        pl.DataFrame({"ts": [datetime.datetime(2024, 3, 1, 0, 30)]}).with_columns(
            pl.col("ts").dt.replace_time_zone("UTC")
        ),
        pl.DataFrame({"ts": [datetime.datetime(2024, 3, 1, 0, 30)]}).with_columns(
            pl.col("ts").dt.replace_time_zone("Etc/GMT+5")
        ),
        pa.table(
            {
                "ts": pa.array(
                    [datetime.datetime(2024, 3, 1, 0, 30, tzinfo=_FIVE_THIRTY)],
                    pa.timestamp("us", "+05:30"),
                )
            }
        ),
        *(
            pd.DataFrame(
                {"ts": pd.Series([datetime.datetime(2024, 3, 1, 0, 30)]).dt.tz_localize(tz)}
            )
            for tz in [
                _FIVE_THIRTY,
                datetime.timezone(-datetime.timedelta(hours=3)),
                pytz.timezone("America/New_York"),
                "dateutil/Europe/Paris",
            ]
        ),
    ],
    ids=["polars-utc", "polars-etc", "pyarrow-offset", "pd-offset", "pd-neg", "pd-pytz", "pd-du"],
)
def test_dates_compared_with_columns_in_any_time_zone(tbl) -> None:
    # Half past midnight on 2024-03-01, in the column's time zone
    validation = (
        Validate(data=tbl)
        .col_vals_ge(columns="ts", value=datetime.date(2024, 3, 1))
        .col_vals_lt(columns="ts", value="2024-03-01 01:00:00")
        .col_vals_gt(columns="ts", value="2024-03-01 00:31:00")
        .interrogate()
    )

    assert [validation.n_passed(i=i, scalar=True) for i in range(1, 4)] == [1, 1, 0]


@pytest.mark.parametrize("backend", ["polars", "lazy", "pandas", "pyarrow"])
def test_value_with_a_time_zone_on_a_column_without_one_is_an_eval_error(backend) -> None:
    naive_times = [time.replace(tzinfo=None) for time in _NEW_YORK_TIMES]
    validation = (
        Validate(data=_datetime_table(backend, naive_times))
        .col_vals_ge(columns="ts", value=datetime.datetime(2024, 3, 1, tzinfo=_NEW_YORK))
        .col_vals_ge(columns="ts", value=datetime.date(2024, 3, 1))
        .interrogate()
    )

    step = validation.validation_info[0]
    assert step.eval_error is True
    assert "has no time zone, so it can't be compared with" in step.notes["eval_error"]["text"]
    # (the later steps are still run)
    assert validation.n_passed(i=2, scalar=True) == 2


@pytest.mark.parametrize("backend", ["polars", "lazy", "pandas", "pyarrow"])
def test_columns_with_and_without_a_time_zone_are_an_eval_error(backend) -> None:
    naive_times = [time.replace(tzinfo=None) for time in _NEW_YORK_TIMES]
    tbl = pl.DataFrame({"naive": naive_times}).with_columns(
        ts=pl.col("naive").dt.replace_time_zone("UTC")
    )
    ref = tbl.select("naive")
    if backend == "lazy":
        tbl = tbl.lazy()
    elif backend != "polars":
        tbl, ref = (
            getattr(t, f"to_{'arrow' if backend == 'pyarrow' else backend}")() for t in (tbl, ref)
        )

    validation = (
        Validate(data=tbl)
        .col_vals_ne(columns="ts", value=col("naive"))
        .col_vals_eq(columns="naive", value=col("ts"))
        .col_vals_between(columns="ts", left=col("naive"), right=col("ts"))
        .col_vals_in_table(columns="ts", ref_table=ref, ref_column="naive")
        .col_vals_ge(columns="ts", value=datetime.date(2024, 1, 1))
        .interrogate()
    )

    for step in validation.validation_info[:4]:
        assert step.eval_error is True
        assert "only one of them has a time zone" in step.notes["eval_error"]["text"]
    # (the later steps are still run)
    assert validation.n_passed(i=5, scalar=True) == len(naive_times)


def test_time_zones_in_comparisons_on_duckdb() -> None:
    con = ibis.duckdb.connect()

    # DuckDB's TIMESTAMPTZ has no time zone of its own, and Ibis reports it as UTC, so a date is
    # midnight in UTC (05:00 in New York, before 22:00 on 2024-02-29 there)
    aware = con.create_table("aware", pl.DataFrame({"ts": _NEW_YORK_TIMES}))
    assert (
        Validate(data=aware)
        .col_vals_ge(columns="ts", value=datetime.date(2024, 3, 1))
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 3
    )

    # A column without a time zone is compared with a value that has one in the session's time zone
    # (UTC), as before
    naive_times = [time.replace(tzinfo=None) for time in _NEW_YORK_TIMES]
    naive = con.create_table("naive", pl.DataFrame({"ts": naive_times}))
    validation = (
        Validate(data=naive)
        .col_vals_ge(columns="ts", value=datetime.datetime(2024, 3, 1, 0, 30, tzinfo=_NEW_YORK))
        .interrogate()
    )
    assert validation.validation_info[0].eval_error is None
    assert validation.n_passed(i=1, scalar=True) == 1


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_time_zones_in_comparisons_on_pyspark() -> None:
    from pyspark.sql.types import StructField, StructType, TimestampNTZType, TimestampType

    spark = get_spark_session()
    session_time_zone = spark.conf.get("spark.sql.session.timeZone")
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    try:
        times = [datetime.datetime(2024, 2, 29, 22, 0), datetime.datetime(2024, 3, 1, 6, 0)]
        # (PySpark reads a datetime without a time zone in the local time zone, for TimestampType)
        utc_times = [time.replace(tzinfo=datetime.timezone.utc) for time in times]
        for spark_type, values in [(TimestampType(), utc_times), (TimestampNTZType(), times)]:
            rows = [(value,) for value in values]
            tbl = spark.createDataFrame(rows, StructType([StructField("ts", spark_type)]))
            # A value with a time zone is compared in the session's time zone (05:00 in UTC)
            validation = (
                Validate(data=tbl)
                .col_vals_ge(columns="ts", value=datetime.date(2024, 3, 1))
                .col_vals_ge(columns="ts", value=datetime.datetime(2024, 3, 1, tzinfo=_NEW_YORK))
                .interrogate()
            )
            assert [info.eval_error for info in validation.validation_info] == [None, None]
            assert [validation.n_passed(i=i, scalar=True) for i in (1, 2)] == [1, 1]
    finally:
        spark.conf.set("spark.sql.session.timeZone", session_time_zone)


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
@pytest.mark.parametrize("time_zone", ["America/New_York", "Asia/Tokyo"])
def test_pyspark_timestamp_ntz_comparisons_ignore_the_session_time_zone(time_zone) -> None:
    # (at least one of these isn't the local time zone, which PySpark uses to read a datetime)
    spark = get_spark_session()
    session_time_zone = spark.conf.get("spark.sql.session.timeZone")
    spark.conf.set("spark.sql.session.timeZone", time_zone)
    try:
        # 02:30 is skipped in New York on this day, but is a valid time without a time zone
        tbl = spark.sql(
            "SELECT * FROM VALUES (1, TIMESTAMP_NTZ'2024-03-09 22:00:00'), "
            "(2, TIMESTAMP_NTZ'2024-03-10 00:00:00'), (3, TIMESTAMP_NTZ'2024-03-10 02:30:00'), "
            "(4, TIMESTAMP_NTZ'2024-03-10 03:00:00.000001') AS t(id, ts)"
        )
        left = datetime.datetime(2024, 3, 10, 0, 0)
        right = datetime.datetime(2024, 3, 10, 3, 0, 0, 1)
        validation = (
            Validate(data=tbl)
            .col_vals_ge(columns="ts", value=left)
            .col_vals_ge(columns="ts", value=left.date())
            .col_vals_lt(columns="ts", value=right)
            .col_vals_eq(columns="ts", value=right)
            .col_vals_ne(columns="ts", value=right)
            .col_vals_between(columns="ts", left=left, right=right, inclusive=(True, False))
            .col_vals_outside(columns="ts", left=left, right=right, inclusive=(True, False))
            .interrogate()
        )
        failed = [
            sorted(validation.get_data_extracts(i=i, frame=True)["id"].to_list())
            for i in range(1, 8)
        ]
        assert failed == [[1], [1], [4], [1, 2, 3], [4], [1, 4], [2, 3]]

        # The rows of a segment are selected in the same way
        segments = ("ts", seg_group([left, right]))
        validation = Validate(data=tbl).col_vals_not_null("id", segments=segments).interrogate()
        assert validation.n(i=1, scalar=True) == 2
    finally:
        spark.conf.set("spark.sql.session.timeZone", session_time_zone)


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_pyspark_timestamp_ntz_compared_with_nat_does_not_pass() -> None:
    # As a null, a missing bound would be ignored and the row would pass
    tbl = get_spark_session().sql("SELECT TIMESTAMP_NTZ'2024-03-02 12:00:00' AS ts")
    validation = Validate(data=tbl).col_vals_outside(
        columns="ts", left=pd.NaT, right=datetime.datetime(2024, 3, 1)
    )
    with pytest.raises(ValueError, match="NaTType"):
        validation.interrogate()


@pytest.mark.parametrize("backend", ["polars", "lazy", "pandas", "pandas_pyarrow", "pyarrow"])
@pytest.mark.parametrize(
    "value", ["2024-03-02 12:00:00", datetime.datetime(2024, 3, 2, 0, 0, 0, 1)]
)
def test_date_column_compared_with_a_time_of_day(backend, value) -> None:
    # A date is midnight, so 2024-03-02 is before a later time of that day, and not equal to it
    dates = [datetime.date(2024, 3, day) for day in (1, 2, 3)] + [None]
    tbl = pl.DataFrame({"date": dates})
    if backend == "lazy":
        tbl = tbl.lazy()
    elif backend == "pandas":
        tbl = pd.DataFrame({"date": dates})
    elif backend == "pandas_pyarrow":
        tbl = tbl.to_pandas(use_pyarrow_extension_array=True)
    elif backend == "pyarrow":
        tbl = tbl.to_arrow()

    first, last = "2024-03-01", "2024-03-03"
    validation = (
        Validate(data=tbl)
        .col_vals_gt(columns="date", value=value)
        .col_vals_ge(columns="date", value=value)
        .col_vals_lt(columns="date", value=value)
        .col_vals_le(columns="date", value=value)
        .col_vals_eq(columns="date", value=value)
        .col_vals_ne(columns="date", value=value)
    )
    for inclusive in [(True, True), (False, False)]:
        validation = (
            validation.col_vals_between(columns="date", left=value, right=last, inclusive=inclusive)
            .col_vals_between(columns="date", left=first, right=value, inclusive=inclusive)
            .col_vals_outside(columns="date", left=value, right=last, inclusive=inclusive)
            .col_vals_outside(columns="date", left=first, right=value, inclusive=inclusive)
        )
    validation = validation.interrogate()

    assert list(validation.n_passed().values()) == [1, 1, 2, 2, 0, 3, 1, 2, 2, 1, 0, 1, 3, 2]


@pytest.mark.parametrize("tbl_fixture", TBL_TRUE_DATES_TIMES_LIST)
def test_date_validation_fixed_datetime_date_col(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    datetime_left = datetime.datetime(2021, 1, 1)
    datetime_right = datetime.datetime(2021, 3, 1)

    assert (
        Validate(data=tbl)
        .col_vals_gt(
            columns="date_1",
            value=datetime_left,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    assert (
        Validate(data=tbl)
        .col_vals_ge(
            columns="date_1",
            value=datetime_left,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_eq(
            columns="date_1",
            value=datetime_left,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    assert (
        Validate(data=tbl)
        .col_vals_ne(
            columns="date_1",
            value=datetime_left,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    assert (
        Validate(data=tbl)
        .col_vals_lt(
            columns="date_1",
            value=datetime_left,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    assert (
        Validate(data=tbl)
        .col_vals_lt(
            columns="date_1",
            value=datetime_right,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_le(
            columns="date_1",
            value=datetime_left,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    assert (
        Validate(data=tbl)
        .col_vals_le(
            columns="date_1",
            value=datetime_right,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_between(
            columns="date_1",
            left=datetime_left,
            right=datetime_right,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_between(
            columns="date_1",
            left=datetime_left,
            right=datetime_right,
            inclusive=(False, False),
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )

    assert (
        Validate(data=tbl)
        .col_vals_outside(
            columns="date_1",
            left=datetime_left,
            right=datetime_right,
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    assert (
        Validate(data=tbl)
        .col_vals_outside(
            columns="date_1",
            left=datetime_left,
            right=datetime_right,
            inclusive=(False, False),
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 1
    )


@pytest.mark.parametrize("tbl_fixture", TBL_TRUE_DATES_TIMES_LIST)
def test_datetime_validation_across_cols(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    assert (
        Validate(data=tbl)
        .col_vals_gt(
            columns="dttm_2",
            value=col("dttm_1"),
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_ge(
            columns="dttm_2",
            value=col("dttm_1"),
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_eq(
            columns="dttm_2",
            value=col("dttm_1"),
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 0
    )

    assert (
        Validate(data=tbl)
        .col_vals_ne(
            columns="dttm_2",
            value=col("dttm_1"),
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_lt(
            columns="dttm_1",
            value=col("dttm_2"),
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )

    assert (
        Validate(data=tbl)
        .col_vals_le(
            columns="dttm_1",
            value=col("dttm_2"),
        )
        .interrogate()
        .n_passed(i=1, scalar=True)
        == 2
    )


@pytest.mark.parametrize(
    "tbl_fixture", ["tbl_pd_variable_names", "tbl_pl_variable_names", "tbl_memtable_variable_names"]
)
def test_validation_with_selector_helper_functions(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    # Create a large validation plan and interrogate the input table
    v = (
        Validate(tbl)
        .col_vals_gt(columns=col("low_numbers"), value=0)  # 1
        .col_vals_lt(columns=col(ends_with("NUMBERS")), value=200000)  # 2 & 3
        .col_vals_between(
            columns=col(ends_with("FLOATS") - contains("superhigh")), left=0, right=100
        )  # 4 & 5
        .col_vals_ge(columns=col(ends_with("floats") | matches("num")), value=0)  # 6, 7, 8, 9, 10
        .col_vals_le(
            columns=col(everything() - last_n(3) - first_n(1)), value=4e7
        )  # 11, 12, 13, 14, 15
        .col_vals_in_set(
            columns=col(starts_with("w") & ends_with("d")), set=["apple", "banana"]
        )  # 16
        .col_vals_outside(columns=col(~first_n(1) & ~last_n(7)), left=10, right=15)  # 17
        .col_vals_regex(columns=col("word"), pattern="a")  # 18
        .interrogate()
    )

    # Check the length of the validation plan
    assert len(v.validation_info) == 18

    # Check the assertion type across all validation steps
    assert [v.validation_info[i].assertion_type for i in range(18)] == [
        "col_vals_gt",
        "col_vals_lt",
        "col_vals_lt",
        "col_vals_between",
        "col_vals_between",
        "col_vals_ge",
        "col_vals_ge",
        "col_vals_ge",
        "col_vals_ge",
        "col_vals_ge",
        "col_vals_le",
        "col_vals_le",
        "col_vals_le",
        "col_vals_le",
        "col_vals_le",
        "col_vals_in_set",
        "col_vals_outside",
        "col_vals_regex",
    ]

    # Check column names across all validation steps
    assert [v.validation_info[i].column for i in range(18)] == [
        "low_numbers",
        "low_numbers",
        "high_numbers",
        "low_floats",
        "high_floats",
        "low_numbers",
        "high_numbers",
        "low_floats",
        "high_floats",
        "superhigh_floats",
        "low_numbers",
        "high_numbers",
        "low_floats",
        "high_floats",
        "superhigh_floats",
        "word",
        "low_numbers",
        "word",
    ]

    # Check values across all validation steps
    assert [v.validation_info[i].values for i in range(18)] == [
        0,
        200000,
        200000,
        (0, 100),
        (0, 100),
        0,
        0,
        0,
        0,
        0,
        4e7,
        4e7,
        4e7,
        4e7,
        4e7,
        ["apple", "banana"],
        (10, 15),
        {"pattern": "a", "inverse": False},
    ]

    # Check that all validation steps are active
    assert [v.validation_info[i].active for i in range(18)] == [True] * 18

    # Check that all validation steps have no evaluation errors
    assert [v.validation_info[i].eval_error for i in range(18)] == [None] * 18

    # Check that all validation steps have passed
    assert [v.validation_info[i].all_passed for i in range(18)] == [True] * 18

    # Check that all test unit counts and passing counts are correct (2)
    assert [v.validation_info[i].n for i in range(18)] == [2] * 18
    assert [v.validation_info[i].n_passed for i in range(18)] == [2] * 18


@pytest.mark.parametrize(
    "tbl_fixture", ["tbl_pd_variable_names", "tbl_pl_variable_names", "tbl_memtable_variable_names"]
)
def test_validation_with_single_selectors(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    # Use `starts_with()` selector

    v = Validate(tbl).col_vals_gt(columns=starts_with("low"), value=0).interrogate()

    assert len(v.validation_info) == 2
    assert v.validation_info[0].eval_error is None
    assert v.validation_info[1].eval_error is None
    assert v.validation_info[0].all_passed is True
    assert v.validation_info[1].all_passed is True
    assert [v.validation_info[i].column for i in range(2)] == ["low_numbers", "low_floats"]

    # Use `ends_with()` selector

    v = Validate(tbl).col_vals_gt(columns=ends_with("floats"), value=0).interrogate()

    assert len(v.validation_info) == 3
    assert v.validation_info[0].eval_error is None
    assert v.validation_info[1].eval_error is None
    assert v.validation_info[2].eval_error is None
    assert v.validation_info[0].all_passed is True
    assert v.validation_info[1].all_passed is True
    assert v.validation_info[2].all_passed is True
    assert [v.validation_info[i].column for i in range(2)] == ["low_floats", "high_floats"]

    # Use `ends_with()` selector

    v = Validate(tbl).col_vals_gt(columns=ends_with("floats"), value=0).interrogate()

    assert len(v.validation_info) == 3
    assert v.validation_info[0].eval_error is None
    assert v.validation_info[1].eval_error is None
    assert v.validation_info[2].eval_error is None
    assert v.validation_info[0].all_passed is True
    assert v.validation_info[1].all_passed is True
    assert v.validation_info[2].all_passed is True
    assert [v.validation_info[i].column for i in range(2)] == ["low_floats", "high_floats"]

    # Use `contains()` selector

    v = Validate(tbl).col_vals_gt(columns=contains("numbers"), value=0).interrogate()

    assert len(v.validation_info) == 2
    assert v.validation_info[0].eval_error is None
    assert v.validation_info[1].eval_error is None
    assert v.validation_info[0].all_passed is True
    assert v.validation_info[1].all_passed is True
    assert [v.validation_info[i].column for i in range(2)] == ["low_numbers", "high_numbers"]

    # Use `matches()` selector

    v = Validate(tbl).col_vals_gt(columns=matches("_"), value=0).interrogate()

    assert len(v.validation_info) == 5

    for i in range(5):
        assert v.validation_info[i].eval_error is None
        assert v.validation_info[i].n == 2
        assert v.validation_info[i].n_passed == 2
        assert v.validation_info[i].active is True
        assert v.validation_info[i].assertion_type == "col_vals_gt"

    assert [v.validation_info[i].column for i in range(5)] == [
        "low_numbers",
        "high_numbers",
        "low_floats",
        "high_floats",
        "superhigh_floats",
    ]

    # Use `everything()` selector

    v = Validate(tbl).col_exists(columns=everything()).interrogate()

    assert len(v.validation_info) == 9

    for i in range(9):
        assert v.validation_info[i].eval_error is None
        assert v.validation_info[i].n == 1
        assert v.validation_info[i].n_passed == 1
        assert v.validation_info[i].assertion_type == "col_exists"

    assert [v.validation_info[i].column for i in range(9)] == [
        "word",
        "low_numbers",
        "high_numbers",
        "low_floats",
        "high_floats",
        "superhigh_floats",
        "date",
        "datetime",
        "bools",
    ]

    # Use `first_n()` selector

    v = Validate(tbl).col_vals_in_set(columns=first_n(1), set=["apple", "banana"]).interrogate()

    assert len(v.validation_info) == 1
    assert v.validation_info[0].column == "word"
    assert v.validation_info[0].eval_error is None
    assert v.validation_info[0].n == 2
    assert v.validation_info[0].n_passed == 2

    # Use `last_n()` selector

    v = Validate(tbl).col_vals_ge(columns=last_n(1, offset=3), value=1000).interrogate()

    assert len(v.validation_info) == 1
    assert v.validation_info[0].column == "superhigh_floats"
    assert v.validation_info[0].eval_error is None
    assert v.validation_info[0].n == 2
    assert v.validation_info[0].n_passed == 2


@pytest.mark.parametrize(
    "tbl_fixture", ["tbl_pd_variable_names", "tbl_pl_variable_names", "tbl_memtable_variable_names"]
)
def test_validation_with_single_selectors_across_validations(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    # `col_vals_gt()`

    v_col = Validate(tbl).col_vals_gt(columns=col("low_numbers"), value=0).interrogate()
    v_sel = Validate(tbl).col_vals_gt(columns=starts_with("low"), value=0).interrogate()

    assert len(v_col.validation_info) == 1
    assert len(v_sel.validation_info) == 2

    # `col_vals_lt()`

    v_col = Validate(tbl).col_vals_lt(columns=col("low_numbers"), value=200000).interrogate()
    v_sel = Validate(tbl).col_vals_lt(columns=starts_with("low"), value=200000).interrogate()

    assert len(v_col.validation_info) == 1
    assert len(v_sel.validation_info) == 2

    # `col_vals_ge()`

    v_col = Validate(tbl).col_vals_ge(columns=col("low_numbers"), value=0).interrogate()
    v_sel = Validate(tbl).col_vals_ge(columns=starts_with("low"), value=0).interrogate()

    assert len(v_col.validation_info) == 1
    assert len(v_sel.validation_info) == 2

    # `col_vals_le()`

    v_col = Validate(tbl).col_vals_le(columns=col("low_numbers"), value=200000).interrogate()
    v_sel = Validate(tbl).col_vals_le(columns=starts_with("low"), value=200000).interrogate()

    assert len(v_col.validation_info) == 1
    assert len(v_sel.validation_info) == 2

    # `col_vals_eq()`

    v_col = Validate(tbl).col_vals_eq(columns=col("low_numbers"), value=0).interrogate()
    v_sel = Validate(tbl).col_vals_eq(columns=starts_with("low"), value=0).interrogate()

    assert len(v_col.validation_info) == 1
    assert len(v_sel.validation_info) == 2

    # `col_vals_ne()`

    v_col = Validate(tbl).col_vals_ne(columns=col("low_numbers"), value=0).interrogate()
    v_sel = Validate(tbl).col_vals_ne(columns=starts_with("low"), value=0).interrogate()

    assert len(v_col.validation_info) == 1
    assert len(v_sel.validation_info) == 2

    # `col_vals_between()`

    v_col = (
        Validate(tbl)
        .col_vals_between(columns=col("low_numbers"), left=0, right=200000)
        .interrogate()
    )
    v_sel = (
        Validate(tbl)
        .col_vals_between(columns=starts_with("low"), left=0, right=200000)
        .interrogate()
    )

    assert len(v_col.validation_info) == 1
    assert len(v_sel.validation_info) == 2

    # `col_vals_outside()`

    v_col = (
        Validate(tbl)
        .col_vals_outside(columns=col("low_numbers"), left=0, right=200000)
        .interrogate()
    )
    v_sel = (
        Validate(tbl)
        .col_vals_outside(columns=starts_with("low"), left=0, right=200000)
        .interrogate()
    )

    assert len(v_col.validation_info) == 1
    assert len(v_sel.validation_info) == 2

    # `col_vals_in_set()`

    v_col = (
        Validate(tbl).col_vals_in_set(columns=col("word"), set=["apple", "banana"]).interrogate()
    )
    v_sel = (
        Validate(tbl)
        .col_vals_in_set(columns=starts_with("w"), set=["apple", "banana"])
        .interrogate()
    )

    assert len(v_col.validation_info) == 1
    assert len(v_sel.validation_info) == 1

    # `col_vals_not_in_set()`

    v_col = (
        Validate(tbl)
        .col_vals_not_in_set(columns=col("word"), set=["apple", "banana"])
        .interrogate()
    )
    v_sel = (
        Validate(tbl)
        .col_vals_not_in_set(columns=starts_with("w"), set=["apple", "banana"])
        .interrogate()
    )

    assert len(v_col.validation_info) == 1
    assert len(v_sel.validation_info) == 1

    # `col_vals_null()`

    v_col = Validate(tbl).col_vals_null(columns=col("word")).interrogate()
    v_sel = Validate(tbl).col_vals_null(columns=starts_with("w")).interrogate()

    assert len(v_col.validation_info) == 1
    assert len(v_sel.validation_info) == 1

    # `col_vals_not_null()`

    v_col = Validate(tbl).col_vals_not_null(columns=col("word")).interrogate()
    v_sel = Validate(tbl).col_vals_not_null(columns=starts_with("w")).interrogate()

    assert len(v_col.validation_info) == 1
    assert len(v_sel.validation_info) == 1

    # `col_vals_regex()`

    v_col = Validate(tbl).col_vals_regex(columns=col("word"), pattern="a").interrogate()
    v_sel = Validate(tbl).col_vals_regex(columns=starts_with("w"), pattern="a").interrogate()

    assert len(v_col.validation_info) == 1
    assert len(v_sel.validation_info) == 1

    # `col_exists()`

    v_col = Validate(tbl).col_exists(columns=col("word")).interrogate()
    v_sel = Validate(tbl).col_exists(columns=starts_with("w")).interrogate()

    assert len(v_col.validation_info) == 1
    assert len(v_sel.validation_info) == 1


def test_validation_with_selector_helper_functions_using_pre(tbl_pl_variable_names) -> None:
    # Create a validation plan and interrogate the input table
    v = (
        Validate(tbl_pl_variable_names)
        .col_vals_gt(
            columns=col(starts_with("higher")),
            value=100,
            pre=lambda df: df.with_columns(
                higher_floats=pl.col("high_floats") * 10,
                even_higher_floats=pl.col("high_floats") * 100,
            ),
        )
        .interrogate()
    )

    # Check the length of the validation plan
    assert len(v.validation_info) == 1

    # Check properties of the validation step
    assert v.validation_info[0].assertion_type == "col_vals_gt"
    assert v.validation_info[0].column == "higher_floats"
    assert v.validation_info[0].values == 100
    assert v.validation_info[0].active is True
    assert v.validation_info[0].eval_error is None
    assert v.validation_info[0].all_passed is True
    assert v.validation_info[0].n == 2
    assert v.validation_info[0].n_passed == 2
    assert v.validation_info[0].pre is not None

    # Create a slightly different validation plan and interrogate the input table; this will:
    # - have two validation steps (matches both new columns produced via `pre=`)
    # - will succeed in the first but not in the second (+ would fail with any of the start columns)
    v = (
        Validate(tbl_pl_variable_names)
        .col_vals_between(
            columns=col(contains("higher")),
            left=100,
            right=1000,
            pre=lambda df: df.with_columns(
                higher_floats=pl.col("high_floats") * 10,
                even_higher_floats=pl.col("high_floats") * 100,
            ),
        )
        .interrogate()
    )

    # Check the length of the validation plan
    assert len(v.validation_info) == 2

    # Check properties of the first (all passing) validation step
    assert v.validation_info[0].assertion_type == "col_vals_between"
    assert v.validation_info[0].column == "higher_floats"
    assert v.validation_info[0].values == (100, 1000)
    assert v.validation_info[0].active is True
    assert v.validation_info[0].eval_error is None
    assert v.validation_info[0].all_passed is True
    assert v.validation_info[0].n == 2
    assert v.validation_info[0].n_passed == 2
    assert v.validation_info[0].pre is not None

    # Check properties of the second (all failing) validation step
    assert v.validation_info[1].assertion_type == "col_vals_between"
    assert v.validation_info[1].column == "even_higher_floats"
    assert v.validation_info[1].values == (100, 1000)
    assert v.validation_info[1].active is True
    assert v.validation_info[1].eval_error is None
    assert v.validation_info[1].all_passed is False
    assert v.validation_info[1].n == 2
    assert v.validation_info[1].n_passed == 0
    assert v.validation_info[1].pre is not None


@pytest.mark.parametrize(
    "tbl_fixture", ["tbl_pd_variable_names", "tbl_pl_variable_names", "tbl_memtable_variable_names"]
)
def test_validation_with_selector_helper_functions_no_match(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    # Create a validation that evaluates with no issues in the first and third steps but has
    # an evaluation failure in the second step because a column selector fails to resolve any
    # table columns
    v = (
        Validate(tbl)
        .col_vals_le(columns="high_floats", value=100)
        .col_vals_gt(columns=col(contains("not_present")), value=10)
        .col_vals_lt(columns="low_numbers", value=5)
        .interrogate()
    )

    # Check the length of the validation plan
    assert len(v.validation_info) == 3

    # Check properties of the first (all passing, okay eval) validation step
    assert v.validation_info[0].assertion_type == "col_vals_le"
    assert v.validation_info[0].column == "high_floats"
    assert v.validation_info[0].values == 100
    assert v.validation_info[0].active is True
    assert v.validation_info[0].eval_error is None
    assert v.validation_info[0].all_passed is True
    assert v.validation_info[0].n == 2
    assert v.validation_info[0].n_passed == 2
    assert v.validation_info[0].pre is None

    # Check properties of the second (eval failure) validation step
    assert v.validation_info[1].assertion_type == "col_vals_gt"
    assert v.validation_info[1].column == "Contains(text='not_present', case_sensitive=False)"
    assert v.validation_info[1].values == 10
    assert v.validation_info[1].active is False
    assert v.validation_info[1].eval_error is True
    assert v.validation_info[1].all_passed is None
    assert v.validation_info[1].n is None
    assert v.validation_info[1].n_passed is None
    assert v.validation_info[1].pre is None

    # Check properties of the third (all passing, okay eval) validation step
    assert v.validation_info[2].assertion_type == "col_vals_lt"
    assert v.validation_info[2].column == "low_numbers"
    assert v.validation_info[2].values == 5
    assert v.validation_info[2].active is True
    assert v.validation_info[2].eval_error is None
    assert v.validation_info[2].all_passed is True
    assert v.validation_info[2].n == 2
    assert v.validation_info[2].n_passed == 2
    assert v.validation_info[2].pre is None


@pytest.mark.parametrize(
    "tbl_fixture", ["tbl_pd_variable_names", "tbl_pl_variable_names", "tbl_memtable_variable_names"]
)
def test_validation_with_selector_helper_functions_no_match_snap(
    request, tbl_fixture, snapshot
) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    # Create a validation that evaluates with no issues in the first and third steps but has
    # an evaluation failure in the second step because a column selector fails to resolve any
    # table columns
    v = (
        Validate(tbl, tbl_name="example_table", label="Simple pointblank validation example")
        .col_vals_le(columns="high_floats", value=100)
        .col_vals_gt(columns=col(contains("not_present")), value=10)
        .col_vals_lt(columns="low_numbers", value=5)
        .interrogate()
    )

    html_str = v.get_tabular_report().as_raw_html()

    # Strip non-deterministic content (timestamps, durations, footers)
    edited_report_html_str = _strip_report_nondeterminism(html_str)

    # Use the snapshot fixture to create and save the snapshot
    snapshot.assert_match(edited_report_html_str, "selector_helper_functions_no_match.html")


@pytest.mark.parametrize("tbl_fixture", TBL_DATES_TIMES_TEXT_LIST)
def test_interrogate_first_n(request, tbl_fixture) -> None:
    if tbl_fixture not in [
        "tbl_dates_times_text_parquet",
        "tbl_dates_times_text_duckdb",
        "tbl_dates_times_text_sqlite",
    ]:
        tbl = request.getfixturevalue(tbl_fixture)

        validation = (
            Validate(tbl)
            .col_vals_regex(columns="text", pattern=r"^[a-z]{3}")
            .interrogate(get_first_n=2)
        )

        # Expect that the extracts table has 2 entries out of 3 failures
        assert validation.n_failed(i=1, scalar=True) == 3

        extract_df = nw.from_native(validation.get_data_extracts(i=1, frame=True))

        # For LazyFrames, need to collect first, then get length
        if hasattr(extract_df, "collect"):
            extract_df = extract_df.collect()

        assert len(extract_df) == 2
        assert len(nw.from_native(validation.get_data_extracts(i=1, frame=True)).columns) == 4


@pytest.mark.parametrize("tbl_fixture", TBL_DATES_TIMES_TEXT_LIST)
def test_interrogate_sample_n(request, tbl_fixture) -> None:
    if tbl_fixture not in [
        "tbl_dates_times_text_parquet",
        "tbl_dates_times_text_duckdb",
        "tbl_dates_times_text_sqlite",
    ]:
        tbl = request.getfixturevalue(tbl_fixture)

        validation = (
            Validate(tbl)
            .col_vals_regex(columns="text", pattern=r"^[a-z]{3}")
            .interrogate(sample_n=2)
        )

        # Expect that the extracts table has 2 entries out of 3 failures
        assert validation.n_failed(i=1, scalar=True) == 3
        assert len(nw.from_native(validation.get_data_extracts(i=1, frame=True)).rows()) == 2
        assert len(nw.from_native(validation.get_data_extracts(i=1, frame=True)).columns) == 4


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "polars-lazy", "pyarrow", "duckdb"])
def test_interrogate_sample_more_than_failing_and_lazy(tbl_type) -> None:
    tbl: Any = pl.DataFrame({"a": range(200)})
    if tbl_type == "pandas":
        tbl = tbl.to_pandas()
    elif tbl_type == "polars-lazy":
        tbl = tbl.lazy()
    elif tbl_type == "pyarrow":
        tbl = tbl.to_arrow()
    elif tbl_type == "duckdb":
        tbl = ibis.memtable(tbl)

    def _extract_rows(**kwargs) -> list[int]:
        validation = Validate(tbl).col_vals_lt(columns="a", value=100).interrogate(**kwargs)
        extract = nw.from_native(validation.get_data_extracts(i=1, frame=True), eager_only=True)
        return extract["a"].to_list()

    # All of the 100 failing rows are given if there are fewer of them than `sample_n=`
    assert sorted(_extract_rows(sample_n=150)) == list(range(100, 200))

    # The rows are sampled, rather than being the first ones
    for kwargs in ({"sample_n": 20}, {"sample_frac": 0.2}):
        rows = _extract_rows(**kwargs)
        assert len(set(rows)) == 20
        assert set(rows) <= set(range(100, 200))
        # (Narwhals up to 2.31 samples a PyArrow table from its first `n` rows only)
        if tbl_type != "pyarrow":
            assert set(rows) != set(range(100, 120))


def test_interrogate_sample_n_limit() -> None:
    game_revenue = load_dataset(dataset="game_revenue", tbl_type="polars")

    validation_default_limit = (
        Validate(game_revenue).col_vals_gt(columns="item_revenue", value=10000).interrogate()
    )

    assert (
        len(nw.from_native(validation_default_limit.get_data_extracts(i=1, frame=True)).rows())
        == 500
    )

    validation_set_n_limit = (
        Validate(game_revenue)
        .col_vals_gt(columns="item_revenue", value=10000)
        .interrogate(get_first_n=10)
    )

    assert (
        len(nw.from_native(validation_set_n_limit.get_data_extracts(i=1, frame=True)).rows()) == 10
    )

    validation_set_n_no_limit_break = (
        Validate(game_revenue)
        .col_vals_gt(columns="item_revenue", value=10000)
        .interrogate(get_first_n=750)
    )

    assert (
        len(
            nw.from_native(
                validation_set_n_no_limit_break.get_data_extracts(i=1, frame=True)
            ).rows()
        )
        == 500
    )

    validation_set_n_adj_limit = (
        Validate(game_revenue)
        .col_vals_gt(columns="item_revenue", value=10000)
        .interrogate(get_first_n=750, extract_limit=1000)
    )

    assert (
        len(nw.from_native(validation_set_n_adj_limit.get_data_extracts(i=1, frame=True)).rows())
        == 750
    )


@pytest.mark.parametrize(
    "tbl_fixture, sample_frac, expected",
    [
        ("tbl_dates_times_text_pd", 0, 0),
        # ("tbl_dates_times_text_pd", 0.20, 1), # sampling is different in Pandas DFs
        ("tbl_dates_times_text_pd", 0.35, 1),
        # ("tbl_dates_times_text_pd", 0.50, 2), # sampling is different in Pandas DFs
        ("tbl_dates_times_text_pd", 0.75, 2),
        ("tbl_dates_times_text_pd", 1.00, 3),
        ("tbl_dates_times_text_pl", 0, 0),
        ("tbl_dates_times_text_pl", 0.20, 0),
        ("tbl_dates_times_text_pl", 0.35, 1),
        ("tbl_dates_times_text_pl", 0.50, 1),
        ("tbl_dates_times_text_pl", 0.75, 2),
        ("tbl_dates_times_text_pl", 1.00, 3),
    ],
)
def test_interrogate_sample_frac(request, tbl_fixture, sample_frac, expected) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    validation = (
        Validate(tbl)
        .col_vals_regex(columns="text", pattern=r"^[a-z]{3}")
        .interrogate(sample_frac=sample_frac)
    )

    # Expect that the extracts table has 2 entries out of 3 failures
    assert validation.n_failed(i=1, scalar=True) == 3
    assert len(nw.from_native(validation.get_data_extracts(i=1, frame=True)).rows()) == expected
    assert len(nw.from_native(validation.get_data_extracts(i=1, frame=True)).columns) == 4


@pytest.mark.parametrize("tbl_fixture", ["tbl_dates_times_text_pd", "tbl_dates_times_text_pl"])
def test_interrogate_sample_frac_with_sample_limit(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    validation = (
        Validate(tbl)
        .col_vals_regex(columns="text", pattern=r"^[a-z]{3}")
        .interrogate(sample_frac=0.8, extract_limit=1)
    )

    # Expect that the extracts table has 2 entries out of 3 failures
    assert validation.n_failed(i=1, scalar=True) == 3
    assert len(nw.from_native(validation.get_data_extracts(i=1, frame=True)).rows()) == 1
    assert len(nw.from_native(validation.get_data_extracts(i=1, frame=True)).columns) == 4


@pytest.mark.parametrize("tbl_fixture", TBL_DATES_TIMES_TEXT_LIST)
def test_col_vals_null(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    assert Validate(tbl).col_vals_null(columns="text").interrogate().n_passed(i=1, scalar=True) == 1


@pytest.mark.parametrize("tbl_fixture", TBL_DATES_TIMES_TEXT_LIST)
def test_col_vals_not_null(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    assert (
        Validate(tbl).col_vals_not_null(columns="text").interrogate().n_passed(i=1, scalar=True)
        == 2
    )


def test_col_vals_increasing_with_narwhals_selector() -> None:
    """Test col_vals_increasing with Narwhals selector."""
    tbl = pl.DataFrame(
        {
            "a": [1, 2, 3, 4, 5],
            "b": [10, 20, 30, 40, 50],
            "c": ["x", "y", "z", "w", "v"],
        }
    )
    validation = Validate(data=tbl).col_vals_increasing(columns=ncs.numeric()).interrogate()

    # Should create steps for columns a and b
    assert len(validation.validation_info) == 2


def test_col_vals_decreasing_with_narwhals_selector() -> None:
    """Test col_vals_decreasing with Narwhals selector."""
    tbl = pl.DataFrame(
        {
            "a": [5, 4, 3, 2, 1],
            "b": [50, 40, 30, 20, 10],
            "c": ["x", "y", "z", "w", "v"],
        }
    )
    validation = Validate(data=tbl).col_vals_decreasing(columns=ncs.numeric()).interrogate()

    # Should create steps for columns a and b
    assert len(validation.validation_info) == 2


def test_col_vals_within_spec_with_narwhals_selector() -> None:
    """Test col_vals_within_spec with Narwhals selector."""
    tbl = pl.DataFrame(
        {
            "email": ["user@test.com", "admin@example.org", "test@domain.co.uk"],
        }
    )
    validation = (
        Validate(data=tbl).col_vals_within_spec(columns=ncs.string(), spec="email").interrogate()
    )

    assert len(validation.validation_info) == 1
    assert validation.n_passed(i=1, scalar=True) == 3


@pytest.mark.parametrize("tbl_fixture", TBL_DATES_TIMES_TEXT_LIST)
def test_col_exists(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    assert Validate(tbl).col_exists(columns="text").interrogate().n_passed(i=1, scalar=True) == 1
    assert Validate(tbl).col_exists(columns="invalid").interrogate().n_passed(i=1, scalar=True) == 0


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_validation_types(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    validation = Validate(tbl).col_vals_gt(columns="x", value=0).interrogate()

    # Check that the `validation` object is a Validate object
    assert isinstance(validation, Validate)

    # Check that using the `get_tabular_report()` returns a GT object
    assert isinstance(validation.get_tabular_report(), GT.GT)


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_interrogate_raise_on_get_first_and_sample(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    with pytest.raises(ValueError):
        Validate(tbl).col_vals_gt(columns="z", value=10).interrogate(get_first_n=2, sample_n=4)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_gt(columns="z", value=10).interrogate(get_first_n=2, sample_frac=0.5)
    with pytest.raises(ValueError):
        Validate(tbl).col_vals_gt(columns="z", value=10).interrogate(sample_n=2, sample_frac=0.5)


def test_get_data_extracts(tbl_missing_pd) -> None:
    validation = (
        Validate(tbl_missing_pd)
        .col_vals_gt(columns="x", value=1)
        .col_vals_lt(columns="y", value=10)
        .rows_distinct(columns_subset=["z"])
        .interrogate()
    )

    extracts_all = validation.get_data_extracts()
    extracts_1 = validation.get_data_extracts(i=1)
    extracts_2 = validation.get_data_extracts(i=2)
    extracts_3 = validation.get_data_extracts(i=3)

    assert isinstance(extracts_all, dict)
    assert isinstance(extracts_1, dict)
    assert isinstance(extracts_2, dict)
    assert isinstance(extracts_3, dict)
    assert len(extracts_all) == 3
    assert len(extracts_1) == 1
    assert len(extracts_2) == 1
    assert len(extracts_3) == 1

    extracts_1_df = validation.get_data_extracts(i=1, frame=True)
    extracts_2_df = validation.get_data_extracts(i=2, frame=True)
    extracts_3_df = validation.get_data_extracts(i=3, frame=True)

    assert isinstance(extracts_1_df, pd.DataFrame)
    assert isinstance(extracts_2_df, pd.DataFrame)
    assert isinstance(extracts_3_df, pd.DataFrame)


@pytest.mark.parametrize("tbl_fixture", TBL_LIST)
def test_interrogate_with_active_inactive(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    validation = (
        Validate(tbl)
        .col_vals_eq(columns="z", value=8)
        .col_vals_lt(columns="y", value=10, active=False)
        .interrogate()
    )

    assert validation.validation_info[0].active is True
    assert validation.validation_info[1].active is False
    assert validation.validation_info[0].proc_duration_s is not None
    assert validation.validation_info[1].proc_duration_s is not None
    assert validation.validation_info[0].time_processed is not None
    assert validation.validation_info[1].time_processed is not None
    assert validation.validation_info[0].all_passed is True
    assert validation.validation_info[1].all_passed is None
    assert validation.validation_info[0].n == 4
    assert validation.validation_info[1].n is None
    assert validation.validation_info[0].n_passed == 4
    assert validation.validation_info[1].n_passed is None
    assert validation.validation_info[0].n_failed == 0
    assert validation.validation_info[1].n_failed is None
    assert validation.validation_info[0].warning is None
    assert validation.validation_info[1].warning is None
    assert validation.validation_info[0].error is None
    assert validation.validation_info[1].error is None
    assert validation.validation_info[0].critical is None
    assert validation.validation_info[1].critical is None
    assert validation.validation_info[1].extract is None
    assert validation.validation_info[1].extract is None


@pytest.mark.parametrize("tbl_fixture", ["tbl_pd", "tbl_pl"])
def test_get_sundered_data(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    # This validation will:
    # - pass completely for all rows in the `col_vals_eq()` step
    # - fail for row 0 in `col_vals_gt()` step
    # - fail for row 3 in `col_vals_lt()` step
    # when error rows are considered across all steps, only rows 1 and 2 free of errors;
    # an 'error row' is a row with a test unit that has failed in any of the row-based steps
    # and all of the validation steps here are row-based
    validation = (
        Validate(tbl)
        .col_vals_eq(columns="z", value=8)
        .col_vals_gt(columns="y", value=4)
        .col_vals_lt(columns="x", value=4)
        .interrogate()
    )

    sundered_data_pass = validation.get_sundered_data(type="pass")  # this is the default
    sundered_data_fail = validation.get_sundered_data(type="fail")

    assert isinstance(sundered_data_pass, pd.DataFrame if tbl_fixture == "tbl_pd" else pl.DataFrame)
    assert isinstance(sundered_data_fail, pd.DataFrame if tbl_fixture == "tbl_pd" else pl.DataFrame)

    # Check properties of the passed data piece
    assert len(nw.from_native(sundered_data_pass).rows()) == 2
    assert len(nw.from_native(sundered_data_pass).columns) == 3
    assert nw.from_native(sundered_data_pass).columns == ["x", "y", "z"]

    # Check the rows of the passed data piece
    passed_data_rows = nw.from_native(sundered_data_pass).rows()

    assert passed_data_rows[0] == (2, 5, 8)
    assert passed_data_rows[1] == (3, 6, 8)

    # Check properties of the failed data piece
    assert len(nw.from_native(sundered_data_fail).rows()) == 2
    assert len(nw.from_native(sundered_data_fail).columns) == 3
    assert nw.from_native(sundered_data_fail).columns == ["x", "y", "z"]

    # Check the rows of the failed data piece
    failed_data_rows = nw.from_native(sundered_data_fail).rows()

    assert failed_data_rows[0] == (1, 4, 8)
    assert failed_data_rows[1] == (4, 7, 8)


def test_get_sundered_data_lazy_preserves_row_order() -> None:
    # Joins don't guarantee row order (Polars >= 2.0 collects LazyFrames with the streaming
    # engine) so a large table is used, with an unsorted first column that has ties
    n = 100_000
    tbl = pl.DataFrame({"x": [(i * 7) % 10 for i in range(n)], "y": list(range(n))})

    validation = (
        Validate(tbl.lazy())
        .col_vals_gt(columns="x", value=2)
        .col_vals_lt(columns="x", value=8)
        .interrogate()
    )

    sundered_data_pass = validation.get_sundered_data(type="pass")
    sundered_data_fail = validation.get_sundered_data(type="fail")

    assert isinstance(sundered_data_pass, pl.LazyFrame)

    expected_pass = tbl.filter((pl.col("x") > 2) & (pl.col("x") < 8))
    expected_fail = tbl.filter((pl.col("x") <= 2) | (pl.col("x") >= 8))

    assert_frame_equal(sundered_data_pass.collect(), expected_pass)
    assert_frame_equal(sundered_data_fail.collect(), expected_fail)


_SUNDER_TBL = pl.DataFrame(
    {
        "id": [3, 1, 4, 2, 5, 6],
        "isbn": [
            "978-0-306-40615-7",
            "978-0-306-40615-8",
            "0-306-40615-2",
            "0-306-40615-3",
            None,
            "978-0-306-40615-7",
        ],
        "g": ["p", "q", "r", "p", "q", "s"],
    }
)


def _sunder_tbl(tbl_type: str):
    if tbl_type == "polars":
        return _SUNDER_TBL
    if tbl_type == "lazy":
        return _SUNDER_TBL.lazy()
    if tbl_type == "pandas":
        return _SUNDER_TBL.to_pandas()
    if tbl_type == "duckdb":
        return ibis.memtable(_SUNDER_TBL)
    return ibis.sqlite.connect().create_table("sunder_tbl", _SUNDER_TBL.to_pandas())


def _sorted_ids(tbl) -> list:
    if isinstance(tbl, pl.LazyFrame):
        tbl = tbl.collect()
    elif hasattr(tbl, "execute"):
        tbl = tbl.execute()
    return sorted(nw.from_native(tbl)["id"].to_list())


@pytest.mark.parametrize("tbl_type", ["polars", "lazy", "pandas", "duckdb", "sqlite"])
@pytest.mark.parametrize(
    "add_step, expected_pass",
    [
        # Steps that materialize their results: `col_vals_in_table()` and the checksum specs of
        # `col_vals_within_spec()` give an eager table for a database table
        (
            lambda v: v.col_vals_in_table(
                columns="g", ref_table=pl.DataFrame({"g": ["p", "q"]}), ref_column="g"
            ),
            [1, 2, 3, 5],
        ),
        (lambda v: v.col_vals_within_spec(columns="isbn", spec="isbn"), [3, 4, 6]),
    ],
    ids=["in_table", "isbn"],
)
def test_get_sundered_data_with_materialized_results(tbl_type, add_step, expected_pass) -> None:
    validation = add_step(Validate(_sunder_tbl(tbl_type)).col_vals_gt(columns="id", value=0))
    validation = validation.interrogate()

    assert not any(vi.eval_error for vi in validation.validation_info)

    sundered_pass = validation.get_sundered_data(type="pass")
    sundered_fail = validation.get_sundered_data(type="fail")

    assert type(sundered_pass) is type(_sunder_tbl(tbl_type))
    assert _sorted_ids(sundered_pass) == expected_pass
    assert _sorted_ids(sundered_fail) == sorted(set(range(1, 7)) - set(expected_pass))


def test_get_sundered_data_conjointly_lazy() -> None:
    # `conjointly()` gives an eager result for a Polars LazyFrame
    validation = (
        Validate(_SUNDER_TBL.lazy())
        .col_vals_gt(columns="id", value=1)
        .conjointly(lambda df: pl.col("id") < 6, lambda df: pl.col("g") != "r")
        .interrogate()
    )

    sundered_pass = validation.get_sundered_data(type="pass")

    assert isinstance(sundered_pass, pl.LazyFrame)
    assert _sorted_ids(sundered_pass) == [2, 3, 5]
    assert _sorted_ids(validation.get_sundered_data(type="fail")) == [1, 4, 6]


@pytest.mark.parametrize("tbl_type", ["polars", "lazy", "pandas", "duckdb", "sqlite"])
@pytest.mark.parametrize(
    "add_steps, expected_pass",
    [
        # Every row is in one of the segments (`g` is p, q, r or s), so the step covers them all
        (lambda v: v.col_vals_gt(columns="id", value=2, segments="g"), [3, 4, 5, 6]),
        # Rows outside the segments (r and s) aren't checked, so they pass
        (lambda v: v.col_vals_gt(columns="id", value=3, segments=("g", ["p", "q"])), [4, 5, 6]),
        (
            lambda v: v.col_vals_lt(columns="id", value=6).col_vals_gt(
                columns="id", value=3, segments=("g", ["p", "q"])
            ),
            [4, 5],
        ),
    ],
    ids=["all_segments", "some_segments", "after_unsegmented_step"],
)
def test_get_sundered_data_with_segments(tbl_type, add_steps, expected_pass) -> None:
    # Each segment's results only hold its own rows; they have to be matched to those rows
    validation = add_steps(Validate(_sunder_tbl(tbl_type))).interrogate()

    assert _sorted_ids(validation.get_sundered_data(type="pass")) == expected_pass
    assert _sorted_ids(validation.get_sundered_data(type="fail")) == sorted(
        set(range(1, 7)) - set(expected_pass)
    )


def test_get_sundered_data_with_segments_all_passing() -> None:
    validation = Validate(load_dataset("small_table")).col_vals_gt("d", 100, segments="f")
    validation = validation.interrogate()

    assert validation.all_passed()
    assert validation.get_sundered_data(type="pass").height == 13
    assert validation.get_sundered_data(type="fail").height == 0


def test_get_sundered_data_leaves_out_steps_with_pre() -> None:
    # `pre=` can change the rows, so its results can't be matched to the table's rows
    validation = (
        Validate(_SUNDER_TBL)
        .col_vals_gt(columns="id", value=3, pre=lambda df: df.filter(pl.col("g") != "p"))
        .col_vals_lt(columns="id", value=6)
        .interrogate()
    )

    assert _sorted_ids(validation.get_sundered_data(type="pass")) == [1, 2, 3, 4, 5]
    assert _sorted_ids(validation.get_sundered_data(type="fail")) == [6]


def test_get_sundered_data_many_steps_sqlite() -> None:
    # The query mustn't nest more deeply with every step: SQLite before 3.46 can't parse it
    validation = Validate(_sunder_tbl("sqlite"))
    for value in range(2, 14):
        validation = validation.col_vals_gt(columns="id", value=value % 3)
    validation = validation.interrogate()

    assert _sorted_ids(validation.get_sundered_data(type="pass")) == [3, 4, 5, 6]
    assert _sorted_ids(validation.get_sundered_data(type="fail")) == [1, 2]


@pytest.mark.parametrize("tbl_type", ["polars", "lazy", "pandas", "duckdb", "sqlite"])
def test_get_sundered_data_includes_rows_complete(tbl_type) -> None:
    # The row with `id` 5 has a missing `isbn`
    validation = Validate(_sunder_tbl(tbl_type)).rows_complete().interrogate()

    assert _sorted_ids(validation.get_sundered_data(type="pass")) == [1, 2, 3, 4, 6]
    assert _sorted_ids(validation.get_sundered_data(type="fail")) == [5]


# A table with groups of rows that share a `key`: rows 2 and 3 (one of them with a missing
# `version`), rows 4 and 5 (a missing `key`), rows 6, 7 and 8 (rows 6 and 8 tie on `version`), and
# rows 9 and 10 (both missing `version`). `rid` is the first column, so that a database table's
# row order (by its values) is the same as the row order
_DUP_TBL = pl.DataFrame(
    {
        "rid": list(range(1, 11)),
        "key": [1, 2, 2, None, None, 3, 3, 3, 4, 4],
        "version": [1, None, 5, 1, 2, 7, None, 7, None, None],
        "amount": [1.0, -1.0, 2.0, 3.0, None, 9.0, 5.0, 6.0, 7.0, 8.0],
        "g": ["a", "a", "b", "a", "a", "b", "b", "b", "a", "b"],
    }
)

_ROW_TBL_TYPES = ["polars", "lazy", "pandas", "duckdb", "sqlite", "pyspark"]


def _dup_tbl(tbl_type: str, tbl: pl.DataFrame = _DUP_TBL):
    if tbl_type == "polars":
        return tbl
    if tbl_type == "lazy":
        return tbl.lazy()
    if tbl_type == "pandas":
        return tbl.to_pandas()
    if tbl_type == "duckdb":
        return ibis.memtable(tbl)
    if tbl_type == "sqlite":
        return ibis.sqlite.connect().create_table("dup_tbl", tbl.to_pandas())
    if not PYSPARK_AVAILABLE:
        pytest.skip("PySpark not available")
    spark_types = {pl.Int64: "long", pl.Float64: "double", pl.String: "string"}
    schema = ", ".join(f"{name} {spark_types[dtype]}" for name, dtype in tbl.schema.items())
    return get_spark_session().createDataFrame(tbl.rows(), schema=schema)


def _as_polars(tbl) -> pl.DataFrame:
    if isinstance(tbl, pl.DataFrame):
        return tbl
    if isinstance(tbl, pl.LazyFrame):
        return tbl.collect()
    if isinstance(tbl, pd.DataFrame):
        return pl.from_pandas(tbl)
    if hasattr(tbl, "toPandas"):
        return pl.from_pandas(tbl.toPandas())
    return tbl.to_polars()


def _rids(tbl) -> list[int]:
    return sorted(_as_polars(tbl)["rid"].to_list())


@pytest.mark.parametrize("tbl_type", _ROW_TBL_TYPES)
@pytest.mark.parametrize(
    "duplicates, order_by, expected_pass",
    [
        # One copy of each group passes: the first or last in row order, or by `version`
        ("keep_first", None, [1, 2, 4, 6, 9]),
        ("keep_last", None, [1, 3, 5, 8, 10]),
        # A missing `version` is never preferred (row 3 is kept over row 2 either way), unless
        # every copy is missing it (rows 9 and 10); ties are broken by row order (rows 6 and 8)
        ("keep_first", "version", [1, 3, 4, 6, 9]),
        ("keep_last", "version", [1, 3, 5, 8, 10]),
        # Rows 6 and 8 tie on `version`, so `amount` decides
        ("keep_first", ["version", "amount"], [1, 3, 4, 8, 9]),
        # Every copy fails, as in the step itself
        ("flag_all", None, [1]),
        # The step isn't used
        (None, None, list(range(1, 11))),
    ],
)
def test_get_sundered_data_rows_distinct(tbl_type, duplicates, order_by, expected_pass) -> None:
    validation = Validate(_dup_tbl(tbl_type)).rows_distinct(columns_subset="key").interrogate()

    sundered_pass = validation.get_sundered_data(
        type="pass", duplicates=duplicates, duplicates_order_by=order_by
    )
    sundered_fail = validation.get_sundered_data(
        type="fail", duplicates=duplicates, duplicates_order_by=order_by
    )

    assert type(sundered_pass) is type(_dup_tbl(tbl_type))
    assert _rids(sundered_pass) == expected_pass
    assert _rids(sundered_fail) == sorted(set(range(1, 11)) - set(expected_pass))


def test_get_sundered_data_rows_distinct_default() -> None:
    # By default, `rows_distinct()` steps aren't used for sundering (as before)
    validation = Validate(_DUP_TBL).rows_distinct(columns_subset="key").interrogate()

    assert _rids(validation.get_sundered_data(type="pass")) == list(range(1, 11))


@pytest.mark.parametrize("tbl_type", _ROW_TBL_TYPES)
def test_get_sundered_data_rows_distinct_with_segments(tbl_type) -> None:
    # Copies are only duplicates within a segment: keys 2 and 4 occur once in each of `a` and `b`
    validation = (
        Validate(_dup_tbl(tbl_type)).rows_distinct(columns_subset="key", segments="g").interrogate()
    )

    sundered_pass = validation.get_sundered_data(type="pass", duplicates="keep_last")

    assert _rids(sundered_pass) == [1, 2, 3, 5, 8, 9, 10]


@pytest.mark.parametrize("tbl_type", _ROW_TBL_TYPES)
def test_get_sundered_data_rows_distinct_all_columns(tbl_type) -> None:
    # Without `columns_subset=`, rows are duplicates if all of their values are the same
    tbl = pl.DataFrame({"rid": [1, 1, 2, 3, 3, 3], "x": [1.0, 1.0, 2.0, 3.0, 3.0, None]})
    validation = Validate(_dup_tbl(tbl_type, tbl)).rows_distinct().interrogate()

    assert _rids(validation.get_sundered_data(type="pass", duplicates="keep_first")) == [1, 2, 3, 3]
    assert _rids(validation.get_sundered_data(type="fail", duplicates="keep_first")) == [1, 3]


@pytest.mark.parametrize(
    "duplicates, order_by, message",
    [
        ("keep_all", None, "must be one of"),
        ("flag_all", "version", "can only be used with"),
        (None, "version", "can only be used with"),
        ("keep_last", ["version", "updated_at"], "'updated_at' aren't in the target table"),
    ],
)
def test_row_results_bad_duplicates_args(duplicates, order_by, message) -> None:
    validation = Validate(_DUP_TBL).rows_distinct(columns_subset="key").interrogate()

    with pytest.raises(ValueError, match=message):
        validation.get_sundered_data(duplicates=duplicates, duplicates_order_by=order_by)
    with pytest.raises(ValueError, match=message):
        validation.get_row_flags(duplicates=duplicates, duplicates_order_by=order_by)


@pytest.mark.parametrize("method", ["get_sundered_data", "get_row_flags"])
def test_row_results_need_tbl_checked(method) -> None:
    not_interrogated = Validate(_DUP_TBL).col_vals_gt(columns="amount", value=0)
    not_collected = (
        Validate(_DUP_TBL)
        .col_vals_gt(columns="amount", value=0)
        .interrogate(collect_tbl_checked=False)
    )

    with pytest.raises(ValueError, match="no results yet"):
        getattr(not_interrogated, method)()
    with pytest.raises(ValueError, match="row-level results of step 1 aren't available"):
        getattr(not_collected, method)()


@pytest.mark.parametrize("tbl_type", _ROW_TBL_TYPES)
def test_get_row_flags(tbl_type) -> None:
    validation = (
        Validate(_dup_tbl(tbl_type))
        .col_vals_gt(columns="amount", value=0)
        .col_exists(columns="key")
        .rows_complete()
        .rows_distinct(columns_subset="key")
        .interrogate()
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        flags = validation.get_row_flags()

    assert type(flags) is type(_dup_tbl(tbl_type))

    flags = _as_polars(flags).sort("rid")

    # The table's columns come first, then a flag for each row-level step (step 2 isn't one)
    assert flags.columns == [
        *_DUP_TBL.columns,
        "pb_failed_1_",
        "pb_failed_3_",
        "pb_failed_4_",
        "pb_n_failed_",
        "pb_row_score_",
    ]
    assert_frame_equal(flags.select(_DUP_TBL.columns), _DUP_TBL, check_dtypes=False)

    # Missing values fail `col_vals_gt()`, and the first copy of each duplicate isn't flagged
    failed_1 = [False, True, False, False, True, False, False, False, False, False]
    failed_3 = [False, True, False, True, True, False, True, False, True, True]
    failed_4 = [False, False, True, False, True, False, True, True, False, True]
    assert flags["pb_failed_1_"].to_list() == failed_1
    assert flags["pb_failed_3_"].to_list() == failed_3
    assert flags["pb_failed_4_"].to_list() == failed_4

    n_failed = [a + b + c for a, b, c in zip(failed_1, failed_3, failed_4)]
    assert flags["pb_n_failed_"].to_list() == n_failed
    assert flags["pb_row_score_"].to_list() == pytest.approx([1 - n / 3 for n in n_failed])

    # The rows with no flags are the rows that sundering with the same policy says passed
    sundered_pass = validation.get_sundered_data(type="pass", duplicates="keep_first")
    assert _rids(sundered_pass) == flags.filter(pl.col("pb_n_failed_") == 0)["rid"].to_list()


@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "duckdb"])
@pytest.mark.parametrize(
    "duplicates, order_by, expected",
    [
        ("keep_first", None, [3, 5, 7, 8, 10]),
        ("keep_last", "version", [2, 4, 6, 7, 9]),
        ("flag_all", None, [2, 3, 4, 5, 6, 7, 8, 9, 10]),
    ],
)
def test_get_row_flags_duplicates(tbl_type, duplicates, order_by, expected) -> None:
    validation = Validate(_dup_tbl(tbl_type)).rows_distinct(columns_subset="key").interrogate()

    flags = _as_polars(
        validation.get_row_flags(duplicates=duplicates, duplicates_order_by=order_by)
    )

    assert sorted(flags.filter(pl.col("pb_failed_1_"))["rid"].to_list()) == expected


@pytest.mark.parametrize("tbl_type", _ROW_TBL_TYPES)
def test_get_row_flags_with_segments(tbl_type) -> None:
    # Each segment is a step of its own; rows outside the segments (`g` is `b`) aren't checked by
    # them, so they aren't flagged, and those that no step checked have no score
    validation = (
        Validate(_dup_tbl(tbl_type))
        .col_vals_gt(columns="amount", value=2, segments=("g", ["a"]))
        .col_vals_lt(columns="amount", value=8, segments=("g", ["b"]))
        .interrogate()
    )

    flags = _as_polars(validation.get_row_flags()).sort("rid")

    assert flags.columns[-4:] == ["pb_failed_1_", "pb_failed_2_", "pb_n_failed_", "pb_row_score_"]

    in_a = [g == "a" for g in _DUP_TBL["g"]]
    failed_a = [a and not (x is not None and x > 2) for a, x in zip(in_a, _DUP_TBL["amount"])]
    failed_b = [not a and not (x is not None and x < 8) for a, x in zip(in_a, _DUP_TBL["amount"])]

    assert flags["pb_failed_1_"].to_list() == failed_a
    assert flags["pb_failed_2_"].to_list() == failed_b
    assert flags["pb_row_score_"].to_list() == [
        0.0 if fa or fb else 1.0 for fa, fb in zip(failed_a, failed_b)
    ]


def test_get_row_flags_unchecked_rows_have_no_score() -> None:
    validation = (
        Validate(_DUP_TBL)
        .col_vals_gt(columns="amount", value=2, segments=("g", ["a"]))
        .interrogate()
    )

    flags = validation.get_row_flags().sort("rid")

    in_a = [g == "a" for g in _DUP_TBL["g"]]
    assert [s is None for s in flags["pb_row_score_"]] == [not a for a in in_a]
    assert flags.filter(~pl.Series(in_a))["pb_n_failed_"].to_list() == [0, 0, 0, 0, 0]


def test_get_row_flags_dimension_weights(monkeypatch) -> None:
    validation = (
        Validate(_DUP_TBL)
        .col_vals_gt(columns="amount", value=0, dimension="validity")
        .rows_complete(dimension="completeness")
        .interrogate()
    )

    def scores(weights):
        monkeypatch.setattr(global_config, "dimension_weights", weights)
        return validation.get_row_flags().sort("rid")["pb_row_score_"].to_list()

    # Rows 2 and 5 fail both steps, row 3 passes both, and row 4 fails only step 2
    assert scores(None)[1:5] == [0.0, 1.0, 0.5, 0.0]
    assert scores({"validity": 3.0})[1:5] == pytest.approx([0.0, 1.0, 0.75, 0.0])

    # A weight of zero leaves a dimension out, and a negative weight counts as zero
    assert scores({"completeness": -1.0})[1:5] == [0.0, 1.0, 1.0, 0.0]

    # With every check weighted zero, no row has a score
    assert scores({"validity": 0.0, "completeness": 0.0}) == [None] * 10


def test_get_row_flags_warns_about_skipped_steps() -> None:
    validation = (
        Validate(_DUP_TBL)
        .col_vals_gt(columns="amount", value=0, pre=lambda df: df.head(5))
        .col_vals_gt(columns="not_a_column", value=0)
        .rows_distinct(columns_subset="key")
        .col_vals_lt(columns="amount", value=100, active=False)
        .col_vals_lt(columns="amount", value=8)
        .interrogate()
    )

    with pytest.warns(UserWarning) as record:
        flags = validation.get_row_flags(duplicates=None)

    # Inactive steps (step 4) are left out without a warning
    [message] = [str(w.message) for w in record if "flag columns" in str(w.message)]
    assert "step 1: it uses `pre=` without `pb.row_preserving()`" in message
    assert "step 2: it couldn't be evaluated" in message
    assert "step 3: no `duplicates=` policy was given" in message
    assert "step 4" not in message

    assert [c for c in flags.columns if c.startswith("pb_")] == [
        "pb_failed_5_",
        "pb_n_failed_",
        "pb_row_score_",
    ]


@pytest.mark.parametrize("tbl_type", ["polars", "lazy", "pandas", "duckdb", "sqlite"])
@pytest.mark.parametrize("with_steps", [False, True])
def test_get_row_flags_no_row_level_steps(tbl_type, with_steps) -> None:
    validation = Validate(_dup_tbl(tbl_type))
    if with_steps:
        validation = validation.col_exists(columns="key").row_count_match(count=10)
    validation = validation.interrogate()

    flags = _as_polars(validation.get_row_flags())

    assert flags.columns == [*_DUP_TBL.columns, "pb_n_failed_", "pb_row_score_"]
    assert flags["pb_n_failed_"].to_list() == [0] * 10
    assert flags["pb_row_score_"].null_count() == 10


def test_get_row_flags_keeps_row_order() -> None:
    tbl = pl.DataFrame({"x": [5, 1, 4, 1, 3], "y": [10, 20, 30, 40, 50]})

    for data in [tbl, tbl.lazy(), tbl.to_pandas()]:
        validation = Validate(data).col_vals_gt(columns="y", value=25).interrogate()
        flags = _as_polars(validation.get_row_flags())

        assert flags["y"].to_list() == [10, 20, 30, 40, 50]
        assert flags["pb_failed_1_"].to_list() == [True, True, False, False, False]


def test_get_row_flags_many_steps_sqlite() -> None:
    # The query mustn't nest more deeply with every step: SQLite before 3.46 can't parse it
    validation = Validate(_dup_tbl("sqlite"))
    for value in range(2, 14):
        validation = validation.col_vals_gt(columns="rid", value=value % 3)
    validation = validation.interrogate()

    flags = _as_polars(validation.get_row_flags()).sort("rid")

    assert flags["pb_n_failed_"].to_list() == [8, 4] + [0] * 8


def _many_steps_validation(data) -> Validate:
    validation = Validate(data)
    for k in range(12):
        # (the steps all differ, since a query that repeats a step can reuse its subquery)
        validation = (
            validation.col_vals_gt(columns="rid", value=k)
            .col_vals_gt(
                columns="amount",
                value=k / 4,
                pre=pb.row_preserving(lambda dfn, k=k: dfn.filter(nw.col("rid") > k // 2)),
            )
            .rows_distinct(columns_subset="key", segments=("g", ["a", "b"][k % 2]))
            .rows_distinct(
                columns_subset="key",
                pre=pb.row_preserving(lambda dfn, k=k: dfn.filter(nw.col("rid") != k)),
            )
        )
    return validation.interrogate()


def test_row_results_many_different_steps_sqlite() -> None:
    # Different steps (including those with `pre=` and those keeping one copy of each duplicate)
    # mustn't make the query nest more deeply either
    validation = _many_steps_validation(_dup_tbl("sqlite"))
    expected = _many_steps_validation(_DUP_TBL)

    def flags(v):
        return _as_polars(
            v.get_row_flags(duplicates="keep_last", duplicates_order_by="version")
        ).sort("rid")

    assert flags(validation).equals(flags(expected))
    for type in ("pass", "fail"):
        assert _rids(validation.get_sundered_data(type=type, duplicates="keep_first")) == _rids(
            expected.get_sundered_data(type=type, duplicates="keep_first")
        )


def test_row_results_of_row_flags_sqlite() -> None:
    # The steps' queries are named in the query for the flags, so validating the flags again (with
    # steps of the same number) mustn't name two queries the same
    flags = (
        Validate(_dup_tbl("sqlite"))
        .col_vals_gt(columns="amount", value=0)
        .rows_distinct(columns_subset="key")
        .interrogate()
        .get_row_flags()
    )
    validation = (
        Validate(flags)
        .col_vals_gt(columns="amount", value=2)
        .col_vals_eq(columns="pb_n_failed_", value=0)
        .interrogate()
    )

    assert _flagged_rids(validation.get_row_flags(), 1) == [1, 2, 3, 5]
    assert _flagged_rids(validation.get_row_flags(), 2) == [2, 3, 5, 7, 8, 10]
    assert _rids(validation.get_sundered_data(type="pass")) == [4, 6, 9]


def _rp_paid_rows(df):
    return df.filter(pl.col("g") == "a")


def _flagged_rids(flags, step: int) -> list[int]:
    flags = _as_polars(flags)
    return sorted(flags.filter(pl.col(f"pb_failed_{step}_"))["rid"].to_list())


@pytest.mark.parametrize("tbl_type", _ROW_TBL_TYPES)
def test_row_preserving_pre_in_flags_and_sundering(tbl_type) -> None:
    validation = (
        Validate(_dup_tbl(tbl_type))
        # Filters the rows: rows 2 and 5 of group "a" fail (row 5's amount is missing)
        .col_vals_gt(
            columns="amount",
            value=0,
            pre=pb.row_preserving(lambda dfn: dfn.filter(nw.col("g") == "a")),
        )
        # Changes values: rows 6 and 10 fail (and row 5, with its missing amount)
        .col_vals_lt(
            columns="amount",
            value=9,
            pre=pb.row_preserving(lambda dfn: dfn.with_columns(nw.col("amount") + 1)),
        )
        # Reorders the rows, in two segments: in "a" rows 1, 2, and 5 fail; in "b" row 3 fails
        .col_vals_gt(
            columns="amount",
            value=2,
            pre=pb.row_preserving(lambda dfn: dfn.sort("amount", descending=True)),
            segments="g",
        )
        # Duplicated keys in group "b" (rows 6, 7, and 8): the first copy is kept
        .rows_distinct(
            columns_subset="key",
            pre=pb.row_preserving(lambda dfn: dfn.filter(nw.col("g") == "b")),
        )
        .interrogate()
    )

    assert [v.i for v in validation.validation_info] == [1, 2, 3, 4, 5]
    assert all(not v.eval_error for v in validation.validation_info)
    assert validation.n_failed() == {1: 2, 2: 3, 3: 3, 4: 1, 5: 3}

    flags = validation.get_row_flags()

    # The table's own columns come back without the row numbers given to `pre=`
    assert [c for c in _as_polars(flags).columns if not c.startswith("pb_")] == [
        "rid",
        "key",
        "version",
        "amount",
        "g",
    ]
    assert _flagged_rids(flags, 1) == [2, 5]
    assert _flagged_rids(flags, 2) == [5, 6, 10]
    assert _flagged_rids(flags, 3) == [1, 2, 5]
    assert _flagged_rids(flags, 4) == [3]
    assert _flagged_rids(flags, 5) == [7, 8]

    # Rows that `pre=` filtered out weren't checked, so they don't lower the row score
    scores = dict(_as_polars(flags).select("rid", "pb_row_score_").rows())
    assert scores[4] == 1.0
    assert scores[1] == pytest.approx(2 / 3)

    assert _rids(validation.get_sundered_data(type="pass", duplicates="keep_first")) == [4, 9]
    # Without a `duplicates=` policy, the `rows_distinct()` step isn't used
    assert _rids(validation.get_sundered_data(type="pass")) == [4, 7, 8, 9]
    assert _rids(validation.get_sundered_data(type="fail")) == [1, 2, 3, 5, 6, 10]


def test_row_preserving_pre_with_native_and_named_functions() -> None:
    for data, pre in [
        (_DUP_TBL, _rp_paid_rows),
        (_DUP_TBL.lazy(), _rp_paid_rows),
        (_DUP_TBL.to_pandas(), lambda df: df[df["g"] == "a"]),
    ]:
        validation = (
            Validate(data)
            .col_vals_gt(columns="amount", value=0, pre=pb.row_preserving(pre))
            .interrogate()
        )

        assert _flagged_rids(validation.get_row_flags(), 1) == [2, 5]


def test_row_preserving_pre_notes_and_columns() -> None:
    validation = (
        Validate(_DUP_TBL)
        .col_vals_not_null(
            columns=pb.everything(),
            pre=pb.row_preserving(lambda dfn: dfn.filter(nw.col("g") == "a")),
        )
        .col_vals_gt(
            columns="amount",
            value=0,
            pre=pb.row_preserving(lambda dfn: dfn.filter(nw.col("g") == "a")),
            segments="g",
        )
        .col_count_match(count=5, pre=pb.row_preserving(lambda df: df))
        .interrogate()
    )

    # The row number column isn't one of the columns that a column selector or segment sees, nor
    # one of the columns counted
    assert [v.column for v in validation.validation_info[:5]] == [
        "rid",
        "key",
        "version",
        "amount",
        "g",
    ]
    assert validation.validation_info[5].segments == ("g", "a")
    assert len(validation.validation_info) == 7
    assert validation.validation_info[6].all_passed
    assert (
        validation.validation_info[0].notes["pre_applied"]["text"]
        == "Precondition applied: table dimensions [10 rows, 5 columns] → [5 rows, 5 columns]."
    )
    assert validation.validation_info[6].notes["pre_applied"]["text"] == (
        "Precondition applied: no table dimension change."
    )


@pytest.mark.parametrize(
    "pre, problem",
    [
        (lambda df: df.select("rid", "amount"), "has no `pb_index_` column"),
        (lambda df: pl.concat([df, df]), "has repeated values"),
        (
            lambda df: df.join(pl.DataFrame({"g": ["a", "a"]}), on="g"),
            "has repeated values",
        ),
        (lambda df: df.with_columns(pl.col("pb_index_") + 100), "values that aren't row numbers"),
        (lambda df: df.with_columns(pl.col("pb_index_") - 1), "values that aren't row numbers"),
        (
            lambda df: df.with_columns(pl.col("pb_index_").cast(pl.String)),
            "changed the `pb_index_` column to String",
        ),
        (
            lambda df: df.with_columns(pl.lit(None, dtype=pl.UInt32).alias("pb_index_")),
            "has missing values",
        ),
        (
            lambda df: df.group_by("g").agg(pl.col("amount").sum()),
            "has no `pb_index_` column",
        ),
    ],
)
def test_row_preserving_pre_violations_raise(pre, problem) -> None:
    validation = (
        Validate(_DUP_TBL)
        .col_vals_gt(columns="rid", value=0)
        .col_vals_gt(columns="amount", value=0, pre=pb.row_preserving(pre))
    )

    with pytest.raises(ValueError, match=re.escape(problem)) as excinfo:
        validation.interrogate()

    assert "The `pre=` function of step 2 is marked with `pb.row_preserving()`" in str(
        excinfo.value
    )


@pytest.mark.parametrize("tbl_type", ["duckdb", "pandas"])
def test_row_preserving_pre_violations_raise_on_other_backends(tbl_type) -> None:
    validation = Validate(_dup_tbl(tbl_type)).col_vals_gt(
        columns="amount", value=0, pre=pb.row_preserving(lambda dfn: dfn.select("amount"))
    )

    with pytest.raises(ValueError, match="has no `pb_index_` column"):
        validation.interrogate()


def test_row_preserving_pre_reserved_column_and_failing_function() -> None:
    tbl = _DUP_TBL.with_columns(pb_index_=pl.col("rid"))

    with pytest.raises(ValueError, match="already has a column called `pb_index_`"):
        Validate(tbl).col_vals_gt(
            columns="amount", value=0, pre=pb.row_preserving(lambda df: df)
        ).interrogate()

    # A function that fails is an evaluation error, as for any `pre=` function
    def fails(df):
        raise RuntimeError("boom")

    validation = (
        Validate(_DUP_TBL)
        .col_vals_gt(columns="amount", value=0, pre=pb.row_preserving(fails))
        .interrogate()
    )
    assert validation.validation_info[0].eval_error

    with pytest.warns(UserWarning, match="step 1: it couldn't be evaluated"):
        validation.get_row_flags()


def test_row_preserving_pre_without_collected_results() -> None:
    validation = Validate(_DUP_TBL).col_vals_gt(
        columns="amount", value=0, pre=pb.row_preserving(_rp_paid_rows)
    )

    validation.interrogate()
    assert validation.validation_info[0].row_index_map is not None

    # Interrogating again starts afresh, and without the results there's no row index map
    validation.interrogate(collect_tbl_checked=False)
    assert validation.validation_info[0].row_index_map is None
    with pytest.raises(ValueError, match="collect_tbl_checked=True"):
        validation.get_row_flags()


def test_row_preserving_marker() -> None:
    import inspect
    import pickle

    marked = pb.row_preserving(_rp_paid_rows)

    # It behaves like the function and looks like it to `inspect`
    assert_frame_equal(marked(_DUP_TBL), _rp_paid_rows(_DUP_TBL))
    assert marked.__name__ == "_rp_paid_rows"
    assert list(inspect.signature(marked).parameters) == ["df"]
    assert "def _rp_paid_rows(df):" in inspect.getsource(marked)
    assert list(inspect.signature(pb.row_preserving(lambda dfn: dfn)).parameters) == ["dfn"]
    assert pb.row_preserving(lambda df: df).__name__ == "<lambda>"
    assert repr(marked).startswith("row_preserving(<function _rp_paid_rows")

    # Marking twice changes nothing
    assert pb.row_preserving(marked) is marked

    # It can be pickled when the function can
    restored = pickle.loads(pickle.dumps(marked))
    assert restored.__wrapped__ is _rp_paid_rows

    with pytest.raises(TypeError, match="needs a function"):
        pb.row_preserving("not a function")


def test_row_preserving_pre_unmarked_and_marked_reports() -> None:
    validation = (
        Validate(_DUP_TBL)
        .col_vals_gt(columns="amount", value=0, pre=_rp_paid_rows)
        .col_vals_gt(columns="amount", value=0, pre=pb.row_preserving(_rp_paid_rows))
        .interrogate()
    )

    # Both steps check the same rows
    assert validation.n_failed() == {1: 2, 2: 2}

    report = json.loads(validation.get_json_report())
    assert report[0]["pre"] == report[1]["pre"]
    validation.get_tabular_report()

    with pytest.warns(
        UserWarning, match="step 1: it uses `pre=` without `pb.row_preserving\\(\\)`"
    ):
        flags = validation.get_row_flags()
    assert [c for c in flags.columns if c.startswith("pb_failed")] == ["pb_failed_2_"]


def test_row_preserving_pre_in_yaml() -> None:
    from pointblank.yaml import YAMLValidationError, yaml_interrogate

    config = """
    tbl: small_table
    steps:
      - col_vals_gt:
          columns: d
          value: 1000
          pre: |
            pb.row_preserving(lambda df: df.filter(pl.col("f") == "high"))
    """

    validation = yaml_interrogate(config, allow_python=True)
    flags = validation.get_row_flags()
    assert flags.filter(pl.col("pb_failed_1_"))["f"].to_list() == ["high"] * 3

    # The function is Python code, so it needs `allow_python=True` as before
    with pytest.raises(YAMLValidationError, match="allow_python=True"):
        yaml_interrogate(config)


def test_col_vals_within_spec_checksum_on_lazyframe() -> None:
    # The checksum specs collect a LazyFrame to check its values, and give a LazyFrame back
    results = {}
    for label, data in [("eager", _SUNDER_TBL), ("lazy", _SUNDER_TBL.lazy())]:
        validation = Validate(data).col_vals_within_spec(columns="isbn", spec="isbn").interrogate()
        results[label] = validation

    lazy_info = results["lazy"].validation_info[0]
    assert not lazy_info.eval_error
    assert isinstance(lazy_info.tbl_checked, pl.LazyFrame)
    assert results["lazy"].n_passed(i=1, scalar=True) == 3
    assert results["lazy"].n_failed(i=1, scalar=True) == 3
    assert_frame_equal(
        lazy_info.tbl_checked.collect(), results["eager"].validation_info[0].tbl_checked
    )


@pytest.mark.parametrize(
    "spec, valid, invalid",
    [
        ("isbn", "978-0-306-40615-7", "978-0-306-40615-8"),
        ("isbn-10", "0-306-40615-2", "0-306-40615-3"),
        ("isbn-13", "978-0-306-40615-7", "978-0-306-40615-8"),
        ("vin", "1HGCM82633A004352", "1HGCM82633A004353"),
        ("credit_card", "4111 1111 1111 1111", "4111 1111 1111 1112"),
        ("iban[DE]", "DE89370400440532013000", "DE88370400440532013000"),
        ("postal_code[US]", "90210", "9021"),
    ],
)
@pytest.mark.parametrize("dictionary", [False, True])
def test_col_vals_within_spec_checksum_on_pyarrow(spec, valid, invalid, dictionary) -> None:
    column = pa.chunked_array([[valid, None], [invalid]], type=pa.string())
    tbl = pa.table({"x": column.dictionary_encode() if dictionary else column})

    validation = (
        Validate(tbl)
        .col_vals_within_spec(columns="x", spec=spec)
        .col_vals_within_spec(columns="x", spec=spec, na_pass=True)
        .interrogate()
    )

    assert validation.n_passed() == {1: 1, 2: 2}
    assert validation.get_data_extracts(i=2, frame=True)["x"].to_pylist() == [invalid]
    assert tbl.column_names == ["x"]


def test_get_data_extracts_lazy_row_numbers() -> None:
    # Row numbers must follow the table's row order, not the sort order of its first column
    tbl = pl.DataFrame({"x": [5, 1, 4, 1, 3], "y": [10, 20, 30, 40, 50]})

    extracts = {}
    for label, data in [("eager", tbl), ("lazy", tbl.lazy())]:
        validation = Validate(data).col_vals_gt(columns="y", value=25).interrogate()
        extract = validation.get_data_extracts(i=1, frame=True)
        extracts[label] = extract.collect() if isinstance(extract, pl.LazyFrame) else extract

    assert extracts["lazy"].rows() == [(1, 5, 10), (2, 1, 20)]
    assert_frame_equal(extracts["lazy"], extracts["eager"])


def _table_with_a_bad_number(backend: str):
    tbl = pl.DataFrame({"a": [1, -2, 3], "s": ["1", "x", "3"]})
    if backend == "duckdb":
        return ibis.duckdb.connect().create_table("tbl", tbl.to_arrow())
    return tbl.lazy()


@pytest.mark.parametrize("backend", ["polars_lazy", "duckdb"])
def test_extract_that_cannot_be_collected_is_left_out(backend) -> None:
    # On a lazy table, a cast in `pre=` of a column that the step doesn't check is only done when
    # the extract (which has every column) is collected; before, the error escaped `interrogate()`
    def pre(tbl):
        if backend == "duckdb":
            return tbl.mutate(n=tbl.s.cast("int64"))
        return tbl.with_columns(n=pl.col("s").cast(pl.Int64))

    validation = (
        Validate(_table_with_a_bad_number(backend))
        .col_vals_gt(columns="a", value=0, pre=pre)
        .col_vals_not_null(columns="a")
        .interrogate()
    )

    step = validation.validation_info[0]
    assert (step.eval_error, step.n_passed, step.n_failed) == (None, 2, 1)
    assert step.extract is None
    assert (
        "The extract of the failing rows couldn't be collected"
        in (step.notes["extract_error"]["text"])
    )
    assert validation.n_passed(i=2, scalar=True) == 3
    assert validation.get_tabular_report() is not None
    with pytest.raises(ValueError, match="needs the rows that failed. The extract of the failing"):
        validation.get_step_report(i=1)


@pytest.mark.parametrize("tbl_fixture", ["tbl_pd", "tbl_pl"])
def test_get_sundered_data_empty_frame(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    # Remove all rows from the table
    tbl = tbl.head(0)

    validation = Validate(tbl).col_exists(columns="z").interrogate()

    sundered_data_pass = validation.get_sundered_data(type="pass")
    sundered_data_fail = validation.get_sundered_data(type="fail")

    # Check properties of the passed data piece
    assert len(nw.from_native(sundered_data_pass).rows()) == 0
    assert len(nw.from_native(sundered_data_pass).columns) == 3
    assert nw.from_native(sundered_data_pass).columns == ["x", "y", "z"]

    # Check properties of the failed data piece
    assert len(nw.from_native(sundered_data_fail).rows()) == 0
    assert len(nw.from_native(sundered_data_fail).columns) == 3
    assert nw.from_native(sundered_data_fail).columns == ["x", "y", "z"]


@pytest.mark.parametrize("tbl_fixture", ["tbl_pd", "tbl_pl"])
def test_get_sundered_data_no_validation_steps(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    validation = Validate(tbl).interrogate()

    sundered_data_pass = validation.get_sundered_data(type="pass")
    sundered_data_fail = validation.get_sundered_data(type="fail")

    # Check properties of the passed data piece
    assert len(nw.from_native(sundered_data_pass).rows()) == 4
    assert len(nw.from_native(sundered_data_pass).columns) == 3
    assert nw.from_native(sundered_data_pass).columns == ["x", "y", "z"]

    # Check properties of the failed data piece
    assert len(nw.from_native(sundered_data_fail).rows()) == 0
    assert len(nw.from_native(sundered_data_fail).columns) == 3
    assert nw.from_native(sundered_data_fail).columns == ["x", "y", "z"]


@pytest.mark.parametrize("tbl_fixture", ["tbl_pd", "tbl_pl"])
def test_get_sundered_data_mix_of_step_types(request, tbl_fixture) -> None:
    tbl = request.getfixturevalue(tbl_fixture)

    # This sundering from this validation will effectively be the same as in the
    # `test_get_sundered_data()` test; steps 3 and 4 are not included in the sundering process:
    # - step 3 is not included because it is not row-based (it checks for a column's existence)
    # - step 4 is not included because it is inactive (if active, it would have failed all rows)
    # - the remaining steps are row-based the parameters of the steps are the same as in the
    #   `test_get_sundered_data()` test
    validation = (
        Validate(tbl)
        .col_vals_eq(columns="z", value=8)
        .col_vals_gt(columns="y", value=4)
        .col_exists(columns="z")  # <- this step is not row-based so not included when sundering
        .col_vals_eq(columns="z", value=7, active=False)  # <- this step is inactive so not included
        .col_vals_lt(columns="x", value=4)
        .interrogate()
    )

    sundered_data_pass = validation.get_sundered_data(type="pass")
    sundered_data_fail = validation.get_sundered_data(type="fail")

    # Check properties of the passed data piece
    assert isinstance(sundered_data_pass, pd.DataFrame if tbl_fixture == "tbl_pd" else pl.DataFrame)
    assert isinstance(sundered_data_fail, pd.DataFrame if tbl_fixture == "tbl_pd" else pl.DataFrame)

    # Check properties of the passed data piece
    assert len(nw.from_native(sundered_data_pass).rows()) == 2
    assert len(nw.from_native(sundered_data_pass).columns) == 3
    assert nw.from_native(sundered_data_pass).columns == ["x", "y", "z"]

    # Check the rows of the passed data piece
    passed_data_rows = nw.from_native(sundered_data_pass).rows()

    assert passed_data_rows[0] == (2, 5, 8)
    assert passed_data_rows[1] == (3, 6, 8)

    # Check properties of the failed data piece
    assert len(nw.from_native(sundered_data_fail).rows()) == 2
    assert len(nw.from_native(sundered_data_fail).columns) == 3
    assert nw.from_native(sundered_data_fail).columns == ["x", "y", "z"]

    # Check the rows of the failed data piece
    failed_data_rows = nw.from_native(sundered_data_fail).rows()

    assert failed_data_rows[0] == (1, 4, 8)
    assert failed_data_rows[1] == (4, 7, 8)


def test_comprehensive_validation_report_html_snap(snapshot, monkeypatch) -> None:
    # Expression source capture needs Python 3.11+; pin it so the snapshot is version-independent
    monkeypatch.setattr(
        "pointblank.validate._get_caller_arg_source",
        lambda **kwargs: 'pl.col("d") > pl.col("a")',
    )

    validation = (
        Validate(
            data=load_dataset(),
            tbl_name="small_table",
            label="Simple pointblank validation example",
            thresholds=Thresholds(warning=0.10, error=0.25, critical=0.35),
        )
        .col_vals_gt(columns="d", value=100)
        .col_vals_lt(columns="c", value=5)
        .col_vals_eq(columns="a", value=3)
        .col_vals_ne(columns="c", value=10, na_pass=True)
        .col_vals_le(columns="a", value=7)
        .col_vals_ge(columns="d", value=500, na_pass=True)
        .col_vals_between(columns="c", left=0, right=10, na_pass=True)
        .col_vals_outside(columns="a", left=8, right=9, inclusive=(False, True))
        .col_vals_eq(columns="a", value=10, active=False)
        .col_vals_ge(columns="a", value=20, pre=lambda dfn: dfn.with_columns(nw.col("a") * 20))
        .col_vals_gt(
            columns="new", value=20, pre=lambda dfn: dfn.with_columns(new=nw.col("a") * 15)
        )
        .col_vals_in_set(columns="f", set=["low", "mid", "high"])
        .col_vals_not_in_set(columns="f", set=["l", "h", "m"])
        .col_vals_null(columns="c")
        .col_vals_not_null(columns="date_time")
        .col_vals_regex(columns="b", pattern=r"[0-9]-[a-z]{3}-[0-9]{3}")
        .col_exists(columns="z")
        .col_schema_match(schema=Schema(columns=[("a", "Int64")]), complete=False, in_order=False)
        .row_count_match(count=13)
        .row_count_match(count=2, inverse=True)
        .col_count_match(count=8)
        .col_count_match(count=2, inverse=True)
        .rows_distinct()
        .rows_distinct(columns_subset=["a", "b", "c"])
        .rows_complete()
        .rows_complete(columns_subset=["a", "b", "c"])
        .col_vals_expr(expr=pl.col("d") > pl.col("a"))
        .conjointly(
            lambda df: df["d"] > df["a"],
            lambda df: df["a"] > 0,
            lambda df: df["a"] + df["d"] < 12000,
        )
        .specially(expr=lambda: [True, True])
        .interrogate()
    )

    html_str = validation.get_tabular_report().as_raw_html()

    # Strip non-deterministic content (timestamps, durations, footers)
    edited_report_html_str = _strip_report_nondeterminism(html_str)

    # Use the snapshot fixture to create and save the snapshot
    snapshot.assert_match(edited_report_html_str, "comprehensive_validation_report.html")


@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "duckdb"])
def test_validation_report_segments_html(snapshot, tbl_type) -> None:
    validation = (
        Validate(
            data=load_dataset(dataset="game_revenue", tbl_type=tbl_type),
            tbl_name="game_revenue",
            label="Validation with segments",
            thresholds=Thresholds(warning=1, error=2),
        )
        .col_vals_ge(columns="item_revenue", value=0.75, segments="item_type")
        .col_vals_gt(
            columns="session_duration", value=1, segments=("acquisition", ["google", "organic"])
        )
        .col_vals_in_set(
            columns="acquisition", set=["google", "organic"], segments=("country", "Norway")
        )
        .rows_distinct()
        .col_vals_lt(
            columns="item_revenue",
            value=200,
            segments=[("acquisition", "google"), ("country", "Germany")],
        )
        .col_vals_gt(
            columns="start_day",
            value="2015-01-01",
            segments=["item_type", ("item_name", ["gold7", "gems3"])],
        )
        .interrogate()
    )

    html_str = validation.get_tabular_report().as_raw_html()

    # Strip non-deterministic content (timestamps, durations, footers)
    edited_report_html_str = _strip_report_nondeterminism(html_str)

    # Use the snapshot fixture to create and save the snapshot
    snapshot.assert_match(edited_report_html_str, "validation_report_segments.html")


def test_validation_report_segments_with_pre_html(snapshot) -> None:
    validation = (
        Validate(
            data=load_dataset(dataset="game_revenue", tbl_type="polars"),
            tbl_name="game_revenue",
            label="Validation with segments using `pre=`-generated column",
            thresholds=Thresholds(warning=1, error=2),
        )
        .col_vals_ge(
            columns="item_revenue",
            value=0.75,
            pre=lambda df: df.with_columns(
                segment=pl.concat_str(pl.col("acquisition"), pl.col("country"), separator="/")
            ),
            segments=[("segment", "facebook/Sweden"), ("segment", "google/France")],
        )
        .interrogate()
    )

    html_str = validation.get_tabular_report().as_raw_html()

    # Strip non-deterministic content (timestamps, durations, footers)
    edited_report_html_str = _strip_report_nondeterminism(html_str)

    # Use the snapshot fixture to create and save the snapshot
    snapshot.assert_match(edited_report_html_str, "validation_report_segments_with_pre.html")


def _report_segment_labels(validation: Validate) -> list[str]:
    html_str = validation.get_tabular_report().as_raw_html()
    return re.findall(r"SEGMENT&nbsp;&nbsp;</span></strong><span>(.*?)</span>", html_str)


@pytest.mark.parametrize(
    "segments, labels_before, labels_after",
    [
        ("f", ["f"], ["f / high", "f / low", "f / mid"]),
        (["f"], ["f"], ["f / high", "f / low", "f / mid"]),
        (("f", "high"), ["f / high"], ["f / high"]),
        (("f", ["high", "low"]), ["f / ['high', 'low']"], ["f / high", "f / low"]),
        (
            ("f", seg_group([["high"], ["low", "mid"]])),
            ["f / ['high'], ['low', 'mid']"],
            ["f / ['high']", "f / ['low', 'mid']"],
        ),
        (["f", ("a", 1)], ["f, a / 1"], ["f / high", "f / low", "f / mid", "a / 1"]),
    ],
)
def test_validation_report_segments_before_interrogation(
    segments, labels_before, labels_after
) -> None:
    validation = Validate(data=load_dataset()).col_vals_gt(
        columns="d", value=1000, segments=segments
    )

    # Before interrogation, the label shows the `segments=` spec
    assert _report_segment_labels(validation) == labels_before

    # After interrogation, each segment's step shows its column and value
    assert _report_segment_labels(validation.interrogate()) == labels_after


def test_validation_report_segments_not_evaluated() -> None:
    # A step whose segments couldn't be evaluated (here, a column that isn't in the table) keeps its
    # spec, which is shown as given
    validation = (
        Validate(data=load_dataset())
        .col_vals_gt(columns="d", value=1000, segments="z")
        .col_vals_gt(columns="d", value=1000, segments=["zz", "zzz"])
        .interrogate()
    )

    assert [step.eval_error for step in validation.validation_info] == [True, True]
    assert _report_segment_labels(validation) == ["z", "zz, zzz"]


def test_validation_report_briefs_html(snapshot) -> None:
    validation = (
        Validate(
            data=load_dataset(),
            tbl_name="small_table",
            label="Validation example with briefs",
            thresholds=Thresholds(warning=0.10, error=0.25, critical=0.35),
        )
        .col_vals_eq(columns="a", value=3)  # no brief
        .col_vals_lt(columns="c", value=5, brief=False)  # same as `brief=None` (no brief)
        .col_vals_gt(columns="d", value=100, brief=True)  # automatically generated brief
        .col_vals_le(columns="a", value=7, brief="This is a custom brief for the assertion")
        .col_vals_ge(columns="d", value=500, na_pass=True, brief="**Step** {step}: {brief}")
        .interrogate()
    )

    html_str = validation.get_tabular_report().as_raw_html()

    # Strip non-deterministic content (timestamps, durations, footers)
    edited_report_html_str = _strip_report_nondeterminism(html_str)

    # Use the snapshot fixture to create and save the snapshot
    snapshot.assert_match(edited_report_html_str, "validation_report_with_briefs.html")


def test_validation_report_briefs_global_local_html(snapshot) -> None:
    validation = (
        Validate(
            data=load_dataset(),
            tbl_name="small_table",
            label="Validation example with briefs",
            thresholds=Thresholds(warning=0.10, error=0.25, critical=0.35),
            brief="**Global Brief**: {auto}",
        )
        .col_vals_eq(columns="a", value=3)  # global brief
        .col_vals_lt(columns="c", value=5, brief=False)  # no brief (global brief cancelled)
        .col_vals_gt(columns="d", value=100, brief=True)  # local brief, default auto-generated one
        .col_vals_le(columns="a", value=7, brief="This is a custom local brief for the assertion")
        .col_vals_ge(columns="d", value=500, na_pass=True, brief="**Step** {step}: {auto}")
        .interrogate()
    )

    html_str = validation.get_tabular_report().as_raw_html()

    # Strip non-deterministic content (timestamps, durations, footers)
    edited_report_html_str = _strip_report_nondeterminism(html_str)

    # Use the snapshot fixture to create and save the snapshot
    snapshot.assert_match(edited_report_html_str, "validation_report_briefs_global_local.html")


def _report_briefs(validation: Validate) -> list[str]:
    html_str = validation.get_tabular_report().as_raw_html()
    return re.findall(
        r"font-family: 'IBM Plex Sans'; text-wrap: balance;[^>]*>(.*?)</div>", html_str, re.DOTALL
    )


def test_validation_report_briefs_before_interrogation() -> None:
    validation = (
        Validate(data=load_dataset(), brief="Step {step}: {auto}")
        .col_vals_gt(columns="d", value=1000)
        .col_vals_regex(columns="b", pattern=r"^\d-[a-z]{3}", brief="**Pattern** in {col}")
        .col_vals_in_set(columns="f", set=["low", "high"], brief=True)
        .rows_distinct()
        .col_vals_lt(columns="c", value=5, brief=False)
    )

    # The templates are filled in and the autobriefs made, as they are by `interrogate()`
    briefs = _report_briefs(validation)
    assert len(briefs) == 4
    assert not any("{" in brief for brief in briefs)
    assert (
        "Step 1: Expect that values in <code>d</code> should be &gt; <code>1000</code>" in briefs[0]
    )
    assert "<strong>Pattern</strong> in b" in briefs[1]

    assert _report_briefs(validation.interrogate()) == briefs


def test_validation_report_briefs_before_interrogation_column_selector() -> None:
    validation = Validate(data=load_dataset(), brief="Step {step}: {auto}").col_vals_gt(
        columns=starts_with("a"), value=0
    )

    # The selector's columns aren't known until interrogation, so only the step number is shown
    assert _report_briefs(validation) == ['<p style="font-size: inherit; margin: 0;">Step 1:</p>\n']

    briefs = _report_briefs(validation.interrogate())
    assert len(briefs) == 1
    assert "Step 1: Expect that values in <code>a</code>" in briefs[0]


@pytest.mark.parametrize("interrogate", [True, False])
def test_validation_report_html_not_escaped(interrogate: bool) -> None:
    # Great Tables v1.0.0 escapes unformatted cell content; the report's pre-built HTML cells
    # (and the scorecard's) must still render as markup rather than as escaped text
    validation = (
        Validate(data=load_dataset(), thresholds=Thresholds(warning=0.10))
        .col_vals_gt(columns="d", value=100)
        .col_vals_not_null(columns="c")
    )
    if interrogate:
        validation = validation.interrogate()

    report_html = validation.get_tabular_report().as_raw_html()
    assert "<svg" in report_html
    assert not re.search(r"&lt;/?(div|span|svg|title|path|g|code)\b", report_html)

    if interrogate:
        scorecard_html = validation.get_scorecard().as_raw_html()
        assert not re.search(r"&lt;/?(div|span)\b", scorecard_html)


def test_no_interrogation_validation_report_html_snap(snapshot) -> None:
    validation = (
        Validate(
            data=load_dataset(),
            tbl_name="small_table",
            label="Simple pointblank validation example",
            thresholds=Thresholds(warning=0.10, error=0.25, critical=0.35),
        )
        .col_vals_gt(columns="d", value=100)
        .col_vals_lt(columns="c", value=5)
        .col_vals_eq(columns="a", value=3)
        .col_vals_ne(columns="c", value=10, na_pass=True)
        .col_vals_le(columns="a", value=7)
        .col_vals_ge(columns="d", value=500, na_pass=True)
        .col_vals_between(columns="c", left=0, right=10, na_pass=True)
        .col_vals_outside(columns="a", left=8, right=9, inclusive=(False, True))
        .col_vals_eq(columns="a", value=10, active=False)
        .col_vals_ge(columns="a", value=20, pre=lambda dfn: dfn.with_columns(nw.col("a") * 20))
        .col_vals_gt(
            columns="new", value=20, pre=lambda dfn: dfn.with_columns(new=nw.col("a") * 15)
        )
        .col_vals_in_set(columns="f", set=["low", "mid", "high"])
        .col_vals_not_in_set(columns="f", set=["l", "h", "m"])
        .col_vals_null(columns="c")
        .col_vals_not_null(columns="date_time")
        .col_vals_regex(columns="b", pattern=r"[0-9]-[a-z]{3}-[0-9]{3}")
        .col_exists(columns="z")
    )

    html_str = validation.get_tabular_report().as_raw_html()

    # Strip non-deterministic content (timestamps, durations, footers)
    edited_report_html_str = _strip_report_nondeterminism(html_str)

    # Use the snapshot fixture to create and save the snapshot
    snapshot.assert_match(edited_report_html_str, "no_interrogation_validation_report.html")


def test_no_steps_validation_report_html_snap(snapshot) -> None:
    validation = Validate(
        data=load_dataset(),
        tbl_name="small_table",
        thresholds=Thresholds(warning=0.10, error=0.25, critical=0.35),
    )

    html_str = validation.get_tabular_report().as_raw_html()

    # Strip non-deterministic content (timestamps, durations, footers)
    edited_report_html_str = _strip_report_nondeterminism(html_str)

    # Use the snapshot fixture to create and save the snapshot
    snapshot.assert_match(edited_report_html_str, "no_steps_validation_report.html")


def test_no_steps_validation_report_html_with_interrogate() -> None:
    validation = Validate(
        data=load_dataset(),
        tbl_name="small_table",
        thresholds=Thresholds(warning=0.10, error=0.25, critical=0.35),
    )

    assert (
        validation.interrogate().get_tabular_report().as_raw_html()
        == validation.get_tabular_report().as_raw_html()
    )


def test_load_dataset() -> None:
    # Load the default dataset (`small_table`) and verify it's a Polars DataFrame
    tbl = load_dataset()

    assert isinstance(tbl, pl.DataFrame)

    # Load the default dataset (`small_table`) and verify it's a Pandas DataFrame
    tbl = load_dataset(tbl_type="pandas")

    assert isinstance(tbl, pd.DataFrame)

    # Load the `game_revenue` dataset and verify it's a Polars DataFrame
    tbl = load_dataset(dataset="game_revenue")

    assert isinstance(tbl, pl.DataFrame)

    # Load the `game_revenue` dataset and verify it's a Pandas DataFrame
    tbl = load_dataset(dataset="game_revenue", tbl_type="pandas")

    assert isinstance(tbl, pd.DataFrame)

    # Load the `nycflights` dataset and verify it's a Polars DataFrame
    tbl = load_dataset(dataset="nycflights")

    assert isinstance(tbl, pl.DataFrame)

    # Load the `nycflights` dataset and verify it's a Pandas DataFrame
    tbl = load_dataset(dataset="nycflights", tbl_type="pandas")

    assert isinstance(tbl, pd.DataFrame)


def test_load_dataset_invalid() -> None:
    # A ValueError is raised when an invalid dataset name is provided
    with pytest.raises(ValueError):
        load_dataset(dataset="invalid_dataset")

    # A ValueError is raised when an invalid table type is provided
    with pytest.raises(ValueError):
        load_dataset(tbl_type="invalid_tbl_type")


def test_load_dataset_no_pandas() -> None:
    # Mock the absence of the Pandas library
    with patch.dict(sys.modules, {"pandas": None}):
        # A ValueError is raised when `tbl_type="pandas"` and the `pandas` package is not installed
        with pytest.raises(ImportError):
            load_dataset(tbl_type="pandas")


def test_load_dataset_no_polars() -> None:
    # Mock the absence of the Polars library
    with patch.dict(sys.modules, {"polars": None}):
        # A ValueError is raised when `tbl_type="pandas"` and the `pandas` package is not installed
        with pytest.raises(ImportError):
            load_dataset(tbl_type="polars")


def test_get_data_path_csv_default() -> None:
    path = get_data_path()  # Default: small_table, csv

    assert isinstance(path, str)
    assert path.endswith(".csv")
    assert os.path.exists(path)
    assert os.path.getsize(path) > 0


def test_get_data_path_all_datasets_csv() -> None:
    datasets = [
        "small_table",
        "game_revenue",
        "nycflights",
        "global_sales",
        "training_runs",
        "depots",
        "service_zones",
        "toronto_roads",
        "toronto_districts",
        "weather_stations",
        "pacific_tracks",
        "lisbon_parcels",
        "eu_shipments",
        "china_rail_stations",
        "china_rail_lines",
        "australia_roads",
        "german_wind_turbines",
    ]

    for dataset in datasets:
        path = get_data_path(dataset=dataset, file_type="csv")

        assert isinstance(path, str)
        assert path.endswith(".csv")
        assert os.path.exists(path)
        assert os.path.getsize(path) > 0


def test_get_data_path_parquet() -> None:
    path = get_data_path(dataset="small_table", file_type="parquet")

    assert isinstance(path, str)
    assert path.endswith(".parquet")
    assert os.path.exists(path)
    assert os.path.getsize(path) > 0


def test_get_data_path_duckdb() -> None:
    path = get_data_path(dataset="small_table", file_type="duckdb")

    assert isinstance(path, str)
    assert path.endswith(".ddb")
    assert os.path.exists(path)
    assert os.path.getsize(path) > 0


def test_get_data_path_invalid_dataset() -> None:
    with pytest.raises(ValueError, match="dataset name .* is not valid"):
        get_data_path(dataset="nonexistent_dataset")


def test_get_data_path_invalid_file_type() -> None:
    with pytest.raises(ValueError, match="file type .* is not valid"):
        get_data_path(file_type="xlsx")


def test_get_data_path_files_in_temp_dir() -> None:
    path = get_data_path()
    temp_dir = tempfile.gettempdir()

    assert path.startswith(temp_dir)


@pytest.fixture
def fresh_data_path_cache(monkeypatch):
    """Make `get_data_path()` forget the files written earlier in the session."""
    import pointblank.validate as validate_module

    monkeypatch.setattr(validate_module, "_DATA_PATH_FILES", {})


@pytest.mark.parametrize("file_type", ["csv", "parquet", "duckdb"])
def test_get_data_path_multiple_calls_same_file(file_type) -> None:
    path1 = get_data_path("small_table", file_type)
    with open(path1, "rb") as f:
        content = f.read()
    path2 = get_data_path("small_table", file_type)

    # The file written by the first call is reused, unchanged
    assert path1 == path2
    with open(path2, "rb") as f:
        assert f.read() == content


def test_get_data_path_one_file_per_dataset_and_type() -> None:
    paths = {
        (dataset, file_type): get_data_path(dataset, file_type)
        for dataset in ["small_table", "game_revenue"]
        for file_type in ["csv", "parquet", "duckdb"]
    }
    assert len(set(paths.values())) == 6

    # All the files are in one directory for the session
    assert len({os.path.dirname(path) for path in paths.values()}) == 1


def test_get_data_path_repeated_calls_dont_add_files() -> None:
    path = get_data_path("small_table", "csv")
    files_before = set(os.listdir(os.path.dirname(path)))
    for _ in range(5):
        get_data_path("small_table", "csv")
    assert set(os.listdir(os.path.dirname(path))) == files_before


def test_get_data_path_modified_file_gets_fresh_copy() -> None:
    path1 = get_data_path("small_table", "csv")
    with open(path1, "rb") as f:
        original = f.read()
    with open(path1, "w") as f:
        f.write("x\n1\n")

    path2 = get_data_path("small_table", "csv")

    # A new copy of the dataset, and the modified file is left alone
    assert path2 != path1
    with open(path2, "rb") as f:
        assert f.read() == original
    with open(path1) as f:
        assert f.read() == "x\n1\n"

    # The fresh copy is the one that's reused from now on
    assert get_data_path("small_table", "csv") == path2


def test_get_data_path_deleted_file_gets_fresh_copy() -> None:
    path1 = get_data_path("small_table", "parquet")
    os.remove(path1)

    path2 = get_data_path("small_table", "parquet")

    assert os.path.exists(path2)
    assert Validate(data=path2).col_exists("a").interrogate().all_passed()


def test_get_data_path_deleted_directory_is_recreated() -> None:
    import shutil

    path1 = get_data_path("small_table", "csv")
    shutil.rmtree(os.path.dirname(path1))

    path2 = get_data_path("small_table", "csv")

    assert os.path.exists(path2)
    assert os.path.getsize(path2) > 0


def test_get_data_path_failed_write_leaves_no_file(fresh_data_path_cache) -> None:
    from pointblank.validate import _get_data_path_dir

    data_dir = _get_data_path_dir()
    files_before = set(os.listdir(data_dir))

    with patch("pointblank.validate._write_dataset_file", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            get_data_path("small_table", "csv")

    assert set(os.listdir(data_dir)) == files_before

    # The next call writes the file
    assert os.path.getsize(get_data_path("small_table", "csv")) > 0


def test_get_data_path_files_removed_at_exit() -> None:
    import subprocess
    import sys

    code = (
        "import os, pointblank as pb\n"
        "paths = [pb.get_data_path('small_table', t) for t in ('csv', 'parquet', 'duckdb')]\n"
        "assert all(os.path.exists(p) for p in paths)\n"
        "print('\\n'.join(paths))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    paths = result.stdout.split()

    assert len(paths) == 3
    assert not any(os.path.exists(path) for path in paths)
    assert not os.path.exists(os.path.dirname(paths[0]))


def test_remove_data_path_dir_only_in_creating_process(tmp_path) -> None:
    from pointblank.validate import _remove_data_path_dir

    data_dir = tmp_path / "pointblank-data"
    data_dir.mkdir()
    (data_dir / "small_table.csv").write_text("a\n1\n")

    # A forked child (a different process ID) leaves the parent's files alone
    _remove_data_path_dir(str(data_dir), os.getpid() + 1)
    assert data_dir.exists()

    _remove_data_path_dir(str(data_dir), os.getpid())
    assert not data_dir.exists()


def test_github_url_temp_file_removed() -> None:
    from unittest.mock import MagicMock

    response = MagicMock()
    response.__enter__.return_value.read.return_value = b"a,b\n1,x\n2,y\n"

    read_paths = []
    real_process_csv_input = _process_csv_input

    def record_csv_path(data, lazy=False):
        read_paths.append(data)
        return real_process_csv_input(data, lazy=lazy)

    with (
        patch("urllib.request.urlopen", return_value=response),
        patch("pointblank.validate._process_csv_input", side_effect=record_csv_path),
    ):
        result = _process_github_url("https://github.com/user/repo/blob/main/data.csv")

    assert result.shape == (2, 2)
    assert len(read_paths) == 1
    assert not os.path.exists(read_paths[0])


def test_get_data_path_works_with_validate() -> None:
    csv_path = get_data_path("small_table", "csv")

    # Should be able to create a Validate object with the path
    validation = Validate(data=csv_path)

    # Should have loaded the data successfully
    assert validation.data is not None

    # Should be able to add a simple validation
    validation = validation.col_exists(columns="a").interrogate()

    # Should pass (column 'a' exists in small_table)
    assert validation.all_passed()


@pytest.mark.parametrize("dataset", ["small_table", "game_revenue"])
@pytest.mark.parametrize("file_type", ["csv", "parquet"])
def test_get_data_path_data_loading_consistency(dataset, file_type) -> None:
    # Get path and load via Validate
    path = get_data_path(dataset=dataset, file_type=file_type)
    validation = Validate(data=path)

    # Compare with direct loading via load_dataset
    if file_type == "csv":
        reference_data = load_dataset(dataset=dataset, tbl_type="polars")
    else:  # parquet
        reference_data = load_dataset(dataset=dataset, tbl_type="polars")

    # Both should have same number of columns
    assert len(validation.data.columns) == len(reference_data.columns)

    # Column names should match
    assert validation.data.columns == reference_data.columns


def test_get_data_path_example_usage_patterns() -> None:
    # Example 1: Basic usage
    csv_path = get_data_path("small_table", "csv")
    validation = Validate(data=csv_path).col_exists(["a", "b", "c"]).interrogate()

    assert validation.all_passed()

    # Example 2: With different dataset
    parquet_path = get_data_path("game_revenue", "parquet")
    validation = Validate(data=parquet_path).col_exists(["player_id", "session_id"]).interrogate()

    assert validation.all_passed()


def test_get_data_path_parquet_pandas_only(fresh_data_path_cache) -> None:
    """Test get_data_path parquet creation when only pandas is available."""
    with patch("pointblank.validate._is_lib_present") as mock_is_lib:

        def side_effect(lib_name):
            # Only pandas is available, polars is not
            return lib_name == "pandas"

        mock_is_lib.side_effect = side_effect

        # This should trigger the pandas pathway
        path = get_data_path(dataset="small_table", file_type="parquet")

        # Should return a valid parquet file path
        assert isinstance(path, str)
        assert path.endswith(".parquet")
        assert os.path.exists(path)
        assert os.path.getsize(path) > 0

        # Verify it can be loaded
        import pandas as pd

        df = pd.read_parquet(path)

        assert len(df) > 0
        assert len(df.columns) > 0

        # The date columns are stored as datetimes, as when Polars writes the file
        assert pd.api.types.is_datetime64_any_dtype(df["date_time"])
        assert pd.api.types.is_datetime64_any_dtype(df["date"])


@pytest.mark.parametrize("dataset", ["small_table", "game_revenue", "global_sales"])
def test_get_data_path_parquet_pandas_only_dates(dataset, fresh_data_path_cache) -> None:
    import pandas as pd

    with patch(
        "pointblank.validate._is_lib_present", side_effect=lambda lib_name: lib_name == "pandas"
    ):
        path = get_data_path(dataset=dataset, file_type="parquet")
    df = pd.read_parquet(path)

    for date_col in DATASETS[dataset]["date_columns"]:
        assert pd.api.types.is_datetime64_any_dtype(df[date_col]), date_col


def test_get_data_path_parquet_no_libraries(fresh_data_path_cache) -> None:
    """Test get_data_path parquet creation when neither polars nor pandas available."""
    with patch("pointblank.validate._is_lib_present") as mock_is_lib:
        # Neither polars nor pandas are available
        mock_is_lib.return_value = False

        # This should trigger the ImportError
        with pytest.raises(
            ImportError,
            match="Either Polars or Pandas is required to create temporary Parquet files",
        ):
            get_data_path(dataset="small_table", file_type="parquet")


def test_is_string_date() -> None:
    assert _is_string_date("2023-01-01")
    assert not _is_string_date("2023-01-01 12:00:00")
    assert not _is_string_date(256)


def test_is_string_datetime() -> None:
    assert _is_string_datetime("2023-01-01 12:00:00")
    assert not _is_string_datetime("2023-01-01")
    assert not _is_string_datetime(256)


def test_convert_string_to_date() -> None:
    assert _convert_string_to_date("2023-01-01") == datetime.date(2023, 1, 1)


def test_convert_string_to_date_raises() -> None:
    with pytest.raises(ValueError):
        _convert_string_to_date("2023-01-01 12:00:00")
    with pytest.raises(ValueError):
        _convert_string_to_date(256)


def test_convert_string_to_datetime() -> None:
    assert _convert_string_to_datetime("2023-01-01 12:00:00") == datetime.datetime(
        2023, 1, 1, 12, 0
    )
    assert _convert_string_to_datetime("2023-01-01T12:00:00") == datetime.datetime(
        2023, 1, 1, 12, 0
    )
    assert _convert_string_to_datetime("2023-01-01 12:00:00.123456") == datetime.datetime(
        2023, 1, 1, 12, 0, 0, 123456
    )
    assert _convert_string_to_datetime("2023-01-01T12:00:00.123456") == datetime.datetime(
        2023, 1, 1, 12, 0, 0, 123456
    )


@pytest.mark.parametrize(
    "value, offset",
    [
        ("2023-01-01T12:00:00+00:00", datetime.timedelta(0)),
        ("2023-01-01T12:00:00Z", datetime.timedelta(0)),
        ("2023-01-01 12:00:00-05:00", datetime.timedelta(hours=-5)),
        ("2023-01-01T12:00:00+0530", datetime.timedelta(hours=5, minutes=30)),
        ("2023-01-01T12:00:00.250+01:00", datetime.timedelta(hours=1)),
    ],
)
def test_convert_string_to_datetime_with_utc_offset(value, offset) -> None:
    # The strings written by `datetime.isoformat()` for timezone-aware datetimes
    assert _is_string_datetime(value)
    converted = _convert_string_to_datetime(value)
    assert converted.utcoffset() == offset
    assert converted.replace(tzinfo=None) == datetime.datetime(
        2023, 1, 1, 12, 0, 0, 250000 if ".250" in value else 0
    )


def test_is_string_datetime_rejects_malformed_offsets() -> None:
    assert not _is_string_datetime("2023-01-01T12:00:00+5")
    assert not _is_string_datetime("2023-01-01T12:00:00 UTC")
    assert not _is_string_datetime("2023-01-01T12:00:00+05:00Z")


def test_convert_string_to_datetime_raises() -> None:
    with pytest.raises(ValueError):
        _convert_string_to_datetime("2023-01-01")
    with pytest.raises(ValueError):
        _convert_string_to_datetime(256)


def test_string_date_dttm_conversion() -> None:
    assert _string_date_dttm_conversion("2023-01-01") == datetime.date(2023, 1, 1)
    assert _string_date_dttm_conversion("2023-01-01 12:00:00") == datetime.datetime(
        2023, 1, 1, 12, 0
    )
    assert _string_date_dttm_conversion(256) == 256


def test_string_date_dttm_conversion_raises() -> None:
    with pytest.raises(ValueError):
        _string_date_dttm_conversion("2023-01-01P12:00:00")


def test_process_brief() -> None:
    assert (
        _process_brief(brief=None, step=1, col="x", values=None, thresholds=None, segment=None)
        is None
    )
    assert (
        _process_brief(brief="A brief", step=1, col="x", values=None, thresholds=None, segment=None)
        == "A brief"
    )
    assert (
        _process_brief(
            brief="A brief for step {step}",
            step=1,
            col="x",
            values=None,
            thresholds=None,
            segment=None,
        )
        == "A brief for step 1"
    )
    assert (
        _process_brief(
            brief="Step {step}, Column {column}",
            step=1,
            col="x",
            values=None,
            thresholds=None,
            segment=None,
        )
        == "Step 1, Column x"
    )
    assert (
        _process_brief(
            brief="Step {i}, Column {col}",
            step=1,
            col="x",
            values=None,
            thresholds=None,
            segment=None,
        )
        == "Step 1, Column x"
    )
    assert (
        _process_brief(
            brief="Multiple Columns {col}",
            step=1,
            col=["x", "y"],
            values=None,
            thresholds=None,
            segment=None,
        )
        == "Multiple Columns x, y"
    )
    assert (
        _process_brief(
            brief="Values are: {value}",
            step=1,
            col=None,
            values=[1, 2, 3],
            thresholds=None,
            segment=None,
        )
        == "Values are: 1, 2, 3"
    )
    assert (
        _process_brief(
            brief="Thresholds are {thresholds}.",
            step=1,
            col=None,
            values=None,
            thresholds=Thresholds(warning=0.1, error=None, critical=32),
            segment=None,
        )
        == "Thresholds are W: 0.1 / E: None / C: 32."
    )
    assert (
        _process_brief(
            brief="Segmentation: {segment}.",
            step=1,
            col=None,
            values=None,
            thresholds=None,
            segment=("column", "value"),
        )
        == "Segmentation: column / value."
    )
    assert (
        _process_brief(
            brief="Segment: {segment_column} and {segment_value}",
            step=1,
            col=None,
            values=None,
            thresholds=None,
            segment=("column", "seg1/seg2"),
        )
        == "Segment: column and seg1/seg2"
    )

    # Test seg_group() with a single segment
    assert (
        _process_brief(
            brief="Seg group: {segment_value}",
            step=1,
            col=None,
            values=None,
            thresholds=None,
            segment=("column", seg_group(["low", "high"])),
        )
        == "Seg group: low, high"
    )

    # Test seg_group() with multiple segments
    assert (
        _process_brief(
            brief="Multiple segments: {segment_value}",
            step=1,
            col=None,
            values=None,
            thresholds=None,
            segment=("column", seg_group([["low", "mid"], ["high"]])),
        )
        == "Multiple segments: low, mid | high"
    )

    # Test seg_group() with a full segment template
    assert (
        _process_brief(
            brief="Full segment: {segment}",
            step=1,
            col=None,
            values=None,
            thresholds=None,
            segment=("region", seg_group(["north", "south"])),
        )
        == "Full segment: region / north, south"
    )

    # Test seg_group() with segment_column template
    assert (
        _process_brief(
            brief="Column: {segment_column}, Values: {segment_value}",
            step=1,
            col=None,
            values=None,
            thresholds=None,
            segment=("category", seg_group([["A", "B"], ["C", "D"]])),
        )
        == "Column: category, Values: A, B | C, D"
    )


def test_seg_group_with_auto_brief() -> None:
    """Test that seg_group() works correctly with brief='{auto}'."""

    # Load test data
    data = load_dataset("small_table", tbl_type="polars")

    # Test seg_group with {auto} brief; should not raise a TypeError
    # Use col_vals_gt() with a low threshold to ensure the validation passes
    validation = (
        Validate(data=data)
        .col_vals_gt(
            "d",
            100,  # Use a low threshold that all values will pass
            segments=("f", seg_group(["low", "high"])),
            brief="{auto}",
        )
        .interrogate()
    )

    # Validation should complete successfully without TypeError
    assert validation is not None
    assert len(validation.validation_info) == 1
    assert validation.validation_info[0].eval_error is None  # No processing errors

    # Test with multiple segment groups and {auto} brief
    validation_multi = (
        Validate(data=data)
        .col_vals_not_null(
            "a",  # Column 'a' has no nulls, so this will pass
            segments=("f", seg_group([["low"], ["high"]])),
            brief="{auto}",
        )
        .interrogate()
    )

    # Should have two validation steps (one for each segment group)
    assert validation_multi is not None
    assert len(validation_multi.validation_info) == 2
    assert all(step.eval_error is None for step in validation_multi.validation_info)

    # Test comparison: regular segments vs seg_group() with {auto} brief
    validation_regular = (
        Validate(data=data)
        .col_vals_not_null(
            "b",  # Column 'b' has no nulls
            segments=("f", ["low", "high"]),
            brief="{auto}",
        )
        .interrogate()
    )

    validation_seggroup = (
        Validate(data=data)
        .col_vals_not_null("b", segments=("f", seg_group(["low", "high"])), brief="{auto}")
        .interrogate()
    )

    # Both should work without errors
    assert validation_regular is not None
    assert validation_seggroup is not None
    assert all(step.eval_error is None for step in validation_regular.validation_info)
    assert all(step.eval_error is None for step in validation_seggroup.validation_info)

    # Regular segments create individual steps, seg_group creates one grouped step
    assert len(validation_regular.validation_info) == 2  # Two separate steps
    assert len(validation_seggroup.validation_info) == 1  # One grouped step

    # Verify that the auto-generated brief was processed correctly for seg_group
    brief_text = validation_seggroup.validation_info[0].autobrief

    assert brief_text is not None
    assert "b" in brief_text  # Should contain column name
    assert (
        "not be null" in brief_text.lower() or "not null" in brief_text.lower()
    )  # Should describe the validation


def test_process_action_str() -> None:
    """Test the _process_action_str() function."""
    datetime_val = str(datetime.datetime(2025, 1, 1, 0, 0, 0, 0))

    partial_process_action_str = partial(
        _process_action_str,
        step=1,
        col="x",
        value=10,
        type="col_vals_gt",
        level="warning",
        time=datetime_val,
    )

    assert partial_process_action_str(action_str="Action") == "Action"
    assert (
        partial_process_action_str(action_str="Action: {step} {column} {value}/{val}")
        == "Action: 1 x 10/10"
    )
    assert partial_process_action_str(action_str="Action: {step} {type} {level} {time}") == (
        f"Action: 1 col_vals_gt warning {datetime_val}"
    )
    assert partial_process_action_str(action_str="Action: {i} {assertion} {severity} {time}") == (
        f"Action: 1 col_vals_gt warning {datetime_val}"
    )
    assert partial_process_action_str(action_str="Action: {i} {TYPE} {LEVEL} {time}") == (
        f"Action: 1 COL_VALS_GT WARNING {datetime_val}"
    )
    assert partial_process_action_str(action_str="Action: {i} {ASSERTION} {SEVERITY} {time}") == (
        f"Action: 1 COL_VALS_GT WARNING {datetime_val}"
    )
    assert (
        partial_process_action_str(action_str="Action: {n_failed}/{n} failed", n_failed=6, n=13)
        == "Action: 6/13 failed"
    )

    # Without counts, the placeholders are replaced by empty strings
    assert partial_process_action_str(action_str="Action: {n_failed}/{n}") == "Action: /"


def test_validation_actions_count_placeholders(capsys) -> None:
    def log_counts() -> None:
        metadata = get_action_metadata()
        print(f"Callable: step {metadata['step']}, {metadata['n_failed']} of {metadata['n']}")

    (
        Validate(
            data=load_dataset(dataset="small_table"),
            thresholds=Thresholds(warning=1),
            actions=Actions(warning=["Global: step {step}, {n_failed} of {n}", log_counts]),
        )
        .col_vals_gt(columns="d", value=1000)
        .col_vals_lt(
            columns="a",
            value=3,
            actions=Actions(warning=["Local: step {step}, {n_failed} of {n}", log_counts]),
        )
        .interrogate()
    )

    captured = capsys.readouterr()
    assert "Global: step 1, 6 of 13" in captured.out
    assert "Callable: step 1, 6 of 13" in captured.out
    assert "Local: step 2, 9 of 13" in captured.out
    assert "Callable: step 2, 9 of 13" in captured.out


@pytest.mark.parametrize(
    "assertion_type, col, value, lang, expected",
    [
        ("rows_distinct", None, None, "en", "on all columns ()"),
        ("rows_complete", None, None, "de", "on alle Spalten ()"),
        ("rows_distinct", ["a", "b"], None, "en", "on a, b ()"),
        ("row_count_match", None, {"count": 13, "inverse": False}, "en", "on the table (13)"),
        ("col_schema_match", None, {"schema": None, "complete": True}, "fr", "on la table ()"),
        ("conjointly", None, {"expressions": (lambda df: True,)}, "en", "on the table ()"),
        ("specially", None, lambda df: True, "en", "on the table ()"),
        ("col_vals_regex", "b", {"pattern": "^x", "inverse": False}, "en", "on b (^x)"),
        ("col_sum_gt", ["d"], {"value": 1, "tol": 0}, "en", "on d (1)"),
        ("col_vals_in_set", "f", ["low", "mid"], "en", "on f (low, mid)"),
        ("col_vals_between", "d", (1, 5), "en", "on d ((1, 5))"),
    ],
)
def test_placeholders_for_any_step(assertion_type, col, value, lang, expected) -> None:
    """`{col}` and `{value}` are always replaced, also for a step without a column or a value."""
    action = _process_action_str(
        action_str="on {col} ({value})",
        step=1,
        col=col,
        value=value,
        type=assertion_type,
        level="warning",
        time="",
        lang=lang,
    )
    assert action == expected
    assert (
        _process_action_str(
            action_str="on {column} ({val})",
            step=1,
            col=col,
            value=value,
            type=assertion_type,
            level="warning",
            time="",
            lang=lang,
        )
        == action
    )

    brief = _process_brief(
        brief="on {col} ({value})",
        step=1,
        col=col,
        values=value,
        thresholds=None,
        segment=None,
        assertion_type=assertion_type,
        lang=lang,
    )
    assert brief == expected


@pytest.mark.parametrize("lang", REPORTING_LANGUAGES)
def test_placeholder_column_in_every_language(lang) -> None:
    for assertion_type in ("rows_distinct", "row_count_match"):
        text = _process_action_str(
            action_str="{col}",
            step=1,
            col=None,
            value=None,
            type=assertion_type,
            level="warning",
            time="",
            lang=lang,
        )
        assert text and "{" not in text


def test_placeholders_in_actions_and_briefs_after_interrogation(capsys) -> None:
    validation = (
        Validate(
            data=load_dataset("small_table"),
            thresholds=Thresholds(warning=1),
            actions=Actions(warning="Step {step} on {col} ({value})"),
            lang="es",
        )
        .rows_distinct(brief="{col} distintas")
        .row_count_match(count=1, brief="Filas de {col}: {value}")
        .interrogate()
    )

    assert [step.brief for step in validation.validation_info] == [
        "todas las columnas distintas",
        "Filas de la tabla: 1",
    ]
    assert capsys.readouterr().out.splitlines() == [
        "Step 1 on todas las columnas ()",
        "Step 2 on la tabla (1)",
    ]


def test_process_data_dataframe_passthrough_polars() -> None:
    """Test that _process_data() returns the same Polars DataFrame object."""
    pl = pytest.importorskip("polars")

    # Create test DataFrame
    df = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})

    # Process through the function
    result = _process_data(df)

    # Should be the same object
    assert result is df


def test_notes_field_initialization() -> None:
    """Test that the notes field is properly initialized."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    # Access the validation info
    val_info = validation.validation_info[0]

    # Notes should be None initially
    assert val_info.notes is None


def test_add_note_basic() -> None:
    """Test adding a basic note to a validation step."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    # Access the validation info
    val_info = validation.validation_info[0]

    # Add a note
    val_info._add_note(
        key="test_note", markdown="This is a **test** note", text="This is a test note"
    )

    # Verify note was added
    assert val_info.notes is not None
    assert "test_note" in val_info.notes
    assert val_info.notes["test_note"]["markdown"] == "This is a **test** note"
    assert val_info.notes["test_note"]["text"] == "This is a test note"


def test_add_note_without_text() -> None:
    """Test adding a note without explicit text version."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    val_info = validation.validation_info[0]

    # Add a note without text parameter
    val_info._add_note(key="test_note", markdown="This is a **test** note")

    # Text should default to markdown
    assert val_info.notes["test_note"]["text"] == "This is a **test** note"


def test_add_multiple_notes() -> None:
    """Test adding multiple notes to a validation step."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    val_info = validation.validation_info[0]

    # Add multiple notes
    val_info._add_note(key="note1", markdown="First note")
    val_info._add_note(key="note2", markdown="Second note")
    val_info._add_note(key="note3", markdown="Third note")

    # Verify all notes were added
    assert len(val_info.notes) == 3
    assert "note1" in val_info.notes
    assert "note2" in val_info.notes
    assert "note3" in val_info.notes


def test_note_key_overwrite() -> None:
    """Test that adding a note with the same key overwrites the previous one."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    val_info = validation.validation_info[0]

    # Add a note
    val_info._add_note(key="test", markdown="First version")

    assert val_info.notes["test"]["markdown"] == "First version"

    # Overwrite with same key
    val_info._add_note(key="test", markdown="Second version")

    assert val_info.notes["test"]["markdown"] == "Second version"
    assert len(val_info.notes) == 1  # Should still only have one note


def test_notes_persist_through_interrogation() -> None:
    """Test that notes persist through interrogation."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    val_info = validation.validation_info[0]
    val_info._add_note(key="pre_interrogation", markdown="Note added before interrogation")

    # Interrogate
    validation.interrogate()

    # Note should still be present
    assert validation.validation_info[0].notes is not None
    assert "pre_interrogation" in validation.validation_info[0].notes


def test_notes_in_validation_info_dict() -> None:
    """Test that notes are included when converting validation info to dict."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    val_info = validation.validation_info[0]
    val_info._add_note(key="test", markdown="Test note")

    # Interrogate to trigger validation info processing
    validation.interrogate()

    # Get the validation info as dict (this is used in JSON export)
    val_dict = _validation_info_as_dict(validation.validation_info)

    # Verify notes field is present
    assert "notes" in val_dict
    assert val_dict["notes"][0]["test"]["markdown"] == "Test note"


def test_notes_display_in_report() -> None:
    """Test that notes are properly displayed in the tabular report."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3, 4, 5]}))
    validation.col_vals_gt(columns="a", value=0)
    validation.col_vals_lt(columns="a", value=10)

    # Add notes to steps
    validation.validation_info[0]._add_note(
        key="note1", markdown="First validation note with **emphasis**"
    )
    validation.validation_info[1]._add_note(key="note2", markdown="Second validation note")

    # Interrogate
    validation.interrogate()

    # Get the report
    report = validation.get_tabular_report()

    # The report should be a GT object
    assert report is not None

    # Convert to HTML to check for notes
    html_str = report.as_raw_html()

    # Check that notes section is present
    assert "Notes" in html_str

    # Check for styled step labels (uppercase small caps bold)
    assert "Step 1" in html_str
    assert "font-variant: small-caps" in html_str
    assert "text-transform: uppercase" in html_str

    # Check that markdown is rendered (bold emphasis should be rendered as <strong>)
    assert "emphasis" in html_str
    assert "Step 2" in html_str
    assert "Second validation note" in html_str


def test_empty_notes_no_display() -> None:
    """Test that no notes section appears when there are no notes."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)
    validation.interrogate()

    # Get the report
    report = validation.get_tabular_report()
    html_str = report.as_raw_html()

    # The generic "Notes" header should not appear if there are no notes
    # (we look for it in a specific style to avoid false positives)
    assert "border-top: 1px solid #D3D3D3" not in html_str or "Notes</div>" not in html_str


def test_notes_ordering_preserved() -> None:
    """Test that notes maintain insertion order."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    val_info = validation.validation_info[0]

    # Add notes in specific order
    val_info._add_note(key="z_note", markdown="Z note")
    val_info._add_note(key="a_note", markdown="A note")
    val_info._add_note(key="m_note", markdown="M note")

    # Verify order is preserved (Python dicts maintain insertion order in 3.7+)
    keys = list(val_info.notes.keys())

    assert keys == ["z_note", "a_note", "m_note"]


def test_get_notes_dict_format() -> None:
    """Test getting notes in dictionary format."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    val_info = validation.validation_info[0]

    # Add some notes
    val_info._add_note(key="note1", markdown="First **note**", text="First note")
    val_info._add_note(key="note2", markdown="Second note")

    # Get notes as dict (default)
    notes = val_info._get_notes()

    assert notes is not None
    assert len(notes) == 2
    assert notes["note1"]["markdown"] == "First **note**"
    assert notes["note1"]["text"] == "First note"
    assert notes["note2"]["markdown"] == "Second note"

    # Explicitly request dict format
    notes_dict = val_info._get_notes(format="dict")
    assert notes_dict == notes


def test_get_notes_markdown_format() -> None:
    """Test getting notes as a list of markdown strings."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    val_info = validation.validation_info[0]

    val_info._add_note(key="note1", markdown="First **note**", text="First note")
    val_info._add_note(key="note2", markdown="Second *note*")

    markdown_notes = val_info._get_notes(format="markdown")

    assert markdown_notes == ["First **note**", "Second *note*"]


def test_get_notes_text_format() -> None:
    """Test getting notes as a list of text strings."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    val_info = validation.validation_info[0]

    val_info._add_note(key="note1", markdown="First **note**", text="First note")
    val_info._add_note(key="note2", markdown="Second *note*", text="Second note")

    text_notes = val_info._get_notes(format="text")

    assert text_notes == ["First note", "Second note"]


def test_get_notes_keys_format() -> None:
    """Test getting note keys."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    val_info = validation.validation_info[0]

    val_info._add_note(key="alpha", markdown="Alpha")
    val_info._add_note(key="beta", markdown="Beta")
    val_info._add_note(key="gamma", markdown="Gamma")

    keys = val_info._get_notes(format="keys")

    assert keys == ["alpha", "beta", "gamma"]


def test_get_notes_no_notes() -> None:
    """Test that get_notes() returns None when there are no notes."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    val_info = validation.validation_info[0]

    assert val_info._get_notes() is None
    assert val_info._get_notes(format="markdown") is None
    assert val_info._get_notes(format="text") is None
    assert val_info._get_notes(format="keys") is None


def test_get_notes_invalid_format() -> None:
    """Test that invalid format raises ValueError."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    val_info = validation.validation_info[0]
    val_info._add_note(key="test", markdown="Test")

    with pytest.raises(ValueError, match="Invalid format"):
        val_info._get_notes(format="invalid")


def test_get_note_dict_format() -> None:
    """Test getting a specific note in dictionary format."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    val_info = validation.validation_info[0]
    val_info._add_note(key="test_note", markdown="Test **markdown**", text="Test text")

    # Get note as dict (default)
    note = val_info._get_note(key="test_note")

    assert note == {"markdown": "Test **markdown**", "text": "Test text"}

    # Explicitly request dict format
    note_dict = val_info._get_note(key="test_note", format="dict")

    assert note_dict == note


def test_get_note_markdown_format() -> None:
    """Test getting a specific note's markdown."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    val_info = validation.validation_info[0]
    val_info._add_note(key="test_note", markdown="Test **markdown**", text="Test text")

    markdown = val_info._get_note(key="test_note", format="markdown")

    assert markdown == "Test **markdown**"


def test_get_note_text_format() -> None:
    """Test getting a specific note's text."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    val_info = validation.validation_info[0]
    val_info._add_note(key="test_note", markdown="Test **markdown**", text="Test text")

    text = val_info._get_note(key="test_note", format="text")

    assert text == "Test text"


def test_get_note_not_found() -> None:
    """Test that get_note() returns None for a non-existent key."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    val_info = validation.validation_info[0]
    val_info._add_note(key="existing", markdown="Exists")

    assert val_info._get_note(key="nonexistent") is None
    assert val_info._get_note(key="nonexistent", format="markdown") is None
    assert val_info._get_note(key="nonexistent", format="text") is None


def test_get_note_no_notes() -> None:
    """Test that get_note() returns None when no notes exist."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    val_info = validation.validation_info[0]

    assert val_info._get_note("any_key") is None


def test_get_note_invalid_format() -> None:
    """Test that an invalid format raises a ValueError."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    val_info = validation.validation_info[0]
    val_info._add_note(key="test", markdown="Test")

    with pytest.raises(ValueError, match="Invalid format"):
        val_info._get_note("test", format="invalid")


def test_has_notes() -> None:
    """Test the has_notes() method."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    val_info = validation.validation_info[0]

    # Initially no notes
    assert val_info._has_notes() is False

    # Add a note
    val_info._add_note(key="test", markdown="Test")

    assert val_info._has_notes() is True


def test_get_step_notes_basic() -> None:
    """Test getting notes by step number."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)
    validation.col_vals_lt(columns="a", value=10)

    # Add notes to steps
    validation.validation_info[0]._add_note(
        key="note1", markdown="First **note**", text="First note"
    )
    validation.validation_info[1]._add_note(
        key="note2", markdown="Second *note*", text="Second note"
    )

    # Interrogate to set step numbers
    validation.interrogate()

    # Get notes from step 1
    notes_step_1 = validation.get_notes(i=1)

    assert notes_step_1 is not None
    assert "note1" in notes_step_1
    assert notes_step_1["note1"]["markdown"] == "First **note**"

    # Get notes from step 2
    notes_step_2 = validation.get_notes(i=2)

    assert notes_step_2 is not None
    assert "note2" in notes_step_2
    assert notes_step_2["note2"]["markdown"] == "Second *note*"


def test_get_step_notes_formats() -> None:
    """Test getting notes by step number in different formats."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    validation.validation_info[0]._add_note(
        key="alpha", markdown="Alpha **note**", text="Alpha note"
    )
    validation.validation_info[0]._add_note(key="beta", markdown="Beta *note*", text="Beta note")

    validation.interrogate()

    # Get in markdown format
    markdown_notes = validation.get_notes(i=1, format="markdown")

    assert markdown_notes == ["Alpha **note**", "Beta *note*"]

    # Get in text format
    text_notes = validation.get_notes(i=1, format="text")

    assert text_notes == ["Alpha note", "Beta note"]

    # Get keys
    keys = validation.get_notes(i=1, format="keys")

    assert keys == ["alpha", "beta"]


def test_get_step_notes_no_notes() -> None:
    """Test get_step_notes() returns None when step has no notes."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)
    validation.interrogate()

    # Step exists but has no notes
    assert validation.get_notes(i=1) is None


def test_get_step_notes_invalid_step() -> None:
    """Test get_step_notes() returns None for non-existent step."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)
    validation.interrogate()

    # Step doesn't exist
    assert validation.get_notes(i=99) is None


def test_get_step_notes_invalid_step_number() -> None:
    """Test get_step_notes() raises error for invalid step number."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)
    validation.interrogate()

    # Negative step number
    with pytest.raises(ValueError, match="Step number must be a positive integer"):
        validation.get_notes(i=-1)

    # Zero step number
    with pytest.raises(ValueError, match="Step number must be a positive integer"):
        validation.get_notes(i=0)

    # Non-integer step number
    with pytest.raises(ValueError, match="Step number must be a positive integer"):
        validation.get_notes(i="1")


def test_get_step_notes_before_interrogation() -> None:
    """Test get_step_notes() works before interrogation."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    validation.validation_info[0]._add_note(key="test", markdown="Test note")

    # Before interrogation, step numbers aren't set, so this should return None
    # because validation.i is None
    assert validation.get_notes(i=1) is None


def test_get_step_notes_with_segments() -> None:
    """Test get_step_notes() with segmented validation steps."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3], "category": ["A", "B", "A"]}))
    validation.col_vals_gt(columns="a", value=0, segments="category")

    # Add note before segmentation expansion
    validation.validation_info[0]._add_note(key="seg_note", markdown="Segmented validation")

    validation.interrogate()

    # After interrogation with segments, multiple steps are created
    # Each segment gets its own step number
    # We should be able to get notes from the first segment step
    notes = validation.get_notes(i=1)

    assert notes is not None
    assert "seg_note" in notes


def test_validate_get_note_basic() -> None:
    """Test get_note() method at Validate level with step number and key."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    # Add notes to step 1
    validation.validation_info[0]._add_note(
        key="note1", markdown="First **note**", text="First note"
    )
    validation.validation_info[0]._add_note(
        key="note2", markdown="Second *note*", text="Second note"
    )

    validation.interrogate()

    # Get specific note by step number and key
    note1 = validation.get_note(i=1, key="note1")

    assert note1 is not None
    assert note1["markdown"] == "First **note**"
    assert note1["text"] == "First note"

    note2 = validation.get_note(i=1, key="note2")

    assert note2 is not None
    assert note2["markdown"] == "Second *note*"
    assert note2["text"] == "Second note"


def test_validate_get_note_formats() -> None:
    """Test get_note() with different format options."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    validation.validation_info[0]._add_note(
        key="test", markdown="Test **markdown**", text="Test markdown"
    )

    validation.interrogate()

    # Dict format (default)
    note_dict = validation.get_note(i=1, key="test")

    assert isinstance(note_dict, dict)
    assert note_dict["markdown"] == "Test **markdown**"

    # Markdown format
    markdown = validation.get_note(i=1, key="test", format="markdown")

    assert markdown == "Test **markdown**"

    # Text format
    text = validation.get_note(i=1, key="test", format="text")

    assert text == "Test markdown"


def test_validate_get_note_not_found() -> None:
    """Test get_note() when note key doesn't exist."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    validation.validation_info[0]._add_note(key="exists", markdown="Exists")

    validation.interrogate()

    # Non-existent note key
    assert validation.get_note(i=1, key="nonexistent") is None


def test_validate_get_note_invalid_step() -> None:
    """Test get_note() with invalid step number."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    validation.validation_info[0]._add_note(key="test", markdown="Test")

    validation.interrogate()

    # Non-existent step number
    assert validation.get_note(99, "test") is None


def test_validate_get_note_invalid_step_number() -> None:
    """Test get_note() with invalid step number types."""
    validation = Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
    validation.col_vals_gt(columns="a", value=0)

    validation.interrogate()

    # Invalid step number (zero)
    with pytest.raises(ValueError, match="must be a positive integer"):
        validation.get_note(i=0, key="test")

    # Invalid step number (negative)
    with pytest.raises(ValueError, match="must be a positive integer"):
        validation.get_note(i=-1, key="test")


def test_column_not_found_note_basic() -> None:
    """Test that no_columns_resolved note is generated when selector matches no columns."""
    from pointblank.column import starts_with

    validation = (
        Validate(data=pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}))
        .col_vals_gt(columns=starts_with("xyz"), value=0)
        .interrogate()
    )

    # Check that eval_error is set
    assert validation.validation_info[0].eval_error is True

    # Check that no_columns_resolved note exists
    notes = validation.get_notes(i=1)

    assert notes is not None
    assert "no_columns_resolved" in notes

    # Check note content
    note = validation.get_note(i=1, key="no_columns_resolved")

    assert note is not None
    assert "StartsWith" in note["text"]
    assert "does not resolve to any columns" in note["text"]


def test_column_not_found_note_expression_in_text() -> None:
    """Test that the column expression appears correctly in the note text."""
    from pointblank.column import ends_with

    validation = (
        Validate(data=pl.DataFrame({"a": [1, 2], "b": [3, 4]}))
        .col_vals_lt(columns=ends_with("_total"), value=100)
        .interrogate()
    )

    note_text = validation.get_note(i=1, key="no_columns_resolved", format="text")

    assert note_text is not None
    assert "EndsWith(text='_total'" in note_text
    assert "does not resolve" in note_text


def test_column_not_found_note_multilingual() -> None:
    """Test that no_columns_resolved note works in multiple languages."""
    from pointblank.column import contains

    # Test French
    validation_fr = (
        Validate(data=pl.DataFrame({"a": [1, 2], "b": [3, 4]}), lang="fr")
        .col_vals_gt(columns=contains("xyz"), value=0)
        .interrogate()
    )
    note_fr = validation_fr.get_note(i=1, key="no_columns_resolved", format="markdown")

    assert note_fr is not None
    assert "L'expression de colonne" in note_fr or "colonne" in note_fr
    assert "Contains" in note_fr

    # Test Japanese
    validation_ja = (
        Validate(data=pl.DataFrame({"a": [1, 2], "b": [3, 4]}), lang="ja")
        .col_vals_gt(columns=contains("xyz"), value=0)
        .interrogate()
    )
    note_ja = validation_ja.get_note(i=1, key="no_columns_resolved", format="markdown")

    assert note_ja is not None
    assert "列式" in note_ja
    assert "Contains" in note_ja


def test_column_not_found_note_multiple_selectors() -> None:
    """Test note generation with multiple different selector types."""
    from pointblank.column import starts_with, ends_with, contains

    validation = (
        Validate(data=pl.DataFrame({"col1": [1, 2], "col2": [3, 4]}))
        .col_vals_gt(columns=starts_with("xyz_"), value=0)
        .col_vals_lt(columns=ends_with("_total"), value=100)
        .col_vals_ne(columns=contains("missing"), value=0)
        .interrogate()
    )

    # All three steps should have eval_error and no_columns_resolved notes
    for i in range(1, 4):
        assert validation.validation_info[i - 1].eval_error is True

        note = validation.get_note(i=i, key="no_columns_resolved")

        assert note is not None
        assert "does not resolve to any columns" in note["text"]


@pytest.mark.parametrize("tbl_fixture", ["tbl_pl", "tbl_pd"])
def test_column_not_found_note_different_table_types(request, tbl_fixture) -> None:
    """Test that no_columns_resolved note works with different table types."""
    from pointblank.column import starts_with

    tbl = request.getfixturevalue(tbl_fixture)

    validation = (
        Validate(data=tbl).col_vals_gt(columns=starts_with("nonexistent"), value=0).interrogate()
    )

    # Should have note regardless of table type
    note = validation.get_note(i=1, key="no_columns_resolved")

    assert note is not None
    assert "StartsWith" in note["text"]
    assert "does not resolve" in note["text"]


def test_simple_column_not_found_note_basic() -> None:
    """Test that column_not_found note is generated when a simple column name doesn't exist."""
    validation = (
        Validate(data=pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}))
        .col_vals_gt(columns="zz", value=0)
        .interrogate()
    )

    # Check that eval_error is set
    assert validation.validation_info[0].eval_error is True

    # Check that column_not_found note exists
    notes = validation.get_notes(i=1)

    assert notes is not None
    assert "column_not_found" in notes

    # Check note content
    note = validation.get_note(i=1, key="column_not_found")

    assert note is not None
    assert "zz" in note["text"]
    assert "does not match any columns in the table" in note["text"]


def test_simple_column_not_found_note_multiple_validations() -> None:
    """Test column_not_found notes for multiple missing columns."""
    validation = (
        Validate(data=pl.DataFrame({"a": [1, 2], "b": [3, 4]}))
        .col_vals_gt(columns="missing_col1", value=0)
        .col_vals_lt(columns="missing_col2", value=100)
        .col_vals_ne(columns="missing_col3", value=0)
        .interrogate()
    )

    # All three steps should have eval_error and column_not_found notes
    for i, col_name in enumerate(["missing_col1", "missing_col2", "missing_col3"], start=1):
        assert validation.validation_info[i - 1].eval_error is True

        note = validation.get_note(i=i, key="column_not_found")

        assert note is not None
        assert col_name in note["text"]
        assert "does not match any columns in the table" in note["text"]


@pytest.mark.parametrize("tbl_fixture", ["tbl_pl", "tbl_pd"])
def test_simple_column_not_found_note_different_table_types(request, tbl_fixture) -> None:
    """Test that column_not_found note works with different table types for simple column names."""
    tbl = request.getfixturevalue(tbl_fixture)

    validation = Validate(data=tbl).col_vals_gt(columns="nonexistent_column", value=0).interrogate()

    # Should have note regardless of table type
    note = validation.get_note(i=1, key="column_not_found")

    assert note is not None
    assert "nonexistent_column" in note["text"]
    assert "does not match any columns" in note["text"]


def test_comparison_column_not_found_note_basic() -> None:
    """Test that comparison_column_not_found note is generated for missing comparison columns."""

    validation = (
        Validate(data=pl.DataFrame({"a": [5, 6, 5], "b": [4, 2, 3]}))
        .col_vals_gt(columns="a", value=col("missing_comparison"))
        .interrogate()
    )

    # Check that eval_error is set
    assert validation.validation_info[0].eval_error is True

    # Check that comparison_column_not_found note exists
    notes = validation.get_notes(i=1)

    assert notes is not None
    assert "comparison_column_not_found" in notes

    # Check note content
    note = validation.get_note(i=1, key="comparison_column_not_found")

    assert note is not None
    assert "missing_comparison" in note["text"]
    assert "does not match any columns in the table" in note["text"]


def test_comparison_column_not_found_note_between_left() -> None:
    """Test comparison_column_not_found note for missing LEFT column in col_vals_between."""

    validation = (
        Validate(data=pl.DataFrame({"a": [5, 6, 5], "b": [4, 2, 3]}))
        .col_vals_between(columns="a", left=col("missing_left"), right=10)
        .interrogate()
    )

    # Check that eval_error is set
    assert validation.validation_info[0].eval_error is True

    # Check note content includes position
    note = validation.get_note(i=1, key="comparison_column_not_found")

    assert note is not None
    assert "missing_left" in note["text"]
    assert "for left=" in note["text"]
    assert "does not match any columns" in note["text"]


def test_comparison_column_not_found_note_between_right() -> None:
    """Test comparison_column_not_found note for missing RIGHT column in col_vals_between."""

    validation = (
        Validate(data=pl.DataFrame({"a": [5, 6, 5], "b": [4, 2, 3]}))
        .col_vals_between(columns="a", left=0, right=col("missing_right"))
        .interrogate()
    )

    # Check that eval_error is set
    assert validation.validation_info[0].eval_error is True

    # Check note content includes position
    note = validation.get_note(i=1, key="comparison_column_not_found")

    assert note is not None
    assert "missing_right" in note["text"]
    assert "for right=" in note["text"]
    assert "does not match any columns" in note["text"]


def test_comparison_column_not_found_note_outside() -> None:
    """Test comparison_column_not_found note for missing column in col_vals_outside."""

    validation = (
        Validate(data=pl.DataFrame({"a": [5, 6, 5], "b": [4, 2, 3]}))
        .col_vals_outside(columns="a", left=col("missing_low"), right=100)
        .interrogate()
    )

    # Check that eval_error is set
    assert validation.validation_info[0].eval_error is True

    # Check note content includes position
    note = validation.get_note(i=1, key="comparison_column_not_found")

    assert note is not None
    assert "missing_low" in note["text"]
    assert "for left=" in note["text"]


def test_comparison_column_not_found_note_multilingual() -> None:
    """Test that comparison_column_not_found note works in multiple languages."""

    # Test French
    validation_fr = (
        Validate(data=pl.DataFrame({"a": [5, 6], "b": [4, 2]}), lang="fr")
        .col_vals_gt(columns="a", value=col("missing"))
        .interrogate()
    )

    note_fr = validation_fr.get_note(i=1, key="comparison_column_not_found", format="markdown")

    assert note_fr is not None
    assert "La colonne de comparaison fournie" in note_fr or "comparaison" in note_fr
    assert "missing" in note_fr

    # Test Japanese
    validation_ja = (
        Validate(data=pl.DataFrame({"a": [5, 6], "b": [4, 2]}), lang="ja")
        .col_vals_gt(columns="a", value=col("missing"))
        .interrogate()
    )
    note_ja = validation_ja.get_note(i=1, key="comparison_column_not_found", format="markdown")

    assert note_ja is not None
    assert "比較列" in note_ja
    assert "missing" in note_ja


def test_comparison_column_not_found_note_multiple_methods() -> None:
    """Test comparison_column_not_found notes across different validation methods."""

    validation = (
        Validate(data=pl.DataFrame({"a": [5, 6, 5], "b": [4, 2, 3]}))
        .col_vals_gt(columns="a", value=col("miss1"))
        .col_vals_lt(columns="a", value=col("miss2"))
        .col_vals_ge(columns="a", value=col("miss3"))
        .interrogate()
    )

    # All three steps should have eval_error and comparison_column_not_found notes
    for i, col_name in enumerate(["miss1", "miss2", "miss3"], start=1):
        assert validation.validation_info[i - 1].eval_error is True

        note = validation.get_note(i=i, key="comparison_column_not_found")

        assert note is not None
        assert col_name in note["text"]


def test_column_error_notes_monospace_font() -> None:
    """Test that column names and parameter names use monospace font in HTML notes."""

    validation = (
        Validate(data=pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}))
        # Simple column error
        .col_vals_not_null(columns="missing_col")
        # Selector error
        .col_vals_gt(columns=starts_with("xyz_"), value=0)
        # Comparison column error without position
        .col_vals_gt(columns="a", value=col("missing_comp"))
        # Comparison column error with position
        .col_vals_between(columns="a", left=col("missing_left"), right=10)
        .interrogate()
    )

    # Check simple column error has monospace font
    note_1 = validation.get_note(i=1, key="column_not_found", format="markdown")

    assert "IBM Plex Mono" in note_1
    assert "missing_col" in note_1

    # Check selector error has monospace font
    note_2 = validation.get_note(i=2, key="no_columns_resolved", format="markdown")

    assert "IBM Plex Mono" in note_2
    assert "StartsWith" in note_2

    # Check comparison column error has monospace font for column name
    note_3 = validation.get_note(i=3, key="comparison_column_not_found", format="markdown")

    assert "IBM Plex Mono" in note_3
    assert "missing_comp" in note_3

    # Check comparison column error with position has monospace font for both column and parameter
    note_4 = validation.get_note(i=4, key="comparison_column_not_found", format="markdown")

    assert note_4.count("IBM Plex Mono") >= 2  # Should appear for both parameter and column
    assert "missing_left" in note_4
    assert "left=" in note_4


def test_process_data_dataframe_passthrough_pandas() -> None:
    pd = pytest.importorskip("pandas")

    # Create test DataFrame
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})

    # Process through the function
    result = _process_data(df)

    # Should be the same object
    assert result is df


def test_process_data_non_data_passthrough() -> None:
    test_cases = [
        42,  # Integer
        3.14,  # Float
        "not_a_file.txt",  # Random string
        ["list", "of", "items"],  # List
        {"key": "value"},  # Dict
        None,  # None
    ]

    for test_input in test_cases:
        result = _process_data(test_input)

        assert result is test_input


def test_process_data_csv_file_processing() -> None:
    pl = pytest.importorskip("polars")

    # Create test DataFrame and temporary CSV file
    df = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"], "c": [1.1, 2.2, 3.3]})

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        df.write_csv(f.name)
        csv_path = f.name

    try:
        # Process the CSV file
        result = _process_data(csv_path)

        # Should return a DataFrame
        assert hasattr(result, "columns") or hasattr(result, "shape")
        assert len(result) == 3  # Should have 3 rows

    finally:
        # Clean up
        Path(csv_path).unlink()


def test_process_data_csv_path_object_processing() -> None:
    pl = pytest.importorskip("polars")

    # Create test DataFrame and temporary CSV file
    df = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"], "c": [1.1, 2.2, 3.3]})

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        df.write_csv(f.name)
        path_obj = Path(f.name)

    try:
        # Process the Path object
        result = _process_data(path_obj)

        # Should return a DataFrame
        assert hasattr(result, "columns") or hasattr(result, "shape")
        assert len(result) == 3  # Should have 3 rows

    finally:
        # Clean up
        path_obj.unlink()


def test_process_data_parquet_file_processing() -> None:
    pl = pytest.importorskip("polars")

    # Create test DataFrame and temporary Parquet file
    df = pl.DataFrame({"x": [10, 20, 30], "y": ["a", "b", "c"], "z": [10.5, 20.5, 30.5]})

    with tempfile.NamedTemporaryFile(mode="w", suffix=".parquet", delete=False) as f:
        df.write_parquet(f.name)
        parquet_path = f.name

    try:
        # Process the Parquet file
        result = _process_data(parquet_path)

        # Should return a DataFrame
        assert hasattr(result, "columns") or hasattr(result, "shape")
        assert len(result) == 3  # Should have 3 rows

    finally:
        # Clean up
        Path(parquet_path).unlink()


@pytest.mark.parametrize("lazy", [False, True])
def test_process_data_file_names_with_glob_characters(tmp_path, lazy) -> None:
    # A file named like `orders[1].csv` is read itself, not taken as a pattern that matches
    # `orders1.csv`
    pl = pytest.importorskip("polars")

    for suffix, write in [(".csv", "write_csv"), (".parquet", "write_parquet")]:
        getattr(pl.DataFrame({"other": [1]}), write)(tmp_path / f"orders1{suffix}")
        getattr(pl.DataFrame({"wanted": [1]}), write)(tmp_path / f"orders[1]{suffix}")

        result = _process_data(str(tmp_path / f"orders[1]{suffix}"), lazy=lazy)
        assert result.collect_schema().names() == ["wanted"]


def test_process_data_nonexistent_file() -> None:
    # Test CSV
    with pytest.raises(FileNotFoundError):
        _process_data("nonexistent_file.csv")

    # Test Parquet
    with pytest.raises(FileNotFoundError):
        _process_data("nonexistent_file.parquet")


@pytest.mark.parametrize("data", ["claims.jsonl", Path("claims.jsonl"), "not a table"])
def test_validate_unreadable_string_raises_where_given(data) -> None:
    # A string that isn't a file, URL or connection string Pointblank reads is an error in
    # `Validate()`, not a later one about the type of the table
    with pytest.raises(ValueError, match="isn't a table Pointblank can read.*read_ndjson"):
        Validate(data=data)


def test_validate_unreadable_string_dataset_name_hint() -> None:
    with pytest.raises(ValueError, match=r"load_dataset\('small_table'\)"):
        Validate(data="small_table")


def test_validate_unreadable_string_names_the_parameter() -> None:
    tbl = pl.DataFrame({"x": [1, 2]})

    with pytest.raises(ValueError, match="`reference=` is the string 'ref.xlsx'"):
        Validate(data=tbl, reference="ref.xlsx")

    with pytest.raises(ValueError, match="`tbl=` is the string 'other.jsonl'"):
        Validate(data=tbl).col_vals_gt(columns="x", value=0).set_tbl(tbl="other.jsonl")


@pytest.mark.parametrize(
    "fn",
    [preview, missing_vals_tbl, get_row_count, get_column_count, pb.DataScan, pb.col_summary_tbl],
)
def test_unreadable_string_raises_in_table_functions(fn) -> None:
    with pytest.raises(ValueError, match="`data=` is the string 'claims.jsonl'"):
        fn("claims.jsonl")


def test_validate_without_data_is_unaffected() -> None:
    assert Validate(data=None).data is None


def test_process_data_processing_order() -> None:
    # This test ensures GitHub URLs are processed before connection strings
    # by mocking the individual processing functions

    test_input = "test_string"

    with (
        patch("pointblank.validate._process_github_url") as mock_github,
        patch("pointblank.validate._process_connection_string") as mock_conn,
        patch("pointblank.validate._process_csv_input") as mock_csv,
        patch("pointblank.validate._process_parquet_input") as mock_parquet,
    ):
        # Set up the mocks to pass through the input
        mock_github.return_value = test_input
        mock_conn.return_value = test_input
        mock_csv.return_value = test_input
        mock_parquet.return_value = test_input

        # Call the function
        result = _process_data(test_input)

        # Verify the order of calls
        mock_github.assert_called_once_with(test_input)
        mock_conn.assert_called_once_with(test_input)
        mock_csv.assert_called_once_with(test_input, lazy=False)
        mock_parquet.assert_called_once_with(test_input, lazy=False)

        # Verify result
        assert result == test_input


@patch("pointblank.validate._process_github_url")
def test_process_data_github_url_processing(mock_github) -> None:
    pl = pytest.importorskip("polars")

    # Mock the GitHub processing to return a DataFrame
    mock_df = pl.DataFrame({"test": [1, 2, 3]})
    mock_github.return_value = mock_df

    # Test with a GitHub URL
    github_url = "https://github.com/user/repo/blob/main/data.csv"
    result = _process_data(github_url)

    # Verify GitHub processing was called
    mock_github.assert_called_once_with(github_url)
    assert result is mock_df


def test_process_data_case_insensitive_extensions() -> None:
    pl = pytest.importorskip("polars")

    # Create test DataFrame
    df = pl.DataFrame({"test": [1, 2, 3]})

    # Test CSV with uppercase extension
    with tempfile.NamedTemporaryFile(mode="w", suffix=".CSV", delete=False) as f:
        df.write_csv(f.name)
        csv_path = f.name

    try:
        result = _process_data(csv_path)

        assert hasattr(result, "columns") or hasattr(result, "shape")
    finally:
        Path(csv_path).unlink()


def test_process_data_integration_with_validate_class() -> None:
    pl = pytest.importorskip("polars")

    # Create test DataFrame and temporary CSV file
    df = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"], "c": [1.1, 2.2, 3.3]})

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        df.write_csv(f.name)
        csv_path = f.name

    try:
        # Create a Validate instance with CSV path
        validation = Validate(data=csv_path)

        # The data should have been processed into a DataFrame
        assert hasattr(validation.data, "columns") or hasattr(validation.data, "shape")
        assert len(validation.data) == 3

    finally:
        # Clean up
        Path(csv_path).unlink()


def test_process_data_error_handling() -> None:
    # Test with invalid file paths
    with pytest.raises((FileNotFoundError, OSError)):
        _process_data("/invalid/path/file.csv")


def test_process_data_with_connection_string() -> None:
    with patch("pointblank.validate._process_connection_string") as mock_conn:
        mock_table = Mock()
        mock_conn.return_value = mock_table

        # Test that the function delegates to connection string processing
        result = _process_data("duckdb://test.db::table")

        # Should call _process_connection_string and return the result
        mock_conn.assert_called_once_with("duckdb://test.db::table")

        assert result == mock_table


def test_process_data_dataframe_goes_through_pipeline() -> None:
    pl = pytest.importorskip("polars")

    # Create test DataFrame
    df = pl.DataFrame({"test": [1, 2, 3]})

    with (
        patch("pointblank.validate._process_github_url") as mock_github,
        patch("pointblank.validate._process_connection_string") as mock_conn,
        patch("pointblank.validate._process_csv_input") as mock_csv,
        patch("pointblank.validate._process_parquet_input") as mock_parquet,
    ):
        # Set up the mocks to pass through the input (as they would for DataFrames)
        mock_github.return_value = df
        mock_conn.return_value = df
        mock_csv.return_value = df
        mock_parquet.return_value = df

        # Call the function with a DataFrame
        result = _process_data(df)

        # Should return the DataFrame after going through all processing functions
        assert result is df

        # All processing functions should have been called
        mock_github.assert_called_once_with(df)
        mock_conn.assert_called_once_with(df)
        mock_csv.assert_called_once_with(df, lazy=False)
        mock_parquet.assert_called_once_with(df, lazy=False)


def test_process_title_text() -> None:
    assert _process_title_text(title=None, tbl_name=None, lang="en") == ""
    assert (
        _process_title_text(title=":default:", tbl_name=None, lang="en") == "Pointblank Validation"
    )
    assert _process_title_text(title=":none:", tbl_name=None, lang="en") == ""
    assert (
        _process_title_text(title=":tbl_name:", tbl_name="tbl_name", lang="en")
        == "<code>tbl_name</code>"
    )
    assert _process_title_text(title=":tbl_name:", tbl_name=None, lang="en") == ""
    assert (
        _process_title_text(title="*Title*", tbl_name=None, lang="en") == "<p><em>Title</em></p>\n"
    )


@pytest.mark.parametrize(
    "input_value, expected_output",
    [
        (0, "0"),
        (1, "1.00"),
        (5, "5.00"),
        (10, "10.0"),
        (100, "100"),
        (999, "999"),
        (1000, "1.00K"),
        (10000, "10.0K"),
        (100000, "100K"),
        (999999, "1.00M"),
        (1000000, "1.00M"),
        (10000000, "10.0M"),
        (100000000, "100M"),
        (999999999, "1.00B"),
        (1000000000, "1.00B"),
        (10000000000, "10.0B"),
        (100000000000, "100B"),
    ],
)
def test_fmt_lg(input_value, expected_output) -> None:
    assert _fmt_lg(input_value, locale="en") == expected_output


def test_create_table_time_html() -> None:
    datetime_0 = datetime.datetime(2021, 1, 1, 0, 0, 0, 0)
    datetime_1_min_later = datetime.datetime(2021, 1, 1, 0, 1, 0, 0)

    assert _create_table_time_html(time_start=None, time_end=None) == ""
    assert "div" in _create_table_time_html(time_start=datetime_0, time_end=datetime_1_min_later)


def test_create_label_html() -> None:
    start_time = datetime.datetime(2021, 1, 1, 12, 30, 15, 123456)

    assert ">my label</span>" in _create_label_html(label="my label", start_time=start_time)
    assert ">2021-01-01|12:30:15</span>" in _create_label_html(label=None, start_time=start_time)
    assert "></span>" in _create_label_html(label=None, start_time=None)
    assert "None" not in _create_label_html(label=None, start_time=None)


def test_tabular_report_without_label_before_interrogation() -> None:
    validation = Validate(pl.DataFrame({"a": [1]})).col_vals_gt(columns="a", value=0)
    assert ">None<" not in validation.get_tabular_report().as_raw_html()

    # After interrogation, the start time is used as the label
    validation.interrogate()
    assert ">None<" not in validation.get_tabular_report().as_raw_html()
    assert validation.time_start is not None
    start_time_label = str(validation.time_start).split(".")[0].replace(" ", "|")
    assert f">{start_time_label}</span>" in validation.get_tabular_report().as_raw_html()


def test_create_table_type_html() -> None:
    assert _create_table_type_html(tbl_type=None, tbl_name="tbl_name") == ""
    assert _create_table_type_html(tbl_type="invalid", tbl_name="tbl_name") == ""
    assert "span" in _create_table_type_html(tbl_type="pandas", tbl_name="tbl_name")
    assert "span" in _create_table_type_html(tbl_type="pandas", tbl_name=None)
    assert _create_table_type_html(
        tbl_type="pandas", tbl_name="tbl_name"
    ) != _create_table_type_html(tbl_type="pandas", tbl_name=None)


def test_make_sublabel() -> None:
    from pointblank._utils_html import _make_sublabel

    result = _make_sublabel("P", "value")
    assert result is not None


def test_create_table_dims_html() -> None:
    from pointblank._utils_html import _create_table_dims_html

    result = _create_table_dims_html(columns=5, rows=100)
    assert "span" in result
    assert "100" in result
    assert "5" in result

    result_large = _create_table_dims_html(columns=20, rows=1_000_000)
    assert "1,000,000" in result_large


def test_light_mode() -> None:
    from great_tables import GT

    from pointblank._utils_html import _light_mode

    # On a dark page, the inline code of a table with an ID has the colors of a light page
    html = _light_mode(GT(pl.DataFrame({"a": [1]}), id="tbl")).as_raw_html()
    assert "body.quarto-dark #tbl code" in html
    assert 'body[data-jp-theme-light="false"] #tbl code' in html
    assert "body.quarto-dark" not in _light_mode(GT(pl.DataFrame({"a": [1]}))).as_raw_html()
    assert "color-scheme: light" in html and "color-scheme: dark" not in html


def _dark_check_reports():
    tbl = load_dataset("small_table")

    def validation():
        return (
            Validate(tbl, tbl_name="small_table", thresholds=(0.1, 0.2, 0.3), brief=True)
            .col_vals_gt(columns="d", value=1000)
            .col_schema_match(schema=Schema(columns=[("a",)]))
            .col_vals_lt(columns="a", value=8, segments="f")
            .interrogate()
        )

    runs = pb.MultiValidate(validation(), validation())
    return {
        "validation report": lambda: validation().get_tabular_report(),
        "validation report (not interrogated)": lambda: (
            Validate(tbl).col_vals_gt(columns="d", value=1000).get_tabular_report()
        ),
        "step report": lambda: validation().get_step_report(i=1),
        "schema step report": lambda: validation().get_step_report(i=2),
        "scorecard": lambda: validation().get_scorecard(),
        "segment scorecard": lambda: validation().get_scorecard(by="f"),
        "preview": lambda: preview(tbl),
        "missing values": lambda: missing_vals_tbl(tbl),
        "column summary": lambda: pb.col_summary_tbl(tbl),
        "multi-run summary": lambda: runs.get_tabular_report(mode="summary"),
        "multi-run wide": lambda: runs.get_tabular_report(mode="wide"),
        "multi-run scorecard": lambda: runs.get_scorecard(),
        "comparison": lambda: pb.compare(tbl, tbl).get_tabular_report(),
    }


@pytest.mark.parametrize("report", list(_dark_check_reports()))
def test_reports_stay_light_on_dark_pages(report) -> None:
    # A table turns dark on a dark page, but the colors of the reports are those of a light one
    html = _dark_check_reports()[report]().as_raw_html()
    assert "color-scheme: light" in html
    assert "color-scheme: dark" not in html


def test_multi_run_long_report_stays_light_on_dark_pages() -> None:
    # The long report is HTML of its own, around the reports of the runs
    validation = Validate(load_dataset("small_table")).col_vals_gt(columns="d", value=1000)
    html = pb.MultiValidate(validation.interrogate()).get_tabular_report().as_raw_html()
    assert "background-color: #FFFFFF; color-scheme: light;" in html.split("<style>")[0]


def test_pointblank_config_class() -> None:
    # Test the default configuration
    config = PointblankConfig()

    assert config.report_incl_header is True
    assert config.report_incl_footer is True
    assert config.preview_incl_header is True
    assert config.report_incl_dimensions is False
    assert config.dimension_map is None
    assert config.dimension_weights is None
    assert config.dimension_thresholds is None

    assert (
        str(config)
        == "PointblankConfig(report_incl_header=True, report_incl_footer=True, report_incl_footer_timings=True, report_incl_footer_notes=True, report_incl_dimensions=False, report_incl_extracts=True, preview_incl_header=True, dimension_map=None, dimension_weights=None, dimension_thresholds=None)"
    )


def test_preview_no_fail_pd_table() -> None:
    small_table = load_dataset(dataset="small_table", tbl_type="pandas")

    preview(small_table)
    preview(small_table, n_head=2)
    preview(small_table, n_tail=2)
    preview(small_table, n_head=2, n_tail=2)


def test_preview_no_fail_pl_table() -> None:
    small_table = load_dataset(dataset="small_table", tbl_type="polars")

    preview(small_table)
    preview(small_table, n_head=2)
    preview(small_table, n_tail=2)
    preview(small_table, n_head=2, n_tail=2)


def test_preview_no_fail_duckdb_table() -> None:
    small_table = load_dataset(dataset="small_table", tbl_type="duckdb")

    preview(small_table)
    preview(small_table, n_head=2)
    preview(small_table, n_tail=2)
    preview(small_table, n_head=2, n_tail=2)


def test_preview_no_fail_pyarrow_table() -> None:
    tbl = pa.table({"a": [1, 2, None, 4, 5, 6], "b": ["u", "v", "w", "x", "y", "z"]})

    preview(tbl)
    preview(tbl, columns_subset="b")

    html = preview(tbl, n_head=2, n_tail=2, incl_header=True).as_raw_html()
    assert ">PyArrow</span>" in html
    assert ">u<" in html and ">z<" in html
    assert ">w<" not in html


def test_step_report_pyarrow_table() -> None:
    tbl = pa.table({"a": [1, 2, None]})

    validation = Validate(data=tbl).col_vals_gt(columns="a", value=1).interrogate()

    validation.get_step_report(i=1)


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_preview_no_fail_pyspark_table() -> None:
    # Create a simple PySpark DataFrame to test the preview functionality
    spark = get_spark_session()

    # Create test data that covers the PySpark-specific code paths
    test_data = [
        (1, "apple", 2.5),
        (2, "banana", 1.8),
        (3, "cherry", 3.2),
        (4, "date", 4.1),
        (5, "elderberry", 2.9),
        (6, "fig", 1.5),
        (7, "grape", 3.8),
        (8, "honeydew", 2.1),
    ]

    schema = ["id", "fruit", "price"]
    spark_df = spark.createDataFrame(test_data, schema)

    # Test various preview scenarios that trigger lines 1562-1589
    # Basic preview: should use full dataset path
    preview(spark_df)

    # Head only: should use head sampling
    preview(spark_df, n_head=2)

    # Tail only: should use tail sampling
    preview(spark_df, n_tail=2)

    # Both head and tail should combine head/tail sampling
    preview(spark_df, n_head=2, n_tail=2)

    # Test edge case: empty tail when dataset is smaller than requested
    preview(spark_df, n_head=5, n_tail=10)  # More tail than available


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_preview_pyspark_edge_cases() -> None:
    # Test specific edge cases in PySpark preview
    spark = get_spark_session()

    # Import required types for empty DataFrame
    from pyspark.sql.types import StructType, StructField, IntegerType, StringType

    # Test with empty DataFrame (need explicit schema definitions for PySpark though)
    empty_schema = StructType(
        [StructField("id", IntegerType(), True), StructField("name", StringType(), True)]
    )
    empty_df = spark.createDataFrame([], empty_schema)
    preview(empty_df)  # Should handle empty DataFrame gracefully

    # Test with single row DataFrame
    single_row_data = [(1, "test")]
    single_df = spark.createDataFrame(single_row_data, ["id", "name"])
    preview(single_df, n_head=3, n_tail=3)  # Both exceed available rows

    # Test case where tail might be empty
    small_data = [(i, f"item_{i}") for i in range(1, 4)]  # Only 3 rows
    small_df = spark.createDataFrame(small_data, ["id", "name"])
    preview(small_df, n_head=2, n_tail=5)  # Tail exceeds available rows

    # Test large dataset to ensure head/tail logic works correctly
    large_data = [(i, f"item_{i}", i * 0.1) for i in range(1, 101)]  # 100 rows
    large_schema = ["id", "name", "value"]
    large_df = spark.createDataFrame(large_data, large_schema)

    # Various combinations to test different code paths
    preview(large_df, n_head=10, n_tail=0)  # Only head
    preview(large_df, n_head=0, n_tail=10)  # Only tail
    preview(large_df, n_head=5, n_tail=5)  # Balanced head/tail


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_preview_pyspark_with_nulls() -> None:
    # Test PySpark DataFrames with null values to ensure null detection works
    spark = get_spark_session()

    # Create test data with explicit null values
    test_data = [
        (1, "apple", 2.5),
        (2, None, 1.8),  # Null value in name column
        (None, "cherry", 3.2),  # Null value in id column
        (4, "date", None),  # Null value in price column
        (5, "elderberry", 2.9),
    ]

    schema = ["id", "fruit", "price"]
    spark_df = spark.createDataFrame(test_data, schema)

    # Test `preview()` with null values (`preview()` should highlight them properly)
    result = preview(spark_df, n_head=3, n_tail=2)

    # The result should be a GT object
    assert hasattr(result, "_build_data")

    # Test full dataset with nulls
    result_full = preview(spark_df)  # Should show all 5 rows
    assert hasattr(result_full, "_build_data")


def test_preview_large_head_tail_pd_table() -> None:
    small_table = load_dataset(dataset="small_table", tbl_type="pandas")
    preview(small_table, n_head=10, n_tail=10)


def test_preview_large_head_tail_pl_table() -> None:
    small_table = load_dataset(dataset="small_table", tbl_type="polars")
    preview(small_table, n_head=10, n_tail=10)


def test_preview_large_head_tail_duckdb_table() -> None:
    small_table = load_dataset(dataset="small_table", tbl_type="duckdb")
    preview(small_table, n_head=10, n_tail=10)


def test_preview_fails_head_tail_exceed_limit() -> None:
    small_table = load_dataset(dataset="small_table", tbl_type="pandas")

    with pytest.raises(ValueError):
        preview(small_table, n_head=100, n_tail=100)  # default limit is 50

    preview(small_table, n_head=100, n_tail=100, limit=300)


def test_preview_row_num_col_not_first() -> None:
    """Test that '_row_num_' column exists but is not the first column."""
    # Create a DataFrame with '_row_num_' column not in first position
    data = pd.DataFrame(
        {
            "a": [1, 2, 3],
            "_row_num_": [10, 20, 30],  # '_row_num_' exists but is not the first
            "b": [4, 5, 6],
        }
    )

    # This should lead to setting `has_leading_row_num_col = False`
    # because '_row_num_' exists but `data.columns[0] != "_row_num_"`
    # Use `show_row_numbers=False` to avoid conflict with existing '_row_num_' column
    result = preview(data, n_head=2, n_tail=1, show_row_numbers=False)

    # Verify the preview works correctly
    assert result is not None


def test_preview_ibis_table_to_pandas() -> None:
    """Test that an Ibis table is converted to Pandas (for preview) when Polars is unavailable."""
    pytest.importorskip("ibis")

    # Create a DuckDB/Ibis table
    duckdb_table = load_dataset(dataset="small_table", tbl_type="duckdb")

    # Mock `_select_df_lib()` to return a Pandas DF instead of a Polars DF
    import pandas as pd

    with patch("pointblank.validate._select_df_lib", return_value=pd):
        # This should go down the path where `data = data_subset.to_pandas()`
        # because `df_lib_name_gt` will be "pandas"
        result = preview(duckdb_table, n_head=2, n_tail=2)

        # Verify the preview works correctly
        assert result is not None


def test_gt_based_formatting_completely_avoids_vals_submodule() -> None:
    # Mock the vals.fmt_number to raise an error if called
    with patch(
        "pointblank.validate.vals.fmt_number", side_effect=ImportError("Pandas not available")
    ):
        # Our GT-based formatting should work without calling vals.fmt_number
        result = _format_single_number_with_gt(15432, n_sigfig=3, compact=True, locale="en")
        assert isinstance(result, str)
        assert "15" in result  # Should contain the formatted number


def test_polars_only_environment_simulation() -> None:
    # Create a large dataset that will trigger number formatting
    large_data = pl.DataFrame(
        {
            "id": range(1, 20001),  # 20,000 rows to trigger large number formatting
            "amount": [i * 1000 for i in range(1, 20001)],  # Large values that need formatting
        }
    )

    # Test validation with large numbers; this uses our GT-based formatting
    validator = Validate(data=large_data, tbl_name="polars_large_test")
    result = validator.col_vals_gt(columns="amount", value=0).interrogate()

    # Generate tabular report that should work without any Pandas dependency
    report = result.get_tabular_report()

    assert report is not None
    assert isinstance(report, GT.GT)

    # Verify the validation worked correctly
    assert len(result.validation_info) == 1
    assert result.validation_info[0].all_passed == True


def test_gt_based_threshold_formatting() -> None:
    data = pl.DataFrame({"scores": [85, 92, 78, 88, 95, 82, 76, 90, 87, 93]})

    # Use large threshold values that will trigger formatting
    thresholds = Thresholds(warning=15000, error=25000, critical=35000)

    validator = Validate(data=data, tbl_name="gt_threshold_test", thresholds=thresholds)
    result = validator.col_vals_gt(columns="scores", value=70).interrogate()

    # Generate tabular report with threshold formatting
    report = result.get_tabular_report()

    assert report is not None
    assert isinstance(report, GT.GT)


def test_gt_formatting_preserves_accuracy() -> None:
    test_values = [1000, 12345, 999999, 1000000, 10000000]

    for value in test_values:
        # Our GT-based approach
        gt_result = _format_single_number_with_gt(value, n_sigfig=3, compact=True, locale="en")

        # Original vals approach (for comparison)
        original_result = vals.fmt_number(value, n_sigfig=3, compact=True, locale="en")[0]

        # Results should be identical
        assert gt_result == original_result, (
            f"Mismatch for {value}: GT={gt_result}, Original={original_result}"
        )


def test_polars_df_lib_parameter_uses_gt_formatting() -> None:
    # Create test data with large numbers
    data = pl.DataFrame({"large_numbers": [15000, 25000, 35000, 45000, 55000]})

    validator = Validate(data=data, tbl_name="df_lib_test")
    result = validator.col_vals_gt(columns="large_numbers", value=10000).interrogate()

    # This should use GT-based formatting internally since we're using Polars
    report = result.get_tabular_report()

    assert report is not None
    assert isinstance(report, GT.GT)


def test_comprehensive_polars_validation_scenario() -> None:
    # Create realistic business data with large monetary values
    business_data = pl.DataFrame(
        {
            "transaction_id": range(1, 50001),  # 50,000 transactions
            "amount_usd": [round(random.uniform(100, 100000), 2) for _ in range(50000)],
            "customer_id": [f"CUST_{i:06d}" for i in range(1, 50001)],
            "processed": [True] * 49995 + [False] * 5,  # 5 unprocessed transactions
        }
    )

    # Complex validation with multiple steps and large numbers
    validator = Validate(
        data=business_data,
        tbl_name="business_transactions",
        thresholds=Thresholds(warning=10, error=50, critical=100),
    )

    result = (
        validator.col_vals_gt(columns="amount_usd", value=0)  # All amounts should be positive
        .col_vals_not_null(columns="customer_id")  # All should have customer ID
        .col_vals_not_null(columns="processed")  # All should have processed status
        .interrogate()
    )

    # Generate comprehensive validation report
    report = result.get_tabular_report()

    assert report is not None
    assert isinstance(report, GT.GT)

    # Verify validation results
    assert len(result.validation_info) == 3
    assert result.validation_info[0].all_passed == True  # All amounts > 0
    assert result.validation_info[1].all_passed == True  # All have customer_id
    assert result.validation_info[2].all_passed == True  # All have processed status


def test_polars_vs_pandas_formatting_consistency() -> None:
    large_number = 15432
    test_units = [12000, 15000, 20000]
    active = [True, True, True]

    # Test with Polars context
    fmt_result_pl = _fmt_lg(large_number, locale="en", df_lib=pl)
    units_result_pl = _transform_test_units(test_units, True, active, "en", df_lib=pl)

    # Test with Pandas context
    fmt_result_pd = _fmt_lg(large_number, locale="en", df_lib=pd)
    units_result_pd = _transform_test_units(test_units, True, active, "en", df_lib=pd)

    # Results should be identical
    assert fmt_result_pl == fmt_result_pd
    assert units_result_pl == units_result_pd


def test_polars_dataset_large_numbers_integration() -> None:
    # Create large dataset that will trigger formatting
    large_data = pl.DataFrame(
        {
            "id": range(1, 15001),  # 15,000 rows to trigger large number formatting
            "value": [i * 1000 for i in range(1, 15001)],  # Large values
        }
    )

    # Create validation workflow
    validator = Validate(data=large_data, tbl_name="polars_large_integration_test")
    result = validator.col_vals_gt(columns="value", value=0).interrogate()

    # Verify that formatting functions receive correct df_lib parameter
    # by checking that the report generates successfully
    report = result.get_tabular_report()

    assert report is not None
    assert isinstance(report, GT.GT)

    # Verify the data characteristics that would trigger our formatting
    assert result.validation_info[0].n >= 10000  # Large number of test units


def test_polars_with_thresholds_integration() -> None:
    # Create test data
    data = pl.DataFrame(
        {
            "scores": [85, 92, 78, 88, 95, 82, 76, 90, 84, 89] * 1000  # 10k rows for large numbers
        }
    )

    # Use thresholds that will be formatted as large numbers
    thresholds = Thresholds(warning=5000, error=8000, critical=9500)

    validator = Validate(
        data=data, tbl_name="polars_threshold_integration_test", thresholds=thresholds
    )
    result = validator.col_vals_gt(columns="scores", value=70).interrogate()

    # Generate tabular report with threshold formatting
    report = result.get_tabular_report()

    assert report is not None
    assert isinstance(report, GT.GT)


def test_dataframe_library_selection_integration() -> None:
    # This test verifies that the `df_lib=` parameter is correctly passed through
    # the entire call chain in `get_tabular_report()`

    # Create a Polars dataset
    data = pl.DataFrame(
        {
            "values": [10000, 20000, 30000, 40000, 50000] * 2000  # 10k rows for formatting
        }
    )

    validator = Validate(data=data, tbl_name="df_lib_selection_test")
    result = validator.col_vals_gt(columns="values", value=5000).interrogate()

    # Mock the formatting functions to verify they receive the correct df_lib parameter

    original_transform_test_units = __import__(
        "pointblank.validate", fromlist=["_transform_test_units"]
    )._transform_test_units
    original_create_thresholds_html = __import__(
        "pointblank.validate", fromlist=["_create_thresholds_html"]
    )._create_thresholds_html

    with (
        patch("pointblank.validate._transform_test_units") as mock_test_units,
        patch("pointblank.validate._create_thresholds_html") as mock_thresholds,
    ):
        # Set up mocks to call original functions and capture df_lib parameter
        mock_test_units.side_effect = original_transform_test_units
        mock_thresholds.side_effect = original_create_thresholds_html

        # Generate report
        report = result.get_tabular_report()

        # Verify that formatting functions were called with df_lib parameter
        assert mock_test_units.called

        # Check that df_lib was passed (should be polars module)
        called_args = mock_test_units.call_args

        assert "df_lib" in called_args.kwargs

        df_lib_arg = called_args.kwargs["df_lib"]

        assert df_lib_arg is not None
        assert hasattr(df_lib_arg, "DataFrame")  # Should be a DataFrame library


def test_backward_compatibility_df_lib_none() -> None:
    # Test that functions work correctly when df_lib=None (backward compatibility)
    large_number = 15432
    result = _fmt_lg(large_number, locale="en", df_lib=None)

    assert isinstance(result, str)
    assert "15" in result

    test_units = [12000, 15000, 20000]
    active = [True, True, True]
    result = _transform_test_units(test_units, True, active, "en", df_lib=None)

    assert isinstance(result, list)
    assert len(result) == 3

    thresholds = Thresholds(warning=10000, error=15000, critical=20000)
    result = _create_thresholds_html(thresholds, "en", df_lib=None)

    assert isinstance(result, str)
    assert "WARNING" in result


def test_threshold_formatting_html_edge_cases() -> None:
    """Test HTML formatting edge cases for thresholds."""
    # Empty thresholds returns empty string
    result = _create_thresholds_html(Thresholds(), "en")

    assert result == ""

    # Very small fraction (<0.01)
    thresholds = Thresholds(warning=0.005)
    result = _create_thresholds_html(thresholds, "en")

    assert "0.005" in result or "WARNING" in result

    # Zero fraction
    thresholds = Thresholds(warning=0.0)
    result = _create_thresholds_html(thresholds, "en")

    assert "0" in result

    # Absolute count threshold
    thresholds = Thresholds(warning=100, error=200)
    result = _create_thresholds_html(thresholds, "en")

    assert "100" in result
    assert "200" in result


def test_threshold_formatting_text_edge_cases() -> None:
    """Test text formatting edge cases for thresholds."""
    # Empty thresholds returns empty string
    result = _create_local_threshold_note_text(Thresholds())

    assert result == ""

    # Very small fraction (<0.01)
    thresholds = Thresholds(warning=0.005)
    result = _create_local_threshold_note_text(thresholds)

    assert "<0.01" in result

    # Zero fraction
    thresholds = Thresholds(warning=0.0)
    result = _create_local_threshold_note_text(thresholds)

    assert "0" in result

    # All threshold levels
    thresholds = Thresholds(warning=0.1, error=0.2, critical=0.3)
    result = _create_local_threshold_note_text(thresholds)

    assert "W:" in result
    assert "E:" in result
    assert "C:" in result

    # Integer counts
    thresholds = Thresholds(warning=5, error=10, critical=15)
    result = _create_local_threshold_note_text(thresholds)

    assert "5" in result
    assert "10" in result
    assert "15" in result


def test_helper_function_edge_cases() -> None:
    # Test with edge case values
    result1 = _format_single_number_with_gt(0, n_sigfig=3, df_lib=pl)

    assert result1 == "0"

    result2 = _format_single_float_with_gt(0.0, decimals=2, df_lib=pd)

    assert result2 == "0.00"

    # Test with None df_lib (should default to Polars)
    result3 = _format_single_number_with_gt(42, n_sigfig=3, df_lib=None)

    assert isinstance(result3, str)

    # Test with very large numbers
    result4 = _format_single_number_with_gt(1000000, n_sigfig=3, df_lib=pl)

    assert isinstance(result4, str)
    assert result4 != "1000000"  # Should be formatted

    # Test with very small numbers
    result5 = _format_single_float_with_gt(0.000001, decimals=6, df_lib=pd)

    assert isinstance(result5, str)


def test_large_numbers_formatting_polars() -> None:
    # Create a Polars DataFrame with large values that would trigger large-valueformatting
    large_data = pl.DataFrame(
        {
            "id": range(1, 15001),  # 15,000 rows to trigger large number formatting
            "value": [i * 1000 for i in range(1, 15001)],  # Large values
        }
    )

    # Test validation with large numbers
    validator = Validate(data=large_data, tbl_name="large_polars_data")
    result = validator.col_vals_gt(columns="value", value=0).interrogate()

    # Generate tabular report that should not fail with Pandas dependency error
    try:
        report = result.get_tabular_report()

        assert report is not None
        assert isinstance(report, GT.GT)  # Should be a Great Tables object
    except ImportError as e:
        if "pandas" in str(e).lower():
            pytest.fail("Hidden Pandas dependency detected in large number formatting")
        else:
            raise


def test_large_numbers_formatting_pandas() -> None:
    # Create a Pandas DataFrame with large values
    large_data = pd.DataFrame(
        {
            "id": range(1, 15001),  # 15,000 rows to trigger large number formatting
            "value": [i * 1000 for i in range(1, 15001)],  # Large values
        }
    )

    # Test validation with large numbers
    validator = Validate(data=large_data, tbl_name="large_pandas_data")
    result = validator.col_vals_gt(columns="value", value=0).interrogate()

    # Generate tabular report that should work as before
    report = result.get_tabular_report()

    assert report is not None
    assert isinstance(report, GT.GT)  # Should be a Great Tables object


def test_thresholds_formatting_polars() -> None:
    data = pl.DataFrame(
        {
            "x": [1, 2, 3, 4, 5],
            "y": [10000, 20000, 30000, 40000, 50000],  # Large threshold values
        }
    )

    # Use thresholds that will be formatted as large numbers
    thresholds = Thresholds(warning=15000, error=25000, critical=35000)

    validator = Validate(data=data, tbl_name="threshold_test", thresholds=thresholds)
    result = validator.col_vals_lt(columns="y", value=45000).interrogate()

    # Generate tabular report with threshold formatting
    try:
        report = result.get_tabular_report()

        assert report is not None
        assert isinstance(report, GT.GT)
    except ImportError as e:
        if "pandas" in str(e).lower():
            pytest.fail("Hidden Pandas dependency detected in threshold formatting")
        else:
            raise


def test_thresholds_formatting_pandas() -> None:
    data = pd.DataFrame(
        {
            "x": [1, 2, 3, 4, 5],
            "y": [10000, 20000, 30000, 40000, 50000],  # Large threshold values
        }
    )

    # Use thresholds that will be formatted as large numbers
    thresholds = Thresholds(warning=15000, error=25000, critical=35000)

    validator = Validate(data=data, tbl_name="threshold_test", thresholds=thresholds)
    result = validator.col_vals_lt(columns="y", value=45000).interrogate()

    # Generate tabular report with threshold formatting
    report = result.get_tabular_report()

    assert report is not None
    assert isinstance(report, GT.GT)


def test_multiple_validation_steps_formatting_polars() -> None:
    data = pl.DataFrame(
        {
            "count": [12000, 15000, 18000, 22000, 25000],
            "amount": [1200.50, 1500.75, 1800.25, 2200.00, 2500.99],
            "id": range(1, 6),
        }
    )

    validator = Validate(data=data, tbl_name="multi_step_test")
    result = (
        validator.col_vals_gt(columns="count", value=10000)
        .col_vals_between(columns="amount", left=1000, right=3000)
        .col_vals_not_null(columns="id")
        .interrogate()
    )

    # Generate tabular report with multiple validation steps
    try:
        report = result.get_tabular_report()

        assert report is not None
        assert isinstance(report, GT.GT)

        # Should have 3 validation steps
        assert len(result.validation_info) == 3
    except ImportError as e:
        if "pandas" in str(e).lower():
            pytest.fail("Hidden Pandas dependency detected in multi-step validation formatting")
        else:
            raise


def test_multiple_validation_steps_formatting_pandas() -> None:
    data = pd.DataFrame(
        {
            "count": [12000, 15000, 18000, 22000, 25000],
            "amount": [1200.50, 1500.75, 1800.25, 2200.00, 2500.99],
            "id": range(1, 6),
        }
    )

    validator = Validate(data=data, tbl_name="multi_step_test")
    result = (
        validator.col_vals_gt(columns="count", value=10000)
        .col_vals_between(columns="amount", left=1000, right=3000)
        .col_vals_not_null(columns="id")
        .interrogate()
    )

    # Generate tabular report with multiple validation steps
    report = result.get_tabular_report()

    assert report is not None
    assert isinstance(report, GT.GT)

    # Should have 3 validation steps
    assert len(result.validation_info) == 3


def test_fmt_lg_function_with_polars() -> None:
    large_number = 15432
    result = _fmt_lg(large_number, locale="en", df_lib=pl)

    # Should return a formatted string (Great Tables formatting)
    assert isinstance(result, str)
    assert "15" in result  # Should contain the formatted number


def test_fmt_lg_function_with_pandas() -> None:
    large_number = 15432
    result = _fmt_lg(large_number, locale="en", df_lib=pd)

    # Should return a formatted string (Great Tables formatting)
    assert isinstance(result, str)
    assert "15" in result  # Should contain the formatted number


def test_fmt_lg_function_backward_compatibility() -> None:
    large_number = 15432

    # Test without df_lib parameter (original behavior)
    result = _fmt_lg(large_number, locale="en", df_lib=None)

    # Should still work (fallback behavior)
    assert isinstance(result, str)
    assert "15" in result  # Should contain the formatted number


def test_gt_based_formatting_helpers() -> None:
    # Test single number formatting
    result = _format_single_number_with_gt(15432, n_sigfig=3, compact=True, locale="en")

    assert isinstance(result, str)
    assert "15" in result

    # Test single float formatting
    result = _format_single_float_with_gt(123.456, decimals=2, locale="en")

    assert isinstance(result, str)
    assert "123" in result

    # Test single integer formatting
    result = _format_single_integer_with_gt(12345, locale="en")

    assert isinstance(result, str)
    assert "12" in result


def test_edge_case_small_numbers_polars() -> None:
    small_data = pl.DataFrame(
        {
            "id": range(1, 11),  # Small dataset
            "value": [i for i in range(1, 11)],  # Small values
        }
    )

    validator = Validate(data=small_data, tbl_name="small_polars_data")
    result = validator.col_vals_gt(columns="value", value=0).interrogate()

    # Should work without formatting issues
    report = result.get_tabular_report()

    assert report is not None
    assert isinstance(report, GT.GT)


def test_edge_case_empty_validation_results() -> None:
    data = pl.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})

    # Validation that should pass for all rows
    validator = Validate(data=data, tbl_name="empty_failures_test")
    result = validator.col_vals_gt(columns="x", value=0).interrogate()

    # Should generate report even with no failures
    report = result.get_tabular_report()

    assert report is not None
    assert isinstance(report, GT.GT)


def test_mixed_data_types_formatting() -> None:
    data = pl.DataFrame(
        {
            "integers": [10000, 20000, 30000],
            "floats": [1000.5, 2000.75, 3000.25],
            "strings": ["a", "b", "c"],
        }
    )

    validator = Validate(data=data, tbl_name="mixed_types_test")
    result = (
        validator.col_vals_gt(columns="integers", value=5000)
        .col_vals_gt(columns="floats", value=500.0)
        .col_vals_not_null(columns="strings")
        .interrogate()
    )

    # Should handle mixed types without formatting errors
    try:
        report = result.get_tabular_report()

        assert report is not None
        assert isinstance(report, GT.GT)
    except ImportError as e:
        if "pandas" in str(e).lower():
            pytest.fail("Hidden Pandas dependency detected with mixed data types")
        else:
            raise


def test_pandas_only_users_scenario() -> None:
    # Test GT-based helper functions work with Pandas
    result_num = _format_single_number_with_gt(15432, df_lib=pd)

    assert isinstance(result_num, str)
    assert "15" in result_num

    result_float = _format_single_float_with_gt(123.456, decimals=2, df_lib=pd)

    assert isinstance(result_float, str)
    assert "123" in result_float

    # Test full validation workflow with Pandas DataFrame
    data = pd.DataFrame(
        {"values": [1000, 15000, 25000, 30000, 45000], "category": ["A", "B", "A", "C", "B"]}
    )

    thresholds = Thresholds(warning=1000, error=2000, critical=3000)

    validation = (
        Validate(data=data, tbl_name="pandas_users_test", thresholds=thresholds)
        .col_vals_gt(columns="values", value=0)
        .col_vals_in_set(columns="category", set=["A", "B", "C"])
        .interrogate()
    )

    # Generate tabular report
    report = validation.get_tabular_report()

    assert report is not None
    assert isinstance(report, GT.GT)


def test_polars_only_users_scenario() -> None:
    # Test GT-based helper functions work with Polars
    result_num = _format_single_number_with_gt(15432, df_lib=pl)

    assert isinstance(result_num, str)
    assert "15" in result_num

    result_float = _format_single_float_with_gt(123.456, decimals=2, df_lib=pl)

    assert isinstance(result_float, str)
    assert "123" in result_float

    # Test full validation workflow with Polars DataFrame
    data = pl.DataFrame(
        {"values": [1000, 15000, 25000, 30000, 45000], "category": ["A", "B", "A", "C", "B"]}
    )

    thresholds = Thresholds(warning=1000, error=2000, critical=3000)

    validation = (
        Validate(data=data, tbl_name="polars_users_test", thresholds=thresholds)
        .col_vals_gt(columns="values", value=0)
        .col_vals_in_set(columns="category", set=["A", "B", "C"])
        .interrogate()
    )

    # Generate tabular report
    report = validation.get_tabular_report()

    assert report is not None
    assert isinstance(report, GT.GT)


def test_both_libraries_users_scenario() -> None:
    test_value = 15432

    # Test that formatting is consistent between libraries
    pl_result = _format_single_number_with_gt(test_value, df_lib=pl)
    pd_result = _format_single_number_with_gt(test_value, df_lib=pd)

    # Results should be identical
    assert pl_result == pd_result, (
        f"Formatting inconsistency: Polars={pl_result}, Pandas={pd_result}"
    )

    # Test with Polars DataFrame (should use Polars formatting internally)
    pl_data = pl.DataFrame({"values": [1000, 15000, 25000]})
    pl_validation = Validate(pl_data).col_vals_gt(columns="values", value=0).interrogate()
    pl_report = pl_validation.get_tabular_report()

    assert pl_report is not None

    # Test with Pandas DataFrame (should use Pandas formatting internally)
    pd_data = pd.DataFrame({"values": [1000, 15000, 25000]})
    pd_validation = Validate(pd_data).col_vals_gt(columns="values", value=0).interrogate()
    pd_report = pd_validation.get_tabular_report()

    assert pd_report is not None


def test_dataframe_library_preference_in_gt_formatting() -> None:
    # When both libraries are available, the specific df_lib parameter should be respected
    large_data = pl.DataFrame(
        {
            "values": [10000, 20000, 30000] * 3000  # 9000 rows to trigger formatting
        }
    )

    validation = Validate(data=large_data, tbl_name="library_preference_test")
    result = validation.col_vals_gt(columns="values", value=5000).interrogate()

    # Should use Polars-based formatting since the input data is Polars
    report = result.get_tabular_report()

    assert report is not None
    assert isinstance(report, GT.GT)

    # Test that formatting functions can handle both library types
    pl_formatted = _fmt_lg(15432, locale="en", df_lib=pl)
    pd_formatted = _fmt_lg(15432, locale="en", df_lib=pd)

    # Should produce identical results
    assert pl_formatted == pd_formatted


def test_gt_helper_functions_default_behavior() -> None:
    # When df_lib=None, should default to Polars (if available)
    result_num = _format_single_number_with_gt(15432, df_lib=None)

    assert isinstance(result_num, str)
    assert "15" in result_num

    result_float = _format_single_float_with_gt(123.456, decimals=2, df_lib=None)

    assert isinstance(result_float, str)
    assert "123" in result_float


def test_load_dataset_neither_polars_nor_pandas_available() -> None:
    with patch("pointblank.validate._is_lib_present") as mock_is_lib:
        # Mock both polars and pandas as not available
        mock_is_lib.return_value = False

        with pytest.raises(ImportError, match="The Polars library is not installed"):
            load_dataset("small_table", tbl_type="polars")


def test_csv_polars_fails_pandas_fallback() -> None:
    # Create a temporary CSV file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as tmp:
        tmp.write("col1,col2\n1,2\n3,4\n")
        csv_path = tmp.name

    try:
        with patch("pointblank.validate._is_lib_present") as mock_is_lib:

            def side_effect(lib_name):
                return lib_name in ["pandas"]  # Only pandas available

            mock_is_lib.side_effect = side_effect

            # Mock polars module to not be available
            with patch.dict("sys.modules", {"polars": None}):
                # This should trigger the Pandas fallback
                result = _process_csv_input(csv_path)

                # Should succeed with pandas
                assert result is not None

    finally:
        os.unlink(csv_path)


def test_csv_both_polars_and_pandas_fail() -> None:
    # Create a temporary CSV file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as tmp:
        tmp.write("col1,col2\n1,2\n3,4\n")
        csv_path = tmp.name

    try:
        with patch("pointblank.validate._is_lib_present") as mock_is_lib:
            mock_is_lib.return_value = False  # Neither available

            with pytest.raises(ImportError, match="Neither Polars nor Pandas is available"):
                _process_csv_input(csv_path)

    finally:
        os.unlink(csv_path)


def test_csv_pandas_only_fails() -> None:
    # Create a temporary CSV file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as tmp:
        tmp.write("col1,col2\n1,2\n3,4\n")
        csv_path = tmp.name

    try:
        with patch("pointblank.validate._is_lib_present") as mock_is_lib:

            def side_effect(lib_name):
                return lib_name == "pandas"

            mock_is_lib.side_effect = side_effect

            with patch("pandas.read_csv") as mock_pd_read:
                # Make pandas reading fail
                mock_pd_read.side_effect = Exception("Pandas read failed")

                with pytest.raises(RuntimeError, match="Failed to read CSV file with Pandas"):
                    _process_csv_input(csv_path)

    finally:
        os.unlink(csv_path)


def test_csv_polars_first_then_pandas_fallback() -> None:
    # Create a temporary CSV file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as tmp:
        tmp.write("col1,col2\n1,2\n3,4\n")
        csv_path = tmp.name

    try:
        # Both libraries available, but make polars fail
        with patch("pointblank.validate._is_lib_present") as mock_is_lib:
            mock_is_lib.return_value = True  # Both available

            # Mock polars to raise an exception when reading CSV
            with patch("polars.read_csv") as mock_pl_read:
                mock_pl_read.side_effect = Exception("Polars read failed")

                # This should catch the exception and fallback to pandas
                result = _process_csv_input(csv_path)
                assert result is not None

    finally:
        os.unlink(csv_path)


def test_parquet_polars_fails_pandas_succeeds_single_file() -> None:
    # Create a temporary parquet file
    df = pd.DataFrame({"col1": [1, 2, 3], "col2": [4, 5, 6]})

    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
        df.to_parquet(tmp.name)
        parquet_path = tmp.name

    try:
        # Both libraries available, but make polars fail
        with patch("pointblank.validate._is_lib_present") as mock_is_lib:
            mock_is_lib.return_value = True  # Both available

            # Mock polars to raise an exception when reading parquet
            with patch("polars.read_parquet") as mock_pl_read:
                mock_pl_read.side_effect = Exception("Polars read failed")

                # This should trigger the Pandas fallback
                result = _process_parquet_input(parquet_path)

                assert result is not None

    finally:
        os.unlink(parquet_path)


def test_parquet_polars_fails_pandas_succeeds_multiple_files() -> None:
    # Create temporary parquet files
    df1 = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
    df2 = pd.DataFrame({"col1": [5, 6], "col2": [7, 8]})

    with tempfile.TemporaryDirectory() as tmpdir:
        path1 = os.path.join(tmpdir, "file1.parquet")
        path2 = os.path.join(tmpdir, "file2.parquet")
        df1.to_parquet(path1)
        df2.to_parquet(path2)

        # Use glob pattern to match multiple files
        glob_pattern = os.path.join(tmpdir, "*.parquet")

        # Both libraries available, but make polars fail
        with patch("pointblank.validate._is_lib_present") as mock_is_lib:
            mock_is_lib.return_value = True  # Both available

            # Mock polars to raise an exception
            with patch("polars.read_parquet") as mock_pl_read:
                mock_pl_read.side_effect = Exception("Polars read failed")

                # This should trigger pandas fallback for multiple files
                result = _process_parquet_input(glob_pattern)

                assert result is not None

                # Should have concatenated both files
                assert len(result) == 4  # 2 rows from each file


def test_parquet_pandas_only_available_single_file() -> None:
    # Create a temporary parquet file
    df = pd.DataFrame({"col1": [1, 2, 3], "col2": [4, 5, 6]})

    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
        df.to_parquet(tmp.name)
        parquet_path = tmp.name

    try:
        with patch("pointblank.validate._is_lib_present") as mock_is_lib:

            def side_effect(lib_name) -> bool:
                if lib_name == "polars":
                    return False
                elif lib_name == "pandas":
                    return True
                return False

            mock_is_lib.side_effect = side_effect

            # This should use Pandas directly
            result = _process_parquet_input(parquet_path)

            assert result is not None
            assert len(result) == 3

    finally:
        os.unlink(parquet_path)


def test_parquet_pandas_only_available_multiple_files() -> None:
    # Create temporary parquet files
    df1 = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
    df2 = pd.DataFrame({"col1": [5, 6], "col2": [7, 8]})

    with tempfile.TemporaryDirectory() as tmpdir:
        path1 = os.path.join(tmpdir, "file1.parquet")
        path2 = os.path.join(tmpdir, "file2.parquet")
        df1.to_parquet(path1)
        df2.to_parquet(path2)

        # Use glob pattern to match multiple files
        glob_pattern = os.path.join(tmpdir, "*.parquet")

        with patch("pointblank.validate._is_lib_present") as mock_is_lib:

            def side_effect(lib_name) -> bool:
                if lib_name == "polars":
                    return False
                elif lib_name == "pandas":
                    return True
                return False

            mock_is_lib.side_effect = side_effect

            # This should use pandas directly for multiple files
            result = _process_parquet_input(glob_pattern)

            assert result is not None

            # Should have concatenated both files
            assert len(result) == 4


def test_parquet_neither_library_available() -> None:
    with tempfile.NamedTemporaryFile(suffix=".parquet") as tmp:
        with patch("pointblank.validate._is_lib_present") as mock_is_lib:
            mock_is_lib.return_value = False  # Neither available

            with pytest.raises(ImportError, match="Neither Polars nor Pandas is available"):
                _process_parquet_input(tmp.name)


def test_parquet_pandas_fails_when_only_pandas_available() -> None:
    with tempfile.NamedTemporaryFile(suffix=".parquet") as tmp:
        with patch("pointblank.validate._is_lib_present") as mock_is_lib:

            def side_effect(lib_name):
                return lib_name == "pandas"

            mock_is_lib.side_effect = side_effect

            with patch("pandas.read_parquet") as mock_pd_read:
                mock_pd_read.side_effect = Exception("Pandas read failed")

                with pytest.raises(RuntimeError, match="Failed to read Parquet file"):
                    _process_parquet_input(tmp.name)


def test_connect_to_table_ibis_not_available() -> None:
    # Patch it where it's actually called in the validate module
    with patch("pointblank.validate._is_lib_present", return_value=False):
        with pytest.raises(ImportError, match="The Ibis library is not installed"):
            connect_to_table("duckdb://test.db::table")


def test_print_database_tables_ibis_not_available() -> None:
    with patch("pointblank.validate._is_lib_present") as mock_is_lib:
        mock_is_lib.return_value = False  # Ibis not available

        with pytest.raises(ImportError, match="The Ibis library is not installed"):
            print_database_tables("duckdb://test.db")


def test_connect_to_table_no_table_specified_with_tables() -> None:
    with patch("pointblank.validate._is_lib_present") as mock_is_lib:
        mock_is_lib.return_value = True

        # Mock ibis module
        mock_ibis = Mock()
        mock_conn = Mock()
        mock_conn.list_tables.return_value = ["table1", "table2", "table3"]
        mock_ibis.connect.return_value = mock_conn

        with patch.dict("sys.modules", {"ibis": mock_ibis}):
            # This should trigger the error path for missing table specification
            with pytest.raises(ValueError) as exc_info:
                connect_to_table("duckdb://test.db")  # No :: table specification

            error_msg = str(exc_info.value)

            assert "No table specified in connection string" in error_msg
            assert "Available tables in the database:" in error_msg
            assert "table1" in error_msg
            assert "table2" in error_msg
            assert "table3" in error_msg
            assert "duckdb://test.db::table1" in error_msg


def test_print_database_tables_table_specified() -> None:
    with patch("pointblank.validate._is_lib_present") as mock_is_lib:
        mock_is_lib.return_value = True

        # Mock ibis module
        mock_ibis = Mock()
        mock_conn = Mock()
        mock_ibis.connect.return_value = mock_conn

        with patch.dict("sys.modules", {"ibis": mock_ibis}):
            # This should trigger the error path for including table spec when not allowed
            with pytest.raises(ValueError) as exc_info:
                print_database_tables("duckdb:///superbadpath.ddb::fogel_table")

            error_msg = str(exc_info.value)
            assert (
                "Connection string should not include table specification (::table_name)"
                in error_msg
            )
            assert "You've supplied: duckdb:///superbadpath.ddb::fogel_table" in error_msg
            assert (
                "Expected format: 'duckdb:///path/to/database.ddb' (without ::table_name)"
                in error_msg
            )
            assert "duckdb:///superbadpath.ddb::fogel_table" in error_msg


def test_print_database_tables_names_returned() -> None:
    pytest.importorskip("ibis")

    # Create a temporary DuckDB database file
    with tempfile.NamedTemporaryFile(suffix=".ddb", delete=False) as tmp_file:
        temp_db_path = tmp_file.name

    # Remove empty file so DuckDB can create proper database
    os.unlink(temp_db_path)

    try:
        # Create and populate the database
        conn = ibis.duckdb.connect(temp_db_path)

        # Create test data
        df_test = pl.DataFrame({"id": [1, 2, 3], "value": [10, 20, 30]})
        tbl_ibis = ibis.memtable(df_test.to_pandas())

        # Create multiple tables
        conn.create_table("supercooltable_1", tbl_ibis, overwrite=True)
        conn.create_table("supercooltable_2", tbl_ibis, overwrite=True)
        conn.create_table("supercooltable_3", tbl_ibis, overwrite=True)
        conn.disconnect()

        # Test the actual function without mocking
        # Use single slash for Windows absolute paths
        connection_string = f"duckdb://{temp_db_path}"
        table_names = print_database_tables(connection_string)

        # Verify it returns the expected table names
        assert isinstance(table_names, list)
        assert len(table_names) == 3
        assert "supercooltable_1" in table_names
        assert "supercooltable_2" in table_names
        assert "supercooltable_3" in table_names

    finally:
        # Clean up temporary file
        if os.path.exists(temp_db_path):
            os.unlink(temp_db_path)


def test_connect_to_table_no_table_specified_empty_db() -> None:
    with patch("pointblank.validate._is_lib_present") as mock_is_lib:
        mock_is_lib.return_value = True

        # Mock ibis module
        mock_ibis = Mock()
        mock_conn = Mock()
        mock_conn.list_tables.return_value = []  # No tables
        mock_ibis.connect.return_value = mock_conn

        with patch.dict("sys.modules", {"ibis": mock_ibis}):
            with pytest.raises(ValueError) as exc_info:
                connect_to_table("duckdb://test.db")

            error_msg = str(exc_info.value)

            assert "No table specified in connection string" in error_msg
            assert "No tables found in the database" in error_msg


def test_connect_to_table_backend_dependency_missing() -> None:
    with patch("pointblank.validate._is_lib_present") as mock_is_lib:
        mock_is_lib.return_value = True

        # Mock ibis module that raises backend-specific error
        mock_ibis = Mock()
        mock_ibis.connect.side_effect = Exception("duckdb not found")

        with patch.dict("sys.modules", {"ibis": mock_ibis}):
            with pytest.raises(ConnectionError) as exc_info:
                connect_to_table("duckdb://test.db::table")

            error_msg = str(exc_info.value)

            assert "Missing DUCKDB backend for Ibis" in error_msg
            assert "pip install 'ibis-framework[duckdb]'" in error_msg


def test_print_database_tables_backend_dependency_missing() -> None:
    with patch("pointblank.validate._is_lib_present") as mock_is_lib:
        mock_is_lib.return_value = True

        # Mock ibis module that raises backend-specific error
        mock_ibis = Mock()
        mock_ibis.connect.side_effect = Exception("sqlite not found")

        with patch.dict("sys.modules", {"ibis": mock_ibis}):
            with pytest.raises(ConnectionError) as exc_info:
                print_database_tables("sqlite://test.db")

            error_msg = str(exc_info.value)

            assert "Missing SQLITE backend for Ibis" in error_msg
            assert "pip install 'ibis-framework[sqlite]'" in error_msg


def test_connect_to_table_invalid_connection_string_format() -> None:
    with patch("pointblank.validate._is_lib_present") as mock_is_lib:
        mock_is_lib.return_value = True

        mock_ibis = Mock()
        with patch.dict("sys.modules", {"ibis": mock_ibis}):
            # This should work: rsplit("::", 1) as it should handle multiple :: correctly
            # So let's test a truly invalid format
            try:
                connect_to_table("invalid_format_no_double_colon")
                # If no error is raised, that's fine; it means the function is robust
            except Exception:
                # Any exception is acceptable here as this is an edge case
                pass


def test_connect_to_table_table_not_found() -> None:
    with patch("pointblank.validate._is_lib_present") as mock_is_lib:
        mock_is_lib.return_value = True

        # Mock ibis module
        mock_ibis = Mock()
        mock_conn = Mock()
        mock_conn.table.side_effect = Exception("table 'nonexistent' does not exist")
        mock_conn.list_tables.side_effect = Exception(
            "Cannot list tables"
        )  # Make list_tables fail too
        mock_ibis.connect.return_value = mock_conn

        with patch.dict("sys.modules", {"ibis": mock_ibis}):
            with pytest.raises(ValueError) as exc_info:
                connect_to_table("duckdb://test.db::nonexistent")

            error_msg = str(exc_info.value)

            assert "Table 'nonexistent' not found in database" in error_msg


def test_print_database_tables_filters_memtables() -> None:
    """Test that memtable entries are filtered out from the results."""
    pytest.importorskip("ibis")

    with tempfile.NamedTemporaryFile(suffix=".ddb", delete=False) as tmp_file:
        temp_db_path = tmp_file.name

    os.unlink(temp_db_path)

    try:
        conn = ibis.duckdb.connect(temp_db_path)

        # Create test data
        df_test = pl.DataFrame({"id": [1, 2, 3], "value": [10, 20, 30]})
        tbl_ibis = ibis.memtable(df_test.to_pandas())

        # Create regular tables and one that contains "memtable" in the name
        conn.create_table("a_table", tbl_ibis, overwrite=True)
        conn.create_table("ibis_memtable_12345", tbl_ibis, overwrite=True)

        # Close the connection
        conn.disconnect()

        connection_string = f"duckdb://{temp_db_path}"
        table_names = print_database_tables(connection_string)

        # Verify memtable is filtered out
        assert isinstance(table_names, list)
        assert "a_table" in table_names
        assert "ibis_memtable_12345" not in table_names

    finally:
        if os.path.exists(temp_db_path):
            os.unlink(temp_db_path)


def test_print_database_tables_generic_connection_error() -> None:
    """Test error handling for generic connection failures."""
    with patch("pointblank.validate._is_lib_present") as mock_is_lib:
        mock_is_lib.return_value = True

        # Mock ibis module that raises a generic connection error
        mock_ibis = Mock()
        mock_ibis.connect.side_effect = Exception("Generic connection failure")

        with patch.dict("sys.modules", {"ibis": mock_ibis}):
            with pytest.raises(ConnectionError) as exc_info:
                print_database_tables("duckdb://test.db")

            error_msg = str(exc_info.value)

            assert "Failed to connect using: duckdb://test.db" in error_msg
            assert "Generic connection failure" in error_msg


def test_connect_to_table_success() -> None:
    """Test successful connection to a table."""
    pytest.importorskip("ibis")

    with tempfile.NamedTemporaryFile(suffix=".ddb", delete=False) as tmp_file:
        temp_db_path = tmp_file.name

    os.unlink(temp_db_path)

    try:
        # Create database with a table
        conn = ibis.duckdb.connect(temp_db_path)
        df_test = pl.DataFrame({"id": [1, 2, 3], "value": [10, 20, 30]})
        tbl_ibis = ibis.memtable(df_test.to_pandas())
        conn.create_table("test_table", tbl_ibis, overwrite=True)
        conn.disconnect()

        # Connect to the table
        connection_string = f"duckdb://{temp_db_path}::test_table"
        table = connect_to_table(connection_string)

        # Verify it's a table object
        assert table is not None
        assert hasattr(table, "execute")  # Ibis tables have execute method

        # Close the connection to the database before cleanup
        # Get the backend connection and disconnect it
        if hasattr(table, "_find_backend"):
            backend = table._find_backend()
            if hasattr(backend, "disconnect"):
                backend.disconnect()

    finally:
        if os.path.exists(temp_db_path):
            # Add a small delay to ensure file handle is released on Windows
            import time

            time.sleep(0.1)
            try:
                os.unlink(temp_db_path)
            except PermissionError:
                # If still locked, skip deletion (will be cleaned up by OS eventually)
                pass


def test_connect_to_table_table_not_found_with_available_tables() -> None:
    """Test error when table not found but other tables exist."""
    with patch("pointblank.validate._is_lib_present") as mock_is_lib:
        mock_is_lib.return_value = True

        # Mock ibis module
        mock_ibis = Mock()
        mock_conn = Mock()
        mock_conn.table.side_effect = Exception("table 'nonexistent' does not exist")
        mock_conn.list_tables.return_value = ["table1", "table2", "table3"]
        mock_ibis.connect.return_value = mock_conn

        with patch.dict("sys.modules", {"ibis": mock_ibis}):
            with pytest.raises(ValueError) as exc_info:
                connect_to_table("duckdb://test.db::nonexistent")

            error_msg = str(exc_info.value)

            assert "Table 'nonexistent' not found in database" in error_msg
            assert "Available tables:" in error_msg
            assert "table1" in error_msg
            assert "table2" in error_msg
            assert "table3" in error_msg


def test_connect_to_table_generic_connection_error() -> None:
    """Test generic connection error that's not backend-specific."""
    with patch("pointblank.validate._is_lib_present") as mock_is_lib:
        mock_is_lib.return_value = True

        # Mock ibis module that raises a non-backend-specific error
        mock_ibis = Mock()
        mock_ibis.connect.side_effect = Exception("Network timeout")

        with patch.dict("sys.modules", {"ibis": mock_ibis}):
            with pytest.raises(ConnectionError) as exc_info:
                connect_to_table("duckdb://test.db::table")

            error_msg = str(exc_info.value)

            assert "Failed to connect using: duckdb://test.db" in error_msg
            assert "Network timeout" in error_msg


def test_connect_to_table_no_table_spec_connection_fails() -> None:
    """Test when connection fails in the 'no table specified' path."""
    with patch("pointblank.validate._is_lib_present") as mock_is_lib:
        mock_is_lib.return_value = True

        # Mock ibis module that fails to connect
        mock_ibis = Mock()
        mock_ibis.connect.side_effect = Exception("Cannot connect to database")

        with patch.dict("sys.modules", {"ibis": mock_ibis}):
            with pytest.raises(ConnectionError) as exc_info:
                connect_to_table("duckdb://invalid.db")  # No table spec

            error_msg = str(exc_info.value)

            assert "Failed to connect" in error_msg or "Cannot connect" in error_msg


def test_connect_to_table_list_tables_raises_exception() -> None:
    """Test when list_tables() raises an exception in no-table-spec path."""
    with patch("pointblank.validate._is_lib_present") as mock_is_lib:
        mock_is_lib.return_value = True

        # Mock ibis module
        mock_ibis = Mock()
        mock_conn = Mock()
        mock_conn.list_tables.side_effect = Exception("Permission denied")
        mock_ibis.connect.return_value = mock_conn

        with patch.dict("sys.modules", {"ibis": mock_ibis}):
            with pytest.raises(ValueError) as exc_info:
                connect_to_table("duckdb://test.db")  # No table spec

            error_msg = str(exc_info.value)

            assert "No table specified in connection string" in error_msg
            assert "No tables found in the database or unable to list tables" in error_msg


def test_process_connection_string_not_a_connection_string() -> None:
    # Test various inputs that should pass through unchanged
    test_cases = [
        "regular_string",
        "file.csv",
        "path/to/file.parquet",
        123,
        ["list"],
        {"dict": "value"},
        None,
    ]

    for test_input in test_cases:
        result = _process_connection_string(test_input)

        assert result == test_input


def test_process_connection_string_with_connection_string() -> None:
    with patch("pointblank.validate.connect_to_table") as mock_connect:
        mock_table = Mock()
        mock_connect.return_value = mock_table

        result = _process_connection_string("duckdb://test.db::table")

        # Should call connect_to_table and return the result
        mock_connect.assert_called_once_with("duckdb://test.db::table")

        assert result == mock_table


def test_get_action_metadata_no_context() -> None:
    # Should return None when no context is active
    result = get_action_metadata()

    assert result is None


def test_get_action_metadata_after_nested_validation() -> None:
    # An action that runs another validation (with actions of its own) gets its own metadata back
    tbl = pl.DataFrame({"a": [1, None], "b": [None, 2]})
    seen = []

    def inner_action() -> None:
        seen.append(("inner", get_action_metadata()["column"]))

    def outer_action() -> None:
        seen.append(("outer before", get_action_metadata()["column"]))
        (
            Validate(tbl, thresholds=1, actions=Actions(warning=inner_action))
            .col_vals_not_null(columns="b")
            .interrogate()
        )
        seen.append(("outer after", get_action_metadata()["column"]))

    Validate(tbl, thresholds=1, actions=Actions(warning=outer_action)).col_vals_not_null(
        columns="a"
    ).interrogate()

    assert seen == [("outer before", "a"), ("inner", "b"), ("outer after", "a")]
    assert get_action_metadata() is None


def test_thresholds_false_level_not_reached() -> None:
    # `False` sets no threshold (it used to act as a threshold of zero, reached by every step)
    validation = (
        Validate(pl.DataFrame({"a": [1, 2, 3]}), thresholds=Thresholds(warning=False, error=0))
        .col_vals_gt(columns="a", value=0)
        .interrogate()
    )

    assert validation.validation_info[0].warning is None
    assert validation.validation_info[0].error is True

    validation = (
        Validate(pl.DataFrame({"a": [1, 2, 3]}), thresholds=False)
        .col_vals_gt(columns="a", value=0)
        .interrogate()
    )

    assert validation.validation_info[0].warning is None


def test_placeholders_not_filled_in_inserted_text(capsys) -> None:
    # The text put in for a placeholder (here, the values of the set) isn't searched for
    # placeholders itself
    datetime_val = str(datetime.datetime(2025, 1, 1, 0, 0, 0, 0))

    assert (
        _process_action_str(
            action_str="{step}: {col} in {value} ({n_failed}/{n}) {unknown}",
            step=1,
            col="x",
            value=["{n}", "{level}"],
            type="col_vals_in_set",
            level="warning",
            time=datetime_val,
            n_failed=2,
            n=5,
        )
        == "1: x in {n}, {level} (2/5) {unknown}"
    )
    assert (
        _process_brief(
            brief="{segment} {value}",
            step=1,
            col="x",
            values=["{segment_value}"],
            thresholds=None,
            segment=("g", "a"),
        )
        == "g / a {segment_value}"
    )

    (
        Validate(
            pl.DataFrame({"g": ["x", "y"]}),
            thresholds=1,
            actions=Actions(warning="Step {step}: {n_failed} not in {value}"),
        )
        .col_vals_in_set(columns="g", set=["{step}", "{n}"])
        .interrogate()
    )

    assert "Step 1: 2 not in {step}, {n}" in capsys.readouterr().out


def test_validation_summary_step_counts_leave_out_inactive_steps() -> None:
    summary = {}

    validation = (
        Validate(
            pl.DataFrame({"a": [1, 2, 3]}),
            final_actions=FinalActions(lambda: summary.update(get_validation_summary())),
        )
        .col_vals_gt(columns="a", value=0)
        .col_vals_gt(columns="a", value=100, active=False)
        .col_vals_gt(columns="not_there", value=0)
        .interrogate()
    )

    # The step that was turned off is neither passing nor failing, as in `all_passed()`; the step
    # that couldn't be evaluated is failing
    assert summary["n_steps"] == 3
    assert summary["n_passing_steps"] == 1
    assert summary["n_failing_steps"] == 1
    assert summary["list_passing_steps"] == [1]
    assert summary["list_failing_steps"] == [3]
    assert validation.all_passed() is False


def test_get_validation_summary_no_context() -> None:
    # This should return None when no context is active
    result = get_validation_summary()

    assert result is None


def test_connection_string_duckdb_in_memory() -> None:
    pytest.importorskip("ibis")

    # Create a temporary DuckDB database file instead of in-memory
    with tempfile.NamedTemporaryFile(suffix=".ddb", delete=False) as tmp_file:
        temp_db_path = tmp_file.name

    # Remove the empty temp file first so DuckDB can create a proper database
    os.unlink(temp_db_path)

    try:
        # Create and populate the database
        conn = ibis.duckdb.connect(temp_db_path)

        # Create test table
        test_data = pl.DataFrame(
            {
                "id": [1, 2, 3, 4, 5],
                "name": ["Alice", "Bob", "Charlie", "Diana", "Eve"],
                "score": [95, 87, 92, 78, 89],
                "active": [True, True, False, True, True],
            }
        )

        # Convert to Ibis table and register in DuckDB
        ibis_table = ibis.memtable(test_data.to_pandas())
        conn.create_table("test_users", ibis_table, overwrite=True)
        conn.create_table("test_scores", ibis_table, overwrite=True)  # Second table for testing
        conn.disconnect()

        # Test 1: Connection string with table specification should work
        validation = (
            Validate(data=f"duckdb:///{temp_db_path}::test_users", label="DuckDB Connection Test")
            .col_exists(["id", "name", "score", "active"])
            .col_vals_not_null(["id", "name"])
            .col_vals_gt(columns="score", value=0)
            .interrogate()
        )

        assert (
            len(validation.validation_info) == 7
        )  # 4 col_exists + 2 col_vals_not_null + 1 col_vals_gt
        assert validation.all_passed()

    finally:
        # Clean up temporary file
        if os.path.exists(temp_db_path):
            os.unlink(temp_db_path)


def test_connection_string_sqlite_in_memory() -> None:
    pytest.importorskip("ibis")

    # Create a temporary SQLite database file instead of in-memory
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp_file:
        temp_db_path = tmp_file.name

    try:
        # Create and populate the database
        conn = ibis.sqlite.connect(temp_db_path)

        # Create test table
        test_data = pl.DataFrame(
            {
                "customer_id": [101, 102, 103, 104, 105],
                "order_date": [
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-03",
                    "2024-01-04",
                    "2024-01-05",
                ],
                "amount": [250.50, 175.25, 300.00, 89.99, 450.75],
                "status": ["completed", "pending", "completed", "shipped", "completed"],
            }
        )

        # Convert to Ibis table and register in SQLite
        ibis_table = ibis.memtable(test_data.to_pandas())
        conn.create_table("orders", ibis_table, overwrite=True)
        conn.create_table("customers", ibis_table, overwrite=True)  # Second table for testing
        conn.disconnect()

        # Test 1: Connection string with table specification should work
        validation = (
            Validate(data=f"sqlite:///{temp_db_path}::orders", label="SQLite Connection Test")
            .col_exists(["customer_id", "order_date", "amount", "status"])
            .col_vals_not_null(["customer_id", "amount"])
            .col_vals_gt(columns="amount", value=0)
            .interrogate()
        )

        assert (
            len(validation.validation_info) == 7
        )  # 4 col_exists + 2 col_vals_not_null + 1 col_vals_gt
        assert validation.all_passed()

    finally:
        # Clean up temporary file
        if os.path.exists(temp_db_path):
            os.unlink(temp_db_path)


def test_connection_string_no_table_specified_error() -> None:
    pytest.importorskip("ibis")

    # Create a temporary DuckDB database with test data
    with tempfile.NamedTemporaryFile(suffix=".ddb", delete=False) as tmp_file:
        temp_db_path = tmp_file.name

    # Remove the empty temp file first so DuckDB can create a proper database
    os.unlink(temp_db_path)

    try:
        conn = ibis.duckdb.connect(temp_db_path)

        # Create test tables
        test_data = pl.DataFrame({"id": [1, 2, 3], "value": [10, 20, 30]})

        ibis_table = ibis.memtable(test_data.to_pandas())
        conn.create_table("table_a", ibis_table, overwrite=True)
        conn.create_table("table_b", ibis_table, overwrite=True)
        conn.create_table("users", ibis_table, overwrite=True)
        conn.disconnect()

        # Test: Connection string without table specification should error with helpful message
        with pytest.raises(ValueError) as exc_info:
            Validate(data=f"duckdb:///{temp_db_path}")

        error_msg = str(exc_info.value)

        # Check that error message contains expected elements
        assert "No table specified in connection string" in error_msg
        assert "Available tables in the database:" in error_msg
        assert "table_a" in error_msg
        assert "table_b" in error_msg
        assert "users" in error_msg
        assert "::TABLE_NAME" in error_msg
        assert f"duckdb:///{temp_db_path}::table_a" in error_msg

    finally:
        # Clean up temp database file
        if os.path.exists(temp_db_path):
            os.unlink(temp_db_path)


def test_connection_string_no_tables_in_database() -> None:
    pytest.importorskip("ibis")

    # Create an empty in-memory DuckDB database
    conn = ibis.duckdb.connect()

    # Test: Connection string without table specification on empty database
    with pytest.raises(ValueError) as exc_info:
        Validate(data="duckdb://:memory:")

    error_msg = str(exc_info.value)

    # Check that error message contains expected elements for empty database
    assert "No table specified in connection string" in error_msg
    assert "No tables found in the database or unable to list tables" in error_msg
    assert "::TABLE_NAME" in error_msg

    # Clean up
    conn.disconnect()


def test_connection_string_invalid_table_name() -> None:
    pytest.importorskip("ibis")

    # Create an in-memory DuckDB database with test data
    conn = ibis.duckdb.connect()

    # Create test table
    test_data = pl.DataFrame({"id": [1, 2, 3], "value": [10, 20, 30]})

    ibis_table = ibis.memtable(test_data.to_pandas())
    conn.create_table("real_table", ibis_table, overwrite=True)

    # Test: Connection string with invalid table name should error
    with pytest.raises(Exception):  # Could be various exception types depending on backend
        Validate(data="duckdb://:memory:::nonexistent_table")

    # Clean up
    conn.disconnect()


def test_connection_string_backend_specific_error_guidance() -> None:
    # Test BigQuery backend error; with the backend installed, the connection would instead start
    # Google's interactive login (a local web server that waits for a browser) and hang
    try:
        import google.cloud.bigquery  # noqa: F401
    except ImportError:
        pass
    else:
        pytest.skip("The BigQuery backend is installed")

    with pytest.raises(ConnectionError) as exc_info:
        Validate(data="bigquery://fake-project/fake-dataset::fake-table")

    error_msg = str(exc_info.value)

    # Should provide BigQuery-specific installation guidance
    assert "BIGQUERY" in error_msg.upper()
    assert "ibis-framework[bigquery]" in error_msg
    assert "install" in error_msg.lower()


def test_connection_string_ibis_not_available(monkeypatch) -> None:
    # Mock Ibis as not available
    def mock_is_lib_present(lib_name) -> bool:
        if lib_name == "ibis":
            return False
        return True  # Allow other libraries

    monkeypatch.setattr("pointblank.validate._is_lib_present", mock_is_lib_present)

    # Test: Should raise ImportError when Ibis is not available
    with pytest.raises(ImportError) as exc_info:
        Validate(data="duckdb:///test.db::table")

    error_msg = str(exc_info.value)

    assert (
        "Ibis library is not installed but is required for database connection strings" in error_msg
    )
    assert "pip install 'ibis-framework" in error_msg


def test_connection_string_not_a_connection_string() -> None:
    # Test various inputs that should not be treated as connection strings
    test_cases = [
        "regular_string",
        "file.csv",
        "path/to/file.parquet",
        123,
        ["list", "of", "values"],
        {"dict": "value"},
    ]

    for test_input in test_cases:
        try:
            # For non-string inputs, this will likely fail at later processing stages
            # For string inputs that aren't connection strings, they should pass through
            result = _process_connection_string(test_input)

            assert result == test_input  # Should be unchanged
        except (TypeError, ValueError, FileNotFoundError):
            # These are expected for invalid inputs at later processing stages
            pass


def test_connection_string_temporary_file_database() -> None:
    pytest.importorskip("ibis")

    # Create a temporary SQLite database file
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp_file:
        temp_db_path = tmp_file.name

    try:
        # Create and populate the database
        conn = ibis.sqlite.connect(temp_db_path)

        test_data = pl.DataFrame(
            {
                "product_id": [1, 2, 3, 4],
                "product_name": ["Widget A", "Widget B", "Gadget X", "Gadget Y"],
                "price": [19.99, 29.99, 49.99, 39.99],
                "in_stock": [True, False, True, True],
            }
        )

        ibis_table = ibis.memtable(test_data.to_pandas())
        conn.create_table("products", ibis_table, overwrite=True)
        conn.disconnect()

        # Test connection string with file path
        connection_string = f"sqlite:///{temp_db_path}::products"
        validation = (
            Validate(data=connection_string, label="File Database Test")
            .col_exists(["product_id", "product_name", "price", "in_stock"])
            .col_vals_not_null(["product_id", "product_name"])
            .col_vals_gt(columns="price", value=0)
            .interrogate()
        )

        assert (
            len(validation.validation_info) == 7
        )  # 4 col_exists + 2 col_vals_not_null + 1 col_vals_gt
        assert validation.all_passed()

    finally:
        # Clean up temporary file
        if os.path.exists(temp_db_path):
            os.unlink(temp_db_path)


def test_connection_string_integration_with_validation_methods() -> None:
    pytest.importorskip("ibis")

    # Create a temporary DuckDB database with comprehensive test data
    with tempfile.NamedTemporaryFile(suffix=".ddb", delete=False) as tmp_file:
        temp_db_path = tmp_file.name

    # Remove the empty temp file first so DuckDB can create a proper database
    os.unlink(temp_db_path)

    try:
        conn = ibis.duckdb.connect(temp_db_path)

        test_data = pl.DataFrame(
            {
                "id": [1, 2, 3, 4, 5, 6],
                "email": [
                    "alice@example.com",
                    "bob@test.org",
                    "charlie@demo.net",
                    "diana@sample.com",
                    "eve@trial.org",
                    "frank@example.com",
                ],
                "age": [25, 30, 35, 28, 45, 32],
                "score": [85.5, 92.0, 78.5, 94.0, 88.5, 91.0],
                "category": ["A", "B", "A", "C", "B", "A"],
                "active": [True, True, False, True, True, True],
                "created_date": [
                    "2024-01-15",
                    "2024-02-20",
                    "2024-03-10",
                    "2024-04-05",
                    "2024-05-12",
                    "2024-06-18",
                ],
            }
        )

        ibis_table = ibis.memtable(test_data.to_pandas())
        conn.create_table("comprehensive_test", ibis_table, overwrite=True)
        conn.disconnect()

        # Test comprehensive validation using connection string
        validation = (
            Validate(
                data=f"duckdb:///{temp_db_path}::comprehensive_test",
                label="Comprehensive Connection Test",
            )
            .col_exists(["id", "email", "age", "score", "category", "active", "created_date"])
            .col_vals_not_null(["id", "email", "age"])
            .col_vals_gt(columns="age", value=18)
            .col_vals_le(columns="age", value=65)
            .col_vals_between(columns="score", left=0, right=100)
            .col_vals_in_set(columns="category", set=["A", "B", "C"])
            .col_vals_regex(
                columns="email", pattern=r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
            )
            .interrogate()
        )

        # Should have multiple validation steps
        assert len(validation.validation_info) > 10

        # Most validations should pass (we designed the test data to be valid)
        passed_steps = sum(1 for step in validation.validation_info if step.all_passed)
        total_steps = len(validation.validation_info)
        pass_rate = passed_steps / total_steps

        assert pass_rate > 0.8  # At least 80% of validations should pass

    finally:
        # Clean up temp database file
        if os.path.exists(temp_db_path):
            os.unlink(temp_db_path)


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "duckdb"])
def test_preview_with_columns_subset_no_fail(tbl_type) -> None:
    tbl = load_dataset(dataset="game_revenue", tbl_type=tbl_type)

    preview(tbl, columns_subset="player_id")
    preview(tbl, columns_subset=["player_id"])
    preview(tbl, columns_subset=["player_id", "item_name", "item_revenue"])
    preview(tbl, columns_subset=col("player_id"))
    preview(tbl, columns_subset=col(matches("player_id")))
    preview(tbl, columns_subset=col(matches("_id")))
    preview(tbl, columns_subset=starts_with("item"))
    preview(tbl, columns_subset=ends_with("revenue"))
    preview(tbl, columns_subset=matches("_id"))
    preview(tbl, columns_subset=contains("_"))
    preview(tbl, columns_subset=everything())
    preview(tbl, columns_subset=col(starts_with("item") | matches("player")))
    preview(tbl, columns_subset=col(first_n(2) | last_n(2)))
    preview(tbl, columns_subset=col(everything() - last_n(2)))
    preview(tbl, columns_subset=col(~first_n(2)))


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "duckdb"])
def test_preview_with_columns_subset_failing(tbl_type) -> None:
    tbl = load_dataset(dataset="game_revenue", tbl_type=tbl_type)

    with pytest.raises(ValueError):
        preview(tbl, columns_subset="player_id", n_head=100, n_tail=100)
    with pytest.raises(ValueError):
        preview(tbl, columns_subset="fake_id")
    with pytest.raises(ValueError):
        preview(tbl, columns_subset=["fake_id", "item_name", "item_revenue"])
    with pytest.raises(ValueError):
        preview(tbl, columns_subset=col(matches("fake_id")))


def test_missing_vals_tbl_no_fail_pd_table() -> None:
    small_table = load_dataset(dataset="small_table", tbl_type="pandas")
    missing_vals_tbl(small_table)

    game_revenue = load_dataset(dataset="game_revenue", tbl_type="pandas")
    missing_vals_tbl(game_revenue)

    nycflights = load_dataset(dataset="nycflights", tbl_type="pandas")
    missing_vals_tbl(nycflights)


def test_missing_vals_tbl_no_fail_pl_table() -> None:
    small_table = load_dataset(dataset="small_table", tbl_type="polars")
    missing_vals_tbl(small_table)

    game_revenue = load_dataset(dataset="game_revenue", tbl_type="polars")
    missing_vals_tbl(game_revenue)

    nycflights = load_dataset(dataset="nycflights", tbl_type="polars")
    missing_vals_tbl(nycflights)


def test_missing_vals_tbl_no_fail_duckdb_table() -> None:
    small_table = load_dataset(dataset="small_table", tbl_type="duckdb")
    missing_vals_tbl(small_table)

    game_revenue = load_dataset(dataset="game_revenue", tbl_type="duckdb")
    missing_vals_tbl(game_revenue)

    nycflights = load_dataset(dataset="nycflights", tbl_type="duckdb")
    missing_vals_tbl(nycflights)


def _missing_vals_tbl_sectors(gt) -> dict[str, list[float]]:
    tbl_data = gt._tbl_data
    records = (
        tbl_data.to_dicts() if isinstance(tbl_data, pl.DataFrame) else tbl_data.to_dict("records")
    )
    return {rec["columns"]: [rec[str(i)] for i in range(1, 11)] for rec in records}


@pytest.mark.parametrize(
    "tbl_type",
    ["polars", "polars_lazy", "pandas", "pandas_pyarrow", "pandas_masked", "pyarrow", "duckdb"],
)
def test_missing_vals_tbl_counts_nan_as_missing(tbl_type) -> None:
    # Ten rows give one row per sector; NaN in rows 2 and 5 and a null in row 3
    data = pl.DataFrame(
        {
            "x": [1.0, float("nan"), None, 4.0, float("nan"), 6.0, 7.0, 8.0, 9.0, 10.0],
            "y": ["a", None, "c", "d", "e", "f", "g", "h", "i", "j"],
        },
        nan_to_null=False,
    )
    if tbl_type == "polars":
        tbl = data
    elif tbl_type == "polars_lazy":
        tbl = data.lazy()
    elif tbl_type == "pandas":
        tbl = data.to_pandas()
    elif tbl_type == "pandas_pyarrow":
        # (PyArrow-backed columns keep NaN apart from null)
        tbl = data.to_pandas(use_pyarrow_extension_array=True)
    elif tbl_type == "pandas_masked":
        # (so do masked `Float64` columns, given a mask and values with NaN)
        tbl = data.to_pandas()
        tbl["x"] = pd.arrays.FloatingArray(
            data["x"].fill_null(0.0).to_numpy(), data["x"].is_null().to_numpy()
        )
    elif tbl_type == "pyarrow":
        tbl = data.to_arrow()
    else:
        tbl = ibis.duckdb.connect().create_table("tbl", data.to_arrow())

    gt = missing_vals_tbl(tbl)

    sectors = _missing_vals_tbl_sectors(gt)
    assert sectors["x"] == [0.0, 100.0, 100.0, 0.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert sectors["y"] == [0.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    # The total in the header counts the NaN values too
    assert "4 in total" in gt.as_raw_html()

    # The same missing values as `col_vals_not_null()` finds
    validation = Validate(data=tbl).col_vals_not_null(columns="x").interrogate()
    assert validation.n_failed(i=1, scalar=True) == 3


@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "duckdb"])
def test_missing_vals_tbl_shades_by_proportion(tbl_type) -> None:
    # Ten rows per sector: sector `i` (from 0) has `i` missing values, and the last one has ten
    n_missing = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]
    data = pl.DataFrame({"x": [None if row < n else row for n in n_missing for row in range(10)]})
    if tbl_type == "polars":
        tbl = data
    elif tbl_type == "pandas":
        tbl = data.to_pandas()
    else:
        tbl = ibis.memtable(data)

    html = missing_vals_tbl(tbl).as_raw_html()
    body = html[html.index("<tbody") : html.index("</tbody>")]
    # (the last fill of a cell is the one that applies)
    fills = [
        re.findall(r"background-color: ([^;\"]+)", cell)[-1]
        for cell in body.split("<td")
        if "background-color" in cell
    ]

    # The first sector has no missing values, and the others get darker, up to black
    assert fills[0] == "lightblue"
    assert fills[-1] == "#000000"
    shades = [int(fill[1:3], 16) for fill in fills[1:]]
    assert len(shades) == 9
    assert shades == sorted(set(shades), reverse=True)


@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "duckdb"])
def test_missing_vals_tbl_spreads_rows_over_sectors(tbl_type) -> None:
    # 19 rows can't be split evenly: the first sector gets one row and the others two (the last one
    # used to get ten rows); only row 10 is missing
    data = pl.DataFrame({"x": [None if row == 10 else row for row in range(1, 20)]})
    if tbl_type == "polars":
        tbl = data
    elif tbl_type == "pandas":
        tbl = data.to_pandas()
    else:
        tbl = ibis.memtable(data)

    gt = missing_vals_tbl(tbl)

    assert _missing_vals_tbl_sectors(gt)["x"] == [0.0] * 5 + [50.0] + [0.0] * 4
    ranges = re.findall(r"<li>(.*?)</li>", gt.as_raw_html())
    assert ranges[:2] == ["1 &ndash; 1", "2 &ndash; 3"]
    assert ranges[-2:] == ["16 &ndash; 17", "18 &ndash; 19"]


def test_missing_vals_tbl_fewer_rows_than_sectors() -> None:
    # Each row has its own sector (all rows used to be in the last one), and the sectors without
    # rows don't show a range like `1 – 0`
    gt = missing_vals_tbl(pl.DataFrame({"x": [1, None, 3, 4]}))

    assert _missing_vals_tbl_sectors(gt)["x"] == [0.0] * 4 + [100.0] + [0.0] * 5
    ranges = re.findall(r"<li>(.*?)</li>", gt.as_raw_html())
    assert [r for r in ranges if r != "&mdash;"] == [f"{i} &ndash; {i}" for i in range(1, 5)]
    assert len(ranges) == 10


def test_missing_vals_tbl_lazy_and_arrow_input_header() -> None:
    # A LazyFrame and a PyArrow table are converted for the heatmap (both failed before), but the
    # header shows the type of the table that was passed in: Polars for the LazyFrame, and no
    # table type for PyArrow (which has no label) rather than the Polars it was converted to
    data = pl.DataFrame({"x": [1.0, None, 3.0]})
    polars_label = ">Polars</span>"

    html = missing_vals_tbl(data.lazy()).as_raw_html()
    assert polars_label in html
    assert "1 in total" in html

    html = missing_vals_tbl(data.to_arrow()).as_raw_html()
    assert polars_label not in html
    assert "1 in total" in html


# TODO: Fix this test: great_tables has internal pandas dependencies that cannot be mocked
@pytest.mark.skip(reason="TODO: Fix great_tables internal pandas dependency issue")
def test_missing_vals_tbl_no_pandas() -> None:
    # Mock the absence of the pandas library
    with patch.dict(sys.modules, {"pandas": None}):
        # The function should not raise an error if a Polars table is provided
        small_table = load_dataset(dataset="small_table", tbl_type="polars")
        missing_vals_tbl(small_table)


# TODO: Fix this test: Ibis backend has internal pandas dependencies that cannot be mocked
@pytest.mark.skip(reason="TODO: Fix Ibis internal pandas dependency issue")
def test_missing_vals_tbl_using_ibis_no_pandas() -> None:
    # Mock the absence of the pandas library
    with patch.dict(sys.modules, {"pandas": None}):
        # The function should not raise an error if an Ibis backend table is provided
        small_table = load_dataset(dataset="small_table", tbl_type="duckdb")
        missing_vals_tbl(small_table)


@pytest.mark.skip()
def test_missing_vals_tbl_using_ibis_no_polars() -> None:
    # Mock the absence of the polars library
    with patch.dict(sys.modules, {"polars": None}):
        # The function should not raise an error if an Ibis backend table is provided
        small_table = load_dataset(dataset="small_table", tbl_type="duckdb")
        missing_vals_tbl(small_table)


def test_missing_vals_tbl_csv_input() -> None:
    # Test with individual CSV file
    csv_path = "data_raw/small_table.csv"
    result = missing_vals_tbl(csv_path)

    assert result is not None

    # Test with another CSV file
    csv_path2 = "data_raw/game_revenue.csv"
    result2 = missing_vals_tbl(csv_path2)

    assert result2 is not None


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_missing_vals_tbl_no_fail_pyspark_table() -> None:
    # Test `missing_vals_tbl()` with PySpark DataFrames
    spark = get_spark_session()

    # Create test data with enough rows to trigger sector processing (need at least 10 rows
    # for `cut_points`); generate 100 rows to ensure we get meaningful sectors
    test_data = []
    for i in range(100):
        # Add some missing values strategically
        id_val = i if i % 7 != 0 else None  # Missing every 7th id
        fruit_val = f"fruit_{i}" if i % 5 != 0 else None  # Missing every 5th fruit
        price_val = float(i + 1) if i % 3 != 0 else None  # Missing every 3rd price
        test_data.append((id_val, fruit_val, price_val))

    schema = ["id", "fruit", "price"]
    spark_df = spark.createDataFrame(test_data, schema)

    # Test the `missing_vals_tbl()` function with PySpark DataFrame
    result = missing_vals_tbl(spark_df)

    # The result should be a GT object
    assert hasattr(result, "_build_data"), "Result should be a GT object"


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
def test_missing_vals_tbl_counts_nan_as_missing_pyspark_table() -> None:
    spark = get_spark_session()

    # Ten rows give one row per sector; NaN in rows 2 and 5 and a null in row 3
    x_vals = [1.0, float("nan"), None, 4.0, float("nan"), 6.0, 7.0, 8.0, 9.0, 10.0]
    spark_df = spark.createDataFrame(
        [(i, x) for i, x in enumerate(x_vals)], schema="id long, x double"
    )

    gt = missing_vals_tbl(spark_df)

    sectors = _missing_vals_tbl_sectors(gt)
    assert sectors["x"] == [0.0, 100.0, 100.0, 0.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert sectors["id"] == [0.0] * 10
    assert "3 in total" in gt.as_raw_html()


def test_missing_vals_tbl_parquet_input() -> None:
    # Test with individual Parquet file
    parquet_path = "tests/tbl_files/tbl_xyz.parquet"
    result = missing_vals_tbl(parquet_path)

    assert result is not None

    # Test with another Parquet file
    parquet_path2 = "tests/tbl_files/taxi_sample.parquet"
    result2 = missing_vals_tbl(parquet_path2)

    assert result2 is not None


def test_missing_vals_tbl_connection_string_input() -> None:
    """Test missing_vals_tbl with connection string inputs."""
    # Test with DuckDB connection string using get_data_path
    duckdb_path = get_data_path("small_table", "duckdb")
    duckdb_conn = f"duckdb:///{duckdb_path}::small_table"
    result = missing_vals_tbl(duckdb_conn)

    assert result is not None

    # Test with SQLite connection string using absolute path
    sqlite_path = os.path.abspath("tests/tbl_files/tbl_xyz.sqlite")
    sqlite_conn = f"sqlite:///{sqlite_path}::tbl_xyz"
    result2 = missing_vals_tbl(sqlite_conn)

    assert result2 is not None


def test_missing_vals_tbl_parquet_glob_patterns() -> None:
    # Test with glob pattern for parquet files
    parquet_glob = "tests/tbl_files/parquet_data/data_*.parquet"
    result = missing_vals_tbl(parquet_glob)

    assert result is not None


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "duckdb"])
def test_get_column_count(tbl_type) -> None:
    small_table = load_dataset(dataset="small_table", tbl_type=tbl_type)
    game_revenue = load_dataset(dataset="game_revenue", tbl_type=tbl_type)
    nycflights = load_dataset(dataset="nycflights", tbl_type=tbl_type)

    assert get_column_count(small_table) == 8
    assert get_column_count(game_revenue) == 11
    assert get_column_count(nycflights) == 18


def test_get_column_count_failing() -> None:
    with pytest.raises(ValueError):
        get_column_count(None)
    with pytest.raises(ValueError):
        get_column_count("not a table")


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "duckdb"])
def test_get_row_count(tbl_type) -> None:
    small_table = load_dataset(dataset="small_table", tbl_type=tbl_type)
    game_revenue = load_dataset(dataset="game_revenue", tbl_type=tbl_type)
    nycflights = load_dataset(dataset="nycflights", tbl_type=tbl_type)

    assert get_row_count(small_table) == 13
    assert get_row_count(game_revenue) == 2000
    assert get_row_count(nycflights) == 336776


def test_get_row_count_failing() -> None:
    with pytest.raises(ValueError):
        get_row_count(None)
    with pytest.raises(ValueError):
        get_row_count("not a table")


def test_get_column_count_csv_input() -> None:
    # Test with individual CSV file
    csv_path = "data_raw/small_table.csv"
    result = get_column_count(csv_path)

    assert result == 8

    # Test with another CSV file
    csv_path2 = "data_raw/game_revenue.csv"
    result2 = get_column_count(csv_path2)

    assert result2 == 11


def test_get_column_count_parquet_input() -> None:
    # Test with individual Parquet file
    parquet_path = "tests/tbl_files/tbl_xyz.parquet"
    result = get_column_count(parquet_path)

    assert result > 0

    # Test with another Parquet file
    parquet_path2 = "tests/tbl_files/taxi_sample.parquet"
    result2 = get_column_count(parquet_path2)

    assert result2 > 0


def test_get_column_count_connection_string_input() -> None:
    # Test with DuckDB connection string using get_data_path
    duckdb_path = get_data_path("small_table", "duckdb")
    duckdb_conn = f"duckdb:///{duckdb_path}::small_table"
    result = get_column_count(duckdb_conn)

    assert result == 8

    # Test with SQLite connection string using absolute path
    sqlite_path = os.path.abspath("tests/tbl_files/tbl_xyz.sqlite")
    sqlite_conn = f"sqlite:///{sqlite_path}::tbl_xyz"
    result2 = get_column_count(sqlite_conn)

    assert result2 > 0


def test_get_column_count_parquet_glob_patterns() -> None:
    # Test with glob pattern for committed parquet files
    parquet_glob = "tests/tbl_files/parquet_data/data_*.parquet"
    result = get_column_count(parquet_glob)

    assert result > 0


def test_get_column_count_parquet_list() -> None:
    # Test with list of Parquet file paths with `get_column_count()`
    parquet_files = [
        "tests/tbl_files/parquet_data/data_a.parquet",
        "tests/tbl_files/parquet_data/data_b.parquet",
    ]
    result = get_column_count(parquet_files)

    assert result > 0  # Should return the column count from the combined Parquet files


def test_get_row_count_csv_input() -> None:
    # Test with individual CSV file
    csv_path = "data_raw/small_table.csv"
    result = get_row_count(csv_path)

    assert result == 13

    # Test with another CSV file
    csv_path2 = "data_raw/game_revenue.csv"
    result2 = get_row_count(csv_path2)

    assert result2 == 2000


def test_get_row_count_parquet_input() -> None:
    # Test with individual Parquet file
    parquet_path = "tests/tbl_files/tbl_xyz.parquet"
    result = get_row_count(parquet_path)

    assert result > 0

    # Test with another Parquet file
    parquet_path2 = "tests/tbl_files/taxi_sample.parquet"
    result2 = get_row_count(parquet_path2)

    assert result2 > 0


def test_get_row_count_connection_string_input() -> None:
    """Test get_row_count with connection string inputs."""
    # Test with DuckDB connection string using get_data_path
    duckdb_path = get_data_path("small_table", "duckdb")
    duckdb_conn = f"duckdb:///{duckdb_path}::small_table"
    result = get_row_count(duckdb_conn)

    assert result == 13

    # Test with SQLite connection string using absolute path
    sqlite_path = os.path.abspath("tests/tbl_files/tbl_xyz.sqlite")
    sqlite_conn = f"sqlite:///{sqlite_path}::tbl_xyz"
    result2 = get_row_count(sqlite_conn)

    assert result2 > 0


def test_get_row_count_parquet_glob_patterns() -> None:
    # Test with glob pattern for parquet files
    parquet_glob = "tests/tbl_files/parquet_data/data_*.parquet"
    result = get_row_count(parquet_glob)

    assert result > 0


def test_get_row_count_parquet_list() -> None:
    # Test with list of Parquet file paths with `get_row_count()`
    parquet_files = [
        "tests/tbl_files/parquet_data/data_a.parquet",
        "tests/tbl_files/parquet_data/data_b.parquet",
    ]
    result = get_row_count(parquet_files)

    assert result > 0  # Should return the row count from the combined Parquet files


# TODO: This test takes a bizarrely long time to run and should be debugged
@pytest.mark.parametrize("tbl_type", ["pandas", "polars"])
def test_get_step_report_no_fail(tbl_type) -> None:
    small_table = load_dataset(dataset="small_table", tbl_type=tbl_type)

    validation = (
        Validate(small_table)
        .col_vals_gt(columns="a", value=0)
        .col_vals_lt(columns="a", value=10)
        .col_vals_eq(columns="c", value=8)
        .col_vals_ne(columns="d", value=100)
        .col_vals_le(columns="a", value=6)
        .col_vals_ge(columns="d", value=500)
        .col_vals_between(columns="a", left=2, right=10)
        .col_vals_outside(columns="a", left=7, right=20)
        .col_vals_in_set(columns="a", set=[1, 2, 3, 4, 5])
        .col_vals_in_set(columns="f", set=["low", "mid", "high"])
        .col_vals_not_in_set(columns="f", set=["l", "mid", "m"])
        .col_vals_null(columns="b")
        .col_vals_not_null(columns="date_time")
        .col_vals_regex(columns="b", pattern=r"[0-9]-[a-z]{3}-[0-9]{3}")
        .col_schema_match(schema=Schema(columns=[("a", "Int64")]), complete=True, in_order=True)
        .col_schema_match(schema=Schema(columns=[("a", "Int64")]), complete=True, in_order=False)
        .col_schema_match(schema=Schema(columns=[("a", "Int64")]), complete=False, in_order=True)
        .col_schema_match(schema=Schema(columns=[("a", "Int64")]), complete=False, in_order=False)
        .rows_distinct()
        .rows_distinct(columns_subset=["a", "b", "c"])
        .rows_distinct(pre=lambda x: x.head(4))
        .rows_distinct(columns_subset=["a", "b"], pre=lambda x: x.head(4))
        .rows_complete()
        .rows_complete(columns_subset=["a", "b", "c"])
        .rows_complete(pre=lambda x: x.head(4))
        .rows_complete(columns_subset=["a", "b"], pre=lambda x: x.head(4))
        .interrogate()
    )

    limit = 27

    # Test every step report and ensure it's a GT object
    for i in range(1, limit):
        assert isinstance(validation.get_step_report(i=i), GT.GT)

    # Test with a fixed limit of `2`
    for i in range(1, limit):
        assert isinstance(validation.get_step_report(i=i, limit=2), GT.GT)

    # Test with `limit=None`
    for i in range(1, limit):
        assert isinstance(validation.get_step_report(i=i, limit=None), GT.GT)

    # Test with a custom header using static text
    for i in range(1, limit):
        assert isinstance(validation.get_step_report(i=i, header="Custom header"), GT.GT)

    # Test with a custom header using templating elements
    for i in range(1, limit):
        assert isinstance(validation.get_step_report(i=i, header="Title {title} {details}"), GT.GT)

    # Test with header removal
    for i in range(1, limit):
        assert isinstance(validation.get_step_report(i=i, header=None), GT.GT)

    #
    # Tests with a subset of columns
    #

    # All passing cases

    # Single column (target)
    assert isinstance(validation.get_step_report(i=1, columns_subset="a"), GT.GT)

    # Single column (non-target)
    assert isinstance(validation.get_step_report(i=1, columns_subset="b"), GT.GT)

    # Multiple columns (including target)
    assert isinstance(validation.get_step_report(i=1, columns_subset=["a", "b"]), GT.GT)

    # Multiple columns (excluding target)
    assert isinstance(validation.get_step_report(i=1, columns_subset=["b", "c"]), GT.GT)

    # Using single selector
    assert isinstance(validation.get_step_report(i=1, columns_subset=col("a")), GT.GT)
    assert isinstance(validation.get_step_report(i=1, columns_subset=col(matches("a"))), GT.GT)
    assert isinstance(validation.get_step_report(i=1, columns_subset=col(starts_with("a"))), GT.GT)

    # Using multiple selectors
    assert isinstance(
        validation.get_step_report(i=1, columns_subset=col(starts_with("a") | matches("b"))), GT.GT
    )

    # Failing cases

    # Single column (target)
    assert isinstance(validation.get_step_report(i=3, columns_subset="a"), GT.GT)

    # Single column (non-target)
    assert isinstance(validation.get_step_report(i=3, columns_subset="b"), GT.GT)

    # Multiple columns (including target)
    assert isinstance(validation.get_step_report(i=3, columns_subset=["a", "b"]), GT.GT)

    # Multiple columns (excluding target)
    assert isinstance(validation.get_step_report(i=3, columns_subset=["b", "c"]), GT.GT)

    # Using single selector
    assert isinstance(validation.get_step_report(i=3, columns_subset=col("a")), GT.GT)
    assert isinstance(validation.get_step_report(i=3, columns_subset=col(matches("a"))), GT.GT)
    assert isinstance(validation.get_step_report(i=3, columns_subset=col(starts_with("a"))), GT.GT)

    # Using multiple selectors
    assert isinstance(
        validation.get_step_report(i=3, columns_subset=col(starts_with("a") | matches("b"))), GT.GT
    )


@pytest.mark.parametrize("tbl_type", ["polars", "duckdb"])
def test_get_step_report_without_extracts(tbl_type) -> None:
    small_table = load_dataset(dataset="small_table", tbl_type=tbl_type)

    # Extracts are not collected with `collect_extracts=False`
    validation = (
        Validate(small_table)
        .col_vals_gt(columns="a", value=0)
        .col_vals_gt(columns="a", value=3)
        .rows_distinct()
        .interrogate(collect_extracts=False)
    )

    # A step where all rows pass doesn't need the extract
    assert isinstance(validation.get_step_report(i=1), GT.GT)

    # Failing steps say that the failing rows were not collected
    for i in [2, 3]:
        with pytest.raises(ValueError, match="were not collected"):
            validation.get_step_report(i=i)


@pytest.mark.parametrize(
    "method, kwargs, expected",
    [
        ("col_vals_within_spec", {"spec": "postal_code[CA]"}, "code within spec postal_code[CA]"),
        ("col_vals_str_len", {"min_val": 3}, "length(code) &ge; 3"),
        ("col_vals_str_len", {"max_val": 7}, "length(code) &le; 7"),
        ("col_vals_str_len", {"min_val": 3, "max_val": 7}, "3 &le; length(code) &le; 7"),
    ],
)
@pytest.mark.parametrize("codes", [["K1A 0B1"], ["K1A 0B1", "x", "K1A 0B1 K1A 0B1"]])
def test_get_step_report_spec_and_length_assertion(method, kwargs, expected, codes) -> None:
    validation = getattr(Validate(pl.DataFrame({"code": codes})), method)("code", **kwargs)
    html = validation.interrogate().get_step_report(i=1).as_raw_html()

    # The report says what was checked, whether the step passes or not
    assert f">{expected}</code>" in html
    assert f">{method}</code>" not in html


def test_get_step_report_failing_inputs() -> None:
    small_table = load_dataset(dataset="small_table", tbl_type="pandas")

    validation = Validate(small_table).col_vals_gt(columns="a", value=0).interrogate()

    with pytest.raises(ValueError):
        validation.get_step_report(i=0)

    with pytest.raises(ValueError):
        validation.get_step_report(i=2)

    with pytest.raises(ValueError):
        validation.get_step_report(i=1, limit=0)

    with pytest.raises(ValueError):
        validation.get_step_report(i=1, limit=-5)


def test_get_step_report_inactive_step() -> None:
    small_table = load_dataset(dataset="small_table", tbl_type="pandas")

    validation = Validate(small_table).col_vals_gt(columns="a", value=0, active=False).interrogate()

    assert validation.get_step_report(i=1) == "This validation step is inactive."


@pytest.mark.parametrize("tbl_type", ["duckdb", "memtable"])
def test_get_data_extracts_ibis(tbl_type) -> None:
    # Failing rows are extracted for Ibis tables too (as a Polars DataFrame), and the step
    # reports for failing steps can be produced from them
    small_table = load_dataset(dataset="small_table", tbl_type="polars")
    if tbl_type == "memtable":
        tbl = ibis.memtable(small_table)
    else:
        tbl = load_dataset(dataset="small_table", tbl_type="duckdb")

    validation = (
        Validate(tbl)
        .col_vals_gt(columns="d", value=1000)
        .col_vals_not_null(columns="c")
        .rows_distinct()
        .rows_complete()
        .interrogate(extract_limit=3)
    )

    expected_rows = {1: [5, 7, 9], 2: [4, 13], 3: [9, 10], 4: [4, 13]}
    for i, rows in expected_rows.items():
        extract = validation.get_data_extracts(i=i, frame=True)
        assert isinstance(extract, pl.DataFrame)
        assert extract["_row_num_"].to_list() == rows
        assert isinstance(validation.get_step_report(i=i), GT.GT)

    # The extract has the table's columns (and no internal ones)
    assert validation.get_data_extracts(i=1, frame=True).columns == ["_row_num_"] + list(
        small_table.columns
    )


def test_get_data_extracts_ibis_ties_are_stable() -> None:
    # Database tables are numbered by their first column, with ties broken by the other columns,
    # so the extract doesn't vary from run to run
    tbl = load_dataset(dataset="game_revenue", tbl_type="duckdb")

    extracts = [
        Validate(tbl).col_vals_gt(columns="item_revenue", value=1.0).interrogate() for _ in range(3)
    ]
    extracts = [v.get_data_extracts(i=1, frame=True) for v in extracts]

    assert len(extracts[0]) == 500
    for extract in extracts[1:]:
        assert_frame_equal(extract, extracts[0])


def test_get_step_report_eval_error_step() -> None:
    small_table = load_dataset(dataset="small_table", tbl_type="polars")

    validation = Validate(small_table).col_vals_gt(columns="nonexistent", value=0).interrogate()

    report = validation.get_step_report(i=1)
    assert report.startswith("Step 1 couldn't be evaluated.")
    assert "nonexistent" in report


def test_get_step_report_column_created_by_pre() -> None:
    # A column that only exists after `pre=` has no position in the table, but the report works
    small_table = load_dataset(dataset="small_table", tbl_type="polars")

    validation = (
        Validate(small_table)
        .col_vals_gt(columns="a2", value=10, pre=lambda df: df.with_columns(a2=pl.col("a") * 2))
        .interrogate()
    )

    assert validation.n_failed(i=1, scalar=True) > 0
    assert isinstance(validation.get_step_report(i=1), GT.GT)


@pytest.mark.parametrize(
    "schema",
    [
        Schema(columns=[("a", ["String", "Int64"])]),
        Schema(columns=[("a", ["String", "Int64"]), ("b", "Int64")]),
        Schema(columns=[("a", ["String", "Int64"]), ("b", "Int64"), ("c", "Float64")]),
        Schema(columns=[("a", ["Str", "Int64"])]),
        Schema(columns=[("a", ["String", "Int64"]), ("b", "Int")]),
        Schema(columns=[("a", ["String", "Int64"]), ("b", "Int"), ("c", "Float64")]),
        Schema(columns=[("a", ["String", "Int64"]), ("d", "Float64")]),
        Schema(columns=[("a", ["String", "Int64"]), ("b", "Int64"), ("z", "Float64")]),
        Schema(
            columns=[("a", ["String", "Int64"]), ("b", "Int64"), ("c", "Float64"), ("z", "Float64")]
        ),
    ],
)
def test_get_step_report_schema_checks(schema) -> None:
    tbl = pl.DataFrame(
        {
            "a": ["apple", "banana", "cherry", "date"],
            "b": [1, 6, 3, 5],
            "c": [1.1, 2.2, 3.3, 4.4],
        }
    )

    for in_order in [True, False]:
        validation = (
            Validate(data=tbl)
            .col_schema_match(schema=schema, complete=True, in_order=in_order)
            .interrogate()
        )

        assert isinstance(validation.get_step_report(i=1), GT.GT)


def test_get_dataframe_report_wrong_tbl_type_messaging():
    tbl = pl.DataFrame({"name": ["Monica", "Erica", "Rita", "Tina"], "mambo_no": [2, 3, 4, 5]})

    validation = Validate(data=tbl).col_vals_gt(columns="mambo_no", value=5).interrogate()

    with pytest.raises(ValueError, match="The DataFrame type `polar` is not valid. Choose one of"):
        validation.get_dataframe_report("polar")


@pytest.mark.parametrize(
    "library, tbl_type", [("Polars", "polars"), ("Pandas", "pandas"), ("Ibis", "duckdb")]
)
def test_get_dataframe_report_missing_libraries(library, tbl_type):
    validation = Validate(data=load_dataset("small_table"))

    with patch("pointblank.validate._is_lib_present") as mock_is_lib:
        mock_is_lib.return_value = False  # library not present

        with pytest.raises(ImportError, match=f"The {library} library is not installed"):
            validation.get_dataframe_report(tbl_type)


def test_get_dataframe_report_returns_polars_df():
    validation = Validate(data=load_dataset("small_table"))
    df_polars = validation.get_dataframe_report("polars")
    assert isinstance(df_polars, pl.DataFrame)


def test_get_dataframe_report_returns_pandas_df():
    validation = Validate(data=load_dataset("small_table"))
    df_pandas = validation.get_dataframe_report("pandas")
    assert isinstance(df_pandas, pd.DataFrame)


def test_get_dataframe_report_returns_ibis_memtable():
    validation = Validate(data=load_dataset("small_table"))
    df_ibis = validation.get_dataframe_report("duckdb")
    assert isinstance(df_ibis, ibis.expr.types.relations.Table)


@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "duckdb"])
def test_get_dataframe_report_with_list_column(tbl_type):
    # `rows_distinct()`/`rows_complete()` with `columns_subset=` store a list of columns
    df = pl.DataFrame({"a": [1, 2, 2], "b": ["x", "y", None]})
    validation = (
        Validate(df)
        .rows_distinct(columns_subset=["a", "b"])
        .rows_complete(columns_subset=["a"])
        .col_exists(columns="a")
        .interrogate()
    )

    report = validation.get_dataframe_report(tbl_type)

    if tbl_type == "duckdb":
        report = report.to_pandas()
    columns = list(report["columns"])
    assert columns == ["a, b", "a", "a"]


def test_get_dataframe_report_duckdb_with_non_string_values():
    # `values` holds numbers, sets, (left, right) bounds and strings; the duckdb report stores each
    # as JSON text in a string column, so strings that look like JSON keep their type
    import json

    df = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    validation = (
        Validate(df)
        .col_vals_gt(columns="a", value=0)
        .col_vals_in_set(columns="b", set=["x", "y"])
        .col_vals_between(columns="a", left=0, right=5)
        .col_vals_regex(columns="b", pattern="[a-z]")
        .col_exists(columns="a")
        .col_vals_eq(columns="b", value="123")
        .col_vals_eq(columns="b", value="true")
        .col_vals_eq(columns="b", value="null")
        .col_vals_eq(columns="b", value='"q"')
        .interrogate()
    )

    report = validation.get_dataframe_report("duckdb")
    expected = [0, ["x", "y"], [0, 5], "[a-z]", None, "123", "true", "null", '"q"']

    # The stored text is valid JSON, and reads back the same way with every Ibis converter
    stored = report.to_pyarrow()["values"].to_pylist()
    assert stored[3] == '"[a-z]"'
    assert [None if v is None else json.loads(v) for v in stored] == expected
    assert report.to_polars()["values"].to_list() == stored
    # pandas 3's `str` dtype gives NaN for missing values
    assert [None if pd.isna(v) else v for v in report.to_pandas()["values"]] == stored


@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "duckdb"])
def test_get_dataframe_report_step_evaluated(tbl_type):
    # `True` for an evaluated step, `False` for one that couldn't be, `None` for an inactive one
    validation = (
        Validate(pl.DataFrame({"a": [1, 2]}))
        .col_vals_gt(columns="a", value=0)
        .col_vals_gt(columns="nonexistent", value=0)
        .col_vals_gt(columns="a", value=0, active=False)
        .interrogate()
    )

    report = validation.get_dataframe_report(tbl_type=tbl_type)
    if tbl_type == "duckdb":
        report = report.to_polars()

    step_evaluated = [None if pd.isna(v) else v for v in report["step_evaluated"]]
    assert step_evaluated == [True, False, None]


@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "duckdb"])
def test_get_dataframe_report_composite_key(tbl_type):
    # A composite key in `col_vals_in_table()` is reported with all of its columns
    ref = pl.DataFrame({"x": [1, 2], "y": ["p", "q"]})
    validation = (
        Validate(pl.DataFrame({"a": [1, 2], "b": ["p", "z"]}))
        .col_vals_in_table(columns=["a", "b"], ref_table=ref, ref_column=["x", "y"])
        .interrogate()
    )

    assert validation.validation_info[0].column == ["a", "b"]
    assert validation.n_failed(i=1, scalar=True) == 1

    report = validation.get_dataframe_report(tbl_type=tbl_type)
    if tbl_type == "duckdb":
        report = report.to_polars()
    assert list(report["columns"]) == ["a, b"]


@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "duckdb"])
@pytest.mark.parametrize("interrogated", [False, True])
def test_get_dataframe_report_segmented_steps(tbl_type, interrogated):
    # After interrogation, each segmented step holds a `(column, value)` pair
    validation = (
        Validate(pl.DataFrame({"a": [1, 2, 3], "g": ["x", "y", "x"]}))
        .col_vals_gt(columns="a", value=1, segments="g")
        .col_vals_gt(columns="a", value=0)
    )
    if interrogated:
        validation = validation.interrogate()

    report = validation.get_dataframe_report(tbl_type=tbl_type)
    if tbl_type == "duckdb":
        report = report.to_polars()

    expected = [True, True, False] if interrogated else [True, False]
    assert list(report["segmented"]) == expected


def get_schema_info(
    data_tbl,
    schema,
    passed: bool = True,
    complete: bool = True,
    in_order: bool = True,
    case_sensitive_colnames: bool = True,
    case_sensitive_dtypes: bool = True,
    full_match_dtypes: bool = True,
):
    return _get_schema_validation_info(
        data_tbl=data_tbl,
        schema=schema,
        passed=passed,
        complete=complete,
        in_order=in_order,
        case_sensitive_colnames=case_sensitive_colnames,
        case_sensitive_dtypes=case_sensitive_dtypes,
        full_match_dtypes=full_match_dtypes,
    )


def assert_schema_cols(schema_info, expectations) -> None:
    (
        expected_columns_found,
        expected_columns_not_found,
        expected_columns_unmatched,
    ) = expectations

    assert schema_info["columns_found"] == expected_columns_found, (
        f"Expected {expected_columns_found}, but got {schema_info['columns_found']}"
    )
    assert schema_info["columns_not_found"] == expected_columns_not_found, (
        f"Expected {expected_columns_not_found}, but got {schema_info['columns_not_found']}"
    )
    assert schema_info["columns_unmatched"] == expected_columns_unmatched, (
        f"Expected {expected_columns_unmatched}, but got {schema_info['columns_unmatched']}"
    )


def assert_col_dtype_match(schema_info, column: str) -> None:
    if column not in schema_info["columns"]:
        assert False

    assert schema_info["columns"][column]["dtype_matched"]


def assert_col_dtype_mismatch(schema_info, column: str) -> None:
    if column not in schema_info["columns"]:
        assert False

    assert not schema_info["columns"][column]["dtype_matched"]


def assert_col_index_match(schema_info, column: str) -> None:
    if column not in schema_info["columns"]:
        assert False

    assert schema_info["columns"][column]["index_matched"]


def assert_col_index_mismatch(schema_info, column: str) -> None:
    if column not in schema_info["columns"]:
        assert False

    assert not schema_info["columns"][column]["index_matched"]


def assert_col_dtype_absent(schema_info, column: str) -> None:
    if column not in schema_info["columns"]:
        assert False

    assert not schema_info["columns"][column]["dtype_present"]


def assert_columns_full_set(schema_info) -> None:
    assert schema_info["columns_full_set"]


def assert_columns_subset(schema_info) -> None:
    assert schema_info["columns_subset"]


def assert_columns_not_a_set(schema_info) -> None:
    assert not schema_info["columns_full_set"] and not schema_info["columns_subset"]


def assert_columns_matched_in_order(schema_info, reverse=False) -> None:
    if reverse:
        assert not schema_info["columns_matched_in_order"]
    else:
        assert schema_info["columns_matched_in_order"]
    return


def assert_columns_matched_any_order(schema_info, reverse=False) -> None:
    if reverse:
        assert not schema_info["columns_matched_any_order"]
    else:
        assert schema_info["columns_matched_any_order"]
    return


def schema_info_str(schema_info) -> str:
    return pprint.pformat(schema_info, sort_dicts=False, width=100)


def test_get_schema_validation_info(tbl_schema_tests, snapshot) -> None:
    # Note regarding the input in the `assert_schema_cols()` testing function
    #
    # The main input is a tuple of three lists:
    # - the first list contains the target columns matched to expected columns
    # - the second list contains the target columns not matched by the expected columns
    # - the third list holds the expected columns having no match to the target columns
    #
    # target columns = columns in the data table
    # expected columns = columns in the supplied schema

    # 1. Schema matches completely and in order; dtypes all correct
    schema = Schema(
        columns=[
            ("a", "String"),
            ("b", "Int64"),
            ("c", "Float64"),
        ]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, (["a", "b", "c"], [], []))
    assert_columns_full_set(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_match(schema_info, "a")
    assert_col_dtype_match(schema_info, "b")
    assert_col_dtype_match(schema_info, "c")
    assert_col_index_match(schema_info, "a")
    assert_col_index_match(schema_info, "b")
    assert_col_index_match(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_01-0.txt")

    # 2. Schema matches completely; option taken to match any of two different dtypes for
    # column `a`, but all dtypes correct
    schema = Schema(
        columns=[
            ("a", ["String", "Int64"]),
            ("b", "Int64"),
            ("c", "Float64"),
        ]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, (["a", "b", "c"], [], []))
    assert_columns_full_set(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_match(schema_info, "a")
    assert_col_dtype_match(schema_info, "b")
    assert_col_dtype_match(schema_info, "c")
    assert_col_index_match(schema_info, "a")
    assert_col_index_match(schema_info, "b")
    assert_col_index_match(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_02-0.txt")

    # 3. Schema has all three columns accounted for but in an incorrect order; dtypes correct
    schema = Schema(
        columns=[
            ("b", "Int64"),
            ("a", "String"),
            ("c", "Float64"),
        ]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, (["a", "b", "c"], [], []))
    assert_columns_full_set(schema_info)
    assert_columns_matched_in_order(schema_info, reverse=True)
    assert_columns_matched_any_order(schema_info)
    assert_col_dtype_match(schema_info, "b")
    assert_col_dtype_match(schema_info, "a")
    assert_col_dtype_match(schema_info, "c")
    assert_col_index_mismatch(schema_info, "a")
    assert_col_index_mismatch(schema_info, "b")
    assert_col_index_match(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_03-0.txt")

    # 4. Schema has all three columns accounted for but in an incorrect order; option taken to
    # match any of two different dtypes for column `a`, but all dtypes correct
    schema = Schema(
        columns=[
            ("b", "Int64"),
            ("a", ["Int64", "String"]),
            ("c", "Float64"),
        ]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, (["a", "b", "c"], [], []))
    assert_columns_full_set(schema_info)
    assert_columns_matched_in_order(schema_info, reverse=True)
    assert_columns_matched_any_order(schema_info)
    assert_col_dtype_match(schema_info, "b")
    assert_col_dtype_match(schema_info, "a")
    assert_col_dtype_match(schema_info, "c")
    assert_col_index_mismatch(schema_info, "a")
    assert_col_index_mismatch(schema_info, "b")
    assert_col_index_match(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_04-0.txt")

    # 5. Schema has all three columns matching, correct order; no dtypes provided
    schema = Schema(
        columns=[
            ("a",),
            ("b",),
            ("c",),
        ]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, (["a", "b", "c"], [], []))
    assert_columns_full_set(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_absent(schema_info, "a")
    assert_col_dtype_absent(schema_info, "b")
    assert_col_dtype_absent(schema_info, "c")
    assert_col_index_match(schema_info, "a")
    assert_col_index_match(schema_info, "b")
    assert_col_index_match(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_05-0.txt")

    # 6. Schema has all three columns matching, correct order; incorrect dtypes
    schema = Schema(
        columns=[
            ("a", ["invalid", "invalid"]),
            ("b", "invalid"),
            ("c", "invalid"),
        ]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, (["a", "b", "c"], [], []))
    assert_columns_full_set(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "a")
    assert_col_dtype_mismatch(schema_info, "b")
    assert_col_dtype_mismatch(schema_info, "c")
    assert_col_index_match(schema_info, "a")
    assert_col_index_match(schema_info, "b")
    assert_col_index_match(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_06-0.txt")

    # 7. Schema has 2/3 columns matching, correct order; incorrect dtypes
    schema = Schema(
        columns=[
            ("a", ["invalid", "invalid"]),
            ("c", "invalid"),
        ]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, (["a", "c"], ["b"], []))
    assert_columns_subset(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "a")
    assert_col_dtype_mismatch(schema_info, "c")
    assert_col_index_match(schema_info, "a")
    assert_col_index_mismatch(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_07-0.txt")

    # 8. Schema has 2/3 columns matching, incorrect order; incorrect dtypes
    schema = Schema(
        columns=[
            ("c", "invalid"),
            ("a", ["invalid", "invalid"]),
        ]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, (["a", "c"], ["b"], []))
    assert_columns_subset(schema_info)
    assert_columns_matched_in_order(schema_info, reverse=True)
    assert_columns_matched_any_order(schema_info)
    assert_col_dtype_mismatch(schema_info, "a")
    assert_col_dtype_mismatch(schema_info, "c")
    assert_col_index_mismatch(schema_info, "a")
    assert_col_index_mismatch(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_08-0.txt")

    # 9. Schema has single column match; incorrect dtype
    schema = Schema(
        columns=[
            ("c", "invalid"),
        ]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, (["c"], ["a", "b"], []))
    assert_columns_subset(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "c")
    assert_col_index_mismatch(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_09-0.txt")

    # 10. Schema is empty
    schema = Schema(columns=[])
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, ([], ["a", "b", "c"], []))
    assert_columns_not_a_set(schema_info)
    assert_columns_matched_in_order(schema_info, reverse=True)
    assert_columns_matched_any_order(schema_info, reverse=True)

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_10-0.txt")

    # 11. Schema has complete match of columns plus an additional, unmatched column
    schema = Schema(
        columns=[("a", ["String", "Int64"]), ("b", "Int64"), ("c", "Float64"), ("d", "String")]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, (["a", "b", "c"], [], ["d"]))
    assert_columns_not_a_set(schema_info)
    assert_columns_matched_in_order(schema_info, reverse=True)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_match(schema_info, "a")
    assert_col_dtype_match(schema_info, "b")
    assert_col_dtype_match(schema_info, "c")
    assert_col_dtype_mismatch(schema_info, "d")
    assert_col_index_match(schema_info, "a")
    assert_col_index_match(schema_info, "b")
    assert_col_index_match(schema_info, "c")
    assert_col_index_mismatch(schema_info, "d")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_11-0.txt")

    # 12. Schema has partial match of columns (in right order) plus an additional, unmatched column
    schema = Schema(columns=[("a", ["String", "Int64"]), ("c", "Float64"), ("d", "String")])
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, (["a", "c"], ["b"], ["d"]))
    assert_columns_not_a_set(schema_info)
    assert_columns_matched_in_order(schema_info, reverse=True)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_match(schema_info, "a")
    assert_col_dtype_match(schema_info, "c")
    assert_col_dtype_mismatch(schema_info, "d")
    assert_col_index_match(schema_info, "a")
    assert_col_index_mismatch(schema_info, "c")
    assert_col_index_mismatch(schema_info, "d")
    assert_col_index_match(schema_info, "a")
    assert_col_index_mismatch(schema_info, "c")
    assert_col_index_mismatch(schema_info, "d")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_12-0.txt")

    # 13. Schema has no matches to any column names
    schema = Schema(
        columns=[
            ("x", "String"),
            ("y", "Int64"),
            ("z", "Float64"),
        ]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, ([], ["a", "b", "c"], ["x", "y", "z"]))
    assert_columns_not_a_set(schema_info)
    assert_columns_matched_in_order(schema_info, reverse=True)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_index_mismatch(schema_info, "x")
    assert_col_index_mismatch(schema_info, "y")
    assert_col_index_mismatch(schema_info, "z")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_13-0.txt")

    # 14. Schema has all columns matching in case-insensitive manner, correct order; dtypes
    # all correct
    schema = Schema(
        columns=[
            ("A", "String"),
            ("B", "Int64"),
            ("C", "Float64"),
        ]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, ([], ["a", "b", "c"], ["A", "B", "C"]))
    assert_columns_not_a_set(schema_info)
    assert_columns_matched_in_order(schema_info, reverse=True)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "A")
    assert_col_dtype_mismatch(schema_info, "B")
    assert_col_dtype_mismatch(schema_info, "C")
    assert_col_index_mismatch(schema_info, "A")
    assert_col_index_mismatch(schema_info, "B")
    assert_col_index_mismatch(schema_info, "C")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_14-0.txt")

    # 14-1. Using `case_sensitive_colnames=False`
    schema_info = get_schema_info(
        data_tbl=tbl_schema_tests, schema=schema, case_sensitive_colnames=False
    )
    assert_schema_cols(schema_info, (["a", "b", "c"], [], []))
    assert_columns_full_set(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_match(schema_info, "A")
    assert_col_dtype_match(schema_info, "B")
    assert_col_dtype_match(schema_info, "C")
    assert_col_index_match(schema_info, "A")
    assert_col_index_match(schema_info, "B")
    assert_col_index_match(schema_info, "C")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_14-1.txt")

    # 15. Schema has all columns matching in case-insensitive manner, correct order; dtypes
    # all correct
    schema = Schema(
        columns=[
            ("B", "Int64"),
            ("A", "String"),
            ("C", "Float64"),
        ]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, ([], ["a", "b", "c"], ["B", "A", "C"]))
    assert_columns_not_a_set(schema_info)
    assert_columns_matched_in_order(schema_info, reverse=True)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "B")
    assert_col_dtype_mismatch(schema_info, "A")
    assert_col_dtype_mismatch(schema_info, "C")
    assert_col_index_mismatch(schema_info, "B")
    assert_col_index_mismatch(schema_info, "A")
    assert_col_index_mismatch(schema_info, "C")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_15-0.txt")

    # 15-1. Using `case_sensitive_colnames=False`
    schema_info = get_schema_info(
        data_tbl=tbl_schema_tests, schema=schema, case_sensitive_colnames=False
    )
    assert_schema_cols(schema_info, (["a", "b", "c"], [], []))
    assert_columns_full_set(schema_info)
    assert_columns_matched_in_order(schema_info, reverse=True)
    assert_columns_matched_any_order(schema_info)
    assert_col_dtype_match(schema_info, "A")
    assert_col_dtype_match(schema_info, "B")
    assert_col_dtype_match(schema_info, "C")
    assert_col_index_mismatch(schema_info, "B")
    assert_col_index_mismatch(schema_info, "A")
    assert_col_index_match(schema_info, "C")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_15-1.txt")

    # 16. Schema has 2/3 columns matching in case-insensitive manner, correct order; dtypes
    # all correct
    schema = Schema(
        columns=[
            ("A", "String"),
            ("C", "Float64"),
        ]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, ([], ["a", "b", "c"], ["A", "C"]))
    assert_columns_not_a_set(schema_info)
    assert_columns_matched_in_order(schema_info, reverse=True)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "A")
    assert_col_dtype_mismatch(schema_info, "C")
    assert_col_index_mismatch(schema_info, "A")
    assert_col_index_mismatch(schema_info, "C")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_16-0.txt")

    # 16-1. Using `case_sensitive_colnames=False`
    schema_info = get_schema_info(
        data_tbl=tbl_schema_tests, schema=schema, case_sensitive_colnames=False
    )
    assert_schema_cols(schema_info, (["a", "c"], ["b"], []))
    assert_columns_subset(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_match(schema_info, "A")
    assert_col_dtype_match(schema_info, "C")
    assert_col_index_match(schema_info, "A")
    assert_col_index_mismatch(schema_info, "C")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_16-1.txt")

    # 17. Schema has 2/3 columns matching in case-insensitive manner, incorrect order; dtypes
    # all correct
    schema = Schema(
        columns=[
            ("C", "Float64"),
            ("A", "String"),
        ]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, ([], ["a", "b", "c"], ["C", "A"]))
    assert_columns_not_a_set(schema_info)
    assert_columns_matched_in_order(schema_info, reverse=True)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "C")
    assert_col_dtype_mismatch(schema_info, "A")
    assert_col_index_mismatch(schema_info, "C")
    assert_col_index_mismatch(schema_info, "A")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_17-0.txt")

    # 17-1. Using `case_sensitive_colnames=False`
    schema_info = get_schema_info(
        data_tbl=tbl_schema_tests, schema=schema, case_sensitive_colnames=False
    )
    assert_schema_cols(schema_info, (["a", "c"], ["b"], []))
    assert_columns_subset(schema_info)
    assert_columns_matched_in_order(schema_info, reverse=True)
    assert_columns_matched_any_order(schema_info)
    assert_col_dtype_match(schema_info, "C")
    assert_col_dtype_match(schema_info, "A")
    assert_col_index_mismatch(schema_info, "C")
    assert_col_index_mismatch(schema_info, "A")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_17-1.txt")

    # 18. Schema has one column matching in case-insensitive manner; dtypes is correct
    schema = Schema(
        columns=[
            ("C", "Float64"),
        ]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, ([], ["a", "b", "c"], ["C"]))
    assert_columns_not_a_set(schema_info)
    assert_columns_matched_in_order(schema_info, reverse=True)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "C")
    assert_col_index_mismatch(schema_info, "C")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_18-0.txt")

    # 18-1. Using `case_sensitive_colnames=False`
    schema_info = get_schema_info(
        data_tbl=tbl_schema_tests, schema=schema, case_sensitive_colnames=False
    )
    assert_schema_cols(schema_info, (["c"], ["a", "b"], []))
    assert_columns_subset(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_match(schema_info, "C")
    assert_col_index_mismatch(schema_info, "C")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_18-1.txt")

    # 19. Schema has all three columns matching, correct order; dtypes don't match case
    # of actual dtypes
    schema = Schema(
        columns=[
            ("a", "string"),
            ("b", "int64"),
            ("c", "float64"),
        ]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, (["a", "b", "c"], [], []))
    assert_columns_full_set(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "a")
    assert_col_dtype_mismatch(schema_info, "b")
    assert_col_dtype_mismatch(schema_info, "c")
    assert_col_index_match(schema_info, "a")
    assert_col_index_match(schema_info, "b")
    assert_col_index_match(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_19-0.txt")

    # 19-1. Using `case_sensitive_dtypes=False`
    schema_info = get_schema_info(
        data_tbl=tbl_schema_tests, schema=schema, case_sensitive_dtypes=False
    )
    assert_schema_cols(schema_info, (["a", "b", "c"], [], []))
    assert_columns_full_set(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_match(schema_info, "a")
    assert_col_dtype_match(schema_info, "b")
    assert_col_dtype_match(schema_info, "c")
    assert_col_index_match(schema_info, "a")
    assert_col_index_match(schema_info, "b")
    assert_col_index_match(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_19-1.txt")

    # 20. Schema has all three columns matching, correct order; dtypes are substrings
    # of actual dtypes
    schema = Schema(
        columns=[
            ("a", "Str"),
            ("b", "Int"),
            ("c", "Float"),
        ]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, (["a", "b", "c"], [], []))
    assert_columns_full_set(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "a")
    assert_col_dtype_mismatch(schema_info, "b")
    assert_col_dtype_mismatch(schema_info, "c")
    assert_col_index_match(schema_info, "a")
    assert_col_index_match(schema_info, "b")
    assert_col_index_match(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_20-0.txt")

    # 20-1. Using `full_match_dtypes=False`
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema, full_match_dtypes=False)
    assert_schema_cols(schema_info, (["a", "b", "c"], [], []))
    assert_columns_full_set(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_match(schema_info, "a")
    assert_col_dtype_match(schema_info, "b")
    assert_col_dtype_match(schema_info, "c")
    assert_col_index_match(schema_info, "a")
    assert_col_index_match(schema_info, "b")
    assert_col_index_match(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_20-1.txt")

    # 21. Schema has all three columns matching, correct order; dtypes are substrings of
    # actual dtypes where case doesn't match
    schema = Schema(
        columns=[
            ("a", "str"),
            ("b", "int"),
            ("c", "float"),
        ]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, (["a", "b", "c"], [], []))
    assert_columns_full_set(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "a")
    assert_col_dtype_mismatch(schema_info, "b")
    assert_col_dtype_mismatch(schema_info, "c")
    assert_col_index_match(schema_info, "a")
    assert_col_index_match(schema_info, "b")
    assert_col_index_match(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_21-0.txt")

    # 21-1. Using `case_sensitive_dtypes=False`
    schema_info = get_schema_info(
        data_tbl=tbl_schema_tests, schema=schema, case_sensitive_dtypes=False
    )
    assert_schema_cols(schema_info, (["a", "b", "c"], [], []))
    assert_columns_full_set(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "a")
    assert_col_dtype_mismatch(schema_info, "b")
    assert_col_dtype_mismatch(schema_info, "c")
    assert_col_index_match(schema_info, "a")
    assert_col_index_match(schema_info, "b")
    assert_col_index_match(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_21-1.txt")

    # 21-2. Using `full_match_dtypes=False`
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema, full_match_dtypes=False)
    assert_schema_cols(schema_info, (["a", "b", "c"], [], []))
    assert_columns_full_set(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "a")
    assert_col_dtype_mismatch(schema_info, "b")
    assert_col_dtype_mismatch(schema_info, "c")
    assert_col_index_match(schema_info, "a")
    assert_col_index_match(schema_info, "b")
    assert_col_index_match(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_21-2.txt")

    # 21-3. Using `case_sensitive_dtypes=False` and `full_match_dtypes=False`
    schema_info = get_schema_info(
        data_tbl=tbl_schema_tests,
        schema=schema,
        case_sensitive_dtypes=False,
        full_match_dtypes=False,
    )
    assert_schema_cols(schema_info, (["a", "b", "c"], [], []))
    assert_columns_full_set(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_match(schema_info, "a")
    assert_col_dtype_match(schema_info, "b")
    assert_col_dtype_match(schema_info, "c")
    assert_col_index_match(schema_info, "a")
    assert_col_index_match(schema_info, "b")
    assert_col_index_match(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_21-3.txt")

    # 22. Schema has all 2/3 columns matching, missing one, correct order; dtypes don't match case
    # of actual dtypes
    schema = Schema(
        columns=[
            ("a", "string"),
            ("c", "float64"),
        ]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, (["a", "c"], ["b"], []))
    assert_columns_subset(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "a")
    assert_col_dtype_mismatch(schema_info, "c")
    assert_col_index_match(schema_info, "a")
    assert_col_index_mismatch(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_22-0.txt")

    # 22-1. Using `case_sensitive_dtypes=False`
    schema_info = get_schema_info(
        data_tbl=tbl_schema_tests, schema=schema, case_sensitive_dtypes=False
    )
    assert_schema_cols(schema_info, (["a", "c"], ["b"], []))
    assert_columns_subset(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_match(schema_info, "a")
    assert_col_dtype_match(schema_info, "c")
    assert_col_index_match(schema_info, "a")
    assert_col_index_mismatch(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_22-1.txt")

    # 23. Schema has all 2/3 columns matching, missing one, correct order; dtypes are substrings
    # of actual dtypes
    schema = Schema(
        columns=[
            ("a", "Str"),
            ("c", "Float"),
        ]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, (["a", "c"], ["b"], []))
    assert_columns_subset(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "a")
    assert_col_dtype_mismatch(schema_info, "c")
    assert_col_index_match(schema_info, "a")
    assert_col_index_mismatch(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_23-0.txt")

    # 23-1. Using `full_match_dtypes=False`
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema, full_match_dtypes=False)
    assert_schema_cols(schema_info, (["a", "c"], ["b"], []))
    assert_columns_subset(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_match(schema_info, "a")
    assert_col_dtype_match(schema_info, "c")
    assert_col_index_match(schema_info, "a")
    assert_col_index_mismatch(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_23-1.txt")

    # 24. Schema has all 2/3 columns matching, missing one, correct order; dtypes are substrings
    # of actual dtypes where case doesn't match
    schema = Schema(
        columns=[
            ("a", "str"),
            ("c", "float"),
        ]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, (["a", "c"], ["b"], []))
    assert_columns_subset(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "a")
    assert_col_dtype_mismatch(schema_info, "c")
    assert_col_index_match(schema_info, "a")
    assert_col_index_mismatch(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_24-0.txt")

    # 24-1. Using `case_sensitive_dtypes=False`
    schema_info = get_schema_info(
        data_tbl=tbl_schema_tests, schema=schema, case_sensitive_dtypes=False
    )
    assert_schema_cols(schema_info, (["a", "c"], ["b"], []))
    assert_columns_subset(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "a")
    assert_col_dtype_mismatch(schema_info, "c")
    assert_col_index_match(schema_info, "a")
    assert_col_index_mismatch(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_24-1.txt")

    # 24-2. Using `full_match_dtypes=False`
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema, full_match_dtypes=False)
    assert_schema_cols(schema_info, (["a", "c"], ["b"], []))
    assert_columns_subset(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "a")
    assert_col_dtype_mismatch(schema_info, "c")
    assert_col_index_match(schema_info, "a")
    assert_col_index_mismatch(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_24-2.txt")

    # 24-3. Using `case_sensitive_dtypes=False` and `full_match_dtypes=False`
    schema_info = get_schema_info(
        data_tbl=tbl_schema_tests,
        schema=schema,
        case_sensitive_dtypes=False,
        full_match_dtypes=False,
    )
    assert_schema_cols(schema_info, (["a", "c"], ["b"], []))
    assert_columns_subset(schema_info)
    assert_columns_matched_in_order(schema_info)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_match(schema_info, "a")
    assert_col_dtype_match(schema_info, "c")
    assert_col_index_match(schema_info, "a")
    assert_col_index_mismatch(schema_info, "c")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_24-3.txt")

    # 25. Schema has all 2/3 columns matching, missing one, an unmatched column, correct order for
    # the matching set; dtypes are substrings of actual dtypes where case doesn't match
    schema = Schema(
        columns=[
            ("A", "str"),
            ("C", "float"),
            ("X", "int"),
        ]
    )
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema)
    assert_schema_cols(schema_info, ([], ["a", "b", "c"], ["A", "C", "X"]))
    assert_columns_not_a_set(schema_info)
    assert_columns_matched_in_order(schema_info, reverse=True)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "A")
    assert_col_dtype_mismatch(schema_info, "C")
    assert_col_dtype_mismatch(schema_info, "X")
    assert_col_index_mismatch(schema_info, "A")
    assert_col_index_mismatch(schema_info, "C")
    assert_col_index_mismatch(schema_info, "X")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_25-0.txt")

    # 25-1. Using `case_sensitive_colnames=False`
    schema_info = get_schema_info(
        data_tbl=tbl_schema_tests, schema=schema, case_sensitive_colnames=False
    )
    assert_schema_cols(schema_info, (["a", "c"], ["b"], ["X"]))
    assert_columns_not_a_set(schema_info)
    assert_columns_matched_in_order(schema_info, reverse=True)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "A")
    assert_col_dtype_mismatch(schema_info, "C")
    assert_col_dtype_mismatch(schema_info, "X")
    assert_col_index_match(schema_info, "A")
    assert_col_index_mismatch(schema_info, "C")
    assert_col_index_mismatch(schema_info, "X")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_25-1.txt")

    # 25-2. Using `case_sensitive_dtypes=False`
    schema_info = get_schema_info(
        data_tbl=tbl_schema_tests, schema=schema, case_sensitive_dtypes=False
    )
    assert_schema_cols(schema_info, ([], ["a", "b", "c"], ["A", "C", "X"]))
    assert_columns_not_a_set(schema_info)
    assert_columns_matched_in_order(schema_info, reverse=True)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "A")
    assert_col_dtype_mismatch(schema_info, "C")
    assert_col_dtype_mismatch(schema_info, "X")
    assert_col_index_mismatch(schema_info, "A")
    assert_col_index_mismatch(schema_info, "C")
    assert_col_index_mismatch(schema_info, "X")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_25-2.txt")

    # 25-3. Using `full_match_dtypes=False`
    schema_info = get_schema_info(data_tbl=tbl_schema_tests, schema=schema, full_match_dtypes=False)
    assert_schema_cols(schema_info, ([], ["a", "b", "c"], ["A", "C", "X"]))
    assert_columns_not_a_set(schema_info)
    assert_columns_matched_in_order(schema_info, reverse=True)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "A")
    assert_col_dtype_mismatch(schema_info, "C")
    assert_col_dtype_mismatch(schema_info, "X")
    assert_col_index_mismatch(schema_info, "A")
    assert_col_index_mismatch(schema_info, "C")
    assert_col_index_mismatch(schema_info, "X")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_25-3.txt")

    # 25-4. Using `case_sensitive_colnames=False` and `case_sensitive_dtypes=False`
    schema_info = get_schema_info(
        data_tbl=tbl_schema_tests,
        schema=schema,
        case_sensitive_colnames=False,
        case_sensitive_dtypes=False,
    )
    assert_schema_cols(schema_info, (["a", "c"], ["b"], ["X"]))
    assert_columns_not_a_set(schema_info)
    assert_columns_matched_in_order(schema_info, reverse=True)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_mismatch(schema_info, "A")
    assert_col_dtype_mismatch(schema_info, "C")
    assert_col_dtype_mismatch(schema_info, "X")
    assert_col_index_match(schema_info, "A")
    assert_col_index_mismatch(schema_info, "C")
    assert_col_index_mismatch(schema_info, "X")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_25-4.txt")

    # 25-5. Using `case_sensitive_colnames=False`, `case_sensitive_dtypes=False`, and
    # `full_match_dtypes=False`
    schema_info = get_schema_info(
        data_tbl=tbl_schema_tests,
        schema=schema,
        case_sensitive_colnames=False,
        case_sensitive_dtypes=False,
        full_match_dtypes=False,
    )
    assert_schema_cols(schema_info, (["a", "c"], ["b"], ["X"]))
    assert_columns_not_a_set(schema_info)
    assert_columns_matched_in_order(schema_info, reverse=True)
    assert_columns_matched_any_order(schema_info, reverse=True)
    assert_col_dtype_match(schema_info, "A")
    assert_col_dtype_match(schema_info, "C")
    assert_col_dtype_mismatch(schema_info, "X")
    assert_col_index_match(schema_info, "A")
    assert_col_index_mismatch(schema_info, "C")
    assert_col_index_mismatch(schema_info, "X")

    # Take snapshot of schema info object
    snapshot.assert_match(schema_info_str(schema_info), "schema_info_25-5.txt")


def test_get_val_info(tbl_schema_tests) -> None:
    # 1. Schema matches completely and in order; dtypes all correct
    schema = Schema(
        columns=[
            ("a", "String"),
            ("b", "Int64"),
            ("c", "Float64"),
        ]
    )

    # Create a validation object
    validation = Validate(data=tbl_schema_tests).col_schema_match(schema=schema).interrogate()

    # Get the validation info from the first (and only) element of `validation_info` using
    # the `get_val_info()` method
    val_info = validation.validation_info[0].get_val_info()

    # Check that the `val_info` is a dictionary
    assert isinstance(val_info, dict)


def test_get_schema_step_report_01(tbl_schema_tests, snapshot) -> None:
    # 1. Schema matches completely and in order; dtypes all correct
    schema = Schema(
        columns=[
            ("a", "String"),
            ("b", "Int64"),
            ("c", "Float64"),
        ]
    )

    # Use `col_schema_match()` validation method to perform schema check
    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_01-0.txt")


def test_get_schema_step_report_01_1(tbl_schema_tests, snapshot) -> None:
    # 1-1. Schema matches completely and in order; dtypes all correct
    # - use `complete=False` / `in_order=True`
    schema = Schema(
        columns=[
            ("a", "String"),
            ("b", "Int64"),
            ("c", "Float64"),
        ]
    )

    # Use `col_schema_match()` validation method to perform schema check
    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=False,  # non-default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_01-1.txt")


def test_get_schema_step_report_01_2(tbl_schema_tests, snapshot) -> None:
    # 1-2. Schema matches completely and in order; dtypes all correct
    # - use `complete=True` / `in_order=False`
    schema = Schema(
        columns=[
            ("a", "String"),
            ("b", "Int64"),
            ("c", "Float64"),
        ]
    )

    # Use `col_schema_match()` validation method to perform schema check
    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=False,  # non-default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_01-2.txt")


def test_get_schema_step_report_01_3(tbl_schema_tests, snapshot) -> None:
    # 1-3. Schema matches completely and in order; dtypes all correct
    # - use `complete=False` / `in_order=False`
    schema = Schema(
        columns=[
            ("a", "String"),
            ("b", "Int64"),
            ("c", "Float64"),
        ]
    )

    # Use `col_schema_match()` validation method to perform schema check
    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=False,  # non-default
            in_order=False,  # non-default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_01-3.txt")


def test_get_schema_step_report_02(tbl_schema_tests, snapshot) -> None:
    # 2. Schema matches completely; option taken to match any of two different dtypes for column
    # "a", but all dtypes correct
    schema = Schema(
        columns=[
            ("a", ["String", "Int64"]),
            ("b", "Int64"),
            ("c", "Float64"),
        ]
    )

    # Use `col_schema_match()` validation method to perform schema check
    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_02-0.txt")


def test_get_schema_step_report_02_1(tbl_schema_tests, snapshot) -> None:
    # 2-1. Schema matches completely; option taken to match any of two different dtypes for column
    # "a", but all dtypes correct
    # - use `complete=False` / `in_order=True`
    schema = Schema(
        columns=[
            ("a", ["String", "Int64"]),
            ("b", "Int64"),
            ("c", "Float64"),
        ]
    )

    # Use `col_schema_match()` validation method to perform schema check
    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=False,  # non-default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_02-1.txt")


def test_get_schema_step_report_02_2(tbl_schema_tests, snapshot) -> None:
    # 2-2. Schema matches completely; option taken to match any of two different dtypes for column
    # "a", but all dtypes correct
    # - use `complete=True` / `in_order=False`
    schema = Schema(
        columns=[
            ("a", ["String", "Int64"]),
            ("b", "Int64"),
            ("c", "Float64"),
        ]
    )

    # Use `col_schema_match()` validation method to perform schema check
    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=False,  # non-default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_02-2.txt")


def test_get_schema_step_report_02_3(tbl_schema_tests, snapshot) -> None:
    # 2-3. Schema matches completely; option taken to match any of two different dtypes for column
    # "a", but all dtypes correct
    # - use `complete=False` / `in_order=False`
    schema = Schema(
        columns=[
            ("a", ["String", "Int64"]),
            ("b", "Int64"),
            ("c", "Float64"),
        ]
    )

    # Use `col_schema_match()` validation method to perform schema check
    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=False,  # non-default
            in_order=False,  # non-default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_02-3.txt")


def test_get_schema_step_report_03(tbl_schema_tests, snapshot) -> None:
    # 3. Schema has all three columns accounted for but in an incorrect order; dtypes correct
    schema = Schema(
        columns=[
            ("b", "Int64"),
            ("a", "String"),
            ("c", "Float64"),
        ]
    )

    # Use `col_schema_match()` validation method to perform schema check
    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_03-0.txt")


def test_get_schema_step_report_03_1(tbl_schema_tests, snapshot) -> None:
    # 3-1. Schema has all three columns accounted for but in an incorrect order; dtypes correct
    # - use `complete=False` / `in_order=True`
    schema = Schema(
        columns=[
            ("b", "Int64"),
            ("a", "String"),
            ("c", "Float64"),
        ]
    )

    # Use `col_schema_match()` validation method to perform schema check
    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=False,  # non-default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_03-1.txt")


def test_get_schema_step_report_03_2(tbl_schema_tests, snapshot) -> None:
    # 3-2. Schema has all three columns accounted for but in an incorrect order; dtypes correct
    # - use `complete=True` / `in_order=False`
    schema = Schema(
        columns=[
            ("b", "Int64"),
            ("a", "String"),
            ("c", "Float64"),
        ]
    )

    # Use `col_schema_match()` validation method to perform schema check
    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=False,  # non-default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_03-2.txt")


def test_get_schema_step_report_03_3(tbl_schema_tests, snapshot) -> None:
    # 3-3. Schema has all three columns accounted for but in an incorrect order; dtypes correct
    # - use `complete=False` / `in_order=False`
    schema = Schema(
        columns=[
            ("b", "Int64"),
            ("a", "String"),
            ("c", "Float64"),
        ]
    )

    # Use `col_schema_match()` validation method to perform schema check
    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=False,  # non-default
            in_order=False,  # non-default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_03-3.txt")


def test_get_schema_step_report_04(tbl_schema_tests, snapshot) -> None:
    # 4. Schema has all three columns accounted for but in an incorrect order; option taken to match
    # any of two different dtypes for column "a", but all dtypes correct
    schema = Schema(
        columns=[
            ("b", "Int64"),
            ("a", ["Int64", "String"]),
            ("c", "Float64"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_04-0.txt")


def test_get_schema_step_report_05(tbl_schema_tests, snapshot) -> None:
    # 5. Schema has all three columns matching, correct order; no dtypes provided
    schema = Schema(
        columns=[
            ("a",),
            ("b",),
            ("c",),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_05-0.txt")


def test_get_schema_step_report_06(tbl_schema_tests, snapshot) -> None:
    # 6. Schema has all three columns matching, correct order; incorrect dtypes
    schema = Schema(
        columns=[
            ("a", ["invalid", "invalid"]),
            ("b", "invalid"),
            ("c", "invalid"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_06-0.txt")


def test_get_schema_step_report_07(tbl_schema_tests, snapshot) -> None:
    # 7. Schema has 2/3 columns matching, correct order; incorrect dtypes
    schema = Schema(
        columns=[
            ("a", ["invalid", "invalid"]),
            ("c", "invalid"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_07-0.txt")


def test_get_schema_step_report_08(tbl_schema_tests, snapshot) -> None:
    # 8. Schema has 2/3 columns matching, incorrect order; incorrect dtypes
    schema = Schema(
        columns=[
            ("c", "invalid"),
            ("a", ["invalid", "invalid"]),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_08-0.txt")


def test_get_schema_step_report_09(tbl_schema_tests, snapshot) -> None:
    # 9. Schema has single column match; incorrect dtype
    schema = Schema(
        columns=[
            ("c", "invalid"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_09-0.txt")


def test_get_schema_step_report_10(tbl_schema_tests, snapshot) -> None:
    # 10. Schema is empty
    schema = Schema(columns=[])

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_10-0.txt")


def test_get_schema_step_report_11(tbl_schema_tests, snapshot) -> None:
    # 11. Schema has complete match of columns plus an additional, unmatched column
    schema = Schema(
        columns=[("a", ["String", "Int64"]), ("b", "Int64"), ("c", "Float64"), ("d", "String")]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_11-0.txt")


def test_get_schema_step_report_12(tbl_schema_tests, snapshot) -> None:
    # 12. Schema has partial match of columns (in right order) plus an additional, unmatched column
    schema = Schema(columns=[("a", ["String", "Int64"]), ("c", "Float64"), ("d", "String")])

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_12-0.txt")


def test_get_schema_step_report_13(tbl_schema_tests, snapshot) -> None:
    # 13. Schema has no matches to any column names
    schema = Schema(
        columns=[
            ("x", "String"),
            ("y", "Int64"),
            ("z", "Float64"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_13-0.txt")


def test_get_schema_step_report_14(tbl_schema_tests, snapshot) -> None:
    # 14. Schema has all columns matching in case-insensitive manner, correct order; dtypes
    # all correct
    schema = Schema(
        columns=[
            ("A", "String"),
            ("B", "Int64"),
            ("C", "Float64"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_14-0.txt")


def test_get_schema_step_report_14_1(tbl_schema_tests, snapshot) -> None:
    # 14-1. Using `case_sensitive_colnames=False`
    schema = Schema(
        columns=[
            ("A", "String"),
            ("B", "Int64"),
            ("C", "Float64"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=False,  # non-default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_14-1.txt")


def test_get_schema_step_report_15(tbl_schema_tests, snapshot) -> None:
    # 15. Schema has all columns matching in case-insensitive manner, correct order; dtypes
    # all correct
    schema = Schema(
        columns=[
            ("B", "Int64"),
            ("A", "String"),
            ("C", "Float64"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_15-0.txt")


def test_get_schema_step_report_15_1(tbl_schema_tests, snapshot) -> None:
    # 15-1. Using `case_sensitive_colnames=False`
    schema = Schema(
        columns=[
            ("B", "Int64"),
            ("A", "String"),
            ("C", "Float64"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=False,  # non-default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_15-1.txt")


def test_get_schema_step_report_16(tbl_schema_tests, snapshot) -> None:
    # 16. Schema has 2/3 columns matching in case-insensitive manner, correct order; dtypes
    # all correct
    schema = Schema(
        columns=[
            ("A", "String"),
            ("C", "Float64"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_16-0.txt")


def test_get_schema_step_report_16_1(tbl_schema_tests, snapshot) -> None:
    # 16-1. Using `case_sensitive_colnames=False`
    schema = Schema(
        columns=[
            ("A", "String"),
            ("C", "Float64"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=False,  # non-default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_16-1.txt")


def test_get_schema_step_report_17(tbl_schema_tests, snapshot) -> None:
    # 17. Schema has 2/3 columns matching in case-insensitive manner, incorrect order; dtypes
    # all correct
    schema = Schema(
        columns=[
            ("C", "Float64"),
            ("A", "String"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_17-0.txt")


def test_get_schema_step_report_17_1(tbl_schema_tests, snapshot) -> None:
    # 17-1. Using `case_sensitive_colnames=False`
    schema = Schema(
        columns=[
            ("C", "Float64"),
            ("A", "String"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=False,  # non-default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_17-1.txt")


def test_get_schema_step_report_18(tbl_schema_tests, snapshot) -> None:
    # 18. Schema has one column matching in case-insensitive manner; dtype is correct
    schema = Schema(
        columns=[
            ("C", "Float64"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_18-0.txt")


def test_get_schema_step_report_18_1(tbl_schema_tests, snapshot) -> None:
    # 18-1. Using `case_sensitive_colnames=False`
    schema = Schema(
        columns=[
            ("C", "Float64"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=False,  # non-default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_18-1.txt")


def test_get_schema_step_report_19(tbl_schema_tests, snapshot) -> None:
    # 19. Schema has all three columns matching, correct order; dtypes don't match case of
    # actual dtypes
    schema = Schema(
        columns=[
            ("a", "string"),
            ("b", "int64"),
            ("c", "float64"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_19-0.txt")


def test_get_schema_step_report_19_1(tbl_schema_tests, snapshot) -> None:
    # 19-1. Using `case_sensitive_colnames=False`
    schema = Schema(
        columns=[
            ("a", "string"),
            ("b", "int64"),
            ("c", "float64"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=False,  # non-default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_19-1.txt")


def test_get_schema_step_report_20(tbl_schema_tests, snapshot) -> None:
    # 20. Schema has all three columns matching, correct order; dtypes are substrings of
    # actual dtypes
    schema = Schema(
        columns=[
            ("a", "Str"),
            ("b", "Int"),
            ("c", "Float"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_20-0.txt")


def test_get_schema_step_report_20_1(tbl_schema_tests, snapshot) -> None:
    # 20-1. Using `full_match_dtypes=False`
    schema = Schema(
        columns=[
            ("a", "Str"),
            ("b", "Int"),
            ("c", "Float"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=False,  # non-default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_20-1.txt")


def test_get_schema_step_report_21(tbl_schema_tests, snapshot) -> None:
    # 21. Schema has all three columns matching, correct order; dtypes are substrings of actual
    # dtypes where case doesn't match
    schema = Schema(
        columns=[
            ("a", "str"),
            ("b", "int"),
            ("c", "float"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_21-0.txt")


def test_get_schema_step_report_21_1(tbl_schema_tests, snapshot) -> None:
    # 21-1. Using `case_sensitive_dtypes=False`
    schema = Schema(
        columns=[
            ("a", "str"),
            ("b", "int"),
            ("c", "float"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=False,  # non-default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_21-1.txt")


def test_get_schema_step_report_21_2(tbl_schema_tests, snapshot) -> None:
    # 21-2. Using `full_match_dtypes=False`
    schema = Schema(
        columns=[
            ("a", "str"),
            ("b", "int"),
            ("c", "float"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=False,  # non-default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_21-2.txt")


def test_get_schema_step_report_21_3(tbl_schema_tests, snapshot) -> None:
    # 21-3. Using `case_sensitive_dtypes=False` and `full_match_dtypes=False`
    schema = Schema(
        columns=[
            ("a", "str"),
            ("b", "int"),
            ("c", "float"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=False,  # non-default
            full_match_dtypes=False,  # non-default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_21-3.txt")


def test_get_schema_step_report_22(tbl_schema_tests, snapshot) -> None:
    # 22. Schema has all 2/3 columns matching, missing one, correct order; dtypes don't match
    # case of actual dtypes
    schema = Schema(
        columns=[
            ("a", "string"),
            ("c", "float64"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_22-0.txt")


def test_get_schema_step_report_22_1(tbl_schema_tests, snapshot) -> None:
    # 22-1. Using `case_sensitive_dtypes=False`
    schema = Schema(
        columns=[
            ("a", "string"),
            ("c", "float64"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=False,  # non-default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_22-1.txt")


def test_get_schema_step_report_23(tbl_schema_tests, snapshot) -> None:
    # 23. Schema has all 2/3 columns matching, missing one, correct order; dtypes are substrings
    # of actual dtypes
    schema = Schema(
        columns=[
            ("a", "Str"),
            ("c", "Float"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_23-0.txt")


def test_get_schema_step_report_23_1(tbl_schema_tests, snapshot) -> None:
    # 23-1. Using `full_match_dtypes=False`
    schema = Schema(
        columns=[
            ("a", "Str"),
            ("c", "Float"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=False,  # non-default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_23-1.txt")


def test_get_schema_step_report_24(tbl_schema_tests, snapshot) -> None:
    # 24. Schema has all 2/3 columns matching, missing one, correct order; dtypes are substrings
    # of actual dtypes where case doesn't match
    schema = Schema(
        columns=[
            ("a", "str"),
            ("c", "float"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_24-0.txt")


def test_get_schema_step_report_24_1(tbl_schema_tests, snapshot) -> None:
    # 24-1. Using `case_sensitive_dtypes=False`
    schema = Schema(
        columns=[
            ("a", "str"),
            ("c", "float"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=False,  # non-default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_24-1.txt")


def test_get_schema_step_report_24_2(tbl_schema_tests, snapshot) -> None:
    # 24-2. Using `full_match_dtypes=False`
    schema = Schema(
        columns=[
            ("a", "str"),
            ("c", "float"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=False,  # non-default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_24-2.txt")


def test_get_schema_step_report_24_3(tbl_schema_tests, snapshot) -> None:
    # 24-3. Using `case_sensitive_dtypes=False` and `full_match_dtypes=False`
    schema = Schema(
        columns=[
            ("a", "str"),
            ("c", "float"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=False,  # non-default
            full_match_dtypes=False,  # non-default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_24-3.txt")


def test_get_schema_step_report_25(tbl_schema_tests, snapshot) -> None:
    # 25. Schema has all 2/3 columns matching, missing one, an unmatched column, correct
    # order for the matching set; dtypes are substrings of actual dtypes where case doesn't match
    schema = Schema(
        columns=[
            ("A", "str"),
            ("C", "float"),
            ("X", "int"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_25-0.txt")


def test_get_schema_step_report_25_1(tbl_schema_tests, snapshot) -> None:
    # 25-1. Using `case_sensitive_colnames=False`
    schema = Schema(
        columns=[
            ("A", "str"),
            ("C", "float"),
            ("X", "int"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=False,  # non-default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_25-1.txt")


def test_get_schema_step_report_25_2(tbl_schema_tests, snapshot) -> None:
    # 25-2. Using `case_sensitive_dtypes=False`
    schema = Schema(
        columns=[
            ("A", "str"),
            ("C", "float"),
            ("X", "int"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=False,  # non-default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_25-2.txt")


def test_get_schema_step_report_25_3(tbl_schema_tests, snapshot) -> None:
    # 25-3. Using `full_match_dtypes=False`
    schema = Schema(
        columns=[
            ("A", "str"),
            ("C", "float"),
            ("X", "int"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=True,  # default
            case_sensitive_dtypes=True,  # default
            full_match_dtypes=False,  # non-default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_25-3.txt")


def test_get_schema_step_report_25_4(tbl_schema_tests, snapshot) -> None:
    # 25-4. Using `case_sensitive_colnames=False` and `case_sensitive_dtypes=False`
    schema = Schema(
        columns=[
            ("A", "str"),
            ("C", "float"),
            ("X", "int"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=False,  # non-default
            case_sensitive_dtypes=False,  # non-default
            full_match_dtypes=True,  # default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_25-4.txt")


def test_get_schema_step_report_25_5(tbl_schema_tests, snapshot) -> None:
    # 25-5. Using `case_sensitive_colnames=False`, `case_sensitive_dtypes=False`, and
    # `full_match_dtypes=False`
    schema = Schema(
        columns=[
            ("A", "str"),
            ("C", "float"),
            ("X", "int"),
        ]
    )

    validation = (
        Validate(data=tbl_schema_tests)
        .col_schema_match(
            schema=schema,
            complete=True,  # default
            in_order=True,  # default
            case_sensitive_colnames=False,  # non-default
            case_sensitive_dtypes=False,  # non-default
            full_match_dtypes=False,  # non-default
        )
        .interrogate()
    )

    report_df = validation.get_step_report(i=-99)

    # Take snapshot of the report DataFrame
    snapshot.assert_match(str(report_df), "schema_step_report_25-5.txt")


@pytest.mark.parametrize(("tbl", "should_pass"), itertools.product(TBL_LIST, [True, False]))
def test_assert_passing(request, tbl: str, *, should_pass: bool) -> None:
    tbl = request.getfixturevalue(tbl)

    if should_pass:
        val = 0  # should always pass
        catcher = contextlib.nullcontext
    else:
        val = 100  # should always fail
        catcher = partial(pytest.raises, AssertionError, match="The following assertions failed")

    v = Validate(tbl).col_vals_gt(columns="x", value=val).interrogate()

    try:
        assert v.all_passed() == should_pass
    except AssertionError:
        pytest.mark.skip(reason="Unexpected result invalidating the test. Please review.")

    with catcher():
        v.assert_passing()  # should not raise since all passing


def test_assert_passing_example() -> None:
    tbl = pl.DataFrame(
        {
            "a": [1, 2, 9, 5],
            "b": [5, 6, 10, 3],
            "c": ["a", "b", "a", "a"],
        }
    )

    validation = (
        Validate(data=tbl)
        .col_vals_gt(columns="a", value=0)
        .col_vals_lt(columns="b", value=9)  # this step will not pass
        .col_vals_in_set(columns="c", set=["a", "b"])
        .interrogate()
    )
    with pytest.raises(AssertionError, match="Step 2: Expect that values in `b`"):
        validation.assert_passing()

    passing_validation = (
        Validate(data=tbl)
        .col_vals_gt(columns="a", value=0)
        # now, the invalid step passes
        .col_vals_in_set(columns="c", set=["a", "b"])
        .interrogate()
    )
    passing_validation.assert_passing()

    validation_no_interrogation = (
        Validate(data=tbl)
        .col_vals_gt(columns="a", value=0)
        .col_vals_lt(columns="b", value=9)  # this step will not pass
        .col_vals_in_set(columns="c", set=["a", "b"])
    )
    with pytest.raises(AssertionError, match="Step 2: Expect that values in `b`"):
        validation_no_interrogation.assert_passing()

    passing_validation_no_interrogation = (
        Validate(data=tbl)
        .col_vals_gt(columns="a", value=0)
        # now, the invalid step passes
        .col_vals_in_set(columns="c", set=["a", "b"])
    )

    passing_validation_no_interrogation.assert_passing()


def test_all_passed_ignores_inactive_steps() -> None:
    tbl = pl.DataFrame({"x": [1, 2, 3]})

    validation = (
        Validate(data=tbl)
        .col_vals_gt(columns="x", value=0)
        .col_vals_gt(columns="x", value=5, active=False)
        .col_vals_gt(columns="x", value=5, active=has_columns("not_there"))
        .interrogate()
    )

    assert validation.validation_info[1].n_failed is None
    assert validation.validation_info[2].active is False
    assert validation.all_passed()

    # An inactive step's `n_failed` is `None`, which used to raise a `TypeError` here
    validation.assert_passing()


def test_all_passed_inactive_steps_dont_hide_failures() -> None:
    tbl = pl.DataFrame({"x": [1, 2, 3]})

    validation = (
        Validate(data=tbl)
        .col_vals_gt(columns="x", value=5, active=False)
        .col_vals_gt(columns="x", value=2)
        .interrogate()
    )

    assert not validation.all_passed()

    with pytest.raises(AssertionError) as exc_info:
        validation.assert_passing()

    msg = str(exc_info.value)
    assert "Step 2: Expect that values in `x`" in msg
    assert "Step 1" not in msg


def test_all_passed_counts_eval_errors_as_not_passing() -> None:
    tbl = pl.DataFrame({"x": [1, 2, 3]})

    validation = (
        Validate(data=tbl)
        .col_vals_gt(columns="x", value=0)
        .col_vals_gt(columns="missing", value=0)
        .col_vals_gt(columns="x", value=0, pre=lambda df: df.filter(pl.col("x") > 9))
        .col_vals_expr(expr=pl.col("not_there") > 1)
        .interrogate()
    )

    # Steps that couldn't be evaluated are set to be inactive, but still count as not passing
    assert all(step.eval_error for step in validation.validation_info[1:])
    assert not validation.all_passed()

    with pytest.raises(AssertionError) as exc_info:
        validation.assert_passing()

    msg = str(exc_info.value)
    assert "Step 1" not in msg
    assert (
        "- Step 2: Expect that values in `missing` should be > `0`. (couldn't be evaluated)" in msg
    )
    assert "- Step 3: Expect that values in `x` should be > `0`. (couldn't be evaluated)" in msg
    # The step's note gives the reason when there is one
    assert "- Step 4:" in msg
    assert "(couldn't be evaluated: The expr= expression couldn't be evaluated" in msg


def test_all_passed_only_inactive_steps() -> None:
    tbl = pl.DataFrame({"x": [1, 2, 3]})

    validation = Validate(data=tbl).col_vals_gt(columns="x", value=5, active=False).interrogate()

    assert validation.all_passed()
    validation.assert_passing()


def test_final_actions_summary_all_passed_ignores_inactive_steps() -> None:
    tbl = pl.DataFrame({"x": [1, 2, 3]})
    summaries = []

    def capture():
        summaries.append(pb.get_validation_summary())

    (
        Validate(data=tbl, final_actions=pb.FinalActions(capture))
        .col_vals_gt(columns="x", value=0)
        .col_vals_gt(columns="x", value=5, active=False)
        .interrogate()
    )

    assert summaries[0]["all_passed"] is True
    assert summaries[0]["highest_severity"] == "all passed"


@pytest.mark.parametrize(
    "method",
    ["col_vals_gt", "col_vals_ge", "col_vals_lt", "col_vals_le", "col_vals_eq", "col_vals_ne"],
)
def test_comparison_rejects_ref_value(method: str) -> None:
    tbl = pl.DataFrame({"d": [1, 2, 3]})
    validation = Validate(data=tbl, reference=tbl)

    # The error is raised when the step is defined, not at interrogation
    with pytest.raises(TypeError, match=r"`value=` can't be a reference column \(`ref\('d'\)`\)"):
        getattr(validation, method)(columns="d", value=pb.ref("d"))

    assert validation.validation_info == []


@pytest.mark.parametrize("method", ["col_vals_between", "col_vals_outside"])
@pytest.mark.parametrize("param", ["left", "right"])
def test_comparison_rejects_ref_bounds(method: str, param: str) -> None:
    tbl = pl.DataFrame({"d": [1, 2, 3]})
    validation = Validate(data=tbl, reference=tbl)
    bounds = {"left": 0, "right": 10, param: pb.ref("d")}

    with pytest.raises(TypeError, match=rf"`{param}=` can't be a reference column"):
        getattr(validation, method)(columns="d", **bounds)

    assert validation.validation_info == []


def test_comparison_ref_error_points_to_alternatives() -> None:
    tbl = pl.DataFrame({"d": [1, 2, 3]})

    with pytest.raises(TypeError) as exc_info:
        Validate(data=tbl, reference=tbl).col_vals_ge(columns="d", value=pb.ref("d"))

    msg = str(exc_info.value)
    assert "col_sum_eq()" in msg
    assert "col()" in msg

    # The alternatives work: an aggregate method with `ref()`, and `col()` for the same table
    assert Validate(data=tbl, reference=tbl).col_sum_eq("d", pb.ref("d")).interrogate().all_passed()
    assert Validate(data=tbl).col_vals_ge(columns="d", value=pb.col("d")).interrogate().all_passed()


def test_assert_below_threshold_basic() -> None:
    # Create a very simple table with obvious pass/fail patterns
    tbl = pl.DataFrame({"values": [1, 2, 3, 4, 5]})

    # Test with all values passing
    validation = (
        Validate(data=tbl, thresholds=Thresholds(warning=0.1, error=0.2, critical=0.3))
        .col_vals_gt(columns="values", value=0)  # All pass
        .interrogate()
    )

    # These should all pass since 0% failure is below all thresholds
    validation.assert_below_threshold(level="warning")
    validation.assert_below_threshold(level="error")
    validation.assert_below_threshold(level="critical")


def test_assert_below_threshold_all_fail() -> None:
    # Create a very simple table where all values will fail validation
    tbl = pl.DataFrame({"values": [1, 2, 3, 4, 5]})

    # All 5 values fail this test
    validation = (
        Validate(data=tbl, thresholds=Thresholds(warning=0.1, error=0.2, critical=0.3))
        .col_vals_gt(columns="values", value=10)  # All fail
        .interrogate()
    )

    # All of these should raise AssertionError since 100% failure exceeds all thresholds
    with pytest.raises(AssertionError):
        validation.assert_below_threshold(level="warning")

    with pytest.raises(AssertionError):
        validation.assert_below_threshold(level="error")

    with pytest.raises(AssertionError):
        validation.assert_below_threshold(level="critical")


def test_assert_below_threshold_some_fail() -> None:
    tbl = pl.DataFrame({"values": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})

    # 70% failure rate (7/10)
    validation = (
        Validate(data=tbl, thresholds=Thresholds(warning=0.1, error=0.3, critical=0.8))
        .col_vals_gt(columns="values", value=7)  # 7/10 fail (70% failure)
        .interrogate()
    )

    # Should fail for warning (threshold 0.1)
    with pytest.raises(AssertionError):
        validation.assert_below_threshold(level="warning")

    # Should fail for error (threshold 0.3)
    with pytest.raises(AssertionError):
        validation.assert_below_threshold(level="error")

    # Should pass for critical (threshold 0.8)
    validation.assert_below_threshold(level="critical")


def test_assert_below_threshold_specific_i() -> None:
    tbl = pl.DataFrame(
        {
            "col1": [1, 2, 3, 4, 5],
            "col2": [10, 20, 30, 2, 1],  # These last two values will fail
        }
    )

    # Mixed results across steps
    validation = (
        Validate(data=tbl, thresholds=Thresholds(warning=0.1, error=0.3, critical=0.5))
        .col_vals_gt(columns="col1", value=0)  # All pass (0% failure)
        .col_vals_gt(columns="col2", value=5)  # 2/5 fail (40% failure)
        .interrogate()
    )

    # Check only the first step (which passes all thresholds)
    validation.assert_below_threshold(level="warning", i=1)

    # Check only the second step
    with pytest.raises(AssertionError):
        validation.assert_below_threshold(level="warning", i=2)  # Fails warning (threshold 0.1)

    validation.assert_below_threshold(level="critical", i=2)  # Passes critical (threshold 0.5)


def test_assert_below_threshold_custom_message() -> None:
    tbl = pl.DataFrame({"values": [1, 2, 3, 4, 5]})

    validation = (
        Validate(data=tbl, thresholds=Thresholds(warning=0.1, error=0.2, critical=0.3))
        .col_vals_gt(columns="values", value=10)  # All fail
        .interrogate()
    )

    # Should raise AssertionError with custom message
    with pytest.raises(AssertionError, match="Custom threshold error message"):
        validation.assert_below_threshold(level="warning", message="Custom threshold error message")


def test_assert_below_threshold_invalid_level() -> None:
    tbl = pl.DataFrame({"values": [1, 2, 3, 4, 5]})

    validation = Validate(data=tbl).col_vals_gt(columns="values", value=0).interrogate()

    # Should raise ValueError for invalid level
    with pytest.raises(ValueError, match="Invalid threshold level"):
        validation.assert_below_threshold(level="invalid_level")


def test_assert_below_threshold_auto_interrogate() -> None:
    tbl = pl.DataFrame({"values": [1, 2, 3, 4, 5]})

    # Create validation but don't interrogate yet
    validation = (
        Validate(data=tbl, thresholds=Thresholds(warning=0.1, error=0.2, critical=0.3)).col_vals_gt(
            columns="values", value=0
        )  # All pass
    )

    # Should auto-interrogate and pass
    validation.assert_below_threshold(level="warning")


def test_above_threshold_basic_cases() -> None:
    # Create a simple table where all values pass validation
    tbl = pl.DataFrame({"values": [1, 2, 3, 4, 5]})

    # All values pass validation
    validation = (
        Validate(data=tbl, thresholds=Thresholds(warning=0.1, error=0.2, critical=0.3))
        .col_vals_gt(columns="values", value=0)  # All pass
        .interrogate()
    )

    # Should return False for all threshold levels as there are no failures
    assert validation.above_threshold(level="warning") is False
    assert validation.above_threshold(level="error") is False
    assert validation.above_threshold(level="critical") is False

    # All values fail validation
    validation = (
        Validate(data=tbl, thresholds=Thresholds(warning=0.1, error=0.2, critical=0.3))
        .col_vals_gt(columns="values", value=10)  # All fail
        .interrogate()
    )

    # Should return True for all threshold levels as 100% failure exceeds all thresholds
    assert validation.above_threshold(level="warning") is True
    assert validation.above_threshold(level="error") is True
    assert validation.above_threshold(level="critical") is True


def test_above_threshold_mixed_results() -> None:
    tbl = pl.DataFrame({"values": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})

    # 70% failure rate (7/10)
    validation = (
        Validate(data=tbl, thresholds=Thresholds(warning=0.1, error=0.3, critical=0.8))
        .col_vals_gt(columns="values", value=3)  # 7/10 fail (70% failure)
        .interrogate()
    )

    # Should exceed warning threshold (0.1)
    assert validation.above_threshold(level="warning") is True

    # Should exceed error threshold (0.3)
    assert validation.above_threshold(level="error") is True

    # Should not exceed critical threshold (0.8)
    assert validation.above_threshold(level="critical") is False


def test_above_threshold_specific_step() -> None:
    tbl = pl.DataFrame(
        {
            "col1": [1, 2, 3, 4, 5],
            "col2": [10, 20, 30, 2, 1],  # These last two values will fail
        }
    )

    # Mixed results across steps
    validation = (
        Validate(data=tbl, thresholds=Thresholds(warning=0.1, error=0.3, critical=0.5))
        .col_vals_gt(columns="col1", value=0)  # All pass (0% failure)
        .col_vals_gt(columns="col2", value=5)  # 2/5 fail (40% failure)
        .interrogate()
    )

    # First step has no failures, so shouldn't exceed any threshold
    assert validation.above_threshold(level="warning", i=1) is False

    # Second step has 40% failures
    assert (
        validation.above_threshold(level="warning", i=2) is True
    )  # Exceeds warning (threshold 0.1)
    assert validation.above_threshold(level="error", i=2) is True  # Exceeds error (threshold 0.3)
    assert (
        validation.above_threshold(level="critical", i=2) is False
    )  # Doesn't exceed critical (threshold 0.5)


def test_above_threshold_multiple_steps() -> None:
    tbl = pl.DataFrame(
        {
            "col1": [1, 2, 3, 4, 5],  # All pass col > 0
            "col2": [10, 20, 30, 2, 1],  # 2/5 fail col > 5 (40% failure)
            "col3": [1, 1, 1, 1, 9],  # 4/5 fail col > 5 (80% failure)
        }
    )

    # Multiple validation steps with different failure rates
    validation = (
        Validate(data=tbl, thresholds=Thresholds(warning=0.1, error=0.3, critical=0.7))
        .col_vals_gt(columns="col1", value=0)  # Step 1: All pass (0% failure)
        .col_vals_gt(columns="col2", value=5)  # Step 2: 2/5 fail (40% failure)
        .col_vals_gt(columns="col3", value=5)  # Step 3: 4/5 fail (80% failure)
        .interrogate()
    )

    # Check steps 1 and 2: only step 2 exceeds warning/error but not critical
    assert validation.above_threshold(level="warning", i=[1, 2]) is True
    assert validation.above_threshold(level="error", i=[1, 2]) is True
    assert validation.above_threshold(level="critical", i=[1, 2]) is False

    # Check steps 1 and 3: step 3 exceeds all thresholds
    assert validation.above_threshold(level="warning", i=[1, 3]) is True
    assert validation.above_threshold(level="error", i=[1, 3]) is True
    assert validation.above_threshold(level="critical", i=[1, 3]) is True

    # Check all steps: should have exceedances at all levels
    assert validation.above_threshold(level="warning") is True
    assert validation.above_threshold(level="error") is True
    assert validation.above_threshold(level="critical") is True


def test_above_threshold_invalid_level() -> None:
    tbl = pl.DataFrame({"values": [1, 2, 3, 4, 5]})

    validation = Validate(data=tbl).col_vals_gt(columns="values", value=0).interrogate()

    # Should raise ValueError for invalid level
    with pytest.raises(ValueError, match="Invalid threshold level"):
        validation.above_threshold(level="invalid_level")

    # Also test with capitalized input, which should be normalized
    assert validation.above_threshold(level="WARNING") is False


def test_above_threshold_no_interrogation() -> None:
    tbl = pl.DataFrame({"values": [1, 2, 3, 4, 5]})

    # Create validation but DON'T run interrogate()
    validation = Validate(
        data=tbl, thresholds=Thresholds(warning=0.1, error=0.2, critical=0.3)
    ).col_vals_gt(columns="values", value=0)

    # Should return False for all levels when validation hasn't been run
    assert validation.above_threshold(level="warning") is False
    assert validation.above_threshold(level="error") is False
    assert validation.above_threshold(level="critical") is False


def test_prep_column_text() -> None:
    assert _prep_column_text(column="column") == "`column`"
    assert _prep_column_text(column=["column_a", "column_b"]) == "`column_a`"
    with pytest.raises(AssertionError):
        _prep_column_text(column=3)


def test_validate_csv_string_path_input() -> None:
    csv_path = "data_raw/small_table.csv"
    validator = Validate(data=csv_path)

    # Verify data was loaded correctly
    assert hasattr(validator.data, "shape")
    assert validator.data.shape[0] > 0  # Has rows
    assert validator.data.shape[1] > 0  # Has columns

    # Verify it's a DataFrame-like object
    assert hasattr(validator.data, "columns")

    # Test that validation methods still work
    result = validator.col_exists(["date", "a"])
    assert isinstance(result, Validate)


def test_validate_csv_path_object_input() -> None:
    csv_path = Path("data_raw/small_table.csv")
    validator = Validate(data=csv_path)

    # Verify data was loaded correctly
    assert hasattr(validator.data, "shape")
    assert validator.data.shape[0] > 0
    assert validator.data.shape[1] > 0


def test_validate_non_csv_string_rejected() -> None:
    with pytest.raises(ValueError, match="`data=` is the string 'not_a_csv_file'"):
        Validate(data="not_a_csv_file")


def test_validate_non_csv_path_rejected() -> None:
    test_path = Path("data_raw/small_table.txt")  # Different extension

    with pytest.raises(ValueError, match="isn't a table Pointblank can read"):
        Validate(data=test_path)


def test_validate_non_existent_csv_file_error() -> None:
    with pytest.raises(FileNotFoundError, match="CSV file not found"):
        Validate(data="nonexistent_file.csv")


def test_validate_dataframe_passthrough() -> None:
    # Try to import and create a DataFrame
    try:
        import polars as pl

        df = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    except ImportError:
        try:
            import pandas as pd

            df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        except ImportError:
            pytest.skip("No DataFrame library available")

    validator = Validate(data=df)

    # Should be the same object (identity check)
    assert validator.data is df


def test_validate_csv_integration_with_validations() -> None:
    csv_path = "data_raw/small_table.csv"
    validator = Validate(data=csv_path)

    # Chain multiple validation methods
    result = validator.col_exists(["date", "a"]).col_vals_not_null(["a"])

    # Should return the same Validate object
    assert result is validator

    # Should have validation steps added
    assert len(validator.validation_info) > 0


def test_validate_csv_different_files() -> None:
    csv_files = [
        "data_raw/small_table.csv",
        "data_raw/game_revenue.csv",
    ]

    for csv_file in csv_files:
        try:
            validator = Validate(data=csv_file)
            assert hasattr(validator.data, "shape")
            assert validator.data.shape[0] > 0
            assert validator.data.shape[1] > 0
        except FileNotFoundError:
            # Skip if file doesn't exist
            continue


def test_validate_csv_case_insensitive_extension() -> None:
    # Test the internal logic by using a CSV file we know exists
    csv_path = "data_raw/small_table.csv"
    validator = Validate(data=csv_path)
    assert hasattr(validator.data, "shape")

    # The case insensitivity is handled by Path.suffix.lower() == '.csv'


def test_validate_csv_library_preference() -> None:
    csv_path = "data_raw/small_table.csv"
    validator = Validate(data=csv_path)

    # Check which library was used based on the data type
    data_type = type(validator.data).__name__

    # If Polars is available, it should be used
    try:
        import polars as pl

        assert "polars" in data_type.lower() or "dataframe" in data_type.lower()
    except ImportError:
        # If only Pandas is available
        try:
            import pandas as pd

            assert "pandas" in data_type.lower() or "dataframe" in data_type.lower()
        except ImportError:
            pytest.fail("No DataFrame library available for CSV reading")


def test_validate_csv_with_interrogation() -> None:
    csv_path = "data_raw/small_table.csv"
    validator = Validate(data=csv_path)

    # Add validation steps and interrogate
    result = validator.col_exists(["date", "a"]).col_vals_not_null(["a"]).interrogate()

    # Should have completed interrogation
    assert len(result.validation_info) > 0

    # Check that we can get reports
    report = result.get_tabular_report()
    assert report is not None


def test_validate_parquet_single_file() -> None:
    parquet_path = TEST_DATA_DIR / "taxi_sample.parquet"
    validator = Validate(data=str(parquet_path))

    # Verify data was loaded correctly
    assert hasattr(validator.data, "shape")
    assert validator.data.shape[0] == 1000  # Expected sample size
    assert validator.data.shape[1] == 18  # NYC taxi data columns

    # Verify it's a DataFrame-like object
    assert hasattr(validator.data, "columns")

    # Test that validation methods still work
    result = validator.col_exists(["vendor_name", "Trip_Distance"])
    assert isinstance(result, Validate)


def test_validate_parquet_glob_pattern() -> None:
    pattern = str(TEST_DATA_DIR / "taxi_part_*.parquet")
    validator = Validate(data=pattern)

    # Should have 333 + 333 + 334 = 1000 rows (all three parts combined)
    assert validator.data.shape[0] == 1000
    assert validator.data.shape[1] == 18


def test_validate_parquet_bracket_pattern() -> None:
    pattern = str(TEST_DATA_DIR / "taxi_part_0[1-2].parquet")
    validator = Validate(data=pattern)

    # Should have 333 + 333 = 666 rows (first two parts only)
    assert validator.data.shape[0] == 666
    assert validator.data.shape[1] == 18


def test_validate_parquet_directory() -> None:
    parquet_dir = TEST_DATA_DIR / "parquet_data"
    validator = Validate(data=str(parquet_dir))

    # Check that we have a reasonable quantity of data and that it's
    # greater than individual file sizes
    assert validator.data.shape[0] > 600  # Should have multiple files worth of data
    assert validator.data.shape[1] > 0  # Should have columns


def test_validate_parquet_list_of_files() -> None:
    file_list = [
        str(TEST_DATA_DIR / "taxi_part_01.parquet"),
        str(TEST_DATA_DIR / "taxi_part_02.parquet"),
    ]
    validator = Validate(data=file_list)

    # Should have 333 + 333 = 666 rows
    assert validator.data.shape[0] == 666
    assert validator.data.shape[1] == 18


def test_validate_parquet_with_interrogation() -> None:
    parquet_path = TEST_DATA_DIR / "taxi_sample.parquet"
    validator = Validate(data=str(parquet_path))

    # Add validation steps and interrogate
    result = (
        validator.col_exists(["vendor_name", "Trip_Distance"])
        .col_vals_not_null(["vendor_name"])
        .interrogate()
    )

    # Should have completed interrogation
    assert (
        len(result.validation_info) == 3
    )  # col_exists + col_vals_not_null (2 steps total, but col_exists creates 2)


def test_validate_non_parquet_passthrough() -> None:
    test_data = {"a": [1, 2, 3], "b": [4, 5, 6]}
    validator = Validate(data=test_data)

    # Should be the original dict
    assert validator.data is test_data
    assert isinstance(validator.data, dict)


def test_validate_parquet_file_not_found() -> None:
    with pytest.raises(FileNotFoundError):
        Validate(data=str(TEST_DATA_DIR / "nonexistent.parquet"))


def test_validate_parquet_pattern_not_found() -> None:
    with pytest.raises(FileNotFoundError):
        Validate(data=str(TEST_DATA_DIR / "nonexistent_*.parquet"))


def test_validate_parquet_directory_not_found() -> None:
    # Create a temporary empty directory for this test
    with tempfile.TemporaryDirectory() as temp_dir:
        empty_dir = Path(temp_dir) / "empty_subdir"
        empty_dir.mkdir()

        with pytest.raises(FileNotFoundError):
            Validate(data=str(empty_dir))


def test_validate_parquet_mixed_list() -> None:
    mixed_list = [
        str(TEST_DATA_DIR / "taxi_part_01.parquet"),
        "some_regular_file.txt",  # Not a parquet file
    ]
    validator = Validate(data=mixed_list)

    # Should return the original list unchanged
    assert validator.data == mixed_list


def test_validate_parquet_list_file_not_found() -> None:
    """Test for a `FileNotFoundError` when a Parquet file provided in a list doesn't exist."""
    parquet_list = [
        str(TEST_DATA_DIR / "taxi_part_01.parquet"),  # This file exists
        str(TEST_DATA_DIR / "nonexistent.parquet"),  # This file doesn't exist
    ]

    with pytest.raises(FileNotFoundError, match="Parquet file not found"):
        Validate(data=parquet_list)


def test_validate_parquet_partitioned_small_table() -> None:
    partitioned_path = TEST_DATA_DIR / "partitioned_small_table"
    validator = Validate(data=str(partitioned_path))

    # Should have 13 rows from all partitions and 8 columns including the partition column
    assert validator.data.shape[0] == 13
    assert validator.data.shape[1] == 8  # All original columns including f

    # Should have the f column with partition values
    assert "f" in validator.data.columns

    # Check that we have the expected f values
    if hasattr(validator.data, "group_by"):  # Polars
        f_values = set(validator.data["f"].unique().to_list())
    else:  # Pandas
        f_values = set(validator.data["f"].unique())

    expected_f_values = {"high", "low", "mid"}
    assert f_values == expected_f_values

    # Test validation functionality works
    result = validator.col_exists(["a", "b", "f"]).interrogate()
    assert len(result.validation_info) == 3  # `col_exists()` creates one step per column


def test_validate_parquet_permanent_partitioned_sales() -> None:
    partitioned_path = TEST_DATA_DIR / "partitioned_sales"
    validator = Validate(data=str(partitioned_path))

    # Should have data from all partitions (100 rows total)
    assert validator.data.shape[0] == 100
    assert validator.data.shape[1] == 9  # All original columns including status

    # Should have the status column with partition values
    assert "status" in validator.data.columns

    # Check that we have the expected status values
    if hasattr(validator.data, "group_by"):  # Polars
        status_counts = validator.data.group_by("status").len().sort("len", descending=True)
        status_values = set(status_counts["status"].to_list())
    else:  # Pandas
        status_values = set(validator.data["status"].unique())

    expected_statuses = {"pending", "shipped", "delivered", "returned", "cancelled"}
    assert status_values == expected_statuses

    # Test validation functionality works
    result = validator.col_exists(["product_id", "status", "revenue"]).interrogate()
    assert len(result.validation_info) == 3  # `col_exists()` creates one step per column


def test_pandas_only_environment_scenario() -> None:
    # Mock polars as unavailable by making _is_lib_present return False for polars
    with patch("pointblank.validate._is_lib_present") as mock_is_lib:

        def side_effect(lib_name):
            return lib_name == "pandas"  # Only pandas is available

        mock_is_lib.side_effect = side_effect

        import pandas as pd
        import pointblank as pb

        # Create test data using Pandas with large numbers to trigger formatting
        data = pd.DataFrame(
            {
                "transaction_amounts": [1000, 15000, 25000, 30000, 45000, 50000, 75000],
                "customer_scores": [85.5, 92.3, 78.1, 88.7, 95.2, 82.4, 90.1],
                "status": [
                    "active",
                    "pending",
                    "active",
                    "completed",
                    "active",
                    "pending",
                    "completed",
                ],
            }
        )

        # Create validation with large threshold values that will trigger formatting
        thresholds = pb.Thresholds(warning=5000, error=10000, critical=15000)

        validation = (
            pb.Validate(data=data, tbl_name="pandas_only_scenario", thresholds=thresholds)
            .col_vals_gt(columns="transaction_amounts", value=500)  # Large numbers
            .col_vals_between(columns="customer_scores", left=70.0, right=100.0)
            .col_vals_in_set(columns="status", set=["active", "pending", "completed"])
            .interrogate()
        )

        # Generate tabular report that should use Pandas-based GT formatting
        report = validation.get_tabular_report()
        assert report is not None
        assert hasattr(report, "_body")

        # Verify formatting worked by checking report content using proper HTML rendering
        report_html = report.as_raw_html()
        assert len(report_html) > 1000  # Should have substantial content
        assert "transaction_amounts" in report_html


def test_validate_parquet_partitioned_pandas_only() -> None:
    """Test partitioned parquet reading when Polars is unavailable and falls back to Pandas."""
    # This tests the situation where Polars is not available and the code falls back to using
    # Pandas for partitioned dataset reading

    import tempfile
    import os

    # Create a temporary directory that looks like a partitioned dataset that Pandas can read
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create some test data
        import pandas as pd

        df = pd.DataFrame(
            {"a": [1, 2, 3, 4], "b": ["x", "y", "z", "w"], "partition_col": ["A", "A", "B", "B"]}
        )

        # Save as Parquet files in a way that Pandas can read as a "partitioned" dataset
        # We'll save the whole thing as a single file that pandas can read from the directory
        parquet_file_path = os.path.join(temp_dir, "data.parquet")
        df.to_parquet(parquet_file_path)

        with patch("pointblank.validate._is_lib_present") as mock_is_lib:

            def side_effect(lib_name):
                return lib_name == "pandas"  # Only Pandas is available, not Polars

            mock_is_lib.side_effect = side_effect

            # Mock Pandas to successfully read from the directory
            with patch("pandas.read_parquet") as mock_pd_read:
                mock_pd_read.return_value = df

                # This should trigger the Pandas data-processing path
                validator = Validate(data=temp_dir)

                # Verify the Pandas `read_parquet()` was called
                mock_pd_read.assert_called_once_with(temp_dir)

                # Check that the data was read in correctly
                assert validator.data.shape[0] == 4
                assert validator.data.shape[1] == 3
                assert "a" in validator.data.columns
                assert "b" in validator.data.columns
                assert "partition_col" in validator.data.columns


def test_polars_only_environment_scenario() -> None:
    # Mock pandas as unavailable by making `_is_lib_present()` return False for pandas
    with patch("pointblank.validate._is_lib_present") as mock_is_lib:

        def side_effect(lib_name):
            return lib_name == "polars"  # Only polars is available

        mock_is_lib.side_effect = side_effect

        import polars as pl
        import pointblank as pb

        # Create test data using Polars with large numbers to trigger formatting
        data = pl.DataFrame(
            {
                "transaction_amounts": [1000, 15000, 25000, 30000, 45000, 50000, 75000],
                "customer_scores": [85.5, 92.3, 78.1, 88.7, 95.2, 82.4, 90.1],
                "status": [
                    "active",
                    "pending",
                    "active",
                    "completed",
                    "active",
                    "pending",
                    "completed",
                ],
            }
        )

        # Create validation with large threshold values that will trigger formatting
        thresholds = pb.Thresholds(warning=5000, error=10000, critical=15000)

        validation = (
            pb.Validate(data=data, tbl_name="polars_only_scenario", thresholds=thresholds)
            .col_vals_gt(columns="transaction_amounts", value=500)  # Large numbers
            .col_vals_between(columns="customer_scores", left=70.0, right=100.0)
            .col_vals_in_set(columns="status", set=["active", "pending", "completed"])
            .interrogate()
        )

        # Generate tabular report that should use Polars-based GT formatting
        report = validation.get_tabular_report()
        assert report is not None
        assert hasattr(report, "_body")

        # Verify formatting worked by checking report content using proper HTML rendering
        report_html = report.as_raw_html()
        assert len(report_html) > 1000  # Should have substantial content
        assert "transaction_amounts" in report_html


def test_both_libraries_environment_scenario() -> None:
    # Test data for both DataFrame types
    test_values = {
        "revenue": [10000, 25000, 30000, 45000, 60000, 75000, 90000],
        "profit_margin": [0.15, 0.22, 0.18, 0.25, 0.20, 0.28, 0.32],
        "region": ["North", "South", "East", "West", "North", "South", "East"],
    }

    # Create test data using both Polars and Pandas
    polars_data = pl.DataFrame(test_values)
    pandas_data = pd.DataFrame(test_values)

    # Large threshold values that will trigger formatting
    thresholds = Thresholds(warning=8000, error=12000, critical=20000)

    # Test with Polars DataFrame (should use Polars-based formatting)
    polars_validation = (
        Validate(data=polars_data, tbl_name="polars_mixed_env", thresholds=thresholds)
        .col_vals_gt(columns="revenue", value=5000)
        .col_vals_between(columns="profit_margin", left=0.1, right=0.4)
        .col_vals_in_set(columns="region", set=["North", "South", "East", "West"])
        .interrogate()
    )

    polars_report = polars_validation.get_tabular_report()
    assert polars_report is not None
    assert hasattr(polars_report, "_body")

    # Test with Pandas DataFrame (should use Pandas-based formatting)
    pandas_validation = (
        Validate(data=pandas_data, tbl_name="pandas_mixed_env", thresholds=thresholds)
        .col_vals_gt(columns="revenue", value=5000)
        .col_vals_between(columns="profit_margin", left=0.1, right=0.4)
        .col_vals_in_set(columns="region", set=["North", "South", "East", "West"])
        .interrogate()
    )

    pandas_report = pandas_validation.get_tabular_report()
    assert pandas_report is not None
    assert hasattr(pandas_report, "_body")

    # Both reports should be generated successfully
    polars_html = polars_report.as_raw_html()
    pandas_html = pandas_report.as_raw_html()

    assert len(polars_html) > 1000  # Should have substantial content
    assert len(pandas_html) > 1000  # Should have substantial content
    assert "revenue" in polars_html
    assert "revenue" in pandas_html


def test_dataframe_library_formatting_consistency_across_scenarios() -> None:
    # Test values that would commonly trigger formatting
    test_numbers = [1000, 12345, 999999, 1000000]
    test_floats = [1234.56, 99999.99, 0.000123]
    test_integers = [1500, 25000, 100000]

    # Test number formatting consistency
    for value in test_numbers:
        polars_result = _format_single_number_with_gt(
            value, n_sigfig=3, compact=True, locale="en", df_lib=pl
        )
        pandas_result = _format_single_number_with_gt(
            value, n_sigfig=3, compact=True, locale="en", df_lib=pd
        )

        assert polars_result == pandas_result

    # Test float formatting consistency
    for value in test_floats:
        polars_result = _format_single_float_with_gt(value, decimals=2, locale="en", df_lib=pl)
        pandas_result = _format_single_float_with_gt(value, decimals=2, locale="en", df_lib=pd)

        assert polars_result == pandas_result

    # Test integer formatting consistency
    for value in test_integers:
        polars_result = _format_single_integer_with_gt(value, locale="en", df_lib=pl)
        pandas_result = _format_single_integer_with_gt(value, locale="en", df_lib=pd)

        assert polars_result == pandas_result


def test_scenario_integration_with_large_datasets() -> None:
    # Create large dataset that will trigger number formatting in various functions
    large_size = 2000  # Reduced size for faster testing

    # Polars version
    polars_large_data = pl.DataFrame(
        {
            "transaction_id": range(1, large_size + 1),
            "amount": [i * 1000 for i in range(1, large_size + 1)],  # Large monetary values
            "customer_tier": ["premium" if i % 3 == 0 else "standard" for i in range(large_size)],
            "processing_fee": [round(i * 0.025, 2) for i in range(1, large_size + 1)],
        }
    )

    # Pandas version
    pandas_large_data = pd.DataFrame(
        {
            "transaction_id": range(1, large_size + 1),
            "amount": [i * 1000 for i in range(1, large_size + 1)],  # Large monetary values
            "customer_tier": ["premium" if i % 3 == 0 else "standard" for i in range(large_size)],
            "processing_fee": [round(i * 0.025, 2) for i in range(1, large_size + 1)],
        }
    )

    # High threshold values that will trigger threshold formatting
    thresholds = Thresholds(warning=1000, error=2500, critical=4000)

    datasets = [
        ("Polars Large Dataset", polars_large_data),
        ("Pandas Large Dataset", pandas_large_data),
    ]

    for dataset_name, data in datasets:
        # Complex validation with multiple steps
        validation = (
            Validate(data=data, tbl_name=f"large_{dataset_name.lower()}", thresholds=thresholds)
            .col_vals_gt(columns="amount", value=500)  # Large numbers formatting
            .col_vals_between(columns="processing_fee", left=0.0, right=200.0)  # Float formatting
            .col_vals_in_set(columns="customer_tier", set=["premium", "standard"])
            .col_vals_not_null(columns="transaction_id")  # Integer formatting
            .interrogate()
        )

        # Generate report that should handle large numbers correctly
        report = validation.get_tabular_report()
        assert report is not None
        assert hasattr(report, "_body")

        # Verify report quality
        report_html = str(report)
        assert len(report_html) > 2000  # Should have substantial formatted content

        # Check that validation worked correctly
        assert len(validation.validation_info) == 4  # Four validation steps
        assert all(step.all_passed for step in validation.validation_info)  # All should pass


def test_scenario_edge_cases_and_error_handling() -> None:
    # Test with some edge case values
    edge_cases = [
        0,  # Zero
        1,  # Small positive
        -1000,  # Negative number
        999999999,  # Very large number
    ]

    # Test that edge cases work with both libraries
    for value in edge_cases:
        try:
            polars_result = _format_single_number_with_gt(value, n_sigfig=3, df_lib=pl)
            pandas_result = _format_single_number_with_gt(value, n_sigfig=3, df_lib=pd)

            # Both should return strings and be identical
            assert isinstance(polars_result, str)
            assert isinstance(pandas_result, str)
            assert polars_result == pandas_result

        except Exception as e:
            pytest.fail(f"Edge case {value} failed: {e}")

    # Test with None df_lib (backward compatibility)
    try:
        none_result = _format_single_number_with_gt(12345, n_sigfig=3, df_lib=None)
        assert isinstance(none_result, str)
    except Exception as e:
        pytest.fail(f"df_lib=None case failed: {e}")

    # Test empty datasets don't cause formatting issues
    empty_polars = pl.DataFrame({"values": pl.Series([], dtype=pl.Int64)})
    empty_pandas = pd.DataFrame({"values": pd.Series([], dtype="int64")})

    for name, empty_data in [("Polars", empty_polars), ("Pandas", empty_pandas)]:
        validation = Validate(data=empty_data, tbl_name=f"empty_{name.lower()}")
        # Should be able to create validation object even with empty data
        assert validation is not None

        # Adding validation steps to empty data should work
        validation = validation.col_vals_gt(columns="values", value=0)
        assert len(validation.validation_info) == 1


def test_set_tbl_basic_functionality() -> None:
    """Test basic `set_tbl()` functionality with different table types."""

    # Create test tables
    table1_pl = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    table2_pl = pl.DataFrame({"a": [7, 8, 9], "b": [10, 11, 12]})
    table1_pd = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    table2_pd = pd.DataFrame({"a": [7, 8, 9], "b": [10, 11, 12]})

    # Test with Polars
    validation1 = Validate(data=table1_pl, tbl_name="Table 1").col_vals_gt(columns="a", value=0)
    validation2 = validation1.set_tbl(tbl=table2_pl, tbl_name="Table 2", label="New label")

    # Verify original is unchanged
    assert validation1.tbl_name == "Table 1"
    assert validation1.label is None
    assert validation1 is not validation2

    # Verify new validation has updated properties
    assert validation2.tbl_name == "Table 2"
    assert validation2.label == "New label"
    assert len(validation1.validation_info) == len(validation2.validation_info)

    # Test with Pandas
    validation1_pd = Validate(data=table1_pd, tbl_name="PD Table 1").col_vals_gt(
        columns="a", value=0
    )
    validation2_pd = validation1_pd.set_tbl(tbl=table2_pd, tbl_name="PD Table 2")

    assert validation1_pd.tbl_name == "PD Table 1"
    assert validation2_pd.tbl_name == "PD Table 2"


def test_set_tbl_preserves_validation_steps() -> None:
    """Test that `set_tbl()` preserves all validation step configurations."""

    table1 = pl.DataFrame(
        {"x": [1, 2, 3, 4, 5], "y": [10, 20, 30, 40, 50], "z": ["a", "b", "c", "d", "e"]}
    )
    table2 = pl.DataFrame(
        {"x": [6, 7, 8, 9, 10], "y": [60, 70, 80, 90, 100], "z": ["f", "g", "h", "i", "j"]}
    )

    # Create validation with multiple steps and various configurations
    original = (
        Validate(data=table1, thresholds=Thresholds(warning=0.1))
        .col_vals_gt(columns="x", value=0, na_pass=True, brief="Check x > 0")
        .col_vals_between(columns="y", left=5, right=200, brief="Check y range")
        .col_exists(columns=["x", "y", "z"])
        .col_vals_in_set(columns="z", set=["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"])
    )

    # Apply set_tbl
    new_validation = original.set_tbl(table2)

    # Verify same number of validation steps
    assert len(original.validation_info) == len(new_validation.validation_info)

    # Verify step configurations are preserved in detail
    for orig_step, new_step in zip(original.validation_info, new_validation.validation_info):
        assert orig_step.assertion_type == new_step.assertion_type
        assert orig_step.column == new_step.column
        assert orig_step.values == new_step.values
        assert orig_step.brief == new_step.brief
        assert orig_step.na_pass == new_step.na_pass
        assert orig_step.thresholds == new_step.thresholds

    # Verify global thresholds are preserved
    assert original.thresholds.warning == new_validation.thresholds.warning

    # Interrogate and verify results
    result = new_validation.interrogate()
    assert all(step.all_passed for step in result.validation_info)


def test_set_tbl_before_and_after_interrogation() -> None:
    """Test `set_tbl()` behavior before and after interrogation."""

    table1 = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    table2 = pl.DataFrame({"a": [7, 8, 9], "b": [10, 11, 12]})

    # Test set_tbl BEFORE interrogation
    validation_before = (
        Validate(data=table1).col_vals_gt(columns="a", value=0).col_exists(columns=["a", "b"])
    )

    # Should have validation_info but no interrogation results
    assert len(validation_before.validation_info) == 3  # 1 + 2 (col_exists creates multiple steps)
    assert validation_before.time_start is None
    assert validation_before.time_end is None

    # Apply set_tbl before interrogation
    validation_before_new = validation_before.set_tbl(table2, tbl_name="Before Interrogation")
    assert len(validation_before_new.validation_info) == 3
    assert validation_before_new.time_start is None
    assert validation_before_new.time_end is None

    # Interrogate the new validation
    result_before = validation_before_new.interrogate()
    assert result_before.time_start is not None
    assert result_before.time_end is not None
    assert all(step.all_passed for step in result_before.validation_info)

    # Test set_tbl AFTER interrogation
    validation_after = (
        Validate(data=table1)
        .col_vals_gt(columns="a", value=0)
        .col_exists(columns=["a", "b"])
        .interrogate()
    )

    # Should have interrogation results
    assert validation_after.time_start is not None
    assert validation_after.time_end is not None

    # Apply set_tbl after interrogation
    validation_after_new = validation_after.set_tbl(table2, tbl_name="After Interrogation")

    # Should reset interrogation state but preserve validation steps
    assert len(validation_after_new.validation_info) == 3
    assert validation_after_new.time_start is None  # Reset
    assert validation_after_new.time_end is None  # Reset

    # Re-interrogate
    result_after = validation_after_new.interrogate()
    assert result_after.time_start is not None
    assert result_after.time_end is not None


def test_set_tbl_deep_copy_behavior() -> None:
    """Test that `set_tbl()` creates proper deep copies."""

    table1 = pl.DataFrame({"a": [1, 2, 3]})
    table2 = pl.DataFrame({"a": [4, 5, 6]})

    original = Validate(data=table1, tbl_name="Original", label="Original Label")
    copied = original.set_tbl(table2, tbl_name="Copied")

    # Verify they are different objects
    assert original is not copied
    assert original.data is not copied.data
    assert original.tbl_name != copied.tbl_name

    # Verify modifying one doesn't affect the other
    original.tbl_name = "Modified Original"
    assert copied.tbl_name == "Copied"

    # Test with complex validation plans
    complex_original = Validate(data=table1, thresholds=Thresholds(warning=0.1)).col_vals_gt(
        columns="a", value=0
    )
    complex_copied = complex_original.set_tbl(table2)

    # Modify original validation info (should not affect copy)
    complex_original.validation_info[0].brief = "Modified brief"
    assert complex_copied.validation_info[0].brief != "Modified brief"


def test_set_tbl_optional_parameters() -> None:
    """Test `set_tbl()` with various combinations of optional parameters."""

    table1 = pl.DataFrame({"a": [1, 2, 3]})
    table2 = pl.DataFrame({"a": [4, 5, 6]})

    original = Validate(data=table1, tbl_name="Original", label="Original Label")

    # Test with only table (should preserve existing tbl_name and label)
    copy1 = original.set_tbl(table2)
    assert copy1.tbl_name == "Original"
    assert copy1.label == "Original Label"

    # Test with table and tbl_name only
    copy2 = original.set_tbl(table2, tbl_name="New Name")
    assert copy2.tbl_name == "New Name"
    assert copy2.label == "Original Label"

    # Test with table and label only
    copy3 = original.set_tbl(table2, label="New Label")
    assert copy3.tbl_name == "Original"
    assert copy3.label == "New Label"

    # Test with all parameters
    copy4 = original.set_tbl(table2, tbl_name="New Name", label="New Label")
    assert copy4.tbl_name == "New Name"
    assert copy4.label == "New Label"

    # Test with None values (should use defaults/existing values)
    copy5 = original.set_tbl(table2, tbl_name=None, label=None)
    assert copy5.tbl_name == "Original"
    assert copy5.label == "Original Label"


def test_set_tbl_with_complex_validations() -> None:
    """Test `set_tbl()` with complex validation scenarios."""

    # Create tables with different data patterns
    table1 = pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "score": [85, 92, 78, 95, 88],
            "category": ["A", "B", "A", "C", "B"],
            "active": [True, True, False, True, True],
        }
    )

    table2 = pl.DataFrame(
        {
            "id": [6, 7, 8, 9, 10],
            "score": [76, 89, 91, 83, 96],
            "category": ["C", "A", "B", "A", "C"],
            "active": [True, False, True, True, False],
        }
    )

    # Create complex validation with multiple types of validations
    complex_validation = (
        Validate(data=table1, thresholds=Thresholds(warning=0.2, error=0.5))
        .col_exists(columns=["id", "score", "category", "active"])
        .col_vals_not_null(columns=["id", "score"])
        .col_vals_between(columns="score", left=0, right=100)
        .col_vals_in_set(columns="category", set=["A", "B", "C"])
        .col_vals_gt(columns="id", value=0)
        .rows_distinct()
    )

    # Apply to new table
    new_validation = complex_validation.set_tbl(table2, tbl_name="Complex Test")

    # Verify all validation steps are preserved
    assert len(complex_validation.validation_info) == len(new_validation.validation_info)

    # Interrogate and verify results
    result = new_validation.interrogate()
    assert all(step.all_passed for step in result.validation_info)
    assert result.tbl_name == "Complex Test"


def test_set_tbl_with_segments_and_preprocessing() -> None:
    """Test `set_tbl()` with segmented validations and preprocessing."""

    table1 = pl.DataFrame(
        {
            "region": ["North", "South", "North", "South"],
            "sales": [100, 200, 150, 180],
            "quarter": ["Q1", "Q1", "Q2", "Q2"],
        }
    )

    table2 = pl.DataFrame(
        {
            "region": ["East", "West", "East", "West"],
            "sales": [120, 220, 160, 190],
            "quarter": ["Q3", "Q3", "Q4", "Q4"],
        }
    )

    # Create validation with preprocessing and segments
    segmented_validation = Validate(data=table1).col_vals_gt(
        columns="sales",
        value=50,
        pre=lambda df: df.filter(pl.col("sales") > 0),  # Preprocessing
        segments="region",  # Segmentation
    )

    # Apply set_tbl
    new_segmented = segmented_validation.set_tbl(table2, tbl_name="Segmented Test")

    # Verify segmentation and preprocessing are preserved
    result = new_segmented.interrogate()
    assert result.tbl_name == "Segmented Test"
    # Should have multiple validation steps due to segmentation
    assert len(result.validation_info) > 1


def test_set_tbl_error_handling() -> None:
    """Test error handling and edge cases for `set_tbl()`."""

    table1 = pl.DataFrame({"a": [1, 2, 3]})
    table2 = pl.DataFrame({"b": [4, 5, 6]})  # Different column structure

    validation = Validate(data=table1).col_vals_gt(columns="a", value=0)

    # Test with incompatible table structure
    # set_tbl should work but interrogation might fail
    incompatible_validation = validation.set_tbl(table2)
    assert incompatible_validation is not None

    # Test that interrogation handles incompatible structure gracefully with a note
    result = incompatible_validation.interrogate()
    assert result.validation_info[0].eval_error is True
    # Should have a column_not_found note
    note = result.get_note(i=1, key="column_not_found")
    assert note is not None
    assert "a" in note["text"]  # The missing column name


def test_set_tbl_with_different_dataframe_libraries() -> None:
    """Test `set_tbl()` across different DataFrame libraries."""

    # Create tables in different formats
    polars_table = pl.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
    pandas_table = pd.DataFrame({"x": [7, 8, 9], "y": [10, 11, 12]})

    # Test Polars -> Pandas
    polars_validation = Validate(data=polars_table).col_vals_gt(columns="x", value=0)
    pandas_from_polars = polars_validation.set_tbl(pandas_table, tbl_name="Pandas from Polars")

    result1 = pandas_from_polars.interrogate()
    assert result1.tbl_name == "Pandas from Polars"
    assert all(step.all_passed for step in result1.validation_info)

    # Test Pandas -> Polars
    pandas_validation = Validate(data=pandas_table).col_vals_gt(columns="x", value=0)
    polars_from_pandas = pandas_validation.set_tbl(polars_table, tbl_name="Polars from Pandas")

    result2 = polars_from_pandas.interrogate()
    assert result2.tbl_name == "Polars from Pandas"
    assert all(step.all_passed for step in result2.validation_info)


def test_set_tbl_after_interrogating_a_pyspark_table() -> None:
    """`set_tbl()` doesn't copy the tables held by a validation (PySpark's can't be copied)."""

    spark = get_spark_session()
    first = spark.createDataFrame([(1,), (2,), (None,)], "x long")
    second = spark.createDataFrame([(5,), (None,), (None,), (7,)], "x long")

    validation = (
        Validate(data=first).col_vals_not_null(columns="x").col_vals_lt(columns="x", value=4)
    ).interrogate()
    result = validation.set_tbl(second, tbl_name="second").interrogate()

    assert [(step.n, step.n_failed) for step in result.validation_info] == [(4, 2), (4, 4)]
    assert result.tbl_name == "second"
    # The first validation keeps its results and its table
    assert [(step.n, step.n_failed) for step in validation.validation_info] == [(3, 1), (3, 1)]
    assert validation.data is first


def test_set_tbl_preserves_thresholds_and_actions() -> None:
    """Test that `set_tbl()` preserves thresholds and actions."""

    table1 = pl.DataFrame({"a": [1, 2, 3]})
    table2 = pl.DataFrame({"a": [4, 5, 6]})

    # Create validation with thresholds and actions
    action_calls = []

    def test_action() -> None:
        action_calls.append("action_called")

    validation_with_config = Validate(
        data=table1,
        thresholds=Thresholds(warning=0.1, error=0.5),
        actions=Actions(warning=test_action),
    ).col_vals_gt(columns="a", value=0)

    # Apply `set_tbl()`
    new_validation = validation_with_config.set_tbl(table2, tbl_name="With Config")

    # Verify thresholds are preserved
    assert new_validation.thresholds.warning == 0.1
    assert new_validation.thresholds.error == 0.5

    # Verify actions are preserved
    assert new_validation.actions is not None
    assert new_validation.actions.warning is not None

    # Interrogate (should not trigger warning since data passes)
    result = new_validation.interrogate()
    assert all(step.all_passed for step in result.validation_info)


def test_set_tbl_with_string_and_path_inputs() -> None:
    """Test `set_tbl()` with CSV file paths and dataset names."""

    # Create validation with built-in dataset
    dataset_validation = (
        Validate(data=load_dataset("small_table"))
        .col_exists(columns=["a", "b"])
        .col_vals_gt(columns="a", value=0)
    )

    # Test set_tbl with different DataFrame that has compatible columns
    compatible_df = pl.DataFrame({"a": [10, 20, 30], "b": [40, 50, 60], "c": [70, 80, 90]})
    compatible_validation = dataset_validation.set_tbl(compatible_df, tbl_name="Compatible Data")

    # Verify the dataset was changed
    assert compatible_validation.tbl_name == "Compatible Data"
    # Note: col_exists may generate multiple validation steps (one per column)
    assert len(compatible_validation.validation_info) >= 2  # Original validations preserved

    # Test interrogate should work with compatible DataFrame
    result = compatible_validation.interrogate()
    assert result.tbl_name == "Compatible Data"
    assert all(step.all_passed for step in result.validation_info)

    # Test with CSV file
    test_data = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        test_data.write_csv(f.name)
        csv_path = f.name

    try:
        csv_validation = dataset_validation.set_tbl(csv_path, tbl_name="CSV Data")

        # Verify CSV was loaded
        assert csv_validation.tbl_name == "CSV Data"
        assert len(csv_validation.validation_info) >= 2

        # Test interrogation with CSV data
        result_csv = csv_validation.interrogate()
        assert result_csv.tbl_name == "CSV Data"
        assert all(step.all_passed for step in result_csv.validation_info)
    finally:
        os.unlink(csv_path)


def test_set_tbl_interrogation_state_management() -> None:
    """Test that `set_tbl()` properly manages interrogation state."""

    table1 = pl.DataFrame({"a": [1, 2, 3]})
    table2 = pl.DataFrame({"a": [4, 5, 6]})

    # Create and interrogate original validation
    original = (
        Validate(data=table1, tbl_name="Original").col_vals_gt(columns="a", value=0).interrogate()
    )

    # Verify original has interrogation state
    assert original.time_start is not None
    assert original.time_end is not None
    assert len(original.validation_info) > 0
    assert all(hasattr(step, "all_passed") for step in original.validation_info)

    # Apply set_tbl (should reset interrogation state)
    new_validation = original.set_tbl(table2, tbl_name="New")

    # Verify interrogation state is reset
    assert new_validation.time_start is None
    assert new_validation.time_end is None

    # Verify validation steps are preserved but not yet executed
    assert len(new_validation.validation_info) == len(original.validation_info)

    # Re-interrogate
    new_result = new_validation.interrogate()
    assert new_result.time_start is not None
    assert new_result.time_end is not None
    assert new_result.tbl_name == "New"


def _step_results(validation):
    return [
        (s.i, s.column, s.segments, s.brief, s.eval_error, s.active, s.n, s.n_passed, s.notes)
        for s in validation.validation_info
    ]


def _reinterrogation_plan(data):
    return (
        Validate(data=data)
        .col_vals_gt(columns=starts_with("a"), value=0, brief="Step {step}: {col} > 0")
        .col_vals_gt(columns="a1", value=0, segments="g")
        .col_vals_not_null(columns="b")
        .col_vals_not_null(columns="a1", active=has_columns("b"))
        .col_vals_increasing(columns="a1", allow_stationary=True)
    )


def test_reinterrogate_same_table_gives_same_results() -> None:
    # Interrogating again starts from the steps as defined, so the results are the same as those
    # of the first interrogation (steps aren't expanded twice, notes aren't added twice, ...)
    tbl = pl.DataFrame({"a1": [1, 2, 2], "a2": [3, -4, 5], "g": ["x", "y", "y"]})
    validation = _reinterrogation_plan(tbl).interrogate()
    first = _step_results(validation)
    assert len(first) == 7
    assert validation.validation_info[0].brief == "Step 1: a1 > 0"

    validation.interrogate()
    assert _step_results(validation) == first
    assert _step_results(_reinterrogation_plan(tbl).interrogate()) == first

    increasing = validation.validation_info[-1]
    assert increasing.val_info["allow_stationary"] is True
    assert increasing.n_passed == 3


def test_reinterrogate_after_changing_table_starts_over() -> None:
    # Results from an earlier interrogation (an evaluation error, a step made inactive by a callable
    # `active=`, notes, the expansion by column and segment) don't carry over to the next one
    old = pl.DataFrame({"a1": [1, 2], "a2": [3, -4], "g": ["x", "y"]})
    new = pl.DataFrame(
        {"a1": [1, 2, 3], "a2": [3, 4, 5], "a3": [6, 7, 8], "g": ["x", "y", "z"], "b": [1, 2, 3]}
    )

    validation = _reinterrogation_plan(old).interrogate()
    assert [(s.column, s.eval_error, s.active) for s in validation.validation_info[4:6]] == [
        ("b", True, False),
        ("a1", None, False),
    ]
    assert validation.validation_info[4].notes is not None
    assert validation.validation_info[5].notes is not None

    # Changing the table of the same `Validate` object and using `set_tbl()` give the same results
    # as a validation on the new table
    expected = _step_results(_reinterrogation_plan(new).interrogate())
    from_set_tbl = validation.set_tbl(new).interrogate()
    validation.data = new
    validation.interrogate()
    assert _step_results(validation) == _step_results(from_set_tbl) == expected

    assert [(s.i, s.column, s.segments) for s in validation.validation_info] == [
        (1, "a1", None),
        (2, "a2", None),
        (3, "a3", None),
        (4, "a1", ("g", "x")),
        (5, "a1", ("g", "y")),
        (6, "a1", ("g", "z")),
        (7, "b", None),
        (8, "a1", None),
        (9, "a1", None),
    ]
    assert [s.brief for s in validation.validation_info[:3]] == [
        "Step 1: a1 > 0",
        "Step 2: a2 > 0",
        "Step 3: a3 > 0",
    ]
    assert all(s.all_passed for s in validation.validation_info)
    assert all(s.notes is None for s in validation.validation_info)

    # Going back to the old table gives its results again
    validation.data = old
    validation.interrogate()
    assert _step_results(validation) == _step_results(_reinterrogation_plan(old).interrogate())


def test_reinterrogate_with_steps_added_after_interrogation() -> None:
    tbl = pl.DataFrame({"a1": [1, 2], "a2": [3, 4], "g": ["x", "y"]})
    validation = _reinterrogation_plan(tbl).interrogate()
    validation.col_vals_lt(columns=starts_with("a"), value=4, brief="{col} < 4")
    validation.interrogate()

    expected = _reinterrogation_plan(tbl).col_vals_lt(
        columns=starts_with("a"), value=4, brief="{col} < 4"
    )
    assert _step_results(validation) == _step_results(expected.interrogate())
    assert [s.brief for s in validation.validation_info[-2:]] == ["a1 < 4", "a2 < 4"]
    assert validation.n_failed(i=9, scalar=True) == 1


def test_reinterrogate_data_freshness_drops_earlier_age() -> None:
    now = datetime.datetime.now()
    validation = Validate(data=pl.DataFrame({"ts": [now]})).data_freshness(
        column="ts", max_age="1 day"
    )
    validation.interrogate()
    assert "age" in validation.validation_info[0].values
    assert validation.validation_info[0].all_passed

    validation.data = pl.DataFrame({"ts": pl.Series([None], dtype=pl.Datetime)})
    validation.interrogate()
    step = validation.validation_info[0]
    assert "age" not in step.values
    assert list(step.notes) == ["column_empty"]


def test_process_connection_string_not_string() -> None:
    """Test that non-string input is returned as-is."""
    data = {"not": "a string"}
    result = _process_connection_string(data)
    assert result == data


@patch("pointblank.validate.connect_to_table")
def test_process_connection_string_not_uri_format(mock_connect) -> None:
    """Test string that doesn't look like a connection URI."""
    # Mock connect_to_table to raise an exception (not a valid connection string)
    mock_connect.side_effect = Exception("Not a connection string")

    data = "just_a_regular_string"
    result = _process_connection_string(data)

    # Should return original data when connection fails
    assert result == data


@patch("pointblank.validate.connect_to_table")
def test_process_connection_string_valid_uri(mock_connect) -> None:
    """Test valid connection string processing."""
    expected_result = Mock()
    mock_connect.return_value = expected_result

    data = "postgresql://user:pass@host:5432/db#table_name"
    result = _process_connection_string(data)

    assert result == expected_result
    mock_connect.assert_called_once_with(data)


def test_process_github_url_not_string() -> None:
    """Test that non-string input is returned as-is."""

    data = {"not": "a string"}
    result = _process_github_url(data)
    assert result == data


def test_process_github_url_not_github_url() -> None:
    """Test non-GitHub URL returns original data."""

    data = "https://example.com/file.csv"
    result = _process_github_url(data)
    assert result == data


def test_process_github_url_not_csv_or_parquet() -> None:
    """Test GitHub URL without CSV/Parquet file returns original data."""

    data = "https://github.com/user/repo/blob/main/README.md"
    result = _process_github_url(data)
    assert result == data


def test_process_github_url_invalid_github_pattern() -> None:
    """Test GitHub URL that doesn't match expected blob pattern."""

    data = "https://github.com/user/file.csv"  # Missing repo/blob/branch structure
    result = _process_github_url(data)
    assert result == data


def test_process_github_url_urlparse_exception() -> None:
    """Test that urlparse exceptions are handled gracefully."""

    # This should cause urlparse to raise a ValueError due to invalid IPv6 URL
    data = "http://[invalid-ipv6-url"
    result = _process_github_url(data)

    # Should return original data when urlparse fails
    assert result == data
    assert result == data


def test_get_data_path_invalid_dataset() -> None:
    """Test invalid dataset name raises ValueError."""
    with pytest.raises(ValueError, match="The dataset name `invalid_dataset` is not valid"):
        get_data_path(dataset="invalid_dataset")


def test_get_data_path_invalid_file_type() -> None:
    """Test invalid file type raises ValueError."""
    with pytest.raises(ValueError, match="The file type `invalid_type` is not valid"):
        get_data_path(dataset="small_table", file_type="invalid_type")


def test_get_column_count_fallback_error() -> None:
    """Test get_column_count error handling for unsupported types."""
    # Use an object that will definitely not be supported
    unsupported_object = object()

    with pytest.raises(
        ValueError, match="The input table type supplied in `data=` is not supported"
    ):
        get_column_count(unsupported_object)


def test_col_vals_in_set_invalid_values() -> None:
    """Test col_vals_in_set() with invalid value types in set."""
    df = pd.DataFrame({"x": [1, 2, 3]})
    validation = Validate(data=df)

    # Test with a dict in the set (should raise ValueError)
    with pytest.raises(ValueError, match="`set=` must be a list of floats, integers, or strings"):
        validation.col_vals_in_set(columns="x", set=[1, 2, {"invalid": "dict"}])

    # Test with a list in the set (should raise ValueError)
    with pytest.raises(ValueError, match="`set=` must be a list of floats, integers, or strings"):
        validation.col_vals_in_set(columns="x", set=[1, 2, [3, 4]])


def test_col_vals_null_polars_conversion() -> None:
    """Test col_vals_null() with Polars data using conversion paths."""
    df_pl = pl.DataFrame({"x": [1, None, 3], "y": [None, 5, None]})
    validation = Validate(data=df_pl)

    result = validation.col_vals_null(columns="x").interrogate()
    assert result.all_passed() is False


def test_missing_vals_tbl_pandas_conversion() -> None:
    """Test missing_vals_tbl() with Pandas data to hit conversion paths."""
    df_pd = pd.DataFrame({"x": [1, None, 3], "y": [None, 5, None]})

    missing_tbl = missing_vals_tbl(data=df_pd)
    assert missing_tbl is not None


def test_get_column_count_with_row_index() -> None:
    """Test get_column_count() with two DataFrame types."""

    # Test with Polars DataFrame
    df_pl = pl.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
    count = get_column_count(df_pl)
    assert count == 2

    # Test with Pandas DataFrame
    df_pd = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
    count = get_column_count(df_pd)
    assert count == 2


def test_validation_with_columns_subset_string() -> None:
    """Test _validate_columns_subset() with string input."""

    col_names = ["x", "y", "z"]

    # Test with string input (should be converted to list internally)
    result = _validate_columns_subset(columns_subset="y", col_names=col_names)
    assert result == ["y"]

    # Test with list input
    result = _validate_columns_subset(columns_subset=["x", "z"], col_names=col_names)
    assert result == ["x", "z"]


def test_validation_eval_error_handling() -> None:
    """Test validation eval error handling for comparison errors."""

    # Create a DataFrame that will cause comparison issues
    df = pd.DataFrame({"x": [1.0, float("nan"), 3.0]})
    validation = Validate(data=df)

    # This should trigger the eval_error handling when comparing with NaN
    result = validation.col_vals_eq(columns="x", value=float("nan")).interrogate()

    # Check that the validation had an eval_error
    validation_steps = result.validation_info
    assert len(validation_steps) > 0
    # Just check that the validation was added
    assert validation_steps[0].active is not None


def test_format_functions_coverage() -> None:
    """Test format functions for coverage."""

    # Test the format single number function
    result = _format_single_number_with_gt(value=42, n_sigfig=3, compact=True)
    assert result is not None

    # Test the format single float function
    result = _format_single_float_with_gt(value=3.14159, decimals=2)
    assert result is not None


def test_format_single_float_with_gt_custom() -> None:
    """Test _format_single_float_with_gt_custom() function with various parameters."""
    from pointblank.validate import _format_single_float_with_gt_custom

    # Test basic formatting with decimals
    result = _format_single_float_with_gt_custom(value=3.14159, decimals=2)
    assert result is not None
    assert isinstance(result, str)

    # Test with drop_trailing_zeros=True
    result = _format_single_float_with_gt_custom(
        value=3.10000, decimals=3, drop_trailing_zeros=True
    )
    assert result is not None

    # Test with drop_trailing_zeros=False (default)
    result = _format_single_float_with_gt_custom(
        value=3.10000, decimals=3, drop_trailing_zeros=False
    )
    assert result is not None

    # Test with different locale
    result = _format_single_float_with_gt_custom(value=1234.56, decimals=2, locale="en")
    assert result is not None

    # Test with explicit DataFrame library (Polars if available)
    try:
        import polars as pl

        result = _format_single_float_with_gt_custom(value=42.789, decimals=1, df_lib=pl)
        assert result is not None
    except ImportError:
        pass  # Skip if Polars not available

    # Test with explicit DataFrame library (Pandas)
    try:
        import pandas as pd

        result = _format_single_float_with_gt_custom(value=42.789, decimals=1, df_lib=pd)
        assert result is not None
    except ImportError:
        pass  # Skip if Pandas not available

    # Test edge cases
    result = _format_single_float_with_gt_custom(value=0.0, decimals=2)
    assert result is not None

    result = _format_single_float_with_gt_custom(value=-123.456, decimals=1)
    assert result is not None

    # Test with very small numbers
    result = _format_single_float_with_gt_custom(value=0.00001, decimals=5)
    assert result is not None

    # Test with large numbers
    result = _format_single_float_with_gt_custom(value=1234567.89, decimals=2)
    assert result is not None

    # Test different decimal precision scenarios
    result = _format_single_float_with_gt_custom(value=123.456789, decimals=0)
    assert result is not None

    result = _format_single_float_with_gt_custom(value=123.456789, decimals=4)
    assert result is not None

    # Test combination of all parameters
    result = _format_single_float_with_gt_custom(
        value=9876.54321, decimals=3, drop_trailing_zeros=True, locale="en"
    )
    assert result is not None


def test_format_single_float_with_gt_custom_df_lib_selection() -> None:
    """Test _format_single_float_with_gt_custom() automatic library selection."""
    from pointblank.validate import _format_single_float_with_gt_custom

    # Test automatic library selection (should use whichever is available)
    result = _format_single_float_with_gt_custom(value=123.456, decimals=2, df_lib=None)
    assert result is not None
    assert isinstance(result, str)

    # Test that the function works when df_lib is not specified (uses auto-detection)
    result = _format_single_float_with_gt_custom(value=42.0)
    assert result is not None


#
# Define test Enums
#


class Color(Enum):
    RED = "red"
    GREEN = "green"
    BLUE = "blue"


class Priority(IntEnum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3


class Status(StrEnum):
    ACTIVE = "active"
    INACTIVE = "inactive"
    PENDING = "pending"


class MixedEnum(Enum):
    STRING_VAL = "string_value"
    INT_VAL = 42
    FLOAT_VAL = 3.14


# Test fixtures for enum tests
@pytest.fixture
def sample_data_polars():
    """Create sample Polars DataFrame for testing."""
    return pl.DataFrame(
        {
            "colors": ["red", "green", "blue", "red", "yellow"],
            "priorities": [1, 2, 3, 1, 4],
            "statuses": ["active", "inactive", "pending", "active", "deleted"],
        }
    )


@pytest.fixture
def sample_data_pandas():
    """Create sample Pandas DataFrame for testing."""
    return pd.DataFrame(
        {
            "colors": ["red", "green", "blue", "red", "yellow"],
            "priorities": [1, 2, 3, 1, 4],
            "statuses": ["active", "inactive", "pending", "active", "deleted"],
        }
    )


def test_col_vals_in_set_with_enum_class_polars(sample_data_polars) -> None:
    """Test col_vals_in_set() with Enum class using Polars."""
    validation = (
        Validate(sample_data_polars).col_vals_in_set(columns="colors", set=Color).interrogate()
    )

    # Should have 1 failure (yellow is not in Color enum)
    assert validation.n_passed()[1] == 4
    assert validation.n_failed()[1] == 1
    assert not validation.all_passed()


def test_col_vals_in_set_with_enum_class_pandas(sample_data_pandas) -> None:
    """Test col_vals_in_set() with Enum class using Pandas."""
    validation = (
        Validate(sample_data_pandas).col_vals_in_set(columns="colors", set=Color).interrogate()
    )

    # Should have 1 failure (yellow is not in Color enum)
    assert validation.n_passed()[1] == 4
    assert validation.n_failed()[1] == 1
    assert not validation.all_passed()


def test_col_vals_in_set_with_int_enum(sample_data_polars) -> None:
    """Test col_vals_in_set() with IntEnum."""
    validation = (
        Validate(sample_data_polars)
        .col_vals_in_set(columns="priorities", set=Priority)
        .interrogate()
    )

    # Should have 1 failure (4 is not in Priority enum)
    assert validation.n_passed()[1] == 4
    assert validation.n_failed()[1] == 1
    assert not validation.all_passed()


def test_col_vals_in_set_with_str_enum(sample_data_polars) -> None:
    """Test col_vals_in_set() with StrEnum."""
    validation = (
        Validate(sample_data_polars).col_vals_in_set(columns="statuses", set=Status).interrogate()
    )

    # Should have 1 failure (deleted is not in Status enum)
    assert validation.n_passed()[1] == 4
    assert validation.n_failed()[1] == 1
    assert not validation.all_passed()


def test_col_vals_in_set_with_enum_instances_list(sample_data_polars) -> None:
    """Test col_vals_in_set() with a list of Enum instances."""
    validation = (
        Validate(sample_data_polars)
        .col_vals_in_set(columns="colors", set=[Color.RED, Color.GREEN])
        .interrogate()
    )

    # Should have 2 failures: blue and yellow are not red or green
    # red appears twice (passes), green appears once (passes)
    assert validation.n_passed()[1] == 3
    assert validation.n_failed()[1] == 2
    assert not validation.all_passed()


def test_col_vals_in_set_with_mixed_enum_and_values(sample_data_polars) -> None:
    """Test col_vals_in_set() with mixed Enum instances and regular values."""
    validation = (
        Validate(sample_data_polars)
        .col_vals_in_set(columns="colors", set=[Color.RED, Color.GREEN, "yellow"])
        .interrogate()
    )

    # Should have 1 failure (blue is not in the set)
    assert validation.n_passed()[1] == 4
    assert validation.n_failed()[1] == 1
    assert not validation.all_passed()


def test_col_vals_not_in_set_with_enum_class(sample_data_polars) -> None:
    """Test col_vals_not_in_set() with Enum class."""
    validation = (
        Validate(sample_data_polars).col_vals_not_in_set(columns="colors", set=Color).interrogate()
    )

    # Should have 4 failures (red appears twice, green once, blue once; all in Color enum)
    assert validation.n_passed()[1] == 1  # Only yellow passes (not in Color enum)
    assert validation.n_failed()[1] == 4
    assert not validation.all_passed()


def test_col_vals_not_in_set_with_enum_instances_list(sample_data_polars) -> None:
    """Test col_vals_not_in_set() with a list of Enum instances."""
    validation = (
        Validate(sample_data_polars)
        .col_vals_not_in_set(columns="colors", set=[Color.RED, Color.GREEN])
        .interrogate()
    )

    # Should have 3 failures (red appears twice, green appears once; all in the prohibited set)
    assert validation.n_passed()[1] == 2  # blue and yellow pass (not red or green)
    assert validation.n_failed()[1] == 3
    assert not validation.all_passed()


def test_col_vals_in_set_all_pass_with_enum() -> None:
    """Test col_vals_in_set() where all values pass with Enum."""
    # Create data where all colors are in the enum
    data = pl.DataFrame({"colors": ["red", "green", "blue", "red", "green"]})

    validation = Validate(data).col_vals_in_set(columns="colors", set=Color).interrogate()

    # Should have no failures
    assert validation.n_passed()[1] == 5
    assert validation.n_failed()[1] == 0
    assert validation.all_passed()


def test_col_vals_not_in_set_all_pass_with_enum() -> None:
    """Test col_vals_not_in_set() where all values pass with Enum."""
    # Create data where no colors are in the enum
    data = pl.DataFrame({"colors": ["yellow", "orange", "purple", "pink", "cyan"]})

    validation = Validate(data).col_vals_not_in_set(columns="colors", set=Color).interrogate()

    # Should have no failures
    assert validation.n_passed()[1] == 5
    assert validation.n_failed()[1] == 0
    assert validation.all_passed()


def test_enum_extraction_helper_function() -> None:
    """Test the _extract_enum_values() helper function directly."""
    from pointblank.validate import _extract_enum_values

    # Test with Enum class
    values = _extract_enum_values(Color)
    assert set(values) == {"red", "green", "blue"}

    # Test with list of Enum instances
    values = _extract_enum_values([Color.RED, Color.GREEN])
    assert values == ["red", "green"]

    # Test with mixed list
    values = _extract_enum_values([Color.RED, "yellow", Color.GREEN])
    assert values == ["red", "yellow", "green"]

    # Test with regular list
    values = _extract_enum_values(["red", "yellow", "green"])
    assert values == ["red", "yellow", "green"]

    # Test with single value
    values = _extract_enum_values("red")
    assert values == ["red"]

    # Test with list containing instances from different Enum classes
    values = _extract_enum_values([Color.RED, Priority.LOW, Status.ACTIVE])
    assert values == ["red", 1, "active"]


def test_col_vals_in_set_with_mixed_enum_classes() -> None:
    """Test col_vals_in_set with a mix of different Enum class instances."""
    # Create data that has all string values for Polars compatibility
    data = pl.DataFrame({"mixed_values": ["red", "active", "green", "pending", "blue", "inactive"]})

    # Test with instances from different Enum classes
    # This tests whether our _extract_enum_values can handle different Enum types
    validation = (
        Validate(data)
        .col_vals_in_set(
            columns="mixed_values", set=[Color.RED, Color.GREEN, Status.ACTIVE, Status.PENDING]
        )
        .interrogate()
    )

    # Should have 4 passes: "red", "green", "active", "pending" are in the set
    # Should have 2 failures: "blue", "inactive" are not in the set
    assert validation.n_passed()[1] == 4
    assert validation.n_failed()[1] == 2
    assert not validation.all_passed()


def test_col_vals_not_in_set_with_mixed_enum_classes() -> None:
    """Test col_vals_not_in_set with a mix of different Enum class instances."""
    # Create data that has all string values for Polars compatibility
    data = pl.DataFrame(
        {"mixed_values": ["red", "active", "yellow", "deleted", "orange", "archived"]}
    )

    # Test with instances from different Enum classes
    # This tests whether our _extract_enum_values can handle different Enum types
    validation = (
        Validate(data)
        .col_vals_not_in_set(
            columns="mixed_values", set=[Color.RED, Color.GREEN, Status.ACTIVE, Status.PENDING]
        )
        .interrogate()
    )

    # Should have 4 passes: "yellow", "deleted", "orange", "archived" are NOT in the prohibited set
    # Should have 2 failures: "red", "active" ARE in the prohibited set
    assert validation.n_passed()[1] == 4
    assert validation.n_failed()[1] == 2
    assert not validation.all_passed()


@pytest.mark.parametrize("tbl_fixture", ["tbl_pd", "tbl_pl"])
def test_pre_parameter_isolation_with_proper_closures(request, tbl_fixture) -> None:
    """Test that the `pre` parameter in multiple validation steps uses proper closures to avoid
    shared state issues.
    """
    tbl = request.getfixturevalue(tbl_fixture)

    # Create proper closure functions that capture values, not references
    # Using narwhals syntax that works across DataFrame types
    def create_filter_func(threshold: int):
        def filter_func(df):
            dfn = nw.from_native(df)
            filtered = dfn.filter(nw.col("x") > threshold)
            return nw.to_native(filtered)

        return filter_func

    # First validation: filter for x > 1 (should keep 3 rows: x=2,3,4)
    pre_func_1 = create_filter_func(1)

    # Second validation: filter for x > 2 (should keep 2 rows: x=3,4)
    pre_func_2 = create_filter_func(2)

    validation = (
        Validate(tbl)
        .col_vals_not_null(columns="y", pre=pre_func_1)
        .col_vals_not_null(columns="z", pre=pre_func_2)
        .interrogate()
    )

    # Check that each step processed the correct number of rows
    n_values = [vi.n for vi in validation.validation_info]

    # First step should filter to 3 rows (x > 1: keeps x=2,3,4)
    # Second step should filter to 2 rows (x > 2: keeps x=3,4)
    assert n_values[0] == 3
    assert n_values[1] == 2


@pytest.mark.parametrize("tbl_fixture", ["tbl_pd", "tbl_pl"])
def test_pre_parameter_closure(request, tbl_fixture) -> None:
    """Test that documents the closure issue that users might encounter."""
    tbl = request.getfixturevalue(tbl_fixture)

    # Use simple numeric thresholds that work with test fixture data
    thresholds = [1, 2]  # Different thresholds that should give different results

    # This creates the problematic closure issue
    val = Validate(tbl)
    for threshold in thresholds:
        # BAD: Lambda captures 'threshold' by reference, not by value
        def bad_pre_func(df):
            dfn = nw.from_native(df)
            filtered = dfn.filter(nw.col("x") > threshold)
            return nw.to_native(filtered)

        val = val.col_vals_not_null(columns="y", pre=bad_pre_func)

    val = val.interrogate()
    n_values = [vi.n for vi in val.validation_info]

    # Due to closure issue, both steps will use the last threshold value (2)
    # Both should show 2 rows (x > 2: keeps x=3,4)
    assert n_values[0] == 2
    assert n_values[1] == 2


@pytest.mark.parametrize("tbl_fixture", ["tbl_pd", "tbl_pl"])
def test_dataframe_isolation_between_steps(request, tbl_fixture) -> None:
    """
    Test that the library provides proper DataFrame isolation between validation steps.

    This ensures that preprocessing in one step doesn't affect other steps,
    even if there are mutable operations or shared references.
    """
    tbl = request.getfixturevalue(tbl_fixture)

    # Keep a reference to the original for comparison
    if hasattr(tbl, "clone"):
        original_tbl = tbl.clone()
    elif hasattr(tbl, "copy"):
        original_tbl = tbl.copy()
    else:
        original_tbl = tbl  # For immutable types

    # Create pre functions that filter differently using narwhals
    def pre_filter_high_x(df):
        dfn = nw.from_native(df)
        filtered = dfn.filter(nw.col("x") >= 3)  # Keep x=3,4 (2 rows)
        return nw.to_native(filtered)

    def pre_filter_one_row(df):
        dfn = nw.from_native(df)
        filtered = dfn.filter(nw.col("x") == 1)  # Keep only x=1 (1 row)
        return nw.to_native(filtered)

    validation = (
        Validate(tbl)
        .col_vals_not_null(columns="y", pre=pre_filter_high_x)
        .col_vals_not_null(columns="z", pre=pre_filter_one_row)
        .interrogate()
    )

    # Verify that original table wasn't modified
    assert tbl.shape == original_tbl.shape

    # Verify that each step used its own filtered copy using n (number of test units)
    n_values = [vi.n for vi in validation.validation_info]

    # The steps should have different numbers of rows due to different filters
    assert n_values[0] != n_values[1]

    # First filter (x >= 3) should keep 2 rows, second filter (x == 1) should keep 1 row
    assert n_values[0] == 2
    assert n_values[1] == 1


@pytest.mark.parametrize("tbl_fixture", ["tbl_pd", "tbl_pl"])
def test_pre_parameter_with_multiple_steps_proper_isolation(request, tbl_fixture) -> None:
    """Test multiple validation steps with different pre functions to ensure proper isolation."""
    tbl = request.getfixturevalue(tbl_fixture)

    # Define different pre functions with clear isolation using narwhals
    def pre_x_eq_1(df):
        """Keep rows where x == 1"""
        dfn = nw.from_native(df)
        filtered = dfn.filter(nw.col("x") == 1)
        return nw.to_native(filtered)

    def pre_x_eq_2(df):
        """Keep rows where x == 2"""
        dfn = nw.from_native(df)
        filtered = dfn.filter(nw.col("x") == 2)
        return nw.to_native(filtered)

    def pre_x_ge_3(df):
        """Keep rows where x >= 3"""
        dfn = nw.from_native(df)
        filtered = dfn.filter(nw.col("x") >= 3)
        return nw.to_native(filtered)

    validation = (
        Validate(tbl)
        .col_vals_not_null(columns="y", pre=pre_x_eq_1)  # Should check 1 row (x=1)
        .col_vals_not_null(columns="y", pre=pre_x_eq_2)  # Should check 1 row (x=2)
        .col_vals_not_null(columns="y", pre=pre_x_ge_3)  # Should check 2 rows (x=3,4)
        .interrogate()
    )

    n_values = [vi.n for vi in validation.validation_info]

    # All three steps should have different numbers of rows
    assert len(set(n_values)) == 2

    # Verify the steps processed data correctly
    assert all(n > 0 for n in n_values)
    assert all(n <= tbl.shape[0] for n in n_values)

    # Specific expected counts: 1, 1, 2
    assert n_values[0] == 1
    assert n_values[1] == 1
    assert n_values[2] == 2


def _times_ten_dfn(dfn):
    return dfn.with_columns(b=nw.col("a") * 10)


class _TimesTenDfn:
    def __call__(self, dfn):
        return dfn.with_columns(b=nw.col("a") * 10)


# Defined away from the method call (the source text no longer starts with `lambda`)
_times_ten_dfn_lambda = lambda dfn: dfn.with_columns(b=nw.col("a") * 10)  # noqa: E731

DFN_PRE_FUNCTIONS = {
    "lambda": _times_ten_dfn_lambda,
    "named": _times_ten_dfn,
    "callable_object": _TimesTenDfn(),
    "partial": partial(lambda factor, dfn: dfn.with_columns(b=nw.col("a") * factor), 10),
}


@pytest.mark.parametrize("tbl_type", ["polars", "pandas"])
@pytest.mark.parametrize("kind", list(DFN_PRE_FUNCTIONS))
def test_pre_dfn_any_callable(tbl_type, kind) -> None:
    # Any `pre=` function with a `dfn` parameter gets a Narwhals table: with plain columns, with
    # columns resolved by a selector, and with segments
    tbl = pl.DataFrame({"a": [1, 2, 3, 4], "g": ["x", "x", "y", "y"]})
    tbl = tbl if tbl_type == "polars" else tbl.to_pandas()
    pre = DFN_PRE_FUNCTIONS[kind]

    validation = (
        Validate(tbl)
        .col_vals_gt(columns="b", value=15, pre=pre)
        .col_vals_gt(columns=col(starts_with("b")), value=15, pre=pre)
        .col_vals_gt(columns="b", value=15, pre=pre, segments="g")
        .interrogate()
    )

    assert not any(step.eval_error for step in validation.validation_info)
    assert validation.n_passed(scalar=False) == {1: 3, 2: 3, 3: 1, 4: 2}
    assert validation.n_failed(scalar=False) == {1: 1, 2: 1, 3: 1, 4: 0}


def test_pre_dfn_result_is_native() -> None:
    # The Narwhals table a `dfn` function returns is converted back to the native type
    from pointblank.validate import _apply_pre

    tbl = pl.DataFrame({"a": [1, 2]})

    assert isinstance(_apply_pre(_times_ten_dfn, tbl), pl.DataFrame)
    # A function that already returns a native table is fine too
    assert isinstance(_apply_pre(lambda dfn: dfn.to_native(), tbl), pl.DataFrame)


@pytest.mark.parametrize("tbl_fixture", ["tbl_pd", "tbl_pl"])
def test_pre_parameter_native_lambda_isolation(request, tbl_fixture) -> None:
    """Test pre parameter isolation using native lambdas specific to each DataFrame type."""
    tbl = request.getfixturevalue(tbl_fixture)

    # Use native lambdas for each DataFrame type
    if hasattr(tbl, "query"):  # Pandas
        pre_filter_x_gt_2 = lambda df: df.query("x > 2")
        pre_filter_x_le_2 = lambda df: df.query("x <= 2")
    else:  # Polars
        pre_filter_x_gt_2 = lambda df: df.filter(pl.col("x") > 2)
        pre_filter_x_le_2 = lambda df: df.filter(pl.col("x") <= 2)

    validation = (
        Validate(tbl)
        .col_vals_not_null(columns="y", pre=pre_filter_x_gt_2)  # Should check 2 rows (x=3,4)
        .col_vals_not_null(columns="z", pre=pre_filter_x_le_2)  # Should check 2 rows (x=1,2)
        .interrogate()
    )

    n_values = [vi.n for vi in validation.validation_info]

    # Both filters should process 2 rows each
    assert n_values[0] == 2
    assert n_values[1] == 2
    assert all(vi.all_passed for vi in validation.validation_info)


@pytest.mark.parametrize("tbl_fixture", ["tbl_pd", "tbl_pl"])
def test_pre_parameter_function_isolation(request, tbl_fixture) -> None:
    """Test pre parameter isolation using regular functions instead of lambdas."""
    tbl = request.getfixturevalue(tbl_fixture)

    def filter_high_values(df):
        """Function to filter high x values (>= 3)."""
        if hasattr(df, "query"):  # Pandas
            return df.query("x >= 3")
        else:  # Polars
            return df.filter(pl.col("x") >= 3)

    def filter_low_values(df):
        """Function to filter low x values (< 3)."""
        if hasattr(df, "query"):  # Pandas
            return df.query("x < 3")
        else:  # Polars
            return df.filter(pl.col("x") < 3)

    def filter_single_value(df):
        """Function to filter single x value (== 1)."""
        if hasattr(df, "query"):  # Pandas
            return df.query("x == 1")
        else:  # Polars
            return df.filter(pl.col("x") == 1)

    validation = (
        Validate(tbl)
        .col_vals_not_null(columns="y", pre=filter_high_values)  # Should check 2 rows
        .col_vals_not_null(columns="z", pre=filter_low_values)  # Should check 2 rows
        .col_vals_not_null(columns="y", pre=filter_single_value)  # Should check 1 row
        .interrogate()
    )

    n_values = [vi.n for vi in validation.validation_info]

    # Verify each function processed the expected number of rows
    assert n_values[0] == 2
    assert n_values[1] == 2
    assert n_values[2] == 1
    assert all(vi.all_passed for vi in validation.validation_info)


@pytest.mark.parametrize("tbl_fixture", ["tbl_pd", "tbl_pl"])
def test_pre_parameter_mixed_functions_and_lambdas(request, tbl_fixture) -> None:
    """Test pre parameter isolation mixing functions and lambdas in the same validation."""
    tbl = request.getfixturevalue(tbl_fixture)

    def named_filter_func(df):
        """Named function to filter x > 1."""
        if hasattr(df, "query"):  # Pandas
            return df.query("x > 1")
        else:  # Polars
            return df.filter(pl.col("x") > 1)

    # Mix named functions and lambdas
    if hasattr(tbl, "query"):  # Pandas
        lambda_filter = lambda df: df.query("x < 4")
    else:  # Polars
        lambda_filter = lambda df: df.filter(pl.col("x") < 4)

    validation = (
        Validate(tbl)
        .col_vals_not_null(columns="y", pre=named_filter_func)  # Function: x > 1 (3 rows)
        .col_vals_not_null(columns="z", pre=lambda_filter)  # Lambda: x < 4 (3 rows)
        .col_vals_not_null(
            columns="y", pre=lambda df: df.head(2) if hasattr(df, "head") else df[:2]
        )  # Lambda: first 2 rows
        .interrogate()
    )

    n_values = [vi.n for vi in validation.validation_info]

    # Verify mixed approach works correctly
    assert n_values[0] == 3
    assert n_values[1] == 3
    assert n_values[2] == 2
    assert all(vi.all_passed for vi in validation.validation_info)


def test_pre_parameter_closure_variable_capture_functions() -> None:
    """Test that functions properly capture variables (not affected by closure issues)."""

    tbl = pd.DataFrame({"x": [1, 2, 3, 4], "y": [4, 5, 6, 7], "z": [8, 8, 8, 8]})

    # Create functions that capture different threshold values
    def create_filter_function(threshold: int):
        def filter_func(df):
            return df.query(f"x > {threshold}")

        return filter_func

    # Create different filter functions with different captured values
    filter_gt_1 = create_filter_function(1)  # Should keep 3 rows (x=2,3,4)
    filter_gt_2 = create_filter_function(2)  # Should keep 2 rows (x=3,4)
    filter_gt_3 = create_filter_function(3)  # Should keep 1 row (x=4)

    validation = (
        Validate(tbl)
        .col_vals_not_null(columns="y", pre=filter_gt_1)  # 3 rows
        .col_vals_not_null(columns="z", pre=filter_gt_2)  # 2 rows
        .col_vals_not_null(columns="y", pre=filter_gt_3)  # 1 row
        .interrogate()
    )

    n_values = [vi.n for vi in validation.validation_info]

    # Functions should properly capture their respective threshold values
    assert n_values[0] == 3
    assert n_values[1] == 2
    assert n_values[2] == 1
    assert all(vi.all_passed for vi in validation.validation_info)


def test_pre_parameter_complex_native_operations() -> None:
    """Test pre parameter isolation with complex native DataFrame operations."""

    # Test with Pandas
    df_pd = pd.DataFrame(
        {
            "x": [1, 2, 3, 4, 5, 6],
            "y": [10, 20, 30, 40, 50, 60],
            "z": ["a", "b", "c", "d", "e", "f"],
            "group": ["A", "A", "B", "B", "C", "C"],
        }
    )

    def pandas_complex_filter_1(df):
        """Complex Pandas operations: filter and aggregate."""
        return df[df.groupby("group")["y"].transform("mean") > 25]

    def pandas_complex_filter_2(df):
        """Complex Pandas operations: sort and slice."""
        return df.sort_values("y", ascending=False).head(3)

    validation_pd = (
        Validate(df_pd)
        .col_vals_not_null(columns="z", pre=pandas_complex_filter_1)  # Should filter by group mean
        .col_vals_not_null(columns="x", pre=pandas_complex_filter_2)  # Should take top 3 by y
        .interrogate()
    )

    n_values_pd = [vi.n for vi in validation_pd.validation_info]
    assert all(n > 0 for n in n_values_pd)
    assert all(vi.all_passed for vi in validation_pd.validation_info)

    # Test with Polars
    df_pl = pl.DataFrame(
        {
            "x": [1, 2, 3, 4, 5, 6],
            "y": [10, 20, 30, 40, 50, 60],
            "z": ["a", "b", "c", "d", "e", "f"],
            "group": ["A", "A", "B", "B", "C", "C"],
        }
    )

    def polars_complex_filter_1(df):
        """Complex Polars operations: window function."""
        return df.with_columns(pl.col("y").mean().over("group").alias("group_mean")).filter(
            pl.col("group_mean") > 25
        )

    def polars_complex_filter_2(df):
        """Complex Polars operations: sort and slice."""
        return df.sort("y", descending=True).head(3)

    validation_pl = (
        Validate(df_pl)
        .col_vals_not_null(columns="z", pre=polars_complex_filter_1)  # Should filter by group mean
        .col_vals_not_null(columns="x", pre=polars_complex_filter_2)  # Should take top 3 by y
        .interrogate()
    )

    n_values_pl = [vi.n for vi in validation_pl.validation_info]
    assert all(n > 0 for n in n_values_pl)
    assert all(vi.all_passed for vi in validation_pl.validation_info)


@pytest.mark.parametrize("tbl_fixture", ["tbl_pd", "tbl_pl"])
def test_validation_steps_without_pre_are_unaffected(request, tbl_fixture) -> None:
    """Test that validation steps without a `pre=` parameter are completely unaffected."""
    tbl = request.getfixturevalue(tbl_fixture)

    # Keep reference to original table for comparison
    if hasattr(tbl, "clone"):
        original_tbl = tbl.clone()
    elif hasattr(tbl, "copy"):
        original_tbl = tbl.copy()
    else:
        original_tbl = tbl

    # Define a pre function that filters data for the middle step only
    if hasattr(tbl, "query"):  # Pandas
        pre_filter = lambda df: df.query("x > 2")  # Should keep 2 rows (x=3,4)
    else:  # Polars
        pre_filter = lambda df: df.filter(pl.col("x") > 2)  # Should keep 2 rows (x=3,4)

    # Create validation where ONLY the middle step uses pre= while others should be unaffected
    validation = (
        Validate(tbl)
        .col_vals_not_null(columns="x")  # No pre= means we should use full table (4 rows)
        .col_vals_gt(
            columns="y", value=3, pre=pre_filter
        )  # with pre= we should use filtered table (2 rows)
        .col_vals_in_set(columns="z", set=[8])  # No pre= means we should use full table (4 rows)
        .interrogate()
    )

    # Verify that steps w/o pre= processed the FULL table, step WITH pre= processed filtered data
    n_values = [vi.n for vi in validation.validation_info]
    original_row_count = tbl.shape[0]  # Should be 4 rows

    # Step 1: No pre= and should process full table
    assert n_values[0] == original_row_count

    # Step 2: With pre= and should process filtered table
    assert n_values[1] == 2

    # Step 3: No pre= and should process full table
    assert n_values[2] == original_row_count

    # Verify original table was not modified
    assert tbl.shape == original_tbl.shape

    # All validations should pass (since our test data is designed to pass)
    assert all(vi.all_passed for vi in validation.validation_info)


@pytest.mark.parametrize("tbl_fixture", ["tbl_pd", "tbl_pl"])
def test_mixed_pre_and_no_pre_isolation(request, tbl_fixture) -> None:
    """Test mixing validation steps with and without pre= parameters."""
    tbl = request.getfixturevalue(tbl_fixture)

    # Define a pre function that filters data
    if hasattr(tbl, "query"):  # Pandas
        pre_filter = lambda df: df.query("x > 2")  # Should keep 2 rows (x=3,4)
    else:  # Polars
        import polars as pl

        pre_filter = lambda df: df.filter(pl.col("x") > 2)  # Should keep 2 rows (x=3,4)

    validation = (
        Validate(tbl)
        .col_vals_not_null(columns="y", pre=pre_filter)  # WITH pre= should process 2 rows
        .col_vals_not_null(columns="z")  # NO pre= should process 4 rows
        .col_vals_gt(columns="x", value=0, pre=pre_filter)  # WITH pre= should process 2 rows
        .col_vals_gt(columns="y", value=3)  # NO pre= should process 4 rows
        .col_vals_in_set(columns="z", set=[8])  # NO pre= should process 4 rows
        .interrogate()
    )

    n_values = [vi.n for vi in validation.validation_info]

    # Verify the pattern: pre= steps get filtered data, no-pre= steps get full data
    expected_pattern = [2, 4, 2, 4, 4]  # pre=, none, pre=, none, none

    for i, (actual, expected) in enumerate(zip(n_values, expected_pattern)):
        step_type = "WITH pre=" if expected == 2 else "NO pre="
        assert actual == expected, (
            f"Step {i + 1} ({step_type}) should process {expected} rows, got {actual}"
        )

    # All validations should pass
    assert all(vi.all_passed for vi in validation.validation_info)


def test_performance_impact_of_dataframe_copying() -> None:
    """
    Test that DataFrame copying doesn't significantly impact performance for steps without
    pre= parameters (which shouldn't need copying).
    """
    import time

    # Create a larger DataFrame to make timing differences more apparent
    large_df = pd.DataFrame(
        {
            "x": list(range(1000)) * 4,  # 4000 rows
            "y": list(range(1000, 2000)) * 4,
            "z": ["test"] * 4000,
        }
    )

    # Time validation WITHOUT pre= parameters
    start_time = time.time()
    validation_no_pre = (
        Validate(large_df)
        .col_vals_not_null(columns="x")  # No copying needed
        .col_vals_gt(columns="y", value=0)  # No copying needed
        .col_vals_not_null(columns="z")  # No copying needed
        .interrogate()
    )
    no_pre_time = time.time() - start_time

    # Time validation WITH pre= parameters
    start_time = time.time()
    validation_with_pre = (
        Validate(large_df)
        .col_vals_not_null(columns="x", pre=lambda df: df.head(100))  # Copying needed
        .col_vals_gt(columns="y", value=0, pre=lambda df: df.head(100))  # Copying needed
        .col_vals_not_null(columns="z", pre=lambda df: df.head(100))  # Copying needed
        .interrogate()
    )
    with_pre_time = time.time() - start_time

    # Verify both work correctly
    assert all(vi.all_passed for vi in validation_no_pre.validation_info)
    assert all(vi.all_passed for vi in validation_with_pre.validation_info)

    # Steps without pre= should process full data
    no_pre_n_values = [vi.n for vi in validation_no_pre.validation_info]
    assert all(n == 4000 for n in no_pre_n_values)

    # Steps with pre= should process filtered data
    with_pre_n_values = [vi.n for vi in validation_with_pre.validation_info]
    assert all(n == 100 for n in with_pre_n_values)

    # Both should complete in reasonable time (less than 10 seconds for this test)
    assert no_pre_time < 10.0
    assert with_pre_time < 10.0


@pytest.mark.parametrize("tbl_fixture", ["tbl_pd", "tbl_pl"])
def test_original_table_never_modified_without_pre(request, tbl_fixture) -> None:
    """
    Test that the original table is NEVER modified by validation steps,
    especially for steps without pre= parameters.
    """
    tbl = request.getfixturevalue(tbl_fixture)

    # Create a deep copy to compare against later
    if hasattr(tbl, "clone"):
        original_copy = tbl.clone()
    elif hasattr(tbl, "copy"):
        original_copy = tbl.copy()
    else:
        original_copy = tbl

    # Store original values to verify they don't change
    if hasattr(tbl, "to_numpy"):  # Pandas
        original_x_values = tbl["x"].to_numpy().copy()
        original_y_values = tbl["y"].to_numpy().copy()
        original_z_values = tbl["z"].to_numpy().copy()
    else:  # Polars
        original_x_values = tbl["x"].to_numpy()
        original_y_values = tbl["y"].to_numpy()
        original_z_values = tbl["z"].to_numpy()

    # Run validation with NO pre= parameters
    validation = (
        Validate(tbl)
        .col_vals_not_null(columns="x")
        .col_vals_not_null(columns="y")
        .col_vals_not_null(columns="z")
        .interrogate()
    )

    # Verify original table is identical to before validation
    assert tbl.shape == original_copy.shape

    # Verify individual values haven't changed
    if hasattr(tbl, "to_numpy"):  # Pandas
        current_x_values = tbl["x"].to_numpy()
        current_y_values = tbl["y"].to_numpy()
        current_z_values = tbl["z"].to_numpy()
    else:  # Polars
        current_x_values = tbl["x"].to_numpy()
        current_y_values = tbl["y"].to_numpy()
        current_z_values = tbl["z"].to_numpy()

    # Compare values without numpy dependency
    assert (original_x_values == current_x_values).all()
    assert (original_y_values == current_y_values).all()
    assert (original_z_values == current_z_values).all()

    # Verify validation worked correctly
    assert all(vi.all_passed for vi in validation.validation_info)

    # Verify all steps processed the full table
    n_values = [vi.n for vi in validation.validation_info]
    expected_rows = tbl.shape[0]
    assert all(n == expected_rows for n in n_values)


@pytest.fixture
def timezone_datetime_polars():
    """Polars DataFrame with timezone-aware datetime values."""
    return pl.DataFrame(
        {
            "date_time": [
                datetime.datetime(2020, 1, 1, tzinfo=pytz.timezone("America/Vancouver")),
                datetime.datetime(2020, 1, 2, tzinfo=pytz.timezone("America/Vancouver")),
                datetime.datetime(2020, 1, 3, tzinfo=pytz.timezone("America/Vancouver")),
                datetime.datetime(2020, 1, 4, tzinfo=pytz.timezone("America/Vancouver")),
            ]
        }
    )


@pytest.fixture
def timezone_datetime_pandas():
    """Pandas DataFrame with timezone-aware datetime values."""
    return pd.DataFrame(
        {
            "date_time": [
                datetime.datetime(2020, 1, 1, tzinfo=pytz.timezone("America/Vancouver")),
                datetime.datetime(2020, 1, 2, tzinfo=pytz.timezone("America/Vancouver")),
                datetime.datetime(2020, 1, 3, tzinfo=pytz.timezone("America/Vancouver")),
                datetime.datetime(2020, 1, 4, tzinfo=pytz.timezone("America/Vancouver")),
            ]
        }
    )


def test_col_vals_ge_timezone_datetime_polars(timezone_datetime_polars) -> None:
    """Test col_vals_ge() with timezone-aware datetime values in Polars."""
    df = timezone_datetime_polars

    # Test that col_vals_ge() works with timezone-aware datetime comparison
    validation = (
        Validate(data=df)
        .col_vals_ge(
            columns="date_time",
            value=datetime.datetime(2020, 1, 1, tzinfo=pytz.timezone("America/Vancouver")),
        )
        .interrogate()
    )

    # All values should pass (all are >= 2020-01-01)
    assert validation.all_passed()
    assert validation.n_passed(i=1, scalar=True) == 4
    assert validation.n_failed(i=1, scalar=True) == 0


def test_col_vals_le_timezone_datetime_polars(timezone_datetime_polars) -> None:
    """Test col_vals_le() with timezone-aware datetime values in Polars."""
    df = timezone_datetime_polars

    # Test that col_vals_le() works with timezone-aware datetime comparison
    validation = (
        Validate(data=df)
        .col_vals_le(
            columns="date_time",
            value=datetime.datetime(
                2020, 1, 5, tzinfo=pytz.timezone("America/Vancouver")
            ),  # Use Jan 5 to be safe
        )
        .interrogate()
    )

    # All values should pass (all are <= 2020-01-05)
    assert validation.all_passed()
    assert validation.n_passed(i=1, scalar=True) == 4
    assert validation.n_failed(i=1, scalar=True) == 0


def test_col_vals_between_timezone_datetime_polars(timezone_datetime_polars) -> None:
    """Test col_vals_between() with timezone-aware datetime values in Polars."""
    df = timezone_datetime_polars

    # Test that col_vals_between() works with timezone-aware datetime comparison
    # Use a range that definitely includes some but not all values
    validation = (
        Validate(data=df)
        .col_vals_between(
            columns="date_time",
            left=datetime.datetime(
                2019, 12, 31, tzinfo=pytz.timezone("America/Vancouver")
            ),  # Way before
            right=datetime.datetime(
                2020, 1, 3, 1, 0, tzinfo=pytz.timezone("America/Vancouver")
            ),  # Jan 3 1AM (after the 00:12 time)
        )
        .interrogate()
    )

    # Test that it doesn't fail completely; as long as some pass and some fail, the basic
    # functionality works
    #
    # The exact count may vary due to timezone display vs. internal representation differences
    assert not validation.all_passed()  # Not all should pass
    assert validation.n_passed(i=1, scalar=True) > 0  # Some should pass
    assert validation.n_failed(i=1, scalar=True) > 0  # Some should fail


def test_col_schema_match_timezone_datetime_polars(timezone_datetime_polars) -> None:
    """Test col_schema_match with timezone-aware datetime schema in Polars."""
    df = timezone_datetime_polars

    # Test that col_schema_match() works with a timezone-aware datetime schema
    validation = (
        Validate(data=df)
        .col_schema_match(
            Schema(
                columns=[
                    (
                        "date_time",
                        "Datetime(time_unit='us', time_zone='America/Vancouver')",
                    ),
                ]
            )
        )
        .interrogate()
    )

    # Schema should match exactly
    assert validation.all_passed()
    assert validation.n_passed(i=1, scalar=True) == 1


def test_col_vals_ge_timezone_datetime_pandas(timezone_datetime_pandas) -> None:
    """Test col_vals_ge() with timezone-aware datetime values in Pandas."""
    df = timezone_datetime_pandas

    # Test that col_vals_ge() works with timezone-aware datetime comparison
    validation = (
        Validate(data=df)
        .col_vals_ge(
            columns="date_time",
            value=datetime.datetime(2020, 1, 1, tzinfo=pytz.timezone("America/Vancouver")),
        )
        .interrogate()
    )

    # All values should pass (all are >= 2020-01-01)
    assert validation.all_passed()
    assert validation.n_passed(i=1, scalar=True) == 4
    assert validation.n_failed(i=1, scalar=True) == 0


def test_col_vals_le_timezone_datetime_pandas(timezone_datetime_pandas) -> None:
    """Test col_vals_le() with timezone-aware datetime values in Pandas."""
    df = timezone_datetime_pandas

    # Test that col_vals_le() works with timezone-aware datetime comparison
    validation = (
        Validate(data=df)
        .col_vals_le(
            columns="date_time",
            value=datetime.datetime(
                2020, 1, 5, tzinfo=pytz.timezone("America/Vancouver")
            ),  # Use Jan 5 to be safe
        )
        .interrogate()
    )

    # All values should pass (all are <= 2020-01-05)
    assert validation.all_passed()
    assert validation.n_passed(i=1, scalar=True) == 4
    assert validation.n_failed(i=1, scalar=True) == 0


@pytest.mark.parametrize("backend", ["polars", "pandas"])
def test_pd_timestamp_value_on_zoned_datetime_column(backend) -> None:
    # A `pd.Timestamp` is a datetime, so one without a time zone is taken to be in the column's
    df = pl.DataFrame(
        {"t": [datetime.datetime(2024, 1, 1), datetime.datetime(2024, 1, 2)]}
    ).with_columns(pl.col("t").dt.replace_time_zone("America/New_York"))
    tbl = df.to_pandas() if backend == "pandas" else df
    validation = (
        Validate(data=tbl)
        .col_vals_ge(columns="t", value=pd.Timestamp("2024-01-02"))
        .col_vals_lt(columns="t", value=pd.Timestamp("2024-01-02 05:00", tz="UTC"))
        .interrogate()
    )

    assert [step.n_passed for step in validation.validation_info] == [1, 1]
    assert all(step.eval_error is None for step in validation.validation_info)


def test_timezone_datetime_same_timezone_polars() -> None:
    """Test timezone datetime comparisons with same timezone in Polars."""
    # Create DataFrame with same timezone datetimes but different times
    df = pl.DataFrame(
        {
            "date_time": [
                datetime.datetime(
                    2020, 1, 1, 8, 0, tzinfo=pytz.timezone("America/Vancouver")
                ),  # Early morning
                datetime.datetime(
                    2020, 1, 1, 12, 0, tzinfo=pytz.timezone("America/Vancouver")
                ),  # Noon
                datetime.datetime(
                    2020, 1, 1, 18, 0, tzinfo=pytz.timezone("America/Vancouver")
                ),  # Evening
            ]
        }
    )

    # Test comparison with a time in the middle
    validation = (
        Validate(data=df)
        .col_vals_ge(
            columns="date_time",
            value=datetime.datetime(2020, 1, 1, 10, 0, tzinfo=pytz.timezone("America/Vancouver")),
        )
        .interrogate()
    )

    # Last 2 values should pass (noon and evening are >= 10 AM)
    # First value (8 AM) should fail
    assert not validation.all_passed()
    assert validation.n_passed(i=1, scalar=True) == 2
    assert validation.n_failed(i=1, scalar=True) == 1


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")
@pytest.mark.xfail(
    reason="PySpark timezone datetime comparisons may not work correctly with narwhals"
)
def test_col_vals_ge_timezone_datetime_pyspark() -> None:
    """Test col_vals_ge() with timezone-aware datetime values in PySpark."""
    # Create PySpark DataFrame with timezone-aware datetime
    spark = SparkSession.builder.appName("test").getOrCreate()

    # Create data with timezone-aware datetime
    data = [
        (datetime.datetime(2020, 1, 1, tzinfo=pytz.timezone("America/Vancouver")),),
        (datetime.datetime(2020, 1, 2, tzinfo=pytz.timezone("America/Vancouver")),),
        (datetime.datetime(2020, 1, 3, tzinfo=pytz.timezone("America/Vancouver")),),
        (datetime.datetime(2020, 1, 4, tzinfo=pytz.timezone("America/Vancouver")),),
    ]

    schema = StructType(
        [
            StructField(
                "date_time", StringType(), True
            )  # PySpark may need special handling for timezone-aware datetimes
        ]
    )

    df = spark.createDataFrame(data, schema=schema)

    # Test that col_vals_ge() works with timezone-aware datetime comparison
    validation = (
        Validate(data=df)
        .col_vals_ge(
            columns="date_time",
            value=datetime.datetime(2020, 1, 1, tzinfo=pytz.timezone("America/Vancouver")),
        )
        .interrogate()
    )

    # All values should pass (all are >= 2020-01-01)
    assert validation.all_passed()
    assert validation.n_passed(i=1, scalar=True) == 4
    assert validation.n_failed(i=1, scalar=True) == 0


@pytest.mark.xfail(reason="DuckDB timezone datetime comparisons may not work correctly yet")
def test_col_vals_ge_timezone_datetime_duckdb() -> None:
    """Test col_vals_ge() with timezone-aware datetime values in DuckDB."""
    try:
        import duckdb
    except ImportError:
        pytest.skip("duckdb not available")

    # Create DuckDB connection and table with timezone-aware datetime
    conn = duckdb.connect()

    try:
        # Create table with timezone-aware datetime data
        # (DuckDB uses TIMESTAMPTZ for timezone-aware timestamps)
        conn.execute("""
            CREATE TABLE test_tz_datetime AS
            SELECT TIMESTAMP '2020-01-01 00:00:00-08:00' AS date_time
            UNION ALL
            SELECT TIMESTAMP '2020-01-02 00:00:00-08:00' AS date_time
            UNION ALL
            SELECT TIMESTAMP '2020-01-03 00:00:00-08:00' AS date_time
            UNION ALL
            SELECT TIMESTAMP '2020-01-04 00:00:00-08:00' AS date_time
        """)

        # Get the table as an Ibis table
        tbl = conn.table("test_tz_datetime")

        # Test that col_vals_ge() works with timezone-aware datetime comparison
        validation = (
            Validate(data=tbl)
            .col_vals_ge(
                columns="date_time",
                value=datetime.datetime(2020, 1, 1, tzinfo=pytz.timezone("America/Vancouver")),
            )
            .interrogate()
        )

        # All values should pass (all are >= 2020-01-01)
        assert validation.all_passed()
        assert validation.n_passed(i=1, scalar=True) == 4
        assert validation.n_failed(i=1, scalar=True) == 0

    finally:
        conn.close()


@pytest.mark.xfail(reason="Mixed timezone comparisons may not work correctly yet")
def test_timezone_datetime_mixed_timezones_polars() -> None:
    """Test timezone datetime comparisons with mixed timezones in Polars."""
    # Create DataFrame with mixed timezone datetimes
    df = pl.DataFrame(
        {
            "date_time": [
                datetime.datetime(
                    2020, 1, 1, 12, 0, tzinfo=pytz.timezone("America/Vancouver")
                ),  # PST
                datetime.datetime(
                    2020, 1, 1, 15, 0, tzinfo=pytz.timezone("America/New_York")
                ),  # EST
                datetime.datetime(2020, 1, 1, 20, 0, tzinfo=pytz.timezone("UTC")),  # UTC
            ]
        }
    )

    # Test comparison with UTC datetime (this may fail due to mixed timezone handling)
    validation = (
        Validate(data=df)
        .col_vals_ge(
            columns="date_time",
            value=datetime.datetime(2020, 1, 1, 19, 0, tzinfo=pytz.timezone("UTC")),
        )
        .interrogate()
    )

    # If this works, all values should pass as they're all >= 19:00 UTC
    assert validation.all_passed()
    assert validation.n_passed(i=1, scalar=True) == 3


@pytest.fixture
def sample_validation_polars() -> Validate:
    """Create a sample validation object with Polars data."""

    data = load_dataset("small_table", tbl_type="polars")
    return (
        Validate(
            data=data,
            tbl_name="small_table",
            label="Test validation",
            thresholds=Thresholds(warning=0.1, error=0.2, critical=0.3),
        )
        .col_vals_gt(columns="d", value=100)
        .col_vals_regex(columns="b", pattern=r"[0-9]-[a-z]{3}-[0-9]{3}")
        .col_vals_not_null(columns=["a", "b"])
        .interrogate()
    )


@pytest.fixture
def sample_validation_pandas() -> Validate:
    """Create a sample validation object with Pandas data."""

    data = load_dataset("small_table", tbl_type="pandas")
    return (
        Validate(data=data, label="Pandas validation")
        .col_vals_gt(columns="d", value=100)
        .interrogate()
    )


@pytest.fixture
def sample_validation_duckdb() -> Validate:
    """Create a sample validation object with DuckDB data."""

    data = load_dataset("small_table", tbl_type="duckdb")
    return (
        Validate(data=data, label="DuckDB validation")
        .col_vals_gt(columns="d", value=100)
        .interrogate()
    )


def test_write_file_basic_functionality(sample_validation_polars) -> None:
    """Test basic write_file functionality."""

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "test_validation"

        # Test writing
        write_file(sample_validation_polars, str(filepath), quiet=True)

        # Verify file was created with correct extension
        expected_file = filepath.with_suffix(".pkl")
        assert expected_file.exists()
        assert expected_file.stat().st_size > 0


def test_read_file_basic_functionality(sample_validation_polars) -> None:
    """Test basic read_file functionality."""

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "test_validation"

        # Write and read back
        write_file(sample_validation_polars, str(filepath), quiet=True)
        loaded_validation = read_file(str(filepath))

        # Verify object type and basic properties
        assert isinstance(loaded_validation, Validate)
        assert loaded_validation.label == sample_validation_polars.label
        assert loaded_validation.tbl_name == sample_validation_polars.tbl_name
        assert len(loaded_validation.validation_info) == len(
            sample_validation_polars.validation_info
        )


def test_write_file_automatic_extension(sample_validation_polars) -> None:
    """Test that .pkl extension is added automatically."""

    with tempfile.TemporaryDirectory() as tmpdir:
        # Test without extension
        filepath = Path(tmpdir) / "test_validation"
        write_file(sample_validation_polars, str(filepath), quiet=True)
        assert filepath.with_suffix(".pkl").exists()

    # Test with extension already present
    filepath_with_ext = Path(tmpdir) / "test_validation.pkl"
    write_file(sample_validation_polars, str(filepath_with_ext), quiet=True)
    assert filepath_with_ext.exists()

    # Should not create .pkl.pkl
    assert not (Path(tmpdir) / "test_validation.pkl.pkl").exists()


def test_path_creation(sample_validation_polars) -> None:
    """Test that directories are created if they don't exist."""

    with tempfile.TemporaryDirectory() as tmpdir:
        nested_path = Path(tmpdir) / "nested" / "subdirectory"
        filepath = nested_path / "test_validation"

        # Path doesn't exist yet
        assert not nested_path.exists()

        # Write file should create the path
        write_file(sample_validation_polars, str(filepath), path=None, quiet=True)

        # Verify path was created
        assert nested_path.exists()
        assert (filepath.with_suffix(".pkl")).exists()


def test_path_parameter(sample_validation_polars) -> None:
    """Test the path parameter functionality."""

    with tempfile.TemporaryDirectory() as tmpdir:
        subdir = Path(tmpdir) / "validations"

        # Use path parameter
        write_file(sample_validation_polars, "test_validation", path=str(subdir), quiet=True)

        # Verify file is in the specified directory
        expected_file = subdir / "test_validation.pkl"
        assert expected_file.exists()


def test_keep_tbl_false_default(sample_validation_polars) -> None:
    """Test that data table is removed by default (`keep_tbl=False`)."""

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "test_validation"

        # Default behavior should not keep table
        write_file(sample_validation_polars, str(filepath), quiet=True)
        loaded_validation = read_file(str(filepath))

        assert loaded_validation.data is None


def test_keep_tbl_true_preserves_data(sample_validation_polars) -> None:
    """Test that data table is preserved when `keep_tbl=True`."""

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "test_validation"

        # Keep the table data
        write_file(sample_validation_polars, str(filepath), keep_tbl=True, quiet=True)
        loaded_validation = read_file(str(filepath))

        assert loaded_validation.data is not None
        # Verify the data is the same structure
        assert len(loaded_validation.data) == len(sample_validation_polars.data)
        assert list(loaded_validation.data.columns) == list(sample_validation_polars.data.columns)


def test_database_table_removal(sample_validation_duckdb) -> None:
    """Test that database tables are always removed even with `keep_tbl=True`."""

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "test_validation"

        # Try to keep database table (should be removed anyway)
        write_file(sample_validation_duckdb, str(filepath), keep_tbl=True, quiet=True)
        loaded_validation = read_file(str(filepath))

        # Database table should be None even with keep_tbl=True
        assert loaded_validation.data is None


def test_keep_extracts_functionality(sample_validation_polars) -> None:
    """Test extract data preservation functionality."""

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath_no_extracts = Path(tmpdir) / "no_extracts"
        filepath_with_extracts = Path(tmpdir) / "with_extracts"

        # Save without extracts (default)
        write_file(sample_validation_polars, str(filepath_no_extracts), quiet=True)

        # Save with extracts
        write_file(
            sample_validation_polars, str(filepath_with_extracts), keep_extracts=True, quiet=True
        )

        # Both should work (extract handling is implementation detail)
        loaded_no_extracts = read_file(str(filepath_no_extracts))
        loaded_with_extracts = read_file(str(filepath_with_extracts))

        assert isinstance(loaded_no_extracts, Validate)
        assert isinstance(loaded_with_extracts, Validate)


def test_quiet_parameter(sample_validation_polars, capsys) -> None:
    """Test the quiet parameter functionality."""

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "test_validation"

        # Test with quiet=False (default) - should print
        write_file(sample_validation_polars, str(filepath), quiet=False)
        captured = capsys.readouterr()
        assert "Validation object written to:" in captured.out

        # Test with quiet=True - should not print
        filepath2 = Path(tmpdir) / "test_validation2"
        write_file(sample_validation_polars, str(filepath2), quiet=True)
        captured = capsys.readouterr()
        assert captured.out == ""


def test_validation_state_preservation(sample_validation_polars) -> None:
    """Test that validation results and metadata are preserved."""

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "test_validation"

        # Capture original state
        original_steps = len(sample_validation_polars.validation_info)
        original_thresholds = sample_validation_polars.thresholds
        original_time_start = sample_validation_polars.time_start
        original_time_end = sample_validation_polars.time_end

        # Write and read
        write_file(sample_validation_polars, str(filepath), quiet=True)
        loaded_validation = read_file(str(filepath))

        # Verify state preservation
        assert len(loaded_validation.validation_info) == original_steps
        assert loaded_validation.thresholds.warning == original_thresholds.warning
        assert loaded_validation.thresholds.error == original_thresholds.error
        assert loaded_validation.time_start == original_time_start
        assert loaded_validation.time_end == original_time_end

        # Verify validation results are preserved
        for i, (orig_info, loaded_info) in enumerate(
            zip(sample_validation_polars.validation_info, loaded_validation.validation_info)
        ):
            assert orig_info.assertion_type == loaded_info.assertion_type
            assert orig_info.column == loaded_info.column
            assert orig_info.n == loaded_info.n
            assert orig_info.n_passed == loaded_info.n_passed
            assert orig_info.n_failed == loaded_info.n_failed


def test_original_object_not_modified(sample_validation_polars) -> None:
    """Test that write_file doesn't modify the original validation object."""

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "test_validation"

        # Capture original state
        original_data = sample_validation_polars.data
        original_validation_info = sample_validation_polars.validation_info

        # Write with keep_tbl=False
        write_file(sample_validation_polars, str(filepath), keep_tbl=False, quiet=True)

        # Original should be unchanged
        assert sample_validation_polars.data is original_data
        assert sample_validation_polars.validation_info is original_validation_info


def test_multiple_table_types(sample_validation_polars, sample_validation_pandas) -> None:
    """Test serialization with different table types."""

    with tempfile.TemporaryDirectory() as tmpdir:
        # Test Polars
        filepath_polars = Path(tmpdir) / "polars_validation"
        write_file(sample_validation_polars, str(filepath_polars), keep_tbl=True, quiet=True)
        loaded_polars = read_file(str(filepath_polars))

        # Test Pandas
        filepath_pandas = Path(tmpdir) / "pandas_validation"
        write_file(sample_validation_pandas, str(filepath_pandas), keep_tbl=True, quiet=True)
        loaded_pandas = read_file(str(filepath_pandas))

        # Both should work
        assert loaded_polars.data is not None
        assert loaded_pandas.data is not None


def test_read_file_with_extension_handling(sample_validation_polars) -> None:
    """Test read_file handles file extension automatically."""

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "test_validation"

        # Write file
        write_file(sample_validation_polars, str(filepath), quiet=True)

        # Read with and without extension
        loaded_no_ext = read_file(str(filepath))
        loaded_with_ext = read_file(str(filepath) + ".pkl")

        assert isinstance(loaded_no_ext, Validate)
        assert isinstance(loaded_with_ext, Validate)
        assert loaded_no_ext.label == loaded_with_ext.label


def test_file_not_found_error() -> None:
    """Test that FileNotFoundError is raised for non-existent files."""

    with pytest.raises(FileNotFoundError, match="Validation file not found"):
        read_file("nonexistent_file.pkl")


def test_invalid_file_content_error() -> None:
    """Test that RuntimeError is raised for invalid file content."""

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a file with invalid content
        invalid_file = Path(tmpdir) / "invalid.pkl"
        with open(invalid_file, "wb") as f:
            import pickle

            pickle.dump("not a validation object", f)

        with pytest.raises(RuntimeError, match="Invalid validation file format"):
            read_file(str(invalid_file))


def test_write_file_permission_error(sample_validation_polars) -> None:
    """Test handling of write permission errors."""

    # Try to write to a non-writable location, which should fail
    with pytest.raises((RuntimeError, OSError, PermissionError)):
        write_file(sample_validation_polars, "/root/test_validation", quiet=True)


def test_round_trip_consistency(sample_validation_polars) -> None:
    """Test that multiple save/load cycles maintain consistency."""

    with tempfile.TemporaryDirectory() as tmpdir:
        # First round trip
        filepath1 = Path(tmpdir) / "validation1"
        write_file(sample_validation_polars, str(filepath1), keep_tbl=True, quiet=True)
        loaded1 = read_file(str(filepath1))

        # Second round trip
        filepath2 = Path(tmpdir) / "validation2"
        write_file(loaded1, str(filepath2), keep_tbl=True, quiet=True)
        loaded2 = read_file(str(filepath2))

        # Should be consistent
        assert loaded1.label == loaded2.label == sample_validation_polars.label
        assert len(loaded1.validation_info) == len(loaded2.validation_info)
        assert loaded1.data is not None
        assert loaded2.data is not None


@pytest.mark.parametrize("tbl_type", ["polars", "pandas"])
def test_parametrized_table_types(tbl_type) -> None:
    """Test write_file and read_file with different table types."""

    data = load_dataset("small_table", tbl_type=tbl_type)
    validation = (
        Validate(data=data, label=f"Test {tbl_type}")
        .col_vals_gt(columns="d", value=100)
        .interrogate()
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / f"validation_{tbl_type}"

        # Test round trip
        write_file(validation, str(filepath), keep_tbl=True, quiet=True)
        loaded = read_file(str(filepath))

        assert loaded.label == f"Test {tbl_type}"
        assert loaded.data is not None
        assert len(loaded.validation_info) == 1


def test_large_validation_object() -> None:
    """Test serialization of validation objects with many steps."""

    data = load_dataset("small_table", tbl_type="polars")

    # Create validation with many steps
    validation = Validate(data=data, label="Large validation")
    for i in range(10):
        validation = validation.col_vals_gt(columns="d", value=100 + i)

    validation = validation.interrogate()

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "large_validation"

        # Test serialization
        write_file(validation, str(filepath), quiet=True)
        loaded = read_file(str(filepath))

        assert len(loaded.validation_info) == 10
        assert loaded.label == "Large validation"


def test_write_file_with_lambda_functions_error() -> None:
    """Test write_file error handling with lambda functions."""
    import narwhals as nw

    # Create validation with lambda functions
    validation = Validate(data=load_dataset("small_table")).col_vals_ge(
        columns="a", value=20, pre=lambda dfn: dfn.with_columns(nw.col("a") * 20)
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "validation_with_lambdas"

        # Should raise ValueError when lambda functions are present
        with pytest.raises(ValueError, match="Cannot serialize validation object"):
            write_file(validation, str(filepath), quiet=True)


def test_write_file_with_module_level_function() -> None:
    """Test write_file works with module-level functions."""

    # Create validation with module-level function (defined at top of file)
    validation = Validate(data=load_dataset("small_table")).col_vals_ge(
        columns="a", value=20, pre=multiply_column_by_20
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "validation_with_function"

        # Should work fine with module-level functions
        write_file(validation, str(filepath), quiet=True)

        # Verify the file was created
        assert filepath.with_suffix(".pkl").exists()

        # Verify we can load it back
        loaded_validation = read_file(str(filepath))

        # Verify structure is preserved
        assert len(loaded_validation.validation_info) == len(validation.validation_info)

        # Verify that the function is preserved
        step = loaded_validation.validation_info[0]
        assert step.pre is not None
        assert step.pre.__name__ == "multiply_column_by_20"


@pytest.fixture
def column_selector_test_data():
    """Create test data with diverse column names for column selector testing."""
    return pl.DataFrame(
        {
            "paid_2021": [16.32, 16.25, 15.75],
            "paid_2022": [18.62, 16.95, 18.25],
            "revenue_total": [120.50, 105.75, 98.25],
            "cost_base": [80.20, 70.50, 65.15],
            "cost_extra": [10.15, 8.75, 7.50],
            "person_id": ["A123", "B456", "C789"],
            "location_code": ["NYC", "LAX", "CHI"],
            "temp_value": [22.5, 25.1, 19.8],
            "final_score": [85.5, 92.3, 78.1],
            "data_quality": ["good", "excellent", "fair"],
        }
    )


def test_col_selector_write_read_file(column_selector_test_data) -> None:
    """Test basic col() selector with write_file/read_file."""

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "col_selector_validation"

        # Create validation with col() selector
        validation = (
            Validate(data=column_selector_test_data, label="col() selector test")
            .col_vals_gt(columns=col("paid_2021"), value=10)
            .col_vals_lt(columns=col("final_score"), value=100)
            .interrogate()
        )

        # Write and read back
        write_file(validation, str(filepath), keep_tbl=True, quiet=True)
        loaded_validation = read_file(str(filepath))

        # Verify column selectors are preserved
        assert len(loaded_validation.validation_info) == 2
        assert loaded_validation.validation_info[0].column == "paid_2021"
        assert loaded_validation.validation_info[1].column == "final_score"
        assert loaded_validation.label == "col() selector test"

        # Verify re-interrogation works
        reinterrogated = loaded_validation.interrogate()
        assert reinterrogated.n_passed(scalar=True) == validation.n_passed(scalar=True)


def test_col_selector_in_value_parameter_write_read_file(column_selector_test_data) -> None:
    """Test col() selector used in value= parameter with write_file/read_file."""

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "col_value_selector_validation"

        # Create validation using col() in value parameter to compare columns
        validation = (
            Validate(data=column_selector_test_data, label="col() in value parameter test")
            # Test that paid_2022 is greater than paid_2021
            .col_vals_gt(columns=col("paid_2022"), value=col("paid_2021"))
            # Test that revenue_total is greater than cost_base
            .col_vals_gt(columns=col("revenue_total"), value=col("cost_base"))
            # Test that final_score is greater than temp_value
            .col_vals_gt(columns=col("final_score"), value=col("temp_value"))
            .interrogate()
        )

        # Write and read back
        write_file(validation, str(filepath), keep_tbl=True, quiet=True)
        loaded_validation = read_file(str(filepath))

        # Verify column selectors are preserved in both columns and values
        assert len(loaded_validation.validation_info) == 3

        # Check column names
        assert loaded_validation.validation_info[0].column == "paid_2022"
        assert loaded_validation.validation_info[1].column == "revenue_total"
        assert loaded_validation.validation_info[2].column == "final_score"

        # Check that value references are preserved (these should be column references)
        assert loaded_validation.validation_info[0].values == col("paid_2021")
        assert loaded_validation.validation_info[1].values == col("cost_base")
        assert loaded_validation.validation_info[2].values == col("temp_value")

        assert loaded_validation.label == "col() in value parameter test"

        # Verify re-interrogation works
        reinterrogated = loaded_validation.interrogate()
        assert reinterrogated.n_passed(scalar=True) == validation.n_passed(scalar=True)


def test_multiple_col_selectors_in_value_parameter_write_read_file(
    column_selector_test_data,
) -> None:
    """Test multiple column selectors used in value= parameter with write_file/read_file."""

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "multiple_col_value_validation"

        # Create validation using column selectors in both columns and values
        validation = (
            Validate(data=column_selector_test_data, label="multiple col() selectors test")
            # Compare columns selected by starts_with against columns selected by contains
            .col_vals_gt(columns=starts_with("paid"), value=col("temp_value"))
            # Compare specific columns
            .col_vals_lt(columns=col("cost_base"), value=col("revenue_total"))
            .interrogate()
        )

        # Write and read back
        write_file(validation, str(filepath), keep_tbl=True, quiet=True)
        loaded_validation = read_file(str(filepath))

        # Verify column selectors are preserved
        # First validation: starts_with("paid") -> paid_2021, paid_2022 (2 steps)
        # Second validation: col("cost_base") -> cost_base (1 step)
        assert len(loaded_validation.validation_info) == 3  # 2 + 1

        # Get all column names and values from validation steps
        columns = [step.column for step in loaded_validation.validation_info]
        values = [step.values for step in loaded_validation.validation_info]

        # First two steps should be for paid columns, both compared against temp_value
        assert set(columns[:2]) == {"paid_2021", "paid_2022"}
        assert values[0] == col("temp_value")
        assert values[1] == col("temp_value")

        # Third step should be cost_base compared against revenue_total
        assert columns[2] == "cost_base"
        assert values[2] == col("revenue_total")

        assert loaded_validation.label == "multiple col() selectors test"

        # Verify re-interrogation works
        reinterrogated = loaded_validation.interrogate()
        assert reinterrogated.n_passed(scalar=True) == validation.n_passed(scalar=True)


def test_starts_with_selector_write_read_file(column_selector_test_data) -> None:
    """Test starts_with() selector with write_file/read_file."""

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "starts_with_validation"

        # Create validation with starts_with() selector
        validation = (
            Validate(data=column_selector_test_data, label="starts_with() selector test")
            .col_vals_gt(columns=starts_with("paid"), value=10)
            .col_vals_gt(columns=starts_with("cost"), value=5)
            .interrogate()
        )

        # Write and read back
        write_file(validation, str(filepath), keep_tbl=True, quiet=True)
        loaded_validation = read_file(str(filepath))

        # Verify column selectors are expanded correctly (each column becomes separate step)
        assert len(loaded_validation.validation_info) == 4  # 2 paid + 2 cost columns

        # Get all column names from validation steps
        columns = [step.column for step in loaded_validation.validation_info]

        # First two steps should be for paid columns
        assert set(columns[:2]) == {"paid_2021", "paid_2022"}

        # Next two steps should be for cost columns
        assert set(columns[2:]) == {"cost_base", "cost_extra"}

        # Verify re-interrogation works
        reinterrogated = loaded_validation.interrogate()
        assert reinterrogated.n_passed(scalar=True) == validation.n_passed(scalar=True)


def test_ends_with_selector_write_read_file(column_selector_test_data) -> None:
    """Test ends_with() selector with write_file/read_file."""

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "ends_with_validation"

        # Create validation with ends_with() selector
        validation = (
            Validate(data=column_selector_test_data, label="ends_with() selector test")
            .col_vals_regex(columns=ends_with("_id"), pattern=r"^[A-C]\d{3}$")
            .col_vals_regex(columns=ends_with("_code"), pattern=r"^[A-Z]{3}$")
            .interrogate()
        )

        # Write and read back
        write_file(validation, str(filepath), keep_tbl=True, quiet=True)
        loaded_validation = read_file(str(filepath))

        # Verify column selectors are preserved and expanded correctly
        assert len(loaded_validation.validation_info) == 2
        assert loaded_validation.validation_info[0].column == "person_id"
        assert loaded_validation.validation_info[1].column == "location_code"

        # Verify re-interrogation works
        reinterrogated = loaded_validation.interrogate()
        assert reinterrogated.n_passed(scalar=True) == validation.n_passed(scalar=True)


def test_contains_selector_write_read_file(column_selector_test_data) -> None:
    """Test contains() selector with write_file/read_file."""

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "contains_validation"

        # Create validation with contains() selector
        validation = (
            Validate(data=column_selector_test_data, label="contains() selector test")
            .col_vals_gt(columns=contains("cost"), value=5)
            .col_vals_in_set(
                columns=col("person_id"), set=["A123", "B456", "C789"]
            )  # Use specific string column
            .interrogate()
        )

        # Write and read back
        write_file(validation, str(filepath), keep_tbl=True, quiet=True)
        loaded_validation = read_file(str(filepath))

        # Verify column selectors are expanded correctly
        # First validation: contains("cost") -> cost_base, cost_extra (2 steps)
        # Second validation: col("person_id") -> person_id (1 step)
        assert len(loaded_validation.validation_info) == 3  # 2 + 1 columns

        # Get all column names from validation steps
        columns = [step.column for step in loaded_validation.validation_info]

        # First two steps should be for cost columns
        assert set(columns[:2]) == {"cost_base", "cost_extra"}

        # Last step should be for person_id
        assert columns[2] == "person_id"

        # Verify re-interrogation works
        reinterrogated = loaded_validation.interrogate()
        assert reinterrogated.n_passed(scalar=True) == validation.n_passed(scalar=True)


def test_matches_selector_write_read_file(column_selector_test_data) -> None:
    """Test matches() regex selector with write_file/read_file."""

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "matches_validation"

        # Create validation with matches() selector
        validation = (
            Validate(data=column_selector_test_data, label="matches() selector test")
            .col_vals_gt(columns=matches(r"^paid_\d{4}$"), value=10)  # paid_2021, paid_2022
            .col_vals_regex(columns=matches(r".*_code$"), pattern=r"^[A-Z]{3}$")  # location_code
            .interrogate()
        )

        # Write and read back
        write_file(validation, str(filepath), keep_tbl=True, quiet=True)
        loaded_validation = read_file(str(filepath))

        # Verify column selectors are expanded correctly
        # First validation: matches(r"^paid_\d{4}$") -> paid_2021, paid_2022 (2 steps)
        # Second validation: matches(r".*_code$") -> location_code (1 step)
        assert len(loaded_validation.validation_info) == 3  # 2 + 1 columns

        # Get all column names from validation steps
        columns = [step.column for step in loaded_validation.validation_info]

        # First two steps should be for paid columns
        assert set(columns[:2]) == {"paid_2021", "paid_2022"}

        # Last step should be for location_code
        assert columns[2] == "location_code"

        # Verify re-interrogation works
        reinterrogated = loaded_validation.interrogate()
        assert reinterrogated.n_passed(scalar=True) == validation.n_passed(scalar=True)


def test_everything_selector_write_read_file(column_selector_test_data) -> None:
    """Test everything() selector with write_file/read_file."""

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "everything_validation"

        # Create validation with everything() selector (using a suitable validation)
        validation = (
            Validate(data=column_selector_test_data, label="everything() selector test")
            .col_exists(columns=everything())
            .interrogate()
        )

        # Write and read back
        write_file(validation, str(filepath), keep_tbl=True, quiet=True)
        loaded_validation = read_file(str(filepath))

        # Verify column selector expands to all columns (each becomes separate step)
        expected_columns = list(column_selector_test_data.columns)
        assert len(loaded_validation.validation_info) == len(expected_columns)

        # Get all column names from validation steps
        columns = [step.column for step in loaded_validation.validation_info]
        assert set(columns) == set(expected_columns)

        # Verify re-interrogation works
        reinterrogated = loaded_validation.interrogate()
        assert reinterrogated.n_passed(scalar=True) == validation.n_passed(scalar=True)


def test_first_n_selector_write_read_file(column_selector_test_data) -> None:
    """Test first_n() selector with write_file/read_file."""

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "first_n_validation"

        # Create validation with first_n() selector
        validation = (
            Validate(data=column_selector_test_data, label="first_n() selector test")
            .col_vals_gt(
                columns=first_n(3), value=10
            )  # First 3 columns: paid_2021, paid_2022, revenue_total
            .col_exists(columns=first_n(2))  # First 2 columns: paid_2021, paid_2022
            .interrogate()
        )

        # Write and read back
        write_file(validation, str(filepath), keep_tbl=True, quiet=True)
        loaded_validation = read_file(str(filepath))

        # Verify column selectors are expanded correctly
        # First validation: first_n(3) -> 3 steps
        # Second validation: first_n(2) -> 2 steps
        assert len(loaded_validation.validation_info) == 5  # 3 + 2 columns

        # Get all column names from validation steps
        columns = [step.column for step in loaded_validation.validation_info]

        expected_first_3 = list(column_selector_test_data.columns[:3])
        expected_first_2 = list(column_selector_test_data.columns[:2])

        # First 3 steps should be for first_n(3)
        assert set(columns[:3]) == set(expected_first_3)

        # Last 2 steps should be for first_n(2)
        assert set(columns[3:]) == set(expected_first_2)

        # Verify re-interrogation works
        reinterrogated = loaded_validation.interrogate()
        assert reinterrogated.n_passed(scalar=True) == validation.n_passed(scalar=True)


def test_last_n_selector_write_read_file(column_selector_test_data) -> None:
    """Test last_n() selector with write_file/read_file."""

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "last_n_validation"

        # Create validation with last_n() selector
        validation = (
            Validate(data=column_selector_test_data, label="last_n() selector test")
            .col_exists(columns=last_n(3))  # Last 3 columns
            .col_vals_not_null(columns=last_n(2))  # Last 2 columns
            .interrogate()
        )

        # Write and read back
        write_file(validation, str(filepath), keep_tbl=True, quiet=True)
        loaded_validation = read_file(str(filepath))

        # Verify column selectors are expanded correctly
        # First validation: last_n(3) -> 3 steps
        # Second validation: last_n(2) -> 2 steps
        assert len(loaded_validation.validation_info) == 5  # 3 + 2 columns

        # Get all column names from validation steps
        columns = [step.column for step in loaded_validation.validation_info]

        expected_last_3 = list(column_selector_test_data.columns[-3:])
        expected_last_2 = list(column_selector_test_data.columns[-2:])

        # First 3 steps should be for last_n(3)
        assert set(columns[:3]) == set(expected_last_3)

        # Last 2 steps should be for last_n(2)
        assert set(columns[3:]) == set(expected_last_2)

        # Verify re-interrogation works
        reinterrogated = loaded_validation.interrogate()
        assert reinterrogated.n_passed(scalar=True) == validation.n_passed(scalar=True)


def test_selector_union_operator_write_read_file(column_selector_test_data) -> None:
    """Test union operator (|) for column selectors with write_file/read_file."""

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = Path(tmpdir) / "union_selector_validation"

        # Create validation with union of selectors
        validation = (
            Validate(data=column_selector_test_data, label="union selector test")
            # Union: starts_with("cost") OR starts_with("person") = cost_base, cost_extra, person_id
            .col_exists(columns=starts_with("cost") | starts_with("person"))
            .interrogate()
        )

        # Write and read back
        write_file(validation, str(filepath), keep_tbl=True, quiet=True)
        loaded_validation = read_file(str(filepath))

        # Verify column selectors are expanded correctly
        # Get all column names from validation steps
        columns = [step.column for step in loaded_validation.validation_info]

        # Should have steps for: cost_base, cost_extra, person_id
        expected_cols = {"cost_base", "cost_extra", "person_id"}
        assert set(columns) == expected_cols

        # Verify re-interrogation works
        reinterrogated = loaded_validation.interrogate()
        assert reinterrogated.n_passed(scalar=True) == validation.n_passed(scalar=True)


def test_column_selector_with_different_table_types() -> None:
    """Test column selectors work with different table types after serialization."""

    # Test with Polars
    polars_data = pl.DataFrame(
        {"start_value": [1, 2, 3], "end_value": [4, 5, 6], "middle_col": [7, 8, 9]}
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath_polars = Path(tmpdir) / "polars_selector_validation"

        validation_polars = (
            Validate(data=polars_data, label="Polars column selector test")
            .col_vals_gt(columns=starts_with("start"), value=0)
            .col_vals_lt(columns=ends_with("_value"), value=10)
            .interrogate()
        )

        # Write and read back
        write_file(validation_polars, str(filepath_polars), keep_tbl=True, quiet=True)
        loaded_polars = read_file(str(filepath_polars))

        # Verify selectors work correctly
        # First validation: starts_with("start") -> start_value (1 step)
        # Second validation: ends_with("_value") -> start_value, end_value (2 steps)
        assert len(loaded_polars.validation_info) == 3  # 1 + 2 columns

        columns = [step.column for step in loaded_polars.validation_info]

        # First step should be start_value
        assert columns[0] == "start_value"

        # Remaining steps should be for columns ending with "_value"
        assert set(columns[1:]) == {"start_value", "end_value"}

        # Verify re-interrogation works
        reinterrogated_polars = loaded_polars.interrogate()
        assert reinterrogated_polars.n_passed(scalar=True) == validation_polars.n_passed(
            scalar=True
        )


@pytest.mark.parametrize("fraction", ["0.015", "0.025", "0.125", "0.999"])
def test_threshold_notes_three_decimals(fraction) -> None:
    """Test that the note on local thresholds has the decimals of the thresholds in the header."""
    validation = (
        Validate(data=pl.DataFrame({"a": [1, 2]}))
        .col_vals_gt(columns="a", value=0, thresholds=float(fraction))
        .interrogate()
    )

    note = validation.validation_info[0].notes["local_thresholds"]
    assert note["text"] == f"Step-specific thresholds set: W: {fraction}"
    assert f"W</span>:{fraction}</span>" in note["markdown"]
    assert f">{fraction}<" in _create_thresholds_html(Thresholds(warning=float(fraction)), "en")


def test_threshold_notes_local_thresholds() -> None:
    """Test that local threshold notes appear when step-specific thresholds differ from global."""

    small_table = load_dataset(dataset="small_table")

    validation = (
        Validate(
            data=small_table,
            thresholds=Thresholds(warning=0.1, error=0.2, critical=0.3),
            locale="en",
        )
        .col_vals_gt(columns="a", value=5)  # Uses global thresholds
        .col_vals_between(
            columns="d", left=0, right=10000, thresholds=Thresholds(warning=0.05, error=0.15)
        )  # Local thresholds
        .interrogate()
    )

    html = validation.get_tabular_report()._repr_html_()

    # Check that local threshold note appears
    assert "Step-specific thresholds set with" in html

    # Check that the note includes W and E markers
    assert ">W<" in html
    assert ">E<" in html

    # Check that the values appear (English uses period as decimal separator)
    assert "0.05" in html
    assert "0.15" in html


def test_threshold_notes_reset_thresholds() -> None:
    """Test that threshold reset notes appear when thresholds are explicitly set to empty."""

    small_table = load_dataset(dataset="small_table")

    validation = (
        Validate(
            data=small_table,
            thresholds=Thresholds(warning=0.1, error=0.2, critical=0.3),
            locale="en",
        )
        .col_vals_gt(columns="a", value=5)  # Uses global thresholds
        .col_vals_not_null(columns="c", thresholds=Thresholds())  # Explicitly reset
        .interrogate()
    )

    html = validation.get_tabular_report()._repr_html_()

    # Check that threshold reset note appears
    assert "Global thresholds explicitly not used" in html


def test_threshold_notes_localization() -> None:
    """Test that threshold notes are properly localized."""

    small_table = load_dataset(dataset="small_table")

    # Test French locale
    validation_fr = (
        Validate(
            data=small_table,
            thresholds=Thresholds(warning=0.1, error=0.2, critical=0.3),
            locale="fr",
        )
        .col_vals_not_null(columns="c", thresholds=Thresholds())
        .interrogate()
    )

    html_fr = validation_fr.get_tabular_report()._repr_html_()
    assert "Seuils globaux explicitement non utilisés" in html_fr

    # Test German locale
    validation_de = (
        Validate(
            data=small_table,
            thresholds=Thresholds(warning=0.1, error=0.2, critical=0.3),
            locale="de",
        )
        .col_vals_not_null(columns="c", thresholds=Thresholds())
        .interrogate()
    )

    html_de = validation_de.get_tabular_report()._repr_html_()
    assert "Globale Schwellenwerte für diesen Schritt explizit nicht verwendet" in html_de


def test_threshold_notes_locale_number_formatting() -> None:
    """Test that threshold note values use locale-specific number formatting."""

    small_table = load_dataset(dataset="small_table")

    # Test German locale (uses comma as decimal separator)
    validation_de = (
        Validate(
            data=small_table,
            thresholds=Thresholds(warning=0.1, error=0.2, critical=0.3),
            locale="de",
        )
        .col_vals_between(
            columns="d", left=0, right=10000, thresholds=Thresholds(warning=0.05, error=0.15)
        )
        .interrogate()
    )

    html_de = validation_de.get_tabular_report()._repr_html_()

    # German uses comma as decimal separator
    assert "0,05" in html_de
    assert "0,15" in html_de

    # Test French locale (also uses comma as decimal separator)
    validation_fr = (
        Validate(
            data=small_table,
            thresholds=Thresholds(warning=0.1, error=0.2, critical=0.3),
            locale="fr",
        )
        .col_vals_between(
            columns="d", left=0, right=10000, thresholds=Thresholds(warning=0.25, error=0.5)
        )
        .interrogate()
    )

    html_fr = validation_fr.get_tabular_report()._repr_html_()

    # French uses comma as decimal separator
    assert "0,25" in html_fr
    assert "0,5" in html_fr


def test_threshold_notes_no_note_when_thresholds_match() -> None:
    """Test that no threshold note appears when step thresholds match global thresholds."""

    small_table = load_dataset(dataset="small_table")

    global_thresholds = Thresholds(warning=0.1, error=0.2, critical=0.3)

    validation = (
        Validate(
            data=small_table,
            thresholds=global_thresholds,
            locale="en",
        )
        .col_vals_gt(columns="a", value=5)  # Uses global thresholds
        .col_vals_between(
            columns="d", left=0, right=10000, thresholds=global_thresholds
        )  # Same as global
        .interrogate()
    )

    html = validation.get_tabular_report()._repr_html_()

    # No threshold notes should appear
    assert "Step-specific thresholds set with" not in html
    assert "Global thresholds explicitly not used" not in html


def test_config_footer_timings_and_notes() -> None:
    """Test footer timings and notes configuration options."""

    # Test default configuration includes selected fields
    config = PointblankConfig()
    assert config.report_incl_footer_timings is True
    assert config.report_incl_footer_notes is True

    # Test configuration with the two fields disabled
    config_no_footer_details = PointblankConfig(
        report_incl_header=True,
        report_incl_footer=True,
        report_incl_footer_timings=False,
        report_incl_footer_notes=False,
        preview_incl_header=True,
    )
    assert config_no_footer_details.report_incl_footer_timings is False
    assert config_no_footer_details.report_incl_footer_notes is False

    # Test string representation for inclusion of the fields
    str_repr = str(config)
    assert "report_incl_footer_timings=True" in str_repr
    assert "report_incl_footer_notes=True" in str_repr


def test_get_tabular_report_footer_timings_control() -> None:
    """Test that incl_footer_timings= parameter controls timing display in reports."""

    small_table = load_dataset(dataset="small_table")

    # Create validation with an error to trigger a note
    validation = (
        Validate(data=small_table, label="Test Validation")
        .col_vals_gt(columns="d", value=100)
        .col_vals_regex(columns="invalid_column", pattern=r"test")
        .interrogate()
    )

    # Test with default settings (timings should be present)
    html_with_timings = validation.get_tabular_report()._repr_html_()

    # Timing information is rendered with specific styling in _create_table_time_html
    assert "font-variant-numeric: tabular-nums" in html_with_timings
    assert "solid 1px #999999" in html_with_timings  # Part of timing badge styling

    # Test with timings disabled
    html_no_timings = validation.get_tabular_report(incl_footer_timings=False)._repr_html_()

    # When timings are disabled, there should be fewer timing-related style elements so
    # count occurrences to verify reduction
    timing_style_count_with = html_with_timings.count("font-variant-numeric: tabular-nums")
    timing_style_count_without = html_no_timings.count("font-variant-numeric: tabular-nums")

    assert timing_style_count_without < timing_style_count_with


def test_get_tabular_report_footer_notes_control() -> None:
    """Test that incl_footer_notes= parameter controls notes display in reports."""

    small_table = load_dataset(dataset="small_table")

    # Create validation with an error to trigger a note
    validation = (
        Validate(data=small_table, label="Test Validation")
        .col_vals_gt(columns="d", value=100)
        .col_vals_regex(columns="invalid_column", pattern=r"test")
        .interrogate()
    )

    # Test with default settings (notes should be present)
    html_with_notes = validation.get_tabular_report()._repr_html_()

    assert "<strong>Notes</strong>" in html_with_notes
    # Notes include step references with small caps formatting
    assert "font-variant: small-caps" in html_with_notes or "Step" in html_with_notes.lower()

    # Test with notes disabled
    html_no_notes = validation.get_tabular_report(incl_footer_notes=False)._repr_html_()

    assert "<strong>Notes</strong>" not in html_no_notes


def test_get_tabular_report_footer_controls_combined() -> None:
    """Test combinations of footer timing and notes controls."""

    small_table = load_dataset(dataset="small_table")

    validation = (
        Validate(data=small_table, label="Test Validation")
        .col_vals_gt(columns="d", value=100)
        .col_vals_regex(columns="invalid_column", pattern=r"test")
        .interrogate()
    )

    # Test with both timings and notes enabled (default)
    html_both = validation.get_tabular_report()._repr_html_()

    assert "font-variant-numeric: tabular-nums" in html_both
    assert "<strong>Notes</strong>" in html_both

    # Test with both disabled but footer still enabled
    html_neither = validation.get_tabular_report(
        incl_footer_timings=False, incl_footer_notes=False
    )._repr_html_()
    timing_count = html_neither.count("font-variant-numeric: tabular-nums")

    assert "<strong>Notes</strong>" not in html_neither
    assert timing_count < html_both.count("font-variant-numeric: tabular-nums")

    # Test with timings enabled, notes disabled
    html_timings_only = validation.get_tabular_report(incl_footer_notes=False)._repr_html_()

    assert "font-variant-numeric: tabular-nums" in html_timings_only
    assert "<strong>Notes</strong>" not in html_timings_only

    # Test with notes enabled, timings disabled
    html_notes_only = validation.get_tabular_report(incl_footer_timings=False)._repr_html_()

    assert "<strong>Notes</strong>" in html_notes_only


def test_get_tabular_report_extracts_control() -> None:
    """Test that incl_extracts= hides the EXT column and its CSV download buttons."""

    small_table = load_dataset(dataset="small_table")

    validation = Validate(data=small_table).col_vals_gt(columns="d", value=5000).interrogate()

    html_with_extracts = validation.get_tabular_report()._repr_html_()

    assert 'download="extract_0001.csv"' in html_with_extracts
    assert ">EXT<" in html_with_extracts

    html_no_extracts = validation.get_tabular_report(incl_extracts=False)._repr_html_()

    assert 'download="extract_0001.csv"' not in html_no_extracts
    assert "data:text/csv;base64" not in html_no_extracts
    assert ">EXT<" not in html_no_extracts

    # The report of a validation with no steps hides the column as well
    html_no_steps = Validate(data=small_table).get_tabular_report(incl_extracts=False)
    assert ">EXT<" not in html_no_steps._repr_html_()

    try:
        config(report_incl_extracts=False)
        html_global = validation.get_tabular_report()._repr_html_()
        assert ">EXT<" not in html_global

        # The method parameter overrides the global setting
        html_override = validation.get_tabular_report(incl_extracts=True)._repr_html_()
        assert 'download="extract_0001.csv"' in html_override
    finally:
        config()


def test_global_config_footer_controls() -> None:
    """Test that global config settings for footer controls work correctly."""

    small_table = load_dataset(dataset="small_table")

    validation = (
        Validate(data=small_table, label="Test Validation")
        .col_vals_gt(columns="d", value=100)
        .col_vals_regex(columns="invalid_column", pattern=r"test")
        .interrogate()
    )

    # Save original config
    original_config = PointblankConfig(
        report_incl_header=global_config.report_incl_header,
        report_incl_footer=global_config.report_incl_footer,
        report_incl_footer_timings=global_config.report_incl_footer_timings,
        report_incl_footer_notes=global_config.report_incl_footer_notes,
        preview_incl_header=global_config.preview_incl_header,
    )

    try:
        # Set global config to disable timings
        config(
            report_incl_header=True,
            report_incl_footer=True,
            report_incl_footer_timings=False,
            report_incl_footer_notes=True,
            preview_incl_header=True,
        )

        # Report should respect global config
        html = validation.get_tabular_report()._repr_html_()
        timing_count = html.count("font-variant-numeric: tabular-nums")
        assert "<strong>Notes</strong>" in html
        # Should have fewer timing elements
        assert timing_count < 3

        # Set global config to disable notes
        config(
            report_incl_header=True,
            report_incl_footer=True,
            report_incl_footer_timings=True,
            report_incl_footer_notes=False,
            preview_incl_header=True,
        )

        html = validation.get_tabular_report()._repr_html_()
        assert "font-variant-numeric: tabular-nums" in html
        assert "<strong>Notes</strong>" not in html

    finally:
        # Restore original config
        config(
            report_incl_header=original_config.report_incl_header,
            report_incl_footer=original_config.report_incl_footer,
            report_incl_footer_timings=original_config.report_incl_footer_timings,
            report_incl_footer_notes=original_config.report_incl_footer_notes,
            preview_incl_header=original_config.preview_incl_header,
        )


def test_footer_controls_override_global_config() -> None:
    """Test that method parameters override global config settings."""

    small_table = load_dataset(dataset="small_table")

    validation = (
        Validate(data=small_table, label="Test Validation")
        .col_vals_gt(columns="d", value=100)
        .col_vals_regex(columns="invalid_column", pattern=r"test")
        .interrogate()
    )

    # Save original config
    original_config = PointblankConfig(
        report_incl_header=global_config.report_incl_header,
        report_incl_footer=global_config.report_incl_footer,
        report_incl_footer_timings=global_config.report_incl_footer_timings,
        report_incl_footer_notes=global_config.report_incl_footer_notes,
        preview_incl_header=global_config.preview_incl_header,
    )

    try:
        # Set global config to disable both
        config(
            report_incl_header=True,
            report_incl_footer=True,
            report_incl_footer_timings=False,
            report_incl_footer_notes=False,
            preview_incl_header=True,
        )

        # Override with method parameters to enable both
        html = validation.get_tabular_report(
            incl_footer_timings=True, incl_footer_notes=True
        )._repr_html_()

        assert "font-variant-numeric: tabular-nums" in html
        assert "<strong>Notes</strong>" in html

    finally:
        # Restore original config
        config(
            report_incl_header=original_config.report_incl_header,
            report_incl_footer=original_config.report_incl_footer,
            report_incl_footer_timings=original_config.report_incl_footer_timings,
            report_incl_footer_notes=original_config.report_incl_footer_notes,
            preview_incl_header=original_config.preview_incl_header,
        )


@pytest.mark.parametrize("tbl_fixture", ["tbl_pd", "tbl_pl"])
def test_pct_null_parametrized(tbl_fixture, request) -> None:
    """Test col_pct_null() across different backends with simple custom data."""
    # Create simple test data with known null percentages
    if tbl_fixture == "tbl_pd":
        import pandas as pd

        tbl = pd.DataFrame({"a": [1, None, 3, None], "b": [None, None, 3, 4]})
    else:  # tbl_pl
        tbl = pl.DataFrame({"a": [1, None, 3, None], "b": [None, None, 3, 4]})

    # Test with 50% nulls - should pass
    validation = Validate(tbl).col_pct_null(columns="a", p=0.5).interrogate()

    validation.assert_passing()


def test_pct_null_simple() -> None:
    """Test col_pct_null() with simple data."""
    data = pl.DataFrame({"a": [1, None, 3, None], "b": [None, None, 3, 4]})
    validation = Validate(data).col_pct_null(columns=["a", "b"], p=0.5).interrogate()

    validation.assert_passing()
    validation.assert_below_threshold()

    info = validation.validation_info

    assert len(info) == 2


def test_pct_null_simple_fail() -> None:
    """Test col_pct_null() with simple data."""
    data = pl.DataFrame({"a": [1, None, 3, None], "b": [None, None, 3, 4]})
    validation = (
        Validate(data)
        .col_pct_null(columns=["a", "b"], p=0.1, tol=0.0001, thresholds=1)
        .interrogate()
    )

    with pytest.raises(AssertionError):
        validation.assert_passing()

    with pytest.raises(AssertionError):
        validation.assert_below_threshold()

    info = validation.validation_info

    assert len(info) == 2


def test_pct_null_simple_report() -> None:
    """Test col_pct_null() with simple data."""
    data = pl.DataFrame({"a": [1, None, 3, None], "b": [None, None, 3, 4]})
    validation = (
        Validate(data)
        .col_pct_null(columns=["a", "b"], p=0.1, tol=0.0001, thresholds=1)
        .interrogate()
    )

    validation.get_tabular_report()


def test_pct_null_exact_match_with_tol() -> None:
    """Should pass if pct null matches exactly, even with tol."""
    data = pl.DataFrame({"a": [None, 1, 2, 3]})  # 25% nulls
    validation = Validate(data).col_pct_null(columns=["a"], p=0.25, tol=0.0).interrogate()
    validation.assert_passing()


def test_pct_null_within_tol_pass() -> None:
    """Should pass if pct null is within tolerance margin."""
    data = pl.DataFrame({"a": [None, None, 1, 2]})  # 50% nulls

    # Allow tolerance of 0.1 around 0.4 -> [0.3, 0.5]
    validation = Validate(data).col_pct_null(columns=["a"], p=0.4, tol=0.1).interrogate()
    validation.assert_passing()


def test_pct_null_outside_tol_fail(half_null_ser: pl.Series) -> None:
    """Should fail if pct null is outside tolerance margin."""
    data = pl.DataFrame({"a": half_null_ser})  # 50% nulls
    validation = Validate(data).col_pct_null(columns=["a"], p=0.4, tol=0.05).interrogate()

    with pytest.raises(AssertionError):
        validation.assert_passing()


def test_pct_null_lower_bound_edge() -> None:
    """Should pass exactly at lower bound of tolerance range."""
    data = pl.DataFrame({"a": [None, None, 1, 2]})  # 50% nulls

    # Expect 0.55 ± 0.05 => [0.5, 0.6]
    validation = Validate(data).col_pct_null(columns=["a"], p=0.55, tol=0.0).interrogate()
    validation.assert_passing()


def test_pct_null_upper_bound_edge() -> None:
    """Should pass exactly at upper bound of tolerance range."""
    data = pl.DataFrame({"a": [None, 1, 2, 3]})  # 25% nulls

    # Expect 0.2 ± 0.05 => [0.15, 0.25]
    validation = Validate(data).col_pct_null(columns=["a"], p=0.2, tol=0.05).interrogate()
    validation.assert_passing()


def test_pct_null_multiple_columns_with_tol() -> None:
    """Should check multiple columns with tolerance."""
    data = pl.DataFrame(
        {
            "a": [None, None, 1, 2],  # 50%
            "b": [1, None, 2, None],  # 50%
            "c": [1, 2, 3, 4],  # 0%
        }
    )
    validation = Validate(data).col_pct_null(columns=["a", "b", "c"], p=0.5, tol=0.01).interrogate()

    # "a" and "b" should pass, "c" should fail
    with pytest.raises(AssertionError):
        validation.assert_passing()


def test_pct_null_low_tol(half_null_ser: pl.Series) -> None:
    """Tolerance is subject to rounding, and always relative to the total dataset."""
    data = pl.DataFrame({"a": [None, None, 2, 3]})  # 50% null
    validation = Validate(data).col_pct_null(columns=["a"], p=0.501, tol=0.0).interrogate()
    validation.assert_passing()  # the reason this passes is because of rounding

    data = pl.DataFrame({"a": half_null_ser})
    validation = Validate(data).col_pct_null(columns=["a"], p=0.501, tol=0.0).interrogate()
    with pytest.raises(AssertionError):
        validation.assert_passing()  # now fails because no rounding issues


def test_pct_null_high_tol_always_pass() -> None:
    """Large tolerance should allow big differences."""
    data = pl.DataFrame({"a": [None, None, None, 1]})  # 75% null
    validation = Validate(data).col_pct_null(columns=["a"], p=0.25, tol=10).interrogate()
    validation.assert_passing()


def test_col_pct_null_with_tuple_tolerance() -> None:
    """Test col_pct_null with asymmetric tuple tolerance."""
    data = pl.DataFrame(
        {
            "a": [1, 2, None, None, 5, 6, 7, 8, 9, 10],  # 20% null
            "b": [None, None, None, None, None, 6, 7, 8, 9, 10],  # 50% null
        }
    )

    # 20% null, expecting 20% with -5%/+10% tolerance (range: 15%-30%)
    validation = Validate(data=data).col_pct_null(columns="a", p=0.2, tol=(0.05, 0.1)).interrogate()

    assert validation.n_passed(i=1, scalar=True) == 1


def test_col_pct_null_with_absolute_tuple_tolerance() -> None:
    """Test col_pct_null with asymmetric absolute tuple tolerance."""
    data = pl.DataFrame(
        {
            "a": [1, 2, None, None, 5, 6, 7, 8, 9, 10],  # 20% null (2 nulls)
        }
    )
    validation = (
        Validate(data=data)
        .col_pct_null(columns="a", p=0.1, tol=(0, 2))  # Expect 1, allow +0/-2
        .interrogate()
    )

    # 2 nulls actual, expecting 1, allowed range is 1-3
    assert validation.n_passed(i=1, scalar=True) == 1


def test_col_pct_null_with_narwhals_selector() -> None:
    """Test col_pct_null with Narwhals selector."""
    data = pl.DataFrame(
        {
            "a": [1, 2, None, 4, None],
            "b": [None, None, 3, 4, 5],
        }
    )
    validation = (
        Validate(data=data).col_pct_null(columns=ncs.numeric(), p=0.4, tol=0.1).interrogate()
    )

    # Should create steps for columns a and b
    assert len(validation.validation_info) == 2


def test_col_pct_null_text_generation() -> None:
    """Test col_pct_null text generation with different tolerance formats."""
    # Tuple tolerance with absolute integer bounds
    value = {
        "p": 0.5,
        "bound_finder": type("BoundFinder", (), {"keywords": {"tol": (2, 3)}})(),
    }
    text = _create_text_col_pct_null(
        lang="en", column="test_col", value=value, for_failure=False, n_rows=10
    )

    assert isinstance(text, str)
    assert len(text) > 0

    # Tuple tolerance with relative float bounds
    value = {
        "p": 0.5,
        "bound_finder": type("BoundFinder", (), {"keywords": {"tol": (0.1, 0.2)}})(),
    }
    text = _create_text_col_pct_null(lang="en", column="test_col", value=value, for_failure=False)

    assert isinstance(text, str)

    # Symmetric absolute tolerance with n_rows
    value = {
        "p": 0.3,
        "bound_finder": type("BoundFinder", (), {"keywords": {"tol": 5}})(),
    }
    text = _create_text_col_pct_null(
        lang="en", column="test_col", value=value, for_failure=False, n_rows=20
    )

    assert isinstance(text, str)

    # Asymmetric absolute tolerance without n_rows (fallback path)
    value = {
        "p": 0.5,
        "bound_finder": type("BoundFinder", (), {"keywords": {"tol": (3, 5)}})(),
    }
    text = _create_text_col_pct_null(
        lang="en", column="test_col", value=value, for_failure=False, n_rows=None
    )

    assert isinstance(text, str)

    # Single value absolute tolerance without n_rows
    value = {
        "p": 0.5,
        "bound_finder": type("BoundFinder", (), {"keywords": {"tol": 10}})(),
    }
    text = _create_text_col_pct_null(
        lang="en", column="test_col", value=value, for_failure=False, n_rows=None
    )

    assert isinstance(text, str)


# =============================================================================
# Tests for aggregate validation step reports (col_sum_*, col_avg_*, col_sd_*)
# =============================================================================


@pytest.mark.parametrize("tbl_type", ["polars", "pandas"])
def test_aggregate_step_report_col_sum(tbl_type) -> None:
    """Test that `get_step_report()` works for col_sum_* validations."""

    small_table = load_dataset(dataset="small_table", tbl_type=tbl_type)

    # Test col_sum_gt(): passing case
    validation_pass = Validate(small_table).col_sum_gt(columns="a", value=10).interrogate()
    report_pass = validation_pass.get_step_report(i=1)

    assert report_pass is not None
    assert isinstance(report_pass, GT.GT)

    html_pass = report_pass.as_raw_html()

    assert "ACTUAL" in html_pass
    assert "EXPECTED" in html_pass
    assert "satisfies the condition" in html_pass

    # Test col_sum_lt - failing case
    validation_fail = Validate(small_table).col_sum_lt(columns="a", value=1).interrogate()
    report_fail = validation_fail.get_step_report(i=1)

    assert report_fail is not None
    assert isinstance(report_fail, GT.GT)

    html_fail = report_fail.as_raw_html()

    assert "does not satisfy the condition" in html_fail


@pytest.mark.parametrize("tbl_type", ["polars", "pandas"])
def test_aggregate_step_report_col_avg(tbl_type) -> None:
    """Test that `get_step_report()` works for col_avg_* validations."""

    small_table = load_dataset(dataset="small_table", tbl_type=tbl_type)

    # Test col_avg_gt(): passing case (average of 'a' is ~3.14)
    validation_pass = Validate(small_table).col_avg_gt(columns="a", value=1).interrogate()
    report_pass = validation_pass.get_step_report(i=1)

    assert report_pass is not None
    assert isinstance(report_pass, GT.GT)

    html_pass = report_pass.as_raw_html()

    assert "ACTUAL" in html_pass
    assert "satisfies the condition" in html_pass

    # Test col_avg_eq with tolerance - passing case
    validation_tol = Validate(small_table).col_avg_eq(columns="a", value=3.1, tol=0.5).interrogate()
    report_tol = validation_tol.get_step_report(i=1)

    assert report_tol is not None
    assert isinstance(report_tol, GT.GT)

    html_tol = report_tol.as_raw_html()

    assert "TOL" in html_tol


@pytest.mark.parametrize(
    "tol, expected",
    [
        (0.1, "±10%"),
        (2, "±2"),
        ((0.05, 3), "(-5%, +3)"),
        ((0.25, 0.5), "(-25%, +50%)"),
    ],
)
def test_aggregate_step_report_tolerance_text(tol, expected) -> None:
    """A tolerance below 1 is a fraction of the target, so it's shown as a percentage."""

    small_table = load_dataset(dataset="small_table", tbl_type="polars")

    validation = Validate(small_table).col_sum_eq(columns="a", value=40, tol=tol).interrogate()
    html = validation.get_step_report(i=1).as_raw_html()

    assert expected in html


@pytest.mark.parametrize("tbl_type", ["polars", "pandas"])
def test_aggregate_step_report_col_sd(tbl_type) -> None:
    """Test that `get_step_report()` works for col_sd_* validations."""

    small_table = load_dataset(dataset="small_table", tbl_type=tbl_type)

    # Test col_sd_gt(): passing case
    validation_pass = Validate(small_table).col_sd_gt(columns="a", value=0.1).interrogate()
    report_pass = validation_pass.get_step_report(i=1)

    assert report_pass is not None
    assert isinstance(report_pass, GT.GT)

    html_pass = report_pass.as_raw_html()

    assert "ACTUAL" in html_pass
    assert "satisfies the condition" in html_pass


@pytest.mark.parametrize("tbl_type", ["polars", "pandas"])
def test_aggregate_step_report_all_operators(tbl_type) -> None:
    """Test that all aggregate operators (eq, gt, ge, lt, le) produce valid step reports."""

    small_table = load_dataset(dataset="small_table", tbl_type=tbl_type)

    # Build validation with all operator types
    validation = (
        Validate(small_table)
        .col_sum_eq(columns="a", value=22)
        .col_sum_gt(columns="a", value=10)
        .col_sum_ge(columns="a", value=22)
        .col_sum_lt(columns="a", value=100)
        .col_sum_le(columns="a", value=22)
        .col_avg_eq(columns="a", value=3.14, tol=0.1)
        .col_avg_gt(columns="a", value=1)
        .col_avg_ge(columns="a", value=3)
        .col_avg_lt(columns="a", value=10)
        .col_avg_le(columns="a", value=5)
        .col_sd_eq(columns="a", value=1.5, tol=0.5)
        .col_sd_gt(columns="a", value=0.1)
        .col_sd_ge(columns="a", value=1)
        .col_sd_lt(columns="a", value=10)
        .col_sd_le(columns="a", value=5)
        .interrogate()
    )

    # Verify all 15 steps produce valid GT reports
    for i in range(1, 16):
        report = validation.get_step_report(i=i)

        assert report is not None
        assert isinstance(report, GT.GT)


def test_aggregate_step_report_difference_column() -> None:
    """Test that the DIFFERENCE column shows correct values in aggregate step reports."""

    df = pl.DataFrame({"value": [10, 20, 30]})  # sum=60, avg=20, sd~=10

    # Test with tolerance - should show difference
    validation = Validate(df).col_sum_eq(columns="value", value=50, tol=15).interrogate()
    report = validation.get_step_report(i=1)
    html = report.as_raw_html()

    assert "DIFFERENCE" in html

    # Test without tolerance - difference should be blank or N/A
    validation_no_tol = Validate(df).col_sum_gt(columns="value", value=50).interrogate()
    report_no_tol = validation_no_tol.get_step_report(i=1)
    html_no_tol = report_no_tol.as_raw_html()

    assert "ACTUAL" in html_no_tol


def test_aggregate_step_report_status_indicators() -> None:
    """Test that status indicators (checkmark/cross) appear correctly in aggregate step reports."""

    df = pl.DataFrame({"value": [10, 20, 30]})  # sum=60

    # Passing case: should have checkmark
    validation_pass = Validate(df).col_sum_gt(columns="value", value=50).interrogate()
    html_pass = validation_pass.get_step_report(i=1).as_raw_html()

    # Check for success indicator (checkmark character)
    assert "✓" in html_pass

    # Failing case: should have cross mark
    validation_fail = Validate(df).col_sum_lt(columns="value", value=50).interrogate()
    html_fail = validation_fail.get_step_report(i=1).as_raw_html()

    # Check for failure indicator (cross character)
    assert "✗" in html_fail


def test_aggregate_step_report_custom_header() -> None:
    """Test that custom headers work with aggregate step reports."""

    df = pl.DataFrame({"value": [10, 20, 30]})

    validation = Validate(df).col_sum_gt(columns="value", value=50).interrogate()

    # Test with custom header text
    report_custom = validation.get_step_report(i=1, header="Custom Aggregate Report")

    assert isinstance(report_custom, GT.GT)

    html_custom = report_custom.as_raw_html()

    assert "Custom Aggregate Report" in html_custom

    # Test with header=None (no header)
    report_no_header = validation.get_step_report(i=1, header=None)

    assert isinstance(report_no_header, GT.GT)


# =============================================================================
# Tests for table-level step reports (col_exists(), row_count_match(), etc.)
# =============================================================================


def _table_level_validation(tbl_type: str = "polars", passing: bool = True) -> Validate:
    """A validation with each table-level step type, all passing or all failing."""

    tbl = load_dataset(dataset="small_table", tbl_type=tbl_type)

    return (
        Validate(tbl)
        .col_exists(columns="a" if passing else "dat_time")
        .row_count_match(count=13 if passing else 20)
        .col_count_match(count=8 if passing else 5)
        .col_pct_null(columns="c", p=2 / 13 if passing else 0.5)
        .col_pct_missing(
            columns="c", missing=MissingSpec(reasons={}), max_pct=0.2 if passing else 0.1
        )
        .data_freshness(
            column="date_time",
            max_age="30 days" if passing else "6 hours",
            reference_time="2016-01-31 00:00:00",
        )
        .specially(expr=lambda df: [True, passing, True])
        .interrogate()
    )


@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "duckdb"])
@pytest.mark.parametrize("passing", [True, False])
def test_table_level_step_reports(tbl_type, passing) -> None:
    """Test that every table-level step type produces a step report."""

    validation = _table_level_validation(tbl_type=tbl_type, passing=passing)

    for step in validation.validation_info:
        assert step.all_passed is passing

        report = validation.get_step_report(i=step.i)

        assert isinstance(report, GT.GT), step.assertion_type

        html = report.as_raw_html()

        # The report has the same fixed width as the `col_schema_match()` step reports
        col_widths = re.findall(r'<col style="width:(\d+)px;"/>', html)
        assert sum(int(width) for width in col_widths) == 900

        if step.assertion_type == "specially":
            # A `specially()` step can have many test units, so they're counted
            assert ("ALL PASSED" in html) is passing
            assert ("TEST UNIT FAILURES" in html) is not passing
        else:
            # The other steps have a single test unit, so the outcome is stated instead
            assert ("The table satisfies the condition." in html) is passing
            assert ("The table does not satisfy the condition." in html) is not passing
            assert "TEST UNIT" not in html


def test_table_level_step_report_contents() -> None:
    """Test the measured and expected values shown in table-level step reports."""

    from html import unescape

    validation = _table_level_validation(passing=False)

    def cells(i: int) -> list[str]:
        html = validation.get_step_report(i=i).as_raw_html()
        return re.findall(r'<td [^>]*class="gt_row[^"]*"[^>]*>(.*?)</td>', html, flags=re.S)

    def header(i: int) -> str:
        html = validation.get_step_report(i=i).as_raw_html()
        return unescape(re.search(r"ASSERTION.*?</code></span>", html, re.S).group())

    # col_exists(): the column is missing, and the closest match is suggested
    assert "EXISTS(dat_time)" in header(1)
    assert [c.strip() for c in cells(1)[:4]] == ["dat_time", "—", "8", "date_time"]

    # row_count_match(): actual, expected, tolerance, and difference
    assert "ROWS = 20" in header(2)
    assert [c.strip() for c in cells(2)[:4]] == ["13", "20", "—", "-7"]

    # col_count_match(): actual, expected, and difference
    assert "COLUMNS = 5" in header(3)
    assert [c.strip() for c in cells(3)[:3]] == ["8", "5", "+3"]

    # col_pct_null(): nulls, rows, actual and expected percentages, allowed number of nulls
    assert "PCT_NULL(c) = 50%" in header(4)
    assert [c.strip() for c in cells(4)[:5]] == ["2", "13", "15.38%", "50%", "6"]

    # col_pct_missing(): missing values, rows, actual and maximum percentages
    assert "PCT_MISSING(c) ≤ 10%" in header(5)
    assert [c.strip() for c in cells(5)[:4]] == ["2", "13", "15.38%", "10%"]

    # data_freshness(): most recent datetime, reference time, age, maximum age
    assert "AGE(MAX(date_time)) ≤ 6.0h" in header(6)
    assert [c.strip() for c in cells(6)[:4]] == [
        "2016-01-30 11:23:00",
        "2016-01-31 00:00:00",
        "12.6h",
        "6.0h",
    ]

    # specially(): test units, passed, failed
    assert "SPECIALLY(expr)" in header(7)
    assert [c.strip() for c in cells(7)[:3]] == ["3", "2", "1"]


def test_table_level_step_report_variants() -> None:
    """Test tolerance, inverse, filtered, and named-function variants of table-level reports."""

    def check_rows(df):
        return True

    validation = (
        Validate(pl.DataFrame({"a": [1, None, 3], "b": [-99, -98, 1]}))
        .row_count_match(count=4, tol=(2, 1))
        .row_count_match(count=3, tol=1)
        .row_count_match(count=3, inverse=True)
        .col_count_match(count=3, inverse=True)
        .col_pct_missing(
            columns="b",
            missing=MissingSpec(reasons={-99: "refused", -98: "dont_know"}),
            max_pct=0.5,
            reason="refused",
        )
        .col_exists(columns="a")
        .specially(expr=check_rows)
        .interrogate()
    )

    html = [validation.get_step_report(i=i).as_raw_html() for i in range(1, 8)]

    assert "(-2, +1)" in html[0]
    assert "±1" in html[1]
    assert "ROWS &ne; 3" in html[2]
    assert "COLUMNS &ne; 3" in html[3]
    assert "reason=&#x27;refused&#x27;" in html[4] or "reason='refused'" in html[4]

    # The legend of missing-value codes is appended to the col_pct_missing() report
    assert "refused" in html[4] and "dont_know" in html[4]

    # A column that's present shows its position and no closest-match column
    assert "POSITION" in html[5]
    assert "CLOSEST MATCH" not in html[5]

    # A column name that differs only in case is matched case-insensitively
    html_case = (
        (Validate(pl.DataFrame({"a": [1]})).col_exists(columns="A").interrogate())
        .get_step_report(i=1)
        .as_raw_html()
    )

    assert "CLOSEST MATCH" in html_case
    assert re.search(r'headers="pb_step_tbl-closest_match"[^>]*>a</td>', html_case)

    assert "SPECIALLY(check_rows)" in html[6]


def test_table_level_step_report_escapes_column_names() -> None:
    """Test that column names with Markdown/HTML characters are shown literally."""

    name = "*x*_<b>y</b>"

    validation = (
        Validate(pl.DataFrame({name: [1, None]}))
        .col_exists(columns=name)
        .col_pct_null(columns=name, p=0.5)
        .interrogate()
    )

    for i in (1, 2):
        html = validation.get_step_report(i=i).as_raw_html()

        assert "*x*_&lt;b&gt;y&lt;/b&gt;" in html
        assert "<b>y</b>" not in html
        assert "<em>x</em>" not in html


def test_table_level_step_report_header_options() -> None:
    """Test custom headers, no header, and translated text in table-level step reports."""

    validation = (
        Validate(pl.DataFrame({"a": [1, 2]}), lang="fr")
        .row_count_match(count=2)
        .col_count_match(count=2)
        .interrogate()
    )

    html_default = validation.get_step_report(i=1).as_raw_html()

    assert "Rapport pour l'étape de validation 1" in html_default
    assert "La table satisfait la condition." in html_default

    html_custom = validation.get_step_report(i=2, header="Custom: {title}").as_raw_html()

    assert "Custom: Rapport pour l'étape de validation 2" in html_custom
    assert "ASSERTION" not in html_custom

    html_no_header = validation.get_step_report(i=2, header=None).as_raw_html()

    assert "Rapport pour" not in html_no_header
    assert "ACTUAL" in html_no_header


def test_table_level_step_report_empty_table() -> None:
    """Test table-level step reports for a table with no rows."""

    tbl = pl.DataFrame({"a": pl.Series([], dtype=pl.Int64), "d": pl.Series([], dtype=pl.Datetime)})

    validation = (
        Validate(tbl)
        .row_count_match(count=0)
        .col_count_match(count=2)
        .col_exists(columns="a")
        .data_freshness(column="d", max_age="1 day")
        .interrogate()
    )

    for step in validation.validation_info:
        assert isinstance(validation.get_step_report(i=step.i), GT.GT), step.assertion_type

    # With no datetime values, the most recent datetime and age are blank
    html_freshness = validation.get_step_report(i=4).as_raw_html()

    assert html_freshness.count("—") >= 2


@pytest.mark.parametrize("passing", [True, False])
def test_step_report_title_status_mark(passing) -> None:
    """Test that the step report title has a check mark (passing) or a cross mark (failing)."""

    # The failing table has a duplicate row
    tbl = pl.DataFrame({"a": [1, 2, 3 if passing else 2]})

    validation = (
        Validate(tbl)
        .col_vals_gt(columns="a", value=0 if passing else 1)
        .rows_distinct()
        .col_exists(columns="a" if passing else "z")
        .tbl_match(tbl_compare=tbl if passing else tbl.head(2))
        .interrogate()
    )

    for step in validation.validation_info:
        assert step.all_passed is passing, step.assertion_type

        title = validation.get_step_report(i=step.i).as_raw_html().split("ASSERTION")[0]

        assert ("&check;" in title) is passing, step.assertion_type
        assert ("&cross;" in title) is not passing, step.assertion_type


@pytest.mark.parametrize("passing", [True, False])
def test_rows_distinct_step_report_assertion(passing) -> None:
    """Test that the `rows_distinct()` step report shows the assertion after `ASSERTION`."""

    tbl = pl.DataFrame({"a": [1, 2, 3 if passing else 2]})

    html = Validate(tbl).rows_distinct().interrogate().get_step_report(i=1).as_raw_html()

    assert re.search(r"ASSERTION <span[^>]*><code[^>]*><code[^>]*>All rows are distinct", html)


@pytest.mark.parametrize("header", [":default:", None])
def test_tbl_match_step_report_fixed_width(header) -> None:
    """Test that `tbl_match()` and `tbl_reconcile()` step reports have a fixed width."""

    tbl = pl.DataFrame({"k": ["x", "y"], "a": [1, 2]})

    validation = (
        Validate(tbl)
        .tbl_match(tbl_compare=tbl)
        .tbl_reconcile(tbl_compare=tbl, keys="k", measures="a")
        .interrogate()
    )

    for step in validation.validation_info:
        html = validation.get_step_report(i=step.i, header=header).as_raw_html()

        table_style = re.search(r"\.gt_table \{([^}]*)\}", html).group(1)

        # (the width is set with a CSS variable)
        assert "width: var(--gt-table-width, auto)" in table_style
        assert "--gt-table-width: 900px;" in html


def _step_report_text(validation, i: int = 1) -> str:
    """Get the text of a step report, with HTML tags removed and whitespace collapsed."""

    html = validation.get_step_report(i=i).as_raw_html()

    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))


def test_step_report_extract_text_spacing() -> None:
    """Test that the extract text has no space before its colon (with or without the red note)."""

    tbl = pl.DataFrame({"a": [1, 2, 3], "b": [1, None, 3]})

    # With the note on the failures in red (the target column is in the extract)
    html = Validate(tbl).col_vals_gt("a", 1).interrogate().get_step_report(i=1).as_raw_html()

    assert "ROW" in html
    assert "</span>):</div>" in html
    assert "NOT SHOWN" not in html

    # Without the note (no target column)
    html = Validate(tbl).rows_complete().interrogate().get_step_report(i=1).as_raw_html()

    assert "ROW:</div>" in html
    assert "ROW :" not in html


def test_step_report_singular_text() -> None:
    """Test that step reports use singular forms for a single test unit or extracted row."""

    tbl = pl.DataFrame({"a": [5]})

    def check_tbl(df):
        return True

    # A single passing test unit, with and without a column
    assert "1 TEST UNIT PASSED IN COLUMN 1 " in _step_report_text(
        Validate(tbl).col_vals_gt("a", 1).interrogate()
    )
    assert "1 TEST UNIT PASSED " in _step_report_text(Validate(tbl).rows_distinct().interrogate())
    assert "1 TEST UNIT PASSED " in _step_report_text(
        Validate(tbl).specially(check_tbl).interrogate()
    )

    # Multiple passing test units keep the plural form
    assert "2 TEST UNITS ALL PASSED IN COLUMN 1 " in _step_report_text(
        Validate(pl.DataFrame({"a": [5, 6]})).col_vals_gt("a", 1).interrogate()
    )

    # A single extracted row
    text = _step_report_text(Validate(pl.DataFrame({"a": [5, None]})).rows_complete().interrogate())

    assert "EXTRACT OF 1 ROW:" in text
    assert "ALL 1 ROWS" not in text

    # Other languages also get the singular form
    assert "1 UNITÉ DE TEST RÉUSSIE DANS LA COLONNE 1 " in _step_report_text(
        Validate(tbl, lang="fr").col_vals_gt("a", 1).interrogate()
    )


def test_col_missing_consistent_step_report_text() -> None:
    """Test that `col_missing_consistent()` step reports don't give a list as a column position."""

    spec = MissingSpec(reasons={-99: "refused", -98: "na"})

    for m, n in [([1, -98], [1, 2]), ([1, -98], [1, -98])]:
        text = _step_report_text(
            Validate(pl.DataFrame({"m": m, "n": n}))
            .col_missing_consistent(["m", "n"], missing=spec, when_reason="na")
            .interrogate()
        )

        assert "[1, 2]" not in text
        assert "IN COLUMN" not in text
        assert "TEST UNIT" in text


def test_conjointly_step_report_assertion() -> None:
    """Test that `conjointly()` step reports name each of the expressions in the assertion."""

    tbl = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})

    def a_gt_1(df):
        return pl.col("a") > 1

    text = _step_report_text(
        Validate(tbl).conjointly(a_gt_1, lambda df: pl.col("b") < 6).interrogate()
    )

    assert "ASSERTION CONJOINTLY(a_gt_1, expr_2) " in text
    assert "conjointly" not in text

    # Lambdas given to `specially()` are named in the same way
    text = _step_report_text(Validate(tbl).specially(lambda df: True).interrogate())

    assert "SPECIALLY(expr)" in text


# =============================================================================
# data_freshness() tests
# =============================================================================


def test_data_freshness_recent_data() -> None:
    """Test that data_freshness() passes when data is within max_age."""
    df = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "updated_at": [
                datetime.datetime.now() - datetime.timedelta(hours=1),
                datetime.datetime.now() - datetime.timedelta(hours=12),
                datetime.datetime.now() - datetime.timedelta(hours=20),
            ],
        }
    )

    validation = Validate(df).data_freshness(column="updated_at", max_age="24 hours").interrogate()

    assert validation.n_passed(i=1, scalar=True) == 1
    assert validation.n_failed(i=1, scalar=True) == 0


def test_data_freshness_stale_data() -> None:
    """Test that data_freshness() fails when data exceeds max_age."""
    df = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "updated_at": [
                datetime.datetime.now() - datetime.timedelta(hours=48),
                datetime.datetime.now() - datetime.timedelta(hours=50),
                datetime.datetime.now() - datetime.timedelta(hours=72),
            ],
        }
    )

    validation = Validate(df).data_freshness(column="updated_at", max_age="24 hours").interrogate()

    assert validation.n_passed(i=1, scalar=True) == 0
    assert validation.n_failed(i=1, scalar=True) == 1


def test_data_freshness_various_time_units() -> None:
    """Test data_freshness() with various time unit formats."""
    df = pl.DataFrame({"updated_at": [datetime.datetime.now() - datetime.timedelta(hours=1)]})

    # Test different time units
    time_specs = [
        ("30 minutes", False),  # 1 hour old > 30 mins -> fail
        ("2 hours", True),  # 1 hour old < 2 hours -> pass
        ("1 day", True),  # 1 hour old < 1 day -> pass
        ("1 week", True),  # 1 hour old < 1 week -> pass
        ("90 seconds", False),  # 1 hour old > 90 seconds -> fail
    ]

    for max_age, should_pass in time_specs:
        validation = Validate(df).data_freshness(column="updated_at", max_age=max_age).interrogate()
        expected_passed = 1 if should_pass else 0

        assert validation.n_passed(i=1, scalar=True) == expected_passed, (
            f"Failed for max_age='{max_age}', expected pass={should_pass}"
        )


@pytest.mark.parametrize("tbl_type", ["polars", "polars_lazy", "pandas", "pyarrow", "duckdb"])
def test_data_freshness_date_column(tbl_type) -> None:
    """Test that data_freshness() takes a date as midnight at the start of that day."""
    data = pl.DataFrame({"d": [datetime.date(2025, 1, 1), None, datetime.date(2024, 12, 30)]})
    if tbl_type == "polars":
        tbl = data
    elif tbl_type == "polars_lazy":
        tbl = data.lazy()
    elif tbl_type == "pandas":
        tbl = data.to_pandas()
    elif tbl_type == "pyarrow":
        tbl = data.to_arrow()
    else:
        tbl = ibis.memtable(data)

    validation = (
        Validate(tbl)
        .data_freshness(column="d", max_age="1 day", reference_time="2025-01-01T05:00:00")
        .data_freshness(column="d", max_age="1 day", reference_time="2025-01-02T05:00:00")
        .data_freshness(column="d", max_age="1 day", reference_time="2024-12-31T05:00:00")
        .data_freshness(
            column="d",
            max_age="6 hours",
            reference_time="2025-01-01T10:00:00+00:00",
            timezone="America/New_York",
        )
        .interrogate()
    )

    assert validation.n_passed() == {1: 1, 2: 0, 3: 0, 4: 1}
    assert [step.val_info["age"] for step in validation.validation_info] == [
        datetime.timedelta(hours=5),
        datetime.timedelta(days=1, hours=5),
        datetime.timedelta(hours=-19),
        datetime.timedelta(hours=5),
    ]
    assert "age: 5.0h" in validation.validation_info[0].notes["freshness_details"]["text"]


def test_data_freshness_text_over_a_week() -> None:
    """Test that a time of over a week isn't rounded to weeks in the text of the step."""
    df = pl.DataFrame({"ts": [datetime.datetime(2025, 1, 1)]})

    validation = (
        Validate(df)
        .data_freshness(
            column="ts", max_age="10 days", reference_time="2025-01-12T00:00:00", brief=True
        )
        .interrogate()
    )

    step = validation.validation_info[0]
    assert not step.all_passed
    assert "(age: 11d, max allowed: 10d)" in step.notes["freshness_details"]["text"]
    assert "10d" in step.autobrief


def test_data_freshness_timedelta_input() -> None:
    """Test that data_freshness() accepts timedelta objects for max_age."""
    df = pl.DataFrame({"updated_at": [datetime.datetime.now() - datetime.timedelta(hours=5)]})

    validation = (
        Validate(df)
        .data_freshness(column="updated_at", max_age=datetime.timedelta(hours=12))
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1


def test_data_freshness_invalid_max_age() -> None:
    """Test that data_freshness() raises an error with an invalid max_age format."""
    df = pl.DataFrame({"updated_at": [datetime.datetime.now()]})

    with pytest.raises(ValueError, match="Invalid max_age format"):
        Validate(df).data_freshness(column="updated_at", max_age="invalid")


def test_data_freshness_invalid_time_unit() -> None:
    """Test that data_freshness() raises an error with unknown time units."""
    df = pl.DataFrame({"updated_at": [datetime.datetime.now()]})

    with pytest.raises(ValueError, match="Unknown time unit"):
        Validate(df).data_freshness(column="updated_at", max_age="5 fortnights")


def test_data_freshness_with_reference_time() -> None:
    """Test data_freshness() with explicit reference_time."""
    # Create data with a known timestamp
    data_time = datetime.datetime(2024, 1, 15, 10, 0, 0)
    df = pl.DataFrame({"updated_at": [data_time]})

    # Reference time 2 hours after data time -> data is 2 hours old
    ref_time = datetime.datetime(2024, 1, 15, 12, 0, 0)

    # Should pass: data is 2 hours old, max_age is 3 hours
    validation_pass = (
        Validate(df)
        .data_freshness(column="updated_at", max_age="3 hours", reference_time=ref_time)
        .interrogate()
    )

    assert validation_pass.n_passed(i=1, scalar=True) == 1

    # Should fail: data is 2 hours old, max_age is 1 hour
    validation_fail = (
        Validate(df)
        .data_freshness(column="updated_at", max_age="1 hour", reference_time=ref_time)
        .interrogate()
    )

    assert validation_fail.n_passed(i=1, scalar=True) == 0


def test_data_freshness_reference_time_string() -> None:
    """Test data_freshness() with reference_time as ISO string."""
    data_time = datetime.datetime(2024, 1, 15, 10, 0, 0)
    df = pl.DataFrame({"updated_at": [data_time]})

    validation = (
        Validate(df)
        .data_freshness(
            column="updated_at", max_age="5 hours", reference_time="2024-01-15T12:00:00"
        )
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1


def test_data_freshness_pandas() -> None:
    """Test that data_freshness() works with pandas DataFrames."""

    df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "updated_at": [
                datetime.datetime.now() - datetime.timedelta(hours=1),
                datetime.datetime.now() - datetime.timedelta(hours=12),
                datetime.datetime.now() - datetime.timedelta(hours=20),
            ],
        }
    )

    validation = Validate(df).data_freshness(column="updated_at", max_age="24 hours").interrogate()

    assert validation.n_passed(i=1, scalar=True) == 1


def test_data_freshness_multiple_steps() -> None:
    """Test multiple data_freshness() validations in same Validate object."""
    df = pl.DataFrame(
        {
            "created_at": [datetime.datetime.now() - datetime.timedelta(hours=5)],
            "updated_at": [datetime.datetime.now() - datetime.timedelta(hours=1)],
        }
    )

    validation = (
        Validate(df)
        .data_freshness(column="created_at", max_age="12 hours")
        .data_freshness(column="updated_at", max_age="30 minutes")
        .data_freshness(column="updated_at", max_age="2 hours")
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1  # created_at: 5h < 12h
    assert validation.n_passed(i=2, scalar=True) == 0  # updated_at: 1h > 30min
    assert validation.n_passed(i=3, scalar=True) == 1  # updated_at: 1h < 2h


def test_data_freshness_time_unit_abbreviations() -> None:
    """Test that time unit abbreviations work correctly."""
    df = pl.DataFrame({"updated_at": [datetime.datetime.now() - datetime.timedelta(minutes=30)]})

    # Test various abbreviations
    abbreviations = ["1h", "1 hr", "1 hrs", "60 min", "60 mins", "60 m", "3600 sec", "3600 s"]

    for abbrev in abbreviations:
        validation = Validate(df).data_freshness(column="updated_at", max_age=abbrev).interrogate()

        assert validation.n_passed(i=1, scalar=True) == 1, f"Failed for abbreviation: {abbrev}"


def test_data_freshness_column_type_error() -> None:
    """Test that data_freshness() raises error for non-string column parameter."""
    df = pl.DataFrame({"updated_at": [datetime.datetime.now()]})

    with pytest.raises(TypeError, match="must be a string"):
        Validate(df).data_freshness(column=123, max_age="1 hour")


# =============================================================================
# data_freshness() edge cases - timezone and time input combinations
# =============================================================================


def test_data_freshness_naive_data_naive_reference() -> None:
    """Test naive data with naive reference time (both local)."""
    # Both naive - straightforward comparison
    data_time = datetime.datetime(2024, 6, 15, 10, 0, 0)
    ref_time = datetime.datetime(2024, 6, 15, 12, 0, 0)  # 2 hours later

    df = pl.DataFrame({"updated_at": [data_time]})

    # Data is 2 hours old, max_age is 3 hours -> pass
    validation = (
        Validate(df)
        .data_freshness(column="updated_at", max_age="3 hours", reference_time=ref_time)
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1

    # Data is 2 hours old, max_age is 1 hour -> fail
    validation_2 = (
        Validate(df)
        .data_freshness(column="updated_at", max_age="1 hour", reference_time=ref_time)
        .interrogate()
    )

    assert validation_2.n_passed(i=1, scalar=True) == 0


def test_data_freshness_aware_data_aware_reference_same_tz() -> None:
    """Test timezone-aware data with timezone-aware reference in same timezone."""
    utc = datetime.timezone.utc

    data_time = datetime.datetime(2024, 6, 15, 10, 0, 0, tzinfo=utc)
    ref_time = datetime.datetime(2024, 6, 15, 12, 0, 0, tzinfo=utc)  # 2 hours later

    df = pl.DataFrame({"updated_at": [data_time]})

    validation = (
        Validate(df)
        .data_freshness(column="updated_at", max_age="3 hours", reference_time=ref_time)
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1


def test_data_freshness_aware_data_aware_reference_different_tz() -> None:
    """Test timezone-aware data with timezone-aware reference in different timezones."""
    utc = datetime.timezone.utc
    est = datetime.timezone(datetime.timedelta(hours=-5))

    # Both represent the same moment in time
    data_time = datetime.datetime(2024, 6, 15, 10, 0, 0, tzinfo=utc)  # 10:00 UTC
    ref_time = datetime.datetime(2024, 6, 15, 7, 0, 0, tzinfo=est)  # 07:00 EST = 12:00 UTC

    df = pl.DataFrame({"updated_at": [data_time]})

    # Data is 2 hours old (10:00 UTC to 12:00 UTC)
    validation = (
        Validate(df)
        .data_freshness(column="updated_at", max_age="3 hours", reference_time=ref_time)
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1


def test_data_freshness_naive_data_aware_reference() -> None:
    """Test naive data with timezone-aware reference time."""
    utc = datetime.timezone.utc

    # Naive data
    data_time = datetime.datetime(2024, 6, 15, 10, 0, 0)

    # Aware reference
    ref_time = datetime.datetime(2024, 6, 15, 12, 0, 0, tzinfo=utc)

    df = pl.DataFrame({"updated_at": [data_time]})

    # With allow_tz_mismatch=True, this should work
    # The naive datetime will be interpreted as UTC timezone
    validation = (
        Validate(df)
        .data_freshness(
            column="updated_at",
            max_age="3 hours",
            reference_time=ref_time,
            allow_tz_mismatch=True,
        )
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1


def test_data_freshness_aware_data_naive_reference() -> None:
    """Test timezone-aware data with naive reference time."""
    utc = datetime.timezone.utc

    # Aware data
    data_time = datetime.datetime(2024, 6, 15, 10, 0, 0, tzinfo=utc)

    # Naive reference
    ref_time = datetime.datetime(2024, 6, 15, 12, 0, 0)

    df = pl.DataFrame({"updated_at": [data_time]})

    # With allow_tz_mismatch=True, this should work
    validation = (
        Validate(df)
        .data_freshness(
            column="updated_at",
            max_age="3 hours",
            reference_time=ref_time,
            allow_tz_mismatch=True,
        )
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1


def test_data_freshness_with_timezone_parameter() -> None:
    """Test data_freshness() with explicit timezone parameter."""
    # Naive data: will be interpreted in the specified timezone
    data_time = datetime.datetime(2024, 6, 15, 10, 0, 0)
    ref_time = datetime.datetime(2024, 6, 15, 12, 0, 0)

    df = pl.DataFrame({"updated_at": [data_time]})

    validation = (
        Validate(df)
        .data_freshness(
            column="updated_at",
            max_age="3 hours",
            reference_time=ref_time,
            timezone="America/New_York",
        )
        .interrogate()
    )

    # Should still pass (both interpreted in same timezone)
    assert validation.n_passed(i=1, scalar=True) == 1


def test_data_freshness_timezone_offset_formats() -> None:
    """Test data_freshness() with timezone offsets like '-7', '-07:00', '+5', '+05:30'."""
    # Naive data
    data_time = datetime.datetime(2024, 6, 15, 10, 0, 0)
    ref_time = datetime.datetime(2024, 6, 15, 12, 0, 0)

    df = pl.DataFrame({"updated_at": [data_time]})

    # Test simple offset format: "-7"
    validation_1 = (
        Validate(df)
        .data_freshness(
            column="updated_at",
            max_age="3 hours",
            reference_time=ref_time,
            timezone="-7",
        )
        .interrogate()
    )

    assert validation_1.n_passed(i=1, scalar=True) == 1

    # Test full offset format: "-07:00"
    validation_2 = (
        Validate(df)
        .data_freshness(
            column="updated_at",
            max_age="3 hours",
            reference_time=ref_time,
            timezone="-07:00",
        )
        .interrogate()
    )

    assert validation_2.n_passed(i=1, scalar=True) == 1

    # Test positive offset: "+5"
    validation_3 = (
        Validate(df)
        .data_freshness(
            column="updated_at",
            max_age="3 hours",
            reference_time=ref_time,
            timezone="+5",
        )
        .interrogate()
    )

    assert validation_3.n_passed(i=1, scalar=True) == 1

    # Test offset with minutes: "+05:30"
    validation_4 = (
        Validate(df)
        .data_freshness(
            column="updated_at",
            max_age="3 hours",
            reference_time=ref_time,
            timezone="+05:30",
        )
        .interrogate()
    )

    assert validation_4.n_passed(i=1, scalar=True) == 1


@pytest.mark.parametrize("timezone", ["America/Phoenix", "-7", "-07:00"])
@pytest.mark.parametrize("naive_side", ["data", "reference"])
def test_data_freshness_timezone_offset_one_naive_side(naive_side, timezone) -> None:
    """An offset is used for the naive side, as the name of a timezone is."""
    # 10:00 in UTC-7 is 17:00 in UTC
    if naive_side == "data":
        data_time = datetime.datetime(2024, 1, 5, 10)
        reference_time = datetime.datetime(2024, 1, 5, 17, tzinfo=datetime.timezone.utc)
    else:
        data_time = datetime.datetime(2024, 1, 5, 17, tzinfo=datetime.timezone.utc)
        reference_time = datetime.datetime(2024, 1, 5, 10)

    validation = (
        Validate(pl.DataFrame({"updated_at": [data_time]}))
        .data_freshness(
            column="updated_at",
            max_age="1 hour",
            reference_time=reference_time,
            timezone=timezone,
        )
        .interrogate()
    )

    assert validation.validation_info[0].val_info["age"] == datetime.timedelta(0)
    assert validation.all_passed()


def test_data_freshness_reference_time_iso_string_with_tz() -> None:
    """Test reference_time as ISO string with timezone offset."""
    utc = datetime.timezone.utc
    data_time = datetime.datetime(2024, 6, 15, 10, 0, 0, tzinfo=utc)

    df = pl.DataFrame({"updated_at": [data_time]})

    # Reference time as ISO string with timezone
    validation = (
        Validate(df)
        .data_freshness(
            column="updated_at", max_age="3 hours", reference_time="2024-06-15T12:00:00+00:00"
        )
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1


def test_data_freshness_reference_time_iso_string_different_tz() -> None:
    """Test reference_time as ISO string with different timezone offset."""
    utc = datetime.timezone.utc

    # Data at 10:00 UTC
    data_time = datetime.datetime(2024, 6, 15, 10, 0, 0, tzinfo=utc)

    df = pl.DataFrame({"updated_at": [data_time]})

    # Reference time: 07:00-05:00 = 12:00 UTC (2 hours after data)
    validation = (
        Validate(df)
        .data_freshness(
            column="updated_at", max_age="3 hours", reference_time="2024-06-15T07:00:00-05:00"
        )
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1


def test_data_freshness_exact_boundary() -> None:
    """Test data_freshness() at exact max_age boundary."""
    ref_time = datetime.datetime(2024, 6, 15, 12, 0, 0)
    data_time = ref_time - datetime.timedelta(hours=2)  # Exactly 2 hours old

    df = pl.DataFrame({"updated_at": [data_time]})

    # Exactly at boundary: should pass (age <= max_age)
    validation = (
        Validate(df)
        .data_freshness(column="updated_at", max_age="2 hours", reference_time=ref_time)
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1

    # Just under boundary: should fail (use timedelta for precise control)
    validation_2 = (
        Validate(df)
        .data_freshness(
            column="updated_at",
            max_age=datetime.timedelta(hours=1, minutes=59),
            reference_time=ref_time,
        )
        .interrogate()
    )

    assert validation_2.n_passed(i=1, scalar=True) == 0


def test_data_freshness_zero_age() -> None:
    """Test data_freshness() when data time equals reference time."""
    same_time = datetime.datetime(2024, 6, 15, 12, 0, 0)

    df = pl.DataFrame({"updated_at": [same_time]})

    # Age is 0: should always pass any positive max_age
    validation = (
        Validate(df)
        .data_freshness(column="updated_at", max_age="1 second", reference_time=same_time)
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1


def test_data_freshness_future_data() -> None:
    """Test data_freshness() when data is in the future relative to reference."""
    ref_time = datetime.datetime(2024, 6, 15, 12, 0, 0)
    future_data = ref_time + datetime.timedelta(hours=1)  # 1 hour in the future

    df = pl.DataFrame({"updated_at": [future_data]})

    # Negative age (future data) fails by default, however small `max_age=` is
    validation = (
        Validate(df, thresholds=(1,))
        .data_freshness(column="updated_at", max_age="1 hour", reference_time=ref_time)
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 0
    assert validation.n_failed(i=1, scalar=True) == 1

    step = validation.validation_info[0]
    assert step.val_info["future"] is True
    assert step.val_info["age"] == datetime.timedelta(hours=-1)
    assert step.notes["freshness_details"]["text"] == (
        "Most recent data: `2024-06-15 13:00:00` (1.0h later than the reference time)"
    )
    assert step.notes["freshness_details"]["markdown"].startswith("✗ ")
    assert "**1.0h**" in step.notes["freshness_details"]["markdown"]
    assert step.failure_text == (
        "Data in column `updated_at` is dated 1.0h later than the reference time."
    )


def _freshness_tbl(tbl_type: str, values: list):
    df = pl.DataFrame({"updated_at": values})
    if tbl_type == "polars":
        return df
    if tbl_type == "pandas":
        return df.to_pandas()
    return ibis.memtable(df.to_arrow())


@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "duckdb"])
@pytest.mark.parametrize(
    "allow_future, passed",
    [
        (False, False),
        (True, True),
        ("30 minutes", False),
        ("1 hour", True),
        ("2h", True),
        (datetime.timedelta(minutes=59), False),
        (datetime.timedelta(hours=2), True),
    ],
)
def test_data_freshness_allow_future(tbl_type, allow_future, passed) -> None:
    ref_time = datetime.datetime(2024, 6, 15, 12, 0, 0)
    tbl = _freshness_tbl(
        tbl_type, [ref_time - datetime.timedelta(days=1), ref_time + datetime.timedelta(hours=1)]
    )

    validation = (
        Validate(tbl)
        .data_freshness(
            column="updated_at",
            max_age="1 hour",
            reference_time=ref_time,
            allow_future=allow_future,
        )
        .interrogate()
    )

    step = validation.validation_info[0]
    assert step.all_passed is passed
    assert step.val_info["future"] is True
    assert "1.0h later than the reference time" in step.notes["freshness_details"]["text"]
    assert step.notes["freshness_details"]["markdown"].startswith("✓ " if passed else "✗ ")


def test_data_freshness_allow_future_still_checks_max_age() -> None:
    ref_time = datetime.datetime(2024, 6, 15, 12, 0, 0)
    df = pl.DataFrame({"updated_at": [ref_time - datetime.timedelta(hours=3)]})

    validation = (
        Validate(df)
        .data_freshness(
            column="updated_at", max_age="1 hour", reference_time=ref_time, allow_future=True
        )
        .data_freshness(
            column="updated_at", max_age="1 hour", reference_time=ref_time, allow_future="1h"
        )
        .interrogate()
    )

    assert [step.all_passed for step in validation.validation_info] == [False, False]
    assert all(not step.val_info["future"] for step in validation.validation_info)


def test_data_freshness_age_zero_passes_with_note() -> None:
    # Data exactly at the reference time is not future-dated
    ref_time = datetime.datetime(2024, 6, 15, 12, 0, 0)
    df = pl.DataFrame({"updated_at": [ref_time]})

    validation = (
        Validate(df)
        .data_freshness(column="updated_at", max_age="1 hour", reference_time=ref_time)
        .interrogate()
    )

    step = validation.validation_info[0]
    assert step.all_passed is True
    assert step.val_info["future"] is False
    assert step.notes["freshness_details"]["text"] == (
        "Most recent data: `2024-06-15 12:00:00` (age: 0.0s, max allowed: 1.0h)"
    )


def test_data_freshness_future_data_against_current_time() -> None:
    now = datetime.datetime.now(datetime.timezone.utc)
    df = pl.DataFrame({"updated_at": [now + datetime.timedelta(hours=1)]})

    validation = (
        Validate(df)
        .data_freshness(column="updated_at", max_age="1 day")
        .data_freshness(column="updated_at", max_age="1 day", allow_future="2 hours")
        .interrogate()
    )

    assert [step.all_passed for step in validation.validation_info] == [False, True]


def test_data_freshness_future_note_is_localized() -> None:
    ref_time = datetime.datetime(2024, 6, 15, 12, 0, 0)
    df = pl.DataFrame({"updated_at": [ref_time + datetime.timedelta(hours=2)]})

    validation = (
        Validate(df, locale="de")
        .data_freshness(column="updated_at", max_age="1 hour", reference_time=ref_time)
        .interrogate()
    )

    note = validation.validation_info[0].notes["freshness_details"]
    assert note["text"] == "Neueste Daten: `2024-06-15 14:00:00` (2.0h nach der Referenzzeit)"
    assert (
        note["markdown"]
        == "✗ Neueste Daten: `2024-06-15 14:00:00` (**2.0h** nach der Referenzzeit)"
    )


@pytest.mark.parametrize(
    "allow_future, error, match",
    [
        (None, TypeError, "`allow_future` parameter must be a boolean"),
        (5, TypeError, "`allow_future` parameter must be a boolean"),
        ("soon", ValueError, "Invalid allow_future format"),
        (datetime.timedelta(minutes=-1), ValueError, "must not be negative"),
    ],
)
def test_data_freshness_allow_future_invalid(allow_future, error, match) -> None:
    df = pl.DataFrame({"updated_at": [datetime.datetime(2024, 6, 15, 12, 0, 0)]})

    with pytest.raises(error, match=match):
        Validate(df).data_freshness(column="updated_at", max_age="1h", allow_future=allow_future)


def test_data_freshness_allow_future_serialization() -> None:
    ref_time = datetime.datetime(2024, 6, 15, 12, 0, 0)
    df = pl.DataFrame({"updated_at": [ref_time + datetime.timedelta(minutes=30)]})

    validation = (
        Validate(df)
        .data_freshness(column="updated_at", max_age="1h", reference_time=ref_time)
        .data_freshness(
            column="updated_at", max_age="1h", reference_time=ref_time, allow_future=True
        )
        .data_freshness(
            column="updated_at", max_age="1h", reference_time=ref_time, allow_future="45 minutes"
        )
        .data_freshness(
            column="updated_at",
            max_age=datetime.timedelta(hours=1, minutes=30),
            reference_time=ref_time,
            allow_future=datetime.timedelta(minutes=10),
        )
    )

    code = validation.to_code()
    assert code.count("allow_future=") == 3
    assert "allow_future=True" in code
    assert 'allow_future="45 minutes"' in code
    assert 'max_age="1h 30m"' in code
    assert 'allow_future="10m"' in code

    # The YAML round trip gives the same plan and the same results
    from pointblank.yaml import yaml_interrogate

    yaml_validation = yaml_interrogate(validation.to_yaml(), set_tbl=df)
    original = validation.interrogate()
    assert [step.values["allow_future"] for step in yaml_validation.validation_info] == [
        False,
        True,
        datetime.timedelta(minutes=45),
        datetime.timedelta(minutes=10),
    ]
    assert yaml_validation.validation_info[3].values["max_age"] == datetime.timedelta(
        hours=1, minutes=30
    )
    assert (
        [step.all_passed for step in yaml_validation.validation_info]
        == [step.all_passed for step in original.validation_info]
        == [False, True, True, False]
    )


def test_data_freshness_allow_future_in_reports() -> None:
    ref_time = datetime.datetime(2024, 6, 15, 12, 0, 0)
    df = pl.DataFrame({"updated_at": [ref_time + datetime.timedelta(minutes=30)]})

    validation = (
        Validate(df)
        .data_freshness(column="updated_at", max_age="1h", reference_time=ref_time)
        .data_freshness(
            column="updated_at", max_age="1h", reference_time=ref_time, allow_future=True
        )
        .data_freshness(
            column="updated_at", max_age="1h", reference_time=ref_time, allow_future="45m"
        )
        .interrogate()
    )

    report_html = validation.get_tabular_report().as_raw_html()
    assert "+future" in report_html
    assert "+45.0m future" in report_html

    step_reports = [validation.get_step_report(i=i).as_raw_html() for i in (1, 2, 3)]
    assert "0 &le; AGE(MAX(updated_at)) &le; 1.0h" in step_reports[0]
    assert "&le; AGE(MAX(updated_at))" not in step_reports[1]
    assert "-45.0m &le; AGE(MAX(updated_at)) &le; 1.0h" in step_reports[2]
    assert "-30.0m" in step_reports[0]


def test_data_freshness_empty_dataframe() -> None:
    """Test data_freshness() with empty DataFrame."""
    df = pl.DataFrame({"updated_at": pl.Series([], dtype=pl.Datetime)})

    validation = Validate(df).data_freshness(column="updated_at", max_age="1 hour").interrogate()

    # Empty column has no max value so validation fails (no data to verify freshness)
    # This is a table-level assertion so n=1 (one check performed)
    assert validation.n_passed(i=1, scalar=True) == 0
    assert validation.n_failed(i=1, scalar=True) == 1

    # The step should be marked as failed overall
    assert validation.all_passed() is False


def test_data_freshness_null_values() -> None:
    """Test data_freshness() with null values in column."""
    df = pl.DataFrame(
        {
            "updated_at": [
                datetime.datetime.now() - datetime.timedelta(hours=1),
                None,
                datetime.datetime.now() - datetime.timedelta(hours=2),
            ]
        }
    )

    # Max should ignore nulls and find the most recent non-null value
    validation = Validate(df).data_freshness(column="updated_at", max_age="3 hours").interrogate()

    assert validation.n_passed(i=1, scalar=True) == 1


def test_data_freshness_all_nulls() -> None:
    """Test data_freshness() when all values are null."""
    df = pl.DataFrame({"updated_at": pl.Series([None, None, None], dtype=pl.Datetime)})

    validation = Validate(df).data_freshness(column="updated_at", max_age="1 hour").interrogate()

    # All nulls (no max value): should fail
    assert validation.n_passed(i=1, scalar=True) == 0


@pytest.mark.parametrize(
    "dtype", ["datetime64[ns]", "datetime64[ns, UTC]", pd.ArrowDtype(pa.timestamp("us"))]
)
@pytest.mark.parametrize("values", [[], [None, None]])
def test_data_freshness_pandas_without_values(values, dtype) -> None:
    """A Pandas column without values fails (its maximum is `NaT` or `NA`, not `None`)."""
    df = pd.DataFrame({"updated_at": pd.Series(values, dtype=dtype)})

    validation = Validate(df).data_freshness(column="updated_at", max_age="1 hour").interrogate()

    assert validation.n_failed(i=1, scalar=True) == 1
    assert "column_empty" in validation.validation_info[0].notes


def test_data_freshness_mixed_time_string_formats() -> None:
    """Test various string formats for max_age."""
    df = pl.DataFrame({"updated_at": [datetime.datetime.now() - datetime.timedelta(minutes=90)]})

    valid_formats = [
        "2 hours",
        "2 hour",
        "2h",
        "2 hr",
        "2 hrs",
        "120 minutes",
        "120 minute",
        "120 min",
        "120 mins",
        "120 m",
        "7200 seconds",
        "7200 second",
        "7200 sec",
        "7200 secs",
        "7200 s",
    ]

    for fmt in valid_formats:
        validation = Validate(df).data_freshness(column="updated_at", max_age=fmt).interrogate()

        assert validation.n_passed(i=1, scalar=True) == 1, f"Failed for format: {fmt}"


def test_data_freshness_large_time_values() -> None:
    """Test data_freshness() with large time values (weeks, months-equivalent)."""
    df = pl.DataFrame({"updated_at": [datetime.datetime.now() - datetime.timedelta(days=10)]})

    # Test week units
    validation = Validate(df).data_freshness(column="updated_at", max_age="2 weeks").interrogate()

    assert validation.n_passed(i=1, scalar=True) == 1

    validation_2 = Validate(df).data_freshness(column="updated_at", max_age="1 week").interrogate()

    assert validation_2.n_passed(i=1, scalar=True) == 0


def test_data_freshness_fractional_time_values() -> None:
    """Test data_freshness() with fractional time values."""
    df = pl.DataFrame({"updated_at": [datetime.datetime.now() - datetime.timedelta(minutes=45)]})

    # 1.5 hours = 90 minutes, should pass for 45 min old data
    validation = Validate(df).data_freshness(column="updated_at", max_age="1.5 hours").interrogate()

    assert validation.n_passed(i=1, scalar=True) == 1

    # 0.5 hours = 30 minutes, should fail for 45 min old data
    validation_2 = (
        Validate(df).data_freshness(column="updated_at", max_age="0.5 hours").interrogate()
    )

    assert validation_2.n_passed(i=1, scalar=True) == 0


def test_data_freshness_compound_time_expression() -> None:
    """Test data_freshness() with compound time string expressions like '2 hours 15 minutes'."""
    df = pl.DataFrame({"updated_at": [datetime.datetime.now() - datetime.timedelta(hours=2)]})

    # Test compound string expression "2 hours 15 minutes"
    validation = (
        Validate(df).data_freshness(column="updated_at", max_age="2 hours 15 minutes").interrogate()
    )

    # 2h old data should pass with 2h 15m max_age
    assert validation.n_passed(i=1, scalar=True) == 1

    # Test compound string expression "1 hour 45 minutes" (should fail for 2h old data)
    validation_2 = (
        Validate(df).data_freshness(column="updated_at", max_age="1 hour 45 minutes").interrogate()
    )

    assert validation_2.n_passed(i=1, scalar=True) == 0

    # Test compact format "1h30m"
    df2 = pl.DataFrame(
        {"updated_at": [datetime.datetime.now() - datetime.timedelta(hours=1, minutes=15)]}
    )
    validation_3 = Validate(df2).data_freshness(column="updated_at", max_age="1h30m").interrogate()

    assert validation_3.n_passed(i=1, scalar=True) == 1

    # Test "1 day 6 hours"
    df3 = pl.DataFrame(
        {"updated_at": [datetime.datetime.now() - datetime.timedelta(days=1, hours=5)]}
    )
    validation_4 = (
        Validate(df3).data_freshness(column="updated_at", max_age="1 day 6 hours").interrogate()
    )

    assert validation_4.n_passed(i=1, scalar=True) == 1


def test_data_freshness_multi_unit_compound_expression() -> None:
    """Test data_freshness() with multi-unit compound expressions like '1 week 2 days 3 hours'."""
    # Data is 1 week, 2 days, and 2 hours old (should pass with 1w 2d 3h max_age)
    df = pl.DataFrame(
        {"updated_at": [datetime.datetime.now() - datetime.timedelta(weeks=1, days=2, hours=2)]}
    )

    # 1 week 2 days 3 hours = 9 days 3 hours; data is 9 days 2 hours old -> should pass
    validation = (
        Validate(df)
        .data_freshness(column="updated_at", max_age="1 week 2 days 3 hours")
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1

    # Data is 1 week, 2 days, and 4 hours old (should fail with 1w 2d 3h max_age)
    df2 = pl.DataFrame(
        {"updated_at": [datetime.datetime.now() - datetime.timedelta(weeks=1, days=2, hours=4)]}
    )
    validation_2 = (
        Validate(df2)
        .data_freshness(column="updated_at", max_age="1 week 2 days 3 hours")
        .interrogate()
    )

    assert validation_2.n_passed(i=1, scalar=True) == 0


def test_data_freshness_multiple_rows_finds_max() -> None:
    """Test that data_freshness() correctly finds the maximum (most recent) datetime."""
    # Most recent is 30 minutes ago
    df = pl.DataFrame(
        {
            "updated_at": [
                datetime.datetime.now() - datetime.timedelta(days=10),
                datetime.datetime.now() - datetime.timedelta(hours=5),
                datetime.datetime.now() - datetime.timedelta(minutes=30),  # Most recent
                datetime.datetime.now() - datetime.timedelta(days=2),
            ]
        }
    )

    # 1 hour max_age should pass (30 min < 1 hour)
    validation = Validate(df).data_freshness(column="updated_at", max_age="1 hour").interrogate()

    assert validation.n_passed(i=1, scalar=True) == 1

    # 15 minute max_age should fail (30 min > 15 min)
    validation_2 = (
        Validate(df).data_freshness(column="updated_at", max_age="15 minutes").interrogate()
    )

    assert validation_2.n_passed(i=1, scalar=True) == 0


def test_data_freshness_with_date_only() -> None:
    """Test data_freshness() with date-only column converted to datetime."""
    # Date column needs to be converted to datetime for comparison
    today = datetime.datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    yesterday = today - datetime.timedelta(days=1)

    df = pl.DataFrame({"last_date": [yesterday, today]})

    # Create reference time that makes 'today' (midnight) recent enough
    ref_time = today + datetime.timedelta(hours=12)  # Noon today

    # Most recent data is midnight today, ref is noon today, age = 12 hours
    validation = (
        Validate(df)
        .data_freshness(column="last_date", max_age="2 days", reference_time=ref_time)
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1


def test_data_freshness_pandas_timezone_aware() -> None:
    """Test that data_freshness() works with pandas timezone-aware data."""

    utc = datetime.timezone.utc
    now = datetime.datetime.now(utc)

    # Create timezone-aware timestamps directly (don't use tz_localize on aware data)
    df = pd.DataFrame(
        {"updated_at": pd.to_datetime([now - pd.Timedelta(hours=1), now - pd.Timedelta(hours=2)])}
    )

    validation = Validate(df).data_freshness(column="updated_at", max_age="3 hours").interrogate()

    assert validation.n_passed(i=1, scalar=True) == 1


def test_data_freshness_no_current_time_reference() -> None:
    """Test that data_freshness() uses current time when no reference_time provided."""
    # Create data that's definitely recent (1 minute ago)
    df = pl.DataFrame({"updated_at": [datetime.datetime.now() - datetime.timedelta(minutes=1)]})

    # Should pass with generous max_age
    validation = Validate(df).data_freshness(column="updated_at", max_age="1 hour").interrogate()

    assert validation.n_passed(i=1, scalar=True) == 1


def test_data_freshness_daylight_saving_time() -> None:
    """Test that data_freshness() handles DST transitions correctly."""
    # Create times around a DST transition (March 2024 in US)
    # Before DST: 2024-03-10 01:00:00 EST (UTC-5)
    # After DST: 2024-03-10 03:00:00 EDT (UTC-4)
    # There's a 1-hour jump

    utc = datetime.timezone.utc

    # Use UTC times to avoid DST ambiguity in test
    data_time = datetime.datetime(2024, 3, 10, 6, 0, 0, tzinfo=utc)  # 1:00 AM EST
    ref_time = datetime.datetime(2024, 3, 10, 8, 0, 0, tzinfo=utc)  # 4:00 AM EDT (2 hours later)

    df = pl.DataFrame({"updated_at": [data_time]})

    validation = (
        Validate(df)
        .data_freshness(column="updated_at", max_age="3 hours", reference_time=ref_time)
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1


@pytest.mark.parametrize(
    "day, hours",
    [
        # In New York, noon to noon is 25 hours when daylight saving time ends, 23 when it starts
        (datetime.date(2024, 11, 3), 25),
        (datetime.date(2024, 3, 10), 23),
    ],
)
@pytest.mark.parametrize("aware_data", [True, False])
@pytest.mark.parametrize("aware_reference", [True, False])
def test_data_freshness_daylight_saving_time_change(
    aware_reference, aware_data, day, hours
) -> None:
    """The age counts the hour that daylight saving time adds or skips."""
    new_york = ZoneInfo("America/New_York")
    ref_time = datetime.datetime.combine(day, datetime.time(12))
    data_time = ref_time - datetime.timedelta(days=1)

    if aware_data:
        data_time = data_time.replace(tzinfo=new_york)
    if aware_reference:
        ref_time = ref_time.replace(tzinfo=new_york)

    validation = (
        Validate(pl.DataFrame({"updated_at": [data_time]}))
        .data_freshness(
            column="updated_at",
            max_age="24 hours",
            reference_time=ref_time,
            timezone="America/New_York",
        )
        .interrogate()
    )

    step = validation.validation_info[0]
    assert step.val_info["age"] == datetime.timedelta(hours=hours)
    assert step.val_info["reference_time"].hour == 12
    assert step.all_passed is (hours <= 24)


def test_data_freshness_very_small_max_age() -> None:
    """Test data_freshness() with very small max_age values."""
    ref_time = datetime.datetime(2024, 6, 15, 12, 0, 0)
    data_time = ref_time - datetime.timedelta(seconds=30)

    df = pl.DataFrame({"updated_at": [data_time]})

    # 30 seconds old, max_age is 1 minute -> pass
    validation = (
        Validate(df)
        .data_freshness(column="updated_at", max_age="1 minute", reference_time=ref_time)
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1

    # 30 seconds old, max_age is 20 seconds -> fail
    validation_2 = (
        Validate(df)
        .data_freshness(column="updated_at", max_age="20 seconds", reference_time=ref_time)
        .interrogate()
    )

    assert validation_2.n_passed(i=1, scalar=True) == 0


def test_data_freshness_very_large_max_age() -> None:
    """Test data_freshness() with very large max_age values."""
    # Data from 50 weeks ago (350 days)
    df = pl.DataFrame({"updated_at": [datetime.datetime.now() - datetime.timedelta(days=350)]})

    # 52 weeks (364 days) should pass
    validation = Validate(df).data_freshness(column="updated_at", max_age="52 weeks").interrogate()

    assert validation.n_passed(i=1, scalar=True) == 1

    # Data from a year ago
    df2 = pl.DataFrame({"updated_at": [datetime.datetime.now() - datetime.timedelta(days=365)]})

    # 366 days should pass for leap year safety
    validation_2 = (
        Validate(df2).data_freshness(column="updated_at", max_age="366 days").interrogate()
    )

    assert validation_2.n_passed(i=1, scalar=True) == 1


def test_data_freshness_timedelta_zero() -> None:
    """Test data_freshness() with a zero timedelta."""
    same_time = datetime.datetime(2024, 6, 15, 12, 0, 0)
    df = pl.DataFrame({"updated_at": [same_time]})

    # Zero max_age (only passes if data time equals reference time)
    validation = (
        Validate(df)
        .data_freshness(
            column="updated_at", max_age=datetime.timedelta(0), reference_time=same_time
        )
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1


def test_data_freshness_case_insensitive_units() -> None:
    """Test that time units are case-insensitive."""
    df = pl.DataFrame({"updated_at": [datetime.datetime.now() - datetime.timedelta(minutes=30)]})

    units = ["1 HOUR", "1 Hour", "1 hOuR", "60 MINUTES", "60 Minutes", "3600 SECONDS"]

    for unit in units:
        validation = Validate(df).data_freshness(column="updated_at", max_age=unit).interrogate()

        assert validation.n_passed(i=1, scalar=True) == 1, f"Failed for unit: {unit}"


def test_data_freshness_whitespace_handling() -> None:
    """Test that extra whitespace in max_age is handled correctly."""
    df = pl.DataFrame({"updated_at": [datetime.datetime.now() - datetime.timedelta(minutes=30)]})

    # Various whitespace scenarios
    formats = ["1 hour", "1  hour", " 1 hour ", "1 hour "]

    for fmt in formats:
        validation = Validate(df).data_freshness(column="updated_at", max_age=fmt).interrogate()

        assert validation.n_passed(i=1, scalar=True) == 1, f"Failed for format: '{fmt}'"


def test_data_freshness_pre_hook() -> None:
    """Test that data_freshness() works with a pre-processing hook."""
    # Data with string dates
    df = pl.DataFrame({"date_str": ["2024-06-15 10:00:00", "2024-06-15 11:00:00"]})

    ref_time = datetime.datetime(2024, 6, 15, 12, 0, 0)

    validation = (
        Validate(df)
        .data_freshness(
            column="updated_at",
            max_age="3 hours",
            reference_time=ref_time,
            pre=lambda d: d.with_columns(pl.col("date_str").str.to_datetime().alias("updated_at")),
        )
        .interrogate()
    )

    # Most recent is 11:00, ref is 12:00, so 1 hour old < 3 hours
    assert validation.n_passed(i=1, scalar=True) == 1


def test_data_freshness_with_active_inactive() -> None:
    """Test data_freshness() with the active parameter."""
    df = pl.DataFrame({"updated_at": [datetime.datetime.now() - datetime.timedelta(days=10)]})

    validation = (
        Validate(df)
        .data_freshness(column="updated_at", max_age="1 day", active=False)
        .interrogate()
    )

    # Step is inactive, so it should not be evaluated (i.e., returns None)
    assert validation.n_passed(i=1, scalar=True) is None
    assert validation.n_failed(i=1, scalar=True) is None


def test_data_freshness_with_brief() -> None:
    """Test data_freshness() with the brief parameter."""
    df = pl.DataFrame({"updated_at": [datetime.datetime.now() - datetime.timedelta(hours=1)]})

    validation = (
        Validate(df)
        .data_freshness(column="updated_at", max_age="2 hours", brief="Check data freshness")
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1


def test_data_freshness_polars_date_column() -> None:
    """Test data_freshness() with a Polars Date type column cast to datetime."""
    # Create a datetime column for consistency
    now = datetime.datetime.now()
    week_ago = now - datetime.timedelta(days=7)

    df = pl.DataFrame(
        {
            "last_update": [
                week_ago,
                now - datetime.timedelta(days=3),
                now - datetime.timedelta(hours=12),
            ]
        }
    )

    # Most recent is 12 hours ago, should pass with 2 days max_age
    validation = Validate(df).data_freshness(column="last_update", max_age="2 days").interrogate()

    assert validation.n_passed(i=1, scalar=True) == 1

    # 12 hours should also pass
    validation_2 = (
        Validate(df).data_freshness(column="last_update", max_age="13 hours").interrogate()
    )

    assert validation_2.n_passed(i=1, scalar=True) == 1


def test_data_freshness_reference_time_datetime_object() -> None:
    """Test that reference_time accepts datetime object directly."""
    data_time = datetime.datetime(2024, 6, 15, 10, 0, 0)
    ref_time = datetime.datetime(2024, 6, 15, 12, 0, 0)

    df = pl.DataFrame({"updated_at": [data_time]})

    # Pass datetime object directly
    validation = (
        Validate(df)
        .data_freshness(column="updated_at", max_age="3 hours", reference_time=ref_time)
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1


def test_data_freshness_multiple_columns_same_validation() -> None:
    """Test data_freshness() on multiple columns in the same validation."""
    now = datetime.datetime.now()

    df = pl.DataFrame(
        {
            "created_at": [now - datetime.timedelta(hours=48)],
            "updated_at": [now - datetime.timedelta(hours=2)],
            "last_login": [now - datetime.timedelta(minutes=30)],
        }
    )

    validation = (
        Validate(df)
        .data_freshness(column="created_at", max_age="3 days")
        .data_freshness(column="updated_at", max_age="24 hours")
        .data_freshness(column="last_login", max_age="1 hour")
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1  # 48h < 3 days
    assert validation.n_passed(i=2, scalar=True) == 1  # 2h < 24h
    assert validation.n_passed(i=3, scalar=True) == 1  # 30m < 1h


def _preview_text(gt_tbl) -> str:
    import html as html_lib

    text = re.sub(r"<[^>]+>", " ", gt_tbl.as_raw_html())
    # Drop the randomly-generated table id so that two renders can be compared
    text = re.sub(r"#[a-z]{10}", "", text)
    return html_lib.unescape(re.sub(r"\s+", " ", text))


@pytest.mark.parametrize("n_rows", [6, 20])
@pytest.mark.parametrize("columns_subset", [None, "a"])
def test_preview_polars_lazyframe_matches_eager(n_rows, columns_subset):
    df = pl.DataFrame({"a": list(range(1, n_rows + 1)), "b": [f"x{i}" for i in range(n_rows)]})

    lazy_text = _preview_text(preview(df.lazy(), columns_subset=columns_subset))
    eager_text = _preview_text(preview(df, columns_subset=columns_subset))

    assert lazy_text == eager_text
    assert f"Rows {n_rows}" in lazy_text


def test_step_reports_with_polars_lazyframe_data():
    lf = pl.LazyFrame({"a": list(range(1, 21)), "b": [f"x{i}" for i in range(20)]})
    validation = (
        Validate(data=lf)
        .col_vals_gt(columns="a", value=3)
        .rows_distinct()
        .col_vals_not_null(columns="b")
        .interrogate()
    )
    for i in (1, 2, 3):
        assert "Report for Validation Step" in validation.get_step_report(i=i).as_raw_html()


def test_preview_shows_html_and_markdown_in_the_table_as_text():
    # Cell values and column names are shown as they are, not rendered as HTML or Markdown
    df = pl.DataFrame({"<b>x</b>": ["<i>a</i>", "b"], "y": ["**bold**", "_c_"]})

    html = preview(df).as_raw_html()

    assert "<b>x</b>" not in html
    assert "&lt;b&gt;x&lt;/b&gt;" in html
    assert "<i>a</i>" not in html
    assert "&lt;i&gt;a&lt;/i&gt;" in html
    assert "<strong>" not in html
    assert "**bold**" in html


def test_step_reports_show_html_in_columns_and_values_as_text():
    df = pl.DataFrame({"<b>c</b>": [1, 5], "s": ["<i>a</i>", "z"]})
    validation = (
        Validate(data=df)
        .col_vals_gt(columns="<b>c</b>", value=2)
        .col_vals_in_set(columns="s", set=["<i>a</i>", "<u>b</u>"])
        .col_vals_regex(columns="s", pattern="<[a-z]>")
        .interrogate()
    )

    reports = [validation.get_step_report(i=i).as_raw_html() for i in (1, 2, 3)]

    for html in reports:
        for raw in ("<b>c</b>", "<i>a</i>", "<u>b</u>", "<[a-z]>"):
            assert raw not in html
    assert "&lt;b&gt;c&lt;/b&gt;" in reports[0]
    assert "&lt;i&gt;a&lt;/i&gt;, &lt;u&gt;b&lt;/u&gt;" in reports[1]
    assert "&lt;[a-z]&gt;" in reports[2]


def test_schema_step_report_shows_names_and_types_as_text():
    # A column name with HTML isn't rendered, and one with underscores isn't read as Markdown
    df = pl.DataFrame({"<b>a</b>": [1], "_id_": ["x"]})
    schema = Schema(columns=[("<b>a</b>", "Int64"), ("_id_", "<String>")])
    validation = Validate(data=df).col_schema_match(schema=schema).interrogate()

    html = validation.get_step_report(i=1).as_raw_html()

    assert "<b>a</b>" not in html
    assert "&lt;b&gt;a&lt;/b&gt;" in html
    assert "<em>id</em>" not in html
    assert "_id_" in html
    assert "&lt;String&gt;" in html


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_head": -1},
        {"n_tail": -2},
        {"limit": -5},
        {"n_head": 1.5},
        {"n_tail": True},
        {"limit": "10"},
    ],
)
def test_preview_rejects_invalid_row_counts(kwargs):
    with pytest.raises(ValueError, match="must be an integer of 0 or more"):
        preview(pl.DataFrame({"a": [1, 2, 3]}), **kwargs)


def test_preview_uses_a_row_num_column_that_is_not_first():
    # The table's own `_row_num_` column gives the row numbers, wherever it is in the table
    df = pl.DataFrame({"a": list(range(10))}).with_row_index("_row_num_", offset=100)

    html = preview(df.select("a", "_row_num_"), n_head=2, n_tail=2).as_raw_html()

    row_nums = re.findall(r'_row_num_" class="gt_row gt_right">(\d+)', html)
    assert row_nums == ["100", "101", "108", "109"]


def test_inspection_functions_with_integer_pandas_column_names():
    df = pd.DataFrame({0: [1, 2, None], 1: ["a", "b", "c"]})

    assert "Rows" in preview(df).as_raw_html()
    assert "Rows" in preview(df, columns_subset="0").as_raw_html()
    assert "1 in total" in missing_vals_tbl(df).as_raw_html()
    assert pb.col_summary_tbl(df).as_raw_html()

    # The table that was passed in keeps its column names
    assert list(df.columns) == [0, 1]


def test_inspection_functions_reject_pandas_multiindex_columns():
    df = pd.DataFrame([[1, 2]], columns=pd.MultiIndex.from_tuples([("a", "x"), ("a", "y")]))

    with pytest.raises(ValueError, match="several levels"):
        preview(df)
    with pytest.raises(ValueError, match="several levels"):
        pb.col_summary_tbl(df)


def test_missing_vals_tbl_ibis_table_without_rows():
    # In SQL, the sum over no rows is NULL, which used to break the count of missing values
    data = pl.DataFrame({"x": [1.0], "y": ["a"]}).clear()
    tbl = ibis.duckdb.connect().create_table("tbl", data.to_arrow())

    html = missing_vals_tbl(tbl).as_raw_html()

    assert "Missing Values" in html


def test_missing_vals_tbl_pyspark_sectors_follow_row_order():
    # The missing values are in the first rows; the first column isn't sorted, and the row
    # sectors must follow the order of the rows rather than the values in that column
    data = pl.DataFrame(
        {
            "k": [9, 3, 7, 1, 10, 2, 8, 4, 6, 5],
            "x": [None, None, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        }
    )
    sdf = get_spark_session().createDataFrame(data.to_pandas())

    sectors = _missing_vals_tbl_sectors(missing_vals_tbl(sdf))

    assert sectors == _missing_vals_tbl_sectors(missing_vals_tbl(data))
    assert sectors["x"] == [100.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_agg_eval_error_has_one_test_unit():
    # An aggregate step has one test unit (the aggregate) even when it can't be evaluated
    tbl = pl.DataFrame({"a": [1, 2, 3, 4], "s": ["a", "b", "c", "d"]})
    validation = Validate(tbl).col_sum_gt("s", 0).col_sum_gt("zz", 0).interrogate()

    assert validation.n() == {1: 1, 2: 1}
    assert [step["n"] for step in json.loads(validation.get_json_report())] == [1, 1]


def test_get_sundered_data_checks_type():
    validation = Validate(pl.DataFrame({"a": [1, 2, 3]})).col_vals_gt("a", 1).interrogate()

    with pytest.raises(ValueError, match="must be either 'pass' or 'fail'"):
        validation.get_sundered_data(type="bogus")
    assert validation.get_sundered_data(type="fail")["a"].to_list() == [1]


def test_step_accessors_before_interrogation():
    validation = Validate(pl.DataFrame({"a": [1, 2, 3]})).col_vals_gt("a", 1).col_vals_lt("a", 9)

    # Each step has its own key, numbered as in the plan
    for accessor in ("n", "n_passed", "n_failed", "f_passed", "f_failed"):
        assert getattr(validation, accessor)() == {1: None, 2: None}
        assert getattr(validation, accessor)(i=2, scalar=True) is None
    for accessor in ("warning", "error", "critical"):
        assert getattr(validation, accessor)() == {1: None, 2: None}
    assert validation.get_data_extracts() == {1: None, 2: None}
    assert validation.get_data_extracts(i=1, frame=True) is None


def test_step_accessors_check_step_numbers():
    validation = (
        Validate(pl.DataFrame({"a": [1, 2, 3]}))
        .col_vals_gt("a", 1)
        .col_vals_lt("a", 9)
        .interrogate()
    )

    with pytest.raises(ValueError, match="There is no step 3 in the validation plan, which has 2"):
        validation.n(i=3)
    with pytest.raises(ValueError, match="There is no step 5 .* which has 2 steps"):
        validation.n_passed(i=5, scalar=True)
    with pytest.raises(ValueError, match="There are no steps 0, 4"):
        validation.n_failed(i=[1, 0, 4])
    with pytest.raises(ValueError, match="There is no step 3"):
        validation.get_data_extracts(i=3, frame=True)
    with pytest.raises(TypeError, match="must be a step number"):
        validation.n(i="1")
    with pytest.raises(TypeError, match="must be a step number"):
        validation.n(i=True)

    # A numpy integer is a step number
    import numpy as np

    assert validation.n(i=np.int64(2), scalar=True) == 3
    assert validation.n_passed(i=[2]) == {2: 3}


def test_get_step_report_checks_step_and_interrogation():
    validation = Validate(pl.DataFrame({"a": [1, 2, 3]})).col_vals_gt("a", 1)

    with pytest.raises(ValueError, match="no results yet"):
        validation.get_step_report(i=1)

    validation.interrogate()
    for i in (1.0, "1", True):
        with pytest.raises(TypeError, match="must be the number of a step"):
            validation.get_step_report(i=i)
    with pytest.raises(ValueError, match="does not exist"):
        validation.get_step_report(i=2)


def test_get_step_report_columns_subset_with_pre_column():
    # A column made by `pre=` can be in `columns_subset=` of a failing step
    validation = (
        Validate(pl.DataFrame({"a": [1, 2, 3]}))
        .col_vals_gt("a2", 3, pre=lambda df: df.with_columns(a2=pl.col("a") * 2))
        .interrogate()
    )
    html = validation.get_step_report(i=1, columns_subset=["a2"]).as_raw_html()

    assert "a2" in html
    with pytest.raises(ValueError):
        validation.get_step_report(i=1, columns_subset=["zz"])


def test_json_report_has_eval_error():
    validation = (
        Validate(pl.DataFrame({"a": [1, 2, 3]}))
        .col_vals_gt("zz", 0)
        .col_vals_gt("a", 0, active=False)
        .col_vals_gt("a", 0)
    )
    assert [step["eval_error"] for step in json.loads(validation.get_json_report())] == [None] * 3

    report = json.loads(validation.interrogate().get_json_report())

    # An eval-error step and a turned-off step are both inactive, `eval_error` tells them apart
    assert [step["active"] for step in report] == [False, False, True]
    assert [step["eval_error"] for step in report] == [True, False, False]


def test_within_spec_autobrief_and_failure_text():
    tbl = pl.DataFrame({"code": ["K1A 0B1", "x"]})

    def step(**kwargs):
        validation = Validate(tbl, thresholds=1, **kwargs)
        return validation.col_vals_within_spec("code", "postal_code[CA]", brief=True).interrogate()

    info = step().validation_info[0]
    assert info.autobrief == (
        "Expect that values in `code` should match the specification: `postal_code[CA]`."
    )
    assert info.failure_text == (
        "Exceedance of failed test units where values in `code` should have matched the "
        "specification: `postal_code[CA]`."
    )

    with pytest.raises(AssertionError, match="Step 1: Expect that values in `code` should match"):
        step().assert_passing()

    # The report has the brief too, in the language of the validation
    assert "should match the specification" in step().get_tabular_report().as_raw_html()
    for lang in REPORTING_LANGUAGES:
        info = step(lang=lang).validation_info[0]
        assert "`code`" in info.autobrief and "`postal_code[CA]`" in info.autobrief
        assert "`code`" in info.failure_text and "`postal_code[CA]`" in info.failure_text


@pytest.mark.parametrize("direction", ["increasing", "decreasing"])
def test_increasing_decreasing_autobrief_and_failure_text(direction):
    tbl = pl.DataFrame({"a": [1, 3, 2]})

    def step(**kwargs):
        validation = Validate(tbl, thresholds=1, **kwargs)
        return getattr(validation, f"col_vals_{direction}")("a", brief=True).interrogate()

    info = step().validation_info[0]
    assert info.autobrief == f"Expect that values in `a` should be {direction}."
    assert info.failure_text == (
        f"Exceedance of failed test units where values in `a` should have been {direction}."
    )

    with pytest.raises(AssertionError, match=f"Step 1: Expect that .* should be {direction}"):
        step().assert_passing()

    # The report has the brief too
    assert f"should be {direction}" in step().get_tabular_report().as_raw_html()


def test_increasing_decreasing_autobrief_in_all_languages():
    tbl = pl.DataFrame({"a": [1, 3, 2]})

    for lang in REPORTING_LANGUAGES:
        validation = (
            Validate(tbl, thresholds=1, lang=lang)
            .col_vals_increasing("a")
            .col_vals_decreasing("a")
            .interrogate()
        )
        increasing, decreasing = validation.validation_info
        for text in ("autobrief", "failure_text"):
            assert "`a`" in getattr(increasing, text) and "`a`" in getattr(decreasing, text)
            assert getattr(increasing, text) != getattr(decreasing, text)


def test_agg_autobrief_and_failure_text():
    tbl = pl.DataFrame({"a": [1, 2, 3]})

    validation = Validate(tbl).col_sum_gt("a", 0).col_avg_le("a", 5).interrogate()
    assert [step.autobrief for step in validation.validation_info] == [
        "Expect that SUM(`a`) should be > `0`.",
        "Expect that AVG(`a`) should be <= `5`.",
    ]

    french = Validate(tbl, lang="fr").col_sd_gt("a", 0).interrogate()
    assert french.validation_info[0].autobrief == "On s'attend à ce que SD(`a`) soit > `0`."

    failing = Validate(tbl, thresholds=(1,)).col_sum_gt("a", 100).interrogate()
    assert failing.validation_info[0].failure_text == "SUM(`a`) should have been > `100`."


def test_inverse_count_autobrief_and_failure_text():
    tbl = pl.DataFrame({"a": [1, 2, 3]})

    validation = (
        Validate(tbl, thresholds=1)
        .row_count_match(3, inverse=True)
        .col_count_match(1, inverse=True)
        .row_count_match(4)
        .interrogate()
    )
    assert [(step.autobrief, step.failure_text) for step in validation.validation_info] == [
        ("Expect that ROWS should be != `3`.", "ROWS should have been != `3`."),
        ("Expect that COLUMNS should be != `1`.", "COLUMNS should have been != `1`."),
        ("Expect that the row count is exactly `4`.", "The row count did not match `4`."),
    ]

    with pytest.raises(AssertionError, match="Step 1: Expect that ROWS should be != `3`."):
        validation.assert_passing()

    # The text is there in every language
    for lang in REPORTING_LANGUAGES:
        steps = Validate(tbl, lang=lang).row_count_match(4, inverse=True).interrogate()
        assert "ROWS" in steps.validation_info[0].autobrief


@pytest.mark.parametrize(
    "count, tol, inverse, target",
    [
        (6, 1, False, "== `6` (±1)"),
        (20, 0.1, False, "== `20` (±2)"),
        (9, (1, 2), False, "== `9` (-1, +2)"),
        (6, (0, 2), False, "== `6` (-0, +2)"),
        (6, 1, True, "!= `6` (±1)"),
    ],
)
def test_row_count_match_text_has_the_tolerance(count, tol, inverse, target):
    tbl = pl.DataFrame({"a": [1, 2, 3, 4, 5]})
    validation = (
        Validate(tbl, thresholds=1).row_count_match(count, tol=tol, inverse=inverse).interrogate()
    )
    step = validation.validation_info[0]

    assert step.autobrief == f"Expect that ROWS should be {target}."
    assert step.failure_text == (None if step.all_passed else f"ROWS should have been {target}.")


@pytest.mark.parametrize("tol", [0, 0.1, (0, 0)])
def test_row_count_match_text_is_exact_without_a_tolerance(tol):
    # A relative tolerance of 10% allows no difference from 5 rows
    tbl = pl.DataFrame({"a": [1, 2, 3, 4, 5]})
    validation = Validate(tbl).row_count_match(5, tol=tol).interrogate()

    assert validation.validation_info[0].autobrief == ("Expect that the row count is exactly `5`.")


@pytest.mark.parametrize("lang", REPORTING_LANGUAGES)
def test_row_count_match_text_has_the_tolerance_in_every_language(lang):
    tbl = pl.DataFrame({"a": [1, 2, 3, 4, 5]})
    validation = Validate(tbl, lang=lang).row_count_match(6, tol=1).interrogate()

    assert "`6` (±1)" in validation.validation_info[0].autobrief


@pytest.mark.parametrize(
    "values, text",
    [
        ([datetime.timedelta(minutes=5), None], b"0:05:00"),
        (pl.Series([1 + 2j, None], dtype=pl.Object), b"(1+2j)"),
    ],
)
def test_report_extract_csv_of_columns_polars_cannot_write(values, text):
    tbl = pl.DataFrame({"x": [1, 2], "y": values})

    validation = Validate(tbl).col_vals_gt("x", 2).interrogate()
    html = validation.get_tabular_report().as_raw_html()

    csv = base64.b64decode(re.search(r"data:text/csv;base64,([^\"]+)", html).group(1))
    assert csv == b"_row_num_,x,y\n1,1," + text + b"\n2,2,\n"


def test_col_vals_between_rejects_an_inclusive_pair_of_the_wrong_length():
    tbl = pl.DataFrame({"x": [1, 2, 3]})

    with pytest.raises(ValueError):
        pb.Validate(tbl).col_vals_between(columns="x", left=1, right=3, inclusive=(True,))


def test_col_vals_outside_rejects_an_inclusive_pair_of_the_wrong_length():
    tbl = pl.DataFrame({"x": [1, 2, 3]})

    with pytest.raises(ValueError):
        pb.Validate(tbl).col_vals_outside(columns="x", left=1, right=3, inclusive=(True,))
