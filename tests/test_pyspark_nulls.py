from __future__ import annotations

import datetime
import os
from decimal import Decimal
import subprocess
import sys

import pytest

PYSPARK_AVAILABLE = False

if os.environ.get("SKIP_PYSPARK_TESTS", "").lower() not in ("true", "1", "yes"):
    try:
        from pyspark.sql import SparkSession
        from pyspark.sql.types import (
            BooleanType,
            DateType,
            DecimalType,
            DoubleType,
            IntegerType,
            StringType,
            StructField,
            StructType,
            TimestampType,
        )

        # Verify Spark can actually start (catches Netty/Java runtime errors)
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

pytestmark = pytest.mark.skipif(not PYSPARK_AVAILABLE, reason="PySpark not available")


from pointblank.missing import MissingSpec
from pointblank.validate import Validate


def get_spark_session() -> SparkSession:
    """Get or create a Spark session for testing."""
    if os.environ.get("SKIP_PYSPARK_TESTS", "").lower() in ("true", "1", "yes"):
        pytest.skip("PySpark tests disabled via SKIP_PYSPARK_TESTS environment variable")

    try:
        return (
            SparkSession.builder.appName("PointblankTests")
            .master("local[1]")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.execution.arrow.pyspark.enabled", "false")
            .config("spark.sql.adaptive.enabled", "false")
            .config("spark.sql.adaptive.coalescePartitions.enabled", "false")
            .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
            .config("spark.driver.memory", "1g")
            .config("spark.driver.maxResultSize", "512m")
            .config("spark.sql.shuffle.partitions", "2")
            .getOrCreate()
        )
    except Exception as e:
        pytest.skip(f"PySpark session could not be created: {e}")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def spark():
    return get_spark_session()


@pytest.fixture
def tbl_nulls_int():
    """Integer table with NULLs in various positions."""
    spark = get_spark_session()
    return spark.createDataFrame(
        [(1, 4, 8), (2, None, None), (None, 6, 8), (4, 7, 8)],
        ["x", "y", "z"],
    )


@pytest.fixture
def tbl_nulls_str():
    """String table with NULLs."""
    spark = get_spark_session()
    return spark.createDataFrame(
        [("alice", "A"), ("bob", None), (None, "B"), ("dave", "C")],
        ["name", "category"],
    )


@pytest.fixture
def tbl_duplicates_nulls():
    """Table with duplicates and NULLs for rows_distinct tests."""
    spark = get_spark_session()
    return spark.createDataFrame(
        [(1, "a"), (2, "b"), (1, "a"), (None, "c"), (None, "c")],
        ["id", "label"],
    )


@pytest.fixture
def tbl_complete_nulls():
    """Table for rows_complete tests with NULLs."""
    spark = get_spark_session()
    return spark.createDataFrame(
        [(1, "a", 10.0), (2, None, 20.0), (None, "c", None), (4, "d", 40.0)],
        ["id", "name", "score"],
    )


@pytest.fixture
def tbl_increasing():
    """Table for increasing/decreasing tests."""
    spark = get_spark_session()
    return spark.createDataFrame(
        [(1, 1), (2, 2), (3, None), (4, 4), (5, 5)],
        ["seq", "val"],
    )


@pytest.fixture
def tbl_decreasing():
    """Table for decreasing tests."""
    spark = get_spark_session()
    return spark.createDataFrame(
        [(1, 5), (2, 4), (3, None), (4, 2), (5, 1)],
        ["seq", "val"],
    )


@pytest.fixture
def tbl_schema():
    """Table with explicit schema for col_schema_match tests."""
    spark = get_spark_session()
    schema = StructType(
        [
            StructField("id", IntegerType(), True),
            StructField("name", StringType(), True),
            StructField("score", DoubleType(), True),
        ]
    )
    return spark.createDataFrame(
        [(1, "alice", 95.0), (2, None, None), (None, "charlie", 80.0)],
        schema,
    )


@pytest.fixture
def tbl_freshness():
    """Table with timestamps for data_freshness tests."""
    spark = get_spark_session()
    now = datetime.datetime.now()
    schema = StructType(
        [
            StructField("id", IntegerType(), True),
            StructField("updated_at", TimestampType(), True),
        ]
    )
    return spark.createDataFrame(
        [
            (1, now - datetime.timedelta(hours=1)),
            (2, now - datetime.timedelta(hours=2)),
            (3, None),
        ],
        schema,
    )


# ---------------------------------------------------------------------------
# Tests: col_vals_in_set / col_vals_not_in_set with NULLs
# ---------------------------------------------------------------------------


class TestColValsInSetNulls:
    def test_in_set_with_nulls(self, tbl_nulls_int):
        """NULLs should count as failures when not in set."""
        v = Validate(tbl_nulls_int).col_vals_in_set(columns="x", set=[1, 2, 4]).interrogate()

        # Row with NULL x should fail
        assert v.n_passed(i=1, scalar=True) == 3
        assert v.n_failed(i=1, scalar=True) == 1

    def test_in_set_with_null_in_set(self, tbl_nulls_int):
        """When None is in the set, NULL values should pass."""
        v = Validate(tbl_nulls_int).col_vals_in_set(columns="x", set=[1, 2, 4, None]).interrogate()

        assert v.n_passed(i=1, scalar=True) == 4
        assert v.n_failed(i=1, scalar=True) == 0

    def test_not_in_set_with_nulls(self, tbl_nulls_int):
        """NULLs with not_in_set."""
        v = Validate(tbl_nulls_int).col_vals_not_in_set(columns="x", set=[99]).interrogate()

        # Non-null values (1, 2, 4) are not in {99} -> pass; the NULL fails
        assert v.n_passed(i=1, scalar=True) == 3
        assert v.n_failed(i=1, scalar=True) == 1

        v = (
            Validate(tbl_nulls_int)
            .col_vals_not_in_set(columns="x", set=[99], na_pass=True)
            .interrogate()
        )

        # With `na_pass=True` the NULL passes
        assert v.n_passed(i=1, scalar=True) == 4
        assert v.n_failed(i=1, scalar=True) == 0

    def test_in_set_string_with_nulls(self, tbl_nulls_str):
        """String column in_set with NULLs."""
        v = (
            Validate(tbl_nulls_str)
            .col_vals_in_set(columns="name", set=["alice", "bob", "dave"])
            .interrogate()
        )

        # NULL name should fail
        assert v.n_passed(i=1, scalar=True) == 3
        assert v.n_failed(i=1, scalar=True) == 1


# ---------------------------------------------------------------------------
# Tests: rows_distinct with NULLs
# ---------------------------------------------------------------------------


class TestRowsDistinctNulls:
    def test_rows_distinct_with_duplicates_and_nulls(self, tbl_duplicates_nulls):
        """Duplicate rows (including NULL duplicates) should fail."""
        v = Validate(tbl_duplicates_nulls).rows_distinct().interrogate()

        # Rows: (1,a), (2,b), (1,a), (None,c), (None,c)
        # Duplicates: (1,a) appears twice, (None,c) appears twice
        # All rows in a duplicate group are non-distinct (fail)
        assert v.n_failed(i=1, scalar=True) == 4

    def test_rows_distinct_subset_with_nulls(self, tbl_duplicates_nulls):
        """rows_distinct with column subset containing NULLs."""
        v = Validate(tbl_duplicates_nulls).rows_distinct(columns_subset=["id"]).interrogate()

        # id values: 1, 2, 1, None, None
        # Duplicates by id: 1 appears twice, None appears twice
        # All rows in a duplicate group are non-distinct (fail)
        assert v.n_failed(i=1, scalar=True) == 4


# ---------------------------------------------------------------------------
# Tests: rows_complete with NULLs
# ---------------------------------------------------------------------------


class TestRowsCompleteNulls:
    def test_rows_complete_all_columns(self, tbl_complete_nulls):
        """rows_complete should fail rows with any NULL."""
        v = Validate(tbl_complete_nulls).rows_complete().interrogate()

        # Row 1: (1, "a", 10.0) - complete
        # Row 2: (2, None, 20.0) - incomplete
        # Row 3: (None, "c", None) - incomplete
        # Row 4: (4, "d", 40.0) - complete
        assert v.n_passed(i=1, scalar=True) == 2
        assert v.n_failed(i=1, scalar=True) == 2

    def test_rows_complete_subset(self, tbl_complete_nulls):
        """rows_complete with column subset."""
        v = Validate(tbl_complete_nulls).rows_complete(columns_subset=["id", "name"]).interrogate()

        # Check only id and name:
        # Row 1: (1, "a") - complete
        # Row 2: (2, None) - incomplete (name is NULL)
        # Row 3: (None, "c") - incomplete (id is NULL)
        # Row 4: (4, "d") - complete
        assert v.n_passed(i=1, scalar=True) == 2
        assert v.n_failed(i=1, scalar=True) == 2


# ---------------------------------------------------------------------------
# Tests: col_vals_increasing / col_vals_decreasing with NULLs
# ---------------------------------------------------------------------------


class TestDirectionNulls:
    @pytest.mark.parametrize("na_pass, expected", [(True, (5, 0)), (False, (4, 1))])
    def test_increasing_with_nulls(self, tbl_increasing, na_pass, expected):
        """With `order_by=`, the NULL fails (unless `na_pass=True`) and doesn't break the order."""
        v = (
            Validate(tbl_increasing)
            .col_vals_increasing(columns="val", na_pass=na_pass, order_by="seq")
            .interrogate()
        )

        assert (v.n_passed(i=1, scalar=True), v.n_failed(i=1, scalar=True)) == expected

    @pytest.mark.parametrize("na_pass, expected", [(True, (5, 0)), (False, (4, 1))])
    def test_decreasing_with_nulls(self, tbl_decreasing, na_pass, expected):
        v = (
            Validate(tbl_decreasing)
            .col_vals_decreasing(columns="val", na_pass=na_pass, order_by="seq")
            .interrogate()
        )

        assert (v.n_passed(i=1, scalar=True), v.n_failed(i=1, scalar=True)) == expected

    def test_without_order_by_is_eval_error(self, tbl_increasing, tbl_decreasing):
        """PySpark DataFrames have no row order, so the step needs `order_by=`."""
        for v in [
            Validate(tbl_increasing).col_vals_increasing(columns="val").interrogate(),
            Validate(tbl_decreasing).col_vals_decreasing(columns="val").interrogate(),
        ]:
            step = v.validation_info[0]
            assert step.eval_error is True
            assert "order_by=" in step.notes["eval_error"]["text"]

    def test_date_column(self, spark):
        dates = [datetime.date(2024, 1, d) for d in (1, 3, 2)] + [None, datetime.date(2024, 1, 5)]
        tbl = spark.createDataFrame(list(enumerate(dates)), "seq int, val date")
        v = (
            Validate(tbl)
            .col_vals_increasing(columns="val", order_by="seq")
            .col_vals_decreasing(columns="val", order_by="seq", allow_stationary=True)
            .interrogate()
        )

        assert v.n_passed(scalar=False) == {1: 3, 2: 2}
        assert v.n_failed(scalar=False) == {1: 2, 2: 3}

    def test_missing_codes_are_skipped(self, spark):
        """The 2 is compared with the 3, not with the -99 code."""
        tbl = spark.createDataFrame(
            [(1, 1.0), (2, float("nan")), (3, 3.0), (4, -99.0), (5, None), (6, 2.0)],
            "seq int, val double",
        )
        spec = MissingSpec(reasons={-99: "refused"})
        v = Validate(tbl).col_vals_increasing(columns="val", order_by="seq", missing=spec)

        assert v.interrogate().n_failed(i=1, scalar=True) == 1

    def test_string_column_is_eval_error(self, spark):
        tbl = spark.createDataFrame([(1, "a"), (2, "b")], "seq int, val string")
        v = Validate(tbl).col_vals_increasing(columns="val", order_by="seq").interrogate()

        assert v.validation_info[0].eval_error is True


# ---------------------------------------------------------------------------
# Tests: col_schema_match with PySpark
# ---------------------------------------------------------------------------


class TestColSchemaMatch:
    def test_schema_match_basic(self, tbl_schema):
        """Basic schema match on PySpark table."""
        from pointblank.schema import Schema

        schema = Schema(
            columns=[
                ("id", "Int32"),
                ("name", "String"),
                ("score", "Float64"),
            ]
        )

        v = Validate(tbl_schema).col_schema_match(schema=schema).interrogate()
        assert v.n_passed(i=1, scalar=True) == 1

    def test_schema_match_wrong_column(self, tbl_schema):
        """Schema mismatch when column name is wrong."""
        from pointblank.schema import Schema

        schema = Schema(
            columns=[
                ("id", "Int32"),
                ("wrong_name", "String"),
                ("score", "Float64"),
            ]
        )

        v = Validate(tbl_schema).col_schema_match(schema=schema).interrogate()
        assert v.n_failed(i=1, scalar=True) == 1

    def test_col_exists_with_nulls(self, tbl_schema):
        """col_exists should work regardless of NULL values in the column."""
        v = (
            Validate(tbl_schema)
            .col_exists(columns="id")
            .col_exists(columns="name")
            .col_exists(columns="nonexistent")
            .interrogate()
        )

        assert v.n_passed(i=1, scalar=True) == 1
        assert v.n_passed(i=2, scalar=True) == 1
        assert v.n_failed(i=3, scalar=True) == 1


# ---------------------------------------------------------------------------
# Tests: col_vals_expr with PySpark
# ---------------------------------------------------------------------------


class TestColValsExpr:
    def test_expr_narwhals(self, tbl_nulls_int):
        """A Narwhals expression runs on PySpark; the null comparison (row 2) fails."""
        import narwhals as nw

        v = Validate(tbl_nulls_int).col_vals_expr(expr=nw.col("z") == 8).interrogate()

        assert v.n_passed(i=1, scalar=True) == 3
        assert v.n_failed(i=1, scalar=True) == 1

    def test_expr_pyspark_column(self, tbl_nulls_int):
        """A function returning a PySpark Column runs on PySpark."""
        from pyspark.sql import functions as F

        v = Validate(tbl_nulls_int).col_vals_expr(expr=lambda df: F.col("z") == 8).interrogate()

        assert v.n_passed(i=1, scalar=True) == 3
        assert v.n_failed(i=1, scalar=True) == 1

    def test_expr_unsupported_result_is_eval_error(self, tbl_nulls_int):
        """A result that isn't a column expression marks the step as an evaluation error."""
        from pyspark.sql import functions as F

        v = (
            Validate(tbl_nulls_int)
            .col_vals_expr(expr=lambda df: df.withColumn("pb_is_good_", F.col("z") == 8))
            .col_vals_not_null("x")
            .interrogate()
        )

        assert v.validation_info[0].eval_error is True
        assert v.n_failed(i=2, scalar=True) == 1


# ---------------------------------------------------------------------------
# Tests: conjointly / specially with NULLs
# ---------------------------------------------------------------------------


class TestConjointlyNulls:
    def test_conjointly_with_nulls(self, tbl_nulls_int):
        """Conjoint validation with NULLs in data."""
        v = (
            Validate(tbl_nulls_int)
            .conjointly(
                lambda df: df["x"] > 0,
                lambda df: df["z"] == 8,
            )
            .interrogate()
        )

        # Row 1: x=1>0 AND z=8==8 -> True
        # Row 2: x=2>0 AND z=None==8 -> NULL, which fails
        # Row 3: x=None>0 AND z=8==8 -> NULL, which fails
        # Row 4: x=4>0 AND z=8==8 -> True
        assert v.n_passed(i=1, scalar=True) == 2
        assert v.n_failed(i=1, scalar=True) == 2


class TestSpeciallyNulls:
    def test_specially_with_null_data(self, tbl_nulls_int):
        """specially() validation receives the data and can inspect NULLs."""

        def check_no_nulls_in_x(data):
            from pyspark.sql import functions as F

            null_count = data.filter(F.col("x").isNull()).count()
            return [null_count == 0]

        v = Validate(tbl_nulls_int).specially(expr=check_no_nulls_in_x).interrogate()

        # There IS a null in x, so the check should fail
        assert v.n_failed(i=1, scalar=True) == 1


# ---------------------------------------------------------------------------
# Tests: data_freshness with PySpark
# ---------------------------------------------------------------------------


class TestDataFreshness:
    def test_data_freshness_with_nulls(self, tbl_freshness):
        """data_freshness should handle NULLs gracefully (use max of non-null values)."""
        v = (
            Validate(tbl_freshness)
            .data_freshness(column="updated_at", max_age="24 hours")
            .interrogate()
        )

        # Most recent non-null timestamp is ~1 hour ago, which is < 24 hours
        assert v.n_passed(i=1, scalar=True) == 1

    def test_data_freshness_within_bounds(self, tbl_freshness):
        """data_freshness fails when data is too old."""
        v = (
            Validate(tbl_freshness)
            .data_freshness(column="updated_at", max_age="30 minutes")
            .interrogate()
        )

        # Most recent is ~1 hour ago, which is > 30 minutes
        assert v.n_failed(i=1, scalar=True) == 1


# ---------------------------------------------------------------------------
# Tests: tbl_match with PySpark
# ---------------------------------------------------------------------------


class TestTblMatch:
    def test_tbl_match_identical(self, spark):
        """tbl_match with identical tables."""
        tbl1 = spark.createDataFrame([(1, "a"), (2, "b")], ["id", "val"])
        tbl2 = spark.createDataFrame([(1, "a"), (2, "b")], ["id", "val"])

        v = Validate(tbl1).tbl_match(tbl_compare=tbl2).interrogate()
        assert v.all_passed()
        assert v.n_passed(i=1, scalar=True) == 2  # one test unit per row

    def test_tbl_match_different_data(self, spark):
        """tbl_match with different data."""
        tbl1 = spark.createDataFrame([(1, "a"), (2, "b")], ["id", "val"])
        tbl2 = spark.createDataFrame([(1, "a"), (2, "x")], ["id", "val"])

        v = Validate(tbl1).tbl_match(tbl_compare=tbl2).interrogate()
        assert not v.all_passed()
        assert v.n_failed(i=1, scalar=True) == 1  # only the second row differs

    def test_tbl_match_with_nulls(self, spark):
        """tbl_match with NULLs in both tables (matching NULLs)."""
        tbl1 = spark.createDataFrame([(1, "a"), (2, None)], ["id", "val"])
        tbl2 = spark.createDataFrame([(1, "a"), (2, None)], ["id", "val"])

        v = Validate(tbl1).tbl_match(tbl_compare=tbl2).interrogate()
        assert v.all_passed()
        assert v.n_passed(i=1, scalar=True) == 2  # one test unit per row

    def test_tbl_match_null_mismatch(self, spark):
        """tbl_match where one table has NULL but the other doesn't."""
        tbl1 = spark.createDataFrame([(1, "a"), (2, None)], ["id", "val"])
        tbl2 = spark.createDataFrame([(1, "a"), (2, "b")], ["id", "val"])

        v = Validate(tbl1).tbl_match(tbl_compare=tbl2).interrogate()
        assert not v.all_passed()
        assert v.n_failed(i=1, scalar=True) == 1  # only the second row differs

    def test_tbl_match_keyed(self, spark):
        """tbl_match aligned by key (row order doesn't matter; null keys can't be matched)."""
        tbl1 = spark.createDataFrame(
            [(1, 10.0), (2, 20.5), (4, 40.0), (None, 5.0)], ["id", "amount"]
        )
        tbl2 = spark.createDataFrame(
            [(2, 20.0), (1, 10.0), (3, 30.0), (None, 5.0)], ["id", "amount"]
        )

        v = Validate(tbl1).tbl_match(tbl_compare=tbl2, keys="id").interrogate()
        # id 1 matches; 2 changed; 3 missing; 4 extra; the null-key rows are missing/extra
        assert v.n(i=1, scalar=True) == 6
        assert v.n_passed(i=1, scalar=True) == 1
        assert len(v.get_data_extracts(i=1, frame=True)) == 5

    def test_tbl_reconcile(self, spark):
        """tbl_reconcile on sums by group (null-key groups are matched with each other)."""
        tbl1 = spark.createDataFrame(
            [("a", 10.0), ("b", 20.5), ("d", 40.0), (None, 5.0)], ["grp", "amount"]
        )
        tbl2 = spark.createDataFrame(
            [("a", 4.0), ("a", 6.0), ("b", 20.0), ("c", 30.0), (None, 5.0)], ["grp", "amount"]
        )

        v = (
            Validate(tbl1)
            .tbl_reconcile(tbl_compare=tbl2, keys="grp", measures="amount")
            .interrogate()
        )
        # a and the null group reconcile; b changed; c missing; d extra
        assert v.n(i=1, scalar=True) == 5
        assert v.n_passed(i=1, scalar=True) == 2


# ---------------------------------------------------------------------------
# Tests: col_pct_null with PySpark
# ---------------------------------------------------------------------------


class TestColPctNull:
    def test_col_pct_null_passes(self, tbl_nulls_int):
        """col_pct_null passes when NULL percentage matches."""
        # x has 1 NULL out of 4 rows = 25%
        v = Validate(tbl_nulls_int).col_pct_null(columns="x", p=0.25).interrogate()
        assert v.n_passed(i=1, scalar=True) == 1

    def test_col_pct_null_fails(self, tbl_nulls_int):
        """col_pct_null fails when NULL percentage doesn't match."""
        # x has 1 NULL out of 4 = 25%, but we expect 50%
        v = Validate(tbl_nulls_int).col_pct_null(columns="x", p=0.5).interrogate()
        assert v.n_failed(i=1, scalar=True) == 1

    def test_col_pct_null_zero_nulls(self, spark):
        """col_pct_null with no NULLs."""
        tbl = spark.createDataFrame([(1,), (2,), (3,)], ["val"])
        v = Validate(tbl).col_pct_null(columns="val", p=0.0).interrogate()
        assert v.n_passed(i=1, scalar=True) == 1


# ---------------------------------------------------------------------------
# Tests: Comparison validations with NULLs and na_pass combinations
# ---------------------------------------------------------------------------


class TestComparisonNaPass:
    """Comprehensive test of all comparison operators with na_pass=True/False."""

    def test_gt_na_pass_true(self, tbl_nulls_int):
        v = Validate(tbl_nulls_int).col_vals_gt(columns="x", value=0, na_pass=True).interrogate()
        # x = [1, 2, NULL, 4] -> all pass with na_pass=True
        assert v.n_passed(i=1, scalar=True) == 4

    def test_gt_na_pass_false(self, tbl_nulls_int):
        v = Validate(tbl_nulls_int).col_vals_gt(columns="x", value=0, na_pass=False).interrogate()
        # x = [1, 2, NULL, 4] -> NULL fails
        assert v.n_passed(i=1, scalar=True) == 3
        assert v.n_failed(i=1, scalar=True) == 1

    def test_lt_na_pass_true(self, tbl_nulls_int):
        v = Validate(tbl_nulls_int).col_vals_lt(columns="x", value=10, na_pass=True).interrogate()
        assert v.n_passed(i=1, scalar=True) == 4

    def test_lt_na_pass_false(self, tbl_nulls_int):
        v = Validate(tbl_nulls_int).col_vals_lt(columns="x", value=10, na_pass=False).interrogate()
        assert v.n_passed(i=1, scalar=True) == 3
        assert v.n_failed(i=1, scalar=True) == 1

    def test_eq_na_pass_true(self, tbl_nulls_int):
        v = Validate(tbl_nulls_int).col_vals_eq(columns="z", value=8, na_pass=True).interrogate()
        # z = [8, NULL, 8, 8] -> all pass with na_pass=True
        assert v.n_passed(i=1, scalar=True) == 4

    def test_eq_na_pass_false(self, tbl_nulls_int):
        v = Validate(tbl_nulls_int).col_vals_eq(columns="z", value=8, na_pass=False).interrogate()
        # z = [8, NULL, 8, 8] -> NULL fails
        assert v.n_passed(i=1, scalar=True) == 3
        assert v.n_failed(i=1, scalar=True) == 1

    def test_ne_na_pass_true(self, tbl_nulls_int):
        v = Validate(tbl_nulls_int).col_vals_ne(columns="z", value=7, na_pass=True).interrogate()
        # z = [8, NULL, 8, 8] -> 8!=7 for all non-null, NULL passes with na_pass
        assert v.n_passed(i=1, scalar=True) == 4

    def test_ne_na_pass_false(self, tbl_nulls_int):
        v = Validate(tbl_nulls_int).col_vals_ne(columns="z", value=7, na_pass=False).interrogate()
        # z = [8, NULL, 8, 8] -> NULL fails
        assert v.n_passed(i=1, scalar=True) == 3
        assert v.n_failed(i=1, scalar=True) == 1

    def test_ge_na_pass_true(self, tbl_nulls_int):
        v = Validate(tbl_nulls_int).col_vals_ge(columns="x", value=1, na_pass=True).interrogate()
        assert v.n_passed(i=1, scalar=True) == 4

    def test_ge_na_pass_false(self, tbl_nulls_int):
        v = Validate(tbl_nulls_int).col_vals_ge(columns="x", value=1, na_pass=False).interrogate()
        assert v.n_passed(i=1, scalar=True) == 3
        assert v.n_failed(i=1, scalar=True) == 1

    def test_le_na_pass_true(self, tbl_nulls_int):
        v = Validate(tbl_nulls_int).col_vals_le(columns="x", value=4, na_pass=True).interrogate()
        assert v.n_passed(i=1, scalar=True) == 4

    def test_le_na_pass_false(self, tbl_nulls_int):
        v = Validate(tbl_nulls_int).col_vals_le(columns="x", value=4, na_pass=False).interrogate()
        assert v.n_passed(i=1, scalar=True) == 3
        assert v.n_failed(i=1, scalar=True) == 1

    def test_between_na_pass_true(self, tbl_nulls_int):
        v = (
            Validate(tbl_nulls_int)
            .col_vals_between(columns="x", left=0, right=10, na_pass=True)
            .interrogate()
        )
        assert v.n_passed(i=1, scalar=True) == 4

    def test_between_na_pass_false(self, tbl_nulls_int):
        v = (
            Validate(tbl_nulls_int)
            .col_vals_between(columns="x", left=0, right=10, na_pass=False)
            .interrogate()
        )
        assert v.n_passed(i=1, scalar=True) == 3
        assert v.n_failed(i=1, scalar=True) == 1

    def test_outside_na_pass_true(self, tbl_nulls_int):
        v = (
            Validate(tbl_nulls_int)
            .col_vals_outside(columns="x", left=10, right=20, na_pass=True)
            .interrogate()
        )
        # x = [1, 2, NULL, 4] -> all are outside [10, 20]
        assert v.n_passed(i=1, scalar=True) == 4

    def test_outside_na_pass_false(self, tbl_nulls_int):
        v = (
            Validate(tbl_nulls_int)
            .col_vals_outside(columns="x", left=10, right=20, na_pass=False)
            .interrogate()
        )
        assert v.n_passed(i=1, scalar=True) == 3
        assert v.n_failed(i=1, scalar=True) == 1


# ---------------------------------------------------------------------------
# Tests: col_vals_regex with NULLs on PySpark
# ---------------------------------------------------------------------------


class TestRegexNulls:
    def test_regex_na_pass_true(self, tbl_nulls_str):
        """Regex with na_pass=True should pass NULLs."""
        v = (
            Validate(tbl_nulls_str)
            .col_vals_regex(columns="name", pattern=r"^[a-z]+$", na_pass=True)
            .interrogate()
        )
        # name = ["alice", "bob", NULL, "dave"] -> all pass
        assert v.n_passed(i=1, scalar=True) == 4

    def test_regex_na_pass_false(self, tbl_nulls_str):
        """Regex with na_pass=False should fail NULLs."""
        v = (
            Validate(tbl_nulls_str)
            .col_vals_regex(columns="name", pattern=r"^[a-z]+$", na_pass=False)
            .interrogate()
        )
        # NULL should fail
        assert v.n_passed(i=1, scalar=True) == 3
        assert v.n_failed(i=1, scalar=True) == 1


# ---------------------------------------------------------------------------
# Tests: Multi-step validation pipeline with NULLs
# ---------------------------------------------------------------------------


class TestAggregateNulls:
    def test_decimal_aggregates(self, spark):
        schema = StructType([StructField("d", DecimalType(10, 2))])
        values = [(Decimal("1.00"),), (Decimal("2.00"),), (None,), (Decimal("2.00"),)]
        v = (
            Validate(spark.createDataFrame(values, schema))
            .col_sum_eq(columns="d", value=5)
            .col_avg_eq(columns="d", value=Decimal("5") / 3)
            .col_sd_eq(columns="d", value=3**-0.5, tol=1e-9)
            .interrogate()
        )

        assert [step.all_passed for step in v.validation_info] == [True, True, True]

    @pytest.mark.parametrize(
        ("values", "expected"),
        [
            ([True, False, True, True], [3, 0.75, 0.5]),
            ([True, None, False, True], [2, 2 / 3, 3**-0.5]),
            ([True], [1, 1, None]),
            ([None, None], [0, None, None]),
            ([], [0, None, None]),
        ],
        ids=["no-nulls", "nulls", "one-value", "all-null", "empty"],
    )
    def test_boolean_aggregates(self, spark, values, expected):
        schema = StructType([StructField("b", BooleanType()), StructField("i", IntegerType())])
        rows = [(value, None if value is None else int(value)) for value in values]
        tbl = spark.createDataFrame(rows, schema)

        # The aggregates are the same as for a column of 0 and 1 (`None` is for a missing one)
        for column in ["i", "b"]:
            v = (
                Validate(tbl)
                .col_sum_ge(columns=column, value=0)
                .col_avg_ge(columns=column, value=0)
                .col_sd_ge(columns=column, value=0)
                .interrogate()
            )
            for step, value in zip(v.validation_info, expected):
                assert step.eval_error is (True if value is None else None)
                if value is not None:
                    assert step.val_info["actual"] == pytest.approx(value)

    def test_missing_aggregates_are_eval_errors(self, spark):
        schema = StructType([StructField("x", DoubleType()), StructField("s", StringType())])
        tbl = spark.createDataFrame([(1.0, "a"), (None, "b")], schema)
        v = (
            Validate(tbl)
            .col_avg_gt(columns="x", value=0)
            .col_sd_gt(columns="x", value=0)
            .col_sum_gt(columns="s", value=0)
            .interrogate()
        )

        assert [step.eval_error for step in v.validation_info] == [None, True, True]
        assert "fewer than two" in v.validation_info[1].notes["eval_error"]["text"]
        assert "dtype String" in v.validation_info[2].notes["eval_error"]["text"]


class TestMultiStepNulls:
    def test_full_pipeline_with_nulls(self, tbl_nulls_int):
        """Run multiple validations in one pipeline on data with NULLs."""
        v = (
            Validate(tbl_nulls_int)
            .col_vals_gt(columns="x", value=0, na_pass=True)
            .col_vals_le(columns="x", value=10, na_pass=False)
            .col_vals_in_set(columns="z", set=[8])
            .col_vals_not_null(columns="x")
            .col_vals_null(columns="x")
            .rows_complete()
            .col_exists(columns="x")
            .row_count_match(count=4)
            .col_count_match(count=3)
            .interrogate()
        )

        # Step 1: col_vals_gt with na_pass=True -> all pass
        assert v.n_passed(i=1, scalar=True) == 4
        # Step 2: col_vals_le with na_pass=False -> NULL fails
        assert v.n_failed(i=2, scalar=True) == 1
        # Step 3: col_vals_in_set z in {8} -> NULL z fails
        assert v.n_failed(i=3, scalar=True) == 1
        # Step 4: col_vals_not_null -> 1 NULL in x
        assert v.n_failed(i=4, scalar=True) == 1
        # Step 5: col_vals_null -> only 1 NULL in x
        assert v.n_passed(i=5, scalar=True) == 1
        # Step 6: rows_complete -> rows with any NULL fail
        assert v.n_failed(i=6, scalar=True) == 2
        # Step 7: col_exists -> passes
        assert v.n_passed(i=7, scalar=True) == 1
        # Step 8: row_count_match -> passes
        assert v.n_passed(i=8, scalar=True) == 1
        # Step 9: col_count_match -> passes
        assert v.n_passed(i=9, scalar=True) == 1
