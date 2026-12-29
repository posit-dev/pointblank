import pytest
from decimal import Decimal
from itertools import product

from pointblank import Validate, ref
import polars as pl
import narwhals as nw
from pointblank._agg import (
    load_validation_method_grid,
    is_valid_agg,
    split_agg_name,
    resolve_agg_registries,
    agg_sum,
    agg_avg,
    agg_sd,
    comp_eq,
    comp_gt,
    comp_ge,
    comp_lt,
    comp_le,
    _generic_between,
    register,
    AGGREGATOR_REGISTRY,
    COMPARATOR_REGISTRY,
)


@pytest.fixture
def simple_pl() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "a": [1, 1, 1, None],
            "b": [2, 2, 2, None],
            "c": [3, 3, 3, None],
        }
    )


@pytest.mark.parametrize(
    "tol",
    [
        (0, 0),
        (1, 1),
        (100, 100),
        0,
    ],
)
def test_sums_old(tol, simple_pl) -> None:
    v = Validate(simple_pl).col_sum_eq("a", 3, tol=tol).interrogate()

    v.assert_passing()

    v.get_tabular_report()


# TODO: Expand expression types
# TODO: Expand table types
@pytest.mark.parametrize(
    ("method", "vals"),
    [
        # Sum -> 3, 6, 9
        ("col_sum_eq", (3, 6, 9)),
        ("col_sum_gt", (2, 5, 8)),
        ("col_sum_ge", (3, 6, 9)),
        ("col_sum_lt", (4, 7, 10)),
        ("col_sum_le", (3, 6, 9)),
        # Average -> 1, 2, 3
        ("col_avg_eq", (1, 2, 3)),
        ("col_avg_gt", (0, 1, 2)),
        ("col_avg_ge", (1, 2, 3)),
        ("col_avg_lt", (2, 3, 4)),
        ("col_avg_le", (1, 2, 3)),
        # Standard Deviation -> 0, 0, 0
        ("col_sd_eq", (0, 0, 0)),
        ("col_sd_gt", (-1, -1, -1)),
        ("col_sd_ge", (0, 0, 0)),
        ("col_sd_lt", (1, 1, 1)),
        ("col_sd_le", (0, 0, 0)),
    ],
)
def test_aggs(simple_pl: pl.DataFrame, method: str, vals: tuple[int, int, int]):
    v = Validate(simple_pl)
    for col, val in zip(["a", "b", "c"], vals):
        v = getattr(v, method)(col, val)
    v = v.interrogate()

    v.assert_passing()


@pytest.fixture
def simple_pl() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "a": [1, 1, 1, None],
            "b": [2, 2, 2, None],
            "c": [3, 3, 3, None],
        }
    )


@pytest.fixture
def varied_pl() -> pl.DataFrame:
    """DataFrame with varied values for testing standard deviation"""
    return pl.DataFrame(
        {
            "low_variance": [5, 5, 5, 5, 5],
            "high_variance": [1, 5, 10, 15, 20],
            "mixed": [1, 2, 3, 4, 5],
        }
    )


@pytest.fixture
def edge_case_pl() -> pl.DataFrame:
    """DataFrame with edge cases: single value, all nulls, mixed nulls"""
    return pl.DataFrame(
        {
            "single_value": [42, None, None, None],
            "all_nulls": [None, None, None, None],
            "mostly_nulls": [1, None, None, None],
            "no_nulls": [1, 2, 3, 4],
        }
    )


@pytest.fixture
def negative_pl() -> pl.DataFrame:
    """DataFrame with negative numbers"""
    return pl.DataFrame(
        {
            "all_negative": [-1, -2, -3, -4],
            "mixed_signs": [-2, -1, 1, 2],
            "zeros": [0, 0, 0, 0],
        }
    )


@pytest.fixture
def large_values_pl() -> pl.DataFrame:
    """DataFrame with large values to test numerical stability"""
    return pl.DataFrame(
        {
            "large": [1_000_000, 1_000_000, 1_000_000],
            "very_large": [1e10, 1e10, 1e10],
            "small_decimals": [0.001, 0.002, 0.003],
        }
    )


# Original test
@pytest.mark.parametrize(
    ("method", "vals"),
    [
        ("col_sum_eq", (3, 6, 9)),
        ("col_sum_gt", (2, 5, 8)),
        ("col_sum_ge", (3, 6, 9)),
        ("col_sum_lt", (4, 7, 10)),
        ("col_sum_le", (3, 6, 9)),
        ("col_avg_eq", (1, 2, 3)),
        ("col_avg_gt", (0, 1, 2)),
        ("col_avg_ge", (1, 2, 3)),
        ("col_avg_lt", (2, 3, 4)),
        ("col_avg_le", (1, 2, 3)),
        ("col_sd_eq", (0, 0, 0)),
        ("col_sd_gt", (-1, -1, -1)),
        ("col_sd_ge", (0, 0, 0)),
        ("col_sd_lt", (1, 1, 1)),
        ("col_sd_le", (0, 0, 0)),
    ],
)
def test_aggs(simple_pl: pl.DataFrame, method: str, vals: tuple[int, int, int]):
    v = Validate(simple_pl)
    for col, val in zip(["a", "b", "c"], vals):
        getattr(v, method)(col, val)
    v = v.interrogate()
    v.assert_passing()


# Test with varied standard deviations
def test_aggs_with_variance(varied_pl: pl.DataFrame):
    v = Validate(varied_pl)

    # Low variance column should have SD close to 0
    v.col_sd_lt("low_variance", 0.1)
    v.col_sd_eq("low_variance", 0)

    # High variance column
    v.col_sd_gt("high_variance", 5)

    # Mixed values
    v.col_sd_ge("mixed", 1)

    v = v.interrogate()
    v.assert_passing()


# Test negative numbers
@pytest.mark.parametrize(
    ("method", "col", "val", "should_pass"),
    [
        # Negative sums
        ("col_sum_eq", "all_negative", -10, True),
        ("col_sum_lt", "all_negative", -9, True),
        ("col_sum_gt", "all_negative", -11, True),
        # Mixed signs sum to zero
        ("col_sum_eq", "mixed_signs", 0, True),
        # Zeros
        ("col_sum_eq", "zeros", 0, True),
        ("col_avg_eq", "zeros", 0, True),
        ("col_sd_eq", "zeros", 0, True),
        # Negative averages
        ("col_avg_eq", "all_negative", -2.5, True),
        ("col_avg_lt", "all_negative", -2, True),
    ],
)
def test_negative_values(
    negative_pl: pl.DataFrame, method: str, col: str, val: float, should_pass: bool
):
    v = Validate(negative_pl)
    v = getattr(v, method)(col, val).interrogate()

    if should_pass:
        v.assert_passing()
    else:
        with pytest.raises(AssertionError):
            v.assert_passing()


# Test edge cases with nulls
@pytest.mark.parametrize(
    ("method", "col", "val", "should_handle"),
    [
        # Single non-null value
        ("col_sum_eq", "single_value", 42, True),
        ("col_avg_eq", "single_value", 42, True),
        ("col_sd_eq", "single_value", 0, True),  # SD of single value is 0
        # Mostly nulls
        ("col_sum_eq", "mostly_nulls", 1, True),
        ("col_avg_eq", "mostly_nulls", 1, True),
        # No nulls
        ("col_sum_eq", "no_nulls", 10, True),
        ("col_avg_eq", "no_nulls", 2.5, True),
    ],
)
@pytest.mark.xfail(reason="Have some work to do here")
def test_edge_cases_with_nulls(
    edge_case_pl: pl.DataFrame, method: str, col: str, val: float, should_handle: bool
):
    v = Validate(edge_case_pl)
    v = getattr(v, method)(col, val)
    v = v.interrogate()
    v.assert_passing()


# Test boundary conditions
@pytest.mark.parametrize(
    ("method", "col", "exact_val", "just_below", "just_above"),
    [
        ("col_sum", "a", 3, 2.99, 3.01),
        ("col_avg", "b", 2, 1.99, 2.01),
        ("col_sd", "c", 0, -0.01, 0.01),
    ],
)
def test_boundary_conditions(
    simple_pl: pl.DataFrame,
    method: str,
    col: str,
    exact_val: float,
    just_below: float,
    just_above: float,
):
    # Test exact equality
    v = Validate(simple_pl)
    getattr(v, f"{method}_eq")(col, exact_val)
    v.interrogate().assert_passing()

    # Test greater than (just below should pass)
    v = Validate(simple_pl)
    getattr(v, f"{method}_gt")(col, just_below)
    v.interrogate().assert_passing()

    # Test less than (just above should pass)
    v = Validate(simple_pl)
    getattr(v, f"{method}_lt")(col, just_above)
    v.interrogate().assert_passing()

    # Test greater than or equal
    v = Validate(simple_pl)
    getattr(v, f"{method}_ge")(col, exact_val)
    v.interrogate().assert_passing()

    # Test less than or equal
    v = Validate(simple_pl)
    getattr(v, f"{method}_le")(col, exact_val)
    v.interrogate().assert_passing()


# Test large values
def test_large_values(large_values_pl: pl.DataFrame):
    v = Validate(large_values_pl)

    # Large values
    v = v.col_sum_eq("large", 3_000_000)
    v = v.col_avg_eq("large", 1_000_000)

    # Very large values
    v = v.col_sum_eq("very_large", 3e10)
    v = v.col_avg_eq("very_large", 1e10)

    # Small decimals
    v = v.col_sum_eq("small_decimals", 0.006)
    v = v.col_avg_eq("small_decimals", 0.002)

    v = v.interrogate()
    v.assert_passing()


# Test multiple assertions on same column
def test_multiple_assertions_same_column(simple_pl: pl.DataFrame):
    v = Validate(simple_pl)

    # Multiple checks on column 'a'
    v = v.col_sum_eq("a", 3)
    v = v.col_sum_ge("a", 3)
    v = v.col_sum_le("a", 3)
    v = v.col_avg_eq("a", 1)
    v = v.col_sd_eq("a", 0)

    v = v.interrogate()
    v.assert_passing()


# Test chaining all comparison operators
def test_all_operators_chained(simple_pl: pl.DataFrame):
    v = Validate(simple_pl)

    # Test all operators work together
    v = v.col_sum_gt("a", 2)
    v = v.col_sum_lt("a", 4)
    v = v.col_avg_ge("b", 2)
    v = v.col_avg_le("b", 2)
    v = v.col_sd_eq("c", 0)

    v = v.interrogate()
    v.assert_passing()


# Test failure cases
@pytest.mark.parametrize(
    ("method", "col", "val"),
    [
        ("col_sum_eq", "a", 999),  # Wrong sum
        ("col_sum_gt", "a", 10),  # Sum not greater
        ("col_avg_lt", "b", 1),  # Avg not less than
        ("col_sd_gt", "c", 5),  # SD not greater
    ],
)
def test_expected_failures(simple_pl: pl.DataFrame, method: str, col: str, val: float):
    v = Validate(simple_pl)

    v = getattr(v, method)(col, val).interrogate()

    with pytest.raises(AssertionError):
        v.assert_passing()


# Test with floating point precision
def test_floating_point_precision():
    df = pl.DataFrame(
        {
            "precise": [1.1, 2.2, 3.3],
            "imprecise": [0.1 + 0.2, 0.2 + 0.3, 0.3 + 0.4],  # Classic floating point issues
        }
    )

    v: Validate = Validate(df)

    # Sum might not be exactly 6.6 due to floating point
    v = v.col_sum_ge("precise", 6.5)
    v = v.col_sum_le("precise", 6.7)

    v = v.interrogate()
    v.assert_passing()


# Test with extreme standard deviations
def test_extreme_standard_deviations():
    df = pl.DataFrame(
        {
            "uniform": [5, 5, 5, 5, 5],
            "extreme_range": [1, 1000, 1, 1000, 1],
        }
    )

    Validate(df).col_sd_eq("uniform", 0).col_sd_gt(
        "extreme_range", 400
    ).interrogate().assert_passing()


def test_all_methods_can_be_accessed():
    v = Validate(pl.DataFrame())

    for meth in load_validation_method_grid():
        assert hasattr(v, meth)


def test_invalid_agg():
    assert not is_valid_agg("not_a_real_method")
    assert is_valid_agg("col_sum_eq")


# =====================
# Reference Data Tests
# =====================


@pytest.fixture
def reference_data() -> pl.DataFrame:
    """Reference data for comparison tests."""
    return pl.DataFrame(
        {
            "a": [1, 1, 1],  # sum=3, avg=1, sd=0
            "b": [2, 2, 2],  # sum=6, avg=2, sd=0
            "c": [3, 3, 3],  # sum=9, avg=3, sd=0
        }
    )


@pytest.fixture
def matching_data() -> pl.DataFrame:
    """Data that matches the reference data."""
    return pl.DataFrame(
        {
            "a": [1, 1, 1],  # sum=3, avg=1, sd=0
            "b": [2, 2, 2],  # sum=6, avg=2, sd=0
            "c": [3, 3, 3],  # sum=9, avg=3, sd=0
        }
    )


@pytest.fixture
def different_data() -> pl.DataFrame:
    """Data with different values than reference."""
    return pl.DataFrame(
        {
            "a": [2, 2, 2],  # sum=6, avg=2, sd=0
            "b": [3, 3, 3],  # sum=9, avg=3, sd=0
            "c": [4, 4, 4],  # sum=12, avg=4, sd=0
        }
    )


def test_ref_sum_eq_matching(matching_data, reference_data):
    """Test that sum matches between identical data and reference."""
    v = (
        Validate(data=matching_data, reference=reference_data)
        .col_sum_eq("a", ref("a"))
        .col_sum_eq("b", ref("b"))
        .col_sum_eq("c", ref("c"))
        .interrogate()
    )
    v.assert_passing()


def test_ref_avg_eq_matching(matching_data, reference_data):
    """Test that avg matches between identical data and reference."""
    v = (
        Validate(data=matching_data, reference=reference_data)
        .col_avg_eq("a", ref("a"))
        .col_avg_eq("b", ref("b"))
        .col_avg_eq("c", ref("c"))
        .interrogate()
    )
    v.assert_passing()


def test_ref_sd_eq_matching(matching_data, reference_data):
    """Test that sd matches between identical data and reference."""
    v = (
        Validate(data=matching_data, reference=reference_data)
        .col_sd_eq("a", ref("a"))
        .col_sd_eq("b", ref("b"))
        .col_sd_eq("c", ref("c"))
        .interrogate()
    )
    v.assert_passing()


def test_ref_sum_gt(different_data, reference_data):
    """Test that sum of different data is greater than reference."""
    # different_data.a sum=6 > reference_data.a sum=3
    v = (
        Validate(data=different_data, reference=reference_data)
        .col_sum_gt("a", ref("a"))
        .interrogate()
    )
    v.assert_passing()


def test_ref_sum_lt(reference_data, different_data):
    """Test that sum is less than reference."""
    # reference_data.a sum=3 < different_data.a sum=6 (using different as reference)
    v = (
        Validate(data=reference_data, reference=different_data)
        .col_sum_lt("a", ref("a"))
        .interrogate()
    )
    v.assert_passing()


def test_ref_different_columns():
    """Test comparing different columns between data and reference."""
    data = pl.DataFrame({"x": [1, 2, 3]})  # sum=6
    reference = pl.DataFrame({"y": [2, 2, 2]})  # sum=6

    v = Validate(data=data, reference=reference).col_sum_eq("x", ref("y")).interrogate()
    v.assert_passing()


def test_ref_with_tolerance():
    """Test reference data comparison with tolerance."""
    data = pl.DataFrame({"a": [10, 11, 12]})  # sum=33
    reference = pl.DataFrame({"a": [10, 10, 10]})  # sum=30

    # Without tolerance, this should fail
    v_fail = Validate(data=data, reference=reference).col_sum_eq("a", ref("a")).interrogate()
    with pytest.raises(AssertionError):
        v_fail.assert_passing()

    # With 10% tolerance, this should pass (30 +/- 3 includes 33)
    v_pass = (
        Validate(data=data, reference=reference).col_sum_eq("a", ref("a"), tol=0.1).interrogate()
    )
    v_pass.assert_passing()


def test_ref_without_reference_data_raises():
    """Test that using ref() without reference data raises an error."""
    data = pl.DataFrame({"a": [1, 2, 3]})

    v = Validate(data=data).col_sum_eq("a", ref("a"))

    with pytest.raises(ValueError, match="Cannot use ref"):
        v.interrogate()


def test_ref_avg_comparisons():
    """Test all avg comparison operators with reference data."""
    data = pl.DataFrame({"value": [5, 5, 5]})  # avg=5
    ref_equal = pl.DataFrame({"value": [5, 5, 5]})  # avg=5
    ref_lower = pl.DataFrame({"value": [3, 3, 3]})  # avg=3
    ref_higher = pl.DataFrame({"value": [7, 7, 7]})  # avg=7

    # Test eq
    Validate(data=data, reference=ref_equal).col_avg_eq(
        "value", ref("value")
    ).interrogate().assert_passing()

    # Test gt (5 > 3)
    Validate(data=data, reference=ref_lower).col_avg_gt(
        "value", ref("value")
    ).interrogate().assert_passing()

    # Test ge (5 >= 5)
    Validate(data=data, reference=ref_equal).col_avg_ge(
        "value", ref("value")
    ).interrogate().assert_passing()

    # Test lt (5 < 7)
    Validate(data=data, reference=ref_higher).col_avg_lt(
        "value", ref("value")
    ).interrogate().assert_passing()

    # Test le (5 <= 5)
    Validate(data=data, reference=ref_equal).col_avg_le(
        "value", ref("value")
    ).interrogate().assert_passing()


def test_ref_multiple_columns_single_reference():
    """Test validating multiple columns against a single reference column."""
    data = pl.DataFrame(
        {
            "col_a": [10, 10, 10],  # sum=30
            "col_b": [10, 10, 10],  # sum=30
            "col_c": [10, 10, 10],  # sum=30
        }
    )
    reference = pl.DataFrame({"baseline": [10, 10, 10]})  # sum=30

    v = (
        Validate(data=data, reference=reference)
        .col_sum_eq("col_a", ref("baseline"))
        .col_sum_eq("col_b", ref("baseline"))
        .col_sum_eq("col_c", ref("baseline"))
        .interrogate()
    )
    v.assert_passing()


def test_ref_mixed_validation():
    """Test mixing reference-based and literal-value validations."""
    data = pl.DataFrame({"a": [1, 2, 3]})  # sum=6, avg=2
    reference = pl.DataFrame({"a": [1, 2, 3]})  # sum=6

    v = (
        Validate(data=data, reference=reference)
        .col_sum_eq("a", ref("a"))  # Reference-based
        .col_sum_eq("a", 6)  # Literal value
        .col_avg_eq("a", 2)  # Literal value
        .interrogate()
    )
    v.assert_passing()


# Tests for automatic reference column inference (when value is None)
def test_auto_ref_sum_eq():
    """Test automatic reference inference when value is not provided."""
    data = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})  # sum: a=6, b=15
    reference = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})  # sum: a=6, b=15

    # When value is None, it should default to ref("a") and ref("b")
    v = (
        Validate(data=data, reference=reference)
        .col_sum_eq("a")  # No value provided, should use ref("a")
        .col_sum_eq("b")  # No value provided, should use ref("b")
        .interrogate()
    )
    v.assert_passing()


def test_auto_ref_avg_eq():
    """Test automatic reference inference for avg comparison."""
    data = pl.DataFrame({"x": [10, 20, 30]})  # avg=20
    reference = pl.DataFrame({"x": [10, 20, 30]})  # avg=20

    v = Validate(data=data, reference=reference).col_avg_eq("x").interrogate()
    v.assert_passing()


def test_auto_ref_sd_eq():
    """Test automatic reference inference for sd comparison."""
    data = pl.DataFrame({"val": [2, 4, 4, 4, 6]})
    reference = pl.DataFrame({"val": [2, 4, 4, 4, 6]})

    v = Validate(data=data, reference=reference).col_sd_eq("val").interrogate()
    v.assert_passing()


def test_auto_ref_gt():
    """Test automatic reference with greater than comparison."""
    data = pl.DataFrame({"a": [10, 20, 30]})  # sum=60
    reference = pl.DataFrame({"a": [1, 2, 3]})  # sum=6

    # data.a sum (60) > reference.a sum (6)
    v = Validate(data=data, reference=reference).col_sum_gt("a").interrogate()
    v.assert_passing()


def test_auto_ref_lt():
    """Test automatic reference with less than comparison."""
    data = pl.DataFrame({"a": [1, 2, 3]})  # sum=6
    reference = pl.DataFrame({"a": [10, 20, 30]})  # sum=60

    # data.a sum (6) < reference.a sum (60)
    v = Validate(data=data, reference=reference).col_sum_lt("a").interrogate()
    v.assert_passing()


def test_auto_ref_with_tolerance():
    """Test automatic reference with tolerance."""
    data = pl.DataFrame({"a": [11, 22, 33]})  # sum=66
    reference = pl.DataFrame({"a": [10, 20, 30]})  # sum=60

    # sum difference is 6, which is 10% of 60
    v = Validate(data=data, reference=reference).col_sum_eq("a", tol=0.11).interrogate()
    v.assert_passing()


def test_auto_ref_multiple_columns():
    """Test automatic reference with multiple columns."""
    data = pl.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]})
    reference = pl.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]})

    v = (
        Validate(data=data, reference=reference)
        .col_sum_eq("a")
        .col_sum_eq("b")
        .col_sum_eq("c")
        .col_avg_eq("a")
        .col_avg_eq("b")
        .col_avg_eq("c")
        .interrogate()
    )
    v.assert_passing()


def test_auto_ref_no_reference_data_raises():
    """Test that using no value without reference data raises an error."""
    data = pl.DataFrame({"a": [1, 2, 3]})

    # Error is raised when calling the method, not at interrogate time
    with pytest.raises(ValueError, match="value.*required"):
        Validate(data=data).col_sum_eq("a")  # No value and no reference


def test_auto_ref_mixed_explicit_and_auto():
    """Test mixing explicit ref() and automatic inference."""
    data = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    reference = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})

    v = (
        Validate(data=data, reference=reference)
        .col_sum_eq("a")  # Auto: ref("a")
        .col_sum_eq("b", ref("b"))  # Explicit ref
        .col_sum_eq("a", 6)  # Literal value
        .interrogate()
    )
    v.assert_passing()


def test_auto_ref_column_list():
    """Test automatic reference with a list of columns."""
    data = pl.DataFrame({"a": [1, 2, 3], "b": [1, 2, 3], "c": [1, 2, 3]})
    reference = pl.DataFrame({"a": [1, 2, 3], "b": [1, 2, 3], "c": [1, 2, 3]})

    # Passing a list of columns should use ref(col) for each
    v = Validate(data=data, reference=reference).col_sum_eq(["a", "b", "c"]).interrogate()
    v.assert_passing()


# =====================================================
# Parameterized Auto-Reference Tests (All Agg Methods)
# =====================================================


@pytest.fixture
def auto_ref_equal_data() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Matching data and reference for equality tests."""
    data = pl.DataFrame(
        {
            "val": [1.0, 2.0, 3.0, 4.0],  # sum=10, avg=2.5, sd≈1.29
        }
    )
    reference = pl.DataFrame(
        {
            "val": [1.0, 2.0, 3.0, 4.0],  # same as data
        }
    )
    return data, reference


@pytest.fixture
def auto_ref_greater_data() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Data with larger values than reference for gt/ge tests."""
    data = pl.DataFrame(
        {
            "val": [10.0, 20.0, 30.0, 40.0],  # sum=100, avg=25, sd≈12.91
        }
    )
    reference = pl.DataFrame(
        {
            "val": [1.0, 2.0, 3.0, 4.0],  # sum=10, avg=2.5, sd≈1.29
        }
    )
    return data, reference


@pytest.fixture
def auto_ref_lesser_data() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Data with smaller values than reference for lt/le tests."""
    data = pl.DataFrame(
        {
            "val": [1.0, 2.0, 3.0, 4.0],  # sum=10, avg=2.5, sd≈1.29
        }
    )
    reference = pl.DataFrame(
        {
            "val": [10.0, 20.0, 30.0, 40.0],  # sum=100, avg=25, sd≈12.91
        }
    )
    return data, reference


# Test all equality methods (_eq) with automatic reference inference
@pytest.mark.parametrize(
    "method",
    [
        "col_sum_eq",
        "col_avg_eq",
        "col_sd_eq",
    ],
)
def test_auto_ref_eq_methods_with_equal_data(method: str, auto_ref_equal_data):
    """Test all _eq methods pass when data equals reference (auto-inference)."""
    data, reference = auto_ref_equal_data
    v = Validate(data=data, reference=reference)
    v = getattr(v, method)("val")  # No value provided, should auto-infer ref("val")
    v = v.interrogate()
    v.assert_passing()


# Test all greater-than methods (_gt) with auto-reference
@pytest.mark.parametrize(
    "method",
    [
        "col_sum_gt",
        "col_avg_gt",
        "col_sd_gt",
    ],
)
def test_auto_ref_gt_methods(method: str, auto_ref_greater_data):
    """Test all _gt methods pass when data > reference (auto-inference)."""
    data, reference = auto_ref_greater_data
    v = Validate(data=data, reference=reference)
    v = getattr(v, method)("val")  # No value provided, should auto-infer ref("val")
    v = v.interrogate()
    v.assert_passing()


# Test all greater-or-equal methods (_ge) with auto-reference
@pytest.mark.parametrize(
    "method",
    [
        "col_sum_ge",
        "col_avg_ge",
        "col_sd_ge",
    ],
)
def test_auto_ref_ge_methods_with_equal_data(method: str, auto_ref_equal_data):
    """Test all _ge methods pass when data == reference (auto-inference)."""
    data, reference = auto_ref_equal_data
    v = Validate(data=data, reference=reference)
    v = getattr(v, method)("val")
    v = v.interrogate()
    v.assert_passing()


@pytest.mark.parametrize(
    "method",
    [
        "col_sum_ge",
        "col_avg_ge",
        "col_sd_ge",
    ],
)
def test_auto_ref_ge_methods_with_greater_data(method: str, auto_ref_greater_data):
    """Test all _ge methods pass when data > reference (auto-inference)."""
    data, reference = auto_ref_greater_data
    v = Validate(data=data, reference=reference)
    v = getattr(v, method)("val")
    v = v.interrogate()
    v.assert_passing()


# Test all less-than methods (_lt) with auto-reference
@pytest.mark.parametrize(
    "method",
    [
        "col_sum_lt",
        "col_avg_lt",
        "col_sd_lt",
    ],
)
def test_auto_ref_lt_methods(method: str, auto_ref_lesser_data):
    """Test all _lt methods pass when data < reference (auto-inference)."""
    data, reference = auto_ref_lesser_data
    v = Validate(data=data, reference=reference)
    v = getattr(v, method)("val")
    v = v.interrogate()
    v.assert_passing()


# Test all less-or-equal methods (_le) with auto-reference
@pytest.mark.parametrize(
    "method",
    [
        "col_sum_le",
        "col_avg_le",
        "col_sd_le",
    ],
)
def test_auto_ref_le_methods_with_equal_data(method: str, auto_ref_equal_data):
    """Test all _le methods pass when data == reference (auto-inference)."""
    data, reference = auto_ref_equal_data
    v = Validate(data=data, reference=reference)
    v = getattr(v, method)("val")
    v = v.interrogate()
    v.assert_passing()


@pytest.mark.parametrize(
    "method",
    [
        "col_sum_le",
        "col_avg_le",
        "col_sd_le",
    ],
)
def test_auto_ref_le_methods_with_lesser_data(method: str, auto_ref_lesser_data):
    """Test all _le methods pass when data < reference (auto-inference)."""
    data, reference = auto_ref_lesser_data
    v = Validate(data=data, reference=reference)
    v = getattr(v, method)("val")
    v = v.interrogate()
    v.assert_passing()


# Test all methods raise error when no reference data
@pytest.mark.parametrize("method", load_validation_method_grid())
def test_auto_ref_all_methods_raise_without_reference(method: str):
    """Test that all agg methods raise ValueError when value=None and no reference data."""
    data = pl.DataFrame({"val": [1, 2, 3]})

    with pytest.raises(ValueError, match="value.*required"):
        v = Validate(data=data)
        getattr(v, method)("val")  # No value and no reference


# Test all methods work with explicit ref() even without auto-inference
@pytest.mark.parametrize(
    "method",
    [
        "col_sum_eq",
        "col_avg_eq",
        "col_sd_eq",
    ],
)
def test_auto_ref_explicit_ref_still_works(method: str, auto_ref_equal_data):
    """Test that explicit ref() still works alongside auto-inference."""
    data, reference = auto_ref_equal_data
    v = Validate(data=data, reference=reference)

    # Explicit ref("val") should work the same as omitting value
    v = getattr(v, method)("val", ref("val"))
    v = v.interrogate()
    v.assert_passing()


# Test auto-reference with tolerance for all eq methods
@pytest.mark.parametrize(
    "method",
    [
        "col_sum_eq",
        "col_avg_eq",
        "col_sd_eq",
    ],
)
def test_auto_ref_eq_methods_with_tolerance(method: str):
    """Test all _eq methods with tolerance and auto-reference.

    Note: Tolerance is calculated as int(tol * ref), so we need values large
    enough that the tolerance doesn't truncate to 0. For ref=100 and tol=0.1,
    we get int(0.1 * 100) = 10, allowing a tolerance of 10 units.
    """
    # Use larger values so tolerance calculation works (int(tol * ref) > 0)
    # Data avg=110, sum=440, sd≈12.91
    data = pl.DataFrame({"val": [100.0, 105.0, 115.0, 120.0]})

    # Reference avg=100, sum=400, sd≈12.91
    reference = pl.DataFrame({"val": [90.0, 95.0, 105.0, 110.0]})

    v = Validate(data=data, reference=reference)
    v = getattr(v, method)("val", tol=0.15)  # 15% tolerance
    v = v.interrogate()
    v.assert_passing()


# Test auto-reference with multiple columns for all eq methods
@pytest.mark.parametrize(
    "method",
    [
        "col_sum_eq",
        "col_avg_eq",
        "col_sd_eq",
    ],
)
def test_auto_ref_eq_methods_multiple_columns(method: str):
    """Test auto-reference works when passing a list of columns."""
    data = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "c": [7, 8, 9]})
    reference = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "c": [7, 8, 9]})

    v = Validate(data=data, reference=reference)

    # Pass list of columns; should auto-infer ref(col) for each
    v = getattr(v, method)(["a", "b", "c"])
    v = v.interrogate()
    v.assert_passing()


# Test expected failures with auto-reference
@pytest.mark.parametrize(
    ("method", "data_vals", "ref_vals"),
    [
        # eq should fail when values differ
        ("col_sum_eq", [1, 2, 3], [10, 20, 30]),
        ("col_avg_eq", [1, 2, 3], [10, 20, 30]),
        ("col_sd_eq", [1, 2, 3], [1, 1, 1]),  # Different variance
        # gt should fail when data <= reference
        ("col_sum_gt", [1, 2, 3], [10, 20, 30]),
        ("col_avg_gt", [1, 2, 3], [10, 20, 30]),
        # lt should fail when data >= reference
        ("col_sum_lt", [10, 20, 30], [1, 2, 3]),
        ("col_avg_lt", [10, 20, 30], [1, 2, 3]),
    ],
)
def test_auto_ref_expected_failures(method: str, data_vals: list, ref_vals: list):
    """Test that auto-reference correctly fails when conditions are not met."""
    data = pl.DataFrame({"val": data_vals})
    reference = pl.DataFrame({"val": ref_vals})

    v = Validate(data=data, reference=reference)
    v = getattr(v, method)("val")
    v = v.interrogate()

    with pytest.raises(AssertionError):
        v.assert_passing()


# Test mixing auto-reference and explicit values in same validation
@pytest.mark.parametrize(
    "method",
    [
        "col_sum_eq",
        "col_avg_eq",
        "col_sd_eq",
    ],
)
def test_auto_ref_mixed_with_explicit_values(method: str, auto_ref_equal_data):
    """Test mixing auto-reference (value=None) with explicit numeric values."""
    data, reference = auto_ref_equal_data

    v = Validate(data=data, reference=reference)

    # First call with auto-reference
    v = getattr(v, method)("val")

    # Second call with explicit ref()
    v = getattr(v, method)("val", ref("val"))

    v = v.interrogate()
    v.assert_passing()


# =============================================================================
# Tests for validation report display formatting
# =============================================================================


def test_agg_report_columns_display():
    """Test that the COLUMNS column displays column names without list brackets."""
    data = pl.DataFrame({"a": [1, 2, 3, 4, 5]})

    validation = Validate(data).col_sum_gt(columns="a", value=10).interrogate()

    report = validation.get_tabular_report()
    html = report.as_raw_html()

    # Should display 'a' not '['a']'
    assert "['a']" not in html

    # The column name should be present in the HTML
    assert ">a<" in html


def test_agg_report_values_no_tolerance():
    """Test that VALUES column shows just the value when tolerance is 0."""
    data = pl.DataFrame({"a": [1, 2, 3, 4, 5]})

    validation = Validate(data).col_sum_gt(columns="a", value=10).interrogate()

    report = validation.get_tabular_report()
    html = report.as_raw_html()

    # Should display just '10' and no tolerance info
    assert ">10<" in html

    # Should NOT contain 'tol=' since tolerance is 0
    assert "tol=0" not in html


def test_agg_report_values_with_symmetric_tolerance():
    """Test that VALUES column shows value and tolerance on separate lines."""
    data = pl.DataFrame({"a": [1, 2, 3, 4, 5]})

    validation = Validate(data).col_avg_eq(columns="a", value=3, tol=0.5).interrogate()

    report = validation.get_tabular_report()
    html = report.as_raw_html()

    # Should display value and tolerance separated by <br/>
    assert "3<br/>tol=0.5" in html


def test_agg_report_values_with_asymmetric_tolerance():
    """Test that VALUES column shows value and asymmetric tolerance tuple."""
    data = pl.DataFrame({"a": [1, 2, 3, 4, 5]})

    validation = Validate(data).col_sd_le(columns="a", value=2.0, tol=(0.1, 0.2)).interrogate()

    report = validation.get_tabular_report()
    html = report.as_raw_html()

    # Should display value and asymmetric tolerance separated by <br/>
    assert "2.0<br/>tol=(0.1, 0.2)" in html


def test_agg_report_values_with_reference_column():
    """Test that VALUES column shows ref('column') for reference columns."""
    data = pl.DataFrame({"a": [1, 2, 3, 4, 5]})
    ref_data = pl.DataFrame({"a": [1, 2, 3, 4, 5]})

    validation = (
        Validate(data, reference=ref_data).col_sum_eq(columns="a", value=ref("a")).interrogate()
    )

    report = validation.get_tabular_report()
    html = report.as_raw_html()

    # Should display ref('a') for the reference column
    assert "ref('a')" in html or "ref(&#x27;a&#x27;)" in html  # HTML may escape quotes


def test_agg_report_values_implicit_reference():
    """Test that VALUES column shows ref('column') for implicit reference."""
    data = pl.DataFrame({"a": [1, 2, 3, 4, 5]})
    ref_data = pl.DataFrame({"a": [1, 2, 3, 4, 5]})

    # When value is omitted with reference data, it should default to ref('a')
    validation = Validate(data, reference=ref_data).col_sum_eq(columns="a").interrogate()

    report = validation.get_tabular_report()
    html = report.as_raw_html()

    # Should display ref('a') for the implicit reference column
    assert "ref('a')" in html or "ref(&#x27;a&#x27;)" in html  # HTML may escape quotes


def test_agg_report_multiple_steps_formatting():
    """Test that multiple aggregation steps all display correctly."""
    data = pl.DataFrame({"a": [1, 2, 3, 4, 5], "b": [10, 20, 30, 40, 50]})

    validation = (
        Validate(data)
        .col_sum_gt(columns="a", value=10)  # No tolerance
        .col_avg_eq(columns="b", value=30, tol=0.1)  # Symmetric tolerance
        .col_sd_le(columns="a", value=2.0, tol=(0.1, 0.2))  # Asymmetric tolerance
        .interrogate()
    )

    report = validation.get_tabular_report()
    html = report.as_raw_html()

    # Step 1: Just the value (no tolerance)
    assert ">10<" in html

    # Step 2: Value with symmetric tolerance
    assert "30<br/>tol=0.1" in html

    # Step 3: Value with asymmetric tolerance
    assert "2.0<br/>tol=(0.1, 0.2)" in html


def test_brief_auto():
    """Test that auto briefs are generated correctly for aggregation methods."""
    data = pl.DataFrame({"amount": [100, 200, 300]})

    validation = Validate(data).col_sum_gt(columns="amount", value=500, brief=True).interrogate()

    # Check that brief is set to auto template
    assert validation.validation_info[0].brief == "{auto}"

    # Check that the HTML report generates auto brief text
    html = validation.get_tabular_report().as_raw_html()
    assert html is not None
    assert len(html) > 0

    # Auto brief should contain references to the aggregation type and column
    # Should mention "sum" and "amount" and the comparison
    assert "amount" in html
    assert "sum" in html.lower()


def test_brief_custom():
    """Test that custom briefs are stored and displayed correctly."""
    data = pl.DataFrame({"sales": [1000, 2000, 3000]})

    custom_brief = "Validating that total sales exceeds minimum threshold"

    validation = (
        Validate(data).col_avg_eq(columns="sales", value=2000, brief=custom_brief).interrogate()
    )

    # Check that custom brief is stored
    assert validation.validation_info[0].brief == custom_brief

    # Check that custom brief appears in HTML report
    html = validation.get_tabular_report().as_raw_html()
    assert custom_brief in html


def test_brief_mixed():
    """Test mixing custom and auto brief templates across multiple validation steps."""
    data = pl.DataFrame({"value_a": [10, 20, 30], "value_b": [100, 200, 300]})

    custom_brief_1 = "First check: sum validation"

    validation = (
        Validate(data)
        .col_sum_gt(columns="value_a", value=50, brief=custom_brief_1)
        .col_avg_lt(columns="value_b", value=400, brief=True)  # auto brief template
        .interrogate()
    )

    # First step should have custom brief
    assert validation.validation_info[0].brief == custom_brief_1

    # Second step should have auto brief template
    assert validation.validation_info[1].brief == "{auto}"

    # Both should appear in HTML report
    html = validation.get_tabular_report().as_raw_html()
    assert custom_brief_1 in html
    # Auto brief should mention the column and aggregation type
    assert "value_b" in html
    assert "AVG(" in html


@pytest.mark.parametrize("method", load_validation_method_grid())
def test_brief_auto_all_agg_methods(method: str):
    """Test that auto briefs are generated for all aggregation methods.

    This ensures that the agg_display_names mapping in _create_text_agg
    has coverage for all aggregation types (sum, avg, sd).
    """
    from pointblank._agg import split_agg_name

    data = pl.DataFrame({"col": [10.0, 20.0, 30.0, 40.0, 50.0]})

    v = Validate(data)
    v = getattr(v, method)(columns="col", value=100, brief=True)
    v = v.interrogate()

    assert v.validation_info[0].brief == "{auto}"

    html = v.get_tabular_report().as_raw_html()
    assert html is not None
    assert len(html) > 0
    assert "col" in html

    # Extract agg type from method name to verify it appears in report
    # e.g., "col_sum_eq" -> agg_type="sum"
    agg_type, _ = split_agg_name(method)
    agg_display_map = {"sum": "SUM", "avg": "AVG", "sd": "SD"}
    agg_display = agg_display_map.get(agg_type, agg_type)

    assert f"{agg_display}(" in html


@pytest.mark.parametrize(
    ("data_eager", "ref_eager"),
    list(product([True, False], repeat=2)),
    ids=[
        "data=eager,ref=eager",
        "data=eager,ref=lazy",
        "data=lazy,ref=eager",
        "data=lazy,ref=lazy",
    ],
)
def test_agg_with_reference_dataframe_types(
    matching_data: pl.DataFrame,
    reference_data: pl.DataFrame,
    data_eager: bool,
    ref_eager: bool,
):
    data = matching_data if data_eager else matching_data.lazy()
    reference = reference_data if ref_eager else reference_data.lazy()

    v = (
        Validate(data=data, reference=reference)
        .col_sum_eq("a", ref("a"))
        .col_sum_eq("b", ref("b"))
        .col_avg_eq("a", ref("a"))
        .col_avg_eq("b", ref("b"))
        .interrogate()
    )
    v.assert_passing()

    v = (
        Validate(data=data, reference=reference)
        .col_sum_eq("a")
        .col_sum_eq("b")
        .col_avg_eq("a")
        .col_avg_eq("b")
        .interrogate()
    )
    v.assert_passing()


# ──────────────────────────────────────────────────────────────────────
# Direct function tests for _agg.py body lines
# ──────────────────────────────────────────────────────────────────────


def test_split_agg_name_with_col_prefix():
    assert split_agg_name("col_sum_eq") == ("sum", "eq")


def test_split_agg_name_without_col_prefix():
    assert split_agg_name("sum_gt") == ("sum", "gt")


def test_split_agg_name_avg_le():
    assert split_agg_name("col_avg_le") == ("avg", "le")


def test_split_agg_name_sd_ge():
    assert split_agg_name("col_sd_ge") == ("sd", "ge")


def test_resolve_agg_registries_sum_eq():
    agg, comp = resolve_agg_registries("sum_eq")
    assert callable(agg)
    assert callable(comp)


def test_resolve_agg_registries_avg_gt():
    agg, comp = resolve_agg_registries("col_avg_gt")
    assert callable(agg)
    assert callable(comp)


def test_agg_sum_eager_dataframe():
    df = nw.from_native(pl.DataFrame({"val": [1, 2, 3]}))
    result = agg_sum(df.select("val"))
    assert result == 6


def test_agg_sum_lazy_dataframe():
    ldf = nw.from_native(pl.DataFrame({"val": [1, 2, 3]}).lazy())
    result = agg_sum(ldf.select("val"))
    assert result == 6


def test_agg_avg_eager_dataframe():
    df = nw.from_native(pl.DataFrame({"val": [1.0, 2.0, 3.0]}))
    result = agg_avg(df.select("val"))
    assert result == 2.0


def test_agg_avg_lazy_dataframe():
    ldf = nw.from_native(pl.DataFrame({"val": [2.0, 4.0, 6.0]}).lazy())
    result = agg_avg(ldf.select("val"))
    assert result == 4.0


def test_agg_sd_eager_dataframe():
    df = nw.from_native(pl.DataFrame({"val": [5, 5, 5, 5, 5]}))
    result = agg_sd(df.select("val"))
    assert result == 0.0


def test_agg_sd_lazy_dataframe():
    ldf = nw.from_native(pl.DataFrame({"val": [1, 2, 3]}).lazy())
    result = agg_sd(ldf.select("val"))
    assert result == pytest.approx(1.0, abs=1e-9)


def test_comp_eq_equal_values():
    assert comp_eq(5.0, 5.0, 5.0) is True


def test_comp_eq_between():
    assert comp_eq(5.0, 4.0, 6.0) is True


def test_comp_eq_outside():
    assert comp_eq(10.0, 4.0, 6.0) is False


def test_comp_gt_true():
    assert comp_gt(5.0, 4.0, None) is True


def test_comp_gt_false():
    assert comp_gt(3.0, 4.0, None) is False


def test_comp_ge_equal():
    assert comp_ge(5.0, 5.0, None) is True


def test_comp_ge_greater():
    assert comp_ge(6.0, 5.0, None) is True


def test_comp_ge_less():
    assert comp_ge(4.0, 5.0, None) is False


def test_comp_lt_true():
    assert comp_lt(3.0, None, 5.0) is True


def test_comp_lt_false():
    assert comp_lt(6.0, None, 5.0) is False


def test_comp_le_equal():
    assert comp_le(5.0, None, 5.0) is True


def test_comp_le_less():
    assert comp_le(4.0, None, 5.0) is True


def test_comp_le_greater():
    assert comp_le(6.0, None, 5.0) is False


def test_generic_between_inside():
    assert _generic_between(5.0, 3.0, 7.0) is True


def test_generic_between_at_boundary():
    assert _generic_between(3.0, 3.0, 7.0) is True
    assert _generic_between(7.0, 3.0, 7.0) is True


def test_generic_between_outside():
    assert _generic_between(10.0, 3.0, 7.0) is False


def test_registries_contain_expected_entries():
    assert "sum" in AGGREGATOR_REGISTRY
    assert "avg" in AGGREGATOR_REGISTRY
    assert "sd" in AGGREGATOR_REGISTRY
    assert "eq" in COMPARATOR_REGISTRY
    assert "gt" in COMPARATOR_REGISTRY
    assert "ge" in COMPARATOR_REGISTRY
    assert "lt" in COMPARATOR_REGISTRY
    assert "le" in COMPARATOR_REGISTRY


def test_load_validation_method_grid_returns_tuple():
    grid = load_validation_method_grid()
    assert isinstance(grid, tuple)
    assert len(grid) > 0
    assert all(m.startswith("col_") for m in grid)


def test_load_validation_method_grid_all_combinations():
    grid = load_validation_method_grid()
    agg_names = list(AGGREGATOR_REGISTRY.keys())
    comp_names = list(COMPARATOR_REGISTRY.keys())
    expected_count = len(agg_names) * len(comp_names)
    assert len(grid) == expected_count


def test_is_valid_agg_valid():
    assert is_valid_agg("col_sum_eq") is True
    assert is_valid_agg("col_avg_gt") is True
    assert is_valid_agg("col_sd_le") is True


def test_is_valid_agg_invalid():
    assert is_valid_agg("not_a_real_method") is False
    assert is_valid_agg("col_fake_eq") is False


def test_register_adds_aggregator():
    initial_count = len(AGGREGATOR_REGISTRY)

    @register
    def agg_test_fn_xyz(col):
        return 0.0

    assert "test_fn_xyz" in AGGREGATOR_REGISTRY
    assert AGGREGATOR_REGISTRY["test_fn_xyz"] is agg_test_fn_xyz
    del AGGREGATOR_REGISTRY["test_fn_xyz"]


def test_register_adds_comparator():
    initial_count = len(COMPARATOR_REGISTRY)

    @register
    def comp_test_op_xyz(real, lower, upper):
        return True

    assert "test_op_xyz" in COMPARATOR_REGISTRY
    assert COMPARATOR_REGISTRY["test_op_xyz"] is comp_test_op_xyz
    del COMPARATOR_REGISTRY["test_op_xyz"]


def test_fractional_tolerance_not_truncated():
    data = pl.DataFrame({"a": [1, 2, 3, 4, 5]})  # mean is 3.0

    # A relative tolerance of 10% around 3.2 gives [2.88, 3.52], which includes 3.0
    Validate(data).col_avg_eq("a", 3.2, tol=0.1).interrogate().assert_passing()

    # An absolute tolerance of 1.5 around 1.4 gives [-0.1, 2.9], which excludes 3.0
    v = Validate(data).col_avg_eq("a", 1.4, tol=1.5).interrogate()
    assert v.validation_info[0].all_passed is False
    assert v.validation_info[0].val_info["upper_bound"] == pytest.approx(2.9)

    # For `gt`, the tolerance lowers the bar: 3.0 > 3.2 - 0.32
    Validate(data).col_avg_gt("a", 3.2, tol=0.1).interrogate().assert_passing()


def test_relative_tolerance_negative_target():
    data = pl.DataFrame({"a": [-10.0, -10.0, -10.0]})

    # 10% of |-10.5| is 1.05, so the range [-11.55, -9.45] includes -10
    Validate(data).col_avg_eq("a", -10.5, tol=0.1).interrogate().assert_passing()


def test_col_value_compares_aggregates():
    from pointblank import col

    data = pl.DataFrame({"a": [1, 2, 3, 4, 5], "b": [2, 2, 2, 2, 2]})

    v = (
        Validate(data)
        .col_sum_gt("a", col("b"))  # 15 > 10
        .col_avg_gt("a", col("b"))  # 3.0 > 2.0
        .col_sd_lt("b", col("a"))  # 0.0 < 1.58
        .col_sum_eq("a", col("b"))  # 15 != 10
        .interrogate()
    )

    assert [step.all_passed for step in v.validation_info] == [True, True, True, False]
    assert v.validation_info[0].val_info["target"] == 10


def test_col_value_missing_column_is_eval_error():
    from pointblank import col

    data = pl.DataFrame({"a": [1, 2, 3]})
    v = Validate(data).col_sum_gt("a", col("zz")).interrogate()

    assert v.validation_info[0].eval_error is True


def test_col_value_selector_raises():
    from pointblank import col, starts_with

    data = pl.DataFrame({"a": [1, 2, 3], "b": [1, 2, 3]})

    with pytest.raises(ValueError, match="single column name"):
        Validate(data).col_sum_gt("a", col(starts_with("b")))
    with pytest.raises(ValueError, match="single column name"):
        Validate(data).col_sum_gt("a", starts_with("b"))


# ──────────────────────────────────────────────────────────────────────
# `col()` and column selectors in `columns=`
# ──────────────────────────────────────────────────────────────────────


def _agg_steps(v: Validate) -> list[tuple]:
    return [(step.column, step.n_passed, step.eval_error) for step in v.validation_info]


@pytest.mark.parametrize("backend", ["polars", "pandas", "duckdb"])
def test_columns_col_and_selectors(backend: str):
    import ibis
    import narwhals.selectors as ncs

    from pointblank import col, starts_with

    data = pl.DataFrame({"a1": [1, 2, 3], "a2": [10, 20, 30], "s": ["x", "y", "z"]})
    if backend == "pandas":
        data = data.to_pandas()
    elif backend == "duckdb":
        data = ibis.memtable(data)

    v = (
        Validate(data)
        .col_sum_gt(col("a1"), 5)
        .col_sum_gt(starts_with("a"), 10)
        .col_avg_le(col(starts_with("a")), 10)
        .col_sd_gt(ncs.numeric(), 0)
        .col_sum_lt(("a1", "a2"), 10)
        .interrogate()
    )

    # A step is made for each column, which is stored in a list (as for a column name)
    assert _agg_steps(v) == [
        (["a1"], 1, None),
        (["a1"], 0, None),
        (["a2"], 1, None),
        (["a1"], 1, None),
        (["a2"], 0, None),
        (["a1"], 1, None),
        (["a2"], 1, None),
        (["a1"], 1, None),
        (["a2"], 0, None),
    ]
    assert v.get_tabular_report() is not None
    assert v.get_step_report(i=2) is not None


def test_columns_selector_with_col_value():
    from pointblank import col, starts_with

    data = pl.DataFrame({"a1": [1, 2, 3], "a2": [10, 20, 30], "b": [2, 2, 2]})
    v = Validate(data).col_sum_gt(starts_with("a"), col("b")).interrogate()

    assert _agg_steps(v) == [(["a1"], 0, None), (["a2"], 1, None)]
    assert [step.val_info["target"] for step in v.validation_info] == [6, 6]


def test_columns_selector_infers_reference_columns():
    from pointblank import starts_with

    data = pl.DataFrame({"a1": [1, 2, 3], "a2": [10, 20, 30]})
    reference = pl.DataFrame({"a1": [1, 2, 3], "a2": [10, 20, 31]})

    v = Validate(data, reference=reference).col_sum_eq(starts_with("a")).interrogate()

    # Each column is compared with the same column in the reference data
    assert _agg_steps(v) == [(["a1"], 1, None), (["a2"], 0, None)]
    assert [step.val_info["target"] for step in v.validation_info] == [6, 61]
    assert "ref('a2')" in v.get_tabular_report().as_raw_html()
    assert "ref('a2')" in v.validation_info[1].autobrief

    # The plan keeps the selector without a `value=`, so the reference columns are found again
    # when the steps are interrogated again or added to a validation of a different table
    assert _agg_steps(v.interrogate()) == [(["a1"], 1, None), (["a2"], 0, None)]
    v_new = (
        Validate(data.rename({"a2": "a3"}), reference=reference.rename({"a2": "a3"}))
        .add_steps(v)
        .interrogate()
    )
    assert _agg_steps(v_new) == [(["a1"], 1, None), (["a3"], 0, None)]

    # The serialized plan leaves out `value=` for these steps, as the method was called
    with pytest.warns(UserWarning, match="reference="):
        code = v.to_code()
    assert '.col_sum_eq(columns="a2")' in code


def test_columns_selector_without_reference_data_raises():
    from pointblank import starts_with

    data = pl.DataFrame({"a1": [1, 2, 3]})
    with pytest.raises(ValueError, match="'value' parameter is required"):
        Validate(data).col_sum_eq(starts_with("a"))


def test_columns_selector_matching_no_columns_is_eval_error():
    from pointblank import starts_with

    data = pl.DataFrame({"a1": [1, 2, 3]})
    v = Validate(data).col_sum_gt(starts_with("z"), 0).interrogate()

    assert v.validation_info[0].eval_error is True
    assert v.get_note(i=1, key="no_columns_resolved") is not None


def test_columns_list_with_col_raises():
    from pointblank import col

    data = pl.DataFrame({"a1": [1, 2, 3], "b": [1, 2, 3]})
    with pytest.raises(ValueError, match="all elements must be strings"):
        Validate(data).col_sum_gt(["a1", col("b")], 0)


# ──────────────────────────────────────────────────────────────────────
# Decimal columns, and aggregates that can't be computed
# ──────────────────────────────────────────────────────────────────────

DECIMAL_VALUES = [Decimal("1.10"), Decimal("2.20"), Decimal("3.30")]


def _decimal_table(backend: str, values: list = DECIMAL_VALUES):
    import pandas as pd

    floats = [None if v is None else float(v) for v in values]
    df = pl.DataFrame({"d": pl.Series(values, dtype=pl.Decimal(10, 2)), "f": floats})
    if backend == "polars":
        return df
    if backend == "polars-lazy":
        return df.lazy()
    if backend == "pandas-object":
        return pd.DataFrame({"d": pd.Series(values, dtype=object), "f": floats})
    if backend == "pandas-arrow":
        return df.to_pandas(use_pyarrow_extension_array=True)
    if backend == "duckdb":
        import ibis

        return ibis.memtable(df.to_arrow())
    raise ValueError(backend)


DECIMAL_BACKENDS = ["polars", "polars-lazy", "pandas-object", "pandas-arrow", "duckdb"]


@pytest.mark.parametrize("backend", DECIMAL_BACKENDS)
def test_aggregates_of_decimal_columns(backend: str):
    from pointblank import col

    v = (
        Validate(_decimal_table(backend))
        .col_sum_eq("d", 6.6)
        .col_avg_eq("d", 2.2)
        .col_sd_eq("d", 1.1, tol=1e-9)
        .col_sum_eq("d", Decimal("6.6"))
        .col_avg_le("d", Decimal("2.2"))
        .col_sum_gt("d", Decimal("6.6"))
        .col_avg_eq("d", col("f"), tol=1e-9)
        .col_sd_ge("d", 1.2)
        .interrogate()
    )

    assert [step.eval_error for step in v.validation_info] == [None] * 8
    assert [step.all_passed for step in v.validation_info] == [True] * 5 + [False, True, False]
    assert v.validation_info[0].val_info["actual"] == 6.6
    assert isinstance(v.validation_info[0].val_info["actual"], float)
    assert v.validation_info[3].val_info["target"] == 6.6


@pytest.mark.parametrize("backend", DECIMAL_BACKENDS)
def test_aggregates_of_decimal_columns_with_nulls(backend: str):
    values = [Decimal("1.10"), None, Decimal("3.30")]
    v = (
        Validate(_decimal_table(backend, values))
        .col_sum_eq("d", 4.4)
        .col_avg_eq("d", 2.2)
        .col_sd_eq("d", 1.555635, tol=1e-6)
        .interrogate()
    )

    assert [step.all_passed for step in v.validation_info] == [True, True, True]


@pytest.mark.parametrize("backend", DECIMAL_BACKENDS)
def test_aggregates_of_decimal_reference_columns(backend: str):
    v = (
        Validate(_decimal_table(backend), reference=_decimal_table(backend))
        .col_sum_eq("d")
        .col_avg_eq("d", ref("d"))
        .col_sd_eq("d")
        .col_sum_eq("f", ref("d"), tol=1e-9)
        .interrogate()
    )

    assert [step.all_passed for step in v.validation_info] == [True] * 4


@pytest.mark.parametrize("backend", DECIMAL_BACKENDS)
def test_decimal_mean_and_sd_not_rounded_to_column_scale(backend: str):
    # Ibis gives the mean and standard deviation of a Decimal column the column's scale
    # (1.67 and 0.58 here)
    values = [Decimal("1.00"), Decimal("2.00"), Decimal("2.00")]
    v = Validate(_decimal_table(backend, values)).col_avg_gt("d", 0).col_sd_gt("d", 0).interrogate()

    assert v.validation_info[0].val_info["actual"] == pytest.approx(5 / 3, abs=1e-12)
    assert v.validation_info[1].val_info["actual"] == pytest.approx(3**-0.5, abs=1e-12)


def test_agg_functions_return_floats_for_decimals():
    frame = nw.from_native(pl.DataFrame({"d": pl.Series(DECIMAL_VALUES, dtype=pl.Decimal(10, 2))}))

    for agg, expected in [(agg_sum, 6.6), (agg_avg, 2.2), (agg_sd, 1.1)]:
        result = agg(frame)
        assert isinstance(result, float)
        assert result == pytest.approx(expected)


def _missing_aggregate_table(backend: str):
    import pandas as pd

    df = pl.DataFrame(
        {
            "empty": pl.Series([None, None, None], dtype=pl.Float64),
            "one": [1.0, None, None],
            "s": ["a", "b", "c"],
        }
    )
    if backend == "polars":
        return df
    if backend == "pandas":
        return df.to_pandas()
    if backend == "pandas-object":
        return pd.DataFrame(
            {"empty": [None] * 3, "one": [Decimal("1"), None, None], "s": list("abc")}
        )
    if backend == "duckdb":
        import ibis

        return ibis.memtable(df.to_arrow())
    raise ValueError(backend)


@pytest.mark.parametrize("backend", ["polars", "pandas", "pandas-object", "duckdb"])
@pytest.mark.parametrize(
    ("method", "column", "note"),
    [
        ("col_avg_gt", "empty", "The average of column 'empty' is missing"),
        ("col_sd_le", "empty", "The standard deviation of column 'empty' is missing"),
        ("col_sd_le", "one", "fewer than two non-missing values"),
        ("col_sum_gt", "s", "The sum of column 's' can't be computed"),
        ("col_avg_gt", "s", "and aggregate checks need"),
    ],
)
def test_aggregate_that_cant_be_computed_is_eval_error(
    backend: str, method: str, column: str, note: str
):
    v = getattr(Validate(_missing_aggregate_table(backend)), method)(column, 0).interrogate()
    step = v.validation_info[0]

    assert step.eval_error is True
    assert step.all_passed is None
    assert note in step.notes["eval_error"]["text"]
    assert "couldn't be evaluated" in v.get_step_report(1)


def _float_table(backend: str, **columns: list):
    df = pl.DataFrame(columns, schema=dict.fromkeys(columns, pl.Float64))
    if backend == "duckdb":
        import duckdb

        return duckdb.from_arrow(df.to_arrow())
    if backend == "ibis-duckdb":
        import ibis

        return ibis.memtable(df.to_arrow())
    return df


@pytest.mark.parametrize("backend", ["polars", "duckdb", "ibis-duckdb"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_sd_of_column_with_non_finite_value_is_eval_error(backend: str, bad: float):
    from pointblank import col

    tbl = _float_table(backend, x=[1.0, 2.0, bad], y=[1.0, 2.0, None])
    v = (
        Validate(tbl)
        .col_sd_lt("x", 5)
        .col_sd_eq("y", col("x"))
        .col_sd_lt("y", 1)
        .col_exists("x")
        .interrogate()
    )
    steps = v.validation_info

    assert [step.eval_error for step in steps] == [True, True, None, None]
    assert "The standard deviation of column 'x' is missing" in steps[0].notes["eval_error"]["text"]
    assert steps[2].all_passed is True
    assert steps[2].val_info["actual"] == pytest.approx(2**-0.5)
    assert steps[3].all_passed is True


@pytest.mark.parametrize("backend", ["duckdb", "ibis-duckdb"])
@pytest.mark.parametrize(
    ("values", "sd"),
    [
        # (`None` is for a standard deviation that's missing)
        pytest.param([1.0, 2.0, 3.0], 1.0, id="finite"),
        pytest.param([None, None], None, id="all-null"),
        pytest.param([1.0], None, id="one-value"),
        pytest.param([], None, id="empty"),
    ],
)
def test_sd_of_duckdb_float_column(backend: str, values: list, sd):
    v = Validate(_float_table(backend, x=values)).col_sd_eq("x", 1).interrogate()
    step = v.validation_info[0]

    if sd is None:
        assert step.eval_error is True
        assert "fewer than two non-missing values" in step.notes["eval_error"]["text"]
    else:
        assert step.eval_error is None
        assert step.val_info["actual"] == pytest.approx(sd)


@pytest.mark.parametrize("backend", ["polars", "duckdb", "ibis-duckdb"])
@pytest.mark.parametrize(
    ("last", "eval_error"),
    [(3.0, None), (float("nan"), True), (float("inf"), True), (float("-inf"), True)],
)
def test_anomaly_of_sd_with_non_finite_value(backend: str, last: float, eval_error):
    from pointblank import MultiValidate, anomaly

    def interrogate(backend: str, last: float, value, history=None):
        tbl = _float_table(backend, x=[1.0, 2.0, last])
        return (
            Validate(tbl, tbl_name="t", history=history)
            .col_sd_eq("x", value)
            .col_exists("x")
            .interrogate()
        )

    history = MultiValidate(*[interrogate("polars", x, value=0) for x in [3, 3.1, 2.9, 3.2, 2.8]])
    steps = interrogate(backend, last, value=anomaly(), history=history).validation_info

    assert [step.eval_error for step in steps] == [eval_error, None]
    assert steps[0].all_passed is (None if eval_error else True)
    assert steps[1].all_passed is True


def _sqlite_table(values: list, dtype=pl.Float64):
    import ibis

    df = pl.DataFrame({"x": pl.Series(values, dtype=dtype)})
    return ibis.sqlite.connect().create_table("t", df.to_arrow())


@pytest.mark.parametrize(
    ("values", "dtype", "sd"),
    [
        # (`None` is for a standard deviation that's missing)
        pytest.param([1.0], pl.Float64, None, id="one-value"),
        pytest.param([None, 1.0], pl.Float64, None, id="one-value-and-null"),
        pytest.param([1], pl.Int64, None, id="one-integer"),
        pytest.param([None, None], pl.Float64, None, id="all-null"),
        pytest.param([], pl.Float64, None, id="empty"),
        pytest.param([1.0, 2.0], pl.Float64, 2**-0.5, id="two-values"),
        pytest.param([1.0, 1.0], pl.Float64, 0, id="equal-values"),
    ],
)
def test_sd_of_sqlite_column(values: list, dtype, sd):
    v = Validate(_sqlite_table(values, dtype)).col_sd_lt("x", 1).col_exists("x").interrogate()
    step, next_step = v.validation_info

    if sd is None:
        assert step.eval_error is True
        assert "fewer than two non-missing values" in step.notes["eval_error"]["text"]
    else:
        assert step.eval_error is None
        assert step.all_passed is True
        assert step.val_info["actual"] == pytest.approx(sd)
    assert next_step.all_passed is True


def test_anomaly_of_sd_with_single_sqlite_value():
    from pointblank import MultiValidate, anomaly

    def interrogate(tbl, value, history=None):
        return (
            Validate(tbl, tbl_name="t", history=history)
            .col_sd_eq("x", value)
            .col_exists("x")
            .interrogate()
        )

    history = MultiValidate(
        *[interrogate(_float_table("polars", x=[1.0, x]), value=0) for x in [2, 2.1, 1.9, 2.2, 1.8]]
    )
    steps = interrogate(_sqlite_table([1.0]), value=anomaly(), history=history).validation_info

    assert [step.eval_error for step in steps] == [True, None]
    assert "fewer than two non-missing values" in steps[0].notes["eval_error"]["text"]
    assert steps[1].all_passed is True


@pytest.mark.parametrize("backend", ["polars", "pandas", "pandas-object", "duckdb"])
def test_sum_of_all_missing_column_is_zero(backend: str):
    v = Validate(_missing_aggregate_table(backend)).col_sum_eq("empty", 0).interrogate()

    assert v.validation_info[0].all_passed is True


def test_missing_reference_aggregate_is_eval_error():
    data = pl.DataFrame({"a": [1.0, 2.0]})
    reference = pl.DataFrame({"a": pl.Series([None, None], dtype=pl.Float64)})
    v = Validate(data, reference=reference).col_avg_eq("a").col_sum_eq("a", 3).interrogate()

    assert v.validation_info[0].eval_error is True
    assert (
        "The average of column 'a' is missing" in v.validation_info[0].notes["eval_error"]["text"]
    )
    assert v.validation_info[1].all_passed is True


def _empty_aggregate_table(backend: str):
    df = pl.DataFrame({"x": pl.Series([], dtype=pl.Float64)})
    if backend == "polars-lazy":
        return df.lazy()
    if backend == "pandas":
        return df.to_pandas()
    if backend == "pyarrow":
        return df.to_arrow()
    if backend == "duckdb":
        ibis = pytest.importorskip("ibis")
        return ibis.duckdb.connect().create_table("t", df.to_arrow())
    return df


@pytest.mark.parametrize("backend", ["polars", "polars-lazy", "pandas", "pyarrow", "duckdb"])
def test_aggregates_on_empty_table(backend: str):
    v = (
        Validate(_empty_aggregate_table(backend))
        .col_sum_eq("x", 0)
        .col_sum_gt("x", 0)
        .col_avg_eq("x", 0)
        .interrogate()
    )
    steps = v.validation_info

    # The sum of no values is `0`, and an aggregate step has one test unit, even on no rows
    assert steps[0].all_passed is True
    assert steps[0].n == 1
    assert steps[1].all_passed is False
    assert steps[1].n == 1
    # There's no average of no values
    assert steps[2].eval_error is True
    assert "eval_error" in steps[2].notes


# ──────────────────────────────────────────────────────────────────────
# Boolean columns
# ──────────────────────────────────────────────────────────────────────


def _boolean_table(backend: str, values: list):
    import pandas as pd
    import pyarrow as pa

    if backend.startswith("polars"):
        df = pl.DataFrame({"b": pl.Series(values, dtype=pl.Boolean)})
        return df.lazy() if backend == "polars-lazy" else df
    if backend.startswith("pandas"):
        # A NumPy Boolean column can't hold nulls, so pandas uses an `object` column for them
        numpy_dtype = object if None in values else "bool"
        dtype = {"pandas-nullable": "boolean", "pandas-arrow": "bool[pyarrow]"}.get(
            backend, numpy_dtype
        )
        return pd.DataFrame({"b": pd.Series(values, dtype=dtype)})

    tbl = pa.table({"b": pa.array(values, type=pa.bool_())})
    if backend == "pyarrow":
        return tbl
    if backend == "duckdb":
        import duckdb

        return duckdb.from_arrow(tbl)

    import ibis

    con = ibis.duckdb.connect() if backend == "ibis-duckdb" else ibis.sqlite.connect()
    return con.create_table("t", tbl)


@pytest.mark.parametrize(
    "backend",
    [
        "polars",
        "polars-lazy",
        "pandas",
        "pandas-nullable",
        "pandas-arrow",
        "pyarrow",
        "duckdb",
        "ibis-duckdb",
        "ibis-sqlite",
    ],
)
@pytest.mark.parametrize(
    ("values", "total", "average", "sd"),
    [
        # (`None` is for an aggregate that's missing, as for a numeric column)
        pytest.param([True, False, True, True], 3, 0.75, 0.5, id="no-nulls"),
        pytest.param([True, None, False, True], 2, 2 / 3, 3**-0.5, id="nulls"),
        pytest.param([True], 1, 1, None, id="one-value"),
        pytest.param([None, None], 0, None, None, id="all-null"),
        pytest.param([], 0, None, None, id="empty"),
    ],
)
def test_aggregates_of_boolean_columns(backend: str, values: list, total, average, sd):
    v = (
        Validate(_boolean_table(backend, values))
        .col_sum_eq("b", total)
        .col_avg_gt("b", 0)
        .col_sd_le("b", 0.6)
        .interrogate()
    )

    for step, value in zip(v.validation_info, [total, average, sd]):
        if value is None:
            assert step.eval_error is True
            assert "is missing" in step.notes["eval_error"]["text"]
        else:
            assert step.eval_error is None
            assert step.all_passed is True
            assert step.val_info["actual"] == pytest.approx(value)


@pytest.mark.parametrize("backend", ["polars", "pandas-arrow", "pyarrow", "duckdb"])
@pytest.mark.parametrize(("n_true", "passed"), [(5, True), (10, False)])
def test_anomaly_of_boolean_aggregates(backend: str, n_true: int, passed: bool):
    from pointblank import MultiValidate, anomaly

    def interrogate(backend: str, n_true: int, value, history=None):
        tbl = _boolean_table(backend, [True] * n_true + [False] * (10 - n_true))
        return (
            Validate(tbl, tbl_name="t", history=history)
            .col_sum_eq("b", value)
            .col_avg_eq("b", value)
            .col_sd_eq("b", value)
            .interrogate()
        )

    history = MultiValidate(*[interrogate("polars", n, value=0) for n in [5, 6, 5, 4, 7]])
    steps = interrogate(backend, n_true, value=anomaly(), history=history).validation_info

    assert [step.eval_error for step in steps] == [None] * 3
    assert [step.all_passed for step in steps] == [passed] * 3
    assert steps[1].val_info["actual"] == pytest.approx(n_true / 10)


@pytest.mark.parametrize("tol", [-1, -0.5, float("nan"), (0, -1), (float("nan"), 0)])
def test_aggregate_negative_or_nan_tolerance_is_rejected(tol):
    with pytest.raises(ValueError, match="Tolerance must be non-negative"):
        Validate(pl.DataFrame({"x": [1]})).col_sum_eq("x", 1, tol=tol)


@pytest.mark.parametrize("tol", ["1", (1, 2, 3), [0, 1], None])
def test_aggregate_tolerance_of_wrong_type_is_rejected(tol):
    with pytest.raises(TypeError, match="Tolerance must be a number or a tuple of numbers"):
        Validate(pl.DataFrame({"x": [1]})).col_sum_eq("x", 1, tol=tol)


@pytest.mark.parametrize("tol", [-1, float("nan"), "1"])
def test_col_pct_null_tolerance_is_checked(tol):
    with pytest.raises((TypeError, ValueError), match="Tolerance must be"):
        Validate(pl.DataFrame({"x": [1, None]})).col_pct_null("x", p=0.5, tol=tol)


@pytest.mark.parametrize("value", ["3", float("nan"), [3]])
def test_aggregate_value_that_isnt_a_number_is_rejected(value):
    with pytest.raises(ValueError, match="must be a number"):
        Validate(pl.DataFrame({"x": [1, 2]})).col_sum_eq("x", value)


@pytest.mark.parametrize("value", [3, 3.0, Decimal("3")])
def test_aggregate_number_values_are_accepted(value):
    v = Validate(pl.DataFrame({"x": [1, 2]})).col_sum_eq("x", value).interrogate()

    assert v.validation_info[0].all_passed is True


def test_aggregate_infinite_target():
    inf = float("inf")
    v = (
        Validate(pl.DataFrame({"x": [1.0, 2.0]}))
        .col_sum_le("x", inf)
        .col_sum_lt("x", inf)
        .col_sum_ge("x", -inf)
        .col_sum_eq("x", inf)
        .interrogate()
    )

    assert [step.all_passed for step in v.validation_info] == [True, True, True, False]
    assert all(step.eval_error is None for step in v.validation_info)
