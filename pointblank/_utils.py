from __future__ import annotations

import ast
import functools
import inspect
import linecache
import math
import numbers
import re
import sys
import textwrap
from collections import defaultdict
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Collection, cast

import narwhals as nw
from great_tables import GT
from great_tables.gt import _get_column_of_values
from narwhals.dependencies import is_narwhals_dataframe, is_narwhals_lazyframe, is_polars_lazyframe
from narwhals.utils import Implementation

from pointblank._constants import ASSERTION_TYPE_METHOD_MAP, GENERAL_COLUMN_TYPES, IBIS_BACKENDS
from pointblank._nested import ListColumn
from pointblank._results_file import StoredValue
from pointblank.column import Column, ColumnLiteral, ColumnSelector, ColumnSelectorNarwhals, col

if TYPE_CHECKING:
    from collections.abc import Mapping

    from narwhals.dtypes import DType
    from narwhals.typing import Frame, IntoFrame, IntoFrameT

    from pointblank._typing import AbsoluteBounds, Tolerance


def transpose_dicts(list_of_dicts: list[dict[str, Any]]) -> dict[str, list[Any]]:
    if not list_of_dicts:
        return {}

    # Get all unique keys across all dictionaries
    all_keys = set()
    for d in list_of_dicts:
        all_keys.update(d.keys())

    result = defaultdict(list)
    for d in list_of_dicts:
        for key in all_keys:
            result[key].append(d.get(key))  # None is default for missing keys

    return dict(result)


# TODO: doctest
def _derive_single_bound(ref: int | float, tol: int | float, integer: bool = True) -> int | float:
    """Derive a single bound using the reference.

    A `tol` below `1` is relative to `ref`; otherwise it's an absolute amount. With
    `integer=False` (used for aggregates, which are often fractional), the bound isn't truncated to
    a whole number and the relative bound is taken from the size of `ref` so it works for negative
    targets too.
    """
    _check_tolerance(tol)
    if not integer:
        # (no tolerance is no allowance, even around an infinite target)
        return tol * abs(ref) if 0 < tol < 1 else tol
    return int(tol * ref) if tol < 1 else int(tol)


def _check_tolerance(tol: Any) -> None:
    """Check a `tol=` value: a number of `0` or more, or a tuple of two (below and above)."""
    parts = tol if isinstance(tol, tuple) else (tol,)
    if (isinstance(tol, tuple) and len(tol) != 2) or not all(
        isinstance(x, numbers.Real) for x in parts
    ):
        raise TypeError("Tolerance must be a number or a tuple of numbers.")
    if any(math.isnan(x) or x < 0 for x in parts):
        raise ValueError(f"Tolerance must be non-negative (a number of 0 or more), not {tol!r}.")


# TODO: doctest
def _derive_bounds(ref: int | float, tol: Tolerance, integer: bool = True) -> AbsoluteBounds:
    """Validate and extract the absolute bounds of the tolerance."""
    if isinstance(tol, tuple):
        # pyrefly: ignore[bad-return]  # float bounds when integer=False (AbsoluteBounds is the integer form)
        return (
            _derive_single_bound(ref, tol[0], integer=integer),
            _derive_single_bound(ref, tol[1], integer=integer),
        )

    bound = _derive_single_bound(ref, tol, integer=integer)
    # pyrefly: ignore[bad-return]  # float bounds when integer=False (AbsoluteBounds is the integer form)
    return bound, bound


def _badge_tbl_type(data: Any, tbl_type: str | None) -> str | None:
    """
    The table type shown in the badge of a report's header: `tbl_type` (from `_get_tbl_type()`),
    except for a geopandas `GeoDataFrame` (`"geopandas"`) and a Polars table with GeoPolars
    geometry columns (`"geopolars"`, or `"geopolars-lazy"`), which are otherwise pandas and Polars
    tables.
    """
    if tbl_type == "pandas":
        gpd = sys.modules.get("geopandas")
        if gpd is not None and isinstance(data, gpd.GeoDataFrame):
            return "geopandas"
    elif tbl_type in ("polars", "polars-lazy") and hasattr(data, "collect_schema"):
        from pointblank._geo import _polars_extension_name

        try:
            dtypes = list(data.collect_schema().values())
        except Exception:  # pragma: no cover
            return tbl_type
        if any((_polars_extension_name(dtype) or "").startswith("geoarrow.") for dtype in dtypes):
            return "geopolars" if tbl_type == "polars" else "geopolars-lazy"
    return tbl_type


def _get_tbl_type(data: Any) -> str:
    type_str = str(type(data))

    ibis_tbl = "ibis.expr.types.relations.Table" in type_str

    if not ibis_tbl:
        # TODO: in a later release of Narwhals, there will be a method for getting the namespace:
        # `get_native_namespace()`
        try:
            df_ns_str = str(nw.from_native(data).__native_namespace__())
        except Exception as e:
            raise TypeError("The `data` object is not a DataFrame or Ibis Table.") from e

        # Detect through regex if the table is a polars, pandas, or Spark DataFrame, or a PyArrow
        # table (which would otherwise only be detected when Ibis is installed)
        if re.search(r"polars", df_ns_str, re.IGNORECASE):
            return "polars"
        elif re.search(r"pandas", df_ns_str, re.IGNORECASE):
            return "pandas"
        elif re.search(r"pyspark", df_ns_str, re.IGNORECASE):
            return "pyspark"
        elif re.search(r"pyarrow", df_ns_str, re.IGNORECASE):
            return "pyarrow"

    # If ibis is present, then get the table's backend name
    ibis_present = _is_lib_present(lib_name="ibis")

    if ibis_present:
        import ibis

        # TODO: Getting the backend 'name' is currently a bit brittle right now; as it is,
        #       we either extract the backend name from the table name or get the backend name
        #       from the get_backend() method and name attribute

        try:
            backend = ibis.get_backend(data).name
        except Exception:  # sometimes this will fail. Not an expert on why - Tyler Riccio
            namespace = nw.get_native_namespace(nw.from_native(data))
            backend = Implementation.from_native_namespace(namespace).name
            return backend.lower()

        # Try using the get_name() method to get the table name, this is important for elucidating
        # the original table type since it sometimes gets handled by duckdb

        if backend == "duckdb":
            try:
                tbl_name = data.get_name()
            except AttributeError:  # pragma: no cover
                tbl_name = None

            if tbl_name is not None:
                if "memtable" in tbl_name:
                    return "memtable"

                if "read_parquet" in tbl_name:
                    return "parquet"

            else:  # pragma: no cover
                return "duckdb"

        return backend

    return "unknown"  # pragma: no cover


def _process_ibis_through_narwhals(data: Any, tbl_type: str) -> tuple[Any, str]:
    """
    Process Ibis tables through Narwhals to unify the processing pathway.

    This function takes an Ibis table and wraps it with Narwhals, allowing
    all downstream processing to use the unified Narwhals API instead of
    Ibis-specific code paths.

    Parameters
    ----------
    data
        The data table, potentially an Ibis table
    tbl_type
        The detected table type

    Returns
    -------
    tuple[Any, str]
        A tuple of (processed_data, updated_tbl_type) where:
        - processed_data is the Narwhals-wrapped table if it was Ibis, otherwise original data
        - updated_tbl_type is "narwhals" if it was Ibis, otherwise original tbl_type
    """
    # Check if this is an Ibis table type
    if tbl_type in IBIS_BACKENDS:
        try:
            # Wrap with Narwhals
            narwhals_wrapped = nw.from_native(data)
            return narwhals_wrapped, "narwhals"
        except Exception:
            # If Narwhals can't handle it, fall back to original approach
            return data, tbl_type

    return data, tbl_type


def _is_narwhals_table(data: Any) -> bool:
    # Check if the data is a Narwhals DataFrame
    type_str = str(type(data)).lower()

    if "narwhals" in type_str:
        # If the object is not a Narwhals DataFrame, return False
        return True

    return False


def _is_lazy_frame(data: Any) -> bool:
    # Check if the data is a Polars or Narwhals DataFrame
    type_str = str(type(data)).lower()

    if "polars" not in type_str and "narwhals" not in type_str:
        # If the object is neither a Polars nor a Narwhals DataFrame, return False
        return False

    # Check if the data is a lazy frame
    return "lazy" in type_str


def _is_lib_present(lib_name: str) -> bool:
    import importlib

    try:
        importlib.import_module(lib_name)
        return True
    except ImportError:
        return False


def _check_any_df_lib(method_used: str) -> None:
    # Determine whether Pandas or Polars is available
    pd = None
    try:
        import pandas as pd
    except ImportError:
        pass

    pl = None
    try:
        import polars as pl
    except ImportError:
        pass

    # If neither Pandas nor Polars is available, raise an ImportError
    if pd is None and pl is None:
        raise ImportError(
            f"Using the `{method_used}()` method requires either the "
            "Polars or the Pandas library to be installed."
        )


def _is_value_a_df(value: Any) -> bool:
    try:
        ns = nw.get_native_namespace(value)
        if any(lib in str(ns) for lib in ("polars", "pandas", "pyspark", "pyarrow")):
            return True
        else:  # pragma: no cover
            return False
    except (AttributeError, TypeError):
        return False


def _select_df_lib(preference: str = "polars") -> Any:
    # Determine whether Pandas is available
    pd = None
    try:
        import pandas as pd
    except ImportError:
        pass

    # Determine whether Polars is available
    pl = None
    try:
        import polars as pl
    except ImportError:
        pass

    # TODO: replace this with the `_check_any_df_lib()` function, introduce `method_used=` param
    # If neither Pandas nor Polars is available, raise an ImportError
    if pd is None and pl is None:
        raise ImportError(
            "Generating a report with the `get_tabular_report()` method requires either the "
            "Polars or the Pandas library to be installed."
        )

    # Return the library based on preference, if both are available
    if pd is not None and pl is not None:
        if preference == "polars":
            return pl
        else:
            return pd

    return pl if pl is not None else pd


# TODO: Good argument exceptions should be handled by caller
def _copy_dataframe(df: IntoFrameT) -> IntoFrameT:
    """
    Create a copy of a DataFrame, handling different DataFrame types.

    This function attempts to create a proper copy of the DataFrame using
    the most appropriate method for each DataFrame type.
    """
    # Try standard copy methods first
    if hasattr(df, "copy") and callable(getattr(df, "copy")):
        try:
            return df.copy()
        except Exception:
            pass

    if hasattr(df, "clone") and callable(getattr(df, "clone")):
        try:
            return df.clone()
        except Exception:
            pass

    # Try the select('*') approach for DataFrames that support it
    # This works well for PySpark and other SQL-like DataFrames
    if hasattr(df, "select") and callable(getattr(df, "select")):
        try:
            return df.select("*")
        except Exception:
            pass

    # For DataFrames that can't be copied, return original
    # This provides some protection while avoiding crashes
    try:
        import copy

        return copy.deepcopy(df)
    except Exception:  # pragma: no cover
        # If all else fails, return the original DataFrame
        # This is better than crashing the validation
        return df  # pragma: no cover


def _with_text_column_names(data: Any) -> Any:
    """
    Give a Pandas DataFrame text column names, for the functions that show or summarize a table.

    The columns of a DataFrame made from a NumPy array are named `0`, `1`, and so on; these are
    renamed to `"0"`, `"1"`, ... in a new DataFrame (the table itself is left alone). Columns with
    several levels can't be named this way, so a DataFrame with them raises an error that says how
    to flatten them. Other tables are returned as they are.
    """
    pd = sys.modules.get("pandas")
    if pd is None or not isinstance(data, pd.DataFrame):
        return data

    if isinstance(data.columns, pd.MultiIndex):
        raise ValueError(
            "The table's columns have several levels (a Pandas MultiIndex), which can't be shown "
            "or summarized. Flatten them into single names first, e.g., with "
            '`df.columns = ["_".join(map(str, c)) for c in df.columns]`.'
        )

    if all(isinstance(name, str) for name in data.columns):
        return data

    return data.rename(columns=str)


# TODO: Should straight up remove this
def _convert_to_narwhals(df: IntoFrame | Frame) -> nw.DataFrame[Any] | nw.LazyFrame[Any]:
    # Convert the DataFrame to a format that narwhals can work with
    df = _arrow_string_views_as_strings(df)
    result = nw.from_native(df)
    assert is_narwhals_dataframe(result) or is_narwhals_lazyframe(result)
    return result


def _is_real_number(value: Any) -> bool:
    # `Decimal` isn't registered as `numbers.Real`; `bool` is (as an `Integral`) but isn't a number
    # for the purposes of set membership
    return isinstance(value, (numbers.Real, Decimal)) and not isinstance(value, bool)


def _is_float_value(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, numbers.Integral)


def _unscaled_decimal(value: int, precision: int, scale: int) -> int | None:
    """
    Get the digits that a decimal type stores for an integer (e.g., `500` for `5` with a scale of 2).

    Returns `None` if the type can't hold the integer exactly. With a negative scale, only multiples
    of a power of ten can be held (e.g., of 100 with a scale of -2).
    """
    if scale < 0:
        unscaled, remainder = divmod(value, 10**-scale)
        if remainder:
            return None
    else:
        unscaled = value * 10**scale
    return unscaled if abs(unscaled) < 10**precision else None


def _arrow_decimal_values(tbl: Frame, column: str, values: list[Any]) -> Any:
    """
    Convert a set of integers (and `None`) to the exact type of a PyArrow decimal column.

    PyArrow would otherwise cast the column to integers if the type of the column can't hold every
    64-bit integer, and this fails if the column has any fractional values. The integers that the
    type of the column can't hold are left out as they can't be in the column.

    The type is taken from the native table since the Narwhals dtype doesn't always have it: older
    versions give no precision or scale, and newer ones give `Unknown` for 256-bit decimals.

    Returns `None` if the column isn't a PyArrow decimal column (of a PyArrow or a pandas table).
    """
    native: Any = tbl.to_native()
    if tbl.implementation.is_pyarrow():
        arrow_type = native.schema.field(column).type
    elif tbl.implementation.is_pandas_like():
        arrow_type = getattr(native[column].dtype, "pyarrow_dtype", None)
    else:
        return None
    if arrow_type is None:
        return None

    import pyarrow as pa

    # (PyArrow has no `is_in()` for its 32-bit and 64-bit decimals)
    if pa.types.is_decimal128(arrow_type):
        make_type = pa.decimal128
    elif pa.types.is_decimal256(arrow_type):
        make_type = pa.decimal256
    else:
        return None

    precision, scale = arrow_type.precision, arrow_type.scale
    unscaled = [None if v is None else _unscaled_decimal(int(v), precision, scale) for v in values]
    # The digits are put in the type of the column as they are, since PyArrow can't convert every
    # value that fits (e.g., a 0 if the scale is above the precision)
    array: Any = pa.array(
        [u for v, u in zip(values, unscaled) if v is None or u is not None],
        type=make_type(precision, 0),
    ).view(arrow_type)
    if tbl.implementation.is_pyarrow():
        return array

    import pandas as pd

    return pd.array(array, dtype=pd.ArrowDtype(arrow_type))


def _as_float(column: str, tbl: Frame | None) -> nw.Expr:
    """
    Get a numeric column as `Float64`, with each decimal as the float that's written the same.

    PyArrow multiplies the digits of a decimal by a power of 10, so it converts `0.35` to
    `0.35000000000000003` (`35 * 0.01`), which isn't equal to the float `0.35`. Reading the
    decimal's text gives the nearest float, as the other backends do.
    """
    expr = nw.col(column)
    if (
        tbl is not None
        and (tbl.implementation.is_pyarrow() or tbl.implementation.is_pandas())
        and tbl.collect_schema()[column].is_decimal()
    ):
        expr = expr.cast(nw.String)
    return expr.cast(nw.Float64)


def _is_in(
    column: str, values: Collection[Any], dtype: DType | None, tbl: Frame | None = None
) -> nw.Expr:
    """
    Build `nw.col(column).is_in(values)`, aligning numeric values with the column's dtype.

    Polars < 2.0 coerced the column and the values of `is_in()` to a common supertype (e.g., an
    integer column checked against `[1.0, 2.0]`), whereas Polars >= 2.0 raises an
    `InvalidOperationError` when the dtypes differ. Narwhals passes `is_in()` through to the
    backend unchanged, so the values are aligned here instead. Only numeric columns checked against
    purely numeric values are adjusted; anything else (strings, temporal values, mixed-type
    collections) is passed through as is, keeping whatever behavior the backend has for it.

    Parameters
    ----------
    column
        The name of the column to check.
    values
        The values to check membership against. A `None` value is passed through as is.
    dtype
        The Narwhals dtype of `column`. If `None` (dtype unknown), no alignment is performed.
    tbl
        The Narwhals table that has the column. This is needed to check a PyArrow decimal column
        against integers, which have to be converted to the native type of the column.

    Returns
    -------
    nw.Expr
        A boolean expression.
    """
    values = list(values)
    non_null = [v for v in values if v is not None]

    if not non_null:
        # Nothing can match. PyArrow gives an empty (or all-`None`) set of values the `null` type,
        # which it refuses to compare with a string column.
        return nw.col(column).is_null() & nw.lit(False)

    if tbl is not None and all(
        isinstance(v, numbers.Integral) and not isinstance(v, bool) for v in non_null
    ):
        decimal_values = _arrow_decimal_values(tbl, column, values)
        if decimal_values is not None:
            return nw.col(column).is_in(decimal_values)

    if (
        dtype is None
        or not dtype.is_numeric()
        or not non_null
        or not all(_is_real_number(v) for v in non_null)
    ):
        return nw.col(column).is_in(values)

    # NOTE: See https://docs.pola.rs/releases/upgrade/2/#make-coercion-casts-for-is_in-strict-instead-of-lossy
    if dtype.is_float():
        # Compare as floats (an integer or `Decimal` value can't be checked against float data);
        # adding `0.0` turns `-0.0` into `0.0` on both sides, since PyArrow's `is_in()` tells them
        # apart although they're equal
        return (nw.col(column) + 0.0).is_in([None if v is None else float(v) + 0.0 for v in values])

    if dtype.is_integer() and not all(isinstance(v, numbers.Integral) for v in non_null):
        # A value can only ever match an integer if it is integral, so integral values are
        # converted to integers and all others (fractional values, NaN, infinity, values outside of
        # the 64-bit range) are dropped; this is exact, unlike casting the column to `Float64`
        # (which is lossy above 2**53)
        int_values: list[Any] = [
            None if v is None else int(v)
            for v in values
            if v is None or (math.isfinite(v) and v == int(v) and -(2**63) <= v < 2**64)
        ]
        return nw.col(column).is_in(int_values)

    if dtype.is_decimal() and any(_is_float_value(v) for v in non_null):
        # A `Decimal` column checked against float values is compared as `Float64`
        float_values = [None if v is None else float(v) for v in values]
        return _as_float(column, tbl).is_in(float_values)

    # Integer values against integer data, and integer or `Decimal` values against `Decimal` data,
    # are accepted as is
    return nw.col(column).is_in(values)


# The results columns of a step (whether each row passed, and what some steps add next to it)
_RESULT_COLUMNS = (
    "pb_is_good_",
    "pb_score_",
    "pb_cluster_",
    "pb_match_",
    "pb_reason_",
    "pb_votes_",
    # (those of `col_vals_geo_speed()`)
    "pb_prev_x_",
    "pb_prev_y_",
    "pb_distance_",
    "pb_time_",
    "pb_speed_",
)


def _match_whole_pattern(pattern: str, search: bool = False) -> str:
    """
    Write a regular expression so that it's anchored to the whole value.

    The `pattern` of a Frictionless field is an XML Schema regular expression, which has to match
    the whole value, while `col_vals_regex()` finds a match anywhere in it. Without `search=`, the
    pattern of a field is written for `col_vals_regex()`; with `search=True`, the pattern of a
    `col_vals_regex()` step is written for a field. A pattern that already starts with `^` and ends
    with `$` means the same in both, and is kept (but not one with a `|`, as in `^a|b$`).
    """
    if re.fullmatch(r"\^[^|]*(?<!\\)(?:\\\\)*\$", pattern):
        return pattern
    # Flags can only be given at the start of a pattern, so `(?i)a` goes in a group as `(?i:a)`
    flags = re.match(r"\(\?([a-z]+)\)", pattern)
    group = f"(?{flags[1]}:{pattern[flags.end() :]})" if flags else f"(?:{pattern})"
    rest = r"[\s\S]*" if search else ""
    return f"^{rest}{group}{rest}$"


def _with_row_index(
    tbl: Any, name: str, ignore: tuple[str, ...] = ()
) -> nw.DataFrame[Any] | nw.LazyFrame[Any]:
    """
    Add a zero-based row index column to a table, following the table's row order.

    Narwhals requires an `order_by=` column for row indexes on LazyFrames. Polars LazyFrames do
    have a positional row order though (and ordering by a column would number the rows in sorted
    order rather than in their actual order), so the native Polars row index is used for those.
    Other LazyFrames (e.g., database tables) have no inherent row order, so they're ordered by
    their first column, with ties broken by the other columns that can be sorted (numeric,
    temporal, string, and boolean ones) so that the numbering doesn't vary from run to run. The
    results columns (`pb_is_good_`, and the `pb_score_`, `pb_cluster_`, `pb_match_`, `pb_reason_`,
    `pb_votes_`, and speed columns that some steps add next to it) aren't used, so a table is
    numbered the same with or without them.

    Parameters
    ----------
    tbl
        A native table or a Narwhals DataFrame/LazyFrame.
    name
        The name of the row index column.
    ignore
        Other columns that aren't used to order the rows of a database table (e.g., a row index
        added earlier), so that the table is numbered the same with or without them.

    Returns
    -------
    nw.DataFrame | nw.LazyFrame
        The Narwhals table with the row index as its first column.
    """
    tbl_nw = nw.from_native(tbl)
    if isinstance(tbl_nw, nw.DataFrame):
        return tbl_nw.with_row_index(name=name)
    native = tbl_nw.to_native()
    if is_polars_lazyframe(native):
        return nw.from_native(native.with_row_index(name=name))
    schema = tbl_nw.collect_schema()
    first_col, *other_cols = [
        c for c in schema.names() if c not in _RESULT_COLUMNS and c not in ignore
    ]
    tie_breakers = [
        c
        for c in other_cols
        if (
            schema[c].is_numeric()
            or schema[c].is_temporal()
            or schema[c] in (nw.String, nw.Boolean)
        )
    ]
    return tbl_nw.with_row_index(name=name, order_by=[first_col, *tie_breakers])


def _check_column_exists(dfn: nw.DataFrame[Any] | nw.LazyFrame[Any], column: str) -> None:
    """
    Check if a column exists in a DataFrame.

    Parameters
    ----------
    dfn
        A Narwhals DataFrame or LazyFrame.
    column
        The column to check for existence.

    Raises
    ------
    ValueError
        When the column is not found in the DataFrame.
    """

    if column not in dfn.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame.")


def _count_true_values_in_column(
    tbl: IntoFrame,
    column: str,
    inverse: bool = False,
) -> int:
    """
    Count the number of `True` values in a specified column of a table.

    Parameters
    ----------
    tbl
        A Narwhals-compatible DataFrame or table-like object.
    column
        The column in which to count the `True` values.
    inverse
        If `True`, count the number of `False` values instead.

    Returns
    -------
    int
        The count of `True` (or `False`) values in the specified column.
    """

    # Convert the DataFrame to a Narwhals DataFrame (no detrimental effect if
    # already a Narwhals DataFrame)
    tbl_nw = nw.from_native(tbl)

    # Filter the table based on the column and whether we want to count True or False values
    tbl_filtered = tbl_nw.filter(nw.col(column) if not inverse else ~nw.col(column))

    # For LazyFrames, use aggregation to get the count without materializing all filtered rows
    if is_narwhals_lazyframe(tbl_filtered):
        return int(tbl_filtered.select(nw.len()).collect().item())

    # Not a LazyFrame (checked above), so it's a DataFrame
    return len(cast(nw.DataFrame[Any], tbl_filtered))


def _count_null_values_in_column(
    tbl: IntoFrame,
    column: str,
) -> int:
    """
    Count the number of Null values in a specified column of a table.

    Parameters
    ----------
    tbl
        A Narwhals-compatible DataFrame or table-like object.
    column
        The column in which to count the Null values.

    Returns
    -------
    int
        The count of Null values in the specified column.
    """

    # Convert the DataFrame to a Narwhals DataFrame (no detrimental effect if
    # already a Narwhals DataFrame)
    tbl_nw = nw.from_native(tbl)

    # Use aggregation to count null values without materializing the full frame
    # Cast to Int32 before sum to support PySpark which can't sum booleans
    result = tbl_nw.select(nw.col(column).is_null().cast(nw.Int32).sum())

    if is_narwhals_lazyframe(result):
        return int(result.collect().item())
    return int(cast(Any, result).item())


def _count_validation_units(
    tbl: IntoFrame,
    column: str,
) -> tuple[int, int, int, int]:
    """
    Compute the row count and pass/fail/null counts for a results table in a single pass.

    Given a results table with a boolean `column` (typically ``pb_is_good_``), this returns
    the total number of rows, the number of `True` values (passing test units), the number of
    `False` values (failing test units), and the number of Null values.

    Computing all four quantities in one aggregation is important for LazyFrames: otherwise each
    separate count would trigger its own `collect()`, re-executing the entire (potentially
    expensive) lazy plan multiple times.

    Parameters
    ----------
    tbl
        A Narwhals-compatible DataFrame or table-like object.
    column
        The boolean column to summarize.

    Returns
    -------
    tuple[int, int, int, int]
        A tuple of ``(n, n_passed, n_failed, n_null)``.
    """

    # Convert the DataFrame to a Narwhals DataFrame (no detrimental effect if
    # already a Narwhals DataFrame)
    tbl_nw = nw.from_native(tbl)

    # Build a single aggregation that computes all counts at once. Casting booleans to Int32
    # before summing is required for backends like PySpark (which can't sum booleans), and the
    # sums naturally ignore Null values (so `n_passed`/`n_failed` exclude nulls).
    result = tbl_nw.select(
        nw.len().alias("n"),
        nw.col(column).cast(nw.Int32).sum().alias("n_passed"),
        (~nw.col(column)).cast(nw.Int32).sum().alias("n_failed"),
        nw.col(column).is_null().cast(nw.Int32).sum().alias("n_null"),
    )

    if is_narwhals_lazyframe(result):
        result = result.collect()

    row = cast(Any, result).rows(named=True)[0]

    n = int(row["n"])
    n_passed = int(row["n_passed"] or 0)
    n_failed = int(row["n_failed"] or 0)
    n_null = int(row["n_null"] or 0)

    return n, n_passed, n_failed, n_null


def _is_numeric_dtype(dtype: str) -> bool:
    """
    Check if a given data type string represents a numeric type.

    Parameters
    ----------
    dtype
        The data type string to check.

    Returns
    -------
    bool
        `True` if the data type is numeric, `False` otherwise.
    """
    # Define the regular expression pattern for numeric data types
    numeric_pattern = re.compile(r"^(u?int|float)\d*$|^decimal\b")
    return bool(numeric_pattern.match(dtype))


def _is_date_or_datetime_dtype(dtype: str) -> bool:
    """
    Check if a given data type string represents a date or datetime type.

    Parameters
    ----------
    dtype
        The data type string to check.

    Returns
    -------
    bool
        `True` if the data type is date or datetime, `False` otherwise.
    """
    # Define the regular expression pattern for date or datetime data types
    date_pattern = re.compile(r"^(date|datetime).*$")
    return bool(date_pattern.match(dtype))


def _is_duration_dtype(dtype: str) -> bool:
    """
    Check if a given data type string represents a duration type.

    Parameters
    ----------
    dtype
        The data type string to check.

    Returns
    -------
    bool
        `True` if the data type is a duration, `False` otherwise.
    """
    # Define the regular expression pattern for duration data types
    duration_pattern = re.compile(r"^duration.*$")
    return bool(duration_pattern.match(dtype))


def _is_nested_value(value: Any) -> bool:
    # A struct or list value: a dict, a list (or a NumPy array), or a PySpark `Row`
    return (
        hasattr(value, "asDict")
        or isinstance(value, (dict, list, tuple))
        or getattr(value, "ndim", 0) > 0
    )


def _nested_value_as_json(value: Any) -> Any:
    # The value with plain Python containers, for `json.dumps()`
    if hasattr(value, "asDict"):
        value = value.asDict()
    if isinstance(value, dict):
        return {str(key): _nested_value_as_json(item) for key, item in value.items()}
    if getattr(value, "ndim", 0) > 0:
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [_nested_value_as_json(item) for item in value]
    if hasattr(value, "item") and getattr(value, "ndim", None) == 0:
        # A NumPy scalar
        return value.item()
    return value


def _is_binary_value(value: Any) -> bool:
    return isinstance(value, (bytes, bytearray, memoryview))


def _value_as_text(value: Any) -> str:
    import json

    if _is_binary_value(value):
        return bytes(value).hex()
    if _is_nested_value(value):
        return json.dumps(_nested_value_as_json(value), default=str, ensure_ascii=False)
    return str(value)


def _nested_columns_as_text(
    frame: nw.DataFrame[Any], also: tuple[type, ...] = ()
) -> nw.DataFrame[Any]:
    """
    Write the values of struct, list, and binary columns as text.

    Great Tables and CSV writers can't take nested values or bytes (which may not be valid UTF-8),
    so tables are displayed and written with these columns as text: nested values as JSON (e.g.,
    `{"x": 1, "y": null}` and `["a", "b"]`), and bytes as hex (e.g., `0102ff`). A column of an
    extension type (such as GeoParquet's `geoarrow.wkb`) is written from its values. A null value
    stays null. A pandas `object` column is used if it has dicts, lists, or bytes in it (as PySpark
    tables have once they're converted to pandas), and so is a pandas column of a type Narwhals
    doesn't know (such as PyArrow's `large_binary`). Columns of the dtypes in `also` are written
    as text too.
    """
    pandas_like = frame.implementation.is_pandas_like()
    text_columns = []
    for name, dtype in frame.schema.items():
        always = (
            dtype.is_nested()
            or isinstance(dtype, nw.Binary)
            or (isinstance(dtype, nw.Unknown) and not pandas_like)
            or isinstance(dtype, also)
        )
        if not always and not (
            pandas_like and isinstance(dtype, (nw.Object, nw.String, nw.Unknown))
        ):
            continue
        values = frame[name].to_list()
        if not always and not any(
            _is_nested_value(value) or _is_binary_value(value) for value in values
        ):
            continue
        missing = frame[name].is_null().to_list()
        text = [
            None if is_missing else _value_as_text(value)
            for value, is_missing in zip(values, missing)
        ]
        text_columns.append(nw.new_series(name, text, nw.String(), backend=frame.implementation))

    return frame.with_columns(*text_columns) if text_columns else frame


def _arrow_type_for_view(arrow_type: Any, binary: bool = True) -> Any:
    """
    The ordinary PyArrow type that a view type is read as: `string` for `string_view` and (with
    `binary=True`) `binary` for `binary_view` and `fixed_size_binary`, or `None` for any other
    type. A dictionary stays a dictionary.
    """
    import pyarrow as pa

    if pa.types.is_dictionary(arrow_type):
        value_type = _arrow_type_for_view(arrow_type.value_type, binary=binary)
        if value_type is None:
            return None
        return pa.dictionary(arrow_type.index_type, value_type, ordered=arrow_type.ordered)
    is_string_view = getattr(pa.types, "is_string_view", None)
    if is_string_view and is_string_view(arrow_type):
        return pa.string()
    is_binary_view = getattr(pa.types, "is_binary_view", None)
    if binary and (
        (is_binary_view and is_binary_view(arrow_type)) or pa.types.is_fixed_size_binary(arrow_type)
    ):
        return pa.binary()
    return None


def _arrow_string_views_as_strings(data: Any, binary: bool = True) -> Any:
    """
    Read PyArrow `string_view` columns as ordinary strings (and, with `binary=True`,
    `binary_view` and `fixed_size_binary` columns as ordinary binary).

    Narwhals reports `string_view` columns as strings, so the string steps run on them, but
    several PyArrow kernels (`match_substring_regex`, `is_in`, `utf8_length`, and the joins) have
    no `string_view` kernel. The same is true of the two binary types, which `binary` columns can
    be checked with. The values are the same after the cast. Other tables are left as they are.

    Narwhals doesn't report `binary_view` and `fixed_size_binary` columns as binary, though, so
    `binary=False` keeps those types as they are for a check of the column types.
    """
    try:
        import pyarrow as pa
    except ImportError:  # pragma: no cover
        return data

    if is_narwhals_dataframe(data) or is_narwhals_lazyframe(data):
        native = data.to_native()
        normalized = _arrow_string_views_as_strings(native, binary=binary)
        if normalized is native:
            return data
        converted = nw.from_native(normalized)
        return converted.lazy() if is_narwhals_lazyframe(data) else converted

    from narwhals.dependencies import is_pyarrow_table

    if is_pyarrow_table(data):
        # (the schema keeps the metadata of the table and of its fields)
        schema = data.schema
        for i, field in enumerate(schema):
            new_type = _arrow_type_for_view(field.type, binary=binary)
            if new_type is not None:
                schema = schema.set(i, field.with_type(new_type))
        return data if schema.equals(data.schema) else data.cast(schema)

    # A pandas DataFrame with PyArrow-backed view columns. pandas itself can't cast those dtypes
    # (`astype` raises `NotImplementedError`), so the values go through PyArrow.
    try:
        import pandas as pd
    except ImportError:  # pragma: no cover
        return data
    if not isinstance(data, pd.DataFrame):
        return data

    out = None
    for i, dtype in enumerate(data.dtypes):
        arrow_type = getattr(dtype, "pyarrow_dtype", None)
        new_type = None if arrow_type is None else _arrow_type_for_view(arrow_type, binary=binary)
        if new_type is None:
            continue
        column = data.iloc[:, i]
        raw = [None if pd.isna(value) else value for value in column.tolist()]
        values = pa.array(raw, type=arrow_type).cast(new_type)
        out = data.copy() if out is None else out
        # (by position, since the names of columns can repeat)
        out.isetitem(i, values.to_pandas(types_mapper=pd.ArrowDtype).array)
    return data if out is None else out


def _arrow_without_extension_types(table: Any) -> Any:
    """
    A PyArrow table with the columns of extension types as their storage (e.g., GeoParquet's
    `geoarrow.wkb` as `binary`), for reading into Polars.

    Polars before 2.0 can't take extension types, either as the type of a column or as the
    `ARROW:extension:` metadata of its field (as a table read from a GeoParquet file has when
    the extension type isn't registered).
    """
    import pyarrow as pa

    def is_extension_key(key: bytes) -> bool:
        return key.startswith(b"ARROW:extension:")

    columns, fields = [], []
    changed = False
    for column, field in zip(table.columns, table.schema):
        metadata = field.metadata or {}
        if isinstance(field.type, pa.ExtensionType):
            # pyrefly: ignore[no-matching-overload]  # the stubs don't take a list of chunks with `type=`
            column = pa.chunked_array(
                [chunk.storage for chunk in column.chunks], type=field.type.storage_type
            )
        elif not any(is_extension_key(key) for key in metadata):
            columns.append(column)
            fields.append(field)
            continue
        changed = True
        metadata = {key: value for key, value in metadata.items() if not is_extension_key(key)}
        columns.append(column)
        fields.append(pa.field(field.name, column.type, field.nullable, metadata or None))

    if changed:
        table = pa.Table.from_arrays(
            columns, schema=pa.schema(fields, metadata=table.schema.metadata)
        )
    return _arrow_intervals_as_text(_arrow_decimal256_as_decimal128(table))


def _month_day_nano_text(value: Any) -> str | None:
    """Write a PyArrow `MonthDayNano` interval as text, such as `2 days` or `1 month 2 days`."""
    if value is None:
        return None
    months = int(value.months)
    days = int(value.days)
    nanos = int(value.nanoseconds)
    parts = []
    if months:
        parts.append(f"{months} month" if abs(months) == 1 else f"{months} months")
    if days:
        parts.append(f"{days} day" if abs(days) == 1 else f"{days} days")
    if nanos or not parts:
        sign = "-" if nanos < 0 else ""
        nanos = abs(nanos)
        seconds, fraction = divmod(nanos, 1_000_000_000)
        hours, rest = divmod(seconds, 3600)
        minutes, secs = divmod(rest, 60)
        clock = f"{sign}{hours:02d}:{minutes:02d}:{secs:02d}"
        if fraction:
            clock += f".{fraction:09d}".rstrip("0")
        parts.append(clock)
    return " ".join(parts)


def _arrow_intervals_as_text(table: Any) -> Any:
    """
    Write PyArrow `month_day_nano_interval` columns as text, for reading into Polars.

    Polars can't import that type. DuckDB interval columns are already cast to text before the
    same conversion; a native PyArrow table needs the same treatment.
    """
    import pyarrow as pa

    columns, fields = [], []
    changed = False
    for column, field in zip(table.columns, table.schema):
        if field.type != pa.month_day_nano_interval():
            columns.append(column)
            fields.append(field)
            continue
        changed = True
        text = [_month_day_nano_text(value) for value in column.to_pylist()]
        column = pa.array(text, type=pa.string())
        columns.append(column)
        fields.append(pa.field(field.name, pa.string(), field.nullable, field.metadata))

    if not changed:
        return table
    return pa.Table.from_arrays(columns, schema=pa.schema(fields, metadata=table.schema.metadata))


def _arrow_decimal256_as_decimal128(table: Any) -> Any:
    """
    Cast PyArrow `decimal256` columns to `decimal128`, which Polars can read.

    Polars panics when a `decimal256` column is imported (`Int256` isn't supported). A
    `decimal128` column holds the same values whenever they fit in 38 digits, which is the
    usual case. If a value needs more digits, or the scale isn't one that Polars can take
    (from 0 to 38 digits), the column is written as text instead.
    """
    import pyarrow as pa

    columns, fields = [], []
    changed = False
    for column, field in zip(table.columns, table.schema):
        if not pa.types.is_decimal256(field.type):
            columns.append(column)
            fields.append(field)
            continue
        changed = True
        precision, scale = min(field.type.precision, 38), field.type.scale
        as_decimal = None
        if 0 <= scale <= precision:
            try:
                as_decimal = column.cast(pa.decimal128(precision, scale))
            except (pa.ArrowInvalid, pa.ArrowNotImplementedError, OverflowError):
                pass
        column = column.cast(pa.string()) if as_decimal is None else as_decimal
        columns.append(column)
        fields.append(pa.field(field.name, column.type, field.nullable, field.metadata))

    if not changed:
        return table
    return pa.Table.from_arrays(columns, schema=pa.schema(fields, metadata=table.schema.metadata))


def _ibis_geometry_as_wkb(table: Any) -> Any:
    """
    An Ibis table with its geometry columns as WKB (binary), for collecting its rows.

    On DuckDB, that's done with `ST_AsWKB()`, since a cast to `BLOB` gives DuckDB's own geometry
    format before version 1.5, and on BigQuery with `ST_ASBINARY()`, since a `GEOGRAPHY` can't be
    cast to `BYTES`.
    """
    import ibis

    geometry_columns = table.schema().geospatial
    if not geometry_columns:
        return table

    backend = ibis.get_backend(table).name
    if backend == "bigquery":

        def as_wkb(column: Any) -> Any:
            return column.as_binary()

    elif backend == "duckdb":
        import ibis.expr.datatypes as dt

        # pyrefly: ignore[no-matching-overload]  # the overloads don't cover `signature=`
        as_wkb = ibis.udf.scalar.builtin(
            lambda geom: None, name="ST_AsWKB", signature=((dt.geometry,), dt.binary)
        )
    else:

        def as_wkb(column: Any) -> Any:
            return column.cast("binary")

    return table.mutate(**{name: as_wkb(table[name]) for name in geometry_columns})


def _as_geodataframe(native: Any, like: Any = None) -> Any:
    """
    A pandas table with geometry columns as a geopandas `GeoDataFrame`.

    Narwhals gives back a pandas `DataFrame` when it adds or drops columns of a `GeoDataFrame`, so
    the rows that Pointblank gives back from one (e.g., the data extracts) would lose the class. The
    geometry columns keep their CRS, so it's enough to wrap the table again. The active geometry is
    that of `like` (the validated table) if the table has that column, and otherwise its first
    geometry column. Any other table is given back as is.
    """
    gpd = sys.modules.get("geopandas")
    pd = sys.modules.get("pandas")
    if gpd is None or pd is None:
        return native
    if not isinstance(native, pd.DataFrame) or isinstance(native, gpd.GeoDataFrame):
        return native

    geometry_columns = [
        name for name, dtype in native.dtypes.items() if isinstance(dtype, gpd.array.GeometryDtype)
    ]
    if not geometry_columns:
        return native

    active = (
        getattr(like, "_geometry_column_name", None) if isinstance(like, gpd.GeoDataFrame) else None
    )
    return gpd.GeoDataFrame(
        native, geometry=active if active in geometry_columns else geometry_columns[0]
    )


def _get_column_dtype(
    dfn: nw.DataFrame[Any] | nw.LazyFrame[Any],
    column: str,
    raw: bool = False,
    lowercased: bool = True,
) -> str | nw.dtypes.DType | None:
    """
    Get the data type of a column in a DataFrame.

    Parameters
    ----------
    dfn
        A Narwhals DataFrame.
    column
        The column from which to get the data type.
    raw
        If `True`, return the raw DType object (or None if column not found).
    lowercased
        If `True`, return the data type string in lowercase.

    Returns
    -------
    str | nw.dtypes.DType | None
        The data type of the column as a string, or the raw DType object if `raw=True`.
    """

    if raw:  # pragma: no cover
        return dfn.collect_schema().get(column)

    column_dtype_str = str(dfn.collect_schema().get(column))

    if lowercased:
        return column_dtype_str.lower()

    return column_dtype_str


def _check_column_type(
    dfn: nw.DataFrame[Any] | nw.LazyFrame[Any], column: str, allowed_types: list[str]
) -> None:
    """
    Check if a column is of a certain data type.

    Parameters
    ----------
    dfn
        A Narwhals DataFrame.
    column
        The column to check for data type.
    dtype
        The data type to check for. These are shorthand types and the following are supported:
        - `"numeric"`: Numeric data types (`int`, `uint`, `float`, `decimal`)
        - `"str"`: String data type
        - `"bool"`: Boolean data type
        - `"datetime"`: Date or Datetime data type
        - `"duration"`: Duration data type
        - `"nested"`: List, fixed-size list (array), and struct data types

    Raises
    ------
    TypeError
        When the column is not of the specified data type.
    """

    # Get the data type of the column as a lowercase string
    column_dtype = str(dfn.collect_schema().get(column)).lower()

    # If `allowed_types` is empty, raise a ValueError
    if not allowed_types:
        raise ValueError("No allowed types specified.")

    # If any of the supplied `allowed_types` are not in the `GENERAL_COLUMN_TYPES` list,
    # raise a ValueError
    _check_invalid_fields(fields=allowed_types, valid_fields=GENERAL_COLUMN_TYPES)

    if _is_numeric_dtype(dtype=column_dtype) and "numeric" not in allowed_types:
        raise TypeError(f"Column '{column}' is numeric.")

    if column_dtype == "string" and "str" not in allowed_types:
        raise TypeError(f"Column '{column}' is a string.")

    if column_dtype == "boolean" and "bool" not in allowed_types:
        raise TypeError(f"Column '{column}' is a boolean.")

    if _is_date_or_datetime_dtype(dtype=column_dtype) and "datetime" not in allowed_types:
        raise TypeError(f"Column '{column}' is a date or datetime.")

    if _is_duration_dtype(dtype=column_dtype) and "duration" not in allowed_types:
        raise TypeError(f"Column '{column}' is a duration.")

    # (other steps can check a time column, but it has no string methods)
    if column_dtype == "time" and set(allowed_types) == {"str"}:
        raise TypeError(f"Column '{column}' is a time.")

    if column_dtype.startswith(("list(", "array(")) and "nested" not in allowed_types:
        raise TypeError(f"Column '{column}' is a list.")

    if column_dtype.startswith("struct(") and "nested" not in allowed_types:
        raise TypeError(f"Column '{column}' is a struct.")


def _column_test_prep(
    df: IntoFrame, column: str, allowed_types: list[str] | None, check_exists: bool = True
) -> nw.DataFrame[Any] | nw.LazyFrame[Any]:
    # Convert the DataFrame to a format that narwhals can work with.
    dfn = _convert_to_narwhals(df=df)

    # Check if the column exists
    if check_exists:
        _check_column_exists(dfn=dfn, column=column)

    # Check if the column is of the allowed types. Raise a TypeError if not.
    if allowed_types:
        dfn = _null_only_object_column_as_nulls(dfn=dfn, column=column, allowed_types=allowed_types)
        dfn = _null_type_column_as_strings(dfn=dfn, column=column, allowed_types=allowed_types)
        _object_bool_column_as_boolean(dfn=dfn, column=column, allowed_types=allowed_types)
        _object_non_str_column_refused(dfn=dfn, column=column, allowed_types=allowed_types)
        _check_column_type(dfn=dfn, column=column, allowed_types=allowed_types)

    return dfn


def _null_only_object_column_as_nulls(
    dfn: nw.DataFrame[Any] | nw.LazyFrame[Any],
    column: str,
    allowed_types: list[str],
) -> nw.DataFrame[Any] | nw.LazyFrame[Any]:
    """
    Read a pandas object column that holds only nulls as a column of nulls.

    Narwhals infers an `object` column's type from its non-null values and reports one with none
    as a string column, which a numeric check would refuse. Such a column has no values at all, so
    it's replaced with an all-null `Float64` column for a check that takes numbers but not strings.
    The check then counts the nulls the way it does for a pandas float column or a Polars or
    PyArrow column.
    """

    if "numeric" not in allowed_types or "str" in allowed_types:
        return dfn

    if is_narwhals_lazyframe(dfn) or not dfn.implementation.is_pandas():
        return dfn

    if str(dfn.collect_schema().get(column)).lower() != "string":
        return dfn

    if str(dfn.to_native()[column].dtype) != "object":
        return dfn

    if int(dfn.select(nw.col(column).is_null().sum()).item()) != len(dfn):
        return dfn

    return dfn.with_columns(
        nw.new_series(column, [None] * len(dfn), nw.Float64(), backend=dfn.implementation)
    )


def _null_type_column_as_strings(
    dfn: nw.DataFrame[Any] | nw.LazyFrame[Any],
    column: str,
    allowed_types: list[str],
) -> nw.DataFrame[Any] | nw.LazyFrame[Any]:
    """
    Read a column of the null type as a string column, for a step that only takes strings.

    Polars and PyArrow give a column without any values the null type (e.g., one made from a list
    of `None`s), which has no string methods. All of its values are missing, so the step then
    counts them the way it does for an all-null string column.
    """

    if set(allowed_types) != {"str"} or dfn.collect_schema().get(column) != nw.Unknown:
        return dfn

    native: Any = dfn.to_native()
    if dfn.implementation.is_polars():
        import polars as pl

        is_null_type = native.collect_schema()[column] == pl.Null
    elif dfn.implementation.is_pyarrow():
        is_null_type = str(native.schema.field(column).type) == "null"
    else:
        # (the dtype of a PyArrow-backed pandas column)
        is_null_type = str(getattr(native[column], "dtype", None)) == "null[pyarrow]"

    return dfn.with_columns(nw.col(column).cast(nw.String)) if is_null_type else dfn


def _object_bool_column_as_boolean(
    dfn: nw.DataFrame[Any] | nw.LazyFrame[Any],
    column: str,
    allowed_types: list[str],
) -> None:
    """
    Refuse a pandas object column that holds booleans, as a boolean column is refused.

    Narwhals reports an `object` column's type as `Object` whatever it holds, so the boolean check in
    `_check_column_type()` never sees the booleans inside one. A column of flags read from a CSV or
    built from a list with missing values is often such a column, and a comparison step would then
    evaluate it while refusing the same values in a `bool` or `boolean` column.
    """

    if "bool" in allowed_types:
        return

    if is_narwhals_lazyframe(dfn) or not dfn.implementation.is_pandas():
        return

    native = dfn.to_native()
    if str(native[column].dtype) != "object":
        return

    values = native[column].dropna()
    if len(values) == 0:
        return

    # `numpy.bool_` is not a `bool` instance, and both reach an object column.
    if all(type(value).__name__ in ("bool", "bool_") for value in values):
        raise TypeError(f"Column '{column}' is a boolean.")


def _object_non_str_column_refused(
    dfn: nw.DataFrame[Any] | nw.LazyFrame[Any],
    column: str,
    allowed_types: list[str],
) -> None:
    """
    Refuse a pandas object column without a string in it, for a step that only takes strings.

    Narwhals reports an `object` column's type as `Object` whatever it holds, so the string check in
    `_check_column_type()` never sees the values inside one. A string step then reaches pandas'
    `.str` accessor on a column of numbers or dates, which raises an `AttributeError` from pandas
    rather than the evaluation error every other unsupported column type gets.
    """

    if set(allowed_types) != {"str"}:
        return

    if is_narwhals_lazyframe(dfn) or not dfn.implementation.is_pandas():
        return

    native = dfn.to_native()
    if str(native[column].dtype) != "object":
        return

    values = native[column].dropna()
    if len(values) == 0:
        return

    # pandas tolerates an object column that mixes strings with other values, so only a column
    # with no string at all is refused.
    if not any(isinstance(value, str) for value in values):
        raise TypeError(f"Column '{column}' is not a string.")


def _column_subset_test_prep(
    df: IntoFrame, columns_subset: list[str] | None, check_exists: bool = True
) -> nw.DataFrame[Any] | nw.LazyFrame[Any]:
    # Convert the DataFrame to a format that narwhals can work with.
    dfn = _convert_to_narwhals(df=df)

    # Check whether all columns exist
    if check_exists and columns_subset:
        for column in columns_subset:
            _check_column_exists(dfn=dfn, column=column)

    return dfn


_PBUnresolvedColumn = (
    str
    | Collection[str]
    | Collection[Column]
    | Column
    | ColumnSelector
    | ColumnSelectorNarwhals
    | ListColumn
)
_PBResolvedColumn = (
    Column
    | ColumnLiteral
    | ColumnSelectorNarwhals
    | Collection[Column]
    | Collection[str]
    | Collection[ListColumn]
)


def _resolve_columns(columns: _PBUnresolvedColumn) -> _PBResolvedColumn:
    # If `columns` is a ColumnSelector or Narwhals selector, call `col()` on it to later
    # resolve the columns
    if isinstance(columns, (ColumnSelector, nw.selectors.Selector)):
        columns = col(columns)

    # If `columns` is Column value, a string, or a `pb.list_len()` or `pb.elements()` column,
    # place it in a list for iteration
    if isinstance(columns, (Column, str, ListColumn)):
        return cast("list[Column] | list[str] | list[ListColumn]", [columns])

    return columns


def _resolve_columns_subset(
    columns_subset: _PBUnresolvedColumn | None,
) -> Column | list[str] | None:
    from pointblank.geo import GeoPoint

    if isinstance(columns_subset, (ListColumn, GeoPoint)) or (
        isinstance(columns_subset, Collection)
        and not isinstance(columns_subset, str)
        and any(isinstance(name, (ListColumn, GeoPoint)) for name in columns_subset)
    ):
        raise ValueError(
            "`columns_subset=` takes the names of columns (or paths to fields of struct columns), "
            "not `pb.list_len()`, `pb.elements()`, a `pb.geo` measure (such as `pb.geo.area()`), "
            "or `pb.geo.point()`."
        )
    # A selector becomes a `Column` that's resolved at interrogation, where all the columns it
    # selects are used together in one step (unlike `columns=`, which makes a step per column)
    if isinstance(columns_subset, (ColumnSelector, nw.selectors.Selector)):
        return col(columns_subset)
    if isinstance(columns_subset, str):
        return [columns_subset]
    if columns_subset is None or isinstance(columns_subset, Column):
        return columns_subset
    # Any other collection of names (e.g., a tuple) becomes a list, which is what interrogation uses
    return [cast(str, name) for name in columns_subset]


def _narwhals_expr_nodes(expr: nw.Expr) -> list[Any]:
    # Narwhals doesn't have a public API for inspecting expressions so this relies on the
    # `_nodes` attribute (present in recent versions); callers must guard against failure
    nodes = list(expr._nodes)
    for node in list(nodes):
        for arg in (*node.exprs, *node.kwargs.values()):
            if isinstance(arg, nw.Expr):
                nodes.extend(_narwhals_expr_nodes(arg))
    return nodes


def _get_expr_root_names(expr: Any) -> list[str]:
    """
    Get the names of the columns referenced by a `col_vals_expr()` expression.

    Polars, Narwhals, and Ibis expressions are supported. An empty list is returned when the
    columns can't be determined (e.g., for callables, PySpark columns, or Polars expressions that
    use `pl.all()` or regex column selection).
    """
    if isinstance(expr, StoredValue):
        # An expression read from a results file has the columns it used
        return list(expr.fields.get("columns") or [])

    try:
        module = type(expr).__module__.split(".")[0]

        if module == "polars":
            names = expr.meta.root_names()

        elif isinstance(expr, nw.Expr):
            names = [
                name
                for node in _narwhals_expr_nodes(expr)
                if node.name == "col"
                for name in node.kwargs.get("names", [])
            ]

        elif module == "ibis" and hasattr(expr, "op"):
            import ibis.expr.operations as ops

            names = [field.name for field in expr.op().find(ops.Field)]

        else:
            return []

        # De-duplicate while keeping the order in which the columns were referenced
        return list(dict.fromkeys(str(name) for name in names))

    except Exception:
        return []


def _get_sql_condition_columns(condition: Any) -> list[str]:
    """
    Get the names of the columns used in a `col_vals_sql()` condition.

    The condition is read with Polars (when installed) and otherwise with sqlglot, which reads the
    SQL of most databases. An empty list is returned when neither can read it.
    """
    if not isinstance(condition, str):
        return []

    names: list[str] = []

    if _is_lib_present(lib_name="polars"):
        try:
            import polars as pl

            names = pl.sql_expr(f"({condition}\n)").meta.root_names()
        except Exception:
            names = []

    if not names and _is_lib_present(lib_name="sqlglot"):
        try:
            import sqlglot
            from sqlglot import exp

            names = [column.name for column in sqlglot.parse_one(condition).find_all(exp.Column)]
        except Exception:
            names = []

    # De-duplicate while keeping the order in which the columns were referenced
    return list(dict.fromkeys(str(name) for name in names))


def _get_expr_alias(expr: Any) -> str | None:
    """
    Get the name explicitly given to a `col_vals_expr()` expression through an alias.

    Supported are Polars (`.alias()`), Narwhals (`.alias()`), and Ibis (`.name()`) expressions.
    `None` is returned when the expression wasn't given a name or the name can't be determined.
    """
    if isinstance(expr, StoredValue):
        alias = expr.fields.get("alias")
        return None if alias is None else str(alias)

    try:
        module = type(expr).__module__.split(".")[0]

        if module == "polars":
            # Only report a name if one was set (otherwise the output name is just the name of
            # the first column in the expression)
            if expr.meta.eq(expr.meta.undo_aliases()):
                return None
            return expr.meta.output_name(raise_if_undetermined=False)

        if isinstance(expr, nw.Expr):
            aliases = [node.kwargs["name"] for node in expr._nodes if node.name == "alias"]
            return str(aliases[-1]) if aliases else None

        if module == "ibis" and hasattr(expr, "op"):
            import ibis.expr.operations as ops

            op = expr.op()
            return str(op.name) if isinstance(op, ops.Alias) else None

    except Exception:
        return None

    return None


@functools.lru_cache(maxsize=8)
def _parse_source(source: str) -> ast.Module:
    # Several steps are usually defined in the same file or notebook cell, so cache the parsing
    return ast.parse(source)


def _get_source_span(
    source: str,
    start: tuple[int, int],
    end: tuple[int, int],
    limit: tuple[int, int],
    expand_parens: bool = False,
) -> str:
    # AST positions are given as line numbers and UTF-8 byte offsets within the lines, so work
    # with the encoded source
    lines = source.encode("utf-8").splitlines(keepends=True)
    line_starts = [0]
    for line in lines:
        line_starts.append(line_starts[-1] + len(line))
    source_bytes = b"".join(lines)

    def _offset(position: tuple[int, int]) -> int:
        return line_starts[position[0] - 1] + position[1]

    i_start, i_end, i_limit = _offset(start), _offset(end), _offset(limit)

    # Widen the span to take in any pairs of parentheses enclosing it (the opening one being
    # beyond `limit`, so that the parentheses of the call itself are excluded)
    while expand_parens:
        before = source_bytes[i_limit:i_start].rstrip()
        after = source_bytes[i_end:].lstrip()
        if len(before.lstrip()) > 1 and before.endswith(b"(") and after.startswith(b")"):
            i_start = len(before) - 1 + i_limit
            i_end = len(source_bytes) - len(after) + 1
        else:
            break

    # Pad the first line with spaces so that it lines up with any continuation lines
    line_start = source_bytes.rfind(b"\n", 0, i_start) + 1
    padding = " " * len(source_bytes[line_start:i_start].decode("utf-8"))

    return padding + source_bytes[i_start:i_end].decode("utf-8")


def _get_caller_arg_source(method_name: str, arg_name: str, arg_index: int = 0) -> str | None:
    """
    Get the source text of an argument as written in the user's call to a method.

    This is to be called directly from within the method (e.g., `Validate.col_vals_expr()`). The
    call is located through the exact source position of the caller's current instruction, which
    requires Python 3.11 or later. `None` is returned whenever the text can't be determined with
    certainty: on earlier Python versions, when the source isn't available (e.g., in the standard
    Python REPL or with `exec()`), when the method was called from within pointblank (e.g., when
    building a validation from YAML), or when the argument was supplied through `*args` or
    `**kwargs` unpacking.
    """
    if sys.version_info < (3, 11):
        return None

    frame = inspect.currentframe()

    try:
        # The frame of the code that called the method that called this function
        caller = cast(Any, frame).f_back.f_back

        if caller.f_globals.get("__name__", "").split(".")[0] == "pointblank":
            return None

        _, end_lineno, _, end_col_offset = list(caller.f_code.co_positions())[caller.f_lasti // 2]

        filename = caller.f_code.co_filename
        linecache.checkcache(filename)
        source = "".join(linecache.getlines(filename, caller.f_globals))

        if not source or end_lineno is None or end_col_offset is None:
            return None

        # The call that ends exactly where the caller's current instruction ends must be the only
        # one there and it must be a call of the method
        calls = [
            node
            for node in ast.walk(_parse_source(source))
            if isinstance(node, ast.Call)
            and (node.end_lineno, node.end_col_offset) == (end_lineno, end_col_offset)
        ]
        if len(calls) != 1:
            return None

        call = calls[0]
        func_name = getattr(call.func, "attr", getattr(call.func, "id", None))
        if func_name != method_name:
            return None

        if any(isinstance(arg, ast.Starred) for arg in call.args) or any(
            keyword.arg is None for keyword in call.keywords
        ):
            return None

        keywords = [keyword for keyword in call.keywords if keyword.arg == arg_name]

        if keywords:
            # The keyword's source (e.g., `expr=(...)`) includes any parentheses around the value,
            # which aren't part of the value's own node
            start = (keywords[0].lineno, keywords[0].col_offset)
            end = (keywords[0].end_lineno, keywords[0].end_col_offset)
        elif len(call.args) > arg_index:
            arg_node = call.args[arg_index]
            start = (arg_node.lineno, arg_node.col_offset)
            end = (arg_node.end_lineno, arg_node.end_col_offset)
        else:
            return None

        arg_source = _get_source_span(
            source=source,
            start=start,
            end=cast(tuple[int, int], end),
            # Parentheses beyond the end of the method name belong to the call itself
            limit=cast(tuple[int, int], (call.func.end_lineno, call.func.end_col_offset)),
            expand_parens=not keywords,
        )

        # Remove the indentation of any continuation lines (the first line is padded so that it
        # gets the same treatment) and then the `expr=` part of a keyword argument
        arg_source = textwrap.dedent(arg_source).strip()
        if keywords:
            arg_source = arg_source[len(arg_name) :].lstrip().removeprefix("=").lstrip()

        return arg_source or None

    except Exception:
        return None

    finally:
        del frame


def _get_fn_name() -> str | None:
    # Get the current function name
    frame = inspect.currentframe()
    if frame is None or frame.f_back is None:  # pragma: no cover
        return None
    return frame.f_back.f_code.co_name


def _get_assertion_from_fname() -> str | None:
    # Get the current function name
    frame = inspect.currentframe()
    if frame is None or frame.f_back is None:  # pragma: no cover
        return None
    func_name = frame.f_back.f_code.co_name

    # Use the `ASSERTION_TYPE_METHOD_MAP` dictionary to get the assertion type
    return ASSERTION_TYPE_METHOD_MAP.get(func_name)


def _check_invalid_fields(fields: list[str], valid_fields: list[str]) -> None:
    """
    Check if any fields in the list are not in the valid fields list.

    Parameters
    ----------
    fields
        The list of fields to check.
    valid_fields
        The list of valid fields.

    Raises
    ------
    ValueError
        If any field in the list is not in the valid fields list.
    """
    for field in fields:
        if field not in valid_fields:
            raise ValueError(f"Invalid field: {field}")


def _format_to_integer_value(x: int | float, locale: str = "en") -> str:
    """
    Format a numeric value as an integer according to a locale's specifications.

    Parameters
    ----------
    value
        The value to format.

    Returns
    -------
    str
        The formatted integer value.
    """

    if not isinstance(x, (int, float)):
        raise TypeError("The `x=` value must be an integer or float.")

    # Use the built-in Python formatting if Polars isn't present
    if not _is_lib_present(lib_name="polars"):
        return f"{x:,d}"

    import polars as pl

    # Format the value as an integer value
    gt = GT(pl.DataFrame({"x": [x]})).fmt_integer(columns="x", locale=locale)
    formatted_vals = _get_column_of_values(gt, column_name="x", context="html")

    return formatted_vals[0]


def _format_to_float_value(
    x: int | float,
    decimals: int = 2,
    n_sigfig: int | None = None,
    compact: bool = False,
    locale: str = "en",
) -> str:
    """
    Format a numeric value as a float value according to a locale's specifications.

    Parameters
    ----------
    value
        The value to format.

    Returns
    -------
    str
        The formatted float value.
    """

    if not isinstance(x, (int, float)):
        raise TypeError("The `x=` value must be an integer or float.")

    # Use the built-in Python formatting if Polars isn't present
    if not _is_lib_present(lib_name="polars"):
        return f"{x:,.{decimals}f}"

    import polars as pl

    # Format the value as a float value
    gt = GT(pl.DataFrame({"x": [x]})).fmt_number(
        columns="x", decimals=decimals, n_sigfig=n_sigfig, compact=compact, locale=locale
    )
    formatted_vals = _get_column_of_values(gt, column_name="x", context="html")

    return formatted_vals[0]


def _pivot_to_dict(col_dict: Mapping[str, Any]):  # TODO : Type hint and unit test
    result_dict = {}
    for _col, sub_dict in col_dict.items():
        for key, value in sub_dict.items():
            # add columns fields not present
            if key not in result_dict:
                result_dict[key] = [None] * len(col_dict)
            result_dict[key][list(col_dict.keys()).index(_col)] = value
    return result_dict
