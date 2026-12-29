from __future__ import annotations

import datetime
import functools
import json
import math
import numbers
import os
import re
import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

import narwhals as nw

if TYPE_CHECKING:
    from great_tables import GT

__all__ = ["Comparison", "SchemaDiff", "compare"]

# Row statuses, in report order. One row status is assigned per test unit (an aligned row).
ROW_STATUSES = ("match", "changed", "missing", "extra", "dup_key")

# Internal column names used in the joined frame (chosen so they won't collide with user columns)
_TGT_SUFFIX = "__pb_t"
_IN_SOURCE = "__pb_in_s"
_IN_TARGET = "__pb_in_t"
_STATUS = "__pb_status"
_ROW_IDX = "__pb_row"
_N_SOURCE = "__pb_n_s"
_N_TARGET = "__pb_n_t"

# Column name used for the row number in positional mode (matches Pointblank's extracts)
_ROW_NUM_COL = "_row_num_"

# Name of the status column in `tbl_match()` data extracts
_STATUS_OUT_COL = "_status_"

_NORMALIZERS = ("strip", "lower", "upper", "collapse_whitespace", "round")

_DURATION_UNITS = {
    "us": "microseconds",
    "ms": "milliseconds",
    "s": "seconds",
    "m": "minutes",
    "h": "hours",
    "d": "days",
    "w": "weeks",
}


@dataclass(frozen=True)
class SchemaDiff:
    """
    Differences between the schemas of the source and target tables.

    Changes to a table's columns are often more disruptive than changes to its values. A dropped
    column breaks the queries that select it, a retyped column changes how values sort and
    aggregate, and a renamed column looks like one column removed and another added. Every
    [`Comparison`](`pointblank.Comparison`) checks the two schemas before comparing values and
    records what it found in its `schema_diff` attribute, which is a `SchemaDiff`.

    Whether these differences fail the comparison depends on `schema=` in
    [`compare()`](`pointblank.compare`). With the default `"strict"`, any difference other than an
    explicit rename means that every row counts as failing. With `"common"`, the differences are
    only reported, and the shared columns are compared as usual. Either way, the `SchemaDiff`
    lists the differences, and they appear in the *Schema differences* section of the comparison
    report.

    Column names refer to the source table except in `only_in_target` (and the second element of
    `renamed` and `case_only` pairs), which refer to the target table. A `SchemaDiff` is
    immutable.

    Attributes
    ----------
    only_in_source
        Columns present in the source but not the target.
    only_in_target
        Columns present in the target but not the source.
    dtype_changed
        `(column, source_dtype, target_dtype)` for shared columns whose data types differ.
    renamed
        `(source_column, target_column)` pairs paired up through `column_map=`.
    case_only
        `(source_column, target_column)` pairs whose names differ only by letter case. These are
        *not* paired up automatically (they also appear in `only_in_source`/`only_in_target`); use
        `column_map=` to compare them.
    reordered
        `True` if the shared columns appear in a different order in the two tables.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Let's compare a table of customers with a version written by a migrated job. The new version
    stores the signup date as a string, capitalizes one column name, and adds a column.

    ```{python}
    import pointblank as pb
    import polars as pl
    from datetime import date

    customers = pl.DataFrame(
        {
            "customer_id": [1, 2, 3],
            "email": ["ana@example.com", "ben@example.com", "cho@example.com"],
            "signup": [date(2024, 1, 5), date(2024, 2, 11), date(2024, 3, 2)],
        }
    )

    customers_migrated = pl.DataFrame(
        {
            "customer_id": [1, 2, 3],
            "Email": ["ana@example.com", "ben@example.com", "cho@example.com"],
            "signup": ["2024-01-05", "2024-02-11", "2024-03-02"],
            "loaded_at": ["2025-06-01"] * 3,
        }
    )

    comparison = pb.compare(customers, customers_migrated, keys="customer_id")

    comparison.schema_diff
    ```

    Each kind of difference has its own field. `email` and `Email` appear in `only_in_source` and
    `only_in_target`, since column names are case-sensitive, and `case_only` points out that the
    two names differ only in case. `signup` is in `dtype_changed` with both data types, and
    `loaded_at` is new in the target.

    Because the schemas differ and `schema="strict"` is the default, no row passes:

    ```{python}
    comparison.schema_diff.matches, comparison.n_passed
    ```

    Pairing up the renamed column with `column_map=` resolves the case change, and
    `schema="common"` reports the other two differences without failing any rows:

    ```{python}
    relaxed = pb.compare(
        customers,
        customers_migrated,
        keys="customer_id",
        column_map={"email": "Email"},
        schema="common",
    )

    relaxed.schema_diff
    ```

    The rename now appears in `renamed`, and `case_only` is empty. The retyped `signup` column is
    still listed, but it no longer fails the comparison. When a column's two data types can't be
    compared directly (here, a date and a string), both sides are compared as strings, so the
    three dates still match:

    ```{python}
    relaxed.status_counts
    ```

    So `schema="common"` answers whether the values survived the migration, while the
    `SchemaDiff` records how the columns changed along the way. For a schema check that doesn't
    compare any values, see
    [`Validate.col_schema_match()`](`pointblank.Validate.col_schema_match`).

    See Also
    --------
    pointblank.compare : Compare two tables, including their schemas.
    Comparison : The comparison result that holds a `SchemaDiff`.
    Validate.col_schema_match : Check a table against an expected schema.
    """

    only_in_source: list[str] = field(default_factory=list)
    only_in_target: list[str] = field(default_factory=list)
    dtype_changed: list[tuple[str, str, str]] = field(default_factory=list)
    renamed: list[tuple[str, str]] = field(default_factory=list)
    case_only: list[tuple[str, str]] = field(default_factory=list)
    reordered: bool = False

    @property
    def matches(self) -> bool:
        """Whether the two schemas match.

        This is the yes-or-no answer behind the schema check in
        [`compare()`](`pointblank.compare`). It's `False` if any of `only_in_source`,
        `only_in_target`, or `dtype_changed` is non-empty, or if `reordered` is `True`. Renames
        listed in `renamed` don't count against it, because they were declared with
        `column_map=`. Names that differ only in case do count, since they also appear in
        `only_in_source` and `only_in_target`. Note that column order matters here: the same
        columns in a different order don't match.

        With `schema="strict"` (the default in `~~pointblank.compare()`), a `False` value here means
        the comparison fails as a whole, with no rows passing. With `schema="common"`, it's reported
        but doesn't affect the result. [`Comparison.schema_ok`](`pointblank.Comparison.schema_ok`)
        combines the two: it's this value under `"strict"` and always `True` under `"common"`.

        Returns
        -------
        bool
            `True` if the schemas match, allowing for explicit renames.

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        Two tables with the same columns in a different order have different schemas, even though
        every value matches:

        ```{python}
        import pointblank as pb
        import polars as pl

        stock = pl.DataFrame({"sku": ["A-1", "A-2"], "qty": [12, 30], "bin": ["B4", "C1"]})
        stock_reordered = stock.select("sku", "bin", "qty")

        comparison = pb.compare(stock, stock_reordered, keys="sku")

        comparison.schema_diff.matches, comparison.schema_diff.reordered
        ```

        Since the default is `schema="strict"`, the comparison as a whole fails:

        ```{python}
        comparison.schema_ok, comparison.n_passed
        ```

        If column order doesn't matter for the use at hand, use `schema="common"` to compare the
        values regardless. The `SchemaDiff` still records the reordering, so it isn't lost from
        the report.
        """
        return not (
            self.only_in_source or self.only_in_target or self.dtype_changed or self.reordered
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert the schema differences to a dictionary.

        The dictionary contains only lists, strings, and booleans, so it can be written to JSON or
        YAML as it is. That makes it useful for logging schema drift over time or for passing it to
        another tool. It's also the `"schema_diff"` entry in the output of
        [`Comparison.to_dict()`](`pointblank.Comparison.to_dict`) and
        [`Comparison.to_json()`](`pointblank.Comparison.to_json`).

        Returns
        -------
        dict[str, Any]
            A dictionary with the key `"matches"` (the value of
            [`matches`](`pointblank.SchemaDiff.matches`)) followed by one key for each field:
            `"only_in_source"`, `"only_in_target"`, `"dtype_changed"`, `"renamed"`, `"case_only"`,
            and `"reordered"`. The pairs and triples in the tuple-valued fields become lists.

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        Here, a new version of a table has changed the type of `amount` and added a column.

        ```{python}
        import pointblank as pb
        import polars as pl

        payments = pl.DataFrame({"id": [1, 2], "amount": [10.5, 20.0]})
        payments_new = pl.DataFrame(
            {"id": [1, 2], "amount": [10.5, 20.0], "currency": ["EUR", "EUR"]}
        ).with_columns(pl.col("amount").cast(pl.Float32))

        diff = pb.compare(payments, payments_new, keys="id").schema_diff

        diff.to_dict()
        ```

        Each data type change is a `[column, source dtype, target dtype]` list, and the result
        converts directly to JSON:

        ```{python}
        import json

        print(json.dumps(diff.to_dict()))
        ```

        A record like this can be stored each time a pipeline runs, so that the history of schema
        changes can be read back later.
        """
        return {
            "matches": self.matches,
            "only_in_source": list(self.only_in_source),
            "only_in_target": list(self.only_in_target),
            "dtype_changed": [list(x) for x in self.dtype_changed],
            "renamed": [list(x) for x in self.renamed],
            "case_only": [list(x) for x in self.case_only],
            "reordered": self.reordered,
        }


@dataclass(frozen=True)
class _ColumnSpec:
    """How one source column is compared against its target counterpart."""

    source: str
    target: str
    source_dtype: Any
    target_dtype: Any
    atol: Any = None
    rtol: float | None = None
    normalize: tuple[tuple[str, Any], ...] = ()
    # Whether the backend has NaN checks (SQLite has none, and has no NaN values either)
    nan: bool = True
    # Whether a pandas object column of dates is compared by time (see `_with_pandas_date_checks()`)
    object_dates: bool = False


def compare(
    source: Any,
    target: Any,
    keys: str | list[str] | None = None,
    columns: str | list[str] | None = None,
    column_map: dict[str, str] | None = None,
    tolerance: Any = None,
    normalize: dict[str, Any] | None = None,
    null_equal: bool = True,
    schema: Literal["strict", "common"] = "strict",
    dup_keys: Literal["flag", "compare"] = "flag",
    order_by: str | list[str] | None = None,
    partitions: int | None = None,
    source_name: str | None = None,
    target_name: str | None = None,
) -> Comparison:
    """
    Compare two tables row by row and report how they differ.

    A common data question is *how do these two tables differ?* You may have refactored a
    pipeline and want to know whether its output changed, migrated a table from one database to
    another, or received a new extract of a data feed. Spot checks and row counts can tell you
    *that* something changed. The `~~pointblank.compare()` function tells you *which* rows changed,
    how, and in which columns.

    It aligns the rows of a *source* table (the reference, or expected data) with those of a
    *target* table (the data being checked) and classifies every aligned row: rows that match,
    rows whose values changed, rows missing from the target, and extra rows in the target. It also
    reports schema differences (columns added, removed, retyped, or reordered). The result is a
    [`Comparison`](`pointblank.Comparison`) object. It holds the counts, gives samples of the
    differing rows on request, and displays as a tabular report in a notebook.

    Rows are aligned in one of three ways:

    - **by key** (`keys=` gives one or more columns): rows are matched on the key values, so row
      order doesn't matter. This is the most informative mode, and the one to use whenever the
      data has an identifier.
    - **by position** (`keys=None`, the default): the first row of the source is compared with the
      first row of the target, and so on. This suits outputs that are supposed to be identical row
      for row.
    - **as multisets** (`keys="*"`): whole rows are compared regardless of their order, with
      duplicates counted. This is for tables that have no key at all.

    The comparison is backend-agnostic and runs inside the table's own engine: tables can be
    Polars or Pandas DataFrames, Polars LazyFrames, Ibis tables (e.g., DuckDB, PostgreSQL), or
    paths to CSV/Parquet files. File paths are scanned lazily, and only counts and small samples of
    differing rows are ever collected, so tables that don't fit in memory can still be compared.

    The same comparison is available as a validation step with
    [`Validate.tbl_match()`](`pointblank.Validate.tbl_match`), where every aligned row is a test
    unit that thresholds and actions can respond to. On the command line, it's available as
    `pb compare`. To compare totals per group rather than individual rows, use
    [`Validate.tbl_reconcile()`](`pointblank.Validate.tbl_reconcile`).

    Parameters
    ----------
    source
        The reference table. Can be any table type supported by Pointblank, a path to a CSV or
        Parquet file, or a callable that returns a table.
    target
        The table to check against the source. Same input types as `source=`.
    keys
        One or more columns that uniquely identify a row, used to align rows between the tables.
        Key names refer to the source table (use `column_map=` if the target names them
        differently). If `None`, rows are aligned by position, which requires the tables to have
        a defined row order (eager DataFrames, Polars LazyFrames, or any table with `order_by=`).
        Use `"*"` to compare the tables as multisets of whole rows (see the *Test Units and Row
        Statuses* section). `tolerance=` can't be used in that mode.
    columns
        The source columns whose values should be compared. By default, all columns present in
        both tables (other than the keys) are compared. Giving `columns=` also limits the schema
        check to the keys and these columns.
    column_map
        A mapping of source column names to target column names, for columns that were renamed.
    tolerance
        Tolerance for numeric and datetime comparisons. A number is an absolute tolerance applied
        to all numeric columns. A dict with `"atol"` and/or `"rtol"` keys applies to all numeric
        columns, where values are equal if `|source - target| <= atol + rtol * |source|`. A dict
        mapping column names to either of the above sets per-column tolerances. Datetime
        tolerances are given as a `datetime.timedelta` or a string like `"1s"`, `"500ms"`, `"2m"`,
        or `"1d"`, e.g., `tolerance={"updated_at": "1s"}`, and a duration on its own applies to
        all date and time columns.
    normalize
        Per-column transformations applied to both sides before comparing, as a dict mapping a
        column name to a list of operations: `"strip"`, `"lower"`, `"upper"`,
        `"collapse_whitespace"`, or `{"round": n}`. The string operations only apply to string
        (and categorical) columns and `round` only to numeric ones (other columns are left as they
        are). Reported
        values are always the original ones.
    null_equal
        Should a null in the source and a null in the target count as equal? By default, they do.
        NaN values in floating-point columns are treated as null.
    schema
        How schema differences affect the result. With `"strict"` (the default), any schema
        difference (other than renames given in `column_map=`) means the tables don't match, and
        every row counts as failing. With `"common"`, only the shared columns are compared and
        schema differences are reported without failing rows. Without `keys=`, there must be at
        least one shared column for any row to pass.
    dup_keys
        Rows whose key appears more than once in either table can't be aligned unambiguously, so
        they always get the `"dup_key"` status. With `"flag"` (the default), they are only flagged
        and counted. With `"compare"`, the report also compares the duplicated rows pairwise
        (every source row against every target row with the same key) to show which columns
        differ.
    order_by
        Column(s) defining row order for positional alignment on backends without an inherent
        row order (e.g., database tables). Ignored when `keys=` is given.
    partitions
        Compare the tables in this many passes, each covering a disjoint subset of the key values
        (by key hash). This bounds peak memory for tables too large to compare in one pass (each
        pass joins only about `1/partitions` of the rows), at the cost of reading the tables once
        per pass. Requires `keys=`, and Polars, DuckDB, or Ibis tables (including CSV/Parquet
        paths). The results are identical to a single-pass comparison.
    source_name, target_name
        Optional labels for the two tables, used in the report.

    Returns
    -------
    Comparison
        The result of the comparison.

    Test Units and Row Statuses
    ---------------------------
    Every aligned row is one *test unit* and gets exactly one status:

    - `"match"`: the row is in both tables and all compared values are equal (within tolerance)
    - `"changed"`: the row is in both tables but at least one compared value differs
    - `"missing"`: the row is in the source but not in the target
    - `"extra"`: the row is in the target but not in the source
    - `"dup_key"`: the row's key appears more than once in either table. A duplicated key counts
      as many units as the larger of its two occurrence counts.

    Rows with a null in a key column can't be matched: they count as `"missing"` (source) or
    `"extra"` (target).

    In multiset mode (`keys="*"`), a row is either present in the other table or not, so there are
    no `"changed"` or `"dup_key"` rows. Each distinct row matches as many times as it occurs in
    both tables, and any surplus copies count as `"missing"` or `"extra"`.

    Without keys (positional or multiset mode), rows are aligned through their values alone, so the
    comparison needs at least one column in common. If there's none (e.g., two unrelated tables
    compared with `schema="common"`), the rows keep their statuses but none of them pass, the same
    as with a failed strict schema check. With `keys=`, a comparison of the keys alone is still
    meaningful (it checks which keys are present in both tables), so it passes as usual.

    Large Tables
    ------------
    The comparison runs inside the tables' own engine and only counts and small samples of rows
    are collected, so file paths (scanned lazily) and database tables never have to be loaded into
    Python. The engine's join still needs memory for the rows it compares. If that's too much, use
    `partitions=` to compare the tables in several smaller passes. For the lowest memory use with
    very large files, read them as DuckDB relations (e.g., `duckdb.connect().read_csv(path)`) and
    use `partitions=`: in a benchmark with two 10-million-row CSV files (730 MB each), peak memory
    was about 0.8 GB with DuckDB and `partitions=8`, versus about 5.7 GB to read both files with
    Polars and join them. With 100-million-row files (7.4 GB each), DuckDB with `partitions=8`
    peaked at about 2 GB.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Let's compare two versions of a product catalog. In the newer version, one product was
    discontinued, one was added, one had its price lowered, and one went out of stock.

    ```{python}
    import pointblank as pb
    import polars as pl

    catalog_v1 = pl.DataFrame(
        {
            "sku": ["A-101", "A-102", "A-103", "A-104", "A-105"],
            "name": ["Desk lamp", "Office chair", "Monitor arm", "Keyboard", "Mouse pad"],
            "price": [24.99, 149.00, 59.50, 45.00, 9.99],
            "in_stock": [True, True, False, True, True],
        }
    )

    catalog_v2 = pl.DataFrame(
        {
            "sku": ["A-101", "A-102", "A-104", "A-105", "A-106"],
            "name": ["Desk lamp", "Office chair", "Keyboard", "Mouse pad", "USB hub"],
            "price": [24.99, 139.00, 45.00, 9.99, 19.99],
            "in_stock": [True, True, True, False, True],
        }
    )
    ```

    Every product has a unique `sku`, so we'll use it as the key that lines up the rows. Naming
    the two tables makes the report easier to read.

    ```{python}
    comparison = pb.compare(
        catalog_v1, catalog_v2, keys="sku", source_name="catalog_v1", target_name="catalog_v2"
    )

    comparison
    ```

    The report's header gives the verdict and a breakdown of the six aligned rows. Below it are
    the columns with mismatched values, then samples of the changed, missing, and extra rows. For
    changed rows, only the differing values are shown.

    The same information is available programmatically. The status counts add up to the number
    of test units (aligned rows):

    ```{python}
    comparison.status_counts
    ```

    To work with the differing rows, get them by status with
    [`rows()`](`pointblank.Comparison.rows`). Changed rows have a `<column>_source` and a
    `<column>_target` column for each compared column.

    ```{python}
    comparison.rows("changed")
    ```

    `A-102` changed price and `A-105` changed its stock status. If only prices matter, list the
    columns to compare with `columns=`. The stock change is then ignored and `A-105` matches:

    ```{python}
    pb.compare(catalog_v1, catalog_v2, keys="sku", columns="price").status_counts
    ```

    Without `keys=`, rows are compared by position. Since a product was removed from the middle
    of the catalog, most rows no longer line up, and four of the five rows count as changed. This
    is why a key gives a much more useful answer when the data has one.

    ```{python}
    pb.compare(catalog_v1, catalog_v2).status_counts
    ```

    Schema changes are found too. Suppose the next version renames `price` to `unit_price`. With
    the default `schema="strict"`, the comparison fails every row until the schemas agree.
    `column_map=` pairs up the renamed column, after which the values are compared as before:

    ```{python}
    catalog_v3 = catalog_v2.rename({"price": "unit_price"})

    pb.compare(catalog_v1, catalog_v3, keys="sku", column_map={"price": "unit_price"})
    ```

    The rename is listed as a schema difference, but it no longer causes a failure, and the
    result is the same as the comparison of `catalog_v1` with `catalog_v2`. To make a comparison
    like this part of a validation, with thresholds, actions, and a step in the validation report,
    use [`Validate.tbl_match()`](`pointblank.Validate.tbl_match`) with the same arguments.

    See Also
    --------
    Comparison : The object returned by this function.
    SchemaDiff : The schema differences found by a comparison.
    Validate.tbl_match : Use a table comparison as a validation step.
    Validate.tbl_reconcile : Compare aggregates per group instead of rows.
    """
    return _compare(
        source=source,
        target=target,
        keys=keys,
        columns=columns,
        column_map=column_map,
        tolerance=tolerance,
        normalize=normalize,
        null_equal=null_equal,
        schema=schema,
        dup_keys=dup_keys,
        order_by=order_by,
        partitions=partitions,
        source_name=source_name,
        target_name=target_name,
    )


def _compare(
    source: Any,
    target: Any,
    keys: str | list[str] | None = None,
    columns: str | list[str] | None = None,
    column_map: dict[str, str] | None = None,
    tolerance: Any = None,
    normalize: dict[str, Any] | None = None,
    null_equal: bool = True,
    schema: Literal["strict", "common"] = "strict",
    dup_keys: Literal["flag", "compare"] = "flag",
    order_by: str | list[str] | None = None,
    partitions: int | None = None,
    source_name: str | None = None,
    target_name: str | None = None,
    null_keys_match: bool = False,
    positional_collect: bool = False,
) -> Comparison:
    """
    The implementation of `compare()`. `null_keys_match=True` makes rows with null keys match
    each other (used by `Validate.tbl_reconcile()`, where a null key is a group like any other).
    `positional_collect=True` lets positional alignment collect tables that have no inherent row
    order, using the order the backend returns (used by `Validate.tbl_match()`, which always
    worked that way, rather than requiring `order_by=`).
    """
    from pointblank.validate import _process_data

    keys_list = _as_list(keys)
    columns_list = _as_list(columns)
    order_by_list = _as_list(order_by)
    column_map = dict(column_map or {})

    if schema not in ("strict", "common"):
        raise ValueError(f"`schema=` must be 'strict' or 'common', not {schema!r}.")
    if dup_keys not in ("flag", "compare"):
        raise ValueError(f"`dup_keys=` must be 'flag' or 'compare', not {dup_keys!r}.")
    if partitions is not None:
        if isinstance(partitions, bool) or not isinstance(partitions, int) or partitions < 1:
            raise ValueError("`partitions=` must be a positive integer.")
        if not keys_list or keys_list == ["*"]:
            raise ValueError("`partitions=` requires `keys=` (rows are partitioned by key).")

    if source_name is None and isinstance(source, (str, os.PathLike)):
        source_name = str(source)
    if target_name is None and isinstance(target, (str, os.PathLike)):
        target_name = str(target)

    if callable(source) and not hasattr(source, "columns"):
        source = source()
    if callable(target) and not hasattr(target, "columns"):
        target = target()

    source = _process_data(source, lazy=True)
    target = _process_data(target, lazy=True)

    from pointblank._utils import _arrow_string_views_as_strings

    from pointblank._utils import _arrow_binary_views_as_binary

    source = _arrow_binary_views_as_binary(_arrow_string_views_as_strings(source))
    target = _arrow_binary_views_as_binary(_arrow_string_views_as_strings(target))
    source, target = _arrow_decimal256_tables(source, target, column_map)

    src, tgt = _align_backends(nw.from_native(source), nw.from_native(target))

    settings = dict(
        keys=keys_list or [],
        columns=columns_list,
        column_map=column_map,
        tolerance=tolerance,
        normalize=normalize,
        null_equal=null_equal,
        schema=schema,
        dup_keys=dup_keys,
        order_by=order_by_list,
        source_name=source_name or "source",
        target_name=target_name or "target",
        null_keys_match=null_keys_match,
        positional_collect=positional_collect,
    )
    if partitions is not None and partitions > 1:
        return Comparison._build_partitioned(src, tgt, partitions=partitions, **settings)
    return Comparison._build(src=src, tgt=tgt, **settings)


# Aggregations available to `Validate.tbl_reconcile()`, and the key used for whole-table totals
RECONCILE_AGGS = ("sum", "count", "mean", "min", "max")
_TOTAL_KEY = "_all_rows_"


def _reconcile(
    source: Any,
    target: Any,
    keys: str | list[str] | None,
    measures: str | list[str] | None,
    agg: str | dict[str, str],
    tolerance: Any = None,
    column_map: dict[str, str] | None = None,
    partitions: int | None = None,
    source_name: str = "source",
    target_name: str = "target",
) -> Comparison:
    """
    Reconcile two tables on aggregates: aggregate the measures of each table by the key columns
    (or over the whole table, without keys), then compare the aggregates by key. Each key group is
    one test unit. Used by `Validate.tbl_reconcile()`.

    Aggregated columns are named `<measure>_<agg>` (and `n_rows` for a row count, which is what
    `agg="count"` without `measures=` compares). Tolerances are given per measure (or table-wide)
    and apply to that measure's aggregates.
    """
    from pointblank.validate import _process_data

    keys_list = _as_list(keys) or []
    measures_list = _as_list(measures) or []
    column_map = dict(column_map or {})

    # Which aggregations to compute for each measure
    if isinstance(agg, dict):
        unknown = set(agg) - set(measures_list)
        if unknown:
            raise ValueError(f"`agg=` refers to columns not in `measures=`: {sorted(unknown)}.")
        plan = {m: cast(list[str], _as_list(agg.get(m, "sum"))) for m in measures_list}
    else:
        plan = {m: [agg] for m in measures_list}
    for aggs in plan.values():
        for a in aggs:
            if a not in RECONCILE_AGGS:
                raise ValueError(f"`agg=` must be one of {list(RECONCILE_AGGS)}, not {a!r}.")
    count_rows = not measures_list
    if count_rows and not (agg == "count" or agg == ["count"]):
        raise ValueError(
            "`measures=` is required unless `agg='count'` (which then compares row counts)."
        )

    if callable(source) and not hasattr(source, "columns"):
        source = source()
    if callable(target) and not hasattr(target, "columns"):
        target = target()
    src = nw.from_native(_process_data(source, lazy=True))
    tgt = nw.from_native(_process_data(target, lazy=True))
    src, tgt = _align_backends(src, tgt)

    # Give the target's columns the source's names, so both aggregates share a schema
    needed = keys_list + measures_list
    tgt_names = tgt.collect_schema().names()
    for name in needed:
        if name not in src.collect_schema().names():
            raise ValueError(f"Column {name!r} isn't in the comparison table (`tbl_compare=`).")
        if column_map.get(name, name) not in tgt_names:
            raise ValueError(
                f"Column {column_map.get(name, name)!r} isn't in the target table. If it was "
                "renamed, map it with `column_map=`."
            )
    if needed:
        # (a total row count needs no columns, and selecting none of them would drop the rows)
        tgt = tgt.select(*[nw.col(column_map.get(n, n)).alias(n) for n in needed])
        src = src.select(*[nw.col(n) for n in needed])

    src_schema = dict(src.collect_schema().items())
    for m, aggs in plan.items():
        if any(a in ("sum", "mean") for a in aggs) and not _is_numeric(src_schema[m]):
            raise ValueError(f"Column {m!r} isn't numeric, so it can't be summed or averaged.")

    def aggregate(frame: Any) -> Any:
        # PyArrow rounds the mean of decimals to their scale (1.675 is 1.68 for two decimal places),
        # so it's found from their sum, which is exact
        is_arrow = frame.implementation.is_pyarrow() or frame.implementation.is_pandas()
        schema = frame.collect_schema()
        means = [m for m in plan if is_arrow and "mean" in plan[m] and schema[m].is_decimal()]
        exprs = []
        for m, aggs in plan.items():
            for a in aggs:
                agg_name = "sum" if a == "mean" and m in means else a
                exprs.append(getattr(nw.col(m), agg_name)().alias(f"{m}_{a}"))
        exprs += [nw.col(m).count().alias(f"__pb_n_{i}") for i, m in enumerate(means)]
        if count_rows:
            exprs.append(nw.len().alias("n_rows"))
        if keys_list:
            totals = frame.group_by(keys_list).agg(*exprs)
        else:
            totals = frame.select(*exprs).with_columns(nw.lit("all").alias(_TOTAL_KEY))
        if not means:
            return totals
        return totals.with_columns(
            # (as text, a decimal is converted to the nearest float)
            nw.col(f"{m}_mean").cast(nw.String).cast(nw.Float64) / nw.col(f"__pb_n_{i}")
            for i, m in enumerate(means)
        ).drop([f"__pb_n_{i}" for i in range(len(means))])

    # Tolerances are given per measure; apply them to each of the measure's aggregates
    agg_tolerance = tolerance
    if isinstance(tolerance, dict) and not (tolerance and set(tolerance) <= {"atol", "rtol"}):
        agg_tolerance = {}
        for col, tol in tolerance.items():
            if col not in plan:
                raise ValueError(f"Column {col!r} given in `tolerance=` isn't in `measures=`.")
            for a in plan[col]:
                if a != "count":
                    agg_tolerance[f"{col}_{a}"] = tol

    # A null key is a group like any other, so null-key groups are matched with each other
    comparison = _compare(
        aggregate(src).to_native(),
        aggregate(tgt).to_native(),
        keys=keys_list or [_TOTAL_KEY],
        tolerance=agg_tolerance,
        schema="common",
        partitions=partitions if keys_list else None,
        source_name=source_name,
        target_name=target_name,
        null_keys_match=True,
    )
    comparison.unit = "groups"  # each test unit is a key group, not a row
    comparison.aggregation = {
        "aggs": sorted({a for aggs in plan.values() for a in aggs}) or ["count"],
        "keys": list(keys_list),
    }
    return comparison


class Comparison:
    """
    The result of comparing a source table with a target table.

    `Comparison` objects are created by [`compare()`](`pointblank.compare`); they can't be created
    directly. A comparison does its counting when it's created, inside the tables' own engine, and
    only fetches rows when you ask for them. This keeps it cheap to create and to pass around,
    even for very large tables.

    What you do with a `Comparison` depends on the question being asked:

    - **Do the tables match?** A `Comparison` is truthy only when the tables match (see
      [`identical`](`pointblank.Comparison.identical`)), so `if pb.compare(a, b):` and
      `assert pb.compare(a, b)` read naturally. [`n_failed`](`pointblank.Comparison.n_failed`)
      says by how many rows they don't.
    - **How do they differ?** [`status_counts`](`pointblank.Comparison.status_counts`) breaks the
      rows down by status, [`schema_diff`](`pointblank.SchemaDiff`) lists the column differences,
      and [`column_summary()`](`pointblank.Comparison.column_summary`) shows which columns have
      mismatched values. Use [`numeric_summary()`](`pointblank.Comparison.numeric_summary`)
      to measure the size and direction of numeric changes in aligned rows.
    - **Which rows differ?** [`rows()`](`pointblank.Comparison.rows`) returns a sample of the rows
      with a given status, as a table of the same type as the inputs.
    - **How can I show or store the result?** In a notebook, a `Comparison` displays as its
      [tabular report](`pointblank.Comparison.get_tabular_report`). For logs, files, and other
      programs, there's [`to_dict()`](`pointblank.Comparison.to_dict`) and
      [`to_json()`](`pointblank.Comparison.to_json`).

    Attributes
    ----------
    source_name, target_name
        Labels for the two tables.
    keys
        The key columns used to align rows (empty for positional alignment).
    mode
        `"keyed"`, `"positional"`, or `"multiset"` (for `keys="*"`).
    compared_columns
        The source columns whose values were compared.
    column_map
        The mapping of source to target column names given in `column_map=`.
    schema_mode
        How schema differences affect the result: `"strict"` or `"common"`.
    schema_diff
        A [`SchemaDiff`](`pointblank.SchemaDiff`) describing schema differences.
    n_source_rows, n_target_rows
        Row counts of the two tables.
    n_match, n_changed, n_missing, n_extra, n_dup_key
        Number of test units (aligned rows) with each status.
    n_dup_key_values
        Number of distinct key values that are duplicated in either table.
    column_mismatches
        A dict mapping each compared source column to the number of matched rows where its values
        differ.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Let's compare the output of a reporting job with the output of a new version of the job. The
    new version should produce exactly the same daily totals.

    ```{python}
    import pointblank as pb
    import polars as pl

    old_totals = pl.DataFrame(
        {
            "day": ["2025-06-01", "2025-06-02", "2025-06-03", "2025-06-04"],
            "orders": [118, 131, 97, 142],
            "revenue": [5902.10, 6611.45, 4875.00, 7120.80],
        }
    )

    new_totals = pl.DataFrame(
        {
            "day": ["2025-06-01", "2025-06-02", "2025-06-03", "2025-06-04"],
            "orders": [118, 131, 97, 142],
            "revenue": [5902.10, 6611.45, 4857.00, 7120.80],
        }
    )

    comparison = pb.compare(old_totals, new_totals, keys="day")

    print(repr(comparison))
    ```

    The printed form is a one-line summary: one day changed and the schemas agree, so the tables
    aren't identical. In a test or a deployment script, the comparison can be used as a condition
    directly. Here, when the tables differ, we look at the rows that changed:

    ```{python}
    if comparison:
        print("The new job reproduces the old totals.")
    else:
        print(f"{comparison.n_failed} of {comparison.n} days differ:")
        print(comparison.rows("changed"))
    ```

    The revenue for June 3 has two digits swapped. To see where the mismatches are concentrated,
    which matters more when there are many columns, use `column_summary()`:

    ```{python}
    comparison.column_summary()
    ```

    Only `revenue` has a mismatch, in one of the four matched rows. From here, the full report is
    available with [`get_tabular_report()`](`pointblank.Comparison.get_tabular_report`), and the
    result can be saved with `~~pointblank.Comparison.to_json()` to keep a record of the check.

    See Also
    --------
    pointblank.compare : Create a `Comparison` from two tables.
    SchemaDiff : The schema differences held in `schema_diff`.
    Validate.tbl_match : Run the same comparison as a validation step.
    """

    # What a test unit is, for reporting: aligned rows, or key groups (`tbl_reconcile()`)
    unit = "rows"
    # For `tbl_reconcile()`: the aggregations and grouping keys (else `None`)
    aggregation: dict[str, list[str]] | None = None

    # Instance attributes set by `_build()`, `_build_partitioned()`, `_build_multiset()` and the
    # count and join helpers. Declared here so that every attribute a `Comparison` can have is
    # visible to the type checker; these are annotations only, not class attributes.
    source_name: str
    target_name: str
    keys: list[str]
    mode: str
    schema_mode: str
    dup_keys_mode: str
    null_equal: bool
    column_map: dict[str, str]
    schema_diff: SchemaDiff
    compared_columns: list[str]
    _specs: list[_ColumnSpec]
    _src_columns: list[str]
    _tgt_columns: list[str]
    _order_by: list[str] | None
    _tgt_input: Any
    _key_casts: dict[str, Any]
    _parts: list[Comparison] | None
    partitions: int
    _null_keys_match: bool
    _sample_cache: dict[tuple[str, int], Any]
    _display_tgt_keys: list[str]
    _join_keys: list[str]
    _tgt_keys: list[str]
    _src: Any
    _tgt: Any
    _src_main: Any
    _tgt_main: Any
    _joined: Any
    _dup_frame: Any
    _n_null_src: int
    _n_null_tgt: int
    n_match: int
    n_changed: int
    n_missing: int
    n_extra: int
    n_dup_key: int
    n_dup_key_values: int
    n_source_rows: int
    n_target_rows: int
    column_mismatches: dict[str, int]

    def __init__(self) -> None:  # pragma: no cover
        raise TypeError("Create a `Comparison` with `pb.compare()`.")

    # ------------------------------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------------------------------

    @classmethod
    def _build(
        cls,
        src: Any,
        tgt: Any,
        keys: list[str],
        columns: list[str] | None,
        column_map: dict[str, str],
        tolerance: Any,
        normalize: dict[str, Any] | None,
        null_equal: bool,
        schema: str,
        dup_keys: str,
        order_by: list[str] | None,
        source_name: str,
        target_name: str,
        null_keys_match: bool = False,
        positional_collect: bool = False,
    ) -> Comparison:
        self = object.__new__(cls)
        self.source_name = source_name
        self.target_name = target_name
        multiset = keys == ["*"]
        if multiset:
            keys = []
        self.keys = list(keys)
        self.mode = "multiset" if multiset else ("keyed" if keys else "positional")
        self._order_by = order_by
        self._tgt_input = tgt
        self._key_casts = {}
        self._parts = None
        self.partitions = 1
        self._null_keys_match = bool(null_keys_match) and bool(keys) and keys != ["*"]
        self.schema_mode = schema
        self.dup_keys_mode = dup_keys
        self.null_equal = null_equal
        self._sample_cache = {}

        src_schema = dict(src.collect_schema().items())
        tgt_schema = dict(tgt.collect_schema().items())
        self._src_columns = list(src_schema)
        self._tgt_columns = list(tgt_schema)

        # Validate the column map, keys, and columns subset
        for s_col, t_col in column_map.items():
            if s_col not in src_schema:
                raise ValueError(f"`column_map=` refers to {s_col!r}, which isn't in the source.")
            if t_col not in tgt_schema:
                raise ValueError(f"`column_map=` maps to {t_col!r}, which isn't in the target.")
        self.column_map = column_map

        def tgt_name(col: str) -> str:
            return column_map.get(col, col)

        for key in keys:
            if key not in src_schema:
                raise ValueError(f"Key column {key!r} isn't in the source table.")
            if tgt_name(key) not in tgt_schema:
                raise ValueError(
                    f"Key column {tgt_name(key)!r} isn't in the target table. If it was renamed, "
                    "map it with `column_map=`."
                )

        if columns is not None:
            for col in columns:
                if col not in src_schema:
                    raise ValueError(f"Column {col!r} given in `columns=` isn't in the source.")

        self.schema_diff = _schema_diff(
            src_schema=src_schema,
            tgt_schema=tgt_schema,
            column_map=column_map,
            scope=None if columns is None else list(keys) + list(columns),
        )

        # Determine the compared columns (source name -> target name)
        candidate = columns if columns is not None else [c for c in src_schema if c not in keys]
        if self.mode != "multiset":
            src, tgt = _with_arrow_decimals(
                src,
                tgt,
                {c: tgt_name(c) for c in candidate if c not in keys and tgt_name(c) in tgt_schema},
            )
            src_schema = dict(src.collect_schema().items())
            tgt_schema = dict(tgt.collect_schema().items())
        tol_by_col = _parse_tolerance(tolerance)
        norm_by_col = _parse_normalize(normalize)
        for col in [c for c in tol_by_col if c != "*"] + list(norm_by_col):
            if col not in src_schema:
                raise ValueError(
                    f"Column {col!r} given in `tolerance=`/`normalize=` isn't in the source."
                )

        @functools.cache
        def date_kind(name: str, in_target: bool = False) -> str:
            return _date_kind(tgt if in_target else src, name)

        def has_object_dates(col: str) -> bool:
            # Can the pair be compared by time, with a pandas `object` column of dates in it?
            if tgt_name(col) not in tgt_schema:
                return False
            kinds = {date_kind(col), date_kind(tgt_name(col), in_target=True)}
            return "object dates" in kinds and "other" not in kinds

        for col, (atol, _) in tol_by_col.items():
            if col != "*":
                dtype = src_schema[col]
                if isinstance(atol, datetime.timedelta) and (
                    date_kind(col) == "object dates" or has_object_dates(col)
                ):
                    dtype = nw.Date()
                _check_column_tolerance(col, atol, dtype, is_key=col in keys)

        # (SQLite can't check for NaN, and has no NaN values to check for)
        nan = _has_nan_checks(src) and _has_nan_checks(tgt)

        specs: list[_ColumnSpec] = []
        for col in candidate:
            if col in keys or tgt_name(col) not in tgt_schema:
                continue
            s_dtype, t_dtype = src_schema[col], tgt_schema[tgt_name(col)]
            atol, rtol = tol_by_col.get(col, tol_by_col.get("*", (None, None)))
            object_dates = isinstance(atol, datetime.timedelta) and has_object_dates(col)
            if col not in tol_by_col:
                # A table-wide tolerance applies to the columns it fits: a number to numeric
                # columns, and a duration to date and time columns
                if isinstance(atol, datetime.timedelta):
                    fits = object_dates or (_is_temporal(s_dtype) and _is_temporal(t_dtype))
                else:
                    fits = _is_numeric(s_dtype)
                if not fits:
                    atol, rtol = None, None
            specs.append(
                _ColumnSpec(
                    source=col,
                    target=tgt_name(col),
                    source_dtype=s_dtype,
                    target_dtype=t_dtype,
                    atol=atol,
                    rtol=rtol,
                    normalize=tuple(norm_by_col.get(col, ())),
                    nan=nan,
                    object_dates=object_dates,
                )
            )
        self._specs = specs
        self.compared_columns = [spec.source for spec in specs]

        if self.mode == "multiset":
            if tolerance is not None:
                raise ValueError(
                    "`tolerance=` can't be used with `keys='*'` (multiset comparison matches "
                    "whole rows exactly)."
                )
            self._build_multiset(src, tgt)
            return self

        # Positional alignment: add a row index on both sides and use it as the key
        if self.mode == "positional":
            src = _with_row_index(src, order_by, "source", collect_unordered=positional_collect)
            tgt = _with_row_index(tgt, order_by, "target", collect_unordered=positional_collect)
            join_keys = [_ROW_IDX]
            tgt_keys = [_ROW_IDX]
        else:
            join_keys = list(keys)
            tgt_keys = [tgt_name(k) for k in keys]
            src, tgt, self._key_casts = _harmonize_key_dtypes(
                src, tgt, join_keys, tgt_keys, src_schema, tgt_schema
            )
        src, tgt = _with_nullable_integers(src), _with_nullable_integers(tgt)
        src, tgt = _with_plain_nested_values(src), _with_plain_nested_values(tgt)
        self._display_tgt_keys = list(tgt_keys)

        if self._null_keys_match:
            # Join on helper columns so that null keys match each other: an "is null" flag plus
            # the key with nulls replaced by a same-typed placeholder (the flag keeps placeholders
            # from colliding with real values). The key columns themselves keep their values.
            helpers = []
            for i, (k, tk) in enumerate(zip(join_keys, tgt_keys)):
                dtype = self._key_casts.get(tk, src_schema[k])
                filled, is_null = f"__pb_kf_{i}", f"__pb_kn_{i}"
                src = src.with_columns(
                    _null_filled(nw.col(k), dtype).alias(filled), nw.col(k).is_null().alias(is_null)
                )
                tgt = tgt.with_columns(
                    _null_filled(nw.col(tk), dtype).alias(filled),
                    nw.col(tk).is_null().alias(is_null),
                )
                helpers += [filled, is_null]
            join_keys = tgt_keys = helpers

        self._join_keys = join_keys
        self._tgt_keys = tgt_keys
        self._src = src
        self._tgt = tgt

        # Rows with null keys can't be matched; keep them out of the join
        n_null_src = n_null_tgt = 0
        if self.mode == "keyed" and not self._null_keys_match:
            src_null = _any_null(join_keys)
            tgt_null = _any_null(tgt_keys)
            n_null_src, n_null_tgt = _count(src.filter(src_null)), _count(tgt.filter(tgt_null))
            if n_null_src:
                src = src.filter(~src_null)
            if n_null_tgt:
                tgt = tgt.filter(~tgt_null)
        self._n_null_src = n_null_src
        self._n_null_tgt = n_null_tgt

        # Duplicated keys can't be aligned; count them and keep them out of the join
        self._dup_frame = None
        n_dup_keys = n_dup_units = n_dup_src_rows = n_dup_tgt_rows = 0
        if self.mode == "keyed":
            dup = _dup_key_frame(src, tgt, join_keys, tgt_keys)
            stats = _collect_row(
                dup.select(
                    nw.len().alias("n_keys"),
                    nw.max_horizontal(nw.col(_N_SOURCE), nw.col(_N_TARGET)).sum().alias("units"),
                    nw.col(_N_SOURCE).sum().alias("n_s"),
                    nw.col(_N_TARGET).sum().alias("n_t"),
                )
            )
            n_dup_keys = int(stats["n_keys"] or 0)
            if n_dup_keys:
                n_dup_units = int(stats["units"] or 0)
                n_dup_src_rows = int(stats["n_s"] or 0)
                n_dup_tgt_rows = int(stats["n_t"] or 0)
                dup_keys_only = dup.select(join_keys)
                src = src.join(dup_keys_only, on=join_keys, how="anti")
                tgt = tgt.join(
                    dup_keys_only.rename(dict(zip(join_keys, tgt_keys))), on=tgt_keys, how="anti"
                )
                self._dup_frame = dup
        self._src_main = src
        self._tgt_main = tgt
        self.n_dup_key_values = n_dup_keys

        # The main full outer join and per-row status
        joined = _join_frames(src, tgt, join_keys, tgt_keys)
        if isinstance(joined, nw.DataFrame) and len(joined) == 0:
            # Nothing to classify (literal broadcasting also fails on empty Pandas frames), so add
            # empty flag/status columns without literals
            joined = joined.with_columns(
                *[
                    nw.col(_IN_SOURCE).cast(nw.Boolean).alias(_flag_name(i))
                    for i in range(len(specs))
                ],
                nw.col(_IN_SOURCE).cast(nw.String).alias(_STATUS),
            )
            self._joined = joined
            self._set_counts(
                {}, specs, n_null_src, n_null_tgt, n_dup_units, n_dup_src_rows, n_dup_tgt_rows
            )
            return self
        joined, time_checks = _with_time_checks(joined, specs)
        flag_exprs = {
            _flag_name(i): _differs_expr(
                spec,
                null_equal,
                implementation=joined.implementation,
                time_check=time_checks.get(i),
            )
            for i, spec in enumerate(specs)
        }
        joined = joined.with_columns(**flag_exprs) if flag_exprs else joined
        flag_names = list(flag_exprs)
        any_differs = (
            nw.any_horizontal(*[nw.col(f) for f in flag_names], ignore_nulls=True)
            if flag_names
            else nw.lit(False)
        )
        status = (
            nw.when(nw.col(_IN_SOURCE).is_null())
            .then(nw.lit("extra"))
            .otherwise(
                nw.when(nw.col(_IN_TARGET).is_null())
                .then(nw.lit("missing"))
                .otherwise(nw.when(any_differs).then(nw.lit("changed")).otherwise(nw.lit("match")))
            )
        )
        joined = joined.with_columns(status.alias(_STATUS))
        self._joined = joined

        # One aggregation pass for all counts
        both = ~nw.col(_IN_SOURCE).is_null() & ~nw.col(_IN_TARGET).is_null()
        aggs = [
            (nw.col(_STATUS) == nw.lit(st)).cast(nw.Int64).sum().alias(st)
            for st in ("match", "changed", "missing", "extra")
        ]
        aggs += [(nw.col(f) & both).cast(nw.Int64).sum().alias(f) for f in flag_names]
        counts = _collect_row(joined.select(*aggs))
        self._set_counts(
            counts, specs, n_null_src, n_null_tgt, n_dup_units, n_dup_src_rows, n_dup_tgt_rows
        )
        return self

    def _set_counts(
        self,
        counts: dict[str, Any],
        specs: list[_ColumnSpec],
        n_null_src: int,
        n_null_tgt: int,
        n_dup_units: int,
        n_dup_src_rows: int,
        n_dup_tgt_rows: int,
    ) -> None:
        """Set the status counts and row counts from the joined frame's aggregation."""

        def get(name: str) -> int:
            return int(counts.get(name) or 0)

        self.n_match = get("match")
        self.n_changed = get("changed")
        self.n_missing = get("missing") + n_null_src
        self.n_extra = get("extra") + n_null_tgt
        self.n_dup_key = n_dup_units
        self.column_mismatches = {spec.source: get(_flag_name(i)) for i, spec in enumerate(specs)}

        n_src_joined = self.n_match + self.n_changed + get("missing")
        n_tgt_joined = self.n_match + self.n_changed + get("extra")
        self.n_source_rows = n_src_joined + n_null_src + n_dup_src_rows
        self.n_target_rows = n_tgt_joined + n_null_tgt + n_dup_tgt_rows

    # ------------------------------------------------------------------------------------------
    # Summary properties
    # ------------------------------------------------------------------------------------------

    @property
    def n(self) -> int:
        """The number of test units (aligned rows).

        A comparison aligns the rows of the two tables and gives each aligned row one status (see
        the *Test Units and Row Statuses* section of [`compare()`](`pointblank.compare`)). `n` is
        the total, so it's always the sum of the values in
        [`status_counts`](`pointblank.Comparison.status_counts`) and of
        [`n_passed`](`pointblank.Comparison.n_passed`) and
        [`n_failed`](`pointblank.Comparison.n_failed`). It's the denominator to use for any
        fraction of rows that pass or fail.

        `n` isn't the row count of either table. A row that's in both tables counts once, rows in
        only one table count once each, and a duplicated key counts as many units as the larger of
        its two occurrence counts. The row counts of the two tables are available as
        `n_source_rows` and `n_target_rows`.

        Returns
        -------
        int
            The number of test units.

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        These two tables of weather station readings have four rows each, but only three stations
        in common.

        ```{python}
        import pointblank as pb
        import polars as pl

        readings_v1 = pl.DataFrame(
            {"station": ["S1", "S2", "S3", "S4"], "temp": [12.1, 14.0, 9.8, 11.2]}
        )
        readings_v2 = pl.DataFrame(
            {"station": ["S1", "S2", "S3", "S5"], "temp": [12.1, 14.3, 9.8, 8.0]}
        )

        comparison = pb.compare(readings_v1, readings_v2, keys="station")

        comparison.n, comparison.n_source_rows, comparison.n_target_rows
        ```

        There are five test units: the three shared stations, `S4` (only in the source), and `S5`
        (only in the target). Dividing by `n` gives the fraction of rows that failed:

        ```{python}
        comparison.n_failed / comparison.n
        ```

        Three of the five units failed: `S2` changed, `S4` is missing, and `S5` is extra.
        """
        return self.n_match + self.n_changed + self.n_missing + self.n_extra + self.n_dup_key

    @property
    def schema_ok(self) -> bool:
        """Whether the schema check passed.

        A comparison checks the two tables' schemas before it compares their values. How a schema
        difference is treated depends on `schema=` in [`compare()`](`pointblank.compare`). With
        `schema="strict"` (the default), `schema_ok` is the same as
        [`SchemaDiff.matches`](`pointblank.SchemaDiff.matches`), and a `False` value means that
        every test unit fails, so [`n_passed`](`pointblank.Comparison.n_passed`) is `0`. With
        `schema="common"`, schema differences are only reported, so `schema_ok` is always `True`.

        This makes `schema_ok` the property to check when a comparison fails and it's not clear
        whether the values or the columns are to blame. The details of the difference are in
        `schema_diff`.

        Returns
        -------
        bool
            `True` if the schemas match, or if `schema="common"` was used.

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        Here, the target table has the same rows as the source, plus a new `humidity` column.

        ```{python}
        import pointblank as pb
        import polars as pl

        readings = pl.DataFrame({"station": ["S1", "S2", "S3"], "temp": [12.1, 14.0, 9.8]})
        readings_new = readings.with_columns(humidity=pl.Series([0.61, 0.58, 0.72]))

        comparison = pb.compare(readings, readings_new, keys="station")

        comparison.schema_ok, comparison.status_counts, comparison.n_passed
        ```

        Every row has a status of `"match"`, but none of them pass, because the schema check
        failed. The cause is in the schema differences:

        ```{python}
        comparison.schema_diff.only_in_target
        ```

        If the new column is expected, `schema="common"` compares the shared columns and lets the
        rows pass:

        ```{python}
        relaxed = pb.compare(readings, readings_new, keys="station", schema="common")

        relaxed.schema_ok, relaxed.n_passed
        ```

        The new column is still listed in `relaxed.schema_diff`, so the change remains visible in
        the report even though it no longer fails the comparison.
        """
        return self.schema_mode == "common" or self.schema_diff.matches

    @property
    def _nothing_compared(self) -> bool:
        # Without keys, rows are aligned only through their values, so with no column to compare
        # every row would "match" any other row. Keyed rows still check that the keys are present.
        return self.mode != "keyed" and not self.compared_columns

    @property
    def n_passed(self) -> int:
        """The number of test units that passed.

        A test unit passes if its status is `"match"`, which means the row is in both tables with
        the same values in every compared column (within any tolerance set in
        [`compare()`](`pointblank.compare`)). If the schema check failed (see
        [`schema_ok`](`pointblank.Comparison.schema_ok`)), no test unit passes and `n_passed` is
        `0`, whatever the row statuses are. The same holds for a positional or multiset comparison
        that has no columns to compare (when the tables have no columns in common): rows aligned
        without keys can't be checked against anything, so none of them pass.

        `n_passed` and [`n_failed`](`pointblank.Comparison.n_failed`) are the counts that
        [`Validate.tbl_match()`](`pointblank.Validate.tbl_match`) uses for its test units, so they
        work with the same thresholds and fractions as any other validation step.

        Returns
        -------
        int
            The number of passing test units.

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        Two of these four stations have the same reading in both tables.

        ```{python}
        import pointblank as pb
        import polars as pl

        readings_v1 = pl.DataFrame(
            {"station": ["S1", "S2", "S3", "S4"], "temp": [12.1, 14.0, 9.8, 11.2]}
        )
        readings_v2 = pl.DataFrame(
            {"station": ["S1", "S2", "S3", "S4"], "temp": [12.1, 14.3, 9.8, 11.5]}
        )

        comparison = pb.compare(readings_v1, readings_v2, keys="station")

        comparison.n_passed, comparison.n_passed / comparison.n
        ```

        Half of the test units passed. The two changed rows are available with
        [`rows("changed")`](`pointblank.Comparison.rows`).
        """
        return self.n_match if self.schema_ok and not self._nothing_compared else 0

    @property
    def n_failed(self) -> int:
        """The number of test units that failed.

        A test unit fails if its status is `"changed"`, `"missing"`, `"extra"`, or `"dup_key"`. If
        the schema check failed (see [`schema_ok`](`pointblank.Comparison.schema_ok`)), or if a
        positional or multiset comparison has no columns to compare, every test unit fails, so
        `n_failed` equals [`n`](`pointblank.Comparison.n`). It's always `n - n_passed`.

        A count of zero failures, along with a passing schema check, is what makes a comparison
        [`identical`](`pointblank.Comparison.identical`). To see how the failures break down by
        status, use [`status_counts`](`pointblank.Comparison.status_counts`).

        Returns
        -------
        int
            The number of failing test units.

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        One station's reading changed, one station was dropped, and one was added.

        ```{python}
        import pointblank as pb
        import polars as pl

        readings_v1 = pl.DataFrame(
            {"station": ["S1", "S2", "S3", "S4"], "temp": [12.1, 14.0, 9.8, 11.2]}
        )
        readings_v2 = pl.DataFrame(
            {"station": ["S1", "S2", "S3", "S5"], "temp": [12.1, 14.3, 9.8, 8.0]}
        )

        comparison = pb.compare(readings_v1, readings_v2, keys="station")

        comparison.n_failed
        ```

        A count is useful for a quick check, for instance to stop a script when too many rows
        differ:

        ```{python}
        if comparison.n_failed > 0.25 * comparison.n:
            print(f"{comparison.n_failed} of {comparison.n} rows differ")
        ```

        To act on failures with thresholds and actions instead, compare the tables in a validation
        with [`Validate.tbl_match()`](`pointblank.Validate.tbl_match`).
        """
        return self.n - self.n_passed

    @property
    def identical(self) -> bool:
        """Whether the tables match under the comparison settings.

        A comparison is identical if the schema check passed (see
        [`schema_ok`](`pointblank.Comparison.schema_ok`)) and no test unit failed. This is the
        single answer to "are these tables the same?", and it's also the truth value of the
        comparison, so `if comparison:` is the same as `if comparison.identical:`.

        "Identical" is relative to the settings given to [`compare()`](`pointblank.compare`).
        Columns left out with `columns=` aren't checked, values within `tolerance=` count as equal,
        values are compared after any `normalize=` operations, and with `schema="common"`, the
        tables can have different columns. They need at least one column in common, though: a
        positional or multiset comparison with no columns to compare is never identical, even
        when both tables are empty.

        Returns
        -------
        bool
            `True` if the tables match.

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        Here, a reporting table stores the readings rounded to one decimal place.

        ```{python}
        import pointblank as pb
        import polars as pl

        raw = pl.DataFrame({"station": ["S1", "S2", "S3"], "temp": [12.14, 14.02, 9.81]})
        rounded = pl.DataFrame({"station": ["S1", "S2", "S3"], "temp": [12.1, 14.0, 9.8]})

        pb.compare(raw, rounded, keys="station").identical
        ```

        An exact comparison finds every row changed. Allowing for the rounding with `tolerance=`
        makes the tables match:

        ```{python}
        comparison = pb.compare(raw, rounded, keys="station", tolerance={"temp": 0.05})

        comparison.identical
        ```

        Since a comparison has the same truth value, it can be used directly in a condition:

        ```{python}
        if comparison:
            print("The rounded table matches the raw readings.")
        ```

        A result of `True` here means "the same within 0.05 degrees", not "exactly the same". The
        settings belong with the result, and the comparison report lists them in its header.
        """
        return self.schema_ok and not self._nothing_compared and self.n_failed == 0

    @property
    def status_counts(self) -> dict[str, int]:
        """The number of test units with each row status.

        Where [`n_passed`](`pointblank.Comparison.n_passed`) and
        [`n_failed`](`pointblank.Comparison.n_failed`) say how many rows differ,
        `status_counts` says how they differ. The statuses are described in the
        *Test Units and Row Statuses* section of [`compare()`](`pointblank.compare`). The counts
        are computed when the comparison is made, so reading them doesn't touch the tables again.

        The counts are the row statuses alone and aren't affected by the schema check. If the
        schema check fails (or there are no columns to compare), there can be `"match"` rows even
        though no test units pass.

        Returns
        -------
        dict[str, int]
            A dictionary with the keys `"match"`, `"changed"`, `"missing"`, `"extra"`, and
            `"dup_key"` (in that order). The values add up to [`n`](`pointblank.Comparison.n`).

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        In this example, station `S3` appears twice in the source table.

        ```{python}
        import pointblank as pb
        import polars as pl

        readings_v1 = pl.DataFrame(
            {"station": ["S1", "S2", "S3", "S3", "S4"], "temp": [12.1, 14.0, 9.8, 9.9, 11.2]}
        )
        readings_v2 = pl.DataFrame(
            {"station": ["S1", "S2", "S3", "S5"], "temp": [12.1, 14.3, 9.8, 8.0]}
        )

        comparison = pb.compare(readings_v1, readings_v2, keys="station")

        comparison.status_counts
        ```

        Each status has a different cause. `S2` changed, `S4` is missing from the target, and `S5`
        is extra. The duplicated `S3` key counts as two `"dup_key"` units, since it occurs twice in
        the source. Those rows can't be paired up, so they're not compared. To see the rows behind
        any of these counts, pass the status to [`rows()`](`pointblank.Comparison.rows`), as in
        `comparison.rows("dup_key")`.
        """
        return {
            "match": self.n_match,
            "changed": self.n_changed,
            "missing": self.n_missing,
            "extra": self.n_extra,
            "dup_key": self.n_dup_key,
        }

    def __bool__(self) -> bool:
        return self.identical

    def __repr__(self) -> str:
        counts = ", ".join(f"{k}={v:,}" for k, v in self.status_counts.items())
        schema = "ok" if self.schema_diff.matches else "differs"
        return (
            f"Comparison({self.source_name!r} vs {self.target_name!r}: {counts}; "
            f"schema {schema}; identical={self.identical})"
        )

    def _repr_html_(self) -> str:
        return self.get_tabular_report().as_raw_html()

    # ------------------------------------------------------------------------------------------
    # Row samples
    # ------------------------------------------------------------------------------------------

    def rows(
        self, status: Literal["changed", "missing", "extra", "dup_key", "match"], limit: int = 100
    ) -> Any:
        """
        Get a sample of rows with a given status.

        The counts in [`status_counts`](`pointblank.Comparison.status_counts`) say how many rows
        differ, and `rows()` shows which ones. It's the step that turns "12 rows changed" into
        something that can be investigated: the keys to look up, the values on each side, and the
        rows that were dropped or added.

        A comparison collects counts when it's made, but it doesn't collect rows until they're
        asked for. `rows()` then fetches up to `limit=` rows with the requested status from the
        tables' own engine, so it's safe to use with very large tables and with database tables.
        The result is cached, so asking for the same status and limit again returns the same table
        without querying the tables a second time.

        Parameters
        ----------
        status
            The row status to retrieve:

            - `"changed"`: the keys, then a `<column>_source` and a `<column>_target` column for
              each compared column (including columns whose values are equal in that row)
            - `"missing"`: source rows not in the target (source column names)
            - `"extra"`: target rows not in the source (target column names)
            - `"dup_key"`: duplicated key values with their occurrence counts in each table
              (`n_source`, `n_target`), one row per key
            - `"match"`: the keys of matching rows
        limit
            The maximum number of rows to return.

        Returns
        -------
        Any
            A table of the same type as the (collected) input tables. In positional mode, rows
            are identified by a 1-based `_row_num_` column, and a `"changed"` sample has the
            `_source` and `_target` columns for every column. In multiset mode (`keys="*"`),
            `"missing"` and `"extra"` return distinct rows, with the compared values as strings,
            plus `n_source` and `n_target` columns giving how often each row occurs in each table.

        Raises
        ------
        ValueError
            If `status=` isn't one of the five row statuses.

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        Let's compare two versions of an employee table, where one salary changed, one employee
        left, and one joined.

        ```{python}
        import pointblank as pb
        import polars as pl

        staff_jan = pl.DataFrame(
            {
                "emp_id": [101, 102, 103, 104],
                "dept": ["Sales", "Sales", "Ops", "Ops"],
                "salary": [52000, 61000, 58000, 47000],
            }
        )
        staff_feb = pl.DataFrame(
            {
                "emp_id": [101, 102, 103, 105],
                "dept": ["Sales", "Sales", "Ops", "Ops"],
                "salary": [52000, 63500, 58000, 49000],
            }
        )

        comparison = pb.compare(staff_jan, staff_feb, keys="emp_id")

        comparison.rows("changed")
        ```

        Each changed row has both versions of every compared column side by side. Here, `dept`
        is the same on both sides and `salary` is the column that changed. The departed employee
        is a `"missing"` row, and it's shown as it was in the source table:

        ```{python}
        comparison.rows("missing")
        ```

        The new employee is an `"extra"` row, shown as it is in the target table:

        ```{python}
        comparison.rows("extra")
        ```

        In multiset mode, rows have no identity apart from their values. So `"missing"` and
        `"extra"` rows are listed once each, with the number of times they occur in each table.
        Here, the target table has one fewer copy of a row than the source:

        ```{python}
        scans_source = pl.DataFrame({"badge": [7, 7, 9], "door": ["A", "A", "B"]})
        scans_target = pl.DataFrame({"badge": [7, 9], "door": ["A", "B"]})

        pb.compare(scans_source, scans_target, keys="*").rows("missing")
        ```

        The row with badge 7 at door A occurs twice in the source and once in the target, so one
        copy is missing. For a summary of all the samples in one place, see
        [`get_tabular_report()`](`pointblank.Comparison.get_tabular_report`), which shows up to 10
        rows for each status by default.
        """
        if status not in ROW_STATUSES:
            raise ValueError(f"`status=` must be one of {ROW_STATUSES}, not {status!r}.")
        cache_key = (status, limit)
        if cache_key not in self._sample_cache:
            self._sample_cache[cache_key] = _to_native_eager(self._fetch(status, limit))
        return self._sample_cache[cache_key]

    def _key_out_names(self) -> list[str]:
        if self.mode == "multiset":
            return []
        return [_ROW_NUM_COL] if self.mode == "positional" else list(self.keys)

    def _key_out_exprs(self, from_target: bool = False) -> list[Any]:
        """Expressions producing the user-facing key column(s) from the joined frame."""
        if self.mode == "positional":
            col = _ROW_IDX + _TGT_SUFFIX if from_target else _ROW_IDX
            return [(nw.col(col) + 1).alias(_ROW_NUM_COL)]
        out = []
        for k, tk in zip(self.keys, self._display_tgt_keys):
            if from_target:
                out.append(nw.col(tk + _TGT_SUFFIX).alias(k))
            elif self._null_keys_match:
                # (joined on helper columns, so the key's value comes from either side)
                out.append(nw.coalesce(nw.col(k), nw.col(tk + _TGT_SUFFIX)).alias(k))
            else:
                out.append(nw.col(k))
        return out

    def _fetch(self, status: str, limit: int) -> Any:
        """Fetch a sample of rows with a status as an eager narwhals DataFrame."""
        if self._parts is not None:
            return self._collect_from_parts(status, limit, lambda part, n: part._fetch(status, n))
        if self.mode == "multiset":
            return self._fetch_multiset(status, limit)
        joined = self._joined
        filtered = joined.filter(nw.col(_STATUS) == nw.lit(status))

        if status == "dup_key":
            if self._dup_frame is None:
                frame = self._src_main.select(self._join_keys).head(0)
                frame = frame.with_columns(
                    nw.lit(0).cast(nw.Int64).alias("n_source"),
                    nw.lit(0).cast(nw.Int64).alias("n_target"),
                )
                return _collect(frame)
            frame = self._dup_frame.select(
                *self._join_keys,
                nw.col(_N_SOURCE).cast(nw.Int64).alias("n_source"),
                nw.col(_N_TARGET).cast(nw.Int64).alias("n_target"),
            )
            return _collect(_first_rows(frame, self._join_keys, limit))

        if status == "changed":
            out = self._key_out_exprs()
            for spec in self._specs:
                out.append(nw.col(spec.source).alias(f"{spec.source}_source"))
                out.append(nw.col(spec.target + _TGT_SUFFIX).alias(f"{spec.source}_target"))
            out += [nw.col(_flag_name(i)) for i in range(len(self._specs))]
            return _collect(_first_rows(filtered.select(*out), self._key_out_names(), limit))

        if status == "match":
            return _collect(
                _first_rows(filtered.select(*self._key_out_exprs()), self._key_out_names(), limit)
            )

        if status == "missing":
            non_keys = [c for c in self._src_columns if c not in self.keys]
            out = self._key_out_exprs() + [nw.col(c) for c in non_keys]
            frame = _collect(_first_rows(filtered.select(*out), self._key_out_names(), limit))
            if self._n_null_src and len(frame) < limit:
                extra = _collect(
                    self._src.filter(_any_null(self._join_keys))
                    .select(*[nw.col(k) for k in self.keys], *[nw.col(c) for c in non_keys])
                    .head(limit - len(frame))
                )
                frame = _concat_eager(frame, extra)
            return frame

        # status == "extra"
        tgt_key_names = set(self._display_tgt_keys)
        non_keys = [c for c in self._tgt_columns if c not in tgt_key_names]
        # (The keys go by their source names, so a target column that has a key's source name, as
        # when the key is mapped to another column, gets a suffix)
        key_out_names = set(self._key_out_names())
        out_names = [f"{c}_target" if c in key_out_names else c for c in non_keys]
        out = self._key_out_exprs(from_target=True) + [
            nw.col(c + _TGT_SUFFIX).alias(name) for c, name in zip(non_keys, out_names)
        ]
        frame = _collect(_first_rows(filtered.select(*out), self._key_out_names(), limit))
        if self._n_null_tgt and len(frame) < limit:
            extra = _collect(
                self._tgt.filter(_any_null(self._tgt_keys))
                .select(
                    *[nw.col(tk).alias(k) for k, tk in zip(self.keys, self._display_tgt_keys)],
                    *[nw.col(c).alias(name) for c, name in zip(non_keys, out_names)],
                )
                .head(limit - len(frame))
            )
            frame = _concat_eager(frame, extra)
        return frame

    def _dup_pairs(self, limit: int) -> Any:
        """
        Pairwise comparison of rows sharing a duplicated key (for `dup_keys="compare"`).

        Returns an eager narwhals DataFrame with the key columns and one difference flag per
        compared column, for every source/target row pair of up to `limit` duplicated keys.
        """
        if self._parts is not None:
            pairs = None
            for part in self._parts:
                piece = part._dup_pairs(limit)
                if piece is not None:
                    pairs = piece if pairs is None else _concat_eager(pairs, piece)
            return pairs
        if self._dup_frame is None:
            return None
        # (the same keys, in the same order, as the duplicate-key sample from `_fetch()`)
        sample_keys = _collect(
            _first_rows(self._dup_frame.select(self._join_keys), self._join_keys, limit)
        )
        # Joining an eager sample back onto a lazy table isn't possible on every backend, so
        # filter with `is_in` per key column instead (bounded by `limit` key values). This can
        # over-select for composite keys; the inner join below restores exact key matching.
        src_f = self._src
        tgt_f = self._tgt
        for k, tk in zip(self._join_keys, self._tgt_keys):
            values = sample_keys[k].to_list()
            src_f = src_f.filter(nw.col(k).is_in(values))
            tgt_f = tgt_f.filter(nw.col(tk).is_in(values))
        pairs = _join_frames(src_f, tgt_f, self._join_keys, self._tgt_keys, how="inner")
        pairs, time_checks = _with_time_checks(pairs, self._specs)
        flags = {
            _flag_name(i): _differs_expr(
                spec,
                self.null_equal,
                implementation=pairs.implementation,
                time_check=time_checks.get(i),
            )
            for i, spec in enumerate(self._specs)
        }
        if flags:
            pairs = pairs.with_columns(**flags)
        pairs = _collect(pairs.select(*self._join_keys, *list(flags)))
        if len(self._join_keys) > 1:
            pairs = pairs.join(sample_keys, on=self._join_keys, how="semi")
        return pairs

    # ------------------------------------------------------------------------------------------
    # Partitioned comparison (`partitions=`)
    # ------------------------------------------------------------------------------------------

    @classmethod
    def _build_partitioned(cls, src: Any, tgt: Any, partitions: int, **settings: Any) -> Comparison:
        """
        Compare in `partitions` passes, each restricted (on both sides) to the rows whose key
        hashes into one bucket, then combine the per-partition results. A key value always lands
        in the same bucket on both sides, so every partition is a self-contained comparison.
        """
        keys = settings["keys"]
        column_map = settings["column_map"]
        tgt_keys = [column_map.get(k, k) for k in keys]
        src_schema = dict(src.collect_schema().items())
        tgt_schema = dict(tgt.collect_schema().items())
        for k, tk in zip(keys, tgt_keys):
            if k not in src_schema:
                raise ValueError(f"Key column {k!r} isn't in the source table.")
            if tk not in tgt_schema:
                raise ValueError(
                    f"Key column {tk!r} isn't in the target table. If it was renamed, map it "
                    "with `column_map=`."
                )

        # Keys must hash identically on both sides, so harmonize their types first
        src, tgt, _ = _harmonize_key_dtypes(src, tgt, keys, tgt_keys, src_schema, tgt_schema)

        parts = [
            cls._build(
                src=_bucket_filter(src, keys, partitions, i),
                tgt=_bucket_filter(tgt, tgt_keys, partitions, i),
                **settings,
            )
            for i in range(partitions)
        ]

        self = object.__new__(cls)
        first = parts[0]
        for attr in (
            "source_name",
            "target_name",
            "keys",
            "mode",
            "schema_mode",
            "dup_keys_mode",
            "null_equal",
            "column_map",
            "schema_diff",
            "compared_columns",
            "_specs",
            "_src_columns",
            "_tgt_columns",
            "_join_keys",
            "_tgt_keys",
            "_display_tgt_keys",
            "_null_keys_match",
            "_order_by",
        ):
            setattr(self, attr, getattr(first, attr))
        for attr in (
            "n_match",
            "n_changed",
            "n_missing",
            "n_extra",
            "n_dup_key",
            "n_dup_key_values",
            "n_source_rows",
            "n_target_rows",
        ):
            setattr(self, attr, sum(getattr(part, attr) for part in parts))
        self.column_mismatches = {
            col: sum(part.column_mismatches[col] for part in parts)
            for col in first.column_mismatches
        }
        self._parts = parts
        self.partitions = partitions
        self._tgt_input = None
        self._key_casts = {}
        self._sample_cache = {}
        return self

    def _collect_from_parts(self, status: str, limit: int, fetch: Any) -> Any:
        """Gather up to `limit` rows from the partitions, in partition order."""
        assert self._parts is not None
        count_attr = {"dup_key": "n_dup_key_values", "match": "n_match"}.get(status, f"n_{status}")
        frame = None
        for part in self._parts:
            remaining = limit - (0 if frame is None else len(frame))
            if remaining <= 0:
                break
            if frame is not None and getattr(part, count_attr, 0) == 0:
                continue
            piece = fetch(part, remaining)
            frame = piece if frame is None else _concat_eager(frame, piece)
        return frame

    # ------------------------------------------------------------------------------------------
    # Multiset mode (`keys="*"`)
    # ------------------------------------------------------------------------------------------

    def _multiset_values(self, frame: Any, side: str) -> Any:
        """
        Each compared column as a normalized string (nulls as empty strings), with a flag for
        whether it's null, for grouping.
        """
        exprs = []
        for i, spec in enumerate(self._specs):
            name = spec.source if side == "source" else spec.target
            dtype = spec.source_dtype if side == "source" else spec.target_dtype
            expr = nw.col(name)
            if _is_float(dtype) and spec.nan:
                expr = expr.fill_nan(None)
            if str(spec.source_dtype) != str(spec.target_dtype):
                # e.g., 1 (integer) and 1.0 (float) should be the same value, as should a time in
                # microseconds and the same time in nanoseconds
                common = _common_dtype(spec.source_dtype, spec.target_dtype)
                if common != nw.String:
                    expr = expr.cast(common)
                    dtype = common
            expr = _normalized(expr, spec.normalize, dtype)
            exprs.append(expr.cast(nw.String).fill_null("").alias(f"__pb_m_{i}"))
            exprs.append(expr.is_null().alias(f"__pb_mn_{i}"))
        return frame.select(*exprs)

    def _build_multiset(self, src: Any, tgt: Any) -> None:
        """
        Compare the tables as multisets of rows: each distinct row (over the compared columns)
        matches as many times as it occurs in both tables; surplus copies are missing or extra.
        """
        self._join_keys, self._tgt_keys, self._display_tgt_keys = [], [], []
        self._src, self._tgt = src, tgt
        self._src_main, self._tgt_main = src, tgt
        self._n_null_src = self._n_null_tgt = 0
        self._dup_frame = None
        self.n_dup_key_values = 0
        self.n_dup_key = 0
        self.n_changed = 0
        self.column_mismatches = {}

        n_s, n_t = nw.col(_N_SOURCE), nw.col(_N_TARGET)
        if not self._specs:
            # No shared columns: rows can only be counted
            n_src, n_tgt = _count(src), _count(tgt)
            self.n_match = min(n_src, n_tgt)
            self.n_missing = max(n_src - n_tgt, 0)
            self.n_extra = max(n_tgt - n_src, 0)
            self.n_source_rows, self.n_target_rows = n_src, n_tgt
            self._joined = None
            return

        m_cols = [f"__pb_m{x}_{i}" for i in range(len(self._specs)) for x in ("", "n")]
        gs = self._multiset_values(src, "source").group_by(m_cols).agg(nw.len().alias(_N_SOURCE))
        gt = (
            self._multiset_values(tgt, "target")
            .group_by(m_cols)
            .agg(nw.len().alias(_N_TARGET))
            .rename({c: c + _TGT_SUFFIX for c in m_cols})
        )
        joined = gs.join(gt, left_on=m_cols, right_on=[c + _TGT_SUFFIX for c in m_cols], how="full")
        joined = joined.with_columns(
            *[nw.coalesce(nw.col(c), nw.col(c + _TGT_SUFFIX)).alias(c) for c in m_cols],
            n_s.fill_null(0).cast(nw.Int64),
            n_t.fill_null(0).cast(nw.Int64),
        ).select(*m_cols, _N_SOURCE, _N_TARGET)
        self._joined = joined

        zero = nw.lit(0).cast(nw.Int64)
        counts = _collect_row(
            joined.select(
                nw.min_horizontal(n_s, n_t).sum().alias("match"),
                nw.when(n_s > n_t).then(n_s - n_t).otherwise(zero).sum().alias("missing"),
                nw.when(n_t > n_s).then(n_t - n_s).otherwise(zero).sum().alias("extra"),
                n_s.sum().alias("n_s"),
                n_t.sum().alias("n_t"),
            )
        )
        self.n_match = int(counts["match"] or 0)
        self.n_missing = int(counts["missing"] or 0)
        self.n_extra = int(counts["extra"] or 0)
        self.n_source_rows = int(counts["n_s"] or 0)
        self.n_target_rows = int(counts["n_t"] or 0)

    def _fetch_multiset(self, status: str, limit: int) -> Any:
        """Samples in multiset mode: distinct rows (as strings) with their occurrence counts."""
        names = [spec.source if status != "extra" else spec.target for spec in self._specs]
        n_s, n_t = nw.col(_N_SOURCE), nw.col(_N_TARGET)
        if self._joined is None:
            return _records_frame_like([], names + ["n_source", "n_target"])
        # (rows are matched whole, so none are changed or have a duplicated key)
        cond = {
            "missing": n_s > n_t,
            "extra": n_t > n_s,
            "match": (n_s > 0) & (n_t > 0),
        }.get(status, n_s < 0)
        out = [
            nw.when(nw.col(f"__pb_mn_{i}"))
            .then(nw.lit(None, dtype=nw.String))
            .otherwise(nw.col(f"__pb_m_{i}"))
            .alias(name)
            for i, name in enumerate(names)
        ]
        out += [n_s.alias("n_source"), n_t.alias("n_target")]
        return _collect(_first_rows(self._joined.filter(cond).select(*out), names, limit))

    # ------------------------------------------------------------------------------------------
    # Support for `Validate.tbl_match()`: data extracts and sundering
    # ------------------------------------------------------------------------------------------

    def _failing_rows(self, limit: int) -> Any:
        """
        All failing test units in one table (the `tbl_match()` data extract): the key column(s),
        a `_status_` column, then `<column>_source`/`<column>_target` pairs for each compared
        column. In multiset mode, the compared columns (as strings) and their occurrence counts.
        """
        if self._parts is not None:
            frame = None
            for part in self._parts:
                remaining = limit - (0 if frame is None else len(frame))
                if remaining <= 0:
                    break
                piece = nw.from_native(part._failing_rows(remaining))
                frame = piece if frame is None else _concat_eager(frame, piece)
            return cast(Any, frame).to_native()
        if self.mode == "multiset":
            parts = []
            for status in ("missing", "extra"):
                frame = self._fetch_multiset(status, limit)
                if status == "extra":
                    frame = frame.rename(
                        {s.target: s.source for s in self._specs if s.target != s.source}
                    )
                parts.append(frame.with_columns(nw.lit(status).alias(_STATUS_OUT_COL)))
            frame = _concat_eager(parts[0], parts[1])
            cols = [_STATUS_OUT_COL] + [c for c in frame.columns if c != _STATUS_OUT_COL]
            return frame.select(cols).head(limit).to_native()

        pair_exprs = []
        for spec in self._specs:
            pair_exprs.append(nw.col(spec.source).alias(f"{spec.source}_source"))
            pair_exprs.append(nw.col(spec.target + _TGT_SUFFIX).alias(f"{spec.source}_target"))

        main = _collect(
            _first_rows(
                self._joined.filter(nw.col(_STATUS) != nw.lit("match")).select(
                    *self._key_out_exprs(),
                    nw.col(_STATUS).alias(_STATUS_OUT_COL),
                    *pair_exprs,
                ),
                self._key_out_names(),
                limit,
            )
        )
        columns = main.columns
        schema = dict(main.schema.items())

        # Rows that never entered the join: null keys (missing/extra) and duplicated keys. They leave
        # out the columns they have no value for, which the diagonal concatenation fills with nulls
        # (casting a null literal fails, or gives `False`, on pandas' nullable and Arrow dtypes)
        extras = []
        if self._n_null_src:
            extras.append(
                self._src.filter(_any_null(self._join_keys)).select(
                    *[nw.col(k).cast(schema[k]) for k in self.keys],
                    nw.lit("missing").alias(_STATUS_OUT_COL),
                    *[
                        nw.col(spec.source).alias(c).cast(schema[c])
                        for spec, c in ((s, f"{s.source}_source") for s in self._specs)
                    ],
                )
            )
        if self._n_null_tgt:
            extras.append(
                self._tgt.filter(_any_null(self._tgt_keys)).select(
                    *[
                        nw.col(tk).cast(schema[k]).alias(k)
                        for k, tk in zip(self.keys, self._display_tgt_keys)
                    ],
                    nw.lit("extra").alias(_STATUS_OUT_COL),
                    *[
                        nw.col(spec.target).alias(c).cast(schema[c])
                        for spec, c in ((s, f"{s.source}_target") for s in self._specs)
                    ],
                )
            )
        if self._dup_frame is not None:
            extras.append(
                self._dup_frame.select(
                    *[nw.col(k).cast(schema[k]) for k in self.keys],
                    nw.lit("dup_key").alias(_STATUS_OUT_COL),
                )
            )

        frame = main
        for extra in extras:
            if len(frame) >= limit:
                break
            rows = _collect(extra.head(limit - len(frame)))
            frame = nw.concat([frame, rows], how="diagonal").select(columns)
        return frame.to_native()

    def _target_pass_table(self) -> Any:
        """
        The target table (in its original row order) with a boolean `pb_is_good_` column: `True`
        for rows whose status is `"match"`. Used by `Validate.get_sundered_data()`. Returns `None`
        when this isn't possible (lazy inputs, or multiset mode where rows aren't identified).
        """
        tgt = self._tgt_input
        if (
            self.mode == "multiset"
            or self._null_keys_match
            or not isinstance(tgt, nw.DataFrame)
            or not isinstance(self._joined, nw.DataFrame)
        ):
            return None

        columns = tgt.columns
        orig = "__pb_tgt_row"
        tgt = tgt.with_row_index(orig)
        temp_keys = [f"__pb_k_{i}" for i in range(len(self._tgt_keys))]
        if self.mode == "positional":
            left = _with_row_index(tgt, self._order_by, "target", name=temp_keys[0])
        else:
            left = tgt.with_columns(
                *[
                    (
                        nw.col(tk).cast(self._key_casts[tk])
                        if tk in self._key_casts
                        else nw.col(tk)
                    ).alias(tmp)
                    for tk, tmp in zip(self._tgt_keys, temp_keys)
                ]
            )
        matched = self._joined.filter(nw.col(_STATUS) == nw.lit("match")).select(
            *[nw.col(tk + _TGT_SUFFIX).alias(tmp) for tk, tmp in zip(self._tgt_keys, temp_keys)]
        )
        if not self.schema_ok or self._nothing_compared or len(matched) == 0:
            # No row passes (and empty frames can't take a literal column on every backend)
            return tgt.select(*columns).with_columns(nw.lit(False).alias("pb_is_good_")).to_native()
        out = (
            left.join(
                matched.with_columns(nw.lit(True).alias("pb_is_good_")), on=temp_keys, how="left"
            )
            .with_columns(nw.col("pb_is_good_").fill_null(False))
            .sort(orig)
            .select(*columns, "pb_is_good_")
        )
        return out.to_native()

    # ------------------------------------------------------------------------------------------
    # Summaries and export
    # ------------------------------------------------------------------------------------------

    def column_summary(self) -> Any:
        """
        Get a per-column summary of value mismatches.

        A row counts as `"changed"` if any compared column differs, so the row statuses don't say
        which columns are responsible. `column_summary()` does. It's often the quickest way to find
        the cause of a difference. A single column with mismatches in every row suggests a change
        in how that column is computed or formatted, while mismatches spread thinly across many
        columns suggest changed rows.

        The summary also lists each column's data type on both sides and the target column it was
        compared against, which shows the effect of `column_map=`. The counts are computed when
        the comparison is made, so this doesn't query the tables again.

        Returns
        -------
        Any
            A table (Polars if available, else Pandas) with one row per compared column: the
            source and target column names and data types, the number of matched rows whose
            values differ (`n_mismatch`), and that number as a fraction of matched rows
            (`f_mismatch`). Matched rows are those with a status of `"match"` or `"changed"`. In
            multiset mode, there are no matched pairs, so the last two columns are null.

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        Here, a rewritten job produces an orders table where the totals are rounded to whole
        units, and one order has a different status.

        ```{python}
        import pointblank as pb
        import polars as pl

        orders_old = pl.DataFrame(
            {
                "order_id": [1, 2, 3, 4],
                "status": ["shipped", "shipped", "pending", "shipped"],
                "total": [19.99, 45.50, 12.00, 80.25],
            }
        )
        orders_new = pl.DataFrame(
            {
                "order_id": [1, 2, 3, 4],
                "status": ["shipped", "shipped", "cancelled", "shipped"],
                "total": [20.0, 46.0, 12.0, 80.0],
            }
        )

        comparison = pb.compare(orders_old, orders_new, keys="order_id")

        comparison.column_summary()
        ```

        `total` differs in three of the four orders, which points to a systematic change (the
        rounding), while `status` differs in a single order. All four rows are `"changed"`, but
        the summary separates the two causes. Once the rounding is accepted (for instance, with
        `tolerance={"total": 0.5}`), only the status change is left.
        """
        n_matched = self.n_match + self.n_changed
        records = [
            {
                "column": spec.source,
                "target_column": spec.target,
                "dtype_source": str(spec.source_dtype),
                "dtype_target": str(spec.target_dtype),
                "n_mismatch": self.column_mismatches.get(spec.source),
                "f_mismatch": (
                    self.column_mismatches[spec.source] / n_matched
                    if n_matched and spec.source in self.column_mismatches
                    else None
                ),
            }
            for spec in self._specs
        ]
        return _records_to_frame(
            records,
            columns=[
                "column",
                "target_column",
                "dtype_source",
                "dtype_target",
                "n_mismatch",
                "f_mismatch",
            ],
        )

    def numeric_summary(self) -> Any:
        """
        Measure how much the numeric values changed between aligned rows.

        A mismatch count does not show the size or direction of a change. This summary uses
        the original values in each aligned numeric column pair, including differences within
        the comparison's tolerance. Only rows present on both sides are considered, and a
        pair is skipped if either value is missing, or if either value or the difference
        can't be represented as a finite Float64. Integers above 2**53 and high-precision
        decimals may lose precision in this summary. The comparison's pass/fail results are
        unchanged.

        This method runs an additional aggregate query on demand (one per nonempty partition).
        For lazy inputs, only aggregate results are collected, not the underlying rows.

        Returns
        -------
        Any
            A table (Polars if available, else Pandas), with one row per compared column that
            is numeric on both sides. It gives the source and target column names, counts of
            usable and skipped pairs, the minimum, maximum and mean for each side, and three
            measures of the difference (target minus source): the signed mean, the mean
            absolute difference, and the maximum absolute difference. `n_pairs` and
            `n_skipped` add up to the number of aligned rows: a row is skipped for a column
            when either value (or both) is null, NaN, or infinite, or when the difference
            overflows. Statistics with no usable pairs are null.

        Raises
        ------
        ValueError
            If the comparison uses `keys="*"` (multiset mode), which has no row pairing.

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        Here, a price list is updated: some prices go up, one is cut, and one item is restocked.

        ```{python}
        import pointblank as pb
        import polars as pl

        prices_old = pl.DataFrame(
            {
                "sku": ["A", "B", "C", "D"],
                "name": ["bolt", "nut", "hinge", "washer"],
                "price": [10.0, 25.0, 40.0, 8.0],
                "stock": [5, 0, 12, 3],
            }
        )
        prices_new = pl.DataFrame(
            {
                "sku": ["A", "B", "C", "D"],
                "name": ["bolt", "nut", "hinge", "washer"],
                "price": [11.0, 25.0, 36.0, 9.0],
                "stock": [5, 2, 12, 3],
            }
        )

        comparison = pb.compare(prices_old, prices_new, keys="sku")

        comparison.numeric_summary()
        ```

        Three prices changed, but `mean_delta` for `price` is only -0.5, because the cut of 4.0
        offsets the two increases of 1.0. The mean absolute difference (1.5) and the largest one
        (4.0) show how big the changes are. `stock` changed in a single row, by 2. The `name`
        column isn't numeric, so it isn't in the summary.
        """
        if self.mode == "multiset":
            raise ValueError('numeric_summary() requires aligned rows; keys="*" has no row pairs.')

        specs = [
            spec
            for spec in self._specs
            if _is_numeric(spec.source_dtype) and _is_numeric(spec.target_dtype)
        ]
        columns = ["column", "target_column", "n_pairs", "n_skipped", *_NUMERIC_STATS]
        if not specs:
            return _records_to_frame([], columns=columns)

        parts = self._parts or [self]
        aggregates = [
            _numeric_pair_aggregates(part._joined, specs, part.n_match + part.n_changed)
            for part in parts
            if part.n_match + part.n_changed
        ]
        n_aligned = self.n_match + self.n_changed
        records = []
        for i, spec in enumerate(specs):
            prefix = f"c{i}_"
            counts = [int(row[prefix + "n_pairs"]) for row in aggregates]
            n_pairs = sum(counts)
            record: dict[str, Any] = {
                "column": spec.source,
                "target_column": spec.target,
                "n_pairs": n_pairs,
                "n_skipped": n_aligned - n_pairs,
            }
            for name, (_, reducer) in _NUMERIC_STATS.items():
                values = [
                    (row[prefix + name], count) for row, count in zip(aggregates, counts) if count
                ]
                record[name] = _combine_numeric_stat(values, n_pairs, reducer)
            records.append(record)

        return _records_to_frame(records, columns=columns)

    def to_dict(self, samples: bool = True, limit: int = 10) -> dict[str, Any]:
        """
        Get the comparison results as a JSON-serializable dict.

        A comparison is a live object that refers to the tables it compared. `to_dict()` turns
        its results into plain data that can be stored or sent elsewhere: written to a log or a
        database table, attached to a CI run, checked in a test, or passed to a dashboard.
        Everything in the dictionary is a string, number, boolean, list, dict, or `None` (dates and
        other values in the samples are converted to strings), so it can be serialized as it is.
        For a JSON string, use [`to_json()`](`pointblank.Comparison.to_json`).

        Parameters
        ----------
        samples
            Should samples of differing rows be included? Set to `False` when the data might
            contain sensitive values (e.g., PII) and only counts and schema details may be stored.
        limit
            The maximum number of sample rows per status.

        Returns
        -------
        dict[str, Any]
            A dictionary with the comparison settings (`"source_name"`, `"target_name"`, `"mode"`,
            `"keys"`, `"compared_columns"`, `"column_map"`, `"schema_mode"`, `"null_equal"`, and
            `"partitions"`), the row counts of both tables, the results (`"n"`, `"n_passed"`,
            `"n_failed"`, `"identical"`, `"status_counts"`, and `"column_mismatches"`), and the
            schema differences (`"schema_diff"`, from
            [`SchemaDiff.to_dict()`](`pointblank.SchemaDiff.to_dict`)). If `samples=True`, there's
            also a `"samples"` entry, which maps each failing status that has rows to a list of
            row dictionaries, structured as in [`rows()`](`pointblank.Comparison.rows`).

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        Let's compare two months of an employee table and turn the result into a dictionary.

        ```{python}
        import pointblank as pb
        import polars as pl

        staff_jan = pl.DataFrame(
            {"emp_id": [101, 102, 103, 104], "salary": [52000, 61000, 58000, 47000]}
        )
        staff_feb = pl.DataFrame(
            {"emp_id": [101, 102, 103, 105], "salary": [52000, 63500, 58000, 49000]}
        )

        comparison = pb.compare(
            staff_jan, staff_feb, keys="emp_id", source_name="staff_jan", target_name="staff_feb"
        )

        result = comparison.to_dict()

        result["status_counts"]
        ```

        The samples hold the actual rows, keyed by status:

        ```{python}
        result["samples"]
        ```

        Salaries are sensitive, so a record that's kept in a shared log might leave the samples
        out. With `samples=False`, only counts, settings, and schema details remain:

        ```{python}
        record = comparison.to_dict(samples=False)

        {k: record[k] for k in ["source_name", "target_name", "n_failed", "identical"]}
        ```

        Leaving out the samples also means the tables aren't queried again, because the counts
        were collected when the comparison was made. To limit the samples instead of dropping them,
        set `limit=` to the number of rows to keep for each status.
        """
        out: dict[str, Any] = {
            "source_name": self.source_name,
            "target_name": self.target_name,
            "mode": self.mode,
            "keys": list(self.keys),
            "compared_columns": list(self.compared_columns),
            "column_map": dict(self.column_map),
            "schema_mode": self.schema_mode,
            "null_equal": self.null_equal,
            "partitions": self.partitions,
            "n_source_rows": self.n_source_rows,
            "n_target_rows": self.n_target_rows,
            "n": self.n,
            "n_passed": self.n_passed,
            "n_failed": self.n_failed,
            "identical": self.identical,
            "status_counts": self.status_counts,
            "column_mismatches": dict(self.column_mismatches),
            "schema_diff": self.schema_diff.to_dict(),
        }
        if samples:
            sample_out: dict[str, list[dict[str, Any]]] = {}
            for status in ("changed", "missing", "extra", "dup_key"):
                if self.status_counts[status]:
                    frame = self._fetch(status, limit)
                    keep = [c for c in frame.columns if not c.startswith("__pb_")]
                    sample_out[status] = [
                        {k: _jsonable(v) for k, v in row.items()}
                        for row in frame.select(keep).rows(named=True)
                    ]
            out["samples"] = sample_out
        return out

    def to_json(self, samples: bool = True, limit: int = 10, indent: int | None = 2) -> str:
        """
        Get the comparison results as a JSON string.

        JSON is the format to use when a comparison result leaves Python: written to a file
        alongside a pipeline run, returned from an API, or read by another tool. The structure is
        the same as that of [`to_dict()`](`pointblank.Comparison.to_dict`). The `pb compare`
        command line tool produces the same JSON with `--format json` (to the terminal) or
        `--output-json` (to a file), and its `--no-samples` option corresponds to `samples=False`.

        Parameters
        ----------
        samples
            Should samples of differing rows be included? Set to `False` when the data might
            contain sensitive values (e.g., PII) and only counts and schema details may be stored.
        limit
            The maximum number of sample rows per status.
        indent
            The number of spaces to indent nested levels by. Use `None` for the most compact
            output, on a single line (as for JSON Lines files, with one comparison per line).

        Returns
        -------
        str
            The comparison results as a JSON string.

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        Here, a new version of a price list has one changed price.

        ```{python}
        import pointblank as pb
        import polars as pl

        prices_v1 = pl.DataFrame({"sku": ["A-1", "A-2", "A-3"], "price": [9.99, 24.50, 5.00]})
        prices_v2 = pl.DataFrame({"sku": ["A-1", "A-2", "A-3"], "price": [9.99, 26.00, 5.00]})

        comparison = pb.compare(prices_v1, prices_v2, keys="sku")

        print(comparison.to_json(limit=5))
        ```

        For a compact record without row samples, set `samples=False` and `indent=None`:

        ```{python}
        print(comparison.to_json(samples=False, indent=None))
        ```

        Each such record is one line, so a series of comparisons can be appended to a single file
        and read back later, one comparison per line.
        """
        return json.dumps(self.to_dict(samples=samples, limit=limit), indent=indent)

    def get_tabular_report(
        self,
        limit: int = 10,
        title: str | None = None,
        lang: str | None = None,
        locale: str | None = None,
    ) -> GT:
        """
        Get a tabular report of the comparison.

        The report brings everything about a comparison together in one table, for reading
        rather than for further processing. It's what's shown when a comparison is displayed in a
        notebook, and calling `get_tabular_report()` directly lets the report be customized and
        saved, for example to attach to a pull request or to share with whoever owns the data.

        The report has a header with the verdict, the row status counts, and the comparison
        settings, followed by sections (as row groups) for schema differences, per-column
        mismatches, and samples of changed, missing, extra, and duplicate-key rows. Changed rows
        show only the columns that differ, with the source and target values (and the difference,
        for numbers). Sections with nothing to show are omitted.

        Parameters
        ----------
        limit
            The maximum number of sample rows shown per row status.
        title
            An optional title replacing the default.
        lang
            The language of the report's labels, as a two-letter language code (e.g., `"fr"`,
            `"de"`) or one of the other Pointblank reporting languages. English by default.
            Values from the tables (keys, column names, and data) are shown as they are.
        locale
            The locale used to format counts and percentages (e.g., the thousands separator).
            By default, it's the same as `lang=`.

        Returns
        -------
        GT
            A Great Tables object.

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        Let's compare two months of a payroll table. Naming the tables with `source_name=` and
        `target_name=` makes the report easier to read.

        ```{python}
        import pointblank as pb
        import polars as pl

        payroll_jan = pl.DataFrame(
            {
                "emp_id": [101, 102, 103, 104],
                "dept": ["Sales", "Sales", "Ops", "Ops"],
                "salary": [52000, 61000, 58000, 47000],
            }
        )
        payroll_feb = pl.DataFrame(
            {
                "emp_id": [101, 102, 103, 105],
                "dept": ["Sales", "Sales", "Ops", "Ops"],
                "salary": [52000, 63500, 58000, 49000],
            }
        )

        comparison = pb.compare(
            payroll_jan,
            payroll_feb,
            keys="emp_id",
            source_name="payroll_jan",
            target_name="payroll_feb",
        )

        comparison.get_tabular_report()
        ```

        The verdict and counts are at the top, and below them are the sections that have
        something to show: the mismatches in `salary`, the changed row for employee 102, and the
        employees who left and joined.

        The title can be replaced, and the labels can be shown in any of Pointblank's reporting
        languages. Here's the same report in French:

        ```{python}
        comparison.get_tabular_report(title="Paie : janvier et février", lang="fr")
        ```

        Numbers are formatted for the French locale too, with a decimal comma (as in `60,0%`). Use
        `locale=` to format them differently from the labels. To save a report as a standalone
        HTML file, use the `write_raw_html()` method of the returned Great Tables object.
        """
        from pointblank._compare_report import _comparison_report
        from pointblank.validate import _normalize_reporting_language

        lang_code = _normalize_reporting_language(lang=lang)
        return _comparison_report(self, limit=limit, title=title, lang=lang_code, locale=locale)


# ----------------------------------------------------------------------------------------------
# Engine helpers
# ----------------------------------------------------------------------------------------------


def _as_list(x: str | list[str] | tuple[str, ...] | None) -> list[str] | None:
    """A column name or names as a list (without repeats)."""
    if x is None:
        return None
    if isinstance(x, str):
        return [x]
    return list(dict.fromkeys(x))


def _flag_name(i: int) -> str:
    return f"__pb_d_{i}"


# Aggregate paired values before collecting anything from lazy tables. The reducer is also
# used when combining partition aggregates: means are weighted by the number of usable pairs.
_NUMERIC_STATS = {
    "source_min": ("source", "min"),
    "source_max": ("source", "max"),
    "source_mean": ("source", "mean"),
    "target_min": ("target", "min"),
    "target_max": ("target", "max"),
    "target_mean": ("target", "mean"),
    "mean_delta": ("delta", "mean"),
    "mean_abs_delta": ("abs_delta", "mean"),
    "max_abs_delta": ("abs_delta", "max"),
}


def _numeric_pair_aggregates(
    frame: Any, specs: list[_ColumnSpec], n_aligned: int
) -> dict[str, Any]:
    # A mean is taken from a sum of values divided by the number of aligned rows, which is at
    # least the number of usable pairs, so the sum stays finite whenever the values are (a plain
    # sum of two values near the Float64 limit would overflow even though their mean doesn't).
    both = ~nw.col(_IN_SOURCE).is_null() & ~nw.col(_IN_TARGET).is_null()
    finite = nw.lit(sys.float_info.max)

    # PyArrow raises an error for an integer that a float can't hold exactly (e.g., `2**53 + 1`),
    # so Arrow integers are converted (and rounded) before the cast. These tables are in memory.
    is_pandas = frame.implementation.is_pandas()
    if is_pandas or frame.implementation.is_pyarrow():
        from pointblank._interrogation import _arrow_floats

        schema = frame.collect_schema()
        pairs = [(spec.source, spec.target + _TGT_SUFFIX) for spec in specs]
        columns = []
        if is_pandas:
            import pandas as pd

            # pandas can't reliably combine Arrow floats with other floats, so every column that's
            # paired with an Arrow integer is converted too (`column_map=` can reuse a target)
            native = frame.to_native()
            targets = {
                pair[1]
                for pair in pairs
                for name in pair
                if schema[name].is_integer() and isinstance(native[name].dtype, pd.ArrowDtype)
            }
            names = dict.fromkeys(name for pair in pairs if pair[1] in targets for name in pair)
            for name in names:
                if isinstance(native[name].dtype, pd.ArrowDtype):
                    column = frame[name]
                else:
                    # PyArrow can't read an `np.longdouble` column, and `astype("float64")` leaves
                    # it as it is on platforms where the two types are the same size
                    column = nw.from_native(
                        pd.Series(
                            native[name].to_numpy(dtype="float64", na_value=float("nan")),
                            index=native.index,
                        ),
                        series_only=True,
                    )
                columns.append(_arrow_floats(column).alias(name))
        else:
            names = dict.fromkeys(name for pair in pairs for name in pair)
            columns = [
                _arrow_floats(frame[name]).alias(name)
                for name in names
                if schema[name].is_integer()
            ]
        if columns:
            frame = frame.with_columns(*columns)

    aggs = []
    for i, spec in enumerate(specs):
        source = nw.col(spec.source).cast(nw.Float64)
        target = nw.col(spec.target + _TGT_SUFFIX).cast(nw.Float64)
        delta = target - source
        usable = (
            both & (source.abs() <= finite) & (target.abs() <= finite) & (delta.abs() <= finite)
        )
        prefix = f"c{i}_"
        s, t, d = [nw.when(usable).then(v).otherwise(None) for v in (source, target, delta)]
        expressions = {"source": s, "target": t, "delta": d, "abs_delta": d.abs()}
        aggs.append(s.count().alias(prefix + "n_pairs"))
        for name, (key, reducer) in _NUMERIC_STATS.items():
            expr = expressions[key]
            agg = (expr / n_aligned).sum() if reducer == "mean" else getattr(expr, reducer)()
            aggs.append(agg.alias(prefix + name))

    row = _collect_row(frame.select(*aggs))
    for i in range(len(specs)):
        prefix = f"c{i}_"
        n_pairs = int(row[prefix + "n_pairs"])
        for name, (_, reducer) in _NUMERIC_STATS.items():
            if reducer == "mean":
                scaled = row[prefix + name]
                row[prefix + name] = (
                    scaled / (n_pairs / n_aligned) if n_pairs and scaled is not None else None
                )
    return row


def _combine_numeric_stat(
    values: list[tuple[float | None, int]], n_pairs: int, reducer: str
) -> float | None:
    if not values:
        return None
    finite = [
        (value, count) for value, count in values if value is not None and math.isfinite(value)
    ]
    # Rounding can still push a mean of values at the very edge of the Float64 range to infinity.
    if len(finite) != len(values):
        return None
    if reducer == "min":
        return min(value for value, _ in finite)
    if reducer == "max":
        return max(value for value, _ in finite)
    try:
        return math.fsum(value * (count / n_pairs) for value, count in finite)
    except OverflowError:
        return None


def _is_numeric(dtype: Any) -> bool:
    return bool(dtype.is_numeric())


def _is_float(dtype: Any) -> bool:
    return isinstance(dtype, (nw.Float32, nw.Float64)) or dtype in (nw.Float32, nw.Float64)


def _is_temporal(dtype: Any) -> bool:
    return bool(dtype.is_temporal())


def _is_text(dtype: Any) -> bool:
    return dtype == nw.String or isinstance(dtype, (nw.Categorical, nw.Enum))


def _has_nan_checks(frame: Any) -> bool:
    """Whether a table's backend can check for NaN (all but some Ibis backends, like SQLite)."""
    if frame.implementation != nw.Implementation.IBIS:
        return True
    from pointblank._interrogation import _ibis_backend_supports_is_nan

    return _ibis_backend_supports_is_nan(frame.to_native())


_TIME_UNITS = ("s", "ms", "us", "ns")


def _common_dtype(s_dtype: Any, t_dtype: Any) -> Any:
    """
    The type that values of two different types are compared (and joined) as: an integer type for
    two integer types (a float would make distinct values over 2**53 equal), a float for other
    numbers, a datetime in the finer of the two time units for two datetimes (in UTC if their time
    zones differ), and a string for anything else.
    """
    if s_dtype.is_integer() and t_dtype.is_integer():
        unsigned = s_dtype.is_unsigned_integer() and t_dtype.is_unsigned_integer()
        return nw.UInt64 if unsigned else nw.Int64
    if _is_numeric(s_dtype) and _is_numeric(t_dtype):
        return nw.Float64
    if isinstance(s_dtype, nw.Datetime) and isinstance(t_dtype, nw.Datetime):
        s_tz, t_tz = s_dtype.time_zone, t_dtype.time_zone
        if (s_tz is None) == (t_tz is None):
            unit = max(s_dtype.time_unit, t_dtype.time_unit, key=_TIME_UNITS.index)
            return nw.Datetime(unit, s_tz if s_tz == t_tz else "UTC")
    return nw.String


def _check_column_tolerance(col: str, atol: Any, dtype: Any, is_key: bool) -> None:
    """Check that a column's tolerance is the kind that fits it (raising an error if not)."""
    if is_key:
        raise ValueError(
            f"Column {col!r} is a key, and keys are matched exactly, so it can't have a tolerance."
        )
    if isinstance(atol, datetime.timedelta):
        if not _is_temporal(dtype):
            raise ValueError(
                f"The tolerance for column {col!r} is a duration, but the column is {dtype} "
                "(durations are for date and time columns)."
            )
    elif _is_temporal(dtype):
        raise ValueError(
            f"The tolerance for column {col!r} is a number, but the column is {dtype}. Give the "
            "tolerance for a date or time column as a duration (e.g., '1s' or "
            "`datetime.timedelta(seconds=1)`)."
        )
    elif not _is_numeric(dtype):
        raise ValueError(
            f"Column {col!r} is {dtype}, so it can't have a tolerance (only numeric, date, and "
            "time columns can)."
        )


def _any_null(cols: list[str]) -> Any:
    return nw.any_horizontal(*[nw.col(c).is_null() for c in cols], ignore_nulls=False)


def _first_rows(frame: Any, by: list[str], limit: int) -> Any:
    """
    The first `limit` rows ordered by the `by` columns (nulls last), so that samples are the
    same from run to run (join and group-by output order isn't guaranteed). Engines execute a
    sort followed by a limit as an efficient top-k.
    """
    if by:
        frame = frame.sort(by, nulls_last=True)
    return frame.head(limit)


def _collect(frame: Any) -> Any:
    """
    Collect a narwhals frame into an eager narwhals DataFrame (Polars if available, else Pandas,
    for lazy backends like DuckDB and Ibis).
    """
    if not isinstance(frame, nw.LazyFrame):
        return frame
    if frame.implementation == nw.Implementation.POLARS:
        # The streaming engine processes data in batches, keeping memory use bounded for large
        # (e.g., scanned CSV/Parquet) inputs. It occasionally panics (seen with Polars 1.33 on
        # these queries, intermittently), so retry once and then fall back to the default engine.
        for attempt in range(2):
            try:
                return frame.collect(engine="streaming")
            except BaseException as e:  # Polars panics derive from BaseException
                if not _is_polars_panic(e):
                    raise
        return frame.collect()
    from pointblank._utils import _is_lib_present

    if _is_lib_present("polars"):
        return frame.collect(backend="polars")
    if _is_lib_present("pandas"):  # pragma: no cover
        return frame.collect(backend="pandas")
    return frame.collect()  # pragma: no cover


def _is_polars_panic(e: BaseException) -> bool:
    """Is this an internal Polars panic (`pyo3_runtime.PanicException`)?"""
    return type(e).__name__ == "PanicException" and type(e).__module__ == "pyo3_runtime"


def _collect_row(frame: Any) -> dict[str, Any]:
    """Collect a single-row aggregation into a dict."""
    rows = _collect(frame).rows(named=True)
    return dict(rows[0]) if rows else {}


def _count(frame: Any) -> int:
    return int(_collect_row(frame.select(nw.len().alias("n"))).get("n") or 0)


def _to_native_eager(frame: Any) -> Any:
    keep = [c for c in frame.columns if not c.startswith("__pb_")]
    return frame.select(keep).to_native()


def _concat_eager(a: Any, b: Any) -> Any:
    if len(b) == 0:
        return a
    if len(a) == 0:
        return b
    try:
        return nw.concat([a, b], how="vertical")
    except Exception:  # pragma: no cover
        # Fall back when dtypes differ (e.g., all-null columns in one part)
        return a


def _records_frame_like(records: list[dict[str, Any]], columns: list[str]) -> Any:
    """An eager narwhals DataFrame (all-string columns when empty) for sample output."""
    return nw.from_native(_records_to_frame(records, columns))


def _records_to_frame(records: list[dict[str, Any]], columns: list[str]) -> Any:
    from pointblank._utils import _is_lib_present

    if _is_lib_present("polars"):
        import polars as pl

        if not records:
            return pl.DataFrame({c: [] for c in columns})
        # Summary records are already local. A statistic can first become non-null past
        # Polars' default 100-row schema inference window on a wide table.
        return pl.DataFrame(records, infer_schema_length=None).select(columns)
    import pandas as pd  # pragma: no cover

    return pd.DataFrame(records, columns=columns)  # pragma: no cover


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return None if value != value else value
    if isinstance(value, (datetime.date, datetime.datetime, datetime.time)):
        return value.isoformat()
    if isinstance(value, datetime.timedelta):
        return value.total_seconds()
    return str(value)


def _arrow_decimal256_tables(source: Any, target: Any, column_map: dict[str, str]) -> list[Any]:
    """
    The source and target with the `decimal256` columns of PyArrow tables as `decimal128`, or as
    text if a value needs more than 38 digits (see `_arrow_decimal256_as_decimal128()`).

    If a column is text in one of two PyArrow tables, the matching decimal column of the other
    one is text as well, so that a large value in just one table isn't a change of type.
    """
    from narwhals.dependencies import is_pyarrow_table

    from pointblank._utils import _arrow_decimal256_as_decimal128

    tables = [source, target]
    if not any(is_pyarrow_table(table) for table in tables):
        return tables
    import pyarrow as pa

    def text_columns(before: Any, after: Any) -> set[str]:
        return {
            old.name
            for old, new in zip(before.schema, after.schema)
            if pa.types.is_decimal256(old.type) and pa.types.is_string(new.type)
        }

    def as_text(table: Any, names: set[str]) -> Any:
        for i, decimal in enumerate(table.schema):
            if decimal.name in names and pa.types.is_decimal(decimal.type):
                text = table.column(i).cast(pa.string())
                table = table.set_column(i, decimal.with_type(pa.string()), text)
        return table

    cast = [_arrow_decimal256_as_decimal128(t) if is_pyarrow_table(t) else t for t in tables]
    if not all(is_pyarrow_table(table) for table in tables):
        return cast
    source_text, target_text = text_columns(source, cast[0]), text_columns(target, cast[1])
    to_target = {name: column_map.get(name, name) for name in source.column_names}
    return [
        as_text(cast[0], {name for name, other in to_target.items() if other in target_text}),
        as_text(cast[1], {to_target[name] for name in source_text}),
    ]


def _align_backends(src: Any, tgt: Any) -> tuple[Any, Any]:
    """
    Bring two narwhals frames onto a common backend so they can be joined.

    Frames on the same backend are left as they are, so database tables stay in the database and
    the comparison is pushed down. A Polars DataFrame paired with a Polars LazyFrame is made lazy.
    Otherwise both frames are converted to Polars if available (DataFrames if both inputs are
    in-memory, else LazyFrames), or to Pandas. So are two PyArrow tables with a column that
    PyArrow can't join (a nested one or one of the null type).
    """
    s_impl = src.implementation
    t_impl = tgt.implementation
    s_lazy = isinstance(src, nw.LazyFrame)
    t_lazy = isinstance(tgt, nw.LazyFrame)

    unjoinable = s_impl.is_pyarrow() and any(
        dtype.is_nested() or dtype == nw.Unknown
        for frame in (src, tgt)
        for dtype in frame.collect_schema().values()
    )

    if s_impl == t_impl and not unjoinable and _same_connection(src, tgt):
        if s_lazy != t_lazy:
            return src.lazy(), tgt.lazy()
        return src, tgt

    from pointblank._utils import _is_lib_present

    if _is_lib_present("polars"):
        if not s_lazy and not t_lazy:
            # Two in-memory tables stay in memory (as Polars DataFrames)
            return _to_polars_lazy(src).collect(), _to_polars_lazy(tgt).collect()
        return _to_polars_lazy(src), _to_polars_lazy(tgt)
    return _to_pandas(src), _to_pandas(tgt)  # pragma: no cover


def _same_connection(src: Any, tgt: Any) -> bool:
    """
    For Ibis tables, are both tables in the same database connection (so they can be joined in
    place)? Always `True` for other backends.
    """
    if src.implementation != nw.Implementation.IBIS:
        return True
    try:
        return src.to_native().get_backend() is tgt.to_native().get_backend()
    except Exception:  # pragma: no cover
        return False


def _to_polars_lazy(frame: Any) -> Any:
    import polars as pl

    if frame.implementation == nw.Implementation.POLARS:
        return frame.lazy()
    eager = _collect(frame)
    native = eager.to_native()
    if eager.implementation == nw.Implementation.PANDAS:
        return nw.from_native(pl.from_pandas(native)).lazy()
    from pointblank._utils import _arrow_without_extension_types

    # pyrefly: ignore[no-matching-overload]  # `pl.from_arrow` is typed as a DataFrame or a Series; a table gives a DataFrame
    return nw.from_native(pl.from_arrow(_arrow_without_extension_types(eager.to_arrow()))).lazy()


def _to_pandas(frame: Any) -> Any:  # pragma: no cover
    return nw.from_native(_collect(frame).to_pandas())


def _with_arrow_decimals(src: Any, tgt: Any, columns: dict[str, str]) -> tuple[Any, Any]:
    """
    Make the pandas `object` columns of `Decimal` values Arrow decimals, for the pairs of columns
    (source name -> target name) that both have numbers.

    A database driver gives such columns, for example. Their type says nothing about the values, so
    they'd be compared with other numbers as text (where `2.50` isn't `2.5`), and couldn't have a
    tolerance.
    """
    if src.implementation != nw.Implementation.PANDAS:
        return src, tgt
    from pointblank._interrogation import _has_decimal_objects

    frames = (src, tgt)
    schemas = [frame.collect_schema() for frame in frames]
    converted: tuple[dict[str, Any], dict[str, Any]] = ({}, {})
    for pair in columns.items():
        decimals = [
            _arrow_decimals(frame.to_native()[name]) if _has_decimal_objects(frame, name) else None
            for frame, name in zip(frames, pair)
        ]
        if all(
            values is not None or _is_numeric(schema[name])
            for values, schema, name in zip(decimals, schemas, pair)
        ):
            for new, name, values in zip(converted, pair, decimals):
                if values is not None:
                    new[name] = values

    def with_columns(frame: Any, new: dict[str, Any]) -> Any:
        if not new:
            return frame
        # (`assign()` can't take a column named `self`)
        native = frame.to_native().copy(deep=False)
        for name, values in new.items():
            native[name] = values
        return nw.from_native(native)

    return with_columns(src, converted[0]), with_columns(tgt, converted[1])


def _arrow_decimals(column: Any) -> Any:
    """
    A pandas `object` column of `Decimal` values as Arrow decimals, or `None` if it also has other
    values (or if PyArrow isn't installed).
    """
    from pointblank._utils import _is_lib_present

    if not _is_lib_present("pyarrow"):  # pragma: no cover
        return None
    import pandas as pd
    import pyarrow as pa

    try:
        values = pa.array(column, from_pandas=True)
    # (PyArrow raises a `TypeError` for an infinite `Decimal`)
    except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError, TypeError):
        return None
    if not pa.types.is_decimal(values.type):
        return None
    return pd.Series(values, index=column.index, dtype=pd.ArrowDtype(values.type))


def _with_nullable_integers(frame: Any) -> Any:
    """
    Make the NumPy integer columns of a pandas frame nullable (e.g., `int64` becomes `Int64`).

    A row that's in only one table has missing values for the columns of the other one once the
    tables are joined. NumPy integers can't be missing, so pandas would turn these columns into
    floats, which can't be cast back to integers and are inexact above 2**53.
    """
    if frame.implementation != nw.Implementation.PANDAS:
        return frame
    import numpy as np

    native = frame.to_native()
    dtypes = {
        name: f"{'UInt' if dtype.kind == 'u' else 'Int'}{dtype.itemsize * 8}"
        for name, dtype in native.dtypes.items()
        if isinstance(dtype, np.dtype) and dtype.kind in "iu"
    }
    return nw.from_native(native.astype(dtypes)) if dtypes else frame


def _with_plain_nested_values(frame: Any) -> Any:
    """
    Make the nested values of a pandas frame plain lists and dictionaries, which can be compared.

    For PyArrow-backed columns, pandas gives `False` for two equal lists or structs. For `object`
    columns with NumPy arrays (as read from a Parquet file with lists, also inside dictionaries
    for structs), it raises an error. A list with a NaN isn't equal to an equal list, either.
    """
    if frame.implementation != nw.Implementation.PANDAS:
        return frame
    import numpy as np
    import pandas as pd

    native = frame.to_native()
    plain = {}
    for name, dtype in native.dtypes.items():
        column = native[name]
        if isinstance(dtype, pd.ArrowDtype):
            if not frame.collect_schema()[name].is_nested():
                continue
        elif str(dtype) != "object" or not any(
            isinstance(v, (np.ndarray, list, tuple, dict)) for v in column
        ):
            continue
        plain[name] = pd.Series(
            [_plain_nested(value) for value in column], index=native.index, dtype=object
        )
    return nw.from_native(native.assign(**plain)) if plain else frame


def _plain_nested(value: Any) -> Any:
    """A nested value with lists for its arrays and `None` for its missing values."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [_plain_nested(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain_nested(item) for key, item in value.items()}
    # (a missing value in a list is NaN in a NumPy array)
    import pandas as pd

    return None if pd.isna(value) else value


def _with_row_index(
    frame: Any,
    order_by: list[str] | None,
    side: str,
    name: str = _ROW_IDX,
    collect_unordered: bool = False,
) -> Any:
    """
    Add a 0-based row index for positional alignment. With `order_by=`, the index follows that
    order but the rows themselves keep their original order. A table without an inherent row
    order (e.g., PySpark or a database table) is an error, unless `collect_unordered=True`, which
    collects it and uses the order in which the backend returns its rows.
    """
    if isinstance(frame, nw.DataFrame):
        if not order_by:
            return frame.with_row_index(name)
        # (`with_row_index(order_by=)` on eager frames is unreliable, so sort explicitly)
        orig = "__pb_orig_idx"
        return (
            frame.with_row_index(orig)
            .sort([*order_by, orig])
            .with_row_index(name)
            .sort(orig)
            .drop(orig)
        )
    if order_by:
        return frame.with_row_index(name, order_by=order_by)
    if frame.implementation == nw.Implementation.POLARS:
        # Polars LazyFrames (e.g., from `scan_csv()`) preserve row order
        return nw.from_native(frame.to_native().with_row_index(name))
    if collect_unordered:
        return _with_row_index(_collect(frame), None, side, name=name)
    raise ValueError(
        f"The {side} table has no defined row order, so rows can't be aligned by position. "
        "Provide `keys=` to align rows by key (recommended), or `order_by=` to define the row "
        "order."
    )


def _bucket_filter(frame: Any, keys: list[str], partitions: int, i: int) -> Any:
    """
    Keep the rows whose key hashes into bucket `i` of `partitions`. The bucket is
    `sum(hash(key) mod partitions) mod partitions` over the key columns, computed with the
    backend's own hash function (so equal key values always share a bucket on the same backend).
    Rows with null keys land in a bucket too, so they're still counted.
    """
    impl = frame.implementation
    native = frame.to_native()

    if impl == nw.Implementation.POLARS:
        import polars as pl

        bucket = pl.sum_horizontal([pl.col(k).hash(seed=0) % partitions for k in keys]) % partitions
        return nw.from_native(native.filter(bucket == i))

    if impl == nw.Implementation.IBIS:
        import ibis.expr.operations as ops

        backend = native.get_backend()
        if not backend.has_operation(ops.Hash):
            raise ValueError(
                f"`partitions=` needs a hash function, which the {backend.name} backend doesn't "
                "have. Compare the tables without `partitions=`."
            )
        terms = [((native[k].hash() % partitions) + partitions) % partitions for k in keys]
        total = terms[0]
        for term in terms[1:]:
            total = total + term
        return nw.from_native(native.filter((total % partitions) == i))

    if impl == nw.Implementation.DUCKDB:
        terms = " + ".join(
            '(hash("' + k.replace('"', '""') + '") % ' + str(partitions) + ")" for k in keys
        )
        return nw.from_native(native.filter(f"(({terms}) % {partitions}) = {i}"))

    raise ValueError(
        "`partitions=` is supported for Polars, DuckDB, and Ibis tables (and CSV/Parquet file "
        f"paths), not {impl}."
    )


def _null_filled(expr: Any, dtype: Any) -> Any:
    """A key expression with nulls replaced by a fixed placeholder of a matching type."""
    if _is_numeric(dtype):
        return expr.fill_null(0)
    if dtype == nw.String:
        return expr.fill_null("")
    if dtype == nw.Boolean:
        return expr.fill_null(False)
    return expr.cast(nw.String).fill_null("")


def _harmonize_key_dtypes(
    src: Any,
    tgt: Any,
    keys: list[str],
    tgt_keys: list[str],
    src_schema: dict[str, Any],
    tgt_schema: dict[str, Any],
) -> tuple[Any, Any, dict[str, Any]]:
    """
    Cast key columns to a common type where the two tables disagree (e.g., integer keys that
    became floats in Pandas because of a null), so that they can be joined. Also returns the
    casts applied (target key name -> dtype).
    """
    src_casts, tgt_casts = [], []
    casts: dict[str, Any] = {}
    for k, tk in zip(keys, tgt_keys):
        s_dtype, t_dtype = src_schema[k], tgt_schema[tk]
        if str(s_dtype) == str(t_dtype):
            continue
        common = _common_dtype(s_dtype, t_dtype)
        src_casts.append(nw.col(k).cast(common))
        tgt_casts.append(nw.col(tk).cast(common))
        casts[tk] = common
    if src_casts:
        src = src.with_columns(*src_casts)
        tgt = tgt.with_columns(*tgt_casts)
    return src, tgt, casts


def _dup_key_frame(src: Any, tgt: Any, keys: list[str], tgt_keys: list[str]) -> Any:
    """Key values occurring more than once in either table, with per-table occurrence counts."""
    ks = src.group_by(keys).agg(nw.len().alias(_N_SOURCE))
    kt = (
        tgt.group_by(tgt_keys)
        .agg(nw.len().alias(_N_TARGET))
        .rename({tk: k + _TGT_SUFFIX for k, tk in zip(keys, tgt_keys)})
    )
    joined = ks.join(kt, left_on=keys, right_on=[k + _TGT_SUFFIX for k in keys], how="full")
    joined = joined.with_columns(
        *[nw.coalesce(nw.col(k), nw.col(k + _TGT_SUFFIX)).alias(k) for k in keys],
        nw.col(_N_SOURCE).fill_null(0).cast(nw.Int64),
        nw.col(_N_TARGET).fill_null(0).cast(nw.Int64),
    )
    return joined.filter((nw.col(_N_SOURCE) > 1) | (nw.col(_N_TARGET) > 1)).select(
        *keys, _N_SOURCE, _N_TARGET
    )


def _join_frames(
    src: Any, tgt: Any, keys: list[str], tgt_keys: list[str], how: str = "full"
) -> Any:
    """
    Join source and target; target columns get the `_TGT_SUFFIX` suffix. Presence-flag columns
    show which side each joined row came from. Key columns are coalesced into the source names.
    """
    src = src.with_columns(nw.lit(True).alias(_IN_SOURCE))
    tgt_cols = tgt.collect_schema().names()
    tgt = tgt.rename({c: c + _TGT_SUFFIX for c in tgt_cols}).with_columns(
        nw.lit(True).alias(_IN_TARGET)
    )
    right_on = [tk + _TGT_SUFFIX for tk in tgt_keys]
    joined = src.join(tgt, left_on=keys, right_on=right_on, how=how)  # type: ignore[arg-type]
    if how == "full":
        joined = joined.with_columns(
            *[nw.coalesce(nw.col(k), nw.col(r)).alias(k) for k, r in zip(keys, right_on)]
        )
    return joined


_STRING_NORMALIZERS = ("strip", "lower", "upper", "collapse_whitespace")


def _normalized(expr: Any, ops: tuple[tuple[str, Any], ...], dtype: Any) -> Any:
    """
    Apply normalization operations to a column expression of the given dtype. String operations
    only apply to string columns and `round` only to numeric ones (others are left as they are,
    e.g. a date column that's parsed as a date from one file and read as text from another).
    """
    is_string = _is_text(dtype)
    is_numeric = _is_numeric(dtype)
    if is_string and dtype != nw.String and any(op in _STRING_NORMALIZERS for op, _ in ops):
        # (A categorical column's values are normalized as strings)
        expr = expr.cast(nw.String)
    for op, arg in ops:
        if op in _STRING_NORMALIZERS and not is_string:
            continue
        if op == "round" and not is_numeric:
            continue
        if op == "strip":
            expr = expr.str.strip_chars()
        elif op == "lower":
            expr = expr.str.to_lowercase()
        elif op == "upper":
            expr = expr.str.to_uppercase()
        elif op == "collapse_whitespace":
            expr = expr.str.replace_all(r"\s+", " ", literal=False)
        elif op == "round":
            expr = expr.round(int(arg))
    return expr


def _date_kind(frame: Any, name: str) -> str:
    """
    What a pandas column holds: "times" for a date type or a datetime type without a time zone,
    "object dates" for an `object` column with only `datetime.date` values (and maybe nulls),
    "nulls" for an `object` column without values, and "other" for the rest (and other backends).
    """
    if frame.implementation != nw.Implementation.PANDAS:
        return "other"
    import numpy as np
    import pandas as pd

    column = frame.to_native()[name]
    if isinstance(column.dtype, pd.ArrowDtype):
        # (Narwhals has no type for an Arrow `date64`)
        import pyarrow as pa

        kind = column.dtype.pyarrow_dtype
        naive = pa.types.is_timestamp(kind) and kind.tz is None
        return "times" if naive or pa.types.is_date(kind) else "other"
    if column.dtype != object:
        naive = isinstance(column.dtype, np.dtype) and column.dtype.kind == "M"
        return "times" if naive else "other"
    values = column.dropna()
    if len(values) == 0:
        return "nulls"
    # (`isinstance()` would also accept a `datetime.datetime`, which is a kind of date)
    return "object dates" if all(type(value) is datetime.date for value in values) else "other"


def _with_time_checks(frame: Any, specs: list[_ColumnSpec]) -> tuple[Any, dict[int, str]]:
    """
    For joined tables, add a Boolean column for each date or datetime column with a tolerance that a
    plain expression can't check: are the two values within it? Also returns the names of the added
    columns, by position in `specs`.
    """
    if frame.implementation == nw.Implementation.PANDAS:
        return _with_pandas_date_checks(frame, specs)
    return _with_duckdb_time_checks(frame, specs)


def _with_pandas_date_checks(frame: Any, specs: list[_ColumnSpec]) -> tuple[Any, dict[int, str]]:
    """
    The time checks for `object` columns of dates in joined pandas tables. Only the checks use
    converted values, so the columns themselves are still shown with their own values and types.
    """
    names: dict[int, str] = {}
    checks: dict[str, Any] = {}
    for i, spec in enumerate(specs):
        if not spec.object_dates:
            continue
        native = frame.to_native()
        x, y = native[spec.source], native[spec.target + _TGT_SUFFIX]
        if x.dtype != object:
            x, y = y, x
        x_valid, x_s, _ = _split_times(x)
        y_valid, y_s, y_ns = _split_times(y)

        # Is `y` from `x - atol` to `x + atol`? The seconds are only added to those of `x`, a date
        # at midnight, since the seconds of `y` can be close to the limits of 64-bit integers.
        # (`pd.Timedelta` has nanoseconds, which `datetime.timedelta` doesn't)
        atol = spec.atol
        atol_s = atol.days * 86_400 + atol.seconds
        atol_ns = atol.microseconds * 1000 + getattr(atol, "nanoseconds", 0)
        lo, hi = x_s - atol_s, x_s + atol_s
        after = (y_s >= lo) | ((y_s == lo - 1) & (y_ns >= 10**9 - atol_ns))
        before = (y_s < hi) | ((y_s == hi) & (y_ns <= atol_ns))

        name = f"__pb_w{i}"
        while name in frame.columns:
            name += "_"
        names[i] = name
        checks[name] = x_valid & y_valid & after & before
    return (nw.from_native(frame.to_native().assign(**checks)) if checks else frame), names


def _split_times(column: Any) -> tuple[Any, Any, Any]:
    """
    A pandas column of dates or times as NumPy arrays: whether each value isn't null, its whole
    seconds since 1970, and the nanoseconds after those (0 or more). One integer of nanoseconds
    can't hold all dates.
    """
    import numpy as np
    import pandas as pd

    if isinstance(column.dtype, pd.ArrowDtype):
        import pyarrow as pa

        values = pa.array(column)
        valid = values.is_valid().to_numpy(zero_copy_only=False)
        if pa.types.is_date32(values.type):
            unit, values = "D", values.cast(pa.int32())
        else:
            unit = "ms" if pa.types.is_date64(values.type) else values.type.unit
        ticks = values.cast(pa.int64()).fill_null(0).to_numpy(zero_copy_only=False)
    else:
        if column.dtype == object:
            column = column.where(column.notna(), pd.NaT).astype("datetime64[s]")
        values = column.to_numpy()
        valid, unit = ~np.isnat(values), np.datetime_data(values.dtype)[0]
        ticks = values.view("int64")
    if unit == "D":
        return valid, ticks * 86_400, np.zeros_like(ticks)
    per_second = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}[unit]
    seconds, rest = np.divmod(ticks, per_second)
    return valid, seconds, rest * (10**9 // per_second)


def _with_duckdb_time_checks(frame: Any, specs: list[_ColumnSpec]) -> tuple[Any, dict[int, str]]:
    """
    For joined tables in DuckDB (as relations or through Ibis), add a Boolean column for each date
    or datetime column that has a tolerance: are the two values within it? Also returns the names of
    the added columns, by position in `specs` (there are none for other backends).

    DuckDB subtracts two dates to a number of days, and two datetimes with a time zone to calendar
    days (so 25 hours can be '1 day' when the clocks change), and Ibis can't compare durations of
    different units. So dates are compared in whole days here, and datetimes by the time elapsed
    between them (as wide integers, since the difference may not fit in 64 bits).
    """
    kinds = (nw.Date, nw.Datetime)
    timed = {
        i: spec
        for i, spec in enumerate(specs)
        if isinstance(spec.atol, datetime.timedelta)
        and spec.source_dtype in kinds
        and spec.target_dtype in kinds
    }
    is_ibis = frame.implementation == nw.Implementation.IBIS
    if not timed or not (is_ibis or frame.implementation == nw.Implementation.DUCKDB):
        return frame, {}
    native = frame.to_native()
    if is_ibis and native.get_backend().name != "duckdb":
        return frame, {}

    # DuckDB ignores case in column names, so a new name can't differ from another only by case
    used = {c.lower() for c in native.columns}
    names: dict[int, str] = {}
    for i in timed:
        name = f"__pb_w{i}"
        while name in used:
            name += "_"
        used.add(name)
        names[i] = name

    checks: dict[str, Any] = {}
    for i, spec in timed.items():
        dtypes = (spec.source_dtype, spec.target_dtype)
        columns = (spec.source, spec.target + _TGT_SUFFIX)
        days = all(dtype == nw.Date for dtype in dtypes)
        nanoseconds = any(getattr(dtype, "time_unit", None) == "ns" for dtype in dtypes)
        has_zone = any(getattr(dtype, "time_zone", None) for dtype in dtypes)
        if days:
            limit = spec.atol // datetime.timedelta(days=1)
        else:
            limit = spec.atol // datetime.timedelta(microseconds=1) * (1000 if nanoseconds else 1)
        epoch = "epoch_ns" if nanoseconds else "epoch_us"

        if is_ibis:
            import ibis

            values = [native[c] for c in columns]
            if days:
                spread = (values[0] - values[1]).cast("int64")
            else:
                # pyrefly: ignore[no-matching-overload]  # the overloads don't cover `signature=`
                to_epoch = ibis.udf.scalar.builtin(
                    lambda value: None, name=epoch, signature=((None,), "int64")
                )
                # (a date is cast to the type of the datetime it's compared with, as DuckDB does)
                zoned = "timestamp('UTC')" if has_zone else "timestamp"
                values = [v.cast(zoned) if d == nw.Date else v for v, d in zip(values, dtypes)]
                x, y = [to_epoch(v).cast("decimal(38, 0)") for v in values]
                spread = x - y
            checks[names[i]] = spread.abs() <= ibis.literal(limit, type="decimal(38, 0)")
        else:
            values = ['"' + c.replace('"', '""') + '"' for c in columns]
            if not days:
                zoned = "TIMESTAMPTZ" if has_zone else "TIMESTAMP"
                values = [f"{v}::{zoned}" if d == nw.Date else v for v, d in zip(values, dtypes)]
                values = [f"{epoch}({v})::HUGEINT" for v in values]
            checks[names[i]] = f"abs({values[0]} - {values[1]}) <= {limit}"

    if is_ibis:
        native = native.mutate(**checks)
    else:
        native = native.project(", ".join(["*", *(f"{sql} AS {c}" for c, sql in checks.items())]))
    return nw.from_native(native), names


def _decimal_as_float(expr: Any, dtype: Any) -> Any:
    """
    An expression for an Arrow decimal as the nearest float (of the type `dtype`).

    PyArrow converts a decimal to a float with a rounding error (e.g., `0.35` to
    `0.35000000000000003`, as `35 * 0.01`), but not its text.
    """
    return expr.cast(nw.String).cast(dtype)


def _differs_expr(
    spec: _ColumnSpec,
    null_equal: bool,
    implementation: nw.Implementation,
    time_check: str | None = None,
) -> Any:
    """
    A boolean expression: do this column's values differ (for rows present on both sides)?
    `implementation` is the backend of the joined table, and `time_check` is the name of the column
    that says if two times are within the tolerance (from `_with_time_checks()`).
    """
    arrow = implementation.is_pyarrow()
    a = nw.col(spec.source)
    b = nw.col(spec.target + _TGT_SUFFIX)

    if spec.object_dates and time_check is not None:
        # (the check has the whole result, except for nulls)
        equal = nw.col(time_check)
        return ~(equal | (a.is_null() & b.is_null())) if null_equal else ~equal

    # NaN is treated as null
    if _is_float(spec.source_dtype) and spec.nan:
        a = a.fill_nan(None)
    if _is_float(spec.target_dtype) and spec.nan:
        b = b.fill_nan(None)

    s_num, t_num = _is_numeric(spec.source_dtype), _is_numeric(spec.target_dtype)
    s_tmp, t_tmp = _is_temporal(spec.source_dtype), _is_temporal(spec.target_dtype)
    comparable = (s_num and t_num) or (s_tmp and t_tmp) or (spec.source_dtype == spec.target_dtype)
    common = None
    if comparable and str(spec.source_dtype) != str(spec.target_dtype):
        if (spec.source_dtype.is_integer() and spec.target_dtype.is_integer()) or (
            isinstance(spec.source_dtype, nw.Datetime)
            and isinstance(spec.target_dtype, nw.Datetime)
        ):
            # Two integer types are compared as integers (not as floats, which make distinct
            # values over 2**53 equal), and two datetime types in one time unit and time zone (a
            # datetime with a time zone and one without are compared as text)
            common = _common_dtype(spec.source_dtype, spec.target_dtype)
            comparable = common != nw.String
    a_dtype = (common or spec.source_dtype) if comparable else nw.String
    b_dtype = (common or spec.target_dtype) if comparable else nw.String
    if not comparable:
        # e.g., a column that's a string in one table and an integer in the other
        a = a.cast(nw.String)
        b = b.cast(nw.String)
        s_num = t_num = s_tmp = t_tmp = False
    elif common is not None:
        a, b = a.cast(common), b.cast(common)

    a = _normalized(a, spec.normalize, a_dtype)
    b = _normalized(b, spec.normalize, b_dtype)

    if (arrow or implementation.is_pandas()) and (
        (a_dtype.is_decimal() and b_dtype.is_float())
        or (a_dtype.is_float() and b_dtype.is_decimal())
    ):
        x = _decimal_as_float(a, b_dtype) if a_dtype.is_decimal() else a
        y = _decimal_as_float(b, a_dtype) if b_dtype.is_decimal() else b
        equal = (x == y).fill_null(False)
    else:
        equal = (a == b).fill_null(False)
    if spec.atol is not None or spec.rtol is not None:
        if s_num and t_num:
            x, y = a, b
            narrow = (nw.Int8, nw.Int16, nw.Int32, nw.UInt8, nw.UInt16, nw.UInt32)
            if a_dtype in narrow and b_dtype in narrow:
                # The difference of two narrow integers may not fit in their type
                x, y = a.cast(nw.Int64), b.cast(nw.Int64)
            bound = nw.lit(float(spec.atol or 0.0))
            if spec.rtol:
                bound = bound + nw.lit(float(spec.rtol)) * x.abs()
            lo, hi = x, y
            if a_dtype.is_signed_integer() and b_dtype.is_signed_integer():
                # Two 64-bit integers of opposite signs can be further apart than an Int64 can
                # hold. Clipped to 2**62 - 1 either way, their difference fits, and it's only
                # changed for values further apart than that, which no smaller bound covers
                # (floats would lose the precision of large values, and PyArrow refuses to
                # cast an integer over 2**53 to a float)
                limit = 2**62 - 1
                opposite = (x < 0) != (y < 0)
                lo = nw.when(opposite).then(x.clip(-limit, limit)).otherwise(x)
                hi = nw.when(opposite).then(y.clip(-limit, limit)).otherwise(y)
            # (`|a - b|` as the larger minus the smaller, since `a - b` wraps around for unsigned
            # integers when `a < b`, and PyArrow computes both branches of a `when()`); the larger
            # and the smaller leave out a null, so a null and a value are never within the bound
            spread = nw.max_horizontal(lo, hi) - nw.min_horizontal(lo, hi)
            if (a_dtype.is_decimal() or b_dtype.is_decimal()) and (
                arrow or a_dtype.is_float() or b_dtype.is_float()
            ):
                # (PyArrow can't take the larger of a decimal and another type, or of two decimals
                # of different precision or scale. For an Arrow decimal and a float, Pandas gives
                # object columns that mix `Decimal` values and floats, which can't be subtracted.
                # Other pairs keep the form above, since Arrow refuses to subtract decimals if the
                # result could have too many digits. The decimal comes first, since Pandas 2.2 can't
                # subtract an Arrow decimal from a nullable float)
                spread = (x - y).abs() if a_dtype.is_decimal() else (y - x).abs()
            if a_dtype.is_integer() and b_dtype.is_integer():
                # (PyArrow can't compare an integer over 2**53 with the bound, a float, and a
                # spread that large is outside any smaller bound)
                spread = spread.clip(upper_bound=2**53)
            within = (spread <= bound) & ~x.is_null() & ~y.is_null()
            if spec.rtol:
                # (An infinite source value would make the bound infinite, matching any value)
                within = within & (x.abs() <= nw.lit(sys.float_info.max))
            equal = equal | within.fill_null(False)
        elif s_tmp and t_tmp and time_check is not None:
            equal = equal | nw.col(time_check).fill_null(False)
        elif s_tmp and t_tmp and isinstance(spec.atol, datetime.timedelta):
            td = nw.lit(spec.atol)
            equal = equal | (((a - b) <= td) & ((b - a) <= td)).fill_null(False)
    if null_equal:
        equal = equal | (a.is_null() & b.is_null())
    return ~equal


def _schema_diff(
    src_schema: dict[str, Any],
    tgt_schema: dict[str, Any],
    column_map: dict[str, str],
    scope: list[str] | None,
) -> SchemaDiff:
    src_cols = [c for c in src_schema if scope is None or c in scope]
    mapped_tgt = {column_map.get(c, c) for c in src_cols}
    if scope is None:
        tgt_cols = list(tgt_schema)
    else:
        tgt_cols = [c for c in tgt_schema if c in mapped_tgt]

    only_s = [c for c in src_cols if column_map.get(c, c) not in tgt_schema]
    only_t = [c for c in tgt_cols if c not in mapped_tgt]

    dtype_changed = []
    for c in src_cols:
        t = column_map.get(c, c)
        if t in tgt_schema and str(src_schema[c]) != str(tgt_schema[t]):
            dtype_changed.append((c, str(src_schema[c]), str(tgt_schema[t])))

    renamed = [(s, t) for s, t in column_map.items() if s != t and (scope is None or s in scope)]

    case_only = []
    lower_t = {c.lower(): c for c in only_t}
    for c in only_s:
        if c.lower() in lower_t:
            case_only.append((c, lower_t[c.lower()]))

    shared_src_order = [
        column_map.get(c, c) for c in src_cols if column_map.get(c, c) in tgt_schema
    ]
    shared_tgt_order = [c for c in tgt_cols if c in set(shared_src_order)]
    reordered = shared_src_order != shared_tgt_order

    return SchemaDiff(
        only_in_source=only_s,
        only_in_target=only_t,
        dtype_changed=dtype_changed,
        renamed=renamed,
        case_only=case_only,
        reordered=reordered,
    )


def _parse_duration(value: Any) -> datetime.timedelta:
    if isinstance(value, datetime.timedelta):
        if value < datetime.timedelta(0):
            raise ValueError(f"A tolerance can't be negative, but it's {value!r}.")
        return value
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(us|ms|s|m|h|d|w)\s*", str(value))
    if not match:
        raise ValueError(
            f"Can't interpret {value!r} as a duration. Use a `datetime.timedelta` or a string "
            "like '1s', '500ms', '2m', '1h', or '1d'."
        )
    amount, unit = float(match.group(1)), match.group(2)
    return datetime.timedelta(**{_DURATION_UNITS[unit]: amount})


def _parse_tol_value(value: Any) -> tuple[Any, float | None]:
    """Parse one tolerance spec into `(atol, rtol)`; `atol` may be a timedelta."""
    if isinstance(value, dict):
        unknown = set(value) - {"atol", "rtol"}
        if unknown:
            raise ValueError(f"Unknown tolerance option(s): {sorted(unknown)}.")
        atol = value.get("atol")
        rtol = value.get("rtol")
        if atol is not None and _is_number(atol):
            atol = _tolerance_number(atol, "atol")
        elif atol is not None:
            atol = _parse_duration(atol)
        if rtol is not None:
            if isinstance(atol, datetime.timedelta):
                raise ValueError(
                    "A duration tolerance can't have an `rtol` (a relative tolerance is for "
                    "numbers)."
                )
            if not _is_number(rtol):
                raise ValueError(f"`rtol` must be a number, not {rtol!r}.")
            rtol = _tolerance_number(rtol, "rtol")
        return atol, rtol
    if isinstance(value, bool):
        raise ValueError("A tolerance must be a number, a duration, or a dict.")
    if _is_number(value):
        return _tolerance_number(value, "tolerance"), None
    return _parse_duration(value), None


def _is_number(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _tolerance_number(value: Any, name: str) -> float:
    value = float(value)
    if math.isnan(value) or value < 0:
        raise ValueError(f"A tolerance can't be negative or NaN, but `{name}` is {value!r}.")
    return value


def _parse_tolerance(tolerance: Any) -> dict[str, tuple[Any, float | None]]:
    """
    Parse `tolerance=` into a mapping of column -> `(atol, rtol)`. The key `"*"` holds a
    table-wide tolerance (a number applies to numeric columns, a duration to date and time ones).
    """
    if tolerance is None:
        return {}
    if isinstance(tolerance, dict) and tolerance and set(tolerance) <= {"atol", "rtol"}:
        return {"*": _parse_tol_value(tolerance)}
    if isinstance(tolerance, dict):
        return {col: _parse_tol_value(v) for col, v in tolerance.items()}
    return {"*": _parse_tol_value(tolerance)}


def _parse_normalize(normalize: dict[str, Any] | None) -> dict[str, list[tuple[str, Any]]]:
    if not normalize:
        return {}
    out: dict[str, list[tuple[str, Any]]] = {}
    for col, ops in normalize.items():
        if isinstance(ops, (str, dict)):
            ops = [ops]
        parsed: list[tuple[str, Any]] = []
        for op in ops:
            if isinstance(op, dict):
                for name, arg in op.items():
                    parsed.append((name, arg))
            elif isinstance(op, (tuple, list)):
                parsed.append((op[0], op[1] if len(op) > 1 else None))
            else:
                parsed.append((op, None))
        for name, arg in parsed:
            if name not in _NORMALIZERS:
                raise ValueError(
                    f"Unknown normalization {name!r} for column {col!r}. Use one of "
                    f"{list(_NORMALIZERS)}."
                )
            if name == "round" and (
                isinstance(arg, bool) or not isinstance(arg, numbers.Integral) or arg < 0
            ):
                raise ValueError(
                    "The 'round' normalization needs a number of digits (a whole number, 0 or "
                    f"more), e.g. {{'round': 2}}, not {arg!r}."
                )
        out[col] = parsed
    return out
