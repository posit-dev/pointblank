from __future__ import annotations

import functools
import json
from typing import Any, Callable

import narwhals as nw

__all__ = [
    "row_preserving",
    "where",
]

# The column that numbers the rows of the target table for a `row_preserving()` function, so that
# the rows it returns can be matched to the rows of the target table
_ROW_INDEX = "pb_index_"


class _RowPreservingFunction:
    __wrapped__: Any
    """
    A `pre=` function marked as keeping the table's rows (see `row_preserving()`).

    It's a callable object rather than a closure so that it can be pickled when the function it
    wraps can be. It looks like the wrapped function to `inspect` (`__wrapped__`, `__name__`,
    etc.), so that its signature (a `dfn` parameter) and its source code are those of the function.
    """

    def __init__(self, fn: Callable) -> None:
        functools.update_wrapper(self, fn)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.__wrapped__(*args, **kwargs)

    def __repr__(self) -> str:
        return f"row_preserving({self.__wrapped__!r})"


class _RowPreservingError(ValueError):
    """Raised when a `row_preserving()` function didn't keep the table's rows."""


def row_preserving(fn: Callable) -> Callable:
    """
    Mark a `pre=` function as one that keeps the rows of the table.

    Validation methods have a `pre=` argument for a function that changes the table before a
    step checks it. Such a function can do anything to the table (e.g., aggregate it, or join
    another table to it), so Pointblank can't match the rows that a step with `pre=` checked to the
    rows of the target table. Because of this, steps with `pre=` are left out of
    [`get_row_flags()`](`pointblank.Validate.get_row_flags`) and
    [`get_sundered_data()`](`pointblank.Validate.get_sundered_data`). Wrapping the function in
    `row_preserving()` says that it only filters, reorders, or changes the values of rows, so that
    its step can be used there too.

    For a marked function, Pointblank adds a column called `pb_index_` (the row number) to the
    table before calling the function, and uses it to match the rows the function returns to the
    rows of the target table. The function must keep this column (if it selects columns, include
    `pb_index_` among them) and must not change its values. Each row of its result must come from
    a different row of the table, so the function can't aggregate rows, join a table that repeats
    rows, or combine the table with itself. If its result is missing the `pb_index_` column, or has
    repeated or unknown values in it, interrogation raises an error naming the step. These checks
    can't tell a filter from an aggregation that keeps one of each group's rows, along with its
    `pb_index_` value (e.g., taking the first row of each group), so only mark functions that keep
    the rows. Rows that the function filters out weren't checked by the step, so they don't count
    as failing it.

    A filter written as a SQL condition with [`where()`](`pointblank.where`) doesn't need to be
    marked, since it always keeps the rows.

    Parameters
    ----------
    fn
        The function to mark: a function or lambda taking a table and returning a table, as for
        `pre=`. A function with a parameter named `dfn` is given a Narwhals DataFrame, as with any
        `pre=` function.

    Returns
    -------
    Callable
        The function, marked as keeping the rows of the table. It behaves just like `fn`.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_header=False, report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Let's validate the order amounts in a table, checking only the orders that were paid. The
    `pre=` function filters the table to those rows, and `row_preserving()` marks it as one that
    keeps the table's rows (it only removes some of them).

    ```{python}
    import pointblank as pb
    import polars as pl

    orders = pl.DataFrame(
        {
            "order_id": [1, 2, 3, 4],
            "amount": [25.0, -5.0, -10.0, 40.0],
            "status": ["paid", "paid", "open", "paid"],
        }
    )

    validation = (
        pb.Validate(data=orders)
        .col_vals_gt(
            columns="amount",
            value=0,
            pre=pb.row_preserving(lambda df: df.filter(pl.col("status") == "paid")),
        )
        .interrogate()
    )

    pb.preview(validation.get_row_flags())
    ```

    The step checked the three paid orders and order `2` failed it. Order `3` also has a negative
    amount, but it wasn't checked (the `pre=` function filtered it out), so it isn't flagged. Without
    `row_preserving()`, the step would have no flag column at all.

    See Also
    --------
    Validate.get_row_flags : Get which steps each row failed, as columns added to the table.
    Validate.get_sundered_data : Split the table into the rows that passed and failed the steps.
    where : Keep the rows of the table where a SQL condition is true, as a `pre=` function.
    """
    if not callable(fn):
        raise TypeError(
            f"`row_preserving()` needs a function to mark, got {type(fn).__name__} instead."
        )
    if isinstance(fn, _RowPreservingFunction):
        return fn
    return _RowPreservingFunction(fn)


class _SqlFilter:
    """
    A `pre=` function that keeps the rows of a table where a SQL condition is true (see `where()`).

    It's a callable object rather than a closure so that it can be pickled, compared, and written
    out exactly (as `pb.where("...")`) by `to_code()`, `to_yaml()`, and results files.
    """

    __slots__ = ("condition",)

    def __init__(self, condition: str) -> None:
        self.condition = condition

    def __call__(self, tbl: Any) -> Any:
        from pointblank._interrogation import _filter_by_sql_condition

        return _filter_by_sql_condition(tbl, condition=self.condition)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _SqlFilter) and other.condition == self.condition

    def __hash__(self) -> int:
        return hash((_SqlFilter, self.condition))

    def __repr__(self) -> str:
        return self._to_code()

    def __getstate__(self) -> str:
        return self.condition

    def __setstate__(self, state: str) -> None:
        self.condition = state

    def _to_code(self) -> str:
        # (JSON strings are Python strings, and the declarative YAML subset reads them too)
        return f"pb.where({json.dumps(self.condition, ensure_ascii=False)})"


def where(condition: str) -> Callable:
    """
    Keep the rows of the table where a SQL condition is true, as a `pre=` function.

    Validation methods have a `pre=` argument for a function that changes the table before a
    step checks it. `where()` makes one that filters the table with a SQL condition, so that a
    step checks only the rows it's meant for (e.g., the amounts of paid orders with
    `pre=pb.where("status = 'paid'")`). It works with every validation method.

    The condition is written as in [`Validate.col_vals_sql()`](`pointblank.Validate.col_vals_sql`):
    it's what would go after `WHERE` in a query, in the SQL of the table's backend (Polars SQL for
    Polars DataFrames and LazyFrames and for pyarrow tables, the database's SQL for Ibis tables,
    and Spark SQL for PySpark DataFrames). A row is kept when the condition is true for it, and
    left out when it's false or `NULL` (as in `WHERE`). A pandas DataFrame isn't supported.

    Unlike other `pre=` functions, a `where()` filter keeps the table's rows, so its steps can be
    used in [`get_row_flags()`](`pointblank.Validate.get_row_flags`) and
    [`get_sundered_data()`](`pointblank.Validate.get_sundered_data`) without
    [`row_preserving()`](`pointblank.row_preserving`). Rows that it leaves out weren't checked by
    the step, so they don't count as failing it. And since the condition is a string, the filter
    is written out exactly by [`Validate.to_code()`](`pointblank.Validate.to_code`) and
    [`Validate.to_yaml()`](`pointblank.Validate.to_yaml`), and a YAML configuration can use it
    (`pre: pb.where("status = 'paid'")`) without `allow_python=True`.

    The condition must be a single expression on the values of a row, as for `col_vals_sql()`:
    text after it, a `;`, an unmatched parenthesis, a subquery, or (except for Polars) an
    aggregate outside a window is an evaluation error. A condition that can't be evaluated (e.g.,
    one with a column that isn't in the table) marks the step as having an evaluation error, with
    a note that explains why, and the other steps are still interrogated.

    Parameters
    ----------
    condition
        A SQL condition on the columns of the table (e.g., `"status = 'paid'"` or
        `"age >= 18 AND country IN ('CA', 'US')"`). The rows where it's true are kept.

    Returns
    -------
    Callable
        A function that filters a table with the condition, for the `pre=` argument of a
        validation method. Called on a table (outside of a validation), it returns the filtered
        table.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_header=False, report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Let's validate the order amounts in a table, checking only the orders that were paid. The
    `pre=` argument of the step gets a `where()` filter for those rows.

    ```{python}
    import pointblank as pb
    import polars as pl

    orders = pl.DataFrame(
        {
            "order_id": [1, 2, 3, 4],
            "amount": [25.0, -5.0, -10.0, 40.0],
            "status": ["paid", "paid", "open", "paid"],
        }
    )

    validation = (
        pb.Validate(data=orders)
        .col_vals_gt(columns="amount", value=0, pre=pb.where("status = 'paid'"))
        .interrogate()
    )

    validation
    ```

    The step checked the three paid orders (the note in the report gives the condition and the
    rows that were kept), and order `2` failed it. Order `3` also has a negative amount, but it
    isn't a paid order, so it wasn't checked. The rows that the step checked can be matched to
    the rows of the table, so it has a flag column in the table from `get_row_flags()`:

    ```{python}
    pb.preview(validation.get_row_flags())
    ```

    Only order `2` is flagged. The filter is also written out as it is in the code for the
    validation plan, so the step can be shared or kept in a YAML file with its filter:

    ```{python}
    print(validation.to_yaml())
    ```

    The `pre:` line of the YAML is read back as the same filter by `yaml_interrogate()`, without
    needing `allow_python=True`.

    See Also
    --------
    Validate.col_vals_sql : Check that each row meets a SQL condition.
    row_preserving : Mark a `pre=` function as one that keeps the rows of the table.
    """
    if not isinstance(condition, str):
        raise TypeError(
            f"`where()` needs a SQL condition as a string, got {type(condition).__name__} instead."
        )
    if not condition.strip():
        raise ValueError("`where()` needs a SQL condition, but the string given is empty.")
    return _SqlFilter(condition)


def _is_sql_filter(pre: Any) -> bool:
    """Check whether a `pre=` function is a `where()` filter."""
    return isinstance(pre, _SqlFilter)


def _is_row_preserving(pre: Any) -> bool:
    """
    Check whether a `pre=` function keeps the rows of the table: one marked with
    `row_preserving()`, or a `where()` filter.
    """
    return isinstance(pre, (_RowPreservingFunction, _SqlFilter))


def _check_row_preserving_result(tbl: Any, n_rows: int, step: int | None) -> None:
    """
    Check that the result of a `row_preserving()` function kept the rows of the table.

    The `pb_index_` column numbered the `n_rows` rows of the table given to the function, so the
    result must have that column, as integers with no missing or repeated values, each the number
    of a row of the table.
    """
    tbl_nw = nw.from_native(tbl)
    schema = tbl_nw.collect_schema()

    def error(problem: str) -> _RowPreservingError:
        return _RowPreservingError(
            f"The `pre=` function of step {step} is marked with `pb.row_preserving()`, but {problem}. "
            "A row-preserving function can filter, reorder, and change the values of rows, but it "
            f"must keep the `{_ROW_INDEX}` column that Pointblank adds to the table, and each row "
            "it returns must come from a different row of the table (so it can't aggregate rows, "
            "or join or concatenate tables that repeat rows)."
        )

    if _ROW_INDEX not in schema.names():
        raise error(f"the table it returned has no `{_ROW_INDEX}` column")
    if not schema[_ROW_INDEX].is_integer():
        raise error(f"it changed the `{_ROW_INDEX}` column to {schema[_ROW_INDEX]}")

    index = nw.col(_ROW_INDEX)
    stats = tbl_nw.select(
        n_values=index.count(),
        n_missing=index.null_count(),
        n_unique=index.n_unique(),
        min_value=index.min(),
        max_value=index.max(),
    )
    if isinstance(stats, nw.LazyFrame):
        stats = stats.collect()
    stats = stats.rows(named=True)[0]

    if stats["n_missing"]:
        raise error(f"the `{_ROW_INDEX}` column it returned has missing values")
    if stats["n_values"] == 0:
        return
    if stats["n_unique"] != stats["n_values"]:
        raise error(f"the `{_ROW_INDEX}` column it returned has repeated values")
    if stats["min_value"] < 0 or stats["max_value"] >= n_rows:
        raise error(f"the `{_ROW_INDEX}` column it returned has values that aren't row numbers")
