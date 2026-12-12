# Validate.col\_vals\_decreasing()

Are column data decreasing by row?

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L11477-L11728)

```python
Validate.col_vals_decreasing(
    columns,
    allow_stationary=False,
    increasing_tol=None,
    na_pass=False,
    order_by=None,
    missing=None,
    pre=None,
    segments=None,
    thresholds=None,
    actions=None,
    brief=None,
    active=True,
    dimension=None,
)
```

The `col_vals_decreasing()` validation method checks whether column values in a table are
decreasing when moving down a table. The column can be numeric or hold dates, datetimes, or
durations; for any other column (e.g., a string column) the step is marked as having an
evaluation error. There are options for allowing missing values in the target column,
allowing stationary phases (where consecutive values don't change), and even one for
allowing increasing movements up to a certain threshold. This validation will operate over
the number of test units that is equal to the number of rows in the table (determined after
any `pre=` mutation has been applied).

## Parameters

::: {.definition-list}

* `columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals`
  - A single column or a list of columns to validate. Can also use
    [`col()`](col.md#pointblank.col) with column selectors to specify one or more columns. If
    multiple columns are supplied or resolved, there will be a separate validation step
    generated for each column. A field of a struct column is given by its path (e.g.,
    `"address.country"`), and the lengths of a list column by
    [`list_len()`](list_len.md#pointblank.list_len).
* `allow_stationary: bool = False`
  - An option to allow pauses in decreasing values. For example, if the values for the test
    units are `[88, 85, 85, 82, 80]` then the third unit (`85`, appearing a second time)
    would be marked as failing when `allow_stationary` is `False`. Using
    `allow_stationary=True` will result in all the test units in `[88, 85, 85, 82, 80]` to
    be marked as passing.
* `increasing_tol: float | None = None`
  - An optional threshold value that allows for movement of numerical values in the positive
    direction. By default this is `None` but using a numerical value will set the absolute
    threshold of positive travel allowed across numerical test units. Note that setting a
    value here also has the effect of setting `allow_stationary` to `True`. It needs a
    numeric column: with a date, datetime, or duration column, the step is marked as having
    an evaluation error.
* `na_pass: bool = False`
  - Should any encountered None, NA, or Null values be considered as passing test units? By
    default, this is `False`. Set to `True` to pass test units with missing values. A `NaN`
    in a float column also counts as missing on every backend.
* `order_by: str | list[str] | None = None`
  - The column (or list of columns) that puts the rows in order before the values are
    compared, in ascending order. If `None` (the default), the table's own row order is
    used. Tables without an inherent row order (e.g., database tables, Ibis tables, or
    PySpark DataFrames) need `order_by=`. See the *Row Order and Missing Values* section.
* `missing: MissingSpec | None = None`
  - An optional [`MissingSpec`](MissingSpec.md#pointblank.MissingSpec) declaring the codes that stand in
    for missing values in the column (such as `-99` for a survey question that was refused).
    Rows holding one of these codes are excluded from the check (they count as passing test
    units) and, like missing values, don't break the sequence, so only the real values are
    validated, and a note in the validation report lists the codes. By default a
    [MissingSpec](MissingSpec.md#pointblank.MissingSpec) also treats nulls as missing, so nulls pass whatever the value of
    `na_pass=`. Create it with `null_is_missing=False` to leave nulls to `na_pass=`.
* `pre: Callable | None = None`
  - An optional preprocessing function or lambda to apply to the data table during
    interrogation. This function should take a table as input and return a modified table.
    Have a look at the *Preprocessing* section for more information on how to use this
    argument.
* `segments: SegmentSpec | None = None`
  - An optional directive on segmentation, which serves to split a validation step into
    multiple (one step per segment). Can be a single column name, a tuple that specifies a
    column name and its corresponding values to segment on, or a combination of both
    (provided as a list). Read the *Segmentation* section for usage information.
* `thresholds: int | float | bool | tuple | dict | Thresholds | None = None`
  - Set threshold failure levels for reporting and reacting to exceedences of the levels.
    The thresholds are set at the step level and will override any global thresholds set in
    `Validate(thresholds=...)`. The default is `None`, which means that no thresholds will
    be set locally and global thresholds (if any) will take effect. Look at the *Thresholds*
    section for information on how to set threshold levels.
* `actions: Actions | None = None`
  - Optional actions to take when the validation step(s) meets or exceeds any set threshold
    levels. If provided, the [`Actions`](Actions.md#pointblank.Actions) class should be used to
    define the actions.
* `brief: str | bool | None = None`
  - An optional brief description of the validation step that will be displayed in the
    reporting table. You can use the templating elements like `"{step}"` to insert
    the step number, or `"{auto}"` to include an automatically generated brief. If `True`
    the entire brief will be automatically generated. If `None` (the default) then there
    won't be a brief.
* `active: bool | Callable = True`
  - A boolean value or callable that determines whether the validation step should be
    active. Using `False` will make the validation step inactive (still reporting its
    presence and keeping indexes for the steps unchanged). A callable can also be
    provided; it will receive the data table as its single argument and must return a
    boolean value. The callable is evaluated *before* any `pre=` processing. Inspection
    functions like [`has_columns()`](has_columns.md#pointblank.has_columns) and
    [`has_rows()`](has_rows.md#pointblank.has_rows) can be used here to conditionally activate a step
    based on properties of the target table.
* `dimension: str | None = None`
  - An optional data quality dimension to categorize this validation step for health
    scoring. One of `"completeness"`, `"validity"`, `"uniqueness"`, `"consistency"`,
    `"timeliness"`, or `"volume"` (or any custom string). If `None` (the default), the
    dimension is inferred automatically from the assertion type. This label appears in the
    validation report and feeds the overall and per-dimension health scores.

:::

## Returns

::: {.definition-list}

* `Validate`
  - The [Validate](Validate.md#pointblank.Validate) object with the added validation step.

:::

## Row Order And Missing Values

Each value is compared with the value before it, so the rows need an order. Polars and
pandas DataFrames (and Polars LazyFrames) have one, which is used unless `order_by=` is
given. Database tables, Ibis tables, and PySpark DataFrames have no inherent row order, so
`order_by=` is needed for them; without it, the step is marked as having an evaluation
error. The results are reported against the table's own rows either way. If the
`order_by=` columns have ties, the order of the tied rows (and so the result) may vary.

A missing value fails unless `na_pass=True`, and it doesn't break the sequence: the next
non-missing value is compared with the last non-missing value before it. For example, with
`[1, 2, None, 5]` the `5` is compared with the `2`. The first non-missing value has nothing
to be compared with, so it always passes. The codes of a `missing=` [MissingSpec](MissingSpec.md#pointblank.MissingSpec) are
skipped in the same way: with `-99` as a code, `[5, 3, -99, 4]` fails the `4`, since it's
compared with the `3`.

## Examples

For the examples here, we'll use a simple Polars DataFrame with a numeric column (`a`). The
table is shown below:

```{.python .cell-code}
import pointblank as pb
import polars as pl

tbl = pl.DataFrame(
    {
        "a": [6, 5, 4, 3, 2, 1],
        "b": [5, 4, 4, 3, 2, 1],
        "c": [5, 4, 5, 3, 2, 1],
    }
)

pb.preview(tbl)
```

*\[Rich HTML output --- view on the documentation site\]*

Let's validate that values in column `a` are decreasing. We'll determine if this validation
had any failing test units (there are six test units, one for each row).

```{.python .cell-code}
validation = (
    pb.Validate(data=tbl)
    .col_vals_decreasing(columns="a")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The validation passed as all values in column `a` are decreasing. Now let's check column
`b` which has a stationary value:

```{.python .cell-code}
validation = (
    pb.Validate(data=tbl)
    .col_vals_decreasing(columns="b")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

This validation fails at the third row because the value `4` is repeated. If we want to
allow stationary values, we can use `allow_stationary=True`:

```{.python .cell-code}
validation = (
    pb.Validate(data=tbl)
    .col_vals_decreasing(columns="b", allow_stationary=True)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

With `allow_stationary=True`, the repeated `4` counts as a passing value, so all six test
units pass. Column `c`, where the value rises from `4` to `5`, would still fail with this
setting; only the `increasing_tol=` parameter can allow rises like that.
