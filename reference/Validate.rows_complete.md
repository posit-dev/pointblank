# Validate.rows\_complete()

Validate whether row data are complete by having no missing values.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L16274-L16570)

```python
Validate.rows_complete(
    columns_subset=None,
    blank_is_null=False,
    pre=None,
    segments=None,
    thresholds=None,
    actions=None,
    brief=None,
    active=True,
    dimension=None,
)
```

The `rows_complete()` method checks whether rows in the table are complete. Completeness
of a row means that there are no missing values within the row. This validation will operate
over the number of test units that is equal to the number of rows in the table (determined
after any `pre=` mutation has been applied). A subset of columns can be specified for the
completeness check. If no subset is provided, all columns in the table will be used. A `NaN`
in a float column counts as a missing value on every backend.

## Parameters

::: {.definition-list}

* `columns_subset: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals | None = None`
  - A single column or a list of columns to use as a subset for the completeness check. If
    `None` (the default), then all columns in the table will be used. A column selector
    (e.g., [`starts_with()`](starts_with.md#pointblank.starts_with)) can be used too, and the columns it
    selects are checked together in a single validation step.
* `blank_is_null: bool = False`
  - Should a blank string (the empty string, or a string of only whitespace, as in
    [`col_vals_not_blank()`](Validate.col_vals_not_blank.md#pointblank.Validate.col_vals_not_blank)) make a row
    incomplete, as a null does? Data read from CSV files, spreadsheets, and web forms often
    has a blank string where a value is missing. Only string columns have blank values; the
    other columns are checked for nulls. With `True`, the report's VALUES cell says
    `blank = null`. Default is `False`.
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
  - Optional actions to take when the validation step meets or exceeds any set threshold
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

## Preprocessing

The `pre=` argument allows for a preprocessing function or lambda to be applied to the data
table during interrogation. This function should take a table as input and return a modified
table. This is useful for performing any necessary transformations or filtering on the data
before the validation step is applied.

The preprocessing function can be any callable that takes a table as input and returns a
modified table. For example, you could use a lambda function to filter the table based on
certain criteria or to apply a transformation to the data. Note that you can refer to
columns via `columns_subset=` that are expected to be present in the transformed table, but
may not exist in the table before preprocessing. Regarding the lifetime of the transformed
table, it only exists during the validation step and is not stored in the [Validate](Validate.md#pointblank.Validate) object
or used in subsequent validation steps.

## Segmentation

The `segments=` argument allows for the segmentation of a validation step into multiple
segments. This is useful for applying the same validation step to different subsets of the
data. The segmentation can be done based on a single column or specific fields within a
column.

Providing a single column name will result in a separate validation step for each unique
value in that column. For example, if you have a column called `"region"` with values
`"North"`, `"South"`, and `"East"`, the validation step will be applied separately to each
region.

Alternatively, you can provide a tuple that specifies a column name and its corresponding
values to segment on. For example, if you have a column called `"date"` and you want to
segment on only specific dates, you can provide a tuple like
`("date", ["2023-01-01", "2023-01-02"])`. Any other values in the column will be disregarded
(i.e., no validation steps will be created for them).

A list with a combination of column names and tuples can be provided as well. This allows
for more complex segmentation scenarios. The following inputs are both valid:

```
# Segments from all unique values in the `region` column
# and specific dates in the `date` column
segments=["region", ("date", ["2023-01-01", "2023-01-02"])]

# Segments from all unique values in the `region` and `date` columns
segments=["region", "date"]
```

The segmentation is performed during interrogation, and the resulting validation steps will
be numbered sequentially. Each segment will have its own validation step, and the results
will be reported separately. This allows for a more granular analysis of the data and helps
identify issues within specific segments. If no segments are found (e.g., the table has no
rows), a single step is kept with a note explaining why, so the steps after it keep their
numbers.

Importantly, the segmentation process will be performed after any preprocessing of the data
table. Because of this, one can conceivably use the `pre=` argument to generate a column
that can be used for segmentation. For example, you could create a new column called
`"segment"` through use of `pre=` and then use that column for segmentation.

## Thresholds

The `thresholds=` parameter is used to set the failure-condition levels for the validation
step. If they are set here at the step level, these thresholds will override any thresholds
set at the global level in `Validate(thresholds=...)`.

There are three threshold levels: 'warning', 'error', and 'critical'. The threshold values
can either be set as a proportion failing of all test units (a value between `0` to `1`),
or, the absolute number of failing test units (as integer that's `1` or greater).

Thresholds can be defined using one of these input schemes:

1.  use the [`Thresholds`](Thresholds.md#pointblank.Thresholds) class (the most direct way to create
    thresholds)
2.  provide a tuple of 1-3 values, where position `0` is the 'warning' level, position `1` is
    the 'error' level, and position `2` is the 'critical' level
3.  create a dictionary of 1-3 value entries; the valid keys: are 'warning', 'error', and
    'critical'
4.  a single integer/float value denoting absolute number or fraction of failing test units
    for the 'warning' level only

If the number of failing test units exceeds set thresholds, the validation step will be
marked as 'warning', 'error', or 'critical'. All of the threshold levels don't need to be
set, you're free to set any combination of them.

Aside from reporting failure conditions, thresholds can be used to determine the actions to
take for each level of failure (using the `actions=` parameter).

## Examples

For the examples here, we'll use a simple Polars DataFrame with three string columns
(`col_1`, `col_2`, and `col_3`). The table is shown below:

```{.python .cell-code}
import pointblank as pb
import polars as pl

tbl = pl.DataFrame(
    {
        "col_1": ["a", None, "c", "d"],
        "col_2": ["a", "a", "c", None],
        "col_3": ["a", "a", "d", None],
    }
)

pb.preview(tbl)
```

*\[Rich HTML output --- view on the documentation site\]*

Let's validate that the rows in the table are complete with `rows_complete()`. We'll
determine if this validation had any failing test units (there are four test units, one for
each row). A failing test units means that a given row is not complete (i.e., has at least
one missing value).

```{.python .cell-code}
validation = (
    pb.Validate(data=tbl)
    .rows_complete()
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

From this validation table we see that there are two failing test units. This is because
two rows in the table have at least one missing value (the second row and the last row).

We can also use a subset of columns to determine completeness. Let's specify the subset
using columns `col_2` and `col_3` for the next validation.

```{.python .cell-code}
validation = (
    pb.Validate(data=tbl)
    .rows_complete(columns_subset=["col_2", "col_3"])
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The validation table reports a single failing test units. The last row contains missing
values in both the `col_2` and `col_3` columns.

A blank string isn't a null, so it doesn't make a row incomplete unless
`blank_is_null=True`. Here's a table of contact details where some values were left blank:

```{.python .cell-code}
contacts = pl.DataFrame(
    {
        "name": ["Ana", "Ben", "  ", "Dee"],
        "email": ["ana@example.com", "", "cy@example.com", None],
    }
)

validation = (
    pb.Validate(data=contacts)
    .rows_complete()
    .rows_complete(blank_is_null=True)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Step 1 finds one incomplete row, the one with a null `email`. Step 2 also counts the empty
`email` and the `name` of only spaces as missing, so three of the four rows are incomplete,
and its VALUES cell says `blank = null`.
