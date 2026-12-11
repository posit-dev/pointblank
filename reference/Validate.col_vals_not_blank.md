# Validate.col\_vals\_not\_blank()

Validate whether values in a column are not blank strings.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L13138-L13424)

```python
Validate.col_vals_not_blank(
    columns,
    na_pass=False,
    pre=None,
    segments=None,
    thresholds=None,
    actions=None,
    brief=None,
    active=True,
    dimension=None,
)
```

The `col_vals_not_blank()` validation method checks whether the values in a string column
are not blank: not the empty string, nor a string of only whitespace (such as `"   "` or
`"\t"`). This validation will operate over the number of test units that is equal to the
number of rows in the table (determined after any `pre=` mutation has been applied).

In data read from CSV files, spreadsheets, web forms, and fixed-width exports, a missing
value is often a blank string rather than a null, so a required field can pass
[`col_vals_not_null()`](Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null) with nothing in it. A
null value fails `col_vals_not_blank()` too, unless `na_pass=True` is set, so one step
checks that a required text field has something in it. For the inverse (a column that
should be left blank), use [`col_vals_blank()`](Validate.col_vals_blank.md#pointblank.Validate.col_vals_blank).

## Parameters

::: {.definition-list}

* `columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals`
  - A single column or a list of columns to validate. Can also use
    [`col()`](col.md#pointblank.col) with column selectors to specify one or more columns. If
    multiple columns are supplied or resolved, there will be a separate validation step
    generated for each column. A field of a struct column is given by its path (e.g.,
    `"address.city"`), and the elements of a list column by
    [`elements()`](elements.md#pointblank.elements) (e.g., `pb.elements("tags")`).
* `na_pass: bool = False`
  - Should any encountered None, NA, or Null values be considered as passing test units? By
    default, this is `False`. Set to `True` to check only the strings that are there.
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

## What Counts As Blank

A value is blank when it's the empty string (`""`) or a string of only whitespace
characters: the characters with the Unicode `White_Space` property. These are the space,
the control characters `\t`, `\n`, `\v`, `\f`, and `\r`, the next-line character
(NEL), the line and paragraph separators, the no-break space, the ideographic space, and
the other Unicode space separators. The zero-width space and the byte-order mark aren't
whitespace in Unicode, so a string of them isn't blank.

The step looks for these characters with a regular expression that lists each of them, so
they're the same on every backend (Polars, pandas, PyArrow, PySpark, and the Ibis
backends), whatever the backend's own `trim()` or `\s` matches. A null value
isn't blank, and neither is a value in a pandas `object` column that isn't a string. A
column that isn't a string column (Categorical and string-view columns are strings) can't
be checked, and the step is an evaluation error with a note in the report.

## Preprocessing

The `pre=` argument allows for a preprocessing function or lambda to be applied to the data
table during interrogation. This function should take a table as input and return a modified
table. This is useful for performing any necessary transformations or filtering on the data
before the validation step is applied.

The preprocessing function can be any callable that takes a table as input and returns a
modified table. For example, you could use a lambda function to filter the table based on
certain criteria or to apply a transformation to the data. Note that you can refer to
a column via `columns=` that is expected to be present in the transformed table, but may not
exist in the table before preprocessing. Regarding the lifetime of the transformed table, it
only exists during the validation step and is not stored in the [Validate](Validate.md#pointblank.Validate) object or used in
subsequent validation steps.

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

For the examples here, we'll use a simple Polars DataFrame with a column of names, some of
which are blank or missing. The table is shown below:

```{.python .cell-code}
import pointblank as pb
import polars as pl

tbl = pl.DataFrame(
    {
        "id": [1, 2, 3, 4, 5],
        "name": ["Ana", "", "Ben", "   ", None],
    }
)

pb.preview(tbl)
```

*\[Rich HTML output --- view on the documentation site\]*

Let's validate that none of the values in the `name` column are blank. There are five test
units, one for each row.

```{.python .cell-code}
validation = (
    pb.Validate(data=tbl)
    .col_vals_not_blank(columns="name")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The validation table reports three failing test units: the empty string, the string of
spaces, and the null value. A null can be allowed with `na_pass=True`, so that only the
strings that are there are checked.

```{.python .cell-code}
validation = (
    pb.Validate(data=tbl)
    .col_vals_not_blank(columns="name", na_pass=True)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Now there are two failing test units, the rows with the blank strings.
