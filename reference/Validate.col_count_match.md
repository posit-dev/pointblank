# Validate.col\_count\_match()

Validate whether the column count of the table matches a specified count.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L20122-L20317)

```python
Validate.col_count_match(
    count,
    inverse=False,
    pre=None,
    thresholds=None,
    actions=None,
    brief=None,
    active=True,
    dimension=None,
)
```

The `col_count_match()` method checks whether the column count of the target table matches a
specified count. This validation will operate over a single test unit, which is whether the
column count matches the specified count.

We also have the option to invert the validation step by setting `inverse=True`. This will
make the expectation that column row count of the target table *does not* match the
specified count.

## Parameters

::: {.definition-list}

* `count: int | Baseline | Anomaly | Any`
  - The expected column count of the table. This can be an integer value, a Polars or Pandas
    DataFrame object, or an Ibis backend table. If a DataFrame/table is provided, the column
    count of that object will be used as the expected count. It can also be a
    [`baseline()`](baseline.md#pointblank.baseline), which takes the column count of earlier runs of
    the validation (given with `Validate(history=)`), or an
    [`anomaly()`](anomaly.md#pointblank.anomaly), which checks that the column count is in the
    normal range of those runs.
* `inverse: bool = False`
  - Should the validation step be inverted? If `True`, then the expectation is that the
    column count of the target table should not match the specified `count=` value.
* `pre: Callable | None = None`
  - An optional preprocessing function or lambda to apply to the data table during
    interrogation. This function should take a table as input and return a modified table.
    Have a look at the *Preprocessing* section for more information on how to use this
    argument.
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
certain criteria or to apply a transformation to the data. Regarding the lifetime of the
transformed table, it only exists during the validation step and is not stored in the
[Validate](Validate.md#pointblank.Validate) object or used in subsequent validation steps.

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

For the examples here, we'll use the built in dataset `"game_revenue"`. The table can be
obtained by calling `load_dataset("game_revenue")`.

```{.python .cell-code}
import pointblank as pb

game_revenue = pb.load_dataset("game_revenue")

pb.preview(game_revenue)
```

*\[Rich HTML output --- view on the documentation site\]*

Let's validate that the number of columns in the table matches a fixed value. In this case,
we will use the value `11` as the expected column count.

```{.python .cell-code}
validation = (
    pb.Validate(data=game_revenue)
    .col_count_match(count=11)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The validation table shows that the expectation value of `11` matches the actual count of
columns in the target table. So, the single test unit passed.
