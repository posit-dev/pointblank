# Validate.col_vals_sql()

Validate that each row meets a condition written in SQL.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L14455-L14761)

``` python
Validate.col_vals_sql(
    condition,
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

The `col_vals_sql()` validation method checks whether each row of a table meets a SQL `condition=`, such as `"age >= 18 OR age IS NULL"` or `"end_date >= start_date"`. The condition is what would go after `WHERE` in a query (or in a `CHECK` constraint). This validation will operate over the number of test units that is equal to the number of rows in the table (determined after any `pre=` mutation has been applied).

It does what [`col_vals_expr()`](../reference/Validate.col_vals_expr.md#pointblank.Validate.col_vals_expr) does, with the rule written as a string instead of an expression from a table library. So the same rule can be shared with people who write SQL, and it can be kept in a YAML configuration without Python code. The condition is shown in the validation report, as are the columns it uses.

## Parameters

`condition: str`  
A SQL condition that each row of the table should meet, as a string (e.g., `"age >= 18 OR age IS NULL"`). It must be a single expression on the columns of a row (not a query), in the SQL of the table's backend. Read the *SQL Dialects* section for the SQL that's used for each type of table.

`na_pass: bool = False`  
Should a row where the condition evaluates to `NULL` pass? By default, it fails (as in the other validation methods). With `na_pass=True`, only a condition that is false makes a row fail, which is how a SQL `CHECK` constraint works.

`pre: Callable | None = None`  
An optional preprocessing function or lambda to apply to the data table during interrogation. This function should take a table as input and return a modified table. Have a look at the *Preprocessing* section for more information on how to use this argument.

`segments: SegmentSpec | None = None`  
An optional directive on segmentation, which serves to split a validation step into multiple (one step per segment). Can be a single column name, a tuple that specifies a column name and its corresponding values to segment on, or a combination of both (provided as a list). Read the *Segmentation* section for usage information.

`thresholds: int | float | bool | tuple | dict | Thresholds | None = None`  
Set threshold failure levels for reporting and reacting to exceedences of the levels. The thresholds are set at the step level and will override any global thresholds set in `Validate(thresholds=...)`. The default is `None`, which means that no thresholds will be set locally and global thresholds (if any) will take effect. Look at the *Thresholds* section for information on how to set threshold levels.

`actions: Actions | None = None`  
Optional actions to take when the validation step meets or exceeds any set threshold levels. If provided, the [`Actions`](../reference/Actions.md#pointblank.Actions) class should be used to define the actions.

`brief: str | bool | None = None`  
An optional brief description of the validation step that will be displayed in the reporting table. You can use the templating elements like `"{step}"` to insert the step number, or `"{auto}"` to include an automatically generated brief. If `True` the entire brief will be automatically generated. If `None` (the default) then there won't be a brief.

`active: bool | Callable = True`  
A boolean value or callable that determines whether the validation step should be active. Using `False` will make the validation step inactive (still reporting its presence and keeping indexes for the steps unchanged). A callable can also be provided; it will receive the data table as its single argument and must return a boolean value. The callable is evaluated *before* any `pre=` processing. Inspection functions like [`has_columns()`](../reference/has_columns.md#pointblank.has_columns) and [`has_rows()`](../reference/has_rows.md#pointblank.has_rows) can be used here to conditionally activate a step based on properties of the target table.

`dimension: str | None = None`  
An optional data quality dimension to categorize this validation step for health scoring. One of `"completeness"`, `"validity"`, `"uniqueness"`, `"consistency"`, `"timeliness"`, or `"volume"` (or any custom string). If `None` (the default), the dimension is inferred automatically from the assertion type. This label appears in the validation report and feeds the overall and per-dimension health scores.

## Returns

`Validate`  
The [Validate](../reference/Validate.md#pointblank.Validate) object with the added validation step.

## Sql Dialects

The condition is evaluated by the table's backend, in its own SQL:

- Polars DataFrames and LazyFrames: Polars SQL (through `polars.sql_expr()`)
- pyarrow Tables: Polars SQL as well (the table is read by Polars without a copy or a change of types, so Polars must be installed)
- Ibis tables: the SQL of the database (e.g., DuckDB, SQLite, or PostgreSQL)
- PySpark DataFrames: Spark SQL

A pandas DataFrame isn't supported, since the table would have to be converted (which can change the types of its values). For a pandas DataFrame, use [`col_vals_expr()`](../reference/Validate.col_vals_expr.md#pointblank.Validate.col_vals_expr) with a function (e.g., `lambda df: df["a"] > 1`).

Simple conditions (comparisons, `AND`/`OR`/`NOT`, `IS NULL`, `IN`, `BETWEEN`, `LIKE`, and arithmetic) are written the same way in all of them. Where they differ is in the functions that are available (e.g., for regular expressions), in how column names are quoted (with double quotes in most of them, and with backticks in Spark SQL), and in aggregates such as `AVG(age)`. Polars computes an aggregate over the whole table, while for an Ibis table or a PySpark DataFrame it has to be written as a window (`AVG(age) OVER ()`), which Polars doesn't support. In a database without a boolean type (e.g., SQLite or MySQL), a condition gives `1` or `0`, which is read as true or false.

The condition must be a single expression: text after it, a `;`, or an unmatched parenthesis is an evaluation error (rather than being ignored), and so is a query or a subquery on an Ibis table (and on a PySpark DataFrame if sqlglot is installed). For an Ibis table, the condition is parsed with sqlglot and the SQL sent to the database is generated from it, so it runs as one expression in a query that Pointblank builds. It runs with the permissions of the table's connection.

## Missing Values And Evaluation Errors

A row where the condition evaluates to `NULL` (e.g., `age >= 18` when `age` is null) counts as a failing test unit. To let such rows pass, use `na_pass=True` or allow for them in the condition itself, as in `age >= 18 OR age IS NULL`.

If the condition can't be evaluated against the table (e.g., it doesn't parse, it refers to a column that doesn't exist, or it doesn't give boolean values), the step is marked as having an evaluation error and a note explains why. The other validation steps are still interrogated.

## Preprocessing

The `pre=` argument allows for a preprocessing function or lambda to be applied to the data table during interrogation. This function should take a table as input and return a modified table. This is useful for performing any necessary transformations or filtering on the data before the validation step is applied.

The preprocessing function can be any callable that takes a table as input and returns a modified table. For example, you could use a lambda function to filter the table based on certain criteria or to apply a transformation to the data. Regarding the lifetime of the transformed table, it only exists during the validation step and is not stored in the [Validate](../reference/Validate.md#pointblank.Validate) object or used in subsequent validation steps.

## Segmentation

The `segments=` argument allows for the segmentation of a validation step into multiple segments. This is useful for applying the same validation step to different subsets of the data. The segmentation can be done based on a single column or specific fields within a column.

Providing a single column name will result in a separate validation step for each unique value in that column. For example, if you have a column called `"region"` with values `"North"`, `"South"`, and `"East"`, the validation step will be applied separately to each region.

Alternatively, you can provide a tuple that specifies a column name and its corresponding values to segment on. For example, if you have a column called `"date"` and you want to segment on only specific dates, you can provide a tuple like `("date", ["2023-01-01", "2023-01-02"])`. Any other values in the column will be disregarded (i.e., no validation steps will be created for them).

A list with a combination of column names and tuples can be provided as well. This allows for more complex segmentation scenarios. The following inputs are both valid:

    # Segments from all unique values in the `region` column
    # and specific dates in the `date` column
    segments=["region", ("date", ["2023-01-01", "2023-01-02"])]

    # Segments from all unique values in the `region` and `date` columns
    segments=["region", "date"]

The segmentation is performed during interrogation, and the resulting validation steps will be numbered sequentially. Each segment will have its own validation step, and the results will be reported separately. This allows for a more granular analysis of the data and helps identify issues within specific segments. If no segments are found (e.g., the table has no rows), a single step is kept with a note explaining why, so the steps after it keep their numbers.

Importantly, the segmentation process will be performed after any preprocessing of the data table. Because of this, one can conceivably use the `pre=` argument to generate a column that can be used for segmentation. For example, you could create a new column called `"segment"` through use of `pre=` and then use that column for segmentation.

## Thresholds

The `thresholds=` parameter is used to set the failure-condition levels for the validation step. If they are set here at the step level, these thresholds will override any thresholds set at the global level in `Validate(thresholds=...)`.

There are three threshold levels: 'warning', 'error', and 'critical'. The threshold values can either be set as a proportion failing of all test units (a value between `0` to `1`), or, the absolute number of failing test units (as integer that's `1` or greater).

Thresholds can be defined using one of these input schemes:

1.  use the [`Thresholds`](../reference/Thresholds.md#pointblank.Thresholds) class (the most direct way to create thresholds)
2.  provide a tuple of 1-3 values, where position `0` is the 'warning' level, position `1` is the 'error' level, and position `2` is the 'critical' level
3.  create a dictionary of 1-3 value entries; the valid keys: are 'warning', 'error', and 'critical'
4.  a single integer/float value denoting absolute number or fraction of failing test units for the 'warning' level only

If the number of failing test units exceeds set thresholds, the validation step will be marked as 'warning', 'error', or 'critical'. All of the threshold levels don't need to be set, you're free to set any combination of them.

Aside from reporting failure conditions, thresholds can be used to determine the actions to take for each level of failure (using the `actions=` parameter).

## Examples

For the examples here, we'll use a simple Polars DataFrame of people, with the dates on which they started and ended a membership. The table is shown below:

``` python
import pointblank as pb
import polars as pl
from datetime import date

tbl = pl.DataFrame(
    {
        "name": ["Ann", "Bo", "Cy", "Di", "Ed"],
        "age": [34, 17, None, 52, 26],
        "start_date": [date(2024, 1, 5), date(2024, 3, 1), date(2024, 6, 2),
                       date(2024, 8, 9), date(2024, 9, 30)],
        "end_date": [date(2024, 12, 31), date(2024, 2, 1), date(2025, 6, 1),
                     date(2025, 8, 8), date(2025, 9, 29)],
    }
)

pb.preview(tbl)
```

|     | name *String* | age *Int64* | start_date *Date* | end_date *Date* |
|-----|---------------|-------------|-------------------|-----------------|
| 1   | Ann           | 34          | 2024-01-05        | 2024-12-31      |
| 2   | Bo            | 17          | 2024-03-01        | 2024-02-01      |
| 3   | Cy            | None        | 2024-06-02        | 2025-06-01      |
| 4   | Di            | 52          | 2024-08-09        | 2025-08-08      |
| 5   | Ed            | 26          | 2024-09-30        | 2025-09-29      |

Let's validate that each person is an adult, allowing for an age that isn't known, and that each membership ends after it starts. There are five test units in each step, one for each row.

``` python
validation = (
    pb.Validate(data=tbl)
    .col_vals_sql("age >= 18 OR age IS NULL")
    .col_vals_sql("end_date >= start_date")
    .interrogate()
)

validation
```

[TABLE]

Printing the `validation` object shows the validation table in an HTML viewing environment. Each step shows its condition in the `VALUES` column and the columns it uses in the `COLUMNS` column. The first step has one failing test unit (the person aged 17), and so does the second (Bo's membership ends before it starts).

The first condition could also be written as `"age >= 18"` with `na_pass=True`, which lets the row with a null `age` pass: `col_vals_sql("age >= 18", na_pass=True)`. The same step works on an Ibis table (e.g., one in DuckDB), where the condition is evaluated by the database.
