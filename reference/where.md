# where()

Keep the rows of the table where a SQL condition is true, as a `pre=` function.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/preprocessing.py#L178-L284)

```python
where(condition)
```

Validation methods have a `pre=` argument for a function that changes the table before a
step checks it. [where()](where.md#pointblank.where) makes one that filters the table with a SQL condition, so that a
step checks only the rows it's meant for (e.g., the amounts of paid orders with
`pre=pb.where("status = 'paid'")`). It works with every validation method.

The condition is written as in [`Validate.col_vals_sql()`](Validate.col_vals_sql.md#pointblank.Validate.col_vals_sql):
it's what would go after `WHERE` in a query, in the SQL of the table's backend (Polars SQL for
Polars DataFrames and LazyFrames and for pyarrow tables, the database's SQL for Ibis tables,
and Spark SQL for PySpark DataFrames). A row is kept when the condition is true for it, and
left out when it's false or `NULL` (as in `WHERE`). A pandas DataFrame isn't supported.

Unlike other `pre=` functions, a [where()](where.md#pointblank.where) filter keeps the table's rows, so its steps can be
used in [`get_row_flags()`](Validate.get_row_flags.md#pointblank.Validate.get_row_flags) and
[`get_sundered_data()`](Validate.get_sundered_data.md#pointblank.Validate.get_sundered_data) without
[`row_preserving()`](row_preserving.md#pointblank.row_preserving). Rows that it leaves out weren't checked by
the step, so they don't count as failing it. And since the condition is a string, the filter
is written out exactly by [`Validate.to_code()`](Validate.to_code.md#pointblank.Validate.to_code) and
[`Validate.to_yaml()`](Validate.to_yaml.md#pointblank.Validate.to_yaml), and a YAML configuration can use it
(`pre: pb.where("status = 'paid'")`) without `allow_python=True`.

The condition must be a single expression on the values of a row, as for `col_vals_sql()`:
text after it, a `;`, an unmatched parenthesis, a subquery, or (except for Polars) an
aggregate outside a window is an evaluation error. A condition that can't be evaluated (e.g.,
one with a column that isn't in the table) marks the step as having an evaluation error, with
a note that explains why, and the other steps are still interrogated.

## Parameters

::: {.definition-list}

* `condition: str`
  - A SQL condition on the columns of the table (e.g., `"status = 'paid'"` or
    `"age >= 18 AND country IN ('CA', 'US')"`). The rows where it's true are kept.

:::

## Returns

::: {.definition-list}

* `Callable`
  - A function that filters a table with the condition, for the `pre=` argument of a
    validation method. Called on a table (outside of a validation), it returns the filtered
    table.

:::

## Examples

Let's validate the order amounts in a table, checking only the orders that were paid. The
`pre=` argument of the step gets a [where()](where.md#pointblank.where) filter for those rows.

```{.python .cell-code}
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

*\[Rich HTML output --- view on the documentation site\]*

The step checked the three paid orders (the note in the report gives the condition and the
rows that were kept), and order `2` failed it. Order `3` also has a negative amount, but it
isn't a paid order, so it wasn't checked. The rows that the step checked can be matched to
the rows of the table, so it has a flag column in the table from [get\_row\_flags()](Validate.get_row_flags.md#pointblank.Validate.get_row_flags):

```{.python .cell-code}
pb.preview(validation.get_row_flags())
```

*\[Rich HTML output --- view on the documentation site\]*

Only order `2` is flagged. The filter is also written out as it is in the code for the
validation plan, so the step can be shared or kept in a YAML file with its filter:

```{.python .cell-code}
print(validation.to_yaml())
```

```
tbl: your_data
steps:
- col_vals_gt:
    columns: amount
    value: 0
    pre: pb.where("status = 'paid'")
```

The `pre:` line of the YAML is read back as the same filter by [yaml\_interrogate()](yaml_interrogate.md#pointblank.yaml_interrogate), without
needing `allow_python=True`.

## See Also

::: {.definition-list}

* [col\_vals\_sql()](Validate.col_vals_sql.md#pointblank.Validate.col_vals_sql)
  - Check that each row meets a SQL condition.
* [row\_preserving()](row_preserving.md#pointblank.row_preserving)
  - Mark a `pre=` function as one that keeps the rows of the table.

:::
