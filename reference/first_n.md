# first\_n()

Select the first `n` columns in the column list.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/column.py#L1438-L1596)

```python
first_n(
    n,
    offset=0,
)
```

Many validation methods have a `columns=` argument that can be used to specify the columns for
validation (e.g., [`col_vals_gt()`](Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt),
[`col_vals_regex()`](Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex), etc.). The [first\_n()](first_n.md#pointblank.first_n) selector
function can be used to select *n* columns positioned at the start of the column list. So if the
set of table columns consists of

`[rev_01, rev_02, profit_01, profit_02, age]`

and you want to validate the first two columns, you can use `columns=first_n(2)`. This will
select the `rev_01` and `rev_02` columns and a validation step will be created for each.

The `offset=` parameter can be used to skip a certain number of columns from the start of the
column list. So if you want to select the third and fourth columns, you can use
`columns=first_n(2, offset=2)`.

## Parameters

::: {.definition-list}

* `n: int`
  - The number of columns to select from the start of the column list. Should be a positive
    integer value. If `n` is greater than the number of columns in the table, all columns will
    be selected.
* `offset: int = 0`
  - The offset from the start of the column list. The default is `0`. If `offset` is greater
    than the number of columns in the table, no columns will be selected.

:::

## Returns

::: {.definition-list}

* `FirstN`
  - A `FirstN` object, which can be used to select the first `n` columns.

:::

## Relevant Validation Methods Where `first_n()` Can Be Used

This selector function can be used in the `columns=` argument of the following validation
methods:

* [`col_vals_gt()`](Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt)
* [`col_vals_lt()`](Validate.col_vals_lt.md#pointblank.Validate.col_vals_lt)
* [`col_vals_ge()`](Validate.col_vals_ge.md#pointblank.Validate.col_vals_ge)
* [`col_vals_le()`](Validate.col_vals_le.md#pointblank.Validate.col_vals_le)
* [`col_vals_eq()`](Validate.col_vals_eq.md#pointblank.Validate.col_vals_eq)
* [`col_vals_ne()`](Validate.col_vals_ne.md#pointblank.Validate.col_vals_ne)
* [`col_vals_between()`](Validate.col_vals_between.md#pointblank.Validate.col_vals_between)
* [`col_vals_outside()`](Validate.col_vals_outside.md#pointblank.Validate.col_vals_outside)
* [`col_vals_in_set()`](Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set)
* [`col_vals_not_in_set()`](Validate.col_vals_not_in_set.md#pointblank.Validate.col_vals_not_in_set)
* [`col_vals_increasing()`](Validate.col_vals_increasing.md#pointblank.Validate.col_vals_increasing)
* [`col_vals_decreasing()`](Validate.col_vals_decreasing.md#pointblank.Validate.col_vals_decreasing)
* [`col_vals_null()`](Validate.col_vals_null.md#pointblank.Validate.col_vals_null)
* [`col_vals_not_null()`](Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null)
* [`col_vals_blank()`](Validate.col_vals_blank.md#pointblank.Validate.col_vals_blank)
* [`col_vals_not_blank()`](Validate.col_vals_not_blank.md#pointblank.Validate.col_vals_not_blank)
* [`col_vals_regex()`](Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex)
* [`col_vals_within_spec()`](Validate.col_vals_within_spec.md#pointblank.Validate.col_vals_within_spec)
* [`col_exists()`](Validate.col_exists.md#pointblank.Validate.col_exists)

The [first\_n()](first_n.md#pointblank.first_n) selector function doesn't need to be used in isolation. Read the next section
for information on how to compose it with other column selectors for more refined ways to select
columns.

## Additional Flexibilty Through Composition With Other Column Selectors

The [first\_n()](first_n.md#pointblank.first_n) function can be composed with other column selectors to create fine-grained
column selections. For example, to select all column names starting with "rev" along with the
first two columns, you can use the [first\_n()](first_n.md#pointblank.first_n) and [`starts_with()`](starts_with.md#pointblank.starts_with)
functions together. The only condition is that the expressions are wrapped in the
[`col()`](col.md#pointblank.col) function, like this:

```python
col(first_n(2) | starts_with("rev"))
```

There are four operators that can be used to compose column selectors:

* `&` (*and*)
* `|` (*or*)
* `-` (*difference*)
* `~` (*not*)

The `&` operator is used to select columns that satisfy both conditions. The `|` operator is
used to select columns that satisfy either condition. The `-` operator is used to select columns
that satisfy the first condition but not the second. The `~` operator is used to select columns
that don't satisfy the condition. As many selector functions can be used as needed and the
operators can be combined to create complex column selection criteria (parentheses can be used
to group conditions and control the order of evaluation).

## Examples

Suppose we have a table with columns `paid_2021`, `paid_2022`, `paid_2023`, `paid_2024`, and
`name` and we'd like to validate that the values in the first four columns are greater than
`10`. We can use the [first\_n()](first_n.md#pointblank.first_n) column selector function to specify that the first four columns
in the table are the columns to validate.

```{.python .cell-code}
import pointblank as pb
import polars as pl

tbl = pl.DataFrame(
    {
        "paid_2021": [17.94, 16.55, 17.85],
        "paid_2022": [18.62, 16.95, 18.25],
        "paid_2023": [19.29, 17.75, 18.35],
        "paid_2024": [20.73, 18.35, 20.10],
        "name": ["Alice", "Bob", "Charlie"],
    }
)

validation = (
    pb.Validate(data=tbl)
    .col_vals_gt(columns=pb.first_n(4), value=10)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

From the results of the validation table we get four validation steps. The values in all those
columns were all greater than `10`.

We can also use the [first\_n()](first_n.md#pointblank.first_n) function in combination with other column selectors (within
[`col()`](col.md#pointblank.col)) to create more complex column selection criteria (i.e., to select
columns that satisfy multiple conditions). For example, to select the first four columns but
also omit those columns that end with `"2023"`, we can use the `-` operator to combine column
selectors.

```{.python .cell-code}
tbl = pl.DataFrame(
    {
        "paid_2021": [17.94, 16.55, 17.85],
        "paid_2022": [18.62, 16.95, 18.25],
        "paid_2023": [19.29, 17.75, 18.35],
        "paid_2024": [20.73, 18.35, 20.10],
        "name": ["Alice", "Bob", "Charlie"],
    }
)

validation = (
    pb.Validate(data=tbl)
    .col_vals_gt(columns=pb.col(pb.first_n(4) - pb.ends_with("2023")), value=10)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

From the results of the validation table we get three validation steps, one for `paid_2021`,
`paid_2022`, and `paid_2024`.
