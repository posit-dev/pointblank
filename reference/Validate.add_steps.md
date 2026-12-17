# Validate.add\_steps()

Add the steps from one or more [Steps](Steps.md#pointblank.Steps) collections to the validation.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L7840-L8090)

```python
Validate.add_steps(
    *steps,
    active=None,
    thresholds=None,
    exclude=None,
    columns_map=None,
)
```

This method appends previously recorded validation steps to the validation plan. The main
source of steps is a [`Steps`](Steps.md#pointblank.Steps) collection: a reusable group of steps
built with the same methods as [Validate](Validate.md#pointblank.Validate) but not attached to any table. Each recorded step
is applied to this validation as if its method had been called directly, in the order the
steps were recorded. Several collections can be added in one call, and the result can be
chained with other validation methods, so shared steps and steps specific to this table
can be combined in one plan. A [Validate](Validate.md#pointblank.Validate) object can also be given, in which case its
steps are copied into this validation as they were defined, whether or not it has been
interrogated (a step that interrogation split into one step per column or segment is copied
once).

Steps written for one table don't always fit another one exactly. The optional arguments
adapt the added steps without changing the collections themselves: `columns_map=` renames
columns, `thresholds=` and `active=` replace those settings on every added step, and
`exclude=` leaves out steps that don't apply.

## Parameters

::: {.definition-list}

* `*steps: Steps | Validate`
  - One or more [`Steps`](Steps.md#pointblank.Steps) or [Validate](Validate.md#pointblank.Validate) objects whose steps should be
    added, in the order given.
* `active: bool | Callable | None = None`
  - Replace the `active=` setting of every added step. If `None` (the default), each step
    keeps its own setting. Use `False` to add the steps in an inactive state, or a callable
    (such as [`has_columns()`](has_columns.md#pointblank.has_columns)) to decide at interrogation time.
* `thresholds: int | float | bool | tuple | dict | Thresholds | None = None`
  - Replace the `thresholds=` setting of every added step. If `None` (the default), each
    step keeps its own thresholds and otherwise uses the thresholds of this validation.
    Accepts the same values as the `thresholds=` argument of [Validate](Validate.md#pointblank.Validate).
* `exclude: list[str | int] | None = None`
  - Steps to leave out, as a list of method names (e.g., `["col_vals_regex"]` skips every
    regex step) or of 1-based positions (e.g., `[2]` skips the second step). Positions
    count within each collection, so `[2]` skips the second step of every collection given.
    A name that isn't a method, or a position past the end of the longest collection, is
    an error.
* `columns_map: dict[str, str] | None = None`
  - A dictionary that renames columns in the added steps, mapping the column names used in
    the collection to the names in this table (e.g., `{"customer_id": "cust_id"}`). It
    applies to the columns of the table in a step's `columns=`, `column=`,
    `columns_subset=`, `expected_column=`, `order_by=`, and `segments=` arguments (and
    `keys=` of [`col_vals_within_runs()`](Validate.col_vals_within_runs.md#pointblank.Validate.col_vals_within_runs)),
    whether given as names, as [`col()`](col.md#pointblank.col) of a name, or as list columns
    (e.g., `pb.elements("tags")`), and to a column given with [col()](col.md#pointblank.col) in `value=`,
    `left=`, or `right=`. Column selectors such as
    [`starts_with()`](starts_with.md#pointblank.starts_with) are left as they are, and so are the
    arguments of [`tbl_match()`](Validate.tbl_match.md#pointblank.Validate.tbl_match) and
    [`tbl_reconcile()`](Validate.tbl_reconcile.md#pointblank.Validate.tbl_reconcile), which also name the columns
    of the other table.

:::

## Returns

::: {.definition-list}

* `Validate`
  - The [Validate](Validate.md#pointblank.Validate) object with the steps added, for further method chaining.

:::

## Raises

::: {.definition-list}

* `ValueError`
  - If no [Steps](Steps.md#pointblank.Steps) or [Validate](Validate.md#pointblank.Validate) objects are given, or if `exclude=` has a name that isn't
    a method or a position past the end of the longest collection.
* `TypeError`
  - If an argument in `*steps` isn't a [Steps](Steps.md#pointblank.Steps) or [Validate](Validate.md#pointblank.Validate) object, if `exclude=` isn't a
    list (or tuple) of strings and integers, if `columns_map=` isn't a dictionary of
    column names, or if a step's arguments don't fit its validation method. When a step
    can't be added, none of the steps are, so the validation is as it was.

:::

## Examples

Let's define two collections of steps for order data: one for completeness and one for
valid amounts.

```{.python .cell-code}
import pointblank as pb
import polars as pl

completeness = (
    pb.Steps()
    .col_vals_not_null(columns="order_id")
    .col_vals_not_null(columns="email")
)

valid_amounts = (
    pb.Steps()
    .col_vals_gt(columns="amount", value=0)
    .col_vals_le(columns="amount", value=10_000)
)
```

Both collections can be added to a validation of an orders table, along with a check
that only applies to this table (the `region` values):

```{.python .cell-code}
orders = pl.DataFrame(
    {
        "order_id": ["A1", "A2", None, "A4"],
        "email": ["a@x.com", None, "c@z.com", "d@w.net"],
        "amount": [25.0, 120.0, 0.0, 18_500.0],
        "region": ["east", "west", "east", "north"],
    }
)

(
    pb.Validate(data=orders, tbl_name="orders")
    .add_steps(completeness, valid_amounts)
    .col_vals_in_set(columns="region", set=["east", "west"])
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The first four steps come from the two collections, in order, and the fifth is the
table-specific check. Each step finds one failing row.

A table of refunds uses the same rules, but with different column names, no email
column, and a stricter tolerance for failures. Here, `columns_map=` renames the columns,
`exclude=` skips the second completeness step (the email check), and `thresholds=` makes
any failure an error.

```{.python .cell-code}
refunds = pl.DataFrame(
    {"refund_ref": ["R1", "R2", "R3"], "refund_amt": [15.0, -4.0, 60.0]}
)

(
    pb.Validate(data=refunds, tbl_name="refunds")
    .add_steps(
        completeness,
        valid_amounts,
        columns_map={"order_id": "refund_ref", "amount": "refund_amt"},
        exclude=[2],
        thresholds=pb.Thresholds(error=1),
    )
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Because positions count within each collection, `exclude=[2]` also skips the second step
of `valid_amounts` (the upper limit on the amount). The negative refund fails the
remaining amount check and reaches the error threshold.
