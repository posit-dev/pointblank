# Standard

A validation plan that's written once and applied to many tables.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/standard.py#L808-L1834)

``` python
Standard(
    name,
    steps=list(),
    applies_to=None,
    version=None,
    owner=None,
    consumers=None,
    description=None,
    thresholds=None,
)
```

A [Standard](../reference/Standard.md#pointblank.Standard) is a reusable set of validation steps for a whole group of tables: all the tables in a database schema, every table whose name follows a pattern, or every file in a directory. Where a [`Contract`](../reference/Contract.md#pointblank.Contract) describes one particular table, a standard describes what *every* table of a kind should look like. "Every email column holds valid addresses", "every table has unique rows", or "every `*_id` column is complete" are typical rules of a standard.

Calling [`apply()`](../reference/Standard.apply.md#pointblank.Standard.apply) with a *source* (a database, a directory of files, or a dictionary of tables) finds the tables that the `applies_to=` selector chooses, validates each one separately with the steps, and collects the results in a [`StandardResult`](../reference/StandardResult.md#pointblank.StandardResult). Since the tables are found anew each time, applying the standard again after new tables appear validates them too, with no change to the standard.

The steps can use column selectors (like [`matches()`](../reference/matches.md#pointblank.matches) or [`ends_with()`](../reference/ends_with.md#pointblank.ends_with)), which are resolved against the columns of each table. So `columns=pb.matches("email")` checks the `email` column of one table and the `customer_email` and `billing_email` columns of another. A step whose selector matches none of a table's columns doesn't apply to that table (see *Steps That Don't Apply* below).

## Parameters

`name: str`  
A short, unique name for the standard (e.g., `"email-fields"`). It's part of the label of each table's validation. It must be a non-empty string.

`steps: list[Step] | Steps = list()`  
The validation steps, as a list of [`Step`](../reference/Step.md#pointblank.Step) objects (e.g., `pb.Step("col_vals_not_null", columns=pb.matches("_id$"))`) or as a [`Steps`](../reference/Steps.md#pointblank.Steps) object. Any validation method can be used. The steps run in order on each table.

`applies_to: TableSelector | None = None`  
A table selector that chooses the tables of a source to validate, such as [`tbl_matches()`](../reference/tbl_matches.md#pointblank.tbl_matches), [`tbl_starts_with()`](../reference/tbl_starts_with.md#pointblank.tbl_starts_with), or [`in_schema()`](../reference/in_schema.md#pointblank.in_schema), possibly combined with `&`, `|`, `-`, and `~`. The `applies_to=` argument of [`apply()`](../reference/Standard.apply.md#pointblank.Standard.apply) takes precedence over it. If neither is given, every table of the source is validated.

`version: str | None = None`  
A version string for the standard, such as `"1.0.0"`. It's added to the label of each table's validation (e.g., `"Standard: email-fields v1.0.0"`) and recorded in its governance metadata.

`owner: str | None = None`  
The person or team responsible for the standard. It's recorded in the governance metadata of each table's validation.

`consumers: str | list[str] | None = None`  
Who depends on the tables meeting the standard, as a string or a list of strings. It's recorded in the governance metadata of each table's validation.

`description: str | None = None`  
An optional longer description of the standard's purpose. It's kept with the standard but doesn't appear in validation reports.

`thresholds: int | float | bool | tuple | dict | Thresholds | None = None`  
The [`Thresholds`](../reference/Thresholds.md#pointblank.Thresholds) of each table's validation (or any of the shorthands that `Validate(thresholds=)` takes), which set when a failing step reaches the 'warning', 'error', or 'critical' level. Steps can have thresholds of their own.

## Returns

`Standard`  
A [Standard](../reference/Standard.md#pointblank.Standard) object. Apply it to a source with [`apply()`](../reference/Standard.apply.md#pointblank.Standard.apply), or to a single table with [`validate()`](../reference/Standard.validate.md#pointblank.Standard.validate).

## Raises

`ValueError`  
If `name=` is empty or a step names something other than a validation method.

`TypeError`  
If `steps=` isn't a list of [Step](../reference/Step.md#pointblank.Step) objects or a [Steps](../reference/Steps.md#pointblank.Steps) object, or `applies_to=` isn't a table selector.

## Sources Of Tables

The `source=` of [`apply()`](../reference/Standard.apply.md#pointblank.Standard.apply) and [`find_tables()`](../reference/Standard.find_tables.md#pointblank.Standard.find_tables) can be:

- a dictionary of names to tables (any table that [Validate](../reference/Validate.md#pointblank.Validate) takes, or paths to CSV and Parquet files)
- an Ibis connection to a database (e.g., `ibis.duckdb.connect("warehouse.ddb")`), or a connection string without a `::table` part (e.g., `"duckdb:///warehouse.ddb"`)
- a directory, whose `.csv` and `.parquet` files are the tables
- a glob pattern (e.g., `"data/marts/*.parquet"`) or a list of paths to files

A table of a directory or a list of files is named by the file name without its extension (e.g., `orders` for `orders.parquet`), and files are read lazily (as Polars `LazyFrame`s), so the tables of a large source aren't all held in memory at once. The tables of a database are those of its default schema, plus the tables of every schema named with [in_schema()](../reference/in_schema.md#pointblank.in_schema) in the selector. A table outside the default schema is named with its schema (e.g., `"analytics.customers"`).

## Steps That Don'T Apply

A standard is meant for tables with different columns, so a step whose column selector matches none of a table's columns is *not applicable* to it, rather than an error. The step is kept in the table's validation as an inactive step with a "Not applicable" note, so the report shows that it was considered. Inactive steps don't count toward [`all_passed()`](../reference/Validate.all_passed.md#pointblank.Validate.all_passed) or the health and dimension scores. A table that none of the steps apply to is listed by [`not_applicable_tables()`](../reference/StandardResult.not_applicable_tables.md#pointblank.StandardResult.not_applicable_tables).

A column named with a string is required, though: if a table doesn't have it, the step can't be evaluated, which counts as a failure (as it would in any validation). So use a selector for a column that some tables don't have, and a name for a column that every table must have.

## Examples

Let's write a standard for every column of an email address, wherever it appears: an address must be present and must look like an address. The [matches()](../reference/matches.md#pointblank.matches) selector finds the email columns of each table, whatever they're called.

``` python
import pointblank as pb
import polars as pl

email_standard = pb.Standard(
    name="email-fields",
    version="1.0.0",
    owner="data-governance",
    steps=[
        pb.Step("col_vals_not_null", columns=pb.matches("email")),
        pb.Step(
            "col_vals_regex", columns=pb.matches("email"), pattern=r"^[^@\s]+@[^@\s]+\.\w+$"
        ),
    ],
    thresholds=pb.Thresholds(warning=1, error=0.2),
)

email_standard
```

    Standard(name='email-fields', version='1.0.0', steps=2, applies_to=tbl_everything())

Here are three tables, two with email columns. The `orders` table has a missing address and a malformed one, and the `products` table has no email column at all.

``` python
customers = pl.DataFrame(
    {
        "customer_id": [1, 2, 3],
        "email": ["ana@example.com", "bo@example.org", "cy@example.net"],
    }
)

orders = pl.DataFrame(
    {
        "order_id": [10, 11, 12, 13],
        "customer_email": ["ana@example.com", None, "bo@example", "cy@example.net"],
    }
)

products = pl.DataFrame({"sku": ["A-1", "B-2"], "price": [9.99, 24.50]})

result = email_standard.apply(
    {"customers": customers, "orders": orders, "products": products}
)

result
```

Standard: email-fields v1.0.0

FAIL

TABLES

3

PASS

1

FAIL

1

Not applicable

1

Health Score

78.57%

2026-12-02 14:56:50 UTC

[](#pb-mv-run-1 "1. customers (PASS)")[](#pb-mv-run-2 "2. orders (ERROR)")[](#pb-mv-run-3 "3. products (N/A)")

STEPS

PASS

FAIL

Health Score

![](data:image/svg+xml;base64,PHN2ZyBjbGFzcz0icGItbXYtY2hldnJvbiIgd2lkdGg9IjEwIiBoZWlnaHQ9IjEwIiB2aWV3Ym94PSIwIDAgMTAgMTAiIHN0eWxlPSJmbGV4OiBub25lOyBkaXNwbGF5OiBibG9jazsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBkPSJNMy41IDEuNSBMNyA1IEwzLjUgOC41IiBmaWxsPSJub25lIiBzdHJva2U9IiM4ODg4ODgiIHN0cm9rZS13aWR0aD0iMS42IiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiIC8+PC9zdmc+)1PolarscustomersStandard: email-fields v1.0.0

2026-12-02 14:56:50 UTC

2

2

0

100%

[TABLE]

![](data:image/svg+xml;base64,PHN2ZyBjbGFzcz0icGItbXYtY2hldnJvbiIgd2lkdGg9IjEwIiBoZWlnaHQ9IjEwIiB2aWV3Ym94PSIwIDAgMTAgMTAiIHN0eWxlPSJmbGV4OiBub25lOyBkaXNwbGF5OiBibG9jazsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBkPSJNMy41IDEuNSBMNyA1IEwzLjUgOC41IiBmaWxsPSJub25lIiBzdHJva2U9IiM4ODg4ODgiIHN0cm9rZS13aWR0aD0iMS42IiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiIC8+PC9zdmc+)2PolarsordersStandard: email-fields v1.0.0

2026-12-02 14:56:50 UTC

2

0

2

62.5%

ERROR

[TABLE]

![](data:image/svg+xml;base64,PHN2ZyBjbGFzcz0icGItbXYtY2hldnJvbiIgd2lkdGg9IjEwIiBoZWlnaHQ9IjEwIiB2aWV3Ym94PSIwIDAgMTAgMTAiIHN0eWxlPSJmbGV4OiBub25lOyBkaXNwbGF5OiBibG9jazsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBkPSJNMy41IDEuNSBMNyA1IEwzLjUgOC41IiBmaWxsPSJub25lIiBzdHJva2U9IiM4ODg4ODgiIHN0cm9rZS13aWR0aD0iMS42IiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiIC8+PC9zdmc+)3PolarsproductsStandard: email-fields v1.0.0

2026-12-02 14:56:50 UTC

2

0

0

--

N/A

|  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| Standard: email-fields v1.0.0 PolarsproductsWARNING1ERROR0.2CRITICAL-- |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  |  | STEP | COLUMNS | VALUES | TBL | EVAL | UNITS | PASS | FAIL | W | E | C | EXT |
| \#4CA64C66 | 1 | ![](data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMzBweCIgaGVpZ2h0PSIzMHB4IiB2aWV3Ym94PSIwIDAgNjcgNjciIHZlcnNpb249IjEuMSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIiB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayI+CiAgICA8dGl0bGU+Y29sX3ZhbHNfbm90X251bGw8L3RpdGxlPgogICAgPGcgaWQ9InBiX3RibF8zLXR5cGVfdXBkLTAtSWNvbnMiIHN0cm9rZT0ibm9uZSIgc3Ryb2tlLXdpZHRoPSIxIiBmaWxsPSJub25lIiBmaWxsLXJ1bGU9ImV2ZW5vZGQiPgogICAgICAgIDxnIGlkPSJwYl90YmxfMy10eXBlX3VwZC0wLWNvbF92YWxzX25vdF9udWxsIiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwLjAwMDAwMCwgMC41NTE3MjQpIj4KICAgICAgICAgICAgPHBhdGggZD0iTTU2LjcxMjIzNCwxIEM1OS4xOTc1MTUzLDEgNjEuNDQ3NTE1MywyLjAwNzM1OTMxIDYzLjA3NjE5NSwzLjYzNjAzODk3IEM2NC43MDQ4NzQ3LDUuMjY0NzE4NjMgNjUuNzEyMjM0LDcuNTE0NzE4NjMgNjUuNzEyMjM0LDEwIEw2NS43MTIyMzQsMTAgTDY1LjcxMjIzNCw2NSBMMTAuNzEyMjM0LDY1IEM4LjIyNjk1MjU5LDY1IDUuOTc2OTUyNTksNjMuOTkyNjQwNyA0LjM0ODI3Mjk0LDYyLjM2Mzk2MSBDMi43MTk1OTMyOCw2MC43MzUyODE0IDEuNzEyMjMzOTcsNTguNDg1MjgxNCAxLjcxMjIzMzk3LDU2IEwxLjcxMjIzMzk3LDU2IEwxLjcxMjIzMzk3LDEwIEMxLjcxMjIzMzk3LDcuNTE0NzE4NjMgMi43MTk1OTMyOCw1LjI2NDcxODYzIDQuMzQ4MjcyOTQsMy42MzYwMzg5NyBDNS45NzY5NTI1OSwyLjAwNzM1OTMxIDguMjI2OTUyNTksMSAxMC43MTIyMzQsMSBMMTAuNzEyMjM0LDEgWiIgaWQ9InBiX3RibF8zLXR5cGVfdXBkLTAtcmVjdGFuZ2xlIiBzdHJva2U9IiMwMDAwMDAiIHN0cm9rZS13aWR0aD0iMiIgZmlsbD0iI0ZGRkZGRiIgLz4KICAgICAgICAgICAgPHBhdGggZD0iTTQwLjYxMjA4MDUsNDcuMDM3ODM0IEMzNy40NjkyMzQ4LDQ3LjAzNzgzNCAzNS4wMTI2MTM5LDQ1LjkzNDg2MTMgMzMuNzEyMjM0LDQ0LjAxNDA1OTcgQzMyLjQxMTg1NDEsNDUuOTM0ODYxMyAyOS45NTUyMzMxLDQ3LjAzNzgzNCAyNi44MTIzODgzLDQ3LjAzNzgzNCBDMjIuNjU3NDM5Nyw0Ny4wMzc4MzQgMTYuMDY0NjcxMiw0My40NDM3NzIzIDE2LjA2NDY3MTIsMzMuODAyMTYxOSBDMTYuMDY0NjcxMiwyOS4zNDAxMzYxIDE3LjQ3MTU4NzksMTguOTYyMTY2IDMwLjUwMzU4NjIsMTguOTYyMTY2IEMzMC45NDU0MDE4LDE4Ljk2MjE2NiAzMS4zMDU3NDgxLDE5LjMyMjUxMjQgMzEuMzA1NzQ4MSwxOS43NjQzMjc5IEwzMS4zMDU3NDgxLDIxLjM2ODY1MTggQzMxLjMwNTc0ODEsMjEuODEwNDY3NCAzMC45NDU0MDE4LDIyLjE3MDgxMzggMzAuNTAzNTg2MiwyMi4xNzA4MTM4IEMyNi42NDAwNDg2LDIyLjE3MDgxMzggMjIuNDgxOTY2OCwyNS44MTE4Nzc0IDIyLjQ4MTk2NjgsMzMuODAyMTYxOSBDMjIuNDgxOTY2OCwzNy41MDkwMjc3IDIzLjc2MzU0NTYsNDMuMDI3MDI0MyAyNy4yOTQ5Mzg0LDQzLjAyNzAyNDMgQzI5Ljc5NTQyOCw0My4wMjcwMjQzIDMxLjIyNDI3OSw0MC40MjMxMzEyIDMyLjA5ODUwOTUsMzguMjg2MTIyMSBDMzAuNTA2NzE5NCwzNS42MTAxNTk2IDI5LjcwMTQyNDMsMzMuMTAzNDAzNSAyOS43MDE0MjQzLDMwLjgzNDc4OTIgQzI5LjcwMTQyNDMsMjUuNjIzODcwNyAzMS44NjAzNjc3LDIzLjc3NTEzNzcgMzMuNzEyMjM0LDIzLjc3NTEzNzcgQzM1LjU2NDEwMDIsMjMuNzc1MTM3NyAzNy43MjMwNDM3LDI1LjYyMzg3MDcgMzcuNzIzMDQzNywzMC44MzQ3ODkyIEMzNy43MjMwNDM3LDMzLjEzNDczODMgMzYuOTM5NjgyOCwzNS41Nzg4MjU1IDM1LjMyOTA5MTYsMzguMjg2MTIyMSBDMzYuNjI5NDcxNSw0MS40MzIxMDA5IDM4LjI0MzE5Niw0My4wMjcwMjQzIDQwLjEyOTUyOTUsNDMuMDI3MDI0MyBDNDMuNjYwOTIyMyw0My4wMjcwMjQzIDQ0Ljk0MjUwMTIsMzcuNTA5MDI3NyA0NC45NDI1MDEyLDMzLjgwMjE2MTkgQzQ0Ljk0MjUwMTIsMjUuODExODc3NCA0MC43ODQ0MTkzLDIyLjE3MDgxMzggMzYuOTIwODgxNywyMi4xNzA4MTM4IEMzNi40NzU5MzI5LDIyLjE3MDgxMzggMzYuMTE4NzE5OCwyMS44MTA0Njc0IDM2LjExODcxOTgsMjEuMzY4NjUxOCBMMzYuMTE4NzE5OCwxOS43NjQzMjc5IEMzNi4xMTg3MTk4LDE5LjMyMjUxMjQgMzYuNDc1OTMyOSwxOC45NjIxNjYgMzYuOTIwODgxNywxOC45NjIxNjYgQzQ5Ljk1Mjg4MDEsMTguOTYyMTY2IDUxLjM1OTc5NjcsMjkuMzQwMTM2MSA1MS4zNTk3OTY3LDMzLjgwMjE2MTkgQzUxLjM1OTc5NjcsNDMuNDQzNzcyMyA0NC43NjcwMjgyLDQ3LjAzNzgzNCA0MC42MTIwODA1LDQ3LjAzNzgzNCBaIiBpZD0icGJfdGJsXzMtdHlwZV91cGQtMC1vbWVnYSIgZmlsbD0iIzAwMDAwMCIgZmlsbC1ydWxlPSJub256ZXJvIiAvPgogICAgICAgICAgICA8cGF0aCBkPSJNMzMsNy45MzU5NzcwNSBDMzMuMjc2MTQyNCw3LjkzNTk3NzA1IDMzLjUsOC4xNTk4MzQ2NyAzMy41LDguNDM1OTc3MDUgTDMzLjUsNTcuNTY0MDIzIEMzMy41LDU3Ljg0MDE2NTMgMzMuMjc2MTQyNCw1OC4wNjQwMjMgMzMsNTguMDY0MDIzIEMzMi43MjM4NTc2LDU4LjA2NDAyMyAzMi41LDU3Ljg0MDE2NTMgMzIuNSw1Ny41NjQwMjMgTDMyLjUsOC40MzU5NzcwNSBDMzIuNSw4LjE1OTgzNDY3IDMyLjcyMzg1NzYsNy45MzU5NzcwNSAzMyw3LjkzNTk3NzA1IFoiIGlkPSJwYl90YmxfMy10eXBlX3VwZC0wLWxpbmVfYmxhY2siIGZpbGw9IiMwMDAwMDAiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDMzLjAwMDAwMCwgMzMuMDAwMDAwKSByb3RhdGUoLTMyMC4wMDAwMDApIHRyYW5zbGF0ZSgtMzMuMDAwMDAwLCAtMzMuMDAwMDAwKSAiIC8+CiAgICAgICAgICAgIDxwb2x5Z29uIGlkPSJwYl90YmxfMy10eXBlX3VwZC0wLWxpbmVfd2hpdGUiIGZpbGw9IiNGRkZGRkYiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDM0Ljg5OTQ5NiwgMzIuMTUzMzAzKSByb3RhdGUoLTMyMC4wMDAwMDApIHRyYW5zbGF0ZSgtMzQuODk5NDk2LCAtMzIuMTUzMzAzKSAiIHBvaW50cz0iMzQuMzk5NDk2MiA4LjU0MTYwNDY5IDM1LjM5OTQ5NjIgOC41NDE2MDQ2OSAzNS4zOTk0OTYyIDU1Ljc2NTAwMTkgMzQuMzk5NDk2MiA1NS43NjUwMDE5Ij48L3BvbHlnb24+CiAgICAgICAgPC9nPgogICAgPC9nPgo8L3N2Zz4=) col_vals_not_null() | Matches(pattern='email', case_sensitive=False) | -- | ![](data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMjVweCIgaGVpZ2h0PSIyNXB4IiB2aWV3Ym94PSIwIDAgMjUgMjUiIHZlcnNpb249IjEuMSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIiB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgc3R5bGU9InZlcnRpY2FsLWFsaWduOiBtaWRkbGU7Ij4KICAgIDxnIGlkPSJwYl90YmxfMy10YmwtMC11bmNoYW5nZWQiIHN0cm9rZT0ibm9uZSIgc3Ryb2tlLXdpZHRoPSIxIiBmaWxsPSJub25lIiBmaWxsLXJ1bGU9ImV2ZW5vZGQiPgogICAgICAgIDxnIGlkPSJwYl90YmxfMy10YmwtMC11bmNoYW5nZWQiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAuNTAwMDAwLCAwLjU3MDE0NykiPgogICAgICAgICAgICA8cmVjdCBpZD0icGJfdGJsXzMtdGJsLTAtUmVjdGFuZ2xlIiB4PSIwLjEyNTEzMjUwNiIgeT0iMCIgd2lkdGg9IjIzLjc0OTczNSIgaGVpZ2h0PSIyMy43ODk0NzM3IiAvPgogICAgICAgICAgICA8cGF0aCBkPSJNNS44MDM3NTA0Niw4LjE4MTk0NzM2IEMzLjc3MTkxODMyLDguMTgxOTQ3MzYgMi4xMTg3NTA0Niw5LjgzNDk1MzI4IDIuMTE4NzUwNDYsMTEuODY2OTQ3NCBDMi4xMTg3NTA0NiwxMy44OTg5NDE0IDMuNzcxOTE4MzIsMTUuNTUxOTQ3NCA1LjgwMzc1MDQ2LDE1LjU1MTk0NzQgQzcuODM1NTgyNiwxNS41NTE5NDc0IDkuNDg4NzUwNDYsMTMuODk4OTQxNCA5LjQ4ODc1MDQ2LDExLjg2Njk0NzQgQzkuNDg4NzUwNDYsOS44MzQ5NTMyOCA3LjgzNTUyODYzLDguMTgxOTQ3MzYgNS44MDM3NTA0Niw4LjE4MTk0NzM2IFogTTUuODAzNzUwNDYsMTQuODE0OTE1IEM0LjE3ODIxOTk3LDE0LjgxNDkxNSAyLjg1NTc4Mjg1LDEzLjQ5MjQ3NzggMi44NTU3ODI4NSwxMS44NjY5NDc0IEMyLjg1NTc4Mjg1LDEwLjI0MTQxNjkgNC4xNzgyMTk5Nyw4LjkxODk3OTc1IDUuODAzNzUwNDYsOC45MTg5Nzk3NSBDNy40MjkyODA5NSw4LjkxODk3OTc1IDguNzUxNzE4MDcsMTAuMjQxNDE2OSA4Ljc1MTcxODA3LDExLjg2Njk0NzQgQzguNzUxNzE4MDcsMTMuNDkyNDc3OCA3LjQyOTI4MDk1LDE0LjgxNDkxNSA1LjgwMzc1MDQ2LDE0LjgxNDkxNSBaIiBpZD0icGJfdGJsXzMtdGJsLTAtU2hhcGUiIGZpbGw9IiMwMDAwMDAiIGZpbGwtcnVsZT0ibm9uemVybyIgLz4KICAgICAgICAgICAgPHBhdGggZD0iTTEzLjk2MzgxODksOC42OTkzMzUgQzEzLjkzNjQ2MjEsOC43MDQzMDkyNSAxMy45MDkxMDU5LDguNzExNzY5NjggMTMuODg0MjM1OSw4LjcxOTIzMDc0IEMxMy43ODIyNzA0LDguNzM2NjM5NjcgMTMuNjg3NzY1NCw4Ljc3NjQzMTE1IDEzLjYwNTY5NTYsOC44Mzg2MDUxOCBMMTAuMjQzMzE1NiwxMS4zODUyNTk4IEMxMC4wNzY2ODg2LDExLjUwNDYzNDMgOS45NzcyMDk5MywxMS42OTg2MTgxIDkuOTc3MjA5OTMsMTEuOTAyNTQ5MSBDOS45NzcyMDk5MywxMi4xMDY0ODA3IDEwLjA3NjY4ODYsMTIuMzAwNDYzOSAxMC4yNDMzMTU2LDEyLjQxOTgzODMgTDEzLjYwNTY5NTYsMTQuOTY2NDkzIEMxMy44OTE2OTcsMTUuMTgwMzcyNSAxNC4yOTcwNzI5LDE1LjEyMzE3MjEgMTQuNTEwOTUxNywxNC44MzcxNzA3IEMxNC43MjQ4MzEzLDE0LjU1MTE2OTIgMTQuNjY3NjMwOSwxNC4xNDU3OTQgMTQuMzgxNjI5NCwxMy45MzE5MTQ1IEwxMi41MzEzMjU3LDEyLjUzOTIxMjcgTDIxLjg4MTI0OTUsMTIuNTM5MjEyNyBMMjEuODgxMjQ5NSwxMS4yNjU4ODU0IEwxMi41MzEzMjU3LDExLjI2NTg4NTQgTDE0LjM4MTYyOTQsOS44NzMxODM2NCBDMTQuNjM3Nzg3Miw5LjcxNjUwNDUzIDE0Ljc0OTcwMDYsOS40MDA2NjAxNCAxNC42NDc3MzUxLDkuMTE3MTQ1NTMgQzE0LjU0ODI1NjQsOC44MzM2MzE1NiAxNC4yNjIyNTUsOC42NTk1NDM1MiAxMy45NjM4MTg5LDguNjk5MzM1IFoiIGlkPSJwYl90YmxfMy10YmwtMC1hcnJvdyIgZmlsbD0iIzAwMDAwMCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTUuOTI5MjMwLCAxMS44OTQ3MzcpIHJvdGF0ZSgtMTgwLjAwMDAwMCkgdHJhbnNsYXRlKC0xNS45MjkyMzAsIC0xMS44OTQ3MzcpICIgLz4KICAgICAgICA8L2c+CiAgICA8L2c+Cjwvc3ZnPg==) | -- | -- | -- | -- | -- | -- | -- | -- |
| \#4CA64C66 | 2 | ![](data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMzBweCIgaGVpZ2h0PSIzMHB4IiB2aWV3Ym94PSIwIDAgNjcgNjciIHZlcnNpb249IjEuMSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIiB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayI+CiAgICA8dGl0bGU+Y29sX3ZhbHNfcmVnZXg8L3RpdGxlPgogICAgPGcgaWQ9InBiX3RibF8zLXR5cGVfdXBkLTEtSWNvbnMiIHN0cm9rZT0ibm9uZSIgc3Ryb2tlLXdpZHRoPSIxIiBmaWxsPSJub25lIiBmaWxsLXJ1bGU9ImV2ZW5vZGQiPgogICAgICAgIDxnIGlkPSJwYl90YmxfMy10eXBlX3VwZC0xLWNvbF92YWxzX3JlZ2V4IiB0cmFuc2Zvcm09InRyYW5zbGF0ZSgwLjAwMDAwMCwgMC4wMzQ0ODMpIj4KICAgICAgICAgICAgPHBhdGggZD0iTTU2LjcxMjIzNCwxIEM1OS4xOTc1MTUzLDEgNjEuNDQ3NTE1MywyLjAwNzM1OTMxIDYzLjA3NjE5NSwzLjYzNjAzODk3IEM2NC43MDQ4NzQ3LDUuMjY0NzE4NjMgNjUuNzEyMjM0LDcuNTE0NzE4NjMgNjUuNzEyMjM0LDEwIEw2NS43MTIyMzQsMTAgTDY1LjcxMjIzNCw2NSBMMTAuNzEyMjM0LDY1IEM4LjIyNjk1MjU5LDY1IDUuOTc2OTUyNTksNjMuOTkyNjQwNyA0LjM0ODI3Mjk0LDYyLjM2Mzk2MSBDMi43MTk1OTMyOCw2MC43MzUyODE0IDEuNzEyMjMzOTcsNTguNDg1MjgxNCAxLjcxMjIzMzk3LDU2IEwxLjcxMjIzMzk3LDU2IEwxLjcxMjIzMzk3LDEwIEMxLjcxMjIzMzk3LDcuNTE0NzE4NjMgMi43MTk1OTMyOCw1LjI2NDcxODYzIDQuMzQ4MjcyOTQsMy42MzYwMzg5NyBDNS45NzY5NTI1OSwyLjAwNzM1OTMxIDguMjI2OTUyNTksMSAxMC43MTIyMzQsMSBMMTAuNzEyMjM0LDEgWiIgaWQ9InBiX3RibF8zLXR5cGVfdXBkLTEtcmVjdGFuZ2xlIiBzdHJva2U9IiMwMDAwMDAiIHN0cm9rZS13aWR0aD0iMiIgZmlsbD0iI0ZGRkZGRiIgLz4KICAgICAgICAgICAgPGcgaWQ9InBiX3RibF8zLXR5cGVfdXBkLTEtcmVnZXhfc3ltYm9scyIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTguMDAwMDAwLCAxMi4wMDAwMDApIiBmaWxsPSIjMDAwMDAwIiBmaWxsLXJ1bGU9Im5vbnplcm8iPgogICAgICAgICAgICAgICAgPHBhdGggZD0iTTQuMTc0MzQ1MDgsMzMuMDEzNTgyIEMxLjk0ODk1MzI4LDMzLjAxMzU4MiAwLjEzODAwNjkyMywzNC44MjQ1Mjg0IDAuMTM4MDA2OTIzLDM3LjA0OTkyMDIgQzAuMTM4MDA2OTIzLDM5LjI3NTMxMiAxLjk0ODk1MzI4LDQxLjA4NjI1ODMgNC4xNzQzNDUwOCw0MS4wODYyNTgzIEM2LjM5OTczNjg4LDQxLjA4NjI1ODMgOC4yMTA2ODMyNCwzOS4yNzUzMTIgOC4yMTA2ODMyNCwzNy4wNDk5MjAyIEM4LjIxMDY4MzI0LDM0LjgyNDUyODQgNi4zOTk3MzY4OCwzMy4wMTM1ODIgNC4xNzQzNDUwOCwzMy4wMTM1ODIgWiIgaWQ9InBiX3RibF8zLXR5cGVfdXBkLTEtZnVsbF9zdG9wIiAvPgogICAgICAgICAgICAgICAgPHBhdGggZD0iTTIzLjk0Nzk3MTgsMjMuMzE3NTQwMiBMMjEuNTYyODI2NCwyMy4zMTc1NDAyIEMyMS4yMzQ0MDMyLDIzLjMxNzU0MDIgMjAuOTY2NTQwMSwyMy4wNTIwMDY3IDIwLjk2NjU0MDEsMjIuNzIxMjUzOCBMMjAuOTY2NTQwMSwxNS4xMDIyOTc5IEwxNC4zNDQ1MDA0LDE4Ljg4NzMxOTIgQzE0LjA2MjY2MjEsMTkuMDUwMzY2IDEzLjcwMTYyOTIsMTguOTUyNTM4IDEzLjUzNjI1MzMsMTguNjcwNjk5MSBMMTIuMzQzNjgwNiwxNi42NDQyNTc1IEMxMi4yNjIxNTcsMTYuNTA2ODMyIDEyLjIzODg2NDIsMTYuMzQzNzg1MiAxMi4yODA3OTA5LDE2LjE5MDA1NDkgQzEyLjMyMDM4NzksMTYuMDM2MzI1MSAxMi40MjA1NDU1LDE1LjkwNTg4NzQgMTIuNTU3OTcxLDE1LjgyNjY5MjkgTDE5LjE4MDAxMDEsMTEuOTg4MDk5NCBMMTIuNTU3OTcxLDguMTUxODM1MTEgQzEyLjQyMDU0NTUsOC4wNzI2NDExMiAxMi4zMjAzODc5LDcuOTM5ODc0MzkgMTIuMjgwNzkwOSw3Ljc4NjE0NDAxIEMxMi4yMzg4NjQyLDcuNjMyNDE0MjMgMTIuMjYyMTU3LDcuNDY5MzY2ODkgMTIuMzQxMzUwOSw3LjMzMTk0MTM3IEwxMy41MzM5MjM3LDUuMzA1NDk5NzUgQzEzLjY5OTMwMDEsNS4wMjM2NjE0MyAxNC4wNjI2NjIxLDQuOTI4MTYxOTkgMTQuMzQ0NTAwNCw1LjA5MTIwOTM0IEwyMC45NjY1NDAxLDguODczOTAwOTEgTDIwLjk2NjU0MDEsMS4yNTQ5NDUwMSBDMjAuOTY2NTQwMSwwLjkyNjUyMTgxOCAyMS4yMzQ0MDMyLDAuNjU4NjU4NjU4IDIxLjU2MjgyNjQsMC42NTg2NTg2NTggTDIzLjk0Nzk3MTgsMC42NTg2NTg2NTggQzI0LjI3ODcyNDcsMC42NTg2NTg2NTggMjQuNTQ0MjU4MiwwLjkyNjUyMTgxOCAyNC41NDQyNTgyLDEuMjU0OTQ1MDEgTDI0LjU0NDI1ODIsOC44NzM5MDA5MSBMMzEuMTY2Mjk3OSw1LjA5MTIwOTM0IEMzMS40NDgxMzYyLDQuOTI4MTYxOTkgMzEuODA5MTY5MSw1LjAyMzY2MTQzIDMxLjk3NDU0NTUsNS4zMDU0OTk3NSBMMzMuMTY3MTE4Miw3LjMzMTk0MTM3IEMzMy4yNDg2NDEzLDcuNDY5MzY2ODkgMzMuMjcxOTM0MSw3LjYzMjQxNDIzIDMzLjIzMDAwNzQsNy43ODYxNDQwMSBDMzMuMTkwNDEwNCw3LjkzOTg3NDM5IDMzLjA5MDI1MjgsOC4wNzI2NDExMiAzMi45NTI4Mjc4LDguMTUxODM1MTEgTDI2LjMzMDc4ODIsMTEuOTg4MDk5NCBMMzIuOTUyODI3OCwxNS44MjQzNjM4IEMzMy4wODc5MjM3LDE1LjkwNTg4NzQgMzMuMTg4MDgxMywxNi4wMzYzMjUxIDMzLjIzMDAwNzQsMTYuMTkwMDU0OSBDMzMuMjY5NjA1LDE2LjM0Mzc4NTIgMzMuMjQ4NjQxMywxNi41MDY4MzIgMzMuMTY3MTE4MiwxNi42NDQyNTc1IEwzMS45NzQ1NDU1LDE4LjY3MDY5OTEgQzMxLjgwOTE2OTEsMTguOTUyNTM4IDMxLjQ0ODEzNjIsMTkuMDUwMzY2IDMxLjE2NjI5NzksMTguODg0OTg5NSBMMjQuNTQ0MjU4MiwxNS4xMDIyOTc5IEwyNC41NDQyNTgyLDIyLjcyMTI1MzggQzI0LjU0NDI1ODIsMjMuMDUyMDA2NyAyNC4yNzg3MjQ3LDIzLjMxNzU0MDIgMjMuOTQ3OTcxOCwyMy4zMTc1NDAyIFoiIGlkPSJwYl90YmxfMy10eXBlX3VwZC0xLWFzdGVyaXNrIiAvPgogICAgICAgICAgICA8L2c+CiAgICAgICAgPC9nPgogICAgPC9nPgo8L3N2Zz4=) col_vals_regex() | Matches(pattern='email', case_sensitive=False) | ^\[^@\s\]+@\[^@\s\]+\\\w+\$ | ![](data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMjVweCIgaGVpZ2h0PSIyNXB4IiB2aWV3Ym94PSIwIDAgMjUgMjUiIHZlcnNpb249IjEuMSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIiB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgc3R5bGU9InZlcnRpY2FsLWFsaWduOiBtaWRkbGU7Ij4KICAgIDxnIGlkPSJwYl90YmxfMy10YmwtMS11bmNoYW5nZWQiIHN0cm9rZT0ibm9uZSIgc3Ryb2tlLXdpZHRoPSIxIiBmaWxsPSJub25lIiBmaWxsLXJ1bGU9ImV2ZW5vZGQiPgogICAgICAgIDxnIGlkPSJwYl90YmxfMy10YmwtMS11bmNoYW5nZWQiIHRyYW5zZm9ybT0idHJhbnNsYXRlKDAuNTAwMDAwLCAwLjU3MDE0NykiPgogICAgICAgICAgICA8cmVjdCBpZD0icGJfdGJsXzMtdGJsLTEtUmVjdGFuZ2xlIiB4PSIwLjEyNTEzMjUwNiIgeT0iMCIgd2lkdGg9IjIzLjc0OTczNSIgaGVpZ2h0PSIyMy43ODk0NzM3IiAvPgogICAgICAgICAgICA8cGF0aCBkPSJNNS44MDM3NTA0Niw4LjE4MTk0NzM2IEMzLjc3MTkxODMyLDguMTgxOTQ3MzYgMi4xMTg3NTA0Niw5LjgzNDk1MzI4IDIuMTE4NzUwNDYsMTEuODY2OTQ3NCBDMi4xMTg3NTA0NiwxMy44OTg5NDE0IDMuNzcxOTE4MzIsMTUuNTUxOTQ3NCA1LjgwMzc1MDQ2LDE1LjU1MTk0NzQgQzcuODM1NTgyNiwxNS41NTE5NDc0IDkuNDg4NzUwNDYsMTMuODk4OTQxNCA5LjQ4ODc1MDQ2LDExLjg2Njk0NzQgQzkuNDg4NzUwNDYsOS44MzQ5NTMyOCA3LjgzNTUyODYzLDguMTgxOTQ3MzYgNS44MDM3NTA0Niw4LjE4MTk0NzM2IFogTTUuODAzNzUwNDYsMTQuODE0OTE1IEM0LjE3ODIxOTk3LDE0LjgxNDkxNSAyLjg1NTc4Mjg1LDEzLjQ5MjQ3NzggMi44NTU3ODI4NSwxMS44NjY5NDc0IEMyLjg1NTc4Mjg1LDEwLjI0MTQxNjkgNC4xNzgyMTk5Nyw4LjkxODk3OTc1IDUuODAzNzUwNDYsOC45MTg5Nzk3NSBDNy40MjkyODA5NSw4LjkxODk3OTc1IDguNzUxNzE4MDcsMTAuMjQxNDE2OSA4Ljc1MTcxODA3LDExLjg2Njk0NzQgQzguNzUxNzE4MDcsMTMuNDkyNDc3OCA3LjQyOTI4MDk1LDE0LjgxNDkxNSA1LjgwMzc1MDQ2LDE0LjgxNDkxNSBaIiBpZD0icGJfdGJsXzMtdGJsLTEtU2hhcGUiIGZpbGw9IiMwMDAwMDAiIGZpbGwtcnVsZT0ibm9uemVybyIgLz4KICAgICAgICAgICAgPHBhdGggZD0iTTEzLjk2MzgxODksOC42OTkzMzUgQzEzLjkzNjQ2MjEsOC43MDQzMDkyNSAxMy45MDkxMDU5LDguNzExNzY5NjggMTMuODg0MjM1OSw4LjcxOTIzMDc0IEMxMy43ODIyNzA0LDguNzM2NjM5NjcgMTMuNjg3NzY1NCw4Ljc3NjQzMTE1IDEzLjYwNTY5NTYsOC44Mzg2MDUxOCBMMTAuMjQzMzE1NiwxMS4zODUyNTk4IEMxMC4wNzY2ODg2LDExLjUwNDYzNDMgOS45NzcyMDk5MywxMS42OTg2MTgxIDkuOTc3MjA5OTMsMTEuOTAyNTQ5MSBDOS45NzcyMDk5MywxMi4xMDY0ODA3IDEwLjA3NjY4ODYsMTIuMzAwNDYzOSAxMC4yNDMzMTU2LDEyLjQxOTgzODMgTDEzLjYwNTY5NTYsMTQuOTY2NDkzIEMxMy44OTE2OTcsMTUuMTgwMzcyNSAxNC4yOTcwNzI5LDE1LjEyMzE3MjEgMTQuNTEwOTUxNywxNC44MzcxNzA3IEMxNC43MjQ4MzEzLDE0LjU1MTE2OTIgMTQuNjY3NjMwOSwxNC4xNDU3OTQgMTQuMzgxNjI5NCwxMy45MzE5MTQ1IEwxMi41MzEzMjU3LDEyLjUzOTIxMjcgTDIxLjg4MTI0OTUsMTIuNTM5MjEyNyBMMjEuODgxMjQ5NSwxMS4yNjU4ODU0IEwxMi41MzEzMjU3LDExLjI2NTg4NTQgTDE0LjM4MTYyOTQsOS44NzMxODM2NCBDMTQuNjM3Nzg3Miw5LjcxNjUwNDUzIDE0Ljc0OTcwMDYsOS40MDA2NjAxNCAxNC42NDc3MzUxLDkuMTE3MTQ1NTMgQzE0LjU0ODI1NjQsOC44MzM2MzE1NiAxNC4yNjIyNTUsOC42NTk1NDM1MiAxMy45NjM4MTg5LDguNjk5MzM1IFoiIGlkPSJwYl90YmxfMy10YmwtMS1hcnJvdyIgZmlsbD0iIzAwMDAwMCIgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTUuOTI5MjMwLCAxMS44OTQ3MzcpIHJvdGF0ZSgtMTgwLjAwMDAwMCkgdHJhbnNsYXRlKC0xNS45MjkyMzAsIC0xMS44OTQ3MzcpICIgLz4KICAgICAgICA8L2c+CiAgICA8L2c+Cjwvc3ZnPg==) | -- | -- | -- | -- | -- | -- | -- | -- |
|  Owner: data-governanceVersion: 1.0.0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  **Notes** STEP 1 (not_applicable) Not applicable -- The column expression `Matches(pattern='email', case_sensitive=False)` does not resolve to any columns. STEP 2 (not_applicable) Not applicable -- The column expression `Matches(pattern='email', case_sensitive=False)` does not resolve to any columns. |  |  |  |  |  |  |  |  |  |  |  |  |  |

The result has a validation for each table, with all of them in one report. The `customers` table passes, the `orders` table has a failing test unit in each step, and the steps of the `products` table are inactive, since they don't apply to it. The result can also be checked in code:

``` python
print(result.passed)
print(result.failing_tables())
print(result.not_applicable_tables())
```

    False
    ['orders']
    ['products']

A table's own validation is available by its name (e.g., `result["orders"]`), with all the methods of a [`Validate`](../reference/Validate.md#pointblank.Validate) object, such as [`get_step_report()`](../reference/Validate.get_step_report.md#pointblank.Validate.get_step_report) and [`get_data_extracts()`](../reference/Validate.get_data_extracts.md#pointblank.Validate.get_data_extracts).

## See Also

[StandardResult](../reference/StandardResult.md#pointblank.StandardResult)  
The results of applying a standard to the tables of a source.

[Contract](../reference/Contract.md#pointblank.Contract)  
A declarative contract for one particular table.

[tbl_matches()](../reference/tbl_matches.md#pointblank.tbl_matches)  
Select tables whose names match a regular expression.

[in_schema()](../reference/in_schema.md#pointblank.in_schema)  
Select the tables in a database schema.
