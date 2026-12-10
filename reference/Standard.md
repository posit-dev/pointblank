# Standard

A validation plan that's written once and applied to many tables.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/standard.py#L851-L1879)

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
- a glob pattern (e.g., `"data/marts/*.parquet"`), a list of paths to CSV and Parquet files, or the path of one such file

A table of a directory or a list of files is named by the file name without its extension (e.g., `orders` for `orders.parquet`), or by its file name or path when that name is shared (as with `orders.csv` and `orders.parquet`). Files are read lazily (as Polars `LazyFrame`s), so the tables of a large source aren't all held in memory at once. The tables of a database are those of its default schema, plus the tables of every schema named with [in_schema()](../reference/in_schema.md#pointblank.in_schema) in the selector. A table outside the default schema is named with its schema (e.g., `"analytics.customers"`).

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

2026-12-10 01:31:23 UTC

[](#pb-mv-run-1-13592879 "1. customers (PASS)")[](#pb-mv-run-2-13592879 "2. orders (ERROR)")[](#pb-mv-run-3-13592879 "3. products (N/A)")

STEPS

PASS

FAIL

Health Score

1PolarscustomersStandard: email-fields v1.0.0

2026-12-10 01:31:23 UTC

2

2

0

100%

[TABLE]

2PolarsordersStandard: email-fields v1.0.0

2026-12-10 01:31:23 UTC

2

0

2

62.5%

ERROR

[TABLE]

3PolarsproductsStandard: email-fields v1.0.0

2026-12-10 01:31:23 UTC

2

0

0

--

N/A

|  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| Standard: email-fields v1.0.0 PolarsproductsWARNING1ERROR0.2CRITICAL-- |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  |  | STEP | COLUMNS | VALUES | TBL | EVAL | UNITS | PASS | FAIL | W | E | C | EXT |
| \#4CA64C66 | 1 |  col_vals_not_null       col_vals_not_null() | Matches(pattern='email', case_sensitive=False) | -- |  | -- | -- | -- | -- | -- | -- | -- | -- |
| \#4CA64C66 | 2 |  col_vals_regex        col_vals_regex() | Matches(pattern='email', case_sensitive=False) | ^\[^@\s\]+@\[^@\s\]+\\\w+\$ |  | -- | -- | -- | -- | -- | -- | -- | -- |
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
