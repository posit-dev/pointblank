# Data Standards

A [data contract](contracts.md) describes one particular table. Many data quality rules aren't about one table, though: *every* email column should hold valid addresses, *every* dimension table should have unique rows, and *every* `*_id` column should be complete. Writing those rules into a contract for each table means copying them again and again, and remembering to copy them for each new table.

A **data standard** is a validation plan that's written once and applied to many tables. Pointblank's [Standard](../../reference/Standard.md#pointblank.Standard) class combines:

1.  **Validation steps** that use column selectors, so each step checks the matching columns of each table (whatever they're called)
2.  **A table selector** that chooses the tables to validate: all the tables in a database schema, every table whose name follows a pattern, or every file in a directory
3.  **Metadata**: a name, a version, an owner, and the consumers who depend on the standard

Applying a standard finds the tables, validates each one separately, and gives back one result for all of them. The tables are found anew each time, so a standard applied on a schedule picks up new tables without any change to it.

## Writing a Standard

Let's write a standard for email columns. An address must be present and must look like an address. The [`matches()`](../../reference/matches.md#pointblank.matches) column selector finds the email columns of each table: `email` in one table, `customer_email` and `billing_email` in another.

``` python
import pointblank as pb
import polars as pl

email_standard = pb.Standard(
    name="email-fields",
    version="1.0.0",
    owner="data-governance",
    steps=[
        pb.Step("col_vals_not_null", columns=pb.matches("email")),
        pb.Step("col_vals_regex", columns=pb.matches("email"), pattern=r"^[^@\s]+@[^@\s]+\.\w+$"),
    ],
    thresholds=pb.Thresholds(warning=1, error=0.2),
)

email_standard
```

    Standard(name='email-fields', version='1.0.0', steps=2, applies_to=tbl_everything())

The steps are [`Step`](../../reference/Step.md#pointblank.Step) objects, as in a contract, and any validation method can be used. A [`Steps`](../../reference/Steps.md#pointblank.Steps) object works too, so a step library that's already used with [`add_steps()`](../../reference/Validate.add_steps.md#pointblank.Validate.add_steps) can become a standard.

## Applying a Standard

The simplest source of tables is a dictionary of names to tables. Here are three tables: the `orders` table has a missing address and a malformed one, and the `products` table has no email column at all.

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
        "billing_email": ["ana@example.com"] * 4,
    }
)

products = pl.DataFrame({"sku": ["A-1", "B-2"], "price": [9.99, 24.50]})

result = email_standard.apply({"customers": customers, "orders": orders, "products": products})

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

86.36%

2026-12-09 22:15:46 UTC

[](#pb-mv-run-1-e692c8dd "1. customers (PASS)")[](#pb-mv-run-2-e692c8dd "2. orders (ERROR)")[](#pb-mv-run-3-e692c8dd "3. products (N/A)")

STEPS

PASS

FAIL

Health Score

1PolarscustomersStandard: email-fields v1.0.0

2026-12-09 22:15:46 UTC

2

2

0

100%

[TABLE]

2PolarsordersStandard: email-fields v1.0.0

2026-12-09 22:15:46 UTC

4

2

2

81.25%

ERROR

[TABLE]

3PolarsproductsStandard: email-fields v1.0.0

2026-12-09 22:15:46 UTC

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

[`apply()`](../../reference/Standard.apply.md#pointblank.Standard.apply) gives a [`StandardResult`](../../reference/StandardResult.md#pointblank.StandardResult) with a validation for each table, all in one report. Each table's section has its own validation report, named with the table's name and labeled with the standard. The `orders` table's section is open, since its steps failed: each of the standard's steps was expanded into one step for each of its two email columns. The `products` table is marked `N/A`, since the standard doesn't apply to it.

Printing the result gives a summary of the tables:

``` python
print(result)
```

    StandardResult: email-fields v1.0.0 (3 tables)
      customers  2 steps  passed
      orders     4 steps  error
      products   not applicable
    All passed: no (2 of 3 tables passed)

The verdicts are also available in code, which is what a scheduled job needs:

``` python
print(result.passed)
print(result.failing_tables())
print(result.not_applicable_tables())
```

    False
    ['orders']
    ['products']

## Choosing the Tables

A standard's `applies_to=` argument takes a **table selector**, which is to the tables of a source what a column selector is to the columns of a table:

| Table selector | Selects the tables |
|----|----|
| [`tbl_starts_with()`](../../reference/tbl_starts_with.md#pointblank.tbl_starts_with) | whose names start with some text |
| [`tbl_ends_with()`](../../reference/tbl_ends_with.md#pointblank.tbl_ends_with) | whose names end with some text |
| [`tbl_contains()`](../../reference/tbl_contains.md#pointblank.tbl_contains) | whose names contain some text |
| [`tbl_matches()`](../../reference/tbl_matches.md#pointblank.tbl_matches) | whose names match a regular expression |
| [`tbl_everything()`](../../reference/tbl_everything.md#pointblank.tbl_everything) | every table |
| [`in_schema()`](../../reference/in_schema.md#pointblank.in_schema) | in a database schema |

The name selectors aren't case-sensitive by default (use `case_sensitive=True` to change that). Selectors are combined with `&` (and), `|` (or), `-` (difference), and `~` (not), just as column selectors are. Without `applies_to=`, a standard applies to every table of the source.

Before applying a standard to a large source, [`find_tables()`](../../reference/Standard.find_tables.md#pointblank.Standard.find_tables) shows which tables it would validate, without reading any of them:

``` python
tables = {
    "customers": customers,
    "orders": orders,
    "orders_tmp": orders,
    "products": products,
}

email_standard.find_tables(tables, applies_to=pb.tbl_everything() - pb.tbl_ends_with("_tmp"))
```

    ['customers', 'orders', 'products']

The `applies_to=` of [apply()](../../reference/Standard.apply.md#pointblank.Standard.apply) and `find_tables()` takes precedence over the standard's own, so one standard can be pointed at different groups of tables.

## Sources of Tables

Besides a dictionary, the source of a standard can be a database, a directory of files, a glob pattern, or a list of files.

### A Directory of Files

The `.csv` and `.parquet` files of a directory are its tables, named by the file names without their extensions. The files are read lazily (as Polars `LazyFrame`s), so the tables of a large directory aren't all held in memory at once.

``` python
import tempfile
from pathlib import Path

landing = Path(tempfile.mkdtemp())

customers.write_csv(landing / "customers.csv")
orders.write_parquet(landing / "orders.parquet")
products.write_csv(landing / "products.csv")

email_standard.apply(landing).failing_tables()
```

    ['orders']

A glob pattern such as `"data/marts/*.parquet"` selects some of the files of a directory, and a list of paths names the files exactly.

### A Database

An Ibis connection (or a connection string without a `::table` part, such as `"duckdb:///warehouse.ddb"`) gives the tables of a database. Let's make a DuckDB database with a table in its default schema (`main`) and three in a `marts` schema.

``` python
import ibis

con = ibis.duckdb.connect()
con.raw_sql("CREATE SCHEMA marts")

con.create_table("raw_events", pl.DataFrame({"event_id": [1, 1, 2]}))
con.create_table(
    "dim_customers",
    pl.DataFrame({"customer_id": [1, 2, 3], "region": ["EU", "US", None]}),
    database="marts",
)
con.create_table(
    "dim_products",
    pl.DataFrame({"product_id": [10, 11], "category": ["toys", "books"]}),
    database="marts",
)
con.create_table(
    "fct_sales",
    pl.DataFrame({"customer_id": [1, 2, 2], "product_id": [10, 10, 11]}),
    database="marts",
)

dim_standard = pb.Standard(
    name="dimension-tables",
    steps=[
        pb.Step("rows_distinct"),
        pb.Step("col_vals_not_null", columns=pb.everything()),
    ],
    applies_to=pb.in_schema("marts") & pb.tbl_starts_with("dim_"),
)

dim_standard.find_tables(con)
```

    ['marts.dim_customers', 'marts.dim_products']

The tables of the default schema are always listed. Those of another schema are listed when the selector names the schema with [`in_schema()`](../../reference/in_schema.md#pointblank.in_schema), and they're named with their schema (as with `marts.dim_customers`).

``` python
dim_result = dim_standard.apply(con)

dim_result.failing_tables()
```

    ['marts.dim_customers']

The missing region fails the `dim_customers` table. A table that can't be read (such as a view whose query fails) doesn't stop the others from being validated: it's recorded in the result's `errors` dictionary, with the exception that was raised, and it counts as a failing table.

## Steps That Don't Apply

A standard is meant for tables with different columns, so a step whose column selector matches none of a table's columns doesn't apply to that table. The step stays in the table's validation as an inactive step with a "Not applicable" note, so the report shows that it was considered:

``` python
result["products"]
```

| Pointblank Validation |  |  |  |  |  |  |  |  |  |  |  |  |  |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| Standard: email-fields v1.0.0 PolarsproductsWARNING1ERROR0.2CRITICAL-- |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  |  | STEP | COLUMNS | VALUES | TBL | EVAL | UNITS | PASS | FAIL | W | E | C | EXT |
| \#4CA64C66 | 1 |  col_vals_not_null       col_vals_not_null() | Matches(pattern='email', case_sensitive=False) | -- |  | -- | -- | -- | -- | -- | -- | -- | -- |
| \#4CA64C66 | 2 |  col_vals_regex        col_vals_regex() | Matches(pattern='email', case_sensitive=False) | ^\[^@\s\]+@\[^@\s\]+\\\w+\$ |  | -- | -- | -- | -- | -- | -- | -- | -- |
|  Owner: data-governanceVersion: 1.0.0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  **Notes** STEP 1 (not_applicable) Not applicable -- The column expression `Matches(pattern='email', case_sensitive=False)` does not resolve to any columns. STEP 2 (not_applicable) Not applicable -- The column expression `Matches(pattern='email', case_sensitive=False)` does not resolve to any columns. |  |  |  |  |  |  |  |  |  |  |  |  |  |

Inactive steps don't count toward [`all_passed()`](../../reference/Validate.all_passed.md#pointblank.Validate.all_passed) or the health and dimension scores, so a table that a standard doesn't apply to passes. That's why [`not_applicable_tables()`](../../reference/StandardResult.not_applicable_tables.md#pointblank.StandardResult.not_applicable_tables) is worth a look: a table listed there wasn't checked at all, which may mean that a selector is narrower than intended.

A column that's named with a string is required, though. If a table doesn't have it, the step can't be evaluated, which counts as a failure:

``` python
id_standard = pb.Standard(
    name="order-ids",
    steps=[pb.Step("col_vals_not_null", columns="order_id")],
)

id_standard.apply({"customers": customers, "orders": orders}).failing_tables()
```

    ['customers']

So use a column selector for a column that some tables may not have, and a column name for a column that every table must have.

## Working with the Results

A [StandardResult](../../reference/StandardResult.md#pointblank.StandardResult) is a kind of [`MultiValidate`](../../reference/MultiValidate.md#pointblank.MultiValidate) object, with a run for each table, so everything in the [Multiple Validations](../post-interrogation/multiple-validations.md) guide works with it. The health score of each table shows how far each one is from meeting the standard:

``` python
result.get_health_score(by="tbl_name")
```

    {'customers': 100.0, 'orders': 81.25}

The `products` table isn't in the dictionary, since it has no steps to score. The scores of the data quality dimensions work the same way, with [`get_dimension_scores(by="tbl_name")`](../../reference/MultiValidate.get_dimension_scores.md#pointblank.MultiValidate.get_dimension_scores), and [`get_dataframe()`](../../reference/MultiValidate.get_dataframe.md#pointblank.MultiValidate.get_dataframe) gives all the results as one DataFrame:

``` python
result.get_dataframe(shape="summary")
```

shape: (3, 9)

| run | tbl_name | label | time_end | status | steps | steps_passed | steps_failed | health_score |
|----|----|----|----|----|----|----|----|----|
| i64 | str | str | datetime\[μs, UTC\] | str | i64 | i64 | i64 | f64 |
| 1 | "customers" | "Standard: email-fields v1.0.0" | 2026-12-09 22:15:46.520101 UTC | "passed" | 2 | 2 | 0 | 100.0 |
| 2 | "orders" | "Standard: email-fields v1.0.0" | 2026-12-09 22:15:46.530071 UTC | "error" | 4 | 2 | 2 | 81.25 |
| 3 | "products" | "Standard: email-fields v1.0.0" | 2026-12-09 22:15:46.530610 UTC | "passed" | 2 | 0 | 0 | null |

Each table's own validation is available by name, with all the methods of a [`Validate`](../../reference/Validate.md#pointblank.Validate) object. For instance, the rows of the `orders` table that failed the third step (the address check of `customer_email`) are:

``` python
result["orders"].get_data_extracts(i=3, frame=True)
```

shape: (2, 4)

| \_row_num\_ | order_id | customer_email | billing_email     |
|-------------|----------|----------------|-------------------|
| u32         | i64      | str            | str               |
| 2           | 11       | null           | "ana@example.com" |
| 3           | 12       | "bo@example"   | "ana@example.com" |

To follow the tables over time, write each table's validation to a results file with [`write_results()`](../../reference/write_results.md#pointblank.write_results) after each run. Reading the files back with [`StandardResult.from_files()`](../../reference/MultiValidate.from_files.md#pointblank.MultiValidate.from_files) brings back all the reports, and [`get_scorecard()`](../../reference/MultiValidate.get_scorecard.md#pointblank.MultiValidate.get_scorecard) shows the trend of each table's dimension scores.

## Trying a Standard on One Table

[`validate()`](../../reference/Standard.validate.md#pointblank.Standard.validate) checks a single table against a standard, which is a quick way to try a standard before applying it to a whole source. [`to_validate()`](../../reference/Standard.to_validate.md#pointblank.Standard.to_validate) compiles a standard into a [`Validate`](../../reference/Validate.md#pointblank.Validate) object without interrogating it, so that checks only one table needs can be added:

``` python
(
    email_standard.to_validate(orders, tbl_name="orders")
    .col_vals_gt(columns="order_id", value=0)
    .interrogate()
)
```

[TABLE]

The validation has the standard's steps, thresholds, and metadata, followed by the added step.

## Keeping Standards in YAML

A standard that many teams depend on is best kept under version control, where changes to it are reviewed. [`to_yaml()`](../../reference/Standard.to_yaml.md#pointblank.Standard.to_yaml) writes a standard to a YAML file (and gives back the YAML text):

``` python
standards_dir = Path(tempfile.mkdtemp())

print(email_standard.to_yaml(standards_dir / "email-fields.yaml"))
```

    standard:
      name: email-fields
      version: 1.0.0
      owner: data-governance
      steps:
      - col_vals_not_null:
          columns:
            python: pb.matches('email')
      - col_vals_regex:
          columns:
            python: pb.matches('email')
          pattern: ^[^@\s]+@[^@\s]+\.\w+$
      thresholds:
        warning: 1
        error: 0.2

The column selectors are written as `python:` blocks, and so is the `applies_to=` table selector. [`from_yaml()`](../../reference/Standard.from_yaml.md#pointblank.Standard.from_yaml) reads the file back into the same standard:

``` python
pb.Standard.from_yaml(standards_dir / "email-fields.yaml") == email_standard
```

    True

The selector functions (and `pb.col()` and `pb.ref()`) are read without running any code, so a standard from someone else can be read safely. Any other Python code in a `python:` block is only run with `allow_python=True`, which is for standards you trust. A standard can also be written by hand. A step without arguments can be given by its method's name alone, and `thresholds:` takes the same shorthands as [`Validate(thresholds=)`](../../reference/Validate.md#pointblank.Validate):

``` yaml
standard:
  name: dimension-tables
  version: 2.0.0
  owner: data-platform
  applies_to:
    python: pb.in_schema('marts') & pb.tbl_starts_with('dim_')
  steps:
    - rows_distinct
    - col_vals_not_null:
        columns:
          python: pb.everything()
  thresholds: 1
```

[`to_dict()`](../../reference/Standard.to_dict.md#pointblank.Standard.to_dict) and [`from_dict()`](../../reference/Standard.from_dict.md#pointblank.Standard.from_dict) do the same with a dictionary, for standards kept in some other format (such as JSON).

## A Registry of Standards

An organization usually has more than one standard. A [`StandardsRegistry`](../../reference/StandardsRegistry.md#pointblank.StandardsRegistry) reads every standard in a directory (its `.yaml` and `.yml` files, and those of its subdirectories, so standards can be grouped by team or domain). Let's add a standard for ID columns to the directory:

``` python
pb.Standard(
    name="id-columns",
    version="1.2.0",
    owner="data-platform",
    steps=[
        pb.Step("col_vals_not_null", columns=pb.ends_with("_id")),
        pb.Step("rows_distinct", columns_subset=pb.ends_with("_id")),
    ],
).to_yaml(standards_dir / "id-columns.yaml")

registry = pb.StandardsRegistry(standards_dir)

registry
```

    StandardsRegistry: /tmp/tmpi54ckusf (2 standards)
      email-fields  v1.0.0, 2 steps, applies to every table  [email-fields.yaml]
      id-columns    v1.2.0, 2 steps, applies to every table  [id-columns.yaml]

The names of the standards must be unique within a registry, and a file that can't be read as a standard is an error that names the file, so a registry is a check of its files as well. [`apply_all()`](../../reference/StandardsRegistry.apply_all.md#pointblank.StandardsRegistry.apply_all) applies each standard to the tables of a source, and gives back the result of each one by name:

``` python
results = registry.apply_all(landing)

{name: result.failing_tables() for name, result in results.items()}
```

    {'email-fields': ['orders'], 'id-columns': []}

Each result has its own report, with a header that tells whether the standard passed: the numbers of tables that passed, failed, weren't applicable, and couldn't be read, their health score, and a strip with a block for each table (which links to that table's section):

``` python
results["id-columns"]
```

Standard: id-columns v1.2.0

PASS

TABLES

3

PASS

2

FAIL

0

Not applicable

1

Health Score

100%

2026-12-09 22:15:47 UTC

[](#pb-mv-run-1-20360f9e "1. customers (PASS)")[](#pb-mv-run-2-20360f9e "2. orders (PASS)")[](#pb-mv-run-3-20360f9e "3. products (N/A)")

STEPS

PASS

FAIL

Health Score

1Polars (LazyFrame)customersStandard: id-columns v1.2.0

2026-12-09 22:15:47 UTC

2

2

0

100%

[TABLE]

2Polars (LazyFrame)ordersStandard: id-columns v1.2.0

2026-12-09 22:15:47 UTC

2

2

0

100%

[TABLE]

3Polars (LazyFrame)productsStandard: id-columns v1.2.0

2026-12-09 22:15:47 UTC

2

0

0

--

N/A

|  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| Standard: id-columns v1.2.0 Polars (LazyFrame)products |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  |  | STEP | COLUMNS | VALUES | TBL | EVAL | UNITS | PASS | FAIL | W | E | C | EXT |
| \#4CA64C66 | 1 |  col_vals_not_null       col_vals_not_null() | EndsWith(text='\_id', case_sensitive=False) | -- |  | -- | -- | -- | -- | -- | -- | -- | -- |
| \#4CA64C66 | 2 |  rows_distinct         rows_distinct() | E, n, d, s, W, i, t, h, (, t, e, x, t, =, ', \_, i, d, ', ,, , c, a, s, e, \_, s, e, n, s, i, t, i, v, e, =, F, a, l, s, e, ) | -- |  | -- | -- | -- | -- | -- | -- | -- | -- |
|  Owner: data-platformVersion: 1.2.0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  **Notes** STEP 1 (not_applicable) Not applicable -- The column expression `EndsWith(text='_id', case_sensitive=False)` does not resolve to any columns. STEP 2 (not_applicable) Not applicable -- The column expression `EndsWith(text='_id', case_sensitive=False)` does not resolve to any columns. |  |  |  |  |  |  |  |  |  |  |  |  |  |

[`find_tables()`](../../reference/StandardsRegistry.find_tables.md#pointblank.StandardsRegistry.find_tables) shows the tables that each standard would validate, and a standard is available by name, as with `registry["id-columns"]`.

## Applying Standards from the Command Line

A scheduled job doesn't need a Python script to apply standards. The `pb standard apply` command applies a standard (a YAML file) or every standard of a directory to a source, and prints a summary of each result:

``` bash
pb standard apply standards/ --source landing/ --fail-on error
```

     FAIL   Standard: email-fields v1.0.0
    Tables: 3   ● Pass: 1   ● Fail: 1   ○ Not applicable: 1

         TABLE       STEPS   PASS   FAIL   HEALTH SCORE        LEVEL
     ─────────────────────────────────────────────────────────────────
      ●   orders          4      2      2   ━━━━━━━━── 81.25%   ERROR
      ●   customers       2      2      0   ━━━━━━━━━━ 100%
      ○   products        --      --      --   --                   N/A

     PASS   Standard: id-columns v1.2.0
    Tables: 3   ● Pass: 2   ● Fail: 0   ○ Not applicable: 1

         TABLE       STEPS   PASS   FAIL   HEALTH SCORE      LEVEL
     ───────────────────────────────────────────────────────────────
      ●   customers       2      2      0   ━━━━━━━━━━ 100%
      ●   orders          2      2      0   ━━━━━━━━━━ 100%
      ○   products        --      --      --   --                 N/A

    Exiting with error due to error or critical validation failures (Standard: email-fields v1.0.0)

The `--source` is a database connection string (without a `::table` part, as in `duckdb:///warehouse.ddb`), a directory, a glob pattern, or a file (give `--source` more than once for several files). With `--fail-on`, the exit code is 1 when a table reached that threshold level, or when a table couldn't be read. These options save the results:

- `--output-html` saves the HTML report (with a directory of standards, it's a directory, with a report for each standard)
- `--write-results` writes a results file for each table's validation (with a directory of standards, in a subdirectory for each one), so that [`pb report`](../the-pointblank-cli/cli-reporting-on-many-runs.md) can follow the tables over time

Two more commands help with keeping a registry: `pb standard list standards/` lists the standards of a directory, with their versions, owners, and files, and `pb standard tables standards/ --source landing/` lists the tables that each standard would validate, without reading any of them.
