# Expression-Based Validation

While Pointblank offers many specialized validation functions for common data quality checks,
sometimes you need more flexibility for complex validation requirements. This is where
expression-based validation with [`Validate.col_vals_expr()`](../../reference/Validate.col_vals_expr.md#pointblank.Validate.col_vals_expr) comes in.

The [`Validate.col_vals_expr()`](../../reference/Validate.col_vals_expr.md#pointblank.Validate.col_vals_expr) method allows you to:

* combine multiple conditions in a single validation step
* access row-wise values across multiple columns

Now let's explore how to use these capabilities through a collection of examples!

# Basic Usage

At its core, [`Validate.col_vals_expr()`](../../reference/Validate.col_vals_expr.md#pointblank.Validate.col_vals_expr) validates whether an expression evaluates to `True` for
each row in your data. Here's a simple example:

```{.python .cell-code}
import pointblank as pb
import polars as pl

# Load small_table dataset as a Polars DataFrame
small_table_pl = pb.load_dataset(dataset="small_table", tbl_type="polars")

(
    pb.Validate(data=small_table_pl)
    .col_vals_expr(

        # Use Polars expression syntax ---
        expr=pl.col("d") > pl.col("a") * 50,
        brief="Column `d` should be at least 50 times larger than `a`."
    )
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

In this example, we're validating that for each row, the value in column `d` is at least 50 times
larger than the value in column `a`.

# Notes on Expression Syntax

The expression syntax depends on your table type:

* **Polars**: uses Polars expression syntax with `pl.col("column_name")`
* **Pandas**: uses standard Python/NumPy syntax

The expression should:

* evaluate to a boolean result for each row
* reference columns using the appropriate syntax for your table type
* use standard operators (`+`, `-`, `*`, `/`, `>`, `<`, `==`, etc.)
* not include assignments

# Complex Expressions

The real power of [`Validate.col_vals_expr()`](../../reference/Validate.col_vals_expr.md#pointblank.Validate.col_vals_expr) comes with complex expressions that would be
difficult to represent using the standard validation functions:

```{.python .cell-code}
# Load game_revenue dataset as a Polars DataFrame
game_revenue_pl = pb.load_dataset(dataset="game_revenue", tbl_type="polars")

(
    pb.Validate(data=game_revenue_pl)
    .col_vals_expr(

        # Use Polars expression syntax ---
        expr=(pl.col("session_duration") > 20) | (pl.col("item_revenue") > 10),
        brief="Sessions should be either long (>20 min) or high-value (>$10)."
    )
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

This validates that either the session duration is longer than 20 minutes OR the item revenue is
greater than \$10.

# Example: Multiple Conditions

You can create sophisticated validations with multiple conditions:

```{.python .cell-code}
# Create a simple Polars DataFrame
employee_df = pl.DataFrame({
    "age": [25, 30, 15, 40, 35],
    "income": [50000, 75000, 0, 100000, 60000],
    "years_experience": [3, 8, 0, 15, 7]
})

(
    pb.Validate(data=employee_df, tbl_name="employee_data")
    .col_vals_expr(

        # Complex condition with multiple comparisons ---
        expr=(
            (pl.col("age") >= 18) &
            (pl.col("income") / (pl.col("years_experience") + 1) <= 25000)
        ),
        brief="Adults should have reasonable income-to-experience ratios."
    )
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

# Example: Handling Null Values

When working with expressions, consider how to handle null/missing values:

```{.python .cell-code}
(
    pb.Validate(data=small_table_pl)
    .col_vals_expr(

        # Check for nulls before division ---
        expr=(pl.col("c").is_not_null()) & ((pl.col("c") / pl.col("a")) > 1.5),
        brief="Ratio of `c`/`a` should exceed 1.5 (when `c` is not null)."
    )
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

# Checks Written in SQL

A row-level rule can also be written as a SQL condition with
[`Validate.col_vals_sql()`](../../reference/Validate.col_vals_sql.md#pointblank.Validate.col_vals_sql). The condition is what would go after `WHERE`
in a query, and each row of the table is a test unit:

```{.python .cell-code}
(
    pb.Validate(data=small_table_pl)
    .col_vals_sql("d > a * 50")
    .col_vals_sql("c >= 3 OR c IS NULL")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The condition is shown in the validation report, along with the columns it uses. Since it's a
string, the same rule can be shared with people who write SQL and kept in a
[YAML configuration](../yaml/yaml-reference.md) without any Python code.

A row where the condition is `NULL` (here, a row where `c` is null in `c >= 3`) fails, as in the
other validation methods. Either allow for it in the condition, as above, or use `na_pass=True` so
that only a condition that's false makes a row fail (which is how a SQL `CHECK` constraint works).

The condition is evaluated by the table's own backend, so the same check runs in the database for a
DuckDB table:

```{.python .cell-code}
small_table_duckdb = pb.load_dataset(dataset="small_table", tbl_type="duckdb")

(
    pb.Validate(data=small_table_duckdb)
    .col_vals_sql("d > a * 50")
    .col_vals_sql("c >= 3 OR c IS NULL")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

## SQL Dialects

Each type of table has its own SQL: Polars SQL for Polars DataFrames and LazyFrames (and for
pyarrow tables, which are read by Polars), the database's SQL for Ibis tables, and Spark SQL for
PySpark DataFrames. Comparisons, `AND`/`OR`/`NOT`, `IS NULL`, `IN`, `BETWEEN`, `LIKE`, and
arithmetic are written the same way in all of them. These are the places where they differ:

|                      | Polars           | DuckDB                   | SQLite                   | Spark SQL                |
| -------------------- | ---------------- | ------------------------ | ------------------------ | ------------------------ |
| A quoted column name | `"my col"`       | `"my col"`               | `"my col"`               | `` `my col` ``           |
| A regular expression | `name ~ '^a'`    | `name ~ '^a'`            | not available            | `name RLIKE '^a'`        |
| An aggregate         | `age > AVG(age)` | `age > AVG(age) OVER ()` | `age > AVG(age) OVER ()` | `age > AVG(age) OVER ()` |
| A boolean result     | `true`/`false`   | `true`/`false`           | `1`/`0`                  | `true`/`false`           |

In Spark SQL, text in double quotes is a string rather than a column name, so `"my col" > 1`
compares two values without an error. In Polars, an aggregate such as `AVG(age)` is computed over
the whole table. For other tables it
has to be written as a window (`OVER ()`), and a bare aggregate is an evaluation error. A pandas
DataFrame isn't supported; for one, use [`Validate.col_vals_expr()`](../../reference/Validate.col_vals_expr.md#pointblank.Validate.col_vals_expr)
with a function (e.g., `lambda df: df["a"] > 1`).

The condition must be a single expression on the values of a row. Text after it, a `;`, an
unmatched parenthesis, or a subquery is an evaluation error, rather than being ignored or run. For
an Ibis table, the condition is parsed with sqlglot and the SQL sent to the database is generated
from it, so it can't add to the query that Pointblank builds. A condition that can't be evaluated
(e.g., one with a column that isn't in the table) marks its step as having an evaluation error,
with a note that explains why, and the other steps are still interrogated.

# Best Practices

Here are some tips and tricks for effectively using expression-based validation with
[`Validate.col_vals_expr()`](../../reference/Validate.col_vals_expr.md#pointblank.Validate.col_vals_expr).

## Document Your Expressions

Always provide clear documentation in the `brief=` parameter:

```{.python .cell-code}
(
    pb.Validate(data=small_table_pl)
    .col_vals_expr(
        expr=pl.col("d") > pl.col("a") * 1.5,

        # Document which columns are being compared ---
        brief="Column `d` should be at least 1.5 times larger than column `a`."
    )
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

## Handle Edge Cases

Consider potential edge cases like division by zero or nulls:

```{.python .cell-code}
(
    pb.Validate(data=small_table_pl)
    .col_vals_expr(

        # Check denominator before division ---
        expr=(pl.col("a") != 0) & (pl.col("d") / pl.col("a") > 1.5),
        brief="Ratio of `d`/`a` should exceed 1.5 (avoiding division by zero)."
    )
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

## Test on Small Datasets First

When developing complex expressions, test on a small sample of your data first to ensure your logic
is correct before applying it to large datasets.

# Conclusion

The [`Validate.col_vals_expr()`](../../reference/Validate.col_vals_expr.md#pointblank.Validate.col_vals_expr) method provides a powerful way to implement complex validation
logic in Pointblank when standard validation methods aren't sufficient. By leveraging expressions,
you can create sophisticated data quality checks tailored to your specific requirements, combining
conditions across multiple columns and applying transformations as needed.

This flexibility makes expression-based validation an essential tool for addressing complex data
quality scenarios in your validation workflows.
