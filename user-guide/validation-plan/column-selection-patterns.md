# Column Selection Patterns

Data validation often requires working with columns in flexible ways. Pointblank offers two powerful
approaches:

1.  Applying validation rules across multiple columns: validate many columns with a single rule
2.  Comparing values between columns: create validations that compare values across different columns

This guide covers both approaches in detail with practical examples.

# Part 1: Applying Rules Across Multiple Columns

Many of Pointblank's validation methods perform column-level checks. These methods provide the
`columns=` parameter, which accepts not just a single column name but multiple columns through
various selection methods.

Why is this useful? Often you'll want to perform the same validation check (e.g., checking that
numerical values are all positive) across multiple columns. Rather than defining the same rules
multiple times, you can map the validation across those columns in a single step.

Let's explore this using the `game_revenue` dataset:

*\[Rich HTML output --- view on the documentation site\]*

## Using a List of Column Names

The simplest way to validate multiple columns is to provide a list to the `columns=` parameter. In
the `game_revenue` dataset, we have two columns with numerical data: `item_revenue` and
`session_duration`. If we expect all values in both columns to be greater than `0`, we can write:

```{.python .cell-code}
import pointblank as pb

(
    pb.Validate(data=pb.load_dataset("game_revenue"))
    .col_vals_gt(
        columns=["item_revenue", "session_duration"],
        value=0
    )
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The validation report shows two validation steps were created from a single method call! All
validation parameters are shared across all generated steps, including thresholds and briefs:

```{.python .cell-code}
(
    pb.Validate(data=pb.load_dataset("game_revenue"))
    .col_vals_gt(
        columns=["item_revenue", "session_duration"],
        value=0,
        thresholds=(0.1, 0.2, 0.3),
        brief="`{col}` must be greater than zero."
    )
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

In this example, you can see that the validation report displays customized briefs for each column
("`item_revenue` must be greater than zero." and "`session_duration` must be greater than zero."),
automatically substituting the column name using the `{col}` placeholder in the brief template. This
feature is particularly helpful when reviewing reports, as it provides clear, human-readable
descriptions of what each validation step is checking. When working with multiple columns through a
single validation call, these dynamically generated briefs make your validation reports more
understandable for both technical and non-technical stakeholders.

## Using Pointblank's Column Selectors

For more advanced column selection, Pointblank provides selector functions that resolve columns
based on:

* text patterns in column names
* column position
* column data type

Two common selectors, [starts\_with()](../../reference/starts_with.md#pointblank.starts_with) and [ends\_with()](../../reference/ends_with.md#pointblank.ends_with), resolve columns based on text patterns in
column names.

The `game_revenue` dataset has three columns starting with "item": `item_type`, `item_name`, and
`item_revenue`. Let's check that these columns contain no missing values:

```{.python .cell-code}
(
    pb.Validate(data=pb.load_dataset("game_revenue"))
    .col_vals_not_null(columns=pb.starts_with("item"))
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Three validation steps were automatically created because three columns matched the pattern.

The complete list of column selectors includes:

* [starts\_with()](../../reference/starts_with.md#pointblank.starts_with)
* [ends\_with()](../../reference/ends_with.md#pointblank.ends_with)
* [contains()](../../reference/contains.md#pointblank.contains)
* [`matches()`](../../reference/matches.md#pointblank.matches)
* [everything()](../../reference/everything.md#pointblank.everything)
* [first\_n()](../../reference/first_n.md#pointblank.first_n)
* [last\_n()](../../reference/last_n.md#pointblank.last_n)

## Combining Column Selectors

Column selectors can be combined for more powerful selection. To do this, use the [col()](../../reference/col.md#pointblank.col) helper
function with logical operators:

* `&` (*and*)
* `|` (*or*)
* `-` (*difference*)
* `~` (*not*)

For example, to select all columns except the first four:

```{.python .cell-code}
col_selection = pb.col(pb.everything() - pb.first_n(4))

(
    pb.Validate(data=pb.load_dataset("game_revenue"))
    .col_vals_not_null(
        columns=col_selection,
        thresholds=(1, 0.05, 0.1)
    )
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

This selects every column except the first four, resulting in seven validation steps.

## Narwhals Selectors

Pointblank also supports column selectors from the
[Narwhals](https://narwhals-dev.github.io/narwhals/) library, which include:

* [`matches()`](../../reference/matches.md#pointblank.matches)
* `by_dtype()`
* `boolean()`
* `categorical()`
* `datetime()`
* `numeric()`
* `string()`

Here's an example selecting all numeric columns:

```{.python .cell-code}
import narwhals.selectors as ncs

(
    pb.Validate(data=pb.load_dataset("game_revenue"))
    .col_vals_gt(
        columns=ncs.numeric(),
        value=0
    )
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

And selecting all string columns matching `"item_"`:

```{.python .cell-code}
(
    pb.Validate(data=pb.load_dataset("game_revenue"))
    .col_vals_not_null(columns=pb.col(ncs.string() & ncs.matches("item_")))
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

This example demonstrates the power of combining Narwhals selectors with logical operators. By using
`ncs.string()` to select string columns and then filtering with `ncs.matches("item_")`, we can
precisely target text columns with specific naming patterns. This type of targeted selection is
particularly valuable when working with wide datasets that have consistent column naming
conventions, allowing you to apply appropriate validation rules to logically grouped columns without
explicitly listing each one.

## Caveats for Using Column Selectors

While column selectors are powerful, there are some caveats. If a selector doesn't match any
columns, the validation won't fail but will show an 'explosion' in the report:

```{.python .cell-code}
(
    pb.Validate(data=pb.load_dataset("game_revenue"))
    .col_vals_not_null(columns=pb.starts_with("items"))
    .col_vals_gt(columns="item_revenue", value=0)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Notice that although there was a problem with Step 1 (that should be addressed), the interrogation
did move on to Step 2 without complication.

To mitigate uncertainty, include validation steps that check for the existence of key columns with
[`Validate.col_exists()`](../../reference/Validate.col_exists.md#pointblank.Validate.col_exists) or verify the schema with [`Validate.col_schema_match()`](../../reference/Validate.col_schema_match.md#pointblank.Validate.col_schema_match).

# Part 2: Comparing Values Between Columns

Sometimes you need to compare values across different columns rather than against fixed values.
Pointblank enables this through the [col()](../../reference/col.md#pointblank.col) helper function.

Let's look at examples using the `small_table` dataset:

*\[Rich HTML output --- view on the documentation site\]*

## Using `col()`{.qd-no-link} to Specify a Comparison Column

While we typically use validation methods to compare column values against fixed values:

```python
...
.col_vals_gt(columns="a", value=2, ...)
...
```

We can also compare values between columns by using [col()](../../reference/col.md#pointblank.col) in the `value=` parameter:

```python
...
.col_vals_gt(columns="a", value=pb.col("x"), ...)
...
```

This checks that each value in column `a` is greater than the corresponding value in column [x](../../reference/geo.x.md#pointblank.geo.x).
Here's a concrete example:

```{.python .cell-code}
(
    pb.Validate(data=pb.load_dataset("small_table"))
    .col_vals_gt(
        columns="d",
        value=pb.col("c")
    )
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Notice that the validation report shows both column names (`d` and `c`). There are two failing test
units because of missing values in column `c`. When comparing across columns, missing values in
either column can cause failures.

To handle missing values, use `na_pass=True`:

```{.python .cell-code}
(
    pb.Validate(data=pb.load_dataset("small_table"))
    .col_vals_gt(
        columns="d",
        value=pb.col("c"),
        na_pass=True
    )
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Now all tests pass.

The following validation methods accept a [col()](../../reference/col.md#pointblank.col) expression in their `value=` parameter:

* [`Validate.col_vals_gt()`](../../reference/Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt)
* [`Validate.col_vals_lt()`](../../reference/Validate.col_vals_lt.md#pointblank.Validate.col_vals_lt)
* [`Validate.col_vals_ge()`](../../reference/Validate.col_vals_ge.md#pointblank.Validate.col_vals_ge)
* [`Validate.col_vals_le()`](../../reference/Validate.col_vals_le.md#pointblank.Validate.col_vals_le)
* [`Validate.col_vals_eq()`](../../reference/Validate.col_vals_eq.md#pointblank.Validate.col_vals_eq)
* [`Validate.col_vals_ne()`](../../reference/Validate.col_vals_ne.md#pointblank.Validate.col_vals_ne)

## Using `col()` in Range Checks

For range validations via [`Validate.col_vals_between()`](../../reference/Validate.col_vals_between.md#pointblank.Validate.col_vals_between) and [`Validate.col_vals_outside()`](../../reference/Validate.col_vals_outside.md#pointblank.Validate.col_vals_outside) you
can use a mix of column references and fixed values:

```{.python .cell-code}
(
    pb.Validate(data=pb.load_dataset("small_table"))
    .col_vals_between(
        columns="d",
        left=pb.col("c"),
        right=10_000,
        na_pass=True
    )
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The validation report shows the range as `[c, 10000]`, indicating that the lower bound comes from
column `c` while the upper bound is fixed at `10000`.

# Advanced Examples: Combining Both Approaches

The true power comes from combining both approaches: validating multiple columns and using
cross-column comparisons:

```{.python .cell-code}
validation = (
    pb.Validate(data=pb.load_dataset("small_table"))
    .col_vals_gt(
        columns=["c", "d"],
        value=pb.col("a"),
        na_pass=True
    )
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

This creates validation steps checking that values in both columns `d` and `e` are greater than
their corresponding values in column `a`.

# Fields and Lists

A field of a struct column is given by its path, wherever a column name goes:
`columns="address.country"` checks the `country` field of the `address` column, and
`pb.col("address.country")` compares against it. The lengths and the elements of a list column are
checked with [`list_len()`](../../reference/list_len.md#pointblank.list_len) and [`elements()`](../../reference/elements.md#pointblank.elements) in
`columns=` (e.g., `columns=pb.elements("tags")`). The
[Checking Nested Data](../advanced-validation/nested-data.md) page has the details.

# Points and Geometry Measures

A point made from a longitude column and a latitude column is given to `columns=` with
[`geo.point()`](../../reference/geo.point.md#pointblank.geo.point) (e.g., `columns=pb.geo.point(lon="lon", lat="lat")`),
and the measures of a geometry column with [`geo.area()`](../../reference/geo.area.md#pointblank.geo.area),
[`geo.length()`](../../reference/geo.length.md#pointblank.geo.length), [`geo.n_points()`](../../reference/geo.n_points.md#pointblank.geo.n_points),
[`geo.x()`](../../reference/geo.x.md#pointblank.geo.x), [`geo.y()`](../../reference/geo.y.md#pointblank.geo.y),
[`geo.inscribed_radius()`](../../reference/geo.inscribed_radius.md#pointblank.geo.inscribed_radius), and
[`geo.clearance()`](../../reference/geo.clearance.md#pointblank.geo.clearance) (e.g.,
`columns=pb.geo.area("geometry")` in [`Validate.col_vals_gt()`](../../reference/Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt)). The
[Validating Geospatial Data](../advanced-validation/geospatial-data.md) page has the
details.

# Conclusion

Pointblank provides flexible approaches to working with columns:

1.  Column selection: validate multiple columns with a single validation rule
2.  Cross-column comparison: compare values between columns

These capabilities allow you to:

* write more concise validation code
* apply consistent validation rules across similar columns
* create dynamic validations that check relationships between columns
* build comprehensive data quality checks with minimal code

By getting familiar with these techniques, you can create more elegant and powerful validation plans
while also reducing repetition in your code.
