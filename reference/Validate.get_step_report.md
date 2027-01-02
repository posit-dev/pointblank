# Validate.get\_step\_report()

Get a detailed report for a single validation step.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L32861-L33398)

```python
Validate.get_step_report(
    i,
    columns_subset=None,
    header=":default:",
    limit=10,
)
```

The [get\_step\_report()](Validate.get_step_report.md#pointblank.Validate.get_step_report) method returns a report of what went well---or what failed
spectacularly---for a given validation step. The report includes a summary of the validation
step and a detailed breakdown of the interrogation results. The report is presented as a GT
table object, which can be displayed in a notebook or exported to an HTML file.

`<i class="callout-icon"></i>`{=html}

Warning

The [get\_step\_report()](Validate.get_step_report.md#pointblank.Validate.get_step_report) method is still experimental. Please report any issues you encounter
in the [Pointblank issue tracker](https://github.com/posit-dev/pointblank/issues).

## Parameters

::: {.definition-list}

* `i: int`
  - The step number for which to get the report.
* `columns_subset: str | list[str] | Column | None = None`
  - The columns to display in a step report that shows errors in the input table. By default
    all columns are shown (`None`). If a subset of columns is desired, we can provide a list
    of column names, a string with a single column name, a `Column` object, or a
    `ColumnSelector` object. The last two options allow for more flexible column selection
    using column selector functions. Errors are raised if the column names provided don't
    match any columns in the table (when provided as a string or list of strings) or if
    column selector expressions don't resolve to any columns.
* `header: str = ":default:"`
  - Options for customizing the header of the step report. The default is the `":default:"`
    value which produces a header with a standard title and set of details underneath. Aside
    from this default, free text can be provided for the header. This will be interpreted as
    Markdown text and transformed internally to HTML. You can provide any of three templating
    elements: `{title}`, `{details}`, and `{map}`. The default header has the template
    `"{title}{details}"` so you can easily start from that and modify as you see fit. The
    report of a geospatial step with failing rows has the template `"{title}{details}{map}"`
    instead, where `{map}` is a map of the failing rows (see the *Maps of Geospatial Steps*
    section); use `header="{title}{details}"` to leave the map out. If you don't want a
    header at all, you can set `header=None` to remove it entirely.
* `limit: int | None = 10`
  - The number of rows to display for those validation steps that check values in rows (the
    `col_vals_*()` validation steps). The default is `10` rows and the limit can be removed
    entirely by setting `limit=None`.

:::

## Returns

::: {.definition-list}

* `GT | str`
  - A GT table object that represents the detailed report for the validation step. A step
    that has no results to report gives a message (a string) instead: one that was
    inactive, or one that couldn't be evaluated (the message has the reason).

:::

## Types Of Step Reports

The [get\_step\_report()](Validate.get_step_report.md#pointblank.Validate.get_step_report) method produces a report based on the *type* of validation step.
The following column-value or row-based validation step validation methods will produce a
report that shows the rows of the data that failed:

* [`col_vals_gt()`](Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt)
* [`col_vals_ge()`](Validate.col_vals_ge.md#pointblank.Validate.col_vals_ge)
* [`col_vals_lt()`](Validate.col_vals_lt.md#pointblank.Validate.col_vals_lt)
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
* [`col_vals_str_len()`](Validate.col_vals_str_len.md#pointblank.Validate.col_vals_str_len)
* [`col_vals_in_table()`](Validate.col_vals_in_table.md#pointblank.Validate.col_vals_in_table)
* [`col_vals_expr()`](Validate.col_vals_expr.md#pointblank.Validate.col_vals_expr)
* [`col_vals_sql()`](Validate.col_vals_sql.md#pointblank.Validate.col_vals_sql)
* [`col_missing_coded()`](Validate.col_missing_coded.md#pointblank.Validate.col_missing_coded)
* [`col_missing_only_coded()`](Validate.col_missing_only_coded.md#pointblank.Validate.col_missing_only_coded)
* [`col_missing_consistent()`](Validate.col_missing_consistent.md#pointblank.Validate.col_missing_consistent)
* [`conjointly()`](Validate.conjointly.md#pointblank.Validate.conjointly)
* [`prompt()`](Validate.prompt.md#pointblank.Validate.prompt)
* [`rows_complete()`](Validate.rows_complete.md#pointblank.Validate.rows_complete)

The [`rows_distinct()`](Validate.rows_distinct.md#pointblank.Validate.rows_distinct) validation step will produce a
report that shows duplicate rows (or duplicate values in one or a set of columns as defined
in that method's `columns_subset=` parameter.

The [`col_schema_match()`](Validate.col_schema_match.md#pointblank.Validate.col_schema_match) validation step will
produce a report that shows the schema of the data table and the schema of the validation
step. The report will indicate whether the schemas match or not.

The [`tbl_match()`](Validate.tbl_match.md#pointblank.Validate.tbl_match) and
[`tbl_reconcile()`](Validate.tbl_reconcile.md#pointblank.Validate.tbl_reconcile) validation steps will produce a
report comparing the target table to the comparison table, with samples of the rows (or key
groups) that differ.

The remaining validation steps check the table, or a column, as a whole. Each produces a
summary report with the measured value(s) beside the expected value(s):

* the aggregate methods (e.g., [`col_sum_gt()`](Validate.col_sum_gt.md#pointblank.Validate.col_sum_gt),
  [`col_avg_eq()`](Validate.col_avg_eq.md#pointblank.Validate.col_avg_eq),
  [`col_sd_le()`](Validate.col_sd_le.md#pointblank.Validate.col_sd_le)): the computed aggregate value
* [`col_exists()`](Validate.col_exists.md#pointblank.Validate.col_exists): the column's position in the table
  (and, if it's missing, the closest-matching column name)
* [`row_count_match()`](Validate.row_count_match.md#pointblank.Validate.row_count_match) and
  [`col_count_match()`](Validate.col_count_match.md#pointblank.Validate.col_count_match): the row or column count
* [`col_pct_null()`](Validate.col_pct_null.md#pointblank.Validate.col_pct_null) and
  [`col_pct_missing()`](Validate.col_pct_missing.md#pointblank.Validate.col_pct_missing): the number and percentage
  of null or missing values
* [`data_freshness()`](Validate.data_freshness.md#pointblank.Validate.data_freshness): the most recent datetime
  value and its age
* [`specially()`](Validate.specially.md#pointblank.Validate.specially): the number of passing and failing test
  units

## Maps Of Geospatial Steps

The report of a geospatial step that checks each row (e.g.,
[`col_vals_geo_valid()`](Validate.col_vals_geo_valid.md#pointblank.Validate.col_vals_geo_valid) or
[`col_vals_geo_in_region()`](Validate.col_vals_geo_in_region.md#pointblank.Validate.col_vals_geo_in_region)) has, when the
step has failing rows, a map of them under the header. It's a static SVG image:

* the failing rows are in red, with the row numbers of those shown in the table, and the
  other rows near them are in grey
* the locations that the reasons in the `pb_reason_` column name (e.g., where a polygon
  intersects itself) are small crosses
* longitudes and latitudes are drawn over the country boundaries, and projected
  coordinates have a scale bar in the units of their CRS

The map covers the bulk of the table, so that a far-off row doesn't shrink the rest to a
dot. A failing row outside it is a marker at the map's edge that points towards it, with its
distance. Longitudes are shifted to \[0, 360) when that's narrower (as for tracks across the
Pacific).

A map of a geometry column needs shapely, and one of a `pb.geo.point()` is drawn without it
(but with no country boundaries). The geometries of an in-memory table are all drawn (up to
5,000 other rows, sampled if there are more). For the spatial column of a DuckDB, PostGIS,
or BigQuery table, the map's bounds are computed in the database, which sends only the
rows in the map; other lazy tables send their first 10,000 rows.

## Examples

Let's create a validation plan with a few validation steps and interrogate the data. With
that, we'll have a look at the validation reporting table for the entire collection of
steps and what went well or what failed.

```{.python .cell-code}
import pointblank as pb

validation = (
    pb.Validate(
        data=pb.load_dataset(dataset="small_table", tbl_type="pandas"),
        tbl_name="small_table",
        label="Example for the get_step_report() method",
        thresholds=(1, 0.20, 0.40)
    )
    .col_vals_lt(columns="d", value=3500)
    .col_vals_between(columns="c", left=1, right=8)
    .col_vals_gt(columns="a", value=3)
    .col_vals_regex(columns="b", pattern=r"[0-9]-[a-z]{3}-[0-9]{3}")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

There were four validation steps performed, where the first three steps had failing test
units and the last step had no failures. Let's get a detailed report for the first step by
using the [get\_step\_report()](Validate.get_step_report.md#pointblank.Validate.get_step_report) method.

```{.python .cell-code}
validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

The report for the first step is displayed. The report includes a summary of the validation
step and a detailed breakdown of the interrogation results. The report provides details on
what the validation step was checking, the extent to which the test units failed, and a
table that shows the failing rows of the data with the column of interest highlighted.

The second and third steps also had failing test units. Reports for those steps can be
viewed by using `get_step_report(i=2)` and `get_step_report(i=3)` respectively.

The final step did not have any failing test units. A report for the final step can still be
viewed by using `get_step_report(i=4)`. The report will indicate that every test unit passed
and a prview of the target table will be provided.

```{.python .cell-code}
validation.get_step_report(i=4)
```

*\[Rich HTML output --- view on the documentation site\]*

If you'd like to trim down the number of columns shown in the report, you can provide a
subset of columns to display. For example, if you only want to see the columns `a`, `b`, and
`c`, you can provide those column names as a list.

```{.python .cell-code}
validation.get_step_report(i=1, columns_subset=["a", "b", "c"])
```

*\[Rich HTML output --- view on the documentation site\]*

If you'd like to increase or reduce the maximum number of rows shown in the report, you can
provide a different value for the `limit` parameter. For example, if you'd like to see only
up to 5 rows, you can set `limit=5`.

```{.python .cell-code}
validation.get_step_report(i=3, limit=5)
```

*\[Rich HTML output --- view on the documentation site\]*

Step 3 actually had 7 failing test units, but only the first 5 rows are shown in the step
report because of the `limit=5` parameter.
