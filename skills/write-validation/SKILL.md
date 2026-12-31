---
name: write-validation
description: >
  Write data-validation plans with Pointblank. Covers choosing the
  right validation methods for each data quality concern, composing
  multi-step plans, setting thresholds and actions, using segments,
  conditional steps, handling nulls and missing values, and extracting
  results. Use when building or improving a validation workflow.
license: MIT
compatibility: Requires Python >=3.10, pointblank installed.
metadata:
  author: rich-iannone
  version: "1.0"
  tags:
    - data-validation
    - data-quality
    - validation-plan
    - thresholds
    - actions
---

# Write Validation

Skill for composing effective data-validation plans with Pointblank.
A validation plan is a sequence of steps that check different aspects
of your data, organized to catch issues early and report clearly.

## Quick start

```python
import pointblank as pb

validation = (
    pb.Validate(
        data=df,
        tbl_name="orders",
        label="Order validation",
        thresholds=pb.Thresholds(warning=0.01, error=0.05),
    )
    # Structural checks first
    .col_exists(columns=["order_id", "amount", "status"])
    .row_count_match(count=1000, tol=50)

    # Value checks
    .col_vals_gt(columns="amount", value=0)
    .col_vals_not_null(columns="order_id")
    .col_vals_in_set(columns="status", set=["pending", "shipped", "delivered"])

    # Execute
    .interrogate()
)
```

## Skill directory structure

```
skills/write-validation/
+-- SKILL.md                       <- This file
+-- references/
    +-- step-selection-guide.md    <- Which method for which concern
    +-- thresholds-and-actions.md  <- Configuring failure responses
```

## When to use what

| Data quality concern              | Recommended method                   |
| --------------------------------- | ------------------------------------ |
| Column exists                     | `col_exists`                         |
| Schema matches expectations       | `col_schema_match`                   |
| Expected row count                | `row_count_match`                    |
| Expected column count             | `col_count_match`                    |
| No null values                    | `col_vals_not_null`                  |
| All null (placeholder column)     | `col_vals_null`                      |
| No empty/whitespace-only strings  | `col_vals_not_blank`                 |
| Empty strings (field left blank)  | `col_vals_blank`                     |
| No duplicate rows                 | `rows_distinct`                      |
| No near-duplicate text            | `rows_near_distinct`                 |
| All rows complete (no nulls)      | `rows_complete` (`blank_is_null=True` to count blank strings) |
| Values above/below a bound        | `col_vals_gt/lt/ge/le`               |
| Values in a numeric range         | `col_vals_between`                   |
| Values outside a range            | `col_vals_outside`                   |
| Values from an allowed set        | `col_vals_in_set`                    |
| Values found in a lookup table    | `col_vals_in_table`                  |
| Values not in a forbidden set     | `col_vals_not_in_set`                |
| Values match a pattern            | `col_vals_regex`                     |
| String length within bounds       | `col_vals_str_len`                   |
| Values match a format (email etc) | `col_vals_within_spec`               |
| Values are monotonically ordered  | `col_vals_increasing/decreasing`     |
| No outliers (spikes)              | `col_vals_not_outlier` (`window=` for a trend) |
| Like several reference runs       | `col_vals_within_runs` (`runs=`, `keys=`) |
| Null percentage within budget     | `col_pct_null`                       |
| Structured missingness            | `col_pct_missing`, `col_missing_coded`, `col_missing_only_coded`, `col_missing_consistent` with `MissingSpec` |
| Aggregate comparison (sum, avg)   | `col_sum_eq`, `col_avg_gt`, etc.     |
| Data is recent enough             | `data_freshness`                     |
| Table matches another table       | `tbl_match` (`keys=`, `tolerance=`)  |
| Totals agree with a source table  | `tbl_reconcile`                      |
| Multiple conditions per row       | `conjointly`                         |
| Custom logic                      | `specially`                          |
| LLM-based semantic check          | `prompt`                             |
| Score from a model or function    | `col_vals_scored`                    |
| Chat data well formed             | `col_vals_chat_format`               |
| No overlap with a benchmark       | `rows_not_contaminated`              |
| Geometries or points valid        | `col_vals_geo_valid` (`pb.geo.point(lon=, lat=)` for two columns) |
| Locations inside a region         | `col_vals_geo_in_region` (bbox, country code, `"land"`, polygon, a table of polygons, or `pb.col()` for a region in each row) |
| Geometries of the expected type   | `col_vals_geo_type`                  |
| Geometry column in the right CRS  | `col_geo_crs_match`                  |
| Coordinates precise enough        | `col_vals_geo_precision`             |
| No rows stacked at one location   | `col_vals_geo_not_stacked` (`within=` for near copies) |
| No bad GPS fixes along a track    | `col_vals_geo_speed` (`max_speed=`, `order_by=`, `by=`) |
| Polygons don't overlap each other | `col_vals_geo_not_overlapping` (`max_overlap=`) |
| Polygons form a valid coverage    | `col_vals_geo_coverage` (`gap_width=`; `match_vertices=False` for only overlaps and gaps) |
| Lines meet at junctions           | `col_vals_geo_not_dangling` (`tolerance=`) |
| Lines meet only at vertices       | `col_vals_geo_noded` (`at="ends"` for a routing graph) |
| No rows far from all the others   | `col_vals_geo_not_isolated` (`max_distance=`, `min_rows=`) |

For text corpora, RAG data, and model training sets, see the
`check-training-data` skill.

## Core concepts

### Ordering your steps

Organize validation steps from structural to semantic:

1. **Schema checks** -- `col_exists`, `col_schema_match`,
   `col_count_match`, `row_count_match`
2. **Completeness checks** -- `col_vals_not_null`, `col_vals_not_blank`,
   `rows_complete`, `col_pct_null`, `col_missing_*`
3. **Uniqueness checks** -- `rows_distinct`, `rows_near_distinct`
4. **Value-range checks** -- `col_vals_gt`, `col_vals_between`, etc.
5. **Format checks** -- `col_vals_regex`, `col_vals_within_spec`,
   `col_vals_str_len`, `col_vals_chat_format`
6. **Set membership** -- `col_vals_in_set`, `col_vals_not_in_set`,
   `col_vals_in_table`
7. **Cross-column checks** -- `conjointly`, `col_vals_expr`,
   `col_vals_sql`
8. **Aggregate checks** -- `col_sum_eq`, `col_avg_gt`, `tbl_reconcile`
9. **Freshness checks** -- `data_freshness`
10. **Custom/semantic checks** -- `specially`, `prompt`,
    `col_vals_scored`, `rows_not_contaminated`

This order means structural problems surface first before
value-level checks run.

### Handling nulls

By default, null values count as failures in value checks. Control
this per step:

```python
# Nulls count as failures (default)
.col_vals_gt(columns="amount", value=0)

# Nulls are treated as passing
.col_vals_gt(columns="amount", value=0, na_pass=True)
```

For structured missingness (sentinel values like -999, "N/A"):

```python
missing_spec = pb.MissingSpec(
    reasons={-999: "not collected", -1: "redacted"},
    null_is_missing=True,
    null_reason="unknown",
)

.col_vals_gt(columns="measurement", value=0, missing=missing_spec)
.col_pct_missing(columns="measurement", missing=missing_spec, max_pct=0.10)
```

### Segmented validation

Break validation into groups to see which segments fail. Each
segment becomes its own step in the report:

```python
# One step per distinct value of "region"
.col_vals_gt(columns="revenue", value=0, segments="region")

# Only some values
.col_vals_gt(columns="revenue", value=0, segments=("region", ["north", "south"]))

# Combine values into groups (seg_group goes inside the tuple)
.col_vals_gt(
    columns="revenue",
    value=0,
    segments=("region", pb.seg_group([["north", "south"], ["east", "west"]])),
)
```

### Conditional steps

Skip steps dynamically based on the data:

```python
# Only run if the column exists
.col_vals_gt(
    columns="new_feature",
    value=0,
    active=pb.has_columns("new_feature"),
)

# Only run if the table has enough rows
.rows_distinct(active=pb.has_rows(min=100))
```

### Pre-processing data

Transform data before a check with `pre`:

```python
.col_vals_gt(
    columns="price",
    value=0,
    pre=lambda df: df.filter(pl.col("status") == "active"),
)
```

Steps with `pre=` are left out of `get_sundered_data()` and
`get_row_flags()`, since their rows can't be matched to the target
table. Wrap a function that only filters, reorders, or changes values
in `pb.row_preserving(...)` to keep the step in.

To check only some rows, a SQL filter is simpler:
`pre=pb.where("status = 'active'")` keeps the rows where the condition
is true (in the backend's SQL, as for `col_vals_sql()`). Its steps are
kept in row flags and sundering, it's written exactly by `to_code()`
and `to_yaml()`, and it works in YAML without `allow_python=True`.

### Nested data

A field of a struct column is given by its path, anywhere a column
name goes (`columns=`, `pb.col()`, `columns_subset=`, `col_exists`).
The lengths and the elements of a list column are checked with
`pb.list_len()` and `pb.elements()` in `columns=`:

```python
(
    pb.Validate(data=orders)
    .col_vals_in_set(columns="address.country", set=["CA", "US", "MX"])
    .col_vals_between(columns=pb.list_len("items"), left=1, right=50)
    # Every element passes (an empty list passes)
    .col_vals_gt(columns=pb.elements("items.price"), value=0)
    # At least one element passes (an empty list fails)
    .col_vals_in_set(columns=pb.elements("tags", how="any"), set=["sale"])
    .interrogate()
)
```

Each row is one test unit, so row flags and sundering work as usual.
A null list follows `na_pass=`. `list_len()` works with the value
checks and the aggregates; `elements()` only with the checks of each
value on its own (comparisons, ranges, sets, null checks, regex, specs,
string lengths). A column whose own name has a dot is used before a
path. Polars, pyarrow, pandas with `ArrowDtype` columns, Ibis, and
PySpark are supported; pandas `object` columns of dicts and lists
aren't.

### Geospatial data

A point made from a longitude and a latitude column is given with
`pb.geo.point()` (keyword-only), and a geometry column (GeoPandas,
WKB, WKT with `format="wkt"`, GeoArrow, GeoParquet, or a DuckDB or
PostGIS geometry) by its name. The measures `pb.geo.area()`,
`length()`, `n_points()`, `x()`, `y()`, `inscribed_radius()` (half the
width of a sliver), and `clearance()` (small for spikes) go in
`columns=` of the comparison methods (`area()` and `length()` take
`geodesic=True` for metres, from longitudes and latitudes):

```python
point = pb.geo.point(lon="lon", lat="lat")

(
    pb.Validate(data=depots)
    # In range, not empty, not at (0, 0)
    .col_vals_geo_valid(columns=point)
    # A country code, "land", a bbox (xmin, ymin, xmax, ymax), WKT, or a GeoDataFrame
    .col_vals_geo_in_region(columns=point, region="CA")
    # Or each row's own country code, or its key in a table of polygons
    .col_vals_geo_in_region(columns=point, region=pb.col("country"))
    .col_vals_geo_in_region(
        columns=point, region=pb.col("district"), ref_table=districts, ref_column="name"
    )
    # Not geocoded only to a town, and not many at one location
    .col_vals_geo_precision(columns=point, min_decimals=3)
    .col_vals_geo_not_stacked(columns=point, max_rows=2)
    # Or near copies: no more than 2 rows within 0.001 degrees (about 110 m) of each row
    .col_vals_geo_not_stacked(columns=point, max_rows=2, within=0.001)
    # Not far from all the others: at least 1 other row within 0.5 degrees (about 55 km)
    # (`min_rows=3` finds small clusters far from the others too)
    .col_vals_geo_not_isolated(columns=point, max_distance=0.5)
    .interrogate()
)

(
    pb.Validate(data=pings)
    # Bad GPS fixes: faster than 150 km/h from the row before on each van's track
    .col_vals_geo_speed(columns=point, max_speed=150, order_by="time", by="van")
    .interrogate()
)

(
    pb.Validate(data=zones)  # A GeoDataFrame, or the path of a GeoParquet file
    # A jump of over 180° fails unless `allow_antimeridian_jump=True`;
    # `orientation="ccw"` checks the winding (GeoJSON), and `crs_area=True`
    # the CRS's area of use (needs pyproj)
    .col_vals_geo_valid(columns="geometry", orientation="ccw")
    # `dims="xy"` fails geometries with Z or M values
    .col_vals_geo_type(columns="geometry", types=["Polygon", "MultiPolygon"], dims="xy")
    .col_geo_crs_match(columns="geometry", crs="EPSG:4326")
    .col_vals_gt(columns=pb.geo.area("geometry"), value=0)
    # Slivers: a thin polygon has a small inscribed radius
    .col_vals_ge(columns=pb.geo.inscribed_radius("geometry"), value=0.0001)
    .interrogate()
)

(
    pb.Validate(data=districts)
    # Polygons that should tile an area: touching passes, sharing an area fails
    # (`max_overlap=` is an area in the CRS's units, squared)
    .col_vals_geo_not_overlapping(columns="geometry", max_overlap=1000)
    # A valid coverage: shared edges with the same vertices on both sides, and
    # no gap narrower than `gap_width=` (in the CRS's units)
    .col_vals_geo_coverage(columns="geometry", gap_width=1)
    # Only no overlaps and no gap narrower than 1, whether or not the vertices
    # match (for polygons digitized apart)
    .col_vals_geo_coverage(columns="geometry", gap_width=1, match_vertices=False)
    .interrogate()
)

(
    pb.Validate(data=roads)
    # Lines that should meet: no end within `tolerance=` of a line that it
    # doesn't touch (an undershoot or an overshoot)
    .col_vals_geo_not_dangling(columns="geometry", tolerance=1)
    # Lines that meet only at their vertices: no crossing, T-junction or
    # shared stretch without a vertex there
    .col_vals_geo_noded(columns="geometry")
    .interrogate()
)
```

Shapely is needed for geometries in memory and for any region but a
bbox (`pip install "pointblank[geo]"`). The step report's
`pb_reason_` column says why each row failed (e.g., a
self-intersection and where it is), and the note of an in-region step
counts the failing points that would pass with latitude and longitude
swapped, or with the sign of a coordinate changed. The step report
has a map of the failing rows under its header. DuckDB and PostGIS
tables are checked in the database, and so is a BigQuery `GEOGRAPHY`
(but for the checks across rows, which read it as WKB). PySpark
DataFrames are checked on the executors (which need shapely); other
backends collect the distinct values. In a `Schema`, a geometry
column's type is `"geometry"` (any CRS) or `"geometry[EPSG:4326]"`.

### Reusable bundles of steps

`pb.Steps` records steps (with the same methods as `Validate`) that
can be added to any validation with `add_steps()`:

```python
id_checks = (
    pb.Steps()
    .col_vals_not_null(columns="id")
    .rows_distinct(columns_subset="id")
)

(
    pb.Validate(data=df)
    .add_steps(id_checks)
    .col_vals_gt(columns="amount", value=0)
    .interrogate()
)
```

`add_steps(*steps, active=None, thresholds=None, exclude=None,
columns_map=None)` can override the bundle's thresholds, skip steps,
or rename columns. The `pb.rag` functions return `Steps` bundles too.

### Thresholds

Set thresholds at three severity levels:

```python
# Global thresholds (apply to all steps)
pb.Validate(
    data=df,
    thresholds=pb.Thresholds(warning=0.01, error=0.05, critical=0.25),
)

# Per-step override
.col_vals_gt(
    columns="amount",
    value=0,
    thresholds=pb.Thresholds(warning=5, error=20),
)
```

- Values `< 1`: fraction of failing test units (e.g., `0.05` = 5%)
- Values `>= 1`: absolute count of failures (e.g., `5` = 5 rows)
- `True`: any failure triggers (equivalent to `1`)

### Actions

Trigger responses when thresholds are exceeded:

```python
pb.Actions(
    warning="Warning: {col} step {step} at {time}",
    error=lambda: send_alert("Data quality error"),
    critical=[
        pb.send_slack_notification(webhook_url="https://..."),
        "Critical failure in {col}",
    ],
    highest_only=True,  # only fire the highest triggered level
)
```

Template variables: `{type}`, `{level}`, `{step}` (or `{i}`), `{col}`
(or `{column}`), `{val}` (or `{value}`), `{time}`.

### Final actions

Run after all steps complete, with access to the full summary:

```python
def check_overall():
    summary = pb.get_validation_summary()
    if summary and summary["n_failing_steps"] > 0:
        send_report(summary)

pb.Validate(
    data=df,
    final_actions=pb.FinalActions(check_overall),
)
```

### Comparing against reference data

Track drift by comparing current data to a reference table:

```python
validation = (
    pb.Validate(data=current_df, reference=previous_df)
    .col_sum_eq(columns="revenue")    # value=None -> uses ref()
    .col_avg_eq(columns="quantity")
    .interrogate()
)
```

### Extracting results

```python
# Did everything pass?
validation.all_passed()

# Counts and fractions by step
validation.n_passed(i=1, scalar=True)
validation.f_failed(i=[1, 2, 3])

# Get failing rows for a step
extracts = validation.get_data_extracts(i=1, frame=True)

# Split into pass/fail subsets
pass_df = validation.get_sundered_data(type="pass")
fail_df = validation.get_sundered_data(type="fail")

# Every row, flagged with the steps it failed (pb_failed_<i>_ columns)
flags = validation.get_row_flags()

# Machine-readable report
json_report = validation.get_json_report()
```

### Saving and reloading

```python
pb.write_file(validation, filename="daily_check.pb")
restored = pb.read_file("daily_check.pb")
```

To keep the results of each run, write a results file with
`pb.write_results(validation, filename="run", path="results",
metadata={...})`: JSON with the run's metadata and the steps' results (no
table or extracts). `pb.read_results()` gives back a validation with all
the reports and verdicts (but `interrogate()` and the methods that need
the data raise an error).

To compare a measure with earlier runs rather than a fixed value, give
the results files as `Validate(tbl_name="orders", history="results/")`
and use `pb.baseline()` as `count=` (`row_count_match`,
`col_count_match`), `p=` (`col_pct_null`), or `value=` (the aggregate
methods), e.g. `row_count_match(count=pb.baseline(), tol=0.1)` or
`col_avg_le(columns="amount", value=pb.baseline(stat="median",
window=7), tol=0.2)`. With no earlier runs yet, the step passes with a
note. To flag a measure that's unusual for the earlier runs, without
choosing a tolerance, use `pb.anomaly()` instead (e.g.,
`row_count_match(count=pb.anomaly())` or `col_sum_eq(columns="amount",
value=pb.anomaly(method="iqr"))`): the step checks that the measure is in
the normal range of the last 30 runs (median ± 3 scaled MADs by default),
and passes with a note until there are 5 earlier runs.

To report on many runs at once, collect them with
`pb.MultiValidate.from_files("results/*.json")` (`.pkl` files of
`write_file()` work too, or pass interrogated validations to
`pb.MultiValidate()`), then use `get_tabular_report()`,
`get_dataframe()`, `all_passed()`, or `assert_passing()` on the set
(`multi.filter(tbl_name=, label=, metadata=)` keeps the matching runs). To follow
each step across the runs, use `get_tabular_report(mode="wide")` (or
`get_dataframe(shape="wide")` for the same table as data). For a status
table of runs with the most severe first, use
`get_tabular_report(mode="summary")`, and add `by="tbl_name"` for a row
per table (its latest run). From the terminal, `pb report results/
--by tbl_name --fail-on error` prints the same summary and exits with an
error when the latest run of a table reached the level (`pb report` only
reads results files, not pickles), and `pb run checks.yaml --write-results
results/` writes a results file for each validation it runs.
Only load pickles from trusted sources (results files are safe to read).

## Workflows

### Building a validation plan from scratch

1. Profile the data with `pb.DataScan(data=df)` to understand
   distributions, nulls, and types.
2. Start with structural checks (`col_exists`, `col_schema_match`).
3. Add completeness checks (`col_vals_not_null`, `rows_complete`).
4. Add value constraints based on domain knowledge.
5. Set thresholds appropriate to the use case.
6. Run `interrogate()` and review the report.
7. Iterate: adjust thresholds, add missing checks, remove noisy ones.

### Adding checks to an existing plan

Read the current validation code, identify uncovered columns or
concerns, and add steps in the appropriate position (structural
before semantic). Preserve the existing threshold/action
configuration unless changing it is part of the task.

### Diagnosing validation failures

1. Run `interrogate()` and check the report.
2. Use `get_data_extracts(i=N, frame=True)` to see failing rows.
3. Use `get_step_report(i=N)` for a detailed per-step view.
4. Determine whether the check or the data is wrong.
5. Fix the check (adjust value/threshold) or flag the data issue.

## Gotchas

1. **`.interrogate()` must be called.** Steps are declarative until
   executed.
2. **`na_pass` defaults to `False`.** Nulls fail value checks unless
   you opt in.
3. **Threshold `0.05` vs `5`.** Fractional = percentage, integer =
   count.
4. **`col_vals_between` is closed by default.** Pass
   `inclusive=(False, False)` for an open interval.
5. **`conjointly` takes callables that return expressions.** Each
   argument is like `lambda df: pl.col("a") > 0` (or
   `lambda df: expr_col("a") > 0`), not a validation method call.
6. **Aggregate methods compare one value per column**, not per row.
   They produce a single pass/fail per column, and they take no `pre=`
   or `segments=`.
7. **`segments` splits the check into sub-groups.** Each segment is
   reported separately in the validation report. `pb.seg_group()` is
   only valid inside a `(column, ...)` tuple.
8. **Comparison methods can't check boolean columns.** Use
   `col_vals_expr(expr=pl.col("flag"))` (or `~pl.col("flag")`) instead
   of `col_vals_eq(columns="flag", value=True)`.
9. **A list column can't be compared directly.** Use
   `pb.list_len("tags")` or `pb.elements("tags")` in `columns=`; a
   path or a helper in `segments=` isn't supported.
10. **Areas and lengths are in the units of the CRS.** In EPSG:4326
    they're in degrees; use `pb.geo.area("geometry", geodesic=True)`
    for square metres (or project first, e.g.,
    `pre=lambda df: df.to_crs("EPSG:3347")`).
