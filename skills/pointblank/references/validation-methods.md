# Validation methods reference

Complete list of validation methods available on `Validate`.

## Value comparison methods

All share a common signature pattern:

```python
.col_vals_gt(
    columns,              # str, list[str], or column selector
    value,                # numeric/date value, col("other_column")
    na_pass=False,        # treat nulls as passing?
    missing=None,         # MissingSpec for structured missingness
    pre=None,             # callable to transform data before check
    segments=None,        # segment the check by group values
    thresholds=None,      # per-step thresholds override
    actions=None,         # per-step actions override
    brief=None,           # custom brief text or False to suppress
    active=True,          # bool or callable to conditionally skip
    dimension=None,       # tag for dimensional scoring
)
```

| Method              | Checks that values are...            |
|---------------------|--------------------------------------|
| `col_vals_gt`       | greater than `value`                 |
| `col_vals_lt`       | less than `value`                    |
| `col_vals_ge`       | greater than or equal to `value`     |
| `col_vals_le`       | less than or equal to `value`        |
| `col_vals_eq`       | equal to `value`                     |
| `col_vals_ne`       | not equal to `value`                 |

`value` can be a number, a `datetime.date`/`datetime` (or an ISO
string such as `"2016-01-10"`) for date columns, or `col("other")` to
compare against another column. These methods can't check boolean
columns; use `col_vals_expr(expr=pl.col("flag"))` instead.

## Range methods

```python
.col_vals_between(columns, left, right, inclusive=(True, True), na_pass=False, ...)
.col_vals_outside(columns, left, right, inclusive=(True, True), na_pass=False, ...)
```

`inclusive` controls boundary inclusion: `(True, True)` = closed
interval, `(False, False)` = open interval.

## Set membership

```python
.col_vals_in_set(columns, set=["a", "b", "c"], ...)          # no na_pass
.col_vals_not_in_set(columns, set=["x", "y"], na_pass=False, ...)

# Values must appear in a column of another table (no segments)
.col_vals_in_table(columns, ref_table=lookup_df, ref_column="code", na_pass=False, ...)
```

## Monotonicity

```python
.col_vals_increasing(columns, allow_stationary=False, decreasing_tol=None, order_by=None, ...)
.col_vals_decreasing(columns, allow_stationary=False, increasing_tol=None, order_by=None, ...)
```

## Outliers and reference runs

```python
# Fails values outside the normal range of the column (the methods of pb.anomaly())
.col_vals_not_outlier(columns, method="mad", k=None, window=None, order_by=None, na_pass=False, ...)

# Fails values outside the band of several reference runs at the same key
.col_vals_within_runs(columns, runs, keys, method="zscore", k=None, spread=None,
                      atol=0, rtol=0, min_runs=2, na_pass=False, ...)
```

`col_vals_not_outlier()`: `method` is `"mad"` (median +/- k scaled MADs),
`"iqr"` (quartiles widened by k IQRs), or `"zscore"` (mean +/- k SDs); `k`
defaults to 3 (1.5 for `"iqr"`). With `window=n`, each value is compared
with the `n` values before it (in `order_by=` order, required on database
tables and PySpark; no ties); the first `n` rows pass. NaN counts as
missing. A spread of 0 (more than half the values equal, with `"mad"`)
makes the range a single value, so use `"zscore"` for such columns.
With `window=`, `k=3` fails a few rows of noise in a long series (about
1 in 50 with a window of 20); use a large `k=` (like 10) for spikes.

`col_vals_within_runs()`: `runs` is a list of 2+ tables, file paths, or
functions; each run needs the column and `keys`, with one row per key.
By default each band is the mean of the runs' values at the key +/- 5
SDs, with the SD as a share of the mean pooled from all the keys
(`spread="pooled"`), which fails about 1 value in a million of a good
run when the noise is proportional to the value. `spread="key"` uses
the values at each key alone (`k` defaults to 3; with 3 runs about 1
value in 8 of a good run fails, so set `atol=`/`rtol=` to about four
times the run-to-run noise); use it for a metric near 0 at some keys.
`method` adds `"range"` (min to max of the runs, `k` defaults to 0);
`"mad"`, `"iqr"`, and `"range"` always use `spread="key"`. Each band is
widened by `atol + rtol * |center|`. A key with fewer than `min_runs`
reference values (or a missing key) has no band and fails. `pre=` is
applied to the runs too. For "same numbers as one run", use
`tbl_match(tolerance=)` instead.

## Null checks

```python
.col_vals_null(columns, ...)      # all values must be null
.col_vals_not_null(columns, ...)  # no values may be null
```

No `na_pass` or `missing` parameters on these methods.

## Blank checks

```python
.col_vals_not_blank(columns, na_pass=False, ...)  # no "" or whitespace-only strings
.col_vals_blank(columns, na_pass=False, ...)      # all values "" or whitespace-only
```

Blank means the empty string or only Unicode whitespace (the same on every
backend). Nulls fail unless `na_pass=True`. A non-string column is an
evaluation error; Categorical/Enum columns are checked as strings.

## Pattern, spec, and length matching

```python
.col_vals_regex(columns, pattern="^[A-Z]{3}$", na_pass=False, inverse=False, ...)
.col_vals_within_spec(columns, spec="email", na_pass=False, ...)
.col_vals_str_len(columns, min_val=None, max_val=None, na_pass=False, ...)
```

Specs: `"isbn"`, `"vin"`, `"postal_code[<CC>]"` (e.g. `"postal_code[US]"`),
`"credit_card"`, `"iban[<CC>]"`, `"swift"`, `"phone"`, `"email"`,
`"url"`, `"ipv4"`, `"ipv6"`, `"mac"`. A postal code always needs a
country code.

## Expression-based

```python
import polars as pl

.col_vals_expr(expr=pl.col("price") * pl.col("qty") > 0, ...)
.col_vals_expr(expr=lambda df: df["price"] > 0, ...)
```

`expr` is a Polars, Narwhals, or Ibis expression (matching the table
type), or a callable that takes the table. There's no `columns`
parameter.

```python
.col_vals_sql(condition="end_date >= start_date OR end_date IS NULL", na_pass=False, ...)
```

`condition` is a SQL expression for each row (what would go after
`WHERE`), in the table's own SQL: Polars SQL for Polars and pyarrow
tables, the database's SQL for Ibis tables, and Spark SQL for PySpark.
pandas isn't supported (use `col_vals_expr()`). A `NULL` result fails
unless `na_pass=True`. Text after the expression, a `;`, or a subquery
is an evaluation error. Outside Polars, an aggregate must be a window
(`AVG(age) OVER ()`).

## Geospatial checks

```python
point = pb.geo.point(lon="lon", lat="lat")   # keyword-only

.col_vals_geo_valid(columns, allow_empty=False, allow_null_island=False,
                    allow_antimeridian_jump=False, orientation=None,
                    crs_area=False, format=None, na_pass=False, ...)
.col_vals_geo_in_region(columns, region, boundary=True, format=None,
                        na_pass=False, ref_table=None, ref_column=None,
                        ...)
.col_vals_geo_type(columns, types, dims=None, format=None, na_pass=False,
                   ...)
.col_geo_crs_match(columns, crs, exact=False, ...)    # one test unit
.col_vals_geo_precision(columns, min_decimals, format=None,
                        na_pass=False, ...)
.col_vals_geo_not_stacked(columns, max_rows=1, decimals=None,
                          within=None, format=None, na_pass=False, ...)
.col_vals_geo_speed(columns, max_speed, order_by, by=None, units="km/h",
                    format=None, na_pass=False, ...)
.col_vals_geo_not_overlapping(columns, max_overlap=0, format=None,
                              na_pass=False, ...)
.col_vals_geo_coverage(columns, gap_width=0, match_vertices=True,
                       format=None, na_pass=False, ...)
.col_vals_geo_not_dangling(columns, tolerance, format=None,
                           na_pass=False, ...)
.col_vals_geo_noded(columns, at="vertices", format=None, na_pass=False,
                    ...)
.col_vals_geo_not_isolated(columns, max_distance, min_rows=1,
                           format=None, na_pass=False, ...)
.col_vals_gt(columns=pb.geo.area("geometry"), value=0, ...)
```

`columns` is a geometry column (GeoPandas, WKB, WKT with
`format="wkt"`, GeoArrow, GeoParquet, a DuckDB or PostGIS geometry, or
a BigQuery `GEOGRAPHY`) or a `pb.geo.point()`. `region` is a bbox
`(xmin, ymin, xmax, ymax)`, an ISO country code (`"CA"` or `"CAN"`) or
a list of them, `"land"` (every country), WKT, GeoJSON, a `.geojson`
path, a shapely geometry, or a table of polygons (a geometry passes
when it's in any of them). `region=pb.col("country")` is a region in
each row: the country of each row's code, or, with `ref_table=` (a
table of polygons) and `ref_column=` (its column of keys), the
polygons of each row's key; a code or key with no region fails its
row, and the note pairs the country given with the country found.
`dims` is `"xy"`, `"xyz"`, `"xym"`, or `"xyzm"` (without it, the note
flags geometries whose Z values are all 0). The
measures `pb.geo.area()`, `length()`, `n_points()`, `x()`, `y()`,
`inscribed_radius()` (slivers: half the width of a thin polygon), and
`clearance()` (spikes and near-duplicate vertices) go in `columns=` of
the comparison and range methods, and are in the units of the CRS
(`area()` and `length()` take `geodesic=True` for metres, from
longitudes and latitudes). `crs`
matches by authority code (EPSG:4326 also matches OGC:CRS84 unless
`exact=True`). `col_vals_geo_valid()` fails a jump of more than 180° in
longitude (unless `allow_antimeridian_jump=True`), polygons wound the
other way with `orientation="ccw"` or `"cw"`, and geometries outside
the CRS's area of use with `crs_area=True` (needs pyproj); the reason
for each failing row is in the step report's `pb_reason_` column.
`col_vals_geo_precision()` fails a geometry whose x and y coordinates
all have fewer than `min_decimals` decimals (a `min_decimals` of 0 or
less fails coordinates that are all multiples of 10, 100, ...), such as
a point geocoded only to a town. `col_vals_geo_not_stacked()` fails the
rows at a location that has more than `max_rows` rows (points rounded
to `decimals`, or geometries compared in 2D after normalizing), and its
note names the locations with the most rows. With `within` (not with
`decimals`, in the units of the CRS: degrees for longitude and
latitude, where 0.001 is about 110 m), a row counts the rows within
that distance of its location, itself included, to find near copies;
geometries are near when each is within `within` of every point of the
other. The counts aren't transitive. `col_vals_geo_speed()`
fails the rows of a track (the rows with the same `by` values, in the
order of `order_by`, a datetime column or a numeric one of seconds)
faster than `max_speed` (`units` is `"km/h"`, `"m/s"`, `"mph"`, or
`"kn"`) from the row before them, or at the same time somewhere else,
which finds bad GPS fixes; a bad fix also fails the row after it (a
spike, which the note counts). Distances in longitude and latitude are
chords of the great circle, and in a projected CRS, straight lines in
its unit; a geometry column must hold points. The step report shows
`pb_prev_x_`, `pb_prev_y_`, `pb_distance_`, `pb_time_` (seconds), and
`pb_speed_`. `col_vals_geo_not_overlapping()` fails the rows whose
polygon shares an area of more than `max_overlap` (in the CRS's units,
squared) with that of another row; polygons that only touch pass,
copies fail, invalid polygons are made valid first, and non-polygons
count as missing. `pb_reason_` has the number of rows overlapped and
the largest overlap, and the note lists the largest overlaps. DuckDB
and PostGIS tables are paired in the database.
`col_vals_geo_coverage()` fails the rows whose polygon has invalid
edges in the coverage of the column's polygons: edges that cross into
another polygon, or meet a neighbour's without sharing its vertices,
and with `gap_width` above 0 (in the CRS's units, less than the width
of the polygons), edges that border a narrower gap. Copies fail, and
non-polygons count as missing. `pb_reason_` has the length of the
invalid edges and where they start; fix them with shapely's
`coverage_clean()` or DuckDB's `ST_CoverageClean()`. With
`match_vertices=False` (for polygons digitized apart), the vertices
don't have to match: a row fails only when its polygon overlaps
another in more than a sliver or runs along a gap narrower than
`gap_width` (of any size), found by closing the union of the
polygons; `pb_reason_` has the largest overlap or the widest gap.
DuckDB 1.5 and PostGIS 3.4 (with GEOS 3.12) check it in the
database.
`col_vals_geo_not_dangling()` fails the rows whose line has a dangling
end: an end within `tolerance` (in the CRS's units, above 0) of a line
that it doesn't touch, such as an undershoot or an overshoot at a
junction. Touching is exact, ends of closed rings and of copies never
dangle, other parts of a multiline count as other lines, and
non-lines count as missing. `pb_reason_` has where the first dangling
end is and how far it is from a line. DuckDB and PostGIS tables are
checked in the database.
`col_vals_geo_noded()` fails the rows whose line meets another line
away from a vertex of its own: a crossing or a T-junction with no
vertex there, or a stretch shared with another line (copies share all
of theirs). With `at="ends"`, lines may meet only at their ends, as in
a routing graph. Other parts of a multiline count as other lines, and
non-lines count as missing. A line that crosses or runs back over
itself where it has no vertex fails too (it's valid, so
`col_vals_geo_valid()` passes it), but a ring, which meets itself at
its ends, doesn't. `pb_reason_` has where the line first meets
another (or the length of the stretch it shares), or, if it meets no
other line, where it crosses itself; fix it with shapely's `node()`
or `ST_Node()` (DuckDB 1.5 and PostGIS). DuckDB and PostGIS tables
are checked in the database.
`col_vals_geo_not_isolated()` fails the rows whose geometry has fewer
than `min_rows` (default 1) other rows within `max_distance` (in the
CRS's units, above 0), such as a customer geocoded to a town of the
same name in another country, or a parcel in the wrong CRS. Rows at
the same location count as each other's neighbours. Lines and
polygons are near when their closest parts are (a shared edge is a
distance of 0), and invalid polygons are made valid first.
`pb_reason_` has the number of rows near the geometry (e.g.,
`isolated: 1 row within 0.5, needs 3`), and the note lists up to 5
failing locations with their countries. Points are compared by a grid
join in the table's own backend, so they work on every backend and on
millions of rows; other geometries are paired by a spatial index
(DuckDB and PostGIS tables in the database).
The step report of each of these steps (but `col_geo_crs_match()`)
has a map of the failing rows, a static SVG under the header (leave
it out with `header="{title}{details}"`); a far-off row is a marker
at the map's edge, with its distance.
DuckDB and PostGIS tables are checked in the database, and so is a
BigQuery `GEOGRAPHY` (always valid, with geodesic edges), but for the
checks across rows, which read it as WKB and use shapely (the
BigQuery SQL is tested by compiling it, not against BigQuery). A
PySpark WKB or WKT column is checked on the executors, which need
shapely and pointblank installed; `col_vals_geo_coverage()` collects
its distinct polygons to the driver.
A geometry column's type in a `Schema` is `"geometry"` or
`"geometry[EPSG:4326]"`. Needs shapely (`pointblank[geo]`) except for
points checked against a bbox.

## Aggregate comparison methods

Pattern: `col_{agg}_{comp}()` where agg is `sum`, `avg`, or `sd` and
comp is `eq`, `gt`, `ge`, `lt`, or `le` (15 methods; there are no
`_between` variants).

```python
.col_sum_gt(columns, value=1000, tol=0, ...)
.col_avg_le(columns, value=50.0, tol=0.5, ...)
.col_sd_lt(columns, value=10, ...)
```

These take only `columns`, `value`, `tol`, `thresholds`, `brief`,
`actions`, `active`, and `dimension` (no `pre`, `segments`, or
`na_pass`). When `Validate(reference=...)` is set and `value=None`,
they compare against the same column of the reference table; use
`value=pb.ref("other_col")` for a differently named column. With
`Validate(tbl_name=..., history=...)`, `value=pb.baseline()` compares with
the value in earlier runs (also `count=` of `row_count_match` and
`col_count_match`, and `p=` of `col_pct_null`). With the `_eq` methods,
`value=pb.anomaly()` checks that the aggregate is in the normal range of
the earlier runs (`method="mad"`, `"iqr"`, or `"zscore"`; no `tol=`).

## Missing values

```python
.col_pct_null(columns, p=0.05, tol=0.05, ...)  # null share in [p - tol, p + tol]
.col_pct_missing(columns, missing=spec, max_pct=0.10, reason=None, category=None, ...)

# Structured missingness (spec = pb.MissingSpec(reasons={-99: "refused"}))
# blank_is_missing=True on the spec also counts "" and whitespace-only strings
.col_missing_coded(columns, missing=spec, ...)          # no raw nulls, only codes
.col_missing_only_coded(columns, missing=spec, allowed=None, min_val=None, max_val=None, ...)
.col_missing_consistent(columns=["a", "b"], missing=spec, when_reason="not_asked", ...)
```

`col_pct_null` and `col_pct_missing` have no `pre`/`segments`. Pass
`missing=spec` to the value-comparison methods so coded values aren't
compared as real values.

## Structural checks

```python
.col_exists(columns, ...)
.col_schema_match(schema, complete=True, in_order=True,
                  case_sensitive_colnames=True, case_sensitive_dtypes=True,
                  full_match_dtypes=True, ...)
.col_count_match(count=10, inverse=False, ...)        # count can be a table
.row_count_match(count=1000, tol=0, inverse=False, ...)
.rows_distinct(columns_subset=None, ...)
.rows_complete(columns_subset=None, blank_is_null=False, ...)
```

## Data freshness

```python
.data_freshness(column="updated_at", max_age="24 hours", reference_time=None,
                timezone=None, allow_tz_mismatch=False, allow_future=False, ...)
```

`max_age` accepts strings like `"24 hours"`, `"30 minutes"`, `"2 weeks"`
(short forms like `"2h"` and `"1d"` also work) or `datetime.timedelta`
objects. Data dated later than the reference time fails unless
`allow_future=` allows it (a duration such as `"1m"` for clock skew,
or `True` for any amount).

## Table comparison

```python
# Row-by-row match against another table
.tbl_match(
    tbl_compare=other_df,
    keys=None,            # match rows by key instead of position
    columns=None,         # subset of columns to compare
    column_map=None,      # {"name_in_compare": "name_in_target"}
    tolerance=None,       # number, {"atol": .., "rtol": ..}, or per-column dict
    normalize=None,       # {"name": ["strip", "lower"]}, {"x": [{"round": 2}]}
    null_equal=True,
    schema="strict",      # or "common"
    dup_keys="flag",      # or "compare"
    order_by=None,
    partitions=None,
)

# Totals by key (or grand totals) must agree with a source table
.tbl_reconcile(
    tbl_compare=source_df,
    keys="region",        # None for grand totals
    measures="amount",
    agg="sum",
    tolerance=None,
    column_map={"amount": "amt"},  # name in tbl_compare -> name in target
    partitions=None,
)
```

## Compound and custom checks

```python
import polars as pl
from pointblank import expr_col

# Multiple conditions must all hold for each row; each argument is a
# callable taking the table and returning a boolean expression
.conjointly(
    lambda df: pl.col("a") > 0,
    lambda df: pl.col("a") < 100,
    lambda df: expr_col("a") < expr_col("b"),   # backend-agnostic form
)

# Fully custom check: a callable taking the table (or nothing) and
# returning boolean results
.specially(expr=lambda tbl: len(tbl) > 0)
```

Bare expressions (not wrapped in a callable) don't work in
`conjointly()`.

## Text and ML data checks

```python
# Each row scored by a model or function; passes if the score is in bounds
.col_vals_scored(columns="text", scorer=my_scorer, min_val=None, max_val=None,
                 na_pass=False, cache=True, keep_scores=True, ...)

# Near-duplicate rows (MinHash over word n-grams, or exact after normalizing)
.rows_near_distinct(columns="text", method="minhash", threshold=0.85, ngram=5, num_perm=128, ...)

# Text checks: each adds col_vals_scored() or col_vals_regex() steps,
# one set per column, with a brief for each
.col_vals_text_quality(columns="text", min_words=50, max_words=100_000, ...)  # 8 Gopher filters
.col_vals_in_language(columns="text", expected="en", expected_column=None,
                      min_confidence=0.5, backend="langid", ...)
.col_vals_token_len(columns="text", tokenizer="whitespace", min_val=None, max_val=4096, ...)
.col_vals_no_pii(columns="text", entities=("email", "phone", "credit_card"), ...)

# Chat conversations (list of messages or JSON text) are well formed
.col_vals_chat_format(columns="messages", roles=("system", "user", "assistant"),
                      alternate=True, first_role=None, last_role=None,
                      allow_empty=False, role_key="role", content_key="content",
                      na_pass=False, ...)

# Rows don't overlap with a reference (e.g. benchmark questions)
.rows_not_contaminated(columns="text", reference=benchmark_df,
                       reference_columns="question", method="ngram",
                       ngram=None, threshold=0.8, num_perm=128, ...)
```

`ngram=None` in `rows_not_contaminated()` means 13 words. A scorer
takes a batch (a list of row dicts) and returns a list of numbers or
`None`; see the `check-training-data` skill for the `pb.scorers`
adapters, the text checks, and the `pb.rag` step bundles.

## LLM-based validation

```python
.prompt(
    prompt="Check if product names are appropriate",
    model="anthropic:claude-sonnet-4-6",   # or a list of models
    columns_subset=["product_name"],
    attachments=None,
    batch_size=1000,
    max_concurrent=3,
    aggregate="majority",                  # or "all"/"any", for a list of models
)

# After interrogation: agreement of step 3 with hand labels
validation.calibrate_prompt(i=3, labels="human_label")  # column or list
```

`calibrate_prompt()` returns a dict (agreement share, Cohen's kappa,
disagreement counts, and per-model agreement when `model=` is a list)
and adds it as a note on the step.

## Common parameters

| Parameter    | Type                    | Description                              |
|--------------|-------------------------|------------------------------------------|
| `columns`    | `str \| list \| selector` | Target column(s)                       |
| `value`      | `numeric \| col()`      | Comparison value or column reference     |
| `na_pass`    | `bool`                  | Treat nulls as passing (default `False`) |
| `missing`    | `MissingSpec`           | Structured missingness definition        |
| `pre`        | `Callable`              | Transform data before check              |
| `segments`   | `str \| tuple`          | Segment validation by groups             |
| `thresholds` | `Thresholds`            | Per-step failure thresholds              |
| `actions`    | `Actions`               | Per-step actions on threshold breach     |
| `brief`      | `str \| bool`           | Step description text                    |
| `active`     | `bool \| Callable`      | Conditionally skip step                  |
| `dimension`  | `str`                   | Tag for dimensional scoring              |

`segments="f"` makes one step per distinct value of `f`;
`segments=("f", ["low", "high"])` picks the values; and
`segments=("f", pb.seg_group([["low", "mid"], ["high"]]))` combines
values into groups. Wrap a `pre=` function in `pb.row_preserving()`
when it only filters or changes rows, so the step still counts in
`get_sundered_data()` and `get_row_flags()`.

To check only some rows, use a SQL filter:
`pre=pb.where("status = 'paid'")` keeps the rows where the condition
is true (in the backend's SQL, as for `col_vals_sql()`; NULL drops the
row). It counts in row flags and sundering without
`row_preserving()`, is written exactly by `to_code()`/`to_yaml()`,
and works in YAML (`pre: pb.where("status = 'paid'")`) without
`allow_python=True`. pandas tables aren't supported.

A field of a struct column is given by its path anywhere a column name
goes (`columns="address.country"`, `pb.col("customer.id")`,
`columns_subset=`, `col_exists`). For a list column, `columns=` takes
`pb.list_len("items")` (the length of each row's list, in the value
checks and the aggregates) or `pb.elements("items.price")` (each
element, in the checks of each value on its own; a row passes when all
of its elements pass, or any with `how="any"`). Each row is one test
unit, and a null list follows `na_pass=`. Both work in YAML without
`allow_python=True`.
