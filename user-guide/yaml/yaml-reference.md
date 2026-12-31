# YAML Reference

This reference provides a comprehensive guide to all YAML keys and parameters supported by
Pointblank's YAML validation workflows. Use this document as a quick lookup when building validation
configurations.

# Global Configuration Keys

## Top-level Structure

```yaml
tbl: data_source                       # REQUIRED: Data source specification
df_library: "polars"                   # OPTIONAL: DataFrame library ("polars", "pandas", "duckdb", "geopandas")
tbl_name: "Custom Table Name"          # OPTIONAL: Human-readable table name
label: "Validation Description"        # OPTIONAL: Description for the validation workflow
lang: "en"                             # OPTIONAL: Language code (default: "en")
locale: "en"                           # OPTIONAL: Locale setting (default: "en")
brief: "Global brief: {auto}"          # OPTIONAL: Global brief template
owner: "Data Engineering"              # OPTIONAL: Data owner (governance metadata)
consumers: [Analytics, Finance]        # OPTIONAL: Data consumers (governance metadata)
version: "1.0.0"                       # OPTIONAL: Validation version (governance metadata)
reference:                             # OPTIONAL: Reference table for comparison validations
  python: |
    pb.load_dataset("ref_table")
history: "results/"                    # OPTIONAL: Earlier runs for `pb.baseline()`/`pb.anomaly()`
thresholds:                            # OPTIONAL: Global failure thresholds
  warning: 0.1
  error: 0.2
  critical: 0.3
actions:                               # OPTIONAL: Global failure actions
  warning: "Warning message template"
  error: "Error message template"
  critical: "Critical message template"
  highest_only: false
final_actions:                         # OPTIONAL: Actions triggered after all steps complete
  warning: "Post-validation warning"
  error: "Post-validation error"
missing_specs:                         # OPTIONAL: Named structured-missingness specs
  standard_survey:
    reasons:
      -99: not_asked
      -98: refused
steps:                                 # REQUIRED: List of validation steps
  - validation_method_name
  - validation_method_name:
      parameter: value
```

## Data Source (`tbl`)

The `tbl` key specifies the data source and supports multiple formats:

```yaml
# File paths
tbl: "data/file.csv"
tbl: "data/file.parquet"

# Built-in datasets
tbl: small_table
tbl: game_revenue
tbl: nycflights

# Python expressions for complex data loading
tbl:
  python: |
    pl.scan_csv("data.csv").filter(pl.col("date") >= "2024-01-01")
```

### Using Templates with `set_tbl=`

For reusable validation templates that will always use a custom data source via the `set_tbl=`
parameter in [yaml\_interrogate()](../../reference/yaml_interrogate.md#pointblank.yaml_interrogate), the `tbl` field is still required but its value doesn't matter
since it will be overridden. Recommended approaches:

```yaml
# Option 1: Use a valid dataset name (gets overridden anyway)
tbl: small_table  # Will be ignored when `set_tbl=` is used

# Option 2: Use YAML null (clearest semantic intent)
tbl: null  # Indicates table will be provided via `set_tbl=`
```

When using [yaml\_interrogate()](../../reference/yaml_interrogate.md#pointblank.yaml_interrogate) with `set_tbl=`, the validation template becomes fully reusable:

```python
# Define reusable template
template = """
tbl: null  # Will be overridden
tbl_name: "Sales Validation"
steps:
  - col_exists:
      columns: [customer_id, revenue, region]
  - col_vals_gt:
      columns: [revenue]
      value: 0
"""

# Apply to different datasets
q1_result = pb.yaml_interrogate(template, set_tbl=q1_data)
q2_result = pb.yaml_interrogate(template, set_tbl=q2_data)
```

## DataFrame Library (`df_library`)

The `df_library` key controls which DataFrame library is used to load data sources. This parameter
affects both built-in datasets and file loading:

```yaml
# Use Polars DataFrames (default)
df_library: polars

# Use Pandas DataFrames
df_library: pandas

# Use DuckDB tables (via Ibis)
df_library: duckdb

# Use GeoPandas GeoDataFrames (for a geospatial dataset)
df_library: geopandas
```

`geopandas` is for the geospatial datasets of [load\_dataset()](../../reference/load_dataset.md#pointblank.load_dataset), such as `service_zones`: their
geometries are then a GeoPandas geometry column in the dataset's CRS, as with
`tbl_type="geopandas"`. A dataset with no geometries, or a CSV file, can't be loaded with it, and
is an error. (A GeoParquet file keeps its geometries and CRS whatever the `df_library`.)

Examples with different libraries:

```yaml
# Load built-in dataset as Pandas DataFrame
tbl: small_table
df_library: pandas
steps:
  - specially:
      expr: "lambda df: df.assign(validation_result=df['a'] > 0)"

# Load CSV file as Polars DataFrame
tbl: "data/sales.csv"
df_library: polars
steps:
  - col_vals_gt:
      columns: amount
      value: 0

# Load dataset as DuckDB table
tbl: nycflights
df_library: duckdb
steps:
  - row_count_match:
      count: 336776

# Load a geospatial dataset as a GeoDataFrame, in its CRS
tbl: lisbon_parcels
df_library: geopandas
steps:
  - col_vals_geo_valid:
      columns: geometry
      crs_area: true
  - col_geo_crs_match:
      columns: geometry
      crs: EPSG:3763
```

The `df_library` parameter is particularly useful when:

* using validation expressions that require specific DataFrame APIs (e.g., Pandas `.assign()`,
  Polars `.select()`)
* integrating with existing pipelines that use a specific DataFrame library
* optimizing performance for different data sizes and operations
* ensuring compatibility with downstream processing steps

## Global Thresholds

Thresholds define when validation failures trigger different severity levels:

```yaml
thresholds:
  warning: 0.05    # 5% failure rate triggers warning
  error: 0.10      # 10% failure rate triggers error
  critical: 0.15   # 15% failure rate triggers critical
```

* values: numbers between `0` and `1` (percentages) or integers (row counts)
* levels: [warning](../../reference/Validate.warning.md#pointblank.Validate.warning), [error](../../reference/Validate.error.md#pointblank.Validate.error), [critical](../../reference/Validate.critical.md#pointblank.Validate.critical)

## Global Actions

Actions define responses when thresholds are exceeded. When supplying a string to a severity level
('warning', 'error', 'critical'), you can use template variables that will be automatically
substituted with contextual information:

```yaml
actions:
  warning: "Warning: {n_failed} failures in step {step}"
  error:
    python: |
      lambda: print("Error detected!")
  critical: "Critical failure at {time}"
  highest_only: false        # Execute all applicable actions vs. only highest severity
```

Template variables available for action strings:

* `{step}`: current validation step number
* `{col}`: column name(s) being validated
* `{val}`: validation value or threshold
* `{n_failed}`: number of failing test units
* `{n}`: total number of test units
* `{type}`: validation method type
* `{level}`: severity level ('warning'/'error'/'critical')
* `{time}`: timestamp of validation

## Structured Missingness (`missing_specs`)

The optional top-level [missing\_specs](../../reference/pointblank.MetadataImport.missing_specs.md) key defines named [`MissingSpec`](../../reference/MissingSpec.md#pointblank.MissingSpec)
objects that steps can reference. Each named spec maps sentinel values to reason labels, and may
declare `categories`, `null_is_missing`, `null_reason`, `blank_is_missing`, and `blank_reason`:

```yaml
missing_specs:
  standard_survey:
    reasons:
      -99: not_asked
      -98: refused
      -97: dont_know
    categories:
      nonresponse: [refused, dont_know]
    null_is_missing: true        # OPTIONAL (default true)
    null_reason: unknown         # OPTIONAL (default "unknown")
    blank_is_missing: false      # OPTIONAL (default false): empty or whitespace-only strings
    blank_reason: blank          # OPTIONAL (default "blank")
```

Steps reference a named spec by name through the `missing:` parameter. This works both on the
`col_vals_*` methods (to exclude sentinel values from a check) and on the dedicated missingness
methods ([col\_pct\_missing](../../reference/Validate.col_pct_missing.md#pointblank.Validate.col_pct_missing), [col\_missing\_coded](../../reference/Validate.col_missing_coded.md#pointblank.Validate.col_missing_coded),
[col\_missing\_only\_coded](../../reference/Validate.col_missing_only_coded.md#pointblank.Validate.col_missing_only_coded), [col\_missing\_consistent](../../reference/Validate.col_missing_consistent.md#pointblank.Validate.col_missing_consistent)):

```yaml
missing_specs:
  standard_survey:
    reasons:
      -99: not_asked
      -98: refused

steps:
  - col_vals_between:
      columns: age
      left: 0
      right: 120
      missing: standard_survey       # excludes -99/-98 (and nulls) from the range check
  - col_pct_missing:
      columns: age
      missing: standard_survey
      reason: refused
      max_pct: 0.30
```

A step can also define a spec inline (an anonymous mapping) instead of referencing a named one:

```yaml
steps:
  - col_pct_missing:
      columns: age
      max_pct: 0.5
      missing:
        reasons:
          -99: not_asked
          -98: refused
```

# Validation Methods Reference

## Column Value Validations

### Comparison Methods

[col\_vals\_gt](../../reference/Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt): are column data greater than a fixed value or data in another
column?

```yaml
- col_vals_gt:
    columns: [column_name]             # REQUIRED: Column(s) to validate
    value: 100                         # REQUIRED: Comparison value
    na_pass: true                      # OPTIONAL: Pass NULL values (default: false)
    pre: |                             # OPTIONAL: Data preprocessing
      lambda df: df.filter(condition)
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    actions:                           # OPTIONAL: Step-level actions
      warning: "Custom message"
    brief: "Values must be > 100"      # OPTIONAL: Step description
```

To compare against the data in another column, give the column as the value. It can be written
directly or in a `python:` block:

```yaml
- col_vals_gt:
    columns: [column_name]
    value: pb.col("other_column")      # Same as `value: {python: pb.col("other_column")}`
```

[col\_vals\_lt](../../reference/Validate.col_vals_lt.md#pointblank.Validate.col_vals_lt): are column data less than a fixed value or data in another
column?

```yaml
- col_vals_lt:
    columns: [column_name]
    value: 100
    na_pass: true
    # ... (same parameters as col_vals_gt)
```

[col\_vals\_ge](../../reference/Validate.col_vals_ge.md#pointblank.Validate.col_vals_ge): are column data greater than or equal to a fixed value or data
in another column?

```yaml
- col_vals_ge:
    columns: [column_name]
    value: 100
    na_pass: true
    # ... (same parameters as col_vals_gt)
```

[col\_vals\_le](../../reference/Validate.col_vals_le.md#pointblank.Validate.col_vals_le): are column data less than or equal to a fixed value or data in
another column?

```yaml
- col_vals_le:
    columns: [column_name]
    value: 100
    na_pass: true
    # ... (same parameters as col_vals_gt)
```

[col\_vals\_eq](../../reference/Validate.col_vals_eq.md#pointblank.Validate.col_vals_eq): are column data equal to a fixed value or data in another
column?

```yaml
- col_vals_eq:
    columns: [column_name]
    value: "expected_value"
    na_pass: true
    # ... (same parameters as col_vals_gt)
```

[col\_vals\_ne](../../reference/Validate.col_vals_ne.md#pointblank.Validate.col_vals_ne): are column data not equal to a fixed value or data in another
column?

```yaml
- col_vals_ne:
    columns: [column_name]
    value: "forbidden_value"
    na_pass: true
    # ... (same parameters as col_vals_gt)
```

### Range Methods

[col\_vals\_between](../../reference/Validate.col_vals_between.md#pointblank.Validate.col_vals_between): are column data between two specified values (inclusive)?

```yaml
- col_vals_between:
    columns: [column_name]             # REQUIRED: Column(s) to validate
    left: 0                            # REQUIRED: Lower bound
    right: 100                         # REQUIRED: Upper bound
    inclusive: [true, true]            # OPTIONAL: Include bounds [left, right]
    na_pass: false                     # OPTIONAL: Pass NULL values
    pre: |                             # OPTIONAL: Data preprocessing
      lambda df: df.filter(condition)
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    actions:                           # OPTIONAL: Step-level actions
      warning: "Custom message"
    brief: "Values between 0 and 100"  # OPTIONAL: Step description
```

[col\_vals\_outside](../../reference/Validate.col_vals_outside.md#pointblank.Validate.col_vals_outside): are column data outside of two specified values?

```yaml
- col_vals_outside:
    columns: [column_name]
    left: 0
    right: 100
    inclusive: [false, false]          # OPTIONAL: Exclude bounds [left, right]
    na_pass: false
    # ... (same parameters as col_vals_between)
```

### Set Membership Methods

[col\_vals\_in\_set](../../reference/Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set): are column data part of a specified set of values?

```yaml
- col_vals_in_set:
    columns: [column_name]             # REQUIRED: Column(s) to validate
    set: [value1, value2, value3]      # REQUIRED: Allowed values
    na_pass: false                     # OPTIONAL: Pass NULL values
    pre: |                             # OPTIONAL: Data preprocessing
      lambda df: df.filter(condition)
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    actions:                           # OPTIONAL: Step-level actions
      warning: "Custom message"
    brief: "Values in allowed set"     # OPTIONAL: Step description
```

[col\_vals\_not\_in\_set](../../reference/Validate.col_vals_not_in_set.md#pointblank.Validate.col_vals_not_in_set): are column data not part of a specified set of values?

```yaml
- col_vals_not_in_set:
    columns: [column_name]
    set: [forbidden1, forbidden2]      # REQUIRED: Forbidden values
    na_pass: false
    # ... (same parameters as col_vals_in_set)
```

### NULL Value Methods

[col\_vals\_null](../../reference/Validate.col_vals_null.md#pointblank.Validate.col_vals_null): are column data null (missing)?

```yaml
- col_vals_null:
    columns: [column_name]             # REQUIRED: Column(s) to validate
    pre: |                             # OPTIONAL: Data preprocessing
      lambda df: df.filter(condition)
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    actions:                           # OPTIONAL: Step-level actions
      warning: "Custom message"
    brief: "Values must be NULL"       # OPTIONAL: Step description
```

[col\_vals\_not\_null](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null): are column data not null (not missing)?

```yaml
- col_vals_not_null:
    columns: [column_name]
    # ... (same parameters as col_vals_null)
```

### Blank Value Methods

[col\_vals\_not\_blank](../../reference/Validate.col_vals_not_blank.md#pointblank.Validate.col_vals_not_blank): are string column data not blank (not empty or only
whitespace)?

```yaml
- col_vals_not_blank:
    columns: [column_name]             # REQUIRED: Column(s) to validate
    na_pass: false                     # OPTIONAL: Whether nulls pass (default false)
    pre: |                             # OPTIONAL: Data preprocessing
      lambda df: df.filter(condition)
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    actions:                           # OPTIONAL: Step-level actions
      warning: "Custom message"
    brief: "Names must not be blank"   # OPTIONAL: Step description
```

[col\_vals\_blank](../../reference/Validate.col_vals_blank.md#pointblank.Validate.col_vals_blank): are string column data blank (empty or only whitespace)?

```yaml
- col_vals_blank:
    columns: [column_name]
    # ... (same parameters as col_vals_not_blank)
```

### Pattern Matching Methods

[col\_vals\_regex](../../reference/Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex): do string-based column data match a regular expression?

```yaml
- col_vals_regex:
    columns: [column_name]             # REQUIRED: Column(s) to validate
    pattern: "^[A-Z]{2,3}$"            # REQUIRED: Regular expression pattern
    na_pass: false                     # OPTIONAL: Pass NULL values
    pre: |                             # OPTIONAL: Data preprocessing
      lambda df: df.filter(condition)
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    actions:                           # OPTIONAL: Step-level actions
      warning: "Custom message"
    brief: "Values match pattern"      # OPTIONAL: Step description
```

[col\_vals\_within\_spec](../../reference/Validate.col_vals_within_spec.md#pointblank.Validate.col_vals_within_spec): do column data conform to a specification (email, URL,
postal codes, etc.)?

```yaml
- col_vals_within_spec:
    columns: [column_name]             # REQUIRED: Column(s) to validate
    spec: "email"                      # REQUIRED: Specification type
    na_pass: false                     # OPTIONAL: Pass NULL values
    pre: |                             # OPTIONAL: Data preprocessing
      lambda df: df.filter(condition)
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    actions:                           # OPTIONAL: Step-level actions
      warning: "Custom message"
    brief: "Values match spec"         # OPTIONAL: Step description
```

Available specification types:

* `"email"` - Email addresses
* `"url"` - Internet URLs
* `"phone"` - Phone numbers
* `"ipv4"` - IPv4 addresses
* `"ipv6"` - IPv6 addresses
* `"mac"` - MAC addresses
* `"isbn"` - International Standard Book Numbers (10 or 13 digit)
* `"vin"` - Vehicle Identification Numbers
* `"credit_card"` - Credit card numbers (uses Luhn algorithm)
* `"swift"` - Business Identifier Codes (SWIFT-BIC)
* `"postal_code[<country_code>]"` - Postal codes for specific countries (e.g., `"postal_code[US]"`, `"postal_code[CA]"`)
* `"zip"` - Alias for US ZIP codes (`"postal_code[US]"`)
* `"iban[<country_code>]"` - International Bank Account Numbers (e.g., `"iban[DE]"`, `"iban[FR]"`)

Examples:

```yaml
# Email validation
- col_vals_within_spec:
    columns: user_email
    spec: "email"

# US postal codes
- col_vals_within_spec:
    columns: zip_code
    spec: "postal_code[US]"

# German IBAN
- col_vals_within_spec:
    columns: account_number
    spec: "iban[DE]"
```

[col\_vals\_str\_len](../../reference/Validate.col_vals_str_len.md#pointblank.Validate.col_vals_str_len): are string lengths within a range?

```yaml
- col_vals_str_len:
    columns: [column_name]             # REQUIRED: Column(s) to validate
    min_val: 2                         # OPTIONAL: Minimum length (at least one bound needed)
    max_val: 10                        # OPTIONAL: Maximum length
    na_pass: false                     # OPTIONAL: Pass NULL values
```

### Custom Expression Methods

[col\_vals\_expr](../../reference/Validate.col_vals_expr.md#pointblank.Validate.col_vals_expr): do column data agree with a predicate expression?

```yaml
- col_vals_expr:
    expr:                              # REQUIRED: Custom validation expression
      python: |
        pl.when(pl.col("status") == "active")
        .then(pl.col("value") > 0)
        .otherwise(pl.lit(True))
    pre: |                             # OPTIONAL: Data preprocessing
      lambda df: df.filter(condition)
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    actions:                           # OPTIONAL: Step-level actions
      warning: "Custom message"
    brief: "Custom validation rule"    # OPTIONAL: Step description
```

[col\_vals\_sql](../../reference/Validate.col_vals_sql.md#pointblank.Validate.col_vals_sql): does each row meet a SQL condition?

```yaml
- col_vals_sql:
    condition: "end_date >= start_date OR end_date IS NULL"  # REQUIRED: SQL condition for each row
    na_pass: false                     # OPTIONAL: Pass rows where the condition is NULL
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    brief: "Memberships end after they start"  # OPTIONAL: Step description
```

The condition is a string in the SQL of the table's backend (Polars SQL, the database's SQL for an
Ibis table, or Spark SQL), so this step doesn't need `allow_python=True`.

### Geospatial Validation Methods

[col\_vals\_geo\_valid](../../reference/Validate.col_vals_geo_valid.md#pointblank.Validate.col_vals_geo_valid): is each geometry (or point) valid?

```yaml
- col_vals_geo_valid:
    columns: geometry                  # REQUIRED: Geometry column(s), or a point
    allow_empty: false                 # OPTIONAL: Allow empty geometries (default: false)
    allow_null_island: false           # OPTIONAL: Allow geometries at (0, 0) (default: false)
    allow_antimeridian_jump: false     # OPTIONAL: Allow jumps across 180° (default: false)
    orientation: ccw                   # OPTIONAL: ccw or cw, for the winding of polygons
    crs_area: false                    # OPTIONAL: Check the CRS's area of use (default: false)
    format: wkt                        # OPTIONAL: wkt or wkb for a text or binary column
    na_pass: false                     # OPTIONAL: Pass NULL values
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    brief: "Zones are valid"           # OPTIONAL: Step description
```

[col\_vals\_geo\_in\_region](../../reference/Validate.col_vals_geo_in_region.md#pointblank.Validate.col_vals_geo_in_region): is each geometry (or point) inside a region?

```yaml
- col_vals_geo_in_region:
    columns: pb.geo.point(lon="lon", lat="lat")  # REQUIRED: Geometry column(s), or a point
    region: CA                         # REQUIRED: Country code(s), land, bbox, WKT, GeoJSON, .geojson path, or pb.col()
    boundary: true                     # OPTIONAL: Pass geometries on the boundary (default: true)
    format: wkt                        # OPTIONAL: wkt or wkb for a text or binary column
    na_pass: false                     # OPTIONAL: Pass NULL values (and missing codes)
    brief: "Depots are in Canada"      # OPTIONAL: Step description
```

The region is a country code (`CA` or `CAN`), a list of them (`[CA, US]`), `land` (every country),
a bounding box as a list (`[-95.2, 41.6, -57.1, 62.6]`, for `[xmin, ymin, xmax, ymax]`), a polygon
as WKT or GeoJSON, or the path of a `.geojson` file. A column given with `pb.col()` is a region in
each row, the country of each row's code:

```yaml
- col_vals_geo_in_region:
    columns: pb.geo.point(lon="lon", lat="lat")
    region: pb.col("country")          # The country code of each row
```

A table of polygons, in `region:` or as the `ref_table:` of a region in each row (with
`ref_column:`), can only be given in Python.

[col\_vals\_geo\_type](../../reference/Validate.col_vals_geo_type.md#pointblank.Validate.col_vals_geo_type): is each geometry of an expected type?

```yaml
- col_vals_geo_type:
    columns: geometry                  # REQUIRED: Geometry column(s)
    types: [Polygon, MultiPolygon]     # REQUIRED: Geometry type(s)
    dims: xy                           # OPTIONAL: xy, xyz, xym, or xyzm
    format: wkt                        # OPTIONAL: wkt or wkb for a text or binary column
    na_pass: false                     # OPTIONAL: Pass NULL (and empty) geometries
    brief: "Zones are polygons"        # OPTIONAL: Step description
```

[col\_geo\_crs\_match](../../reference/Validate.col_geo_crs_match.md#pointblank.Validate.col_geo_crs_match): is a geometry column in the expected CRS?

```yaml
- col_geo_crs_match:
    columns: geometry                  # REQUIRED: Geometry column(s)
    crs: EPSG:4326                     # REQUIRED: Expected CRS (e.g., EPSG:4326 or 4326)
    exact: false                       # OPTIONAL: Require an exact match, axis order included
    brief: "Zones are in WGS 84"       # OPTIONAL: Step description
```

[col\_vals\_geo\_precision](../../reference/Validate.col_vals_geo_precision.md#pointblank.Validate.col_vals_geo_precision): does each geometry have enough decimals?

```yaml
- col_vals_geo_precision:
    columns: pb.geo.point(lon="lon", lat="lat")  # REQUIRED: Geometry column(s), or a point
    min_decimals: 3                    # REQUIRED: Decimals of the most precise coordinate
    format: wkt                        # OPTIONAL: wkt or wkb for a text or binary column
    na_pass: false                     # OPTIONAL: Pass NULL (and empty) geometries
    brief: "Customers are geocoded"    # OPTIONAL: Step description
```

[col\_vals\_geo\_not\_stacked](../../reference/Validate.col_vals_geo_not_stacked.md#pointblank.Validate.col_vals_geo_not_stacked): are too many rows at the same location?

```yaml
- col_vals_geo_not_stacked:
    columns: pb.geo.point(lon="lon", lat="lat")  # REQUIRED: Geometry column(s), or a point
    max_rows: 1                        # OPTIONAL: Rows allowed at a location (default: 1)
    decimals: 3                        # OPTIONAL: Round the coordinates first
    format: wkt                        # OPTIONAL: wkt or wkb for a text or binary column
    na_pass: false                     # OPTIONAL: Pass NULL (and empty) geometries
    brief: "No stacked customers"      # OPTIONAL: Step description
```

With `within:` instead of `decimals:` (the two can't both be given), a row counts the rows within
that distance of its location, in the units of the CRS:

```yaml
- col_vals_geo_not_stacked:
    columns: pb.geo.point(lon="lon", lat="lat")  # REQUIRED: Geometry column(s), or a point
    max_rows: 1                        # OPTIONAL: Rows allowed near a location (default: 1)
    within: 0.001                      # OPTIONAL: Distance that counts as near (not with decimals)
```

[col\_vals\_geo\_speed](../../reference/Validate.col_vals_geo_speed.md#pointblank.Validate.col_vals_geo_speed): do the points of each track move too fast?

```yaml
- col_vals_geo_speed:
    columns: pb.geo.point(lon="lon", lat="lat")  # REQUIRED: Point geometry column(s), or a point
    max_speed: 150                     # REQUIRED: Fastest speed allowed, in units
    order_by: time                     # REQUIRED: Datetime column, or numeric one of seconds
    by: van                            # OPTIONAL: Column(s) whose values make up a track
    units: km/h                        # OPTIONAL: km/h, m/s, mph, or kn (default: km/h)
    format: wkt                        # OPTIONAL: wkt or wkb for a text or binary column
    na_pass: false                     # OPTIONAL: Pass NULL (and empty) points
    brief: "No bad GPS fixes"          # OPTIONAL: Step description
```

[col\_vals\_geo\_not\_overlapping](../../reference/Validate.col_vals_geo_not_overlapping.md#pointblank.Validate.col_vals_geo_not_overlapping): do any polygons overlap each other?

```yaml
- col_vals_geo_not_overlapping:
    columns: geometry                  # REQUIRED: Geometry column(s) of polygons
    max_overlap: 0                     # OPTIONAL: Largest area shared, in CRS units squared
    format: wkt                        # OPTIONAL: wkt or wkb for a text or binary column
    na_pass: false                     # OPTIONAL: Pass NULL (and empty) geometries
    brief: "Districts don't overlap"   # OPTIONAL: Step description
```

[col\_vals\_geo\_coverage](../../reference/Validate.col_vals_geo_coverage.md#pointblank.Validate.col_vals_geo_coverage): do the polygons form a valid coverage?

```yaml
- col_vals_geo_coverage:
    columns: geometry                  # REQUIRED: Geometry column(s) of polygons
    gap_width: 0                       # OPTIONAL: Narrowest gap allowed, in CRS units
    match_vertices: true               # OPTIONAL: Neighbours must share their vertices
    format: wkt                        # OPTIONAL: wkt or wkb for a text or binary column
    na_pass: false                     # OPTIONAL: Pass NULL (and empty) geometries
    brief: "Districts tile the city"   # OPTIONAL: Step description
```

[col\_vals\_geo\_not\_dangling](../../reference/Validate.col_vals_geo_not_dangling.md#pointblank.Validate.col_vals_geo_not_dangling): do any lines stop just short of (or just past)
another?

```yaml
- col_vals_geo_not_dangling:
    columns: geometry                  # REQUIRED: Geometry column(s) of lines
    tolerance: 1                       # REQUIRED: Distance within which an end dangles, in CRS units
    format: wkt                        # OPTIONAL: wkt or wkb for a text or binary column
    na_pass: false                     # OPTIONAL: Pass NULL (and empty) geometries
    brief: "Roads meet at junctions"   # OPTIONAL: Step description
```

[col\_vals\_geo\_noded](../../reference/Validate.col_vals_geo_noded.md#pointblank.Validate.col_vals_geo_noded): do any lines cross or touch another (or themselves)
away from their vertices?

```yaml
- col_vals_geo_noded:
    columns: geometry                  # REQUIRED: Geometry column(s) of lines
    at: vertices                       # OPTIONAL: Where lines may meet: vertices or ends
    format: wkt                        # OPTIONAL: wkt or wkb for a text or binary column
    na_pass: false                     # OPTIONAL: Pass NULL (and empty) geometries
    brief: "Streets meet at nodes"     # OPTIONAL: Step description
```

[col\_vals\_geo\_not\_isolated](../../reference/Validate.col_vals_geo_not_isolated.md#pointblank.Validate.col_vals_geo_not_isolated): is any geometry (or point) far from all the
others?

```yaml
- col_vals_geo_not_isolated:
    columns: pb.geo.point(lon="lon", lat="lat")  # REQUIRED: Geometry column(s), or a point
    max_distance: 0.5                  # REQUIRED: Distance within which rows are near, in CRS units
    min_rows: 1                        # OPTIONAL: Fewest other rows that must be near (default: 1)
    format: wkt                        # OPTIONAL: wkt or wkb for a text or binary column
    na_pass: false                     # OPTIONAL: Pass NULL (and empty) geometries
    brief: "Customers aren't alone"    # OPTIONAL: Step description
```

Neither these steps nor the `pb.geo` helpers need `allow_python=True`. See the
[Validating Geospatial Data](../advanced-validation/geospatial-data.md) page for what each
one checks.

### Trend Validation Methods

[col\_vals\_increasing](../../reference/Validate.col_vals_increasing.md#pointblank.Validate.col_vals_increasing): are column data increasing row-by-row?

```yaml
- col_vals_increasing:
    columns: [column_name]             # REQUIRED: Column(s) to validate
    allow_stationary: false            # OPTIONAL: Allow consecutive equal values (default: false)
    decreasing_tol: 0.5                # OPTIONAL: Tolerance for negative movement (default: null)
    na_pass: false                     # OPTIONAL: Pass NULL values
    order_by: date                     # OPTIONAL: Column(s) that put the rows in order
    pre: |                             # OPTIONAL: Data preprocessing
      lambda df: df.filter(condition)
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    actions:                           # OPTIONAL: Step-level actions
      warning: "Custom message"
    brief: "Values must increase"      # OPTIONAL: Step description
```

This validation checks whether values in a column increase as you move down the rows. Useful for
validating time-series data, sequence numbers, or any monotonically increasing values.

Parameters:

* `allow_stationary`: If `true`, allows consecutive values to be equal (stationary phases). For
  example, `[1, 2, 2, 3]` would pass when `true` but fail at the third value when `false`.
* `decreasing_tol`: Absolute tolerance for negative movement. Setting this to `0.5` means values can
  decrease by up to 0.5 units and still pass. Setting any value also sets `allow_stationary` to `true`.
* `order_by`: Column (or list of columns) that puts the rows in order before comparing values.
  Required for database tables, which have no inherent row order.

Examples:

```yaml
# Strict increasing validation
- col_vals_increasing:
    columns: timestamp_seconds
    brief: "Timestamps must strictly increase"

# Allow stationary values
- col_vals_increasing:
    columns: version_number
    allow_stationary: true
    brief: "Version numbers should increase (ties allowed)"

# With tolerance for small decreases
- col_vals_increasing:
    columns: temperature
    decreasing_tol: 0.1
    brief: "Temperature trend (small drops allowed)"
```

[col\_vals\_decreasing](../../reference/Validate.col_vals_decreasing.md#pointblank.Validate.col_vals_decreasing): are column data decreasing row-by-row?

```yaml
- col_vals_decreasing:
    columns: [column_name]             # REQUIRED: Column(s) to validate
    allow_stationary: false            # OPTIONAL: Allow consecutive equal values (default: false)
    increasing_tol: 0.5                # OPTIONAL: Tolerance for positive movement (default: null)
    na_pass: false                     # OPTIONAL: Pass NULL values
    order_by: date                     # OPTIONAL: Column(s) that put the rows in order
    pre: |                             # OPTIONAL: Data preprocessing
      lambda df: df.filter(condition)
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    actions:                           # OPTIONAL: Step-level actions
      warning: "Custom message"
    brief: "Values must decrease"      # OPTIONAL: Step description
```

This validation checks whether values in a column decrease as you move down the rows. Useful for
countdown timers, inventory depletion, or any monotonically decreasing values.

Parameters:

* `allow_stationary`: If `true`, allows consecutive values to be equal (stationary phases). For
  example, `[10, 8, 8, 5]` would pass when `true` but fail at the third value when `false`.
* `increasing_tol`: Absolute tolerance for positive movement. Setting this to `0.5` means values can
  increase by up to 0.5 units and still pass. Setting any value also sets `allow_stationary` to `true`.

Examples:

```yaml
# Strict decreasing validation
- col_vals_decreasing:
    columns: countdown_timer
    brief: "Timer must strictly decrease"

# Allow stationary values
- col_vals_decreasing:
    columns: priority_score
    allow_stationary: true
    brief: "Priority scores should decrease (ties allowed)"

# With tolerance for small increases
- col_vals_decreasing:
    columns: stock_level
    increasing_tol: 5
    brief: "Stock levels decrease (small restocks allowed)"
```

### Outlier and Run Comparison Methods

[col\_vals\_not\_outlier](../../reference/Validate.col_vals_not_outlier.md#pointblank.Validate.col_vals_not_outlier): are column data free of outliers?

```yaml
- col_vals_not_outlier:
    columns: [column_name]             # REQUIRED: Column(s) to validate (numeric)
    method: mad                        # OPTIONAL: mad, iqr, or zscore (default: mad)
    k: 3                               # OPTIONAL: Width of the normal range (default: 3, 1.5 for iqr)
    window: 20                         # OPTIONAL: Compare with the values just before (default: null)
    order_by: step                     # OPTIONAL: Column(s) that put the rows in order
    na_pass: false                     # OPTIONAL: Pass missing values
    brief: "No gradient spikes"        # OPTIONAL: Step description
```

The normal range is found from the column's own values, with the methods of `pb.anomaly()`: the
median plus or minus `k` scaled median absolute deviations (`mad`), the quartiles widened by `k`
interquartile ranges (`iqr`), or the mean plus or minus `k` standard deviations (`zscore`). Without
`window`, each value is compared with the range of the whole column.

Parameters:

* `window`: Compare each value with the range of the `window` values before it (at least 2), for a
  column that trends. The first `window` rows have no range and pass.
* `order_by`: Column (or list of columns) that puts the rows in order for `window`. Required for
  database tables, which have no inherent row order. It must have no ties and no missing values.

[col\_vals\_within\_runs](../../reference/Validate.col_vals_within_runs.md#pointblank.Validate.col_vals_within_runs): are column data within the spread of reference runs?

```yaml
- col_vals_within_runs:
    columns: loss                      # REQUIRED: Column(s) to validate (numeric)
    runs:                              # REQUIRED: At least two reference runs (file paths)
    - runs/run_1.parquet
    - runs/run_2.parquet
    - runs/run_3.parquet
    keys: step                         # REQUIRED: Column(s) that align the rows with the runs
    method: zscore                     # OPTIONAL: zscore, mad, iqr, or range (default: zscore)
    k: 5                               # OPTIONAL: Width of the band (default: 5 pooled; else 3, 1.5 iqr, 0 range)
    spread: pooled                     # OPTIONAL: pooled or key (default: pooled for zscore, key otherwise)
    atol: 0.01                         # OPTIONAL: Widen each band by an absolute amount (default: 0)
    rtol: 0                            # OPTIONAL: Widen each band by a fraction of its center (default: 0)
    min_runs: 2                        # OPTIONAL: Runs a key needs to have a band (default: 2)
    na_pass: false                     # OPTIONAL: Pass missing values
    brief: "Loss is like that of the reference runs"  # OPTIONAL: Step description
```

For each key, the band is found from the runs\' values at that key, and widened on both sides by
`atol + rtol * |center|`. With `spread: pooled` (the default for `zscore`), the band is the mean
plus or minus `k` standard deviations, with one standard deviation, as a share of the mean, pooled
from all the keys; with `spread: key`, each band uses the values at its key alone. A value passes if it's in the band of its key. A key with fewer than
`min_runs` reference values has no band, and its rows fail. Each run is read at interrogation, as
the `tbl_compare` of `tbl_match` is, and needs one row for each key. `pre` is applied to each run as
well as to the table.

### Chat Format Methods

[col\_vals\_chat\_format](../../reference/Validate.col_vals_chat_format.md#pointblank.Validate.col_vals_chat_format): is each value a well-formed chat conversation?

```yaml
- col_vals_chat_format:
    columns: messages                  # REQUIRED: Column(s) with the conversations
    roles: [system, user, assistant]   # OPTIONAL: The roles that a message can have
    alternate: true                    # OPTIONAL: No role follows itself in the turns
    first_role: user                   # OPTIONAL: Role of the first turn (after a system message)
    last_role: assistant               # OPTIONAL: Role of the last message
    allow_empty: false                 # OPTIONAL: Allow messages with empty content
    role_key: role                     # OPTIONAL: Key of each message's role
    content_key: content               # OPTIONAL: Key of each message's content
    na_pass: false                     # OPTIONAL: Pass missing values
    brief: "Conversations for fine-tuning"  # OPTIONAL: Step description
```

A conversation is a list of messages (each a dictionary with a role and some content) or the same
as JSON text.

## Row-based Validations

[rows\_distinct](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct): are row data distinct?

```yaml
- rows_distinct                        # Simple form

- rows_distinct:                       # With parameters
    columns_subset: [col1, col2]       # OPTIONAL: Check subset of columns
    pre: |                             # OPTIONAL: Data preprocessing
      lambda df: df.filter(condition)
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    actions:                           # OPTIONAL: Step-level actions
      warning: "Custom message"
    brief: "No duplicate rows"         # OPTIONAL: Step description
```

[rows\_complete](../../reference/Validate.rows_complete.md#pointblank.Validate.rows_complete): are row data complete?

```yaml
- rows_complete                        # Simple form

- rows_complete:                       # With parameters
    columns_subset: [col1, col2]       # OPTIONAL: Check subset of columns
    blank_is_null: false               # OPTIONAL: Blank strings make a row incomplete
    pre: |                             # OPTIONAL: Data preprocessing
      lambda df: df.filter(condition)
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    actions:                           # OPTIONAL: Step-level actions
      warning: "Custom message"
    brief: "Complete rows only"        # OPTIONAL: Step description
```

[rows\_near\_distinct](../../reference/Validate.rows_near_distinct.md#pointblank.Validate.rows_near_distinct): are rows free of near duplicates?

```yaml
- rows_near_distinct:
    columns: text                      # REQUIRED: Column(s) with the text of each row
    method: minhash                    # OPTIONAL: "minhash" (default) or "exact"
    threshold: 0.85                    # OPTIONAL: Lowest Jaccard similarity of a near duplicate
    ngram: 5                           # OPTIONAL: Words in each n-gram (MinHash)
    num_perm: 128                      # OPTIONAL: Hash functions of the signatures (MinHash)
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.05
    brief: "No near-duplicate documents"  # OPTIONAL: Step description
```

[rows\_not\_contaminated](../../reference/Validate.rows_not_contaminated.md#pointblank.Validate.rows_not_contaminated): does the text of each row not overlap with a
reference, like a benchmark?

```yaml
- rows_not_contaminated:
    columns: text                      # REQUIRED: Column(s) with the text of each row
    reference: benchmark.csv           # REQUIRED: The texts to check against
    reference_columns: question        # OPTIONAL: Column(s) of the reference with its texts
    method: ngram                      # OPTIONAL: "ngram" (default), "exact", or "minhash"
    ngram: 13                          # OPTIONAL: Words in each n-gram
    threshold: 0.8                     # OPTIONAL: Lowest Jaccard similarity (MinHash)
    num_perm: 128                      # OPTIONAL: Hash functions of the signatures (MinHash)
    brief: "No benchmark questions"    # OPTIONAL: Step description
```

The `reference` can be the path of a CSV or Parquet file, a list of texts, a dictionary of
references by name (so that the note says which one each overlap is with), or a `python:` block
that makes a table (which needs `allow_python=True`):

```yaml
# Two benchmarks, by name
- rows_not_contaminated:
    columns: text
    reference:
      quiz: quiz_questions.csv
      trivia:
      - "Which planet has the most moons?"
      - "What is the tallest mountain on Earth?"
    reference_columns: question
```

## Structure Validations

[col\_exists](../../reference/Validate.col_exists.md#pointblank.Validate.col_exists): does column exist in the table?

```yaml
- col_exists:
    columns: [col1, col2, col3]        # REQUIRED: Column(s) that must exist
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    actions:                           # OPTIONAL: Step-level actions
      warning: "Custom message"
    brief: "Required columns exist"    # OPTIONAL: Step description
```

[col\_schema\_match](../../reference/Validate.col_schema_match.md#pointblank.Validate.col_schema_match): does the table have expected column names and data types?

```yaml
- col_schema_match:
    schema:                            # REQUIRED: Expected schema
      columns:
        - [column_name, "data_type"]   # Column with type validation
        - column_name                  # Column name only (no type check)
        - [column_name]                # Alternative syntax
    complete: true                     # OPTIONAL: Require exact column set
    in_order: true                     # OPTIONAL: Require exact column order
    case_sensitive_colnames: true      # OPTIONAL: Case-sensitive column names
    case_sensitive_dtypes: true        # OPTIONAL: Case-sensitive data types
    full_match_dtypes: true            # OPTIONAL: Exact type matching
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    actions:                           # OPTIONAL: Step-level actions
      warning: "Custom message"
    brief: "Schema validation"         # OPTIONAL: Step description
```

[row\_count\_match](../../reference/Validate.row_count_match.md#pointblank.Validate.row_count_match): does the table have n rows?

```yaml
- row_count_match:
    count: 1000                        # REQUIRED: Expected row count
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    actions:                           # OPTIONAL: Step-level actions
      warning: "Custom message"
    brief: "Expected row count"        # OPTIONAL: Step description
```

[col\_count\_match](../../reference/Validate.col_count_match.md#pointblank.Validate.col_count_match): does the table have n columns?

```yaml
- col_count_match:
    count: 10                          # REQUIRED: Expected column count
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    actions:                           # OPTIONAL: Step-level actions
      warning: "Custom message"
    brief: "Expected column count"     # OPTIONAL: Step description
```

[tbl\_match](../../reference/Validate.tbl_match.md#pointblank.Validate.tbl_match): does the table match a comparison table?

```yaml
- tbl_match:
    tbl_compare:                       # REQUIRED: Comparison table
      python: |
        pb.load_dataset("reference_table", tbl_type="polars")
    pre: |                             # OPTIONAL: Data preprocessing
      lambda df: df.filter(condition)
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.0
    actions:                           # OPTIONAL: Step-level actions
      warning: "Custom message"
    brief: "Table structure matches"   # OPTIONAL: Step description
```

This validation performs a comprehensive comparison between the target table and a comparison table,
using progressively stricter checks:

1.  **Column count match**: both tables have the same number of columns
2.  **Row count match**: both tables have the same number of rows
3.  **Schema match (loose)**: column names and dtypes match (case-insensitive, any order)
4.  **Schema match (order)**: columns in correct order (case-insensitive names)
5.  **Schema match (exact)**: column names match exactly (case-sensitive, correct order)
6.  **Data match**: values in corresponding cells are identical

The validation fails at the first check that doesn't pass, making it easy to diagnose mismatches.
This operates over a single test unit (pass/fail for complete table match).

**Cross-backend validation**: [tbl\_match()](../../reference/Validate.tbl_match.md#pointblank.Validate.tbl_match) supports automatic backend
coercion when comparing tables from different backends (e.g., Polars vs. Pandas, DuckDB vs. SQLite).
The comparison table is automatically converted to match the target table's backend.

Examples:

```yaml
# Compare against reference dataset
- tbl_match:
    tbl_compare:
      python: |
        pb.load_dataset("expected_output", tbl_type="polars")
    brief: "Output matches expected results"

# Compare against CSV file
- tbl_match:
    tbl_compare:
      python: |
        pl.read_csv("reference_data.csv")
    brief: "Matches reference CSV"

# Compare with preprocessing on target table only
- tbl_match:
    tbl_compare:
      python: |
        pb.load_dataset("reference_table", tbl_type="polars")
    pre: |
      lambda df: df.select(["id", "name", "value"])
    brief: "Selected columns match reference"
```

## Special Validation Methods

[conjointly](../../reference/Validate.conjointly.md#pointblank.Validate.conjointly): are multiple validations having a joint dependency?

```yaml
- conjointly:
    expressions:                       # REQUIRED: List of lambda expressions
      - "lambda df: df['d'] > df['a']"
      - "lambda df: df['a'] > 0"
      - "lambda df: df['a'] + df['d'] < 12000"
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    actions:                           # OPTIONAL: Step-level actions
      warning: "Custom message"
    brief: "All conditions must pass"  # OPTIONAL: Step description
```

[specially](../../reference/Validate.specially.md#pointblank.Validate.specially): do table data pass a custom validation function?

```yaml
- specially:
    expr:                              # REQUIRED: Custom validation function
      "lambda df: df.select(pl.col('a') + pl.col('d') > 0)"
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    actions:                           # OPTIONAL: Step-level actions
      warning: "Custom message"
    brief: "Custom validation"         # OPTIONAL: Step description
```

Alternative syntax with Python expressions:

```yaml
- specially:
    expr:
      python: |
        lambda df: df.select(pl.col('amount') > 0)
```

For Pandas DataFrames (when using `df_library: pandas`):

```yaml
- specially:
    expr: "lambda df: df.assign(is_valid=df['a'] + df['d'] > 0)"
```

## AI-Powered Validation

[prompt](../../reference/Validate.prompt.md#pointblank.Validate.prompt): validate rows using AI/LLM-powered analysis

```yaml
- prompt:
    prompt: "Values should be positive and realistic"  # REQUIRED: Natural language criteria
    model: "anthropic:claude-sonnet-5-5"               # REQUIRED: Model identifier
    columns_subset: [column1, column2]                 # OPTIONAL: Columns to validate
    batch_size: 1000                                   # OPTIONAL: Rows per batch (default: 1000)
    max_concurrent: 3                                  # OPTIONAL: Concurrent API requests (default: 3)
    pre: |                                             # OPTIONAL: Data preprocessing
      lambda df: df.filter(condition)
    thresholds:                                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    actions:                                           # OPTIONAL: Step-level actions
      warning: "Custom message"
    brief: "AI validation"                             # OPTIONAL: Step description
```

This validation method uses Large Language Models (LLMs) to validate rows of data based on natural
language criteria. Each row becomes a test unit that either passes or fails the validation criteria,
producing binary True/False results that integrate with standard Pointblank reporting.

**Supported models:**

* **Anthropic**: `"anthropic:claude-sonnet-5-5"`, `"anthropic:claude-opus-5-5"`
* **OpenAI**: `"openai:gpt-5.6-sol"`, `"openai:gpt-5.6-terra"`
* **Ollama**: `"ollama:<model-name>"` (e.g., `"ollama:llama3"`)
* **Bedrock**: `"bedrock:<model-name>"`

**Authentication**: API keys are automatically loaded from environment variables or `.env` files:

* **OpenAI**: Set `OPENAI_API_KEY` environment variable or add to `.env` file
* **Anthropic**: Set `ANTHROPIC_API_KEY` environment variable or add to `.env` file
* **Ollama**: No API key required (runs locally)
* **Bedrock**: Configure AWS credentials through standard AWS methods

Example `.env` file:

```plaintext
ANTHROPIC_API_KEY="your_anthropic_api_key_here"
OPENAI_API_KEY="your_openai_api_key_here"
```

**Performance optimization**: The validation process uses row signature memoization to avoid
redundant LLM calls. When multiple rows have identical values in the selected columns, only one
representative row is validated, and the result is applied to all matching rows. This dramatically
reduces API costs and processing time for datasets with repetitive patterns.

Examples:

```yaml
# Basic AI validation
- prompt:
    prompt: "Email addresses should look realistic and professional"
    model: "anthropic:claude-sonnet-5-5"
    columns_subset: [email]

# Complex semantic validation
- prompt:
    prompt: "Product descriptions should mention the product category and include at least one benefit"
    model: "openai:gpt-5.6-sol"
    columns_subset: [product_name, description, category]
    batch_size: 500
    max_concurrent: 5

# Sentiment analysis
- prompt:
    prompt: "Customer feedback should express positive sentiment"
    model: "anthropic:claude-sonnet-5-5"
    columns_subset: [feedback_text, rating]

# Context-dependent validation
- prompt:
    prompt: "For high-value transactions (amount > 1000), a detailed justification should be provided"
    model: "openai:gpt-5.6-sol"
    columns_subset: [amount, justification, approver]
    thresholds:
      warning: 0.05
      error: 0.15

# Local model with Ollama
- prompt:
    prompt: "Transaction descriptions should be clear and professional"
    model: "ollama:llama3"
    columns_subset: [description]
```

**Best practices for AI validation:**

* Be specific and clear in your prompt criteria
* Include only necessary columns in `columns_subset` to reduce API costs
* Start with smaller `batch_size` for testing, increase for production
* Adjust `max_concurrent` based on API rate limits
* Use thresholds appropriate for probabilistic validation results
* Consider cost implications for large datasets
* Test prompts on sample data before full deployment

**When to use AI validation:**

* Semantic checks (e.g., "does the description match the category?")
* Context-dependent validation (e.g., "is the justification appropriate for the amount?")
* Subjective quality assessment (e.g., "is the text professional?")
* Pattern recognition that's hard to express programmatically
* Natural language understanding tasks

**When NOT to use AI validation:**

* Simple numeric comparisons (use [col\_vals\_gt](../../reference/Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt),
   [col\_vals\_lt](../../reference/Validate.col_vals_lt.md#pointblank.Validate.col_vals_lt), etc.)
* Exact pattern matching (use [col\_vals\_regex](../../reference/Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex))
* Schema validation (use [col\_schema\_match](../../reference/Validate.col_schema_match.md#pointblank.Validate.col_schema_match))
* Performance-critical validations with large datasets
* When deterministic results are required

## Model-Scored Validation

[col\_vals\_scored](../../reference/Validate.col_vals_scored.md#pointblank.Validate.col_vals_scored): are the scores that a model gives each row within bounds?

```yaml
- col_vals_scored:
    columns: [query, passage]                          # REQUIRED: Column(s) given to the scorer
    scorer:                                            # REQUIRED: An adapter and its settings
      reranker:
        provider: sentence-transformers
        query: query
        document: passage
    min_val: 0.5                                       # OPTIONAL: Lowest passing score
    max_val: 1.0                                       # OPTIONAL: Highest passing score
    na_pass: false                                     # OPTIONAL: Pass rows without a score
    cache: .scores                                     # OPTIONAL: Directory of a score cache
    keep_scores: true                                  # OPTIONAL: Keep the scores (`pb_score_`)
    pre: |                                             # OPTIONAL: Data preprocessing
      lambda df: df.head(1000)
    thresholds:                                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    brief: "Passages answer their queries"             # OPTIONAL: Step description
```

At least one of `min_val` and `max_val` is needed. The scorer is written as one of the adapters of
`pb.scorers` with its settings, as `{<adapter>: {<settings>}}`, where the adapter is one of
[embedding\_similarity](../../reference/scorers.embedding_similarity.md#pointblank.scorers.embedding_similarity), [reranker](../../reference/scorers.reranker.md#pointblank.scorers.reranker), [classifier](../../reference/scorers.classifier.md#pointblank.scorers.classifier), [langid](../../reference/scorers.langid.md#pointblank.scorers.langid), [perplexity](../../reference/scorers.perplexity.md#pointblank.scorers.perplexity), [text\_stat](../../reference/scorers.text_stat.md#pointblank.scorers.text_stat), or
[token\_count](../../reference/scorers.token_count.md#pointblank.scorers.token_count). A scorer that's a
function of your own is written as a `python:` block, which is only run with `allow_python=True`:

```yaml
# Text in English, with a cache of the scores on disk
- col_vals_scored:
    columns: text
    scorer:
      langid:
        expected: en
    min_val: 0.5
    cache: .scores

# The language of each row given by another column
- col_vals_scored:
    columns: text
    scorer:
      langid:
        expected_column: lang
    min_val: 0.5

# Documents of at least 50 words, and at most 2048 tokens
- col_vals_scored:
    columns: text
    scorer:
      text_stat:
        stat: word_count
    min_val: 50
- col_vals_scored:
    columns: text
    scorer:
      token_count:
        tokenizer: "tiktoken:cl100k_base"
    max_val: 2048

# Documents of educational quality (a regression model, scored from 0 to 5)
- col_vals_scored:
    columns: text
    scorer:
      classifier:
        hf_model: HuggingFaceFW/fineweb-edu-classifier
        function_to_apply: none
    min_val: 2.5

# A scorer of your own (needs `allow_python=True`)
- col_vals_scored:
    columns: text
    scorer:
      python: |
        pb.scorers.from_function(lambda row: len(row["text"].split()), name="words", per_row=True)
    min_val: 5
```

See the [Scored Validation](../advanced-validation/scored-validation.md) article for more on
scorers and the score cache.

## Data Quality Methods

[col\_pct\_null](../../reference/Validate.col_pct_null.md#pointblank.Validate.col_pct_null): is the percentage of null values in a column within bounds?

```yaml
- col_pct_null:
    columns: [column_name]             # REQUIRED: Column(s) to validate
    value: 0.05                        # REQUIRED: Maximum allowed null fraction
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    actions:                           # OPTIONAL: Step-level actions
      warning: "Custom message"
    brief: "Null rate check"           # OPTIONAL: Step description
```

[data\_freshness](../../reference/Validate.data_freshness.md#pointblank.Validate.data_freshness): is the data in a date/datetime column recent?

```yaml
- data_freshness:
    column: date_column                # REQUIRED: Date/datetime column
    max_age: "24h"                     # REQUIRED: Maximum age of data
    timezone: "UTC"                    # OPTIONAL: Timezone for naive datetimes
    allow_future: "5m"                 # OPTIONAL: Allow data this far ahead (true for any amount)
    thresholds:                        # OPTIONAL: Step-level thresholds
      warning: 0.1
    actions:                           # OPTIONAL: Step-level actions
      warning: "Custom message"
    brief: "Data is recent"            # OPTIONAL: Step description
```

## Aggregate Validations

Aggregate methods validate column-level statistics (sum, average, standard deviation) against a
threshold. They follow the pattern `col_{stat}_{comparator}`:

```yaml
# Sum validations
- col_sum_gt:
    columns: [revenue]
    value: 0
    brief: "Total revenue is positive"

# Average validations
- col_avg_le:
    columns: [rating]
    value: 5
    brief: "Average rating at most 5"

# Standard deviation validations
- col_sd_lt:
    columns: [temperature]
    value: 10
    brief: "Temperature variation is bounded"
```

Available aggregate methods:

* **Sum**: [col\_sum\_gt](../../reference/Validate.col_sum_gt.md#pointblank.Validate.col_sum_gt), [col\_sum\_lt](../../reference/Validate.col_sum_lt.md#pointblank.Validate.col_sum_lt), [col\_sum\_ge](../../reference/Validate.col_sum_ge.md#pointblank.Validate.col_sum_ge), [col\_sum\_le](../../reference/Validate.col_sum_le.md#pointblank.Validate.col_sum_le), [col\_sum\_eq](../../reference/Validate.col_sum_eq.md#pointblank.Validate.col_sum_eq)
* **Average**: [col\_avg\_gt](../../reference/Validate.col_avg_gt.md#pointblank.Validate.col_avg_gt), [col\_avg\_lt](../../reference/Validate.col_avg_lt.md#pointblank.Validate.col_avg_lt), [col\_avg\_ge](../../reference/Validate.col_avg_ge.md#pointblank.Validate.col_avg_ge), [col\_avg\_le](../../reference/Validate.col_avg_le.md#pointblank.Validate.col_avg_le), [col\_avg\_eq](../../reference/Validate.col_avg_eq.md#pointblank.Validate.col_avg_eq)
* **Standard deviation**: [col\_sd\_gt](../../reference/Validate.col_sd_gt.md#pointblank.Validate.col_sd_gt), [col\_sd\_lt](../../reference/Validate.col_sd_lt.md#pointblank.Validate.col_sd_lt), [col\_sd\_ge](../../reference/Validate.col_sd_ge.md#pointblank.Validate.col_sd_ge), [col\_sd\_le](../../reference/Validate.col_sd_le.md#pointblank.Validate.col_sd_le), [col\_sd\_eq](../../reference/Validate.col_sd_eq.md#pointblank.Validate.col_sd_eq)

All aggregate methods accept these common parameters: `columns`, `value`, `thresholds`, `actions`,
`brief`, `active`, and `pre`.

# Step Bundles

A step bundle is an entry of `steps:` that adds a set of steps at once. Its key is the name of a
function that makes validation steps, and its arguments are those of the function, with the same
names and defaults. The entry is expanded in place into the steps the function makes, as
`.add_steps(...)` does in Python, so the report, the step numbers, and the briefs are the same as
for the Python validation. A bundle can be mixed with ordinary steps, and the steps that come after
it are numbered after all of its steps.

There are two bundles, for the data of a RAG system. See
[Checking RAG Data](../advanced-validation/rag-checks.md) for what each of their checks does.

[`rag.corpus_checks`](../../reference/rag.corpus_checks.md#pointblank.rag.corpus_checks): does a corpus of chunks of text have text, unique ids, the
metadata it needs, a useful length, no near duplicates, and recent updates?

```yaml
- rag.corpus_checks:
    text: text                         # REQUIRED: Column with the text of the chunks
    chunk_id: chunk_id                 # OPTIONAL: Column of ids, which must be unique
    metadata: [source, acl]            # OPTIONAL: Column(s) that every chunk needs a value of
    min_tokens: 5                      # OPTIONAL: Fewest tokens a chunk can have
    max_tokens: 512                    # OPTIONAL: Most tokens a chunk can have
    tokenizer: whitespace              # OPTIONAL: Tokenizer of the check of length
    near_duplicates: true              # OPTIONAL: false, or a similarity in (0, 1] (true: 0.85)
    updated_at: updated_at             # OPTIONAL: Column of the times of update (needs max_age)
    max_age: 104 weeks                 # OPTIONAL: How long ago a chunk can have been updated
    reference_time: 2026-11-01         # OPTIONAL: Time the age is measured from (default: now)
    pre: |                             # OPTIONAL: Data preprocessing, for each step
      lambda df: df.filter(pl.col("lang") == "en")
    segments: source                   # OPTIONAL: Segments of each step
    thresholds:                        # OPTIONAL: Thresholds of each step
      warning: 1
    actions:                           # OPTIONAL: Actions of each step
      warning: "Step {step} failed"
    active: true                       # OPTIONAL: Whether the steps are active
```

[`rag.eval_checks`](../../reference/rag.eval_checks.md#pointblank.rag.eval_checks): does an evaluation set have text in each query, no near-duplicate
queries, a gold document for each query that's in the corpus, and relevant gold passages?

```yaml
- rag.eval_checks:
    query: question                    # REQUIRED: Column with the queries
    gold_doc_id: chunk_id              # OPTIONAL: Column with the id of each gold document
    corpus: chunks.parquet             # OPTIONAL: The corpus to look up the gold documents in
    corpus_id: chunk_id                # OPTIONAL: Its column of ids (default: as gold_doc_id)
    passage: passage                   # OPTIONAL: Column with the gold passages
    scorer:                            # OPTIONAL: Scorer of relevance (with passage and
      reranker:                        #           min_relevance)
        model: cross-encoder/ms-marco-MiniLM-L6-v2
        provider: sentence-transformers
    min_relevance: 0.2                 # OPTIONAL: Lowest score of relevance of a passage
    near_duplicates: true              # OPTIONAL: false, or a similarity in (0, 1] (true: 0.85)
    pre: |                             # OPTIONAL: Data preprocessing, for each step
      lambda df: df.head(500)
    thresholds:                        # OPTIONAL: Thresholds of each step
      warning: 1
    actions:                           # OPTIONAL: Actions of each step
      warning: "Step {step} failed"
    active: true                       # OPTIONAL: Whether the steps are active
```

The arguments are read as they are for any step: `pre`, `active`, `thresholds`, `actions`, and
`segments` take the same forms as in [Parameter Details](#parameter-details), and each step of the
bundle gets them. The scorer is written as for [`col_vals_scored`](#model-scored-validation), as
`{<adapter>: {<settings>}}` or a `python:` block. The corpus is given as `tbl` is:

* **A file or a connection string** (e.g., `chunks.parquet` or a `duckdb://` string) is loaded when
  the validation is interrogated.
* **A dataset name** (e.g., `small_table`) is loaded with the `df_library` of the config.
* **A `python:` block** is run to get the table, and needs `allow_python=True`.

An argument that the function doesn't have is an error that lists the ones it does have, and an
argument that the function rejects (such as `corpus` without `gold_doc_id`) is an error that gives
the number of the entry in `steps:`.

`<i class="callout-icon"></i>`{=html}

NoteThe cutoff of freshness is relative to each run

A YAML config is built again each time it's run, so without `reference_time`, the cutoff of the
check of freshness is the time of the run less `max_age`. That's what a scheduled check of a corpus
needs. Give `reference_time` for a fixed cutoff, as a date (`2026-11-01`), a timestamp
(`2026-11-01 12:00:00`), or a quoted ISO 8601 string.

A validation made from a bundle is written back by `to_yaml()` as the steps it expanded into, since
those are what ran. The check of freshness is then a `col_vals_ge` step with the cutoff as its
value, and a corpus or scorer that isn't a literal (such as one from a `python:` block) is a
placeholder to fill in. Step bundles are for validation configs only: a contract or a pipeline
lists its steps one by one, and a bundle there is an error.

# Column Selection Patterns

All validation methods that accept a `columns` parameter support these selection patterns:

```yaml
# Single column
columns: column_name

# Multiple columns as list
columns: [col1, col2, col3]

# Column selector functions (when used in Python expressions)
columns:
  python: |
    starts_with("prefix_")

# Examples of common patterns
columns: [customer_id, order_id]     # Specific columns
columns: user_email                  # Single column

# A field of a struct column, by its path
columns: address.country

# The lengths, or the elements, of a list column
columns: pb.list_len("items")
columns: pb.elements("tags")
columns: pb.elements("tags", how="any")
columns: pb.elements("items.price")  # A field of the elements of a list of structs

# A point made from longitude and latitude columns, and the measures of geometries
columns: pb.geo.point(lon="lon", lat="lat")
columns: pb.geo.area("geometry")
columns: pb.geo.n_points("geometry")
columns: pb.geo.inscribed_radius("geometry")
```

A column with exactly the name given is used if there is one, so a column whose name has a dot
keeps its meaning; otherwise a name with dots is a path to a field of a struct column. A path is a
string, so it needs nothing more. `pb.list_len()` and `pb.elements()` are written as they are in
Python, and don't need `allow_python=True`. See the
[Checking Nested Data](../advanced-validation/nested-data.md) page for what each one checks.
The same goes for `pb.geo.point()` and the measures `pb.geo.area()`, `pb.geo.length()`,
`pb.geo.n_points()`, `pb.geo.x()`, `pb.geo.y()`, `pb.geo.inscribed_radius()`, and
`pb.geo.clearance()` (see
[Validating Geospatial Data](../advanced-validation/geospatial-data.md)).

# Parameter Details

## Common Parameters

These parameters are available for most validation methods:

* `columns`: column selection (string, list, or selector expression; a path to a field of a
  struct column; `pb.list_len()` or `pb.elements()` for a list column; or `pb.geo.point()` or a
  `pb.geo` measure for geospatial data)
* `na_pass`: whether to pass NULL/missing values (boolean, default: false)
* `pre`: data preprocessing function (a Python lambda expression, or a SQL filter with
  `pb.where()`; see [Preprocessing Parameter](#preprocessing-parameter))
* `segments`: split the step by segment; a column name (one step per distinct value), or a list
  of column names and two-item `[column, value]` pairs (e.g., `[region, [quarter, Q1]]`), where
  the value can also be a list of values
* `thresholds`: step-level failure thresholds (dict)
* `actions`: step-level failure actions (dict)
* `brief`: step description (string, boolean, or template)
* `active`: whether the step is active (boolean, default: true)

## Active Parameter

The `active` parameter controls whether a validation step runs. It defaults to `true`; set it to
`false` to skip a step without removing it from the configuration:

```yaml
steps:
  # This step will be skipped
  - col_vals_gt:
      columns: [amount]
      value: 0
      active: false

  # This step runs normally (default active: true)
  - col_vals_not_null:
      columns: [customer_id]
```

## Preprocessing Parameter

The `pre` parameter changes the table before a step checks it. To check only some of the rows,
give it a SQL filter with `pb.where()`, which keeps the rows where a SQL condition is true:

```yaml
steps:
  # Only paid orders need a positive amount
  - col_vals_gt:
      columns: [amount]
      value: 0
      pre: pb.where("status = 'paid'")

  # Only closed tickets need a closing date
  - col_vals_not_null:
      columns: [closed_at]
      pre: pb.where("status = 'closed'")
```

The condition is written as for `col_vals_sql`, in the SQL of the table's backend. A filter isn't
Python code, so it doesn't need `allow_python=True`. Any other `pre` (e.g., a lambda) is Python code
(see [Python Expressions](#python-expressions)).

## Brief Parameter Options

The `brief` parameter supports several formats:

```yaml
brief: "Custom description"          # Custom text
brief: true                         # Auto-generated description
brief: false                        # No description
brief: "Step {step}: {auto}"        # Template with auto-generated text
brief: "Column '{col}' validation"  # Template with variables
```

template variables: `{step}`, `{col}`, `{value}`, `{set}`, `{pattern}`, `{auto}`

## Python Expressions

Several parameters support Python expressions using the `python:` block syntax:

```yaml
# Data source loading
tbl:
  python: |
    pl.scan_csv("data.csv").filter(pl.col("active") == True)

# Preprocessing
pre:
  python: |
    lambda df: df.filter(pl.col("date") >= "2024-01-01")

# Custom expressions
expr:
  python: |
    pl.col("value").is_between(0, 100)

# Callable actions
actions:
  error:
    python: |
      lambda: print("VALIDATION ERROR: Critical data quality issue detected!")
```

Python code only runs with `allow_python=True`, and it isn't sandboxed (see [Running Python
Code](#running-python-code)).

You can also use the shortcut syntax for lambda expressions:

```yaml
# Shortcut syntax (equivalent to python: block)
pre: |
  lambda df: df.filter(pl.col("status") == "active")
```

## Running Python Code

Python code in a YAML configuration (`python:` blocks and the `expr`, `pre`, and `active`
shortcuts) only runs if you allow it, with `allow_python=True`:

```python
pb.yaml_interrogate("validation.yaml", allow_python=True)
```

From the command line, use `pb run validation.yaml --allow-python`. Without it, a configuration that
contains Python code raises an error saying so.

The code isn't sandboxed. It runs with the same access as any Python script you run, so it can read
and write files, import modules, make network requests, or run commands. Treat a YAML configuration
that contains Python code like a Python script, and only allow it for configurations you wrote or
otherwise trust.

When the code runs, these names are available without importing them:

* `pb` (`pointblank`)
* `Path` from pathlib
* `datetime`, `Decimal` (from decimal), and `ZoneInfo` (from zoneinfo)
* `pl` (`polars`) if it's installed
* `pd` (`pandas`) if it's installed
* any modules given to [yaml\_interrogate()](../../reference/yaml_interrogate.md#pointblank.yaml_interrogate) with `namespaces=`

A few `pb` functions don't count as Python code when they're called with plain values (strings,
numbers, lists, and so on), so they work without `allow_python=True`:

* `pb.load_dataset()`
* `pb.col()` and `pb.ref()`
* `pb.baseline()` and `pb.anomaly()`
* `pb.seg_group()`
* `pb.has_columns()` and `pb.has_rows()`
* `pb.where()` (a SQL filter for `pre`)
* `pb.list_len()` and `pb.elements()` (the lengths or the elements of a list column, for
  `columns`)
* `pb.geo.point()`, `pb.geo.area()`, `pb.geo.length()`, `pb.geo.n_points()`, `pb.geo.x()`,
  `pb.geo.y()`, `pb.geo.inscribed_radius()`, and `pb.geo.clearance()` (a point, or a measure of a
  geometry column, for `columns`)
* the column selectors: `pb.starts_with()`, `pb.ends_with()`, `pb.contains()`, `pb.matches()`,
  `pb.everything()`, `pb.first_n()`, and `pb.last_n()` (combined with `&`, `|`, `-`, and `~` if you
  like)

The same goes for building the values that YAML has no way of writing: `Decimal()`,
`datetime.date()`, `datetime.time()`, `datetime.datetime()`, `datetime.timedelta()`, and
`ZoneInfo()`. For example, `value: {python: 'Decimal("2.2")'}` compares a column against an exact
decimal, and `value: {python: 'datetime.time(9, 30)'}` against a time of day. This is how
[Validate.to\_yaml()](../../reference/Validate.to_yaml.md#pointblank.Validate.to_yaml) writes these values.

These only load a bundled dataset or build an object. Anything else, such as `pl.col("a") > 0`,
`pb.col("a").str.len()`, or `datetime.date.today()`, is Python code.

A date or datetime can also be written as an ISO 8601 string (e.g., `"2024-01-15"` or
`"2024-01-15T10:30:00"`), with a UTC offset for a timezone-aware datetime (e.g.,
`"2024-01-15T10:30:00+05:00"` or `"2024-01-15T10:30:00Z"`).

[yaml\_to\_python()](../../reference/yaml_to_python.md#pointblank.yaml_to_python) never runs Python code from the configuration. It copies the code into the
generated Python as written, so it doesn't need `allow_python=True`.

**Examples of callable actions:**

```yaml
# Simple output with built-in functions
actions:
  warning:
    python: |
      lambda: print(f"WARNING: {sum([1, 2, 3])} validation issues detected")

# Using available variables and string formatting
actions:
  error:
    python: |
      lambda: print("ERROR: Data validation failed at " + str(len("validation")))

# Multiple statements in lambda (using parentheses)
actions:
  critical:
    python: |
      lambda: (
          print("CRITICAL ALERT:"),
          print("Immediate attention required"),
          print("Contact data team")
      )[-1]  # Return the last value
```

String template actions are plain text, so they work without `allow_python=True`. For alerting
from configurations you don't fully trust, use string template actions and handle the external
communication in your application code after validation completes.

# Composed Configurations

A YAML configuration with a top-level `defaults:` list is composed with
[Hydra](https://hydra.cc) into a plain configuration, which is then used like any other. This
requires the `hydra` extra (`pip install "pointblank[hydra]"`). For task-oriented instructions,
see [Composing Configurations with Hydra](hydra-composition.md).

## Additional Top-level Keys

```yaml
defaults:                              # Selections from config groups
  - override /pointblank/tbl: small_table
  - override /pointblank/checks:
      - ids
  - _self_
vars:                                  # Values for `${vars.<name>}` interpolations
  id_column: a
```

* `defaults`: a list of config group selections. It is consumed by the composition.
* `vars`: a mapping of any values, for use in interpolations. It is removed from the composed
  configuration.
* `checks`: the selected check collections, each under its own name. This key is filled in by
  `pointblank/checks` options and is removed from the composed configuration, where the steps of
  the collections are part of `steps`.

All other top-level keys are those of a plain configuration. The requirements of a plain
configuration (such as the presence of `tbl` and `steps`) apply to the composed result.

## The `defaults` List

```yaml
defaults:
  - override /<group>: <option>        # Select one option of a group
  - override /<group>:                 # Select several options of a group
      - <option>
      - <option>
  - _self_                             # The position of this file's own values
```

* an `<option>` is the path of a YAML file within the directory of its group, without the
  `.yaml` suffix (e.g., `acme/ids` for `pointblank/checks/acme/ids.yaml`)
* the values in the file take precedence over those of the selected options, and overrides take
  precedence over both; mappings are merged key by key
* `_self_` is usually the last entry. Since each `override` entry changes a selection of
  Pointblank's base configuration, the file's values take precedence wherever `_self_` is placed
* the steps of check collections are not merged: they're placed before the file's `steps`

## Config Groups

| Group                      | `# @package` header    | Options per config | Sets                                                                         |
| -------------------------- | ---------------------- | ------------------ | ---------------------------------------------------------------------------- |
| `pointblank/tbl`           | `_global_`             | one                | `tbl`, `tbl_name`, `df_library`                                              |
| `pointblank/thresholds`    | `thresholds`           | one                | `thresholds`                                                                 |
| `pointblank/actions`       | `_global_`             | one                | `actions`, `final_actions`                                                   |
| `pointblank/checks`        | `checks.<name>`        | any number         | steps, placed before those of the config                                     |
| `pointblank/missing_specs` | `missing_specs.<name>` | any number         | [missing\_specs](../../reference/pointblank.MetadataImport.missing_specs.md) |
| `pointblank/ablation`      | `ablation`             | one                | `ablation`                                                                   |

An option is a YAML file in a directory named after its group, with the header of the group as
its first line. No group has an option selected by default.

## Built-in Options

`pointblank/tbl` has an option for each dataset that [load\_dataset()](../../reference/load_dataset.md#pointblank.load_dataset) provides: `small_table`,
`game_revenue`, `nycflights`, `global_sales`, and `training_runs`, and the geospatial datasets
`depots`, `service_zones`, `toronto_roads`, `toronto_districts`, `weather_stations`,
`pacific_tracks`, `lisbon_parcels`, `eu_shipments`, `china_rail_stations`, `china_rail_lines`,
`australia_roads`, and `german_wind_turbines`. A dataset is loaded with the `df_library` of the
config. With `df_library: geopandas`, a geospatial one is a GeoDataFrame in its CRS; with the
others, it has its points as `lon` and `lat` columns or its geometries as a `geometry` column of
WKT (checked with `format: wkt`), with no CRS (see the
[Datasets](../getting-started/datasets.md#geospatial-datasets) page).

`pointblank/thresholds` has three options:

| Option     | [warning](../../reference/Validate.warning.md#pointblank.Validate.warning) | [error](../../reference/Validate.error.md#pointblank.Validate.error) | [critical](../../reference/Validate.critical.md#pointblank.Validate.critical) |
| ---------- | -------------------------------------------------------------------------- | -------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `strict`   | 0.01                                                                       | 0.05                                                                 | 0.10                                                                          |
| `standard` | 0.05                                                                       | 0.10                                                                 | 0.15                                                                          |
| `lenient`  | 0.10                                                                       | 0.25                                                                 | 0.35                                                                          |

An option in a project's own directories can't have the path of a built-in option.

## Check Collections

```yaml
# @package checks.<name>               # REQUIRED: a name no other selected collection has
steps:                                 # REQUIRED: List of validation steps
  - validation_method_name
  - validation_method_name:
      parameter: value
```

The steps of the selected collections are placed in the order the collections are selected,
followed by the `steps` of the configuration that selects them.

## Interpolation

* `${vars.<name>}`: the value of `<name>` under the top-level `vars` key
* `${<key>.<key>}`: the value at any other path in the configuration
* `${oc.env:<VARIABLE>}`: the value of an environment variable, as a string
* `${oc.env:<VARIABLE>,<default>}`: the same, or `<default>` if the variable isn't set
* `${oc.decode:<value>}`: `<value>` read as a YAML value, e.g.,
  `${oc.decode:${oc.env:WARN_AT,0.05}}` for a number from an environment variable
* `\${`: a literal `${` (in an unquoted or single-quoted YAML string)

Interpolations are resolved after the configuration is merged, so a value that's changed by an
override is the one used by every interpolation that refers to it.

## Python Objects (`_target_`)

A mapping with a `_target_` key is replaced by a Python object when the configuration is run.

```yaml
tbl:                                   # The result of `polars.read_parquet("data/orders.parquet")`
  _target_: polars.read_parquet
  source: data/orders.parquet

steps:
  - specially:
      expr:                            # The result of `acme_checks.checks.min_rows(n=100)`
        _target_: acme_checks.checks.min_rows
        n: 100
  - row_count_match:
      count: 5
      pre:                             # `functools.partial(polars.DataFrame.head, n=5)`
        _target_: polars.DataFrame.head
        _partial_: true
        n: 5
```

* `_target_`: the import path of a callable, which is called with the other keys as its
  arguments
* `_partial_: true`: the callable is not called; the object is a `functools.partial` of it with
  the other keys as arguments
* `_args_`: a list of positional arguments
* a `_target_` can be used wherever a `python:` block can

Targets are instantiated by [hydra\_interrogate()](../../reference/hydra_interrogate.md#pointblank.hydra_interrogate), [hydra\_validate()](../../reference/hydra_validate.md#pointblank.hydra_validate), [hydra\_ablation()](../../reference/hydra_ablation.md#pointblank.hydra_ablation), `pb run`,
[hydra\_steps()](../../reference/hydra_steps.md#pointblank.hydra_steps), and the composed forms of [Contract.from\_yaml()](../../reference/pointblank.Contract.from_yaml.md) and [Pipeline.from\_yaml()](../../reference/pointblank.Pipeline.from_yaml.md), but
only with `allow_python=True` (`pb run --allow-python`), since a target imports and calls Python
code.
Without it, a configuration with a target raises an error. [hydra\_compose()](../../reference/hydra_compose.md#pointblank.hydra_compose) and `pb compose`
leave targets as mappings.

With `allow_python=True`, a target can import and call any code that's installed. A composed
configuration run that way should therefore be trusted to the same degree as a Python script. If the application has set an execution whitelist (available with `lerna`), only the
targets it allows are instantiated.

## Overrides

Overrides are given to `overrides=` in Python and after the file name on the command line.
They take precedence over the configuration file.

| Override                                         | Effect                                                |
| ------------------------------------------------ | ----------------------------------------------------- |
| `pointblank/thresholds=strict`                   | select an option of a group                           |
| `pointblank/checks=[ids,acme/emails]`            | select several options of a group, in this order      |
| `~pointblank/thresholds`                         | select no option of a group that takes one option     |
| `pointblank/checks=[]`                           | select no options of a group that takes any number    |
| `thresholds.warning=0.2`                         | set a value that is in the composed configuration     |
| `+vars.id_column=a`                              | add a value that is not in the composed configuration |
| `~thresholds.warning`                            | remove a value                                        |
| `checks.ids.steps.0.col_vals_not_null.columns=b` | set a value in a step of a collection, by position    |

## Where Options Are Looked Up

An option is taken from the first of these that has it:

1.  the options built into Pointblank
2.  the config trees of installed packages (see
    [Sharing Checks in a Package](sharing-checks-in-a-package.md))
3.  the directory of the configuration file
4.  the directory given as `config_dir=` or `--config-dir`

## Differences from a Plain Configuration

* an unquoted date (e.g., `value: 2024-01-01`) is read as a string, not as a date
* `${` starts an interpolation
* the files of config group options must have the `.yaml` suffix (the configuration file itself
  can have `.yaml` or `.yml`)
* the configuration is given as a file path, not as a string of YAML
* `_target_` is only supported in a composed configuration. The output of `pb compose` for a
  configuration that has one can't be run as a plain configuration

## Functions and Commands

* [hydra\_compose()](../../reference/hydra_compose.md#pointblank.hydra_compose): returns the composed configuration as a dictionary
* [hydra\_interrogate()](../../reference/hydra_interrogate.md#pointblank.hydra_interrogate): composes a configuration and runs it
* [hydra\_validate()](../../reference/hydra_validate.md#pointblank.hydra_validate): composes a configuration and builds the validation without running it, so
  that steps can be added before [interrogate()](../../reference/Validate.interrogate.md#pointblank.Validate.interrogate) is called
* [hydra\_ablation()](../../reference/hydra_ablation.md#pointblank.hydra_ablation): composes a configuration and sets up the ablation of its `ablation:` block
* [hydra\_steps()](../../reference/hydra_steps.md#pointblank.hydra_steps): returns the steps of one check collection as a [Steps](../../reference/Steps.md#pointblank.Steps) object
* [Contract.from\_yaml()](../../reference/pointblank.Contract.from_yaml.md): composes a contract file that has a `defaults:` list. The file has
  the contract's fields at its top level, and can select options of `pointblank/checks` and
  `pointblank/thresholds`
* [Pipeline.from\_yaml()](../../reference/pointblank.Pipeline.from_yaml.md): composes a pipeline file that has a `defaults:` list. The `source`
  and `target` contracts can each have a `checks:` list of the names of selected collections,
  whose steps are placed before those of the contract. A selected `pointblank/thresholds` option
  sets the thresholds of the pipeline, unless the file has them under `pipeline:`
* `pb run`: composes a configuration file that has a `defaults:` list, or one made up only of
  overrides, and runs it
* `pb compose`: prints the composed configuration

Composition uses the `hydra-core` package when it's installed, and otherwise `lerna`, which has
the same API. Setting the `POINTBLANK_CONFIG_BACKEND` environment variable to `lerna` uses
`lerna` in either case. Config trees of installed packages are only found when `lerna` is
installed. `lerna` drops mapping keys that aren't strings (such as the numeric codes of a
[missing\_specs](../../reference/pointblank.MetadataImport.missing_specs.md) option) from the files of options, though not from the configuration file
itself, so with `lerna` an option that has them is refused with an error.

# Best Practices

## Organization

* use descriptive `tbl_name` and `label` values
* add `brief` descriptions for complex validations
* group related validations logically
* use consistent indentation and formatting

## Performance

* apply `pre` filters early to reduce data volume
* order validations from fast to slow
* use `columns_subset` for row-based validations when appropriate
* consider data source location (local vs. remote)
* choose `df_library` based on data size and operations:
  * `polars`: fastest for large datasets and analytical operations
  * `pandas`: best for complex transformations and data science workflows
  * `duckdb`: optimal for analytical queries on very large datasets
  * `geopandas`: for the geospatial datasets, to check them in their CRS

## Maintainability

* store YAML files in version control
* use template variables in actions and briefs
* document expected failures with comments
* test configurations with [validate\_yaml()](../../reference/validate_yaml.md#pointblank.validate_yaml) before deployment
* specify `df_library` explicitly when using library-specific validation expressions
* keep DataFrame library choice consistent within related validation workflows

## Error Handling

* set appropriate thresholds based on data patterns
* use actions for monitoring and alerting
* start with conservative thresholds and adjust
* consider using `highest_only: false` for comprehensive reporting
