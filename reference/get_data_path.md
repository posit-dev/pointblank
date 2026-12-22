# get\_data\_path()

Get the file path to a dataset included with the Pointblank package.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L2199-L2410)

```python
get_data_path(
    dataset="small_table",
    file_type="csv",
)
```

This function provides direct access to the file paths of datasets included with Pointblank.
These paths can be used in examples and documentation to demonstrate file-based data loading
without requiring the actual data files. The returned paths can be used with
`Validate(data=path)` to demonstrate CSV and Parquet file loading capabilities.

The first call for a dataset and file type writes the dataset to a temporary file and returns
its path. Later calls with the same arguments return the same path, unless the file has been
changed or deleted since, in which case a fresh copy is written. All of these files are deleted
when the Python session ends, so copy a file elsewhere if you need to keep it.

## Parameters

::: {.definition-list}

* `dataset: Literal[     "small_table",     "game_revenue",     "nycflights",     "global_sales",     "training_runs",     "depots",     "service_zones",     "toronto_roads",     "toronto_districts",     "weather_stations",     "pacific_tracks",     "lisbon_parcels",     "eu_shipments",     "china_rail_stations",     "china_rail_lines",     "australia_roads",     "german_wind_turbines", ] = "small_table"`
  - The name of the dataset to get the path for. Current options are `"small_table"`,
    `"game_revenue"`, `"nycflights"`, `"global_sales"`, `"training_runs"`, `"depots"`,
    `"service_zones"`, `"toronto_roads"`, `"toronto_districts"`, `"weather_stations"`,
    `"pacific_tracks"`, `"lisbon_parcels"`, `"eu_shipments"`, `"china_rail_stations"`,
    `"china_rail_lines"`, `"australia_roads"`, and `"german_wind_turbines"`.
* `file_type: Literal["csv", "parquet", "duckdb"] = "csv"`
  - The file format to get the path for. Options are `"csv"`, `"parquet"`, or `"duckdb"`.

:::

## Returns

::: {.definition-list}

* `str`
  - The path to a temporary file holding the requested dataset in the requested format. The
    file is deleted when the Python session ends.

:::

## Included Datasets

The available datasets are the same as those in [`load_dataset()`](load_dataset.md#pointblank.load_dataset):

* `"small_table"`: A small dataset with 13 rows and 8 columns. Ideal for testing and examples.
* `"game_revenue"`: A dataset with 2000 rows and 11 columns. Revenue data for a game company.
* `"nycflights"`: A dataset with 336,776 rows and 18 columns. Flight data from NYC airports.
* `"global_sales"`: A dataset with 50,000 rows and 20 columns. Global sales data across regions.
* `"training_runs"`: A dataset with 800 rows and 6 columns. Metrics of four training runs, one
  with faults.
* `"depots"`: A dataset with 40 rows and 5 columns. Delivery depots in Ontario and Québec, as
  points (`lon` and `lat`), some misplaced.
* `"service_zones"`: A dataset with 12 rows and 2 columns. The depots\' service zones, as
  polygons, some malformed.
* `"toronto_roads"`: A dataset with 9 rows and 3 columns. Roads of downtown Toronto, as lines,
  which don't all meet.
* `"toronto_districts"`: A dataset with 8 rows and 2 columns. Delivery districts of Toronto, as
  polygons, which don't tile the city.
* `"weather_stations"`: A dataset with 298 rows and 6 columns. Weather stations around the
  world, as points (`lon` and `lat`), some misplaced or with a bad country code.
* `"pacific_tracks"`: A dataset with 2,302 rows and 4 columns. GPS pings of three ships crossing
  the Pacific, as points (`lon` and `lat`), a few of them faulty.
* `"lisbon_parcels"`: A dataset with 85 rows and 3 columns. Land parcels in Lisbon, as polygons,
  some malformed and some not meeting their neighbours.
* `"eu_shipments"`: A dataset with 300 rows and 5 columns. Shipments to European towns, as
  points (`lon` and `lat`), some misaddressed.
* `"china_rail_stations"`: A dataset with 125 rows and 6 columns. China's high-speed rail
  stations, as points (`lon` and `lat`), some misplaced.
* `"china_rail_lines"`: A dataset with 126 rows and 4 columns. China's high-speed rail lines,
  as lines in CGCS2000, not all joined at their stations.
* `"australia_roads"`: A dataset with 433 rows and 4 columns. Rural roads in Victoria, as lines
  in GDA2020, which don't all meet.
* `"german_wind_turbines"`: A dataset with 503 rows and 5 columns. Wind turbines in Germany, as
  points in a `geometry` column in UTM zone 32N, some misplaced.

## File Types

Each dataset is available in multiple formats:

* `"csv"`: Comma-separated values file (`.csv`)
* `"parquet"`: Parquet file (`.parquet`)
* `"duckdb"`: DuckDB database file (`.ddb`)

The Parquet file of a dataset with geometries is a GeoParquet file: its geometries are WKB in a
`geometry` column (for a dataset of points, made from its `lon` and `lat` columns), with their
CRS, so that `Validate(data=path)` reads both. Writing it needs shapely and pyproj
(`pip install "pointblank[geo]"`), and PyArrow if Polars isn't installed.

## Examples

Get the path to a CSV file and use it with [Validate](Validate.md#pointblank.Validate):

```{.python .cell-code}
import pointblank as pb

# Get path to the small_table CSV file
csv_path = pb.get_data_path("small_table", "csv")

# Use the path directly with Validate
validation = (
    pb.Validate(data=csv_path)
    .col_exists(["a", "b", "c"])
    .col_vals_gt(columns="d", value=0)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The CSV file is read into a table during interrogation. The three
[col\_exists()](Validate.col_exists.md#pointblank.Validate.col_exists) steps and the [col\_vals\_gt()](Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt) step
all pass.

We can also get a Parquet file path for validation examples:

```{.python .cell-code}
# Get path to the game_revenue Parquet file
parquet_path = pb.get_data_path(dataset="game_revenue", file_type="parquet")

# Validate the Parquet file directly
validation = (
    pb.Validate(data=parquet_path, label="Game Revenue Data Validation")
    .col_vals_not_null(columns=["player_id", "session_id"])
    .col_vals_gt(columns="item_revenue", value=0)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

All 2,000 rows have player and session IDs and positive revenue values, so every step passes.

This is particularly useful for documentation examples where you want to demonstrate
file-based workflows without requiring users to have specific data files:

```{.python .cell-code}
# Example showing CSV file validation
sales_csv = pb.get_data_path(dataset="global_sales", file_type="csv")

validation = (
    pb.Validate(data=sales_csv, label="Sales Data Validation")
    .col_exists(["customer_id", "product_id", "revenue"])
    .col_vals_regex(columns="customer_id", pattern=r"[0-9a-f]{8}")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

All three columns exist, and every customer ID that's present is an eight-character
hexadecimal string. The 334 failing test units in the last step are rows where `customer_id`
is missing; setting `na_pass=True` would count those rows as passing.

## See Also

::: {.definition-list}

* [load\_dataset()](load_dataset.md#pointblank.load_dataset)
  - Load a dataset directly as a table object.

:::
