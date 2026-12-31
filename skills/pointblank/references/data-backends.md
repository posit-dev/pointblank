# Data backends reference

Pointblank validates tables from multiple backends through a
unified API. The validation methods work identically regardless
of the backend.

## Supported backends

| Backend       | Input type              | Install extra             |
|---------------|-------------------------|---------------------------|
| Polars        | `pl.DataFrame`, `pl.LazyFrame` | `pointblank[pl]`   |
| Pandas        | `pd.DataFrame`          | `pointblank[pd]`          |
| PySpark       | `pyspark.sql.DataFrame` | `pointblank[pyspark]`     |
| DuckDB        | `ibis.Table`            | `pointblank[duckdb]`      |
| PostgreSQL    | `ibis.Table`            | `pointblank[postgres]`    |
| MySQL         | `ibis.Table`            | `pointblank[mysql]`       |
| SQLite        | `ibis.Table`            | `pointblank[sqlite]`      |
| SQL Server    | `ibis.Table`            | `pointblank[mssql]`       |
| Snowflake     | `ibis.Table`            | `pointblank[snowflake]`   |
| BigQuery      | `ibis.Table`            | `pointblank[bigquery]`    |
| Databricks    | `ibis.Table`            | `pointblank[databricks]`  |
| CSV files     | File path string        | (none)                    |
| Parquet files | File path string        | (none)                    |

A PySpark DataFrame is passed to `Validate(data=...)` as it is; the
checks run on Spark. The text and scoring checks (`col_vals_scored`,
`rows_near_distinct`, `col_vals_chat_format`, `rows_not_contaminated`)
collect the distinct values of their columns to Python for a database
or PySpark table and join the results back, so a sampling `pre=` keeps
large tables cheap.

The `col_vals_geo_*()` checks run in the database for a spatial column
of DuckDB, PostGIS, or BigQuery. A BigQuery `GEOGRAPHY` is always valid
and has geodesic edges, so `col_vals_geo_valid()` checks only for empty
geographies and those at (0, 0), `col_vals_geo_in_region()` can't check
a region of about half the Earth or more, geodesic measures are on a
sphere, and the checks across rows read the geographies as WKB and check
them with shapely. The BigQuery checks are tested by compiling their SQL
only, and haven't been run against BigQuery itself.

For a PySpark WKB (`binary`) or WKT (`string`) column, the geo checks
run on the executors in pandas UDFs, so the executors need shapely
(2.1.1 or later) and pointblank installed. The checks across rows pair
the nearby geometries by a grid join in Spark, but
`col_vals_geo_coverage()`, which needs all the polygons at once,
collects its distinct polygons to the driver. A Spark Connect session
collects the distinct geometries.

## Connecting to databases

Use `pb.connect_to_table()` with a connection string. Append
`::table_name` to specify the table:

```python
import pointblank as pb

# DuckDB
tbl = pb.connect_to_table("duckdb:///path/to/warehouse.ddb::sales")

# PostgreSQL
tbl = pb.connect_to_table("postgresql://user:pass@host:5432/db::orders")

# MySQL
tbl = pb.connect_to_table("mysql://user:pass@host:3306/db::customers")

# SQLite
tbl = pb.connect_to_table("sqlite:///path/to/local.db::events")

# Snowflake
tbl = pb.connect_to_table("snowflake://user:pass@account/db/schema::table")
```

## Using file paths directly

Pass CSV or Parquet paths as the `data` argument:

```python
validation = (
    pb.Validate(data="data/orders.csv")
    .col_vals_gt(columns="amount", value=0)
    .interrogate()
)

# Parquet files
validation = (
    pb.Validate(data="s3://bucket/data.parquet")
    .col_vals_not_null(columns="id")
    .interrogate()
)
```

## Built-in datasets

Pointblank includes example datasets for testing:

```python
df = pb.load_dataset("small_table")               # default: Polars
df = pb.load_dataset("game_revenue", tbl_type="pandas")
df = pb.load_dataset("nycflights", tbl_type="duckdb")
df = pb.load_dataset("global_sales", tbl_type="polars")
```

Available datasets: `small_table`, `game_revenue`, `nycflights`,
`global_sales`, `training_runs`.

Geospatial datasets, with planted faults for the `col_vals_geo_*()` methods:

| Dataset | Geometries | CRS |
|---------|------------|-----|
| `depots` | points (`lon`, `lat`) | EPSG:4326 |
| `service_zones` | polygons | EPSG:4326 |
| `toronto_roads` | lines (with a `layer`) | EPSG:32617 |
| `toronto_districts` | polygons | EPSG:32617 |
| `weather_stations` | points (`lon`, `lat`) | EPSG:4326 |
| `pacific_tracks` | points (`lon`, `lat`), with `vessel` and `time` | EPSG:4326 |
| `lisbon_parcels` | polygons | EPSG:3763 |
| `eu_shipments` | points (`lon`, `lat`) | EPSG:4326 |
| `china_rail_stations` | points (`lon`, `lat`) | EPSG:4326 |
| `china_rail_lines` | lines | EPSG:4490 |
| `australia_roads` | lines (with a `layer`) | EPSG:7855 |
| `german_wind_turbines` | points | EPSG:25832 |

Available types: `"polars"` (default), `"pandas"`, `"duckdb"`, and, for a
geospatial dataset, `"geopandas"`.

A point dataset has `lon` and `lat` columns (use `pb.geo.point(lon="lon",
lat="lat")`); the others have a `geometry` column of WKT (use `format="wkt"`
in Polars or pandas; it's a `GEOMETRY` column in DuckDB). Only
`tbl_type="geopandas"` keeps the CRS, which `crs_area=True` and
`col_geo_crs_match()` need (without one, the area of use isn't checked):

```python
zones = pb.load_dataset("service_zones", tbl_type="geopandas")
roads = pb.load_dataset("toronto_roads")  # Polars, WKT
pb.Validate(roads).col_vals_geo_not_dangling(columns="geometry", tolerance=1, format="wkt")
```

## Listing database tables

```python
pb.print_database_tables("duckdb:///path/to/warehouse.ddb")  # returns a list of table names
```

## Utility functions

```python
pb.get_row_count(df)      # row count for any backend
pb.get_column_count(df)   # column count for any backend
pb.preview(df)            # quick visual preview as GT table
```
