# pb scan

Generate a data scan profile report.

```bash
pb scan [OPTIONS] [DATA_SOURCE]
```

Produces a comprehensive data profile including:

* Column types and distributions
* Missing value patterns
* Basic statistics
* Data quality indicators

DATA\_SOURCE can be:

* CSV file path (e.g., data.csv)
* Parquet file path or pattern (e.g., data.parquet, data/\*.parquet)
* GitHub URL to CSV/Parquet (e.g., https://github.com/user/repo/blob/main/data.csv)
* Database connection string (e.g., duckdb:///path/to/db.ddb::table\_name)
* Dataset name from pointblank (small\_table, game\_revenue, nycflights, global\_sales,
* training\_runs, depots, service\_zones, toronto\_roads, toronto\_districts,
* weather\_stations, pacific\_tracks, lisbon\_parcels, eu\_shipments,
* china\_rail\_stations, china\_rail\_lines, australia\_roads, german\_wind\_turbines)
* Piped data from pb pl command

```
Usage: pb scan [OPTIONS] [DATA_SOURCE]

  Generate a data scan profile report.

  Produces a comprehensive data profile including:

  - Column types and distributions
  - Missing value patterns
  - Basic statistics
  - Data quality indicators

  DATA_SOURCE can be:

  - CSV file path (e.g., data.csv)
  - Parquet file path or pattern (e.g., data.parquet, data/*.parquet)
  - GitHub URL to CSV/Parquet (e.g., https://github.com/user/repo/blob/main/data.csv)
  - Database connection string (e.g., duckdb:///path/to/db.ddb::table_name)
  - Dataset name from pointblank (small_table, game_revenue, nycflights, global_sales,
    training_runs, depots, service_zones, toronto_roads, toronto_districts,
    weather_stations, pacific_tracks, lisbon_parcels, eu_shipments,
    china_rail_stations, china_rail_lines, australia_roads, german_wind_turbines)
  - Piped data from pb pl command

Options:
  --output-html PATH  Save HTML scan report to file
  -c, --columns TEXT  Comma-separated list of columns to scan
  --help              Show this message and exit.
```

## Arguments

::: {.definition-list}

* `DATA_SOURCE`
  - Optional.

:::

## Options

::: {.definition-list}

* `--output-html: PATH`
  - Save HTML scan report to file
* `-c, --columns: TEXT`
  - Comma-separated list of columns to scan

:::
