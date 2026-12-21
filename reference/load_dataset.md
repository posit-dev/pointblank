# load\_dataset()

Load a dataset hosted in the library as specified table type.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L790-L1070)

```python
load_dataset(
    dataset="small_table",
    tbl_type="polars",
)
```

The Pointblank library includes several datasets that can be loaded using the [load\_dataset()](load_dataset.md#pointblank.load_dataset)
function. The datasets can be loaded as a Polars DataFrame, a Pandas DataFrame, or as a DuckDB
table (which uses the Ibis library backend). These datasets are used throughout the
documentation's examples to demonstrate the functionality of the library. They're also useful
for experimenting with the library and trying out different validation scenarios.

## Parameters

::: {.definition-list}

* `dataset: Literal[     "small_table",     "game_revenue",     "nycflights",     "global_sales",     "training_runs",     "depots",     "service_zones",     "toronto_roads",     "toronto_districts", ] = "small_table"`
  - The name of the dataset to load. Current options are `"small_table"`, `"game_revenue"`,
    `"nycflights"`, `"global_sales"`, `"training_runs"`, `"depots"`, `"service_zones"`,
    `"toronto_roads"`, and `"toronto_districts"`.
* `tbl_type: Literal["polars", "pandas", "duckdb", "geopandas"] = "polars"`
  - The type of table to generate from the dataset. The named options are `"polars"`,
    `"pandas"`, `"duckdb"`, and `"geopandas"` (for a dataset with geometries).

:::

## Returns

::: {.definition-list}

* `Any`
  - The dataset for the [Validate](Validate.md#pointblank.Validate) object. This could be a Polars DataFrame, a Pandas DataFrame,
    a DuckDB table as an Ibis table, or a GeoPandas GeoDataFrame.

:::

## Included Datasets

These are the included datasets that can be loaded using the [load\_dataset()](load_dataset.md#pointblank.load_dataset) function:

* `"small_table"`: A small dataset with 13 rows and 8 columns. This dataset is useful for
  testing and demonstration purposes.
* `"game_revenue"`: A dataset with 2000 rows and 11 columns. Provides revenue data for a game
  development company. For the particular game, there are records of player sessions, the items
  they purchased, ads viewed, and the revenue generated.
* `"nycflights"`: A dataset with 336,776 rows and 18 columns. This dataset provides information
  about flights departing from New York City airports (JFK, LGA, or EWR) in 2013.
* `"global_sales"`: A dataset with 50,000 rows and 20 columns. Provides information about
  global sales of products across different regions and countries.
* `"training_runs"`: A dataset with 800 rows and 6 columns. Provides the metrics of four runs
  of a training job (`run_1` to `run_4`), logged every 10 steps for 2,000 steps: the loss, the
  gradient norm, the throughput in tokens per second, and the memory in use in GB. The first
  three runs are alike, and `run_4` went wrong in a few ways: its gradient norm spikes at step
  1200, its loss is NaN at step 1210 and drifts up from step 1500 on, and it's about 8% slower.

Four datasets have geometries, so that they can be loaded with `tbl_type="geopandas"` and
checked with the `col_vals_geo_*()` methods. The places in them are real, but their faults were
planted, so each one fails a particular check:

* `"depots"`: A dataset with 40 rows and 5 columns. The delivery depots of a company in Ontario
  and Québec, each one at the centre of its city (`lat` and `lon`, in WGS 84), with the zone that
  it serves. A few were misplaced: two have their latitude and longitude swapped, one lost the
  minus sign of its longitude, one is at (0, 0), one has a latitude past the pole, and one was put
  in a town of the same name in Vermont.
* `"service_zones"`: A dataset with 12 rows and 2 columns. The zones of the depots, drawn as
  polygons (WKT, in WGS 84). One crosses itself, one is empty, one is a collection with a stray
  line, and one is only a triangle.
* `"toronto_roads"`: A dataset with 9 rows and 3 columns. Roads of downtown Toronto, drawn as
  lines (WKT, in UTM zone 17N), with the level of each one. One stops 30 cm short of the road it
  should join, one runs 20 cm past it, and some cross or meet with no vertex where they do.
* `"toronto_districts"`: A dataset with 8 rows and 2 columns. The delivery districts of
  Toronto, drawn as polygons (WKT, in UTM zone 17N), which should tile the city. Two overlap,
  two others overlap in a sliver, one was loaded twice, and one leaves a gap of 30 cm.

## Supported Dataframe Types

The `tbl_type=` parameter can be set to one of the following:

* `"polars"`: A Polars DataFrame.
* `"pandas"`: A Pandas DataFrame.
* `"duckdb"`: An Ibis table for a DuckDB database.
* `"geopandas"`: A GeoPandas GeoDataFrame, for a dataset with geometries. Its geometry column
  has the dataset's CRS. A dataset of points has its `lon` and `lat` columns as they are, and a
  `geometry` column of the points made from them.

With the other table types, a dataset's geometries are its `lon` and `lat` columns or a column
of WKT text (checked with `format="wkt"` in the geospatial steps), which is a `GEOMETRY` column
in a DuckDB table. None of these has the CRS, which only a GeoDataFrame (and the GeoParquet
file of [`get_data_path()`](get_data_path.md#pointblank.get_data_path)) keeps.

## Examples

Load the `"small_table"` dataset as a Polars DataFrame by calling [load\_dataset()](load_dataset.md#pointblank.load_dataset) with
`dataset="small_table"` and `tbl_type="polars"`:

```{.python .cell-code}
import pointblank as pb

small_table = pb.load_dataset(dataset="small_table", tbl_type="polars")

pb.preview(small_table)
```

*\[Rich HTML output --- view on the documentation site\]*

Note that the `"small_table"` dataset is a Polars DataFrame and using the
[`preview()`](preview.md#pointblank.preview) function will display the table in an HTML viewing
environment.

The `"game_revenue"` dataset can be loaded as a Pandas DataFrame by specifying the dataset name
and setting `tbl_type="pandas"`:

```{.python .cell-code}
game_revenue = pb.load_dataset(dataset="game_revenue", tbl_type="pandas")

pb.preview(game_revenue)
```

*\[Rich HTML output --- view on the documentation site\]*

The `"game_revenue"` dataset is a more real-world dataset with a mix of data types, and it's
significantly larger than the `small_table` dataset at 2000 rows and 11 columns.

The `"nycflights"` dataset can be loaded as a DuckDB table by specifying the dataset name and
setting `tbl_type="duckdb"`:

```{.python .cell-code}
nycflights = pb.load_dataset(dataset="nycflights", tbl_type="duckdb")

pb.preview(nycflights)
```

*\[Rich HTML output --- view on the documentation site\]*

The `"nycflights"` dataset is a large dataset with 336,776 rows and 18 columns. This dataset is
truly a real-world dataset and provides information about flights originating from New York City
airports in 2013.

The `"global_sales"` dataset can be loaded as a Polars table by specifying the dataset name.
Since `tbl_type=` is set to `"polars"` by default, we don't need to specify it:

```{.python .cell-code}
global_sales = pb.load_dataset(dataset="global_sales")

pb.preview(global_sales)
```

*\[Rich HTML output --- view on the documentation site\]*

The `"global_sales"` dataset is a large dataset with 50,000 rows and 20 columns. Each record
describes the sales of a particular product to a customer located in one of three global
regions: North America, Europe, or Asia.

Finally, the `"training_runs"` dataset has the metrics of four runs of a training job, in one
table with a row for each run and logging step:

```{.python .cell-code}
training_runs = pb.load_dataset(dataset="training_runs")

pb.preview(training_runs)
```

*\[Rich HTML output --- view on the documentation site\]*

The first three runs are alike and can serve as reference runs for the fourth, which has a few
faults to find. The examples of
[`col_vals_within_runs()`](Validate.col_vals_within_runs.md#pointblank.Validate.col_vals_within_runs) and
[`col_vals_not_outlier()`](Validate.col_vals_not_outlier.md#pointblank.Validate.col_vals_not_outlier) use it.
