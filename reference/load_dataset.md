# load\_dataset()

Load a dataset hosted in the library as specified table type.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L790-L1179)

```python
load_dataset(
    dataset="small_table",
    tbl_type="polars",
)
```

The Pointblank library includes several datasets that can be loaded using the [load\_dataset()](load_dataset.md#pointblank.load_dataset)
function. The datasets can be loaded as a Polars DataFrame, a Pandas DataFrame, or as a DuckDB
table (which uses the Ibis library backend), and the geospatial ones as a GeoPandas
GeoDataFrame as well. These datasets are used throughout the documentation's examples to
demonstrate the functionality of the library. They're also useful for experimenting with the
library and trying out different validation scenarios.

## Parameters

::: {.definition-list}

* `dataset: Literal[     "small_table",     "game_revenue",     "nycflights",     "global_sales",     "training_runs",     "depots",     "service_zones",     "toronto_roads",     "toronto_districts",     "weather_stations",     "pacific_tracks",     "lisbon_parcels",     "eu_shipments",     "china_rail_stations",     "china_rail_lines",     "australia_roads",     "german_wind_turbines", ] = "small_table"`
  - The name of the dataset to load. Current options are `"small_table"`, `"game_revenue"`,
    `"nycflights"`, `"global_sales"`, `"training_runs"`, `"depots"`, `"service_zones"`,
    `"toronto_roads"`, `"toronto_districts"`, `"weather_stations"`, `"pacific_tracks"`,
    `"lisbon_parcels"`, `"eu_shipments"`, `"china_rail_stations"`, `"china_rail_lines"`,
    `"australia_roads"`, and `"german_wind_turbines"`.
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

Twelve datasets have geometries, so that they can be loaded with `tbl_type="geopandas"` and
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
* `"weather_stations"`: A dataset with 298 rows and 6 columns. Weather stations on every
  continent and on islands, each one at its town (`lat` and `lon`, in WGS 84), with its country
  (an ISO 3166-1 alpha-2 code) and its elevation. One has its latitude and longitude swapped, one
  lost the minus sign of its latitude, one is at (0, 0), one has a latitude past the pole, one is
  at sea, two share their coordinates, and one's were rounded to a decimal. One has no country
  code, one has `UK` (which isn't an ISO code), and the one in Atlanta has `GE` (the code of the
  country of Georgia, not the US state). Rapa Nui is far from any other station, as it really is.
* `"pacific_tracks"`: A dataset with 2,302 rows and 4 columns. The GPS pings of three ships
  crossing the Pacific (`lat` and `lon`, in WGS 84), every 20 minutes, with the `time` of each
  (in UTC). Each ship crosses the antimeridian. One ping is 0.5° off its track, one was
  time-stamped 50 minutes late, one has its longitude in \[0, 360) rather than \[-180, 180), and
  two pings of a ship have the same time and are 2 km apart.
* `"lisbon_parcels"`: A dataset with 85 rows and 3 columns. The land parcels of six blocks of
  Lisbon, drawn as polygons (WKT, in the Portuguese TM06), with the parish of each one. Their
  vertices don't match from strip to strip, as they were digitized apart. One stops 30 cm short of
  its neighbours, one runs 1.5 m into them, one is a sliver 40 cm wide, one has a spike into the
  street, one crosses itself, one has a hole outside its shell, and one is in degrees.
* `"eu_shipments"`: A dataset with 300 rows and 5 columns. Shipments to towns across the EU, the
  UK and Norway, each one at the centre of its town (`lat` and `lon`, in WGS 84), with the
  country of its address. Four were geocoded to a town of the same name in another country, one
  lost the minus sign of its longitude, three have the EU's code for Greece (`EL`) rather than
  ISO's (`GR`), and one has no country code.
* `"china_rail_stations"`: A dataset with 125 rows and 6 columns. Stations of China's high-speed
  rail network, each one at its place (`lat` and `lon`, in WGS 84), with its city, its province,
  and the year that a high-speed line first reached it (both are approximate). One has its
  latitude and longitude swapped, one has the sign of its longitude changed, one is at the centre
  of its city (to two decimals) rather than at the station, one was geocoded to a county of the
  same name in South Korea, and one is there twice, under two names.
* `"china_rail_lines"`: A dataset with 126 rows and 4 columns. The sections of 13 high-speed
  lines between those stations, drawn as lines (WKT, in CGCS2000), with the design speed of each.
  They meet at their stations. One ends 466 m short of the lines at its station, two cross with
  no vertex where both pass a station, one runs through a station where another line starts, one
  was loaded twice, and one is in WGS 84, which is about 0.8 m from CGCS2000 there, so it misses
  the next section.
* `"australia_roads"`: A dataset with 433 rows and 4 columns. Rural roads between Castlemaine
  and Bendigo, in Victoria, drawn as lines (WKT, in GDA2020 / MGA zone 55), each from one
  junction to the next, with the class and the level of each. Two stop 4 m short of a junction,
  two run 3 m past one, two crossroads and a bridge cross with no vertex, one road was digitized
  twice, one has no length, one road's coordinates have Z values, and four sections of a road
  are in GDA94, 1.57 m from where they should be.
* `"german_wind_turbines"`: A dataset with 503 rows and 5 columns. Wind turbines in Germany
  and in its part of the North Sea, drawn as points in farms at real places (WKT, in ETRS89 /
  UTM zone 32N), with the state, the hub height, and the date of commissioning of each. One was
  registered twice, one has a second record 2 m away, three have coordinates in Gauss--Krüger
  zone 3, one has its easting and northing swapped, and one is far past the exclusive economic
  zone.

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

The twelve geospatial datasets load in the same way. A dataset of places, such as `"depots"`,
has its points as `lon` and `lat` columns:

```{.python .cell-code}
depots = pb.load_dataset(dataset="depots")

pb.preview(depots)
```

*\[Rich HTML output --- view on the documentation site\]*

The others have a `geometry` column, which is WKT text in a Polars or pandas table. With
`tbl_type="geopandas"`, the dataset is a GeoPandas GeoDataFrame whose geometry column has the
dataset's CRS (WGS 84, for the `"service_zones"` dataset):

```{.python .cell-code}
service_zones = pb.load_dataset(dataset="service_zones", tbl_type="geopandas")

pb.preview(service_zones)
```

*\[Rich HTML output --- view on the documentation site\]*

The other ten have roads and districts of Toronto, weather stations around the world, the
tracks of three ships across the Pacific, land parcels in Lisbon, shipments across Europe,
stations and lines of China's high-speed rail network, rural roads in Victoria, and wind
turbines in Germany:

The faults of each dataset are listed in the Included Datasets section above, and each one is
found by the `col_vals_geo_*()` steps that suit it. The Datasets page of the User Guide shows
what a validation finds in each of them, and the steps that find it.
