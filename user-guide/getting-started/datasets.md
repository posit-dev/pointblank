# Datasets

Pointblank comes with a few datasets, so that there's always a table at hand to try a validation
on. The examples in this guide and in the reference use them. Each one loads with [load\_dataset()](../../reference/load_dataset.md#pointblank.load_dataset)
as a Polars DataFrame, a pandas DataFrame, or a DuckDB table, and each has something in it for a
validation to find: missing values, duplicate rows, outliers, or a run that went wrong. Twelve more
have places in them, as points, lines, or polygons, for the checks of geospatial data (see
[Geospatial Datasets](#geospatial-datasets)).

[![small\_table](../../assets/dataset-figures/small-table.emblem.svg){.img-fluid width="132"}](#small_table)
[![game\_revenue](../../assets/dataset-figures/game-revenue.emblem.svg){.img-fluid width="132"}](#game_revenue)
[![nycflights](../../assets/dataset-figures/nycflights.emblem.svg){.img-fluid width="132"}](#nycflights)
[![global\_sales](../../assets/dataset-figures/global-sales.emblem.svg){.img-fluid width="132"}](#global_sales)
[![training\_runs](../../assets/dataset-figures/training-runs.emblem.svg){.img-fluid width="132"}](#training_runs)

Each dataset below has two figures: the data, and what a validation finds in it (the orange marks).
Click either one to see it larger, and to go through all of them.

```python
import pointblank as pb

pb.load_dataset(dataset="small_table")                     # Polars, the default
pb.load_dataset(dataset="small_table", tbl_type="pandas")  # pandas
pb.load_dataset(dataset="small_table", tbl_type="duckdb")  # DuckDB, through Ibis
```

# `small_table`

A table of 13 rows and 8 columns, small enough to see all at once: a date-time and a date, integer
columns `a` and `c`, a string ID `b`, a float `d`, a boolean `e`, and a category `f` (`low`, `mid`
or `high`). It's the table of the [Quickstart](quickstart.md) and of many of the reference's
examples.

```{.python .cell-code}
small_table = pb.load_dataset(dataset="small_table")

pb.preview(small_table, n_head=13, n_tail=0)
```

*\[Rich HTML output --- view on the documentation site\]*

Two values of `c` are missing, rows 9 and 10 are the same, and one value of `d` is far larger than
the others. These three steps find them:

```{.python .cell-code}
(
    pb.Validate(data=small_table, tbl_name="small_table")
    .col_vals_not_null(columns="c")
    .rows_distinct()
    .col_vals_not_outlier(columns="d")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

# `game_revenue`

2,000 purchases by 76 players of a mobile game, over 21 days of January 2015. Each row is one
purchase: an in-app purchase (`item_type` of `iap`) or the revenue from an ad that the player viewed
(`ad`). The columns have the player and the session (`player_id`, `session_id`, `session_start`,
`session_duration`), the purchase (`time`, `item_type`, `item_name`, `item_revenue`), and the
player's first day, how they found the game, and their country (`start_day`, `acquisition`,
`country`).

```{.python .cell-code}
game_revenue = pb.load_dataset(dataset="game_revenue")

pb.preview(game_revenue)
```

*\[Rich HTML output --- view on the documentation site\]*

An in-app purchase is worth \$10.49 at the median, and an ad 18 cents. A check that every purchase
is worth more than 10 cents fails 560 of them, and all of them are ads:

```{.python .cell-code}
(
    pb.Validate(data=game_revenue, tbl_name="game_revenue")
    .col_vals_gt(columns="item_revenue", value=0.10)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

# `nycflights`

All 336,776 flights out of New York City's three airports (EWR, JFK and LGA) in 2013, with 18
columns: the date (`year`, `month`, `day`), the scheduled and actual times of departure and arrival
and the delays (in minutes), the carrier, flight and tail number, the origin and destination, the
time in the air, the distance, and the scheduled hour and minute of departure. It's real data, and
it's the largest of the datasets.

```{.python .cell-code}
nycflights = pb.load_dataset(dataset="nycflights")

pb.preview(nycflights)
```

*\[Rich HTML output --- view on the documentation site\]*

A flight that was cancelled has no departure time, nor an arrival time, a delay, or a time in the
air. There are 8,255 of them, on 358 of the year's 365 days, and the most (472) on February 8,
the day of a blizzard:

```{.python .cell-code}
(
    pb.Validate(data=nycflights, tbl_name="nycflights")
    .col_vals_not_null(columns="dep_time")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The [Missing Values Reporting](../data-inspection/missing-vals-tbl.md) page shows where in
the table the missing values are.

# `global_sales`

50,000 orders from 2021 to 2023, in seven countries of three regions (North America, Europe, and
Asia Pacific). There are 20 columns: the product and its category, the customer and their segment,
where and when the order was placed (`region`, `country`, `city`, `timestamp`, and the `quarter`,
`month`, and `year`), the price, quantity, revenue, tax and total, and the order's status, the
customer's email, the payment method, and the sales channel.

```{.python .cell-code}
global_sales = pb.load_dataset(dataset="global_sales")

pb.preview(global_sales)
```

*\[Rich HTML output --- view on the documentation site\]*

Some orders have no product, customer, city or time (and with no time, no quarter, month or year
either). The missing values are scattered all through the table:

```{.python .cell-code}
(
    pb.Validate(data=global_sales, tbl_name="global_sales")
    .col_vals_not_null(columns=["product_id", "customer_id", "city", "timestamp"])
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

# `training_runs`

The metrics of four runs of a training job (`run_1` to `run_4`), logged every 10 steps for 2,000
steps: the `loss`, the gradient norm (`grad_norm`), the throughput (`tokens_per_sec`), and the
memory in use (`mem_gb`). The first three runs are alike, and `run_4` went wrong.

```{.python .cell-code}
training_runs = pb.load_dataset(dataset="training_runs")

pb.preview(training_runs)
```

*\[Rich HTML output --- view on the documentation site\]*

The gradient norm of `run_4` spikes at step 1200, its loss is NaN at step 1210, and from step 1590
on its loss is outside the range of the other three runs. It's slower, too. With the first three as
reference runs, these steps find the spike and the loss:

```{.python .cell-code}
import polars as pl

reference = [training_runs.filter(pl.col("run") == run) for run in ["run_1", "run_2", "run_3"]]
run_4 = training_runs.filter(pl.col("run") == "run_4")

(
    pb.Validate(data=run_4, tbl_name="run_4")
    .col_vals_within_runs(columns="loss", runs=reference, keys="step")
    .col_vals_not_outlier(columns="grad_norm", window=20, k=10)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The [Checking Training Runs](../table-comparison/checking-training-runs.md) page goes through
these runs in full, with a check of the throughput as well.

# Geospatial Datasets

These twelve datasets have points, lines, or polygons, for the `col_vals_geo_*()` methods and the
measures of `pb.geo`. The places in them are real, but their faults were planted, so each one fails
a particular check. The [Validating Geospatial Data](../advanced-validation/geospatial-data.md)
page goes through those checks, with each of these datasets.

[![depots](../../assets/dataset-figures/depots.emblem.svg){.img-fluid width="132"}](#depots)
[![service\_zones](../../assets/dataset-figures/service-zones.emblem.svg){.img-fluid width="132"}](#service_zones)
[![toronto\_roads](../../assets/dataset-figures/toronto-roads.emblem.svg){.img-fluid width="132"}](#toronto_roads)
[![toronto\_districts](../../assets/dataset-figures/toronto-districts.emblem.svg){.img-fluid width="132"}](#toronto_districts)
[![weather\_stations](../../assets/dataset-figures/weather-stations.emblem.svg){.img-fluid width="132"}](#weather_stations)
[![pacific\_tracks](../../assets/dataset-figures/pacific-tracks.emblem.svg){.img-fluid width="132"}](#pacific_tracks)
[![lisbon\_parcels](../../assets/dataset-figures/lisbon-parcels.emblem.svg){.img-fluid width="132"}](#lisbon_parcels)
[![eu\_shipments](../../assets/dataset-figures/eu-shipments.emblem.svg){.img-fluid width="132"}](#eu_shipments)
[![china\_rail\_stations](../../assets/dataset-figures/china-rail-stations.emblem.svg){.img-fluid width="132"}](#china_rail_stations)
[![china\_rail\_lines](../../assets/dataset-figures/china-rail-lines.emblem.svg){.img-fluid width="132"}](#china_rail_lines)
[![australia\_roads](../../assets/dataset-figures/australia-roads.emblem.svg){.img-fluid width="132"}](#australia_roads)
[![german\_wind\_turbines](../../assets/dataset-figures/german-wind-turbines.emblem.svg){.img-fluid width="132"}](#german_wind_turbines)

A dataset of places has its points as `lon` and `lat` columns (in WGS 84), which
[`geo.point()`](../../reference/geo.point.md#pointblank.geo.point) makes into points. The others have a `geometry` column of
WKT, which is checked with `format="wkt"` in a Polars or pandas table, and is a `GEOMETRY` column
in a DuckDB table. With `tbl_type="geopandas"`, a dataset is a GeoPandas GeoDataFrame whose
geometry column has the dataset's CRS, which the other table types don't keep:

```python
pb.load_dataset(dataset="service_zones")                        # Polars, with WKT
pb.load_dataset(dataset="service_zones", tbl_type="geopandas")  # GeoPandas, with the CRS
pb.load_dataset(dataset="service_zones", tbl_type="duckdb")     # DuckDB, with a GEOMETRY column
```

A GeoDataFrame needs GeoPandas, and the checks of geometries need shapely, which comes with pyproj
in the `geo` extra (`pip install "pointblank[geo]"`).

## `depots`

The 40 delivery depots of a company in Ontario and Québec, each one at the centre of its city: the
`depot`, its `city`, the `zone` that it serves, and its `lat` and `lon`.

```{.python .cell-code}
depots = pb.load_dataset(dataset="depots")

pb.preview(depots)
```

*\[Rich HTML output --- view on the documentation site\]*

Six depots aren't in Canada: Kingston and Sherbrooke have their latitude and longitude swapped,
London lost the minus sign of its longitude, Rouyn-Noranda is at (0, 0), North Bay has a latitude
past the pole, and Burlington was put in Burlington, Vermont, rather than Burlington, Ontario.
Checked against the zone of its own row, Gatineau fails too, since it was given the Montréal zone,
and so do the four depots in zones of `service_zones` that aren't valid polygons:

```{.python .cell-code}
point = pb.geo.point(lon="lon", lat="lat")
service_zones = pb.load_dataset(dataset="service_zones", tbl_type="geopandas")

(
    pb.Validate(data=depots, tbl_name="depots")
    .col_vals_geo_in_region(columns=point, region="CA")
    .col_vals_geo_in_region(
        columns=point, region=pb.col("zone"), ref_table=service_zones, ref_column="zone"
    )
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The [Checking Coordinates](../advanced-validation/geospatial-data.md#checking-coordinates) and
[A Region in Each Row](../advanced-validation/geospatial-data.md#a-region-in-each-row) sections
check the depots in more ways.

## `service_zones`

The 12 service zones of the depots, as polygons in WGS 84 (EPSG:4326): the `zone`, and its
`geometry`. Most of them are drawn around a city.

```{.python .cell-code}
pb.preview(service_zones)
```

*\[Rich HTML output --- view on the documentation site\]*

The Kingston zone crosses itself (it's a bow tie), the Mauricie zone is empty, the Estrie zone is a
`GeometryCollection` of a polygon and a stray line, and the Saguenay zone is only a triangle:

```{.python .cell-code}
(
    pb.Validate(data=service_zones, tbl_name="service_zones")
    .col_vals_geo_valid(columns="geometry")
    .col_vals_geo_type(columns="geometry", types=["Polygon", "MultiPolygon"])
    .col_vals_ge(columns=pb.geo.n_points("geometry"), value=5)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The [Checking Geometries](../advanced-validation/geospatial-data.md#checking-geometries) section
goes through these steps.

## `toronto_roads`

Nine roads of downtown Toronto, as lines in UTM zone 17N (EPSG:32617), whose coordinates are in
metres: the `road`, its `layer` (1 for Gardiner Expy, which is on a bridge, and 0 for the others),
and its `geometry`.

```{.python .cell-code}
toronto_roads = pb.load_dataset(dataset="toronto_roads", tbl_type="geopandas")

pb.preview(toronto_roads)
```

*\[Rich HTML output --- view on the documentation site\]*

Yonge St stops 30 cm short of King St, and Sherbourne St runs 20 cm past King St E. Queen St crosses
Church St with no vertex on either, and Bay St with no vertex on Bay St, and Jarvis St ends on King
St E where King St E has no vertex. With the bridge left out by `pre=`, these steps find them:

```{.python .cell-code}
(
    pb.Validate(data=toronto_roads, tbl_name="toronto_roads")
    .col_vals_geo_not_dangling(columns="geometry", tolerance=1)
    .col_vals_geo_noded(columns="geometry", pre=lambda df: df[df["layer"] == 0])
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The [Lines That Should Meet](../advanced-validation/geospatial-data.md#lines-that-should-meet)
and [Unnoded Crossings](../advanced-validation/geospatial-data.md#unnoded-crossings) sections go
through these steps.

## `toronto_districts`

The 8 delivery districts of Toronto, as polygons in UTM zone 17N, which should tile the city: the
`district`, and its `geometry`.

```{.python .cell-code}
toronto_districts = pb.load_dataset(dataset="toronto_districts", tbl_type="geopandas")

pb.preview(toronto_districts)
```

*\[Rich HTML output --- view on the documentation site\]*

The Centre district was redrawn 200 m into the East district, the boundary between North and
North-East was digitized twice and is 2 cm off, North-West was loaded twice, and Waterfront stops
30 cm short of West. The six that overlap fail both steps, and West and Waterfront fail the second,
along the gap:

```{.python .cell-code}
(
    pb.Validate(data=toronto_districts, tbl_name="toronto_districts")
    .col_vals_geo_not_overlapping(columns="geometry")
    .col_vals_geo_coverage(columns="geometry", gap_width=1)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The [Overlapping Polygons](../advanced-validation/geospatial-data.md#overlapping-polygons) and
[Polygons That Tile an Area](../advanced-validation/geospatial-data.md#polygons-that-tile-an-area)
sections go through these steps.

## `weather_stations`

298 weather stations on every continent and on many islands, each one at its town: the `station`,
its `name`, its `country` (an ISO 3166-1 alpha-2 code), its `elevation_m`, and its `lat` and `lon`.

```{.python .cell-code}
weather_stations = pb.load_dataset(dataset="weather_stations")

pb.preview(weather_stations)
```

*\[Rich HTML output --- view on the documentation site\]*

Ouagadougou has its latitude and longitude swapped, Lima lost the minus sign of its latitude, Accra
is at (0, 0), Alert has a latitude past the pole, and Hobart was put in the sea. Kiruna has no
country code, Aberdeen has `UK` (which isn't an ISO code), and Atlanta has `GE` (the code of the
country of Georgia, not the US state). Those eight aren't in the country of their row, and the four
at sea or out of range aren't on land:

```{.python .cell-code}
(
    pb.Validate(data=weather_stations, tbl_name="weather_stations")
    .col_vals_geo_in_region(columns=point, region=pb.col("country"))
    .col_vals_geo_in_region(columns=point, region="land")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Darwin and Darwin Airport have the same coordinates, Windhoek's were rounded to a decimal, and Rapa
Nui is far from any other station, as it really is, so the stations can be checked for stacked,
imprecise, and isolated points too. The
[On Land](../advanced-validation/geospatial-data.md#on-land) section goes through the two steps.

## `pacific_tracks`

2,302 GPS pings of three ships crossing the Pacific (Aroha, Kaiyo Maru, and Coral Star), one every
20 minutes: the `vessel`, the `time` (in UTC), and its `lat` and `lon`. Each ship crosses the
antimeridian.

```{.python .cell-code}
pacific_tracks = pb.load_dataset(dataset="pacific_tracks")

pb.preview(pacific_tracks)
```

*\[Rich HTML output --- view on the documentation site\]*

A ping of Aroha is half a degree off its track, a ping of Kaiyo Maru was stamped 50 minutes late,
another has a longitude in \[0, 360) rather than \[-180, 180), and Coral Star has two pings at the
same time, 2 km apart. A ship goes well under 60 km/h, so a ping that it would need more to reach
is a fault:

```{.python .cell-code}
(
    pb.Validate(data=pacific_tracks, tbl_name="pacific_tracks")
    .col_vals_geo_speed(columns=point, max_speed=60, order_by="time", by="vessel")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The [Speeds Along a Track](../advanced-validation/geospatial-data.md#speeds-along-a-track) section
goes through the six pings that fail.

## `lisbon_parcels`

85 land parcels in six blocks of Lisbon, as polygons in the Portuguese TM06 (EPSG:3763), whose
coordinates are in metres: the `parcel`, its `parish`, and its `geometry`. They were digitized
apart, so their vertices don't match from one strip of parcels to the next.

```{.python .cell-code}
lisbon_parcels = pb.load_dataset(dataset="lisbon_parcels", tbl_type="geopandas")

pb.preview(lisbon_parcels)
```

*\[Rich HTML output --- view on the documentation site\]*

One parcel crosses itself, one has a hole outside its shell, one is in degrees, one is a sliver
40 cm wide, and one has a spike into the street. Between them, the parcels leave a gap 30 cm wide,
and three overlap by up to 1.5 m:

```{.python .cell-code}
(
    pb.Validate(data=lisbon_parcels, tbl_name="lisbon_parcels")
    .col_vals_geo_valid(columns="geometry", crs_area=True)
    .col_vals_ge(columns=pb.geo.inscribed_radius("geometry"), value=1)
    .col_vals_ge(columns=pb.geo.clearance("geometry"), value=0.5)
    .col_vals_geo_coverage(columns="geometry", match_vertices=False, gap_width=1)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The [Gaps Between Parcels](../advanced-validation/geospatial-data.md#gaps-between-parcels)
section goes through these steps.

## `eu_shipments`

300 shipments to towns across the EU, the UK, and Norway, each one at the centre of its town: the
`shipment`, its `city`, the `country` of its address, and its `lat` and `lon`.

```{.python .cell-code}
eu_shipments = pb.load_dataset(dataset="eu_shipments")

pb.preview(eu_shipments)
```

*\[Rich HTML output --- view on the documentation site\]*

Four were geocoded to a town of the same name in another country (Valencia, Córdoba, Bergen, and
Hamburg), Porto lost the minus sign of its longitude, three have the EU's code for Greece (`EL`)
rather than ISO's (`GR`), and one has no country code. A few codes are in lower case or alpha-3,
which pass:

```{.python .cell-code}
(
    pb.Validate(data=eu_shipments, tbl_name="eu_shipments")
    .col_vals_geo_in_region(columns=point, region=pb.col("country"))
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The [A Region in Each Row](../advanced-validation/geospatial-data.md#a-region-in-each-row)
section goes through the nine shipments that fail.

## `china_rail_stations`

125 stations of China's high-speed rail network: the `station`, its `city` and `province`, the year
that a high-speed line first reached it (`opened`), and its `lat` and `lon`. The places and the
years are approximate.

```{.python .cell-code}
china_rail_stations = pb.load_dataset(dataset="china_rail_stations")

pb.preview(china_rail_stations)
```

*\[Rich HTML output --- view on the documentation site\]*

Kunming South has its latitude and longitude swapped, the sign of Harbin West's longitude was
changed, and Jinan West was geocoded to a county of the same name in South Korea. Chengdu East is
at the centre of its city, to two decimals, rather than at the station, and Beijing South is in the
table twice, under its English name and its name in pinyin:

```{.python .cell-code}
(
    pb.Validate(data=china_rail_stations, tbl_name="china_rail_stations")
    .col_vals_geo_in_region(columns=point, region="CN")
    .col_vals_geo_precision(columns=point, min_decimals=3)
    .col_vals_geo_not_stacked(columns=point)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The
[Precision and Stacked Locations](../advanced-validation/geospatial-data.md#precision-and-stacked-locations)
section goes through these steps.

## `china_rail_lines`

The 126 sections of 13 high-speed lines between those stations, as lines in CGCS2000 (EPSG:4490):
the `line`, the `section`, its `design_speed_kmh`, and its `geometry`. The sections should meet
only at their ends, and those of two lines at a station that they share.

```{.python .cell-code}
china_rail_lines = pb.load_dataset(dataset="china_rail_lines", tbl_type="geopandas")

pb.preview(china_rail_lines)
```

*\[Rich HTML output --- view on the documentation site\]*

A section ends 466 m short of Xi'an North, and one is in WGS 84, which is about 0.8 m from CGCS2000
there, so it misses the next section at Changchun West. A section runs through Xuzhou East, where
another line starts, one was loaded twice, and two lines cross at Zhengzhou East with no vertex
there. The coordinates are in degrees, so `tolerance=0.01` is about 1 km:

```{.python .cell-code}
(
    pb.Validate(data=china_rail_lines, tbl_name="china_rail_lines")
    .col_vals_geo_not_dangling(columns="geometry", tolerance=0.01)
    .col_vals_geo_noded(columns="geometry", at="ends")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The [Larger Networks](../advanced-validation/geospatial-data.md#larger-networks) section goes
through these steps.

## `australia_roads`

433 rural roads between Castlemaine and Bendigo, in Victoria, as lines in GDA2020 / MGA zone 55
(EPSG:7855), each one from one junction to the next: the `road`, its `class` (highway, main road,
local road, or track), its `layer` (1 for Midland Hwy where it's on a bridge), and its `geometry`.

```{.python .cell-code}
australia_roads = pb.load_dataset(dataset="australia_roads", tbl_type="geopandas")

pb.preview(australia_roads)
```

*\[Rich HTML output --- view on the documentation site\]*

Two roads stop 4 m short of a junction, and two run 3 m past one. Four sections of School Rd are in
GDA94, 1.57 m from where they should be, so their ends dangle and the roads that met them cross
them. Two crossroads have no vertex, Mandurang Rd was digitized twice, a section of School Rd has
no length, and Myrtle Creek Rd has Z values:

```{.python .cell-code}
(
    pb.Validate(data=australia_roads, tbl_name="australia_roads")
    .col_vals_geo_not_dangling(columns="geometry", tolerance=10)
    .col_vals_geo_noded(columns="geometry", pre=lambda df: df[df["layer"] == 0])
    .col_vals_geo_valid(columns="geometry")
    .col_vals_geo_type(columns="geometry", types="LineString", dims="xy")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The [Larger Networks](../advanced-validation/geospatial-data.md#larger-networks) section goes
through these steps.

## `german_wind_turbines`

503 wind turbines in Germany and in its part of the North Sea, in farms at real places, as points in
ETRS89 / UTM zone 32N (EPSG:25832), whose coordinates are in metres: the `turbine`, its `state`, its
`hub_height_m`, the date it was `commissioned`, and its `geometry`.

```{.python .cell-code}
german_wind_turbines = pb.load_dataset(dataset="german_wind_turbines", tbl_type="geopandas")

pb.preview(german_wind_turbines)
```

*\[Rich HTML output --- view on the documentation site\]*

One turbine has its easting and northing swapped, and three have coordinates in Gauss--Krüger zone
3, another CRS in metres, so they're out of the CRS's area of use. One turbine was registered twice,
another has a second record 2 m away, and one is far out in the North Sea, past Germany's exclusive
economic zone:

```{.python .cell-code}
(
    pb.Validate(data=german_wind_turbines, tbl_name="german_wind_turbines")
    .col_vals_geo_valid(columns="geometry", crs_area=True)
    .col_vals_geo_not_stacked(columns="geometry", within=5)
    .col_vals_geo_not_isolated(columns="geometry", max_distance=20_000)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The [Isolated Points](../advanced-validation/geospatial-data.md#isolated-points) section goes
through these steps.
