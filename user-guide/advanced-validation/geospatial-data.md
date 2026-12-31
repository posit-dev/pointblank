# Validating Geospatial Data

Many tables have locations in them: the coordinates of stores and sensors, the outlines of parcels
and service areas, the routes of deliveries. Location data has faults of its own. A latitude and a
longitude get swapped, a minus sign is lost, a missing location is filled in with (0, 0), an
address is matched to a town of the same name in another country, the outline of a polygon crosses
itself, or a layer is saved in another coordinate reference system (CRS), which puts every geometry
in the wrong place. Each of these still looks like a valid number to a range check. Pointblank has
twelve validation methods for points and geometries, and helpers in `pb.geo` for their measures, so
that a table with locations is validated like any other:

* [`Validate.col_vals_geo_valid()`](../../reference/Validate.col_vals_geo_valid.md#pointblank.Validate.col_vals_geo_valid) checks that each geometry (or
  point) is valid, isn't empty, has coordinates in range, isn't at (0, 0), and doesn't jump across
  the antimeridian (and, if asked, that its polygons are wound one way, and that it's inside the
  area of use of its CRS)
* [`Validate.col_vals_geo_in_region()`](../../reference/Validate.col_vals_geo_in_region.md#pointblank.Validate.col_vals_geo_in_region) checks that each
  geometry is inside a region: a bounding box, a country, land, a polygon, a table of polygons, or
  a region given in each row (such as the country of a customer's address)
* [`Validate.col_vals_geo_type()`](../../reference/Validate.col_vals_geo_type.md#pointblank.Validate.col_vals_geo_type) checks the type of each geometry
  (e.g., that each one is a polygon), and if asked, its dimensions
* [`Validate.col_geo_crs_match()`](../../reference/Validate.col_geo_crs_match.md#pointblank.Validate.col_geo_crs_match) checks the CRS of a geometry
  column
* [`Validate.col_vals_geo_precision()`](../../reference/Validate.col_vals_geo_precision.md#pointblank.Validate.col_vals_geo_precision) checks that each
  geometry has a coordinate with enough decimals (so it wasn't rounded, or geocoded only to a town)
* [`Validate.col_vals_geo_not_stacked()`](../../reference/Validate.col_vals_geo_not_stacked.md#pointblank.Validate.col_vals_geo_not_stacked) checks that no more
  than so many rows are at the same location (such as the fallback point of a geocoder), or within
  a distance of it
* [`Validate.col_vals_geo_speed()`](../../reference/Validate.col_vals_geo_speed.md#pointblank.Validate.col_vals_geo_speed) checks that the points of each
  track (such as a vehicle's pings) move no faster than they can, which catches bad GPS fixes
* [`Validate.col_vals_geo_not_overlapping()`](../../reference/Validate.col_vals_geo_not_overlapping.md#pointblank.Validate.col_vals_geo_not_overlapping) checks that
  no two polygons overlap (such as parcels or districts that should tile an area)
* [`Validate.col_vals_geo_coverage()`](../../reference/Validate.col_vals_geo_coverage.md#pointblank.Validate.col_vals_geo_coverage) checks that the polygons
  of a column form a valid coverage, meeting only along shared edges with the same vertices (and,
  if asked, with no gaps narrower than a width between them)
* [`Validate.col_vals_geo_not_dangling()`](../../reference/Validate.col_vals_geo_not_dangling.md#pointblank.Validate.col_vals_geo_not_dangling) checks that the
  lines of a network (such as roads) meet where they nearly meet, with no end that stops just short
  of another line, or runs just past it
* [`Validate.col_vals_geo_noded()`](../../reference/Validate.col_vals_geo_noded.md#pointblank.Validate.col_vals_geo_noded) checks that the lines of a
  network meet only at their vertices, with no crossing or junction that a route can't turn at
* [`Validate.col_vals_geo_not_isolated()`](../../reference/Validate.col_vals_geo_not_isolated.md#pointblank.Validate.col_vals_geo_not_isolated) checks that each
  geometry has other rows\' geometries near it (so that a point geocoded far from the others, or a
  parcel in the wrong CRS, is found)

The checks of points made from two numeric columns need nothing installed. Geometries in memory,
and regions other than bounding boxes, need shapely, which comes with pyproj in the `geo` extra
(`pip install "pointblank[geo]"`).

# The Data

Most of the examples use the data of a delivery company with depots in Ontario and Québec, which
comes with Pointblank as the `depots` and `service_zones` datasets. The `depots` table has the
latitude and longitude of each depot, as two numeric columns, and the zone that the depot serves.
A few of the depots have problems: two have their latitude and longitude swapped (Kingston and
Sherbrooke), one has lost the minus sign of its longitude (London), one is at (0, 0)
(Rouyn-Noranda, whose location was missing), one has a latitude of 91 (North Bay), and one was
placed in Burlington, Vermont, rather than Burlington, Ontario.

```{.python .cell-code}
import pointblank as pb
import polars as pl

depots = pb.load_dataset("depots")

pb.preview(depots)
```

*\[Rich HTML output --- view on the documentation site\]*

The `zones` table has the company's service areas. With `tbl_type="geopandas"`, it's a GeoPandas
`GeoDataFrame` whose geometries are in WGS 84 (longitude and latitude, in degrees). Most of the
areas are drawn around a city, and four of them have problems: the outline of the Kingston zone
crosses itself (it's a bow tie), the Mauricie zone is empty, the Estrie zone is a
`GeometryCollection` of a polygon and a stray line, and the Saguenay zone was only roughed in as a
triangle.

```{.python .cell-code}
import geopandas as gpd
import shapely

zones = pb.load_dataset("service_zones", tbl_type="geopandas")

pb.preview(zones)
```

*\[Rich HTML output --- view on the documentation site\]*

The preview, the reports, and the data extracts show a geometry as its WKT (well-known text), cut
short when it's long. The zones are also saved as a GeoParquet file, which keeps the geometries and
their CRS:

```{.python .cell-code}
zones.to_parquet("zones.parquet")
```

## The Geospatial Datasets

The depots and the zones are two of the twelve geospatial datasets that come with Pointblank. The
places in them are real, but their faults were planted, and each one is checked in a section of
this page. The [Datasets](../getting-started/datasets.md#geospatial-datasets) page has a map of
each one, and of what a validation finds in it.

| Dataset                | Rows  | Geometries | CRS        | Checked in                                                          |
| ---------------------- | ----: | ---------- | ---------- | ------------------------------------------------------------------- |
| `depots`               | 40    | points     | EPSG:4326  | [Checking Coordinates](#checking-coordinates)                       |
| `service_zones`        | 12    | polygons   | EPSG:4326  | [Checking Geometries](#checking-geometries)                         |
| `eu_shipments`         | 300   | points     | EPSG:4326  | [A Region in Each Row](#a-region-in-each-row)                       |
| `weather_stations`     | 298   | points     | EPSG:4326  | [On Land](#on-land)                                                 |
| `china_rail_stations`  | 125   | points     | EPSG:4326  | [Precision and Stacked Locations](#precision-and-stacked-locations) |
| `pacific_tracks`       | 2,302 | points     | EPSG:4326  | [Speeds Along a Track](#speeds-along-a-track)                       |
| `toronto_districts`    | 8     | polygons   | EPSG:32617 | [Overlapping Polygons](#overlapping-polygons)                       |
| `lisbon_parcels`       | 85    | polygons   | EPSG:3763  | [Gaps Between Parcels](#gaps-between-parcels)                       |
| `toronto_roads`        | 9     | lines      | EPSG:32617 | [Lines That Should Meet](#lines-that-should-meet)                   |
| `australia_roads`      | 433   | lines      | EPSG:7855  | [Larger Networks](#larger-networks)                                 |
| `china_rail_lines`     | 126   | lines      | EPSG:4490  | [Larger Networks](#larger-networks)                                 |
| `german_wind_turbines` | 503   | points     | EPSG:25832 | [Isolated Points](#isolated-points)                                 |

The datasets of places, such as the depots, have their points as `lon` and `lat` columns. The
others have a `geometry` column of WKT, which is checked with `format="wkt"` in a Polars or pandas
table, and is a `GEOMETRY` column in a DuckDB table. With `tbl_type="geopandas"`, every dataset is
a GeoDataFrame whose geometry column has the dataset's CRS, which the other table types don't
keep.

# Checking Coordinates

A point made from a longitude column and a latitude column is given to `columns=` with
[`geo.point()`](../../reference/geo.point.md#pointblank.geo.point). Its arguments are keyword-only, since swapping the two is
the very mistake these checks are meant to catch. Let's check that each depot's point is valid,
and that it's in Canada (by its ISO country code):

```{.python .cell-code}
point = pb.geo.point(lon="lon", lat="lat")

validation = (
    pb.Validate(data=depots, tbl_name="depots")
    .col_vals_geo_valid(columns=point)
    .col_vals_geo_in_region(columns=point, region="CA")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The first step has two failing rows: North Bay, whose latitude of 91 is out of range, and
Rouyn-Noranda, which is at exactly (0, 0). That point is in the Gulf of Guinea, nicknamed Null
Island, and a location there is almost always a missing one that was filled in with zeros. The
reason for each failing row is in the `pb_reason_` column of the step report:

```{.python .cell-code}
validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

The second step has six failing rows, and its note says that two of them would be in Canada with
their latitude and longitude swapped, and one with the sign of a coordinate changed. Those are
Kingston and Sherbrooke, and London, whose longitude of 81.246 puts it in western China. The other
three are the two points from the first step and Burlington, which is in Vermont. The extract has
the failing rows:

```{.python .cell-code}
pb.preview(validation.get_data_extracts(i=2, frame=True))
```

*\[Rich HTML output --- view on the documentation site\]*

A country's boundary comes with Pointblank, so nothing is downloaded. It's simplified, and widened
by about 5 km so that points on a coast or a border pass (the note says how many passed only
within that margin); for a precise boundary, give your own polygon as the region. A bounding box,
`(xmin, ymin, xmax, ymax)`, is a quicker check that needs nothing installed (e.g.,
`region=(-95.2, 41.6, -57.1, 62.6)` for Ontario and Québec).

A list of country codes is the union of the countries. If the depots could also be in the United
States, `region=["CA", "US"]` would pass Burlington, and the report's values cell would show
`CA or US`.

# Checking Geometries

The zones are polygons, so they can be checked for more than their coordinates. Let's check that
each zone is valid and is a polygon (or a multipolygon), and that its outline has at least five
points:

```{.python .cell-code}
validation = (
    pb.Validate(data=zones, tbl_name="zones")
    .col_vals_geo_valid(columns="geometry")
    .col_vals_geo_type(columns="geometry", types=["Polygon", "MultiPolygon"])
    .col_vals_ge(columns=pb.geo.n_points("geometry"), value=5)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

A geometry is valid as the OGC Simple Features standard says (as shapely's `is_valid()` and a
database's `ST_IsValid()` have it). The step report of the first step gives the reason for each
failing zone, and for an invalid one, the problem and where it is:

```{.python .cell-code}
validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

The Kingston zone's outline crosses itself at (-76.95, 44.2), and the Mauricie zone is empty. In
the second step, the Estrie zone fails as a `GeometryCollection`, and the empty Mauricie zone fails
too: an empty geometry has no type, so it's treated as missing (it would pass with
`na_pass=True`). In the third step, the Saguenay triangle has four points (the point that closes a
ring is counted), and the empty zone has none. These are the faults of the `service_zones` dataset:

[`geo.n_points()`](../../reference/geo.n_points.md#pointblank.geo.n_points) is one of the measures in `pb.geo`, which are given
to `columns=` of a comparison method (e.g., [`Validate.col_vals_ge()`](../../reference/Validate.col_vals_ge.md#pointblank.Validate.col_vals_ge) or
[`Validate.col_vals_between()`](../../reference/Validate.col_vals_between.md#pointblank.Validate.col_vals_between)). The others are
[`geo.area()`](../../reference/geo.area.md#pointblank.geo.area), [`geo.length()`](../../reference/geo.length.md#pointblank.geo.length), the
coordinates of points, [`geo.x()`](../../reference/geo.x.md#pointblank.geo.x) and [`geo.y()`](../../reference/geo.y.md#pointblank.geo.y), and
two measures of thin or spiky shapes,
[`geo.inscribed_radius()`](../../reference/geo.inscribed_radius.md#pointblank.geo.inscribed_radius) and
[`geo.clearance()`](../../reference/geo.clearance.md#pointblank.geo.clearance) (see
[Dimensions, Slivers, and Spikes](#dimensions-slivers-and-spikes)).

An area or a length is in the units of the CRS, so in WGS 84 it's in degrees (whose size changes
with the latitude), and the step's note says so. To check the areas in square metres, the zones can
be projected with `pre=` first. Here, they're projected to Statistics Canada's Lambert projection
(EPSG:3347), and checked to be between 100 and 50,000 km²:

```{.python .cell-code}
(
    pb.Validate(data=zones, tbl_name="zones")
    .col_vals_between(
        columns=pb.geo.area("geometry"),
        left=100_000_000,
        right=50_000_000_000,
        pre=lambda df: df.to_crs("EPSG:3347"),
    )
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The Kingston zone fails with an area of 0, since the two halves of the bow tie cancel out, and the
empty Mauricie zone fails as a missing value.

With `geodesic=True`, the area of geometries in longitude and latitude is measured on the
ellipsoid, in square metres, so there's no need to project them:

```{.python .cell-code}
(
    pb.Validate(data=zones, tbl_name="zones")
    .col_vals_between(
        columns=pb.geo.area("geometry", geodesic=True),
        left=100_000_000,
        right=50_000_000_000,
    )
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The same two zones fail. The geodesic areas are also the true ones: the Lambert projection keeps
shapes rather than areas, and makes the zones up to 6% larger than they are. A geodesic
length is measured in the same way, with `pb.geo.length("geometry", geodesic=True)`.

# Maps in Step Reports

The step reports above have a map of the failing rows under their header. Here's the report of the
depots\' check against Canada:

```{.python .cell-code}
(
    pb.Validate(data=depots, tbl_name="depots")
    .col_vals_geo_in_region(columns=point, region="CA")
    .interrogate()
    .get_step_report(i=1)
)
```

*\[Rich HTML output --- view on the documentation site\]*

The failing rows are in red, with the row numbers of those shown in the table, and the other rows
are in grey, over the country boundaries. Burlington (row 8) is on the map, just across the border
in Vermont. The map covers the bulk of the table, so that a row far from the others doesn't shrink
them to a dot: such a row is a marker at the map's edge that points towards it, with its distance
from the map. London (row 13), in western China, is 10,045 km off its east edge, and Kingston and
Sherbrooke (rows 18 and 36), in Antarctica, share a marker to the south. Where a reason names a
location, such as the point where the Kingston zone's outline crosses itself, the location is a
small cross.

Each of the steps that checks rows has a map, all but
[`Validate.col_geo_crs_match()`](../../reference/Validate.col_geo_crs_match.md#pointblank.Validate.col_geo_crs_match) (the measures of `pb.geo` are
checked by comparison steps, which have none). Geometries in a projected CRS have a scale bar in
the units of the CRS rather than the country boundaries, and longitudes are shifted to \[0, 360)
when that's narrower, as for tracks across the Pacific. The map is a static SVG image, so it's kept
when the report is saved as HTML. Use `header="{title}{details}"` to leave it out:

```python
validation.get_step_report(i=1, header="{title}{details}")
```

A map of a geometry column needs shapely, and one of a [`geo.point()`](../../reference/geo.point.md#pointblank.geo.point) is
drawn without it (but with no country boundaries). The geometries of a table in memory are all
drawn, with up to 5,000 other rows (sampled if there are more). For the spatial column of a
DuckDB, PostGIS, or BigQuery table, the map's bounds are computed in the database, which sends only
the rows in the map; other database tables (and a [geo.point()](../../reference/geo.point.md#pointblank.geo.point) in any database) and PySpark
DataFrames send their first 10,000 rows.

# Checking the CRS

A geometry column's CRS says what its coordinates mean: longitude and latitude in WGS 84
(EPSG:4326), metres in Web Mercator (EPSG:3857), and so on. Coordinates in another CRS are still
valid numbers, so a layer saved in the wrong one is easy to miss. Let's say that a copy of the zones
was saved for a web map, in Web Mercator:

```{.python .cell-code}
zones.to_crs("EPSG:3857").to_parquet("zones_web.parquet")
```

[`Validate.col_geo_crs_match()`](../../reference/Validate.col_geo_crs_match.md#pointblank.Validate.col_geo_crs_match) has one test unit, which passes if
the column's CRS is the expected one. Given the path of a GeoParquet file, Pointblank reads the CRS
from the file's metadata:

```{.python .cell-code}
(
    pb.Validate(data="zones_web.parquet", tbl_name="zones_web")
    .col_geo_crs_match(columns="geometry", crs="EPSG:4326")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The step fails, and its note says that the CRS is EPSG:3857. The CRS is read from the column's type
or the table's metadata: the `crs` of a GeoPandas `GeoSeries`, the `geo` metadata of a GeoParquet
file, the CRS of a GeoArrow extension type (in PyArrow, or in Polars 2, including the native types
of GeoPolars), or the SRID of a PostGIS column. A column of plain WKB or WKT has none, so the step
fails with a note that says why.

Two CRSs match when they have the same authority code. EPSG:4326 also matches OGC:CRS84, which
differs from it only in the order of its axes: EPSG:4326 is latitude first by its definition, but
nearly all data has the longitude first, as OGC:CRS84 does. So these zones, which GeoPandas calls
EPSG:4326, also pass a check for `crs="OGC:CRS84"`. With `exact=True` (which needs pyproj), the two
CRSs must be the same in every respect, the order of the axes included.

The type of a geometry column in a [`Schema`](../../reference/Schema.md#pointblank.Schema) is `geometry`, with its CRS in
brackets when it has one:

```{.python .cell-code}
print(pb.Schema(tbl=zones))
```

```
Pointblank Schema
  zone: str
  geometry: geometry[EPSG:4326]
```

In [`Validate.col_schema_match()`](../../reference/Validate.col_schema_match.md#pointblank.Validate.col_schema_match), the type `"geometry"` matches a
geometry column of any kind and CRS, so one schema works for the GeoDataFrame, the GeoParquet file,
and a database table, while `"geometry[EPSG:4326]"` matches only a column in that CRS:

```{.python .cell-code}
schema = pb.Schema(columns=[("zone", "String"), ("geometry", "geometry[EPSG:4326]")])

(
    pb.Validate(data="zones.parquet", tbl_name="zones")
    .col_schema_match(schema=schema)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

# The Antimeridian, Winding, and Areas of Use

A line from one point to the next is drawn straight on the map, so a line in longitude and latitude
can't cross the antimeridian (at 180°): a flight from Vancouver to Tokyo, given as its two ends, goes
the long way around the world, across Canada, Europe, and Asia. A geometry with a jump of more than
180° from one point to the next fails
[`Validate.col_vals_geo_valid()`](../../reference/Validate.col_vals_geo_valid.md#pointblank.Validate.col_vals_geo_valid), unless it's split at 180° as a
`MultiLineString` (or a `MultiPolygon`):

```{.python .cell-code}
routes = gpd.GeoDataFrame(
    {
        "route": ["Toronto-Vancouver", "Vancouver-Tokyo", "Vancouver-Sydney"],
        "geometry": shapely.from_wkt(
            [
                "LINESTRING (-79.63 43.68, -123.18 49.19)",
                "LINESTRING (-123.18 49.19, 140.39 35.77)",
                "MULTILINESTRING ((-123.18 49.19, -180 -2), (180 -2, 151.18 -33.95))",
            ]
        ),
    },
    crs="EPSG:4326",
)

validation = (
    pb.Validate(data=routes, tbl_name="routes")
    .col_vals_geo_valid(columns="geometry")
    .interrogate()
)

validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

The Vancouver-Tokyo route fails with the reason `antimeridian: jump at (-123.18, 49.19)`, the
point where the jump starts, and the note says how such a geometry can be split. When the jumps
are meant (e.g., for a line that's drawn on a map with its own projection),
`allow_antimeridian_jump=True` lets them pass. The check is only made for a column in longitude
and latitude (or with no CRS, but with coordinates in range).

Two more checks are made only when they're asked for. Most tools don't mind which way the rings of
a polygon go, but some do: the GeoJSON standard has the outer ring of each polygon go
counterclockwise and its holes clockwise, and a shapefile has it the other way around. With
`orientation="ccw"` (or `"cw"`), a polygon whose rings go the other way fails:

```{.python .cell-code}
(
    pb.Validate(data=zones, tbl_name="zones")
    .col_vals_geo_valid(columns="geometry", orientation="ccw")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The zones drawn with `buffer()` go clockwise, so they fail with the reason
`orientation: exterior ring clockwise`, and the note says that `shapely.orient_polygons()` would
fix them. The Southwest and Saguenay zones go counterclockwise and pass. A GeoParquet file can
declare that its polygons go counterclockwise. With no `orientation=`, the polygons of such a file
that go clockwise still pass, but the note says how many there are.

A layer that's labelled with the wrong CRS keeps its coordinates, so each geometry is still valid.
With `crs_area=True`, each geometry must be inside the area of use of its CRS (which needs pyproj).
Let's say that the zones were labelled with the CRS of Statistics Canada's Lambert projection
(EPSG:3347) without being projected to it, so their coordinates are still in degrees:

```{.python .cell-code}
(
    pb.Validate(data=zones.set_crs("EPSG:3347", allow_override=True), tbl_name="zones")
    .col_vals_geo_valid(columns="geometry", crs_area=True)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Every zone that isn't invalid or empty fails with the reason `degrees`, since the coordinates of
a projected CRS are in metres, and coordinates that are all within ±180 and ±90 are much more
likely to be degrees. A geometry that's outside the area of use but not in degrees fails with the
reason `crs_area`. A column with no CRS can't be checked in this way, and the note says so.

# Dimensions, Slivers, and Spikes

A geometry can have a Z coordinate (a height) and an M coordinate (a measure, such as the distance
along a road) as well as its X and Y. Some tools can't read a geometry with Z or M, and some write
2D geometries as 3D, with a Z of 0 everywhere. Here are four survey plots, two of which were
exported from a CAD program in that way:

```{.python .cell-code}
plots = pl.DataFrame(
    {
        "plot": ["A", "B", "C", "D"],
        "outline": [
            "POLYGON ((0 0, 50 0, 50 40, 0 40, 0 0))",
            "POLYGON Z ((50 0 0, 90 0 0, 90 40 0, 50 40 0, 50 0 0))",
            "POLYGON Z ((0 40 0, 50 40 0, 50 80 0, 0 80 0, 0 40 0))",
            "POLYGON ((50 40, 90 40, 90 80, 50 80, 50 40))",
        ],
    }
)

validation = (
    pb.Validate(data=plots, tbl_name="plots")
    .col_vals_geo_type(columns="outline", types="Polygon", format="wkt")
    .col_vals_geo_type(columns="outline", types="Polygon", format="wkt", dims="xy")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Every plot is a polygon, so the first step passes, but its note says that the two plots with Z
have Z values of 0 only, so they may be 2D geometries written as 3D. With `dims="xy"`, the second
step checks the dimensions too, and those two plots fail (the note counts the dimensions that were
found). `dims=` can be `"xy"`, `"xyz"`, `"xym"`, or `"xyzm"`. A `force_2d()` (of GeoPandas or
shapely) in `pre=` would drop the Z before the checks.

A sliver is a thin polygon, left where two shapes should have met but don't quite. It's a valid
polygon, and if it's long enough, its area can be as large as that of a small plot. Its inscribed
radius, the radius of the largest circle that fits inside it, is half its width however long it is,
so a minimum radius finds it. A spike, from a vertex digitized far out on a thin wedge, is also
valid, but it has a small minimum clearance: the smallest distance that a vertex can be moved
before the geometry becomes invalid. Here, plot G is a sliver half a metre wide, and plot H has a
spike:

```{.python .cell-code}
plots = pl.DataFrame(
    {
        "plot": ["E", "F", "G", "H"],
        "outline": [
            "POLYGON ((0 0, 50 0, 50 40, 0 40, 0 0))",
            "POLYGON ((50 0, 90 0, 90 40, 50 40, 50 0))",
            "POLYGON ((0 40, 90 40, 90 40.5, 0 40.5, 0 40))",
            "POLYGON ((0 50, 40 50, 40 90, 20.01 90, 20 110, 19.99 90, 0 90, 0 50))",
        ],
    }
)

(
    pb.Validate(data=plots, tbl_name="plots")
    .col_vals_geo_valid(columns="outline", format="wkt")
    .col_vals_ge(columns=pb.geo.area("outline", format="wkt"), value=25)
    .col_vals_ge(columns=pb.geo.inscribed_radius("outline", format="wkt"), value=2)
    .col_vals_ge(columns=pb.geo.clearance("outline", format="wkt"), value=0.1)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Every plot is valid, and the sliver's area of 45 square metres passes the check of a minimum area.
Its inscribed radius of 0.25 metres fails the third step, while the others have a radius of 20
metres. The spike is 2 centimetres wide at its base, so plot H fails the fourth step. A small
clearance can also make a geometry invalid once its coordinates are rounded (e.g., when it's
written to a file with fewer decimals). Both measures are in the units of the CRS, like an area,
so project geometries in longitude and latitude first.

# Points in Areas

The region of [`Validate.col_vals_geo_in_region()`](../../reference/Validate.col_vals_geo_in_region.md#pointblank.Validate.col_vals_geo_in_region) can be a
table of polygons, such as a GeoDataFrame. A geometry passes when it's inside any of them. Let's
check that every depot is in one of the service areas:

```{.python .cell-code}
(
    pb.Validate(data=depots, tbl_name="depots")
    .col_vals_geo_in_region(columns=point, region=zones)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The region's geometries that are empty, invalid, or not polygons can't be used, so they're left out
of the region, and the step's note says how many were. Here, three of the zones were left out, and
ten depots fail: the six with bad coordinates, and the four in the zones that were left out
(Belleville in the Kingston zone, Trois-Rivières in the Mauricie zone, and Drummondville and
Granby in the Estrie zone). Once the zones are fixed, those four depots pass.

A geometry can touch the edge of the region (it's *covered by* the region). With `boundary=False`,
it must be strictly inside it. The region is read when the step is made, so a mistake in it (e.g.,
an unknown country code or malformed WKT) is an error at once, and the coordinates of the
geometries must be in the CRS of the region. Country codes and points are in WGS 84.

## A Region in Each Row

The service areas above are one region for the whole table, but each depot is meant to serve one
zone, and a depot outside its own zone is a fault even when it's inside another. The `zone` column
of the depots has the zone that each one serves, and two of those are wrong: Gatineau was put in
the Montréal zone with the rest of Québec's depots, though it's across the river from Ottawa, and
Rouyn-Noranda's zone, Abitibi, hasn't been drawn yet. Let's redraw the three zones that were left
out, as polygons of 16 sides around a point:

```{.python .cell-code}
def area_around(lon, lat, radius):
    return shapely.Point(lon, lat).buffer(radius, quad_segs=4)


zones_fixed = zones.copy()
redrawn = {
    "Kingston": area_around(-76.9, 44.2, 0.6),
    "Mauricie": area_around(-72.6, 46.4, 0.4),
    "Estrie": area_around(-72.3, 45.5, 0.6),
}
for zone, geometry in redrawn.items():
    zones_fixed.loc[zones_fixed["zone"] == zone, "geometry"] = geometry

validation = (
    pb.Validate(data=depots, tbl_name="depots")
    .col_vals_geo_in_region(columns=point, region=zones_fixed)
    .col_vals_geo_in_region(
        columns=point, region=pb.col("zone"), ref_table=zones_fixed, ref_column="zone"
    )
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The first step checks the depots against all the zones, as before. With the zones redrawn, only the
six depots with bad coordinates fail. In the second step, `region=pb.col("zone")` makes the region
of each row the polygons whose key in `ref_table=` (in its `ref_column=`) is the row's zone, so each
depot is checked against its own zone only. The step report has the reasons:

```{.python .cell-code}
validation.get_step_report(i=2)
```

*\[Rich HTML output --- view on the documentation site\]*

Gatineau now fails, since it's in the Ottawa zone rather than its own. Rouyn-Noranda fails with
the reason `region: no polygon for 'Abitibi'`, since that key isn't in the table, as an orphaned key
fails in [`Validate.col_vals_in_table()`](../../reference/Validate.col_vals_in_table.md#pointblank.Validate.col_vals_in_table). The polygons of a key are
joined into one, so a zone drawn in two parts is one region. The swapped coordinates and the lost
sign are counted in the note, as for a single region.

The faults of the `depots` dataset are those of the second step of
[Checking Coordinates](#checking-coordinates) and of this one, but with the zones as they are in
`service_zones`, so the depots in the three zones that can't be used are outside their own zones
too:

With no `ref_table=`, the values of the column are country codes, and each row is checked against
the bundled boundary of its own country. The `eu_shipments` dataset has 300 shipments to towns
across the EU, the UK, and Norway, with the country of each address and the location that a
geocoder found for it:

```{.python .cell-code}
shipments = pb.load_dataset("eu_shipments")

validation = (
    pb.Validate(data=shipments, tbl_name="eu_shipments")
    .col_vals_geo_in_region(columns=point, region=pb.col("country"))
    .interrogate()
)

validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

Four addresses were matched to a town of the same name in another country: the Valencia and the
Córdoba in Spain to the cities in Venezuela and Argentina, the Bergen in the Netherlands to Bergen,
Norway, and the Hamburg in Germany to Hamburg, New York. Each is a valid point, and on land, and
Bergen, Norway, is even in a country that the table has, so only the row's own country finds the
fault. For the rows outside their country, the note gives the country that was given and the one
that the point is in (`1 given DE is in US, 1 given ES is in AR`, and so on). The Porto address
lost the minus sign of its longitude, which the note counts too.

A code can be alpha-2 or alpha-3 (`ITA`), in any case (`de`), and a territory that the bundled
boundaries draw as part of another country, such as French Guiana (`GF`), is checked against that
country's boundary. A code with no boundary fails its row: `EL` is the EU's code for Greece, but
it isn't an ISO code (Greece's is `GR`), so the three shipments to Greece with that code fail with
the reason `region: no boundary for 'EL'`, and the note lists such codes. A missing code is a
missing value, so the shipment to Ghent fails (or passes with `na_pass=True`). These are the faults
of the dataset:

## On Land

When a table has no column of countries, `region="land"` checks that each location is on land: in
any country, with the same margin of about 5 km along the coasts. It's for locations that can't be
at sea, such as addresses, stores, and weather stations. The `weather_stations` dataset has 298
stations on every continent and on many islands, with the country code of each, so let's check them
both ways:

```{.python .cell-code}
stations = pb.load_dataset("weather_stations")

validation = (
    pb.Validate(data=stations, tbl_name="weather_stations")
    .col_vals_geo_in_region(columns=point, region=pb.col("country"))
    .col_vals_geo_in_region(columns=point, region="land")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Against each station's own country, eight stations fail: Kiruna has no country code, Aberdeen has
`UK`, Atlanta has `GE` (the code of the country of Georgia, not the US state), Ouagadougou's
coordinates are swapped, Lima's latitude lost its minus sign, Accra is at (0, 0), Hobart was put in
the sea off Tasmania, and Alert has a latitude past the pole:

Only four of them fail the check of land, the four that are at sea or out of range. Ouagadougou's
swapped coordinates put it in Gabon, which is on land, and Atlanta is on land wherever its code says
it is. So a check of land finds lost signs and swapped coordinates when they put a point at sea,
which they often do, but not a point in the wrong country. The note's count of swapped coordinates
is only a hint here: Lima's coordinates, swapped, are in Antarctica, which is land, though it's the
sign of the latitude that was lost, as the check of the country finds. Lakes are land, since the
countries\' boundaries cover them (a point in Lake Superior passes), but an inland sea that no
country covers, such as the Caspian Sea, isn't. The land is built once in a session, the first time
it's used.

# Precision and Stacked Locations

A geocoder that can't match an address to a building often gives the location of the street, the
town, or the country instead, with a valid point that's in the right region. Such points have
fewer decimals than the others, and many rows share each one. Here are the customers of the
delivery company, three of whose addresses were geocoded only to Toronto (to one decimal), and one
only to Montréal:

```{.python .cell-code}
customers = pl.DataFrame(
    [
        ("C01", 43.65107, -79.34702),
        ("C02", 43.70011, -79.41630),
        ("C03", 43.7, -79.4),
        ("C04", 43.64256, -79.38706),
        ("C05", 43.7, -79.4),
        ("C06", 45.42153, -75.69719),
        ("C07", 43.7, -79.4),
        ("C08", 45.5, -73.6),
        ("C09", 46.81388, -71.20798),
        ("C10", 43.65107, -79.34702),
        ("C11", 43.65121, -79.34688),
        ("C12", 45.50169, -73.56725),
    ],
    schema=["customer", "lat", "lon"],
    orient="row",
)

validation = (
    pb.Validate(data=customers, tbl_name="customers")
    .col_vals_geo_precision(columns=point, min_decimals=3)
    .col_vals_geo_not_stacked(columns=point)
    .col_vals_geo_not_stacked(columns=point, max_rows=2, decimals=3)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

A point passes the first step when its longitude or its latitude has at least three decimals (about
100 m), so the four points geocoded to a city fail, and the note counts the decimals they have. The
decimals are those of the number, so a coordinate stored as `43.7000` has one. A geometry passes
when any of its X and Y coordinates has enough decimals (Z and M aren't checked). A `min_decimals=`
of 0 or less checks for coordinates that are all multiples of 10, 100, and so on, which is how a
layer in metres looks after it's been rounded to the nearest 10 m.

The second step fails each row that's at a location with more than one row: the three customers at
Toronto's point and the two at the same address (C01 and C10, two flats of one building). Its note
names the locations with the most rows (up to five), and the country of each:

```{.python .cell-code}
validation.get_step_report(i=2)
```

*\[Rich HTML output --- view on the documentation site\]*

With `max_rows=2`, a location can have two rows, and with `decimals=3`, the coordinates are rounded
to three decimals first, so that points a few metres apart are at the same location. In the third
step, C11, which is about 20 m from C01, makes a third row at that building, so all three fail.
Geometries are compared in 2D, after their coordinates are rounded (with `decimals=`) and they're
normalized, so a polygon is at the same location as the one it copies, whichever vertex its rings
start at and whichever way they go.

Rounding puts two points on either side of a grid line at different locations, however close they
are: `43.65149` and `43.65151` round to `43.651` and `43.652`. With `within=` instead of
`decimals=`, there's no grid, and each row counts the rows within that distance of its own location
(itself included). The distance is in the units of the CRS, so for longitude and latitude it's in
degrees, where `0.0005` is about 55 m from north to south (and less from east to west, away from
the equator):

```{.python .cell-code}
(
    pb.Validate(data=customers, tbl_name="customers")
    .col_vals_geo_not_stacked(columns=point, max_rows=2, within=0.0005)
    .interrogate()
    .get_step_report(i=1)
)
```

*\[Rich HTML output --- view on the documentation site\]*

C01, C10, and C11 each have three rows within 0.0005 of them, as do the three customers at Toronto's
point, so those six fail, and each reason says how many rows are near the row. The counts aren't
transitive: in a line of points spaced just under `within=` apart, each point is near its neighbours
but not the points two along, so each row is judged by its own neighbourhood, and two rows that are
both near a third needn't be near each other. The note lists the location with the most rows near
it, then the one with the most that isn't within `within=` of a location already listed, and so on,
so that one cluster isn't listed many times over. Two geometries are near each other when every
point of each is within `within=` of the other (the Hausdorff distance between them is no more than
`within=`), so a polygon isn't near a much larger one around it, though they overlap.

The `china_rail_stations` dataset has 125 stations of China's high-speed rail network. One of them
was geocoded to the centre of its city, to two decimals, rather than to the station, and one is in
the table twice, under its English name and its name in pinyin (Beijing South and Beijingnan).
Three more are outside China, which the check of the country finds:

```{.python .cell-code}
rail_stations = pb.load_dataset("china_rail_stations")

(
    pb.Validate(data=rail_stations, tbl_name="china_rail_stations")
    .col_vals_geo_in_region(columns=point, region="CN")
    .col_vals_geo_precision(columns=point, min_decimals=3)
    .col_vals_geo_not_stacked(columns=point)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Jinan West was geocoded to a county of the same name in South Korea, Kunming South has its latitude
and longitude swapped, and the sign of Harbin West's longitude was changed, which puts it in the
Pacific off Oregon. Chengdu East fails the check of precision, and the two names of Beijing South
fail the check of stacked locations:

# Speeds Along a Track

The delivery vans send their location once a minute. A GPS receiver gets a bad fix now and then
(from a reflection off a building, say), which puts a point far from the van but still on the map,
in range, and inside Ontario, so none of the checks so far would catch it. What gives it away is the
speed the van would need to get there and back. Here are the pings of two vans, the third of van
`V1` being a bad fix about 34 km east of the others, and van `V2` having sent two pings with the
same time:

```{.python .cell-code}
pings = pl.DataFrame(
    [
        ("V1", "08:00", 43.6532, -79.3832),
        ("V1", "08:01", 43.6560, -79.3700),
        ("V1", "08:02", 43.6600, -78.9500),
        ("V1", "08:03", 43.6610, -79.3450),
        ("V1", "08:04", 43.6640, -79.3320),
        ("V2", "08:00", 43.7000, -79.4000),
        ("V2", "08:01", 43.7050, -79.3900),
        ("V2", "08:01", 43.7080, -79.3850),
        ("V2", "08:02", 43.7100, -79.3800),
    ],
    schema=["van", "time", "lat", "lon"],
    orient="row",
).with_columns(
    pl.concat_str(pl.lit("2024-05-01 "), pl.col("time")).str.to_datetime().alias("time")
)

validation = (
    pb.Validate(data=pings, tbl_name="pings")
    .col_vals_geo_speed(columns=point, max_speed=150, order_by="time", by="van")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Each van's pings make a track (with `by="van"`), in the order of their times (`order_by="time"`),
and each row's speed is from the point before it on its track. The bad fix fails, and so does the
ping after it, which jumps back: the note counts that second row as following a failing row, which
is the mark of a single bad point (a *spike*) rather than a van that really went too fast. The
second of `V2`\'s pings at 08:01 fails too, since it's somewhere else at the same time. The step
report has the point before each failing row, the distance to it, the time since it, and the speed:

```{.python .cell-code}
validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

The speeds are in km/h by default, and `units=` can be `"m/s"`, `"mph"`, or `"kn"` (knots), for
`max_speed=` and for the speeds and distances in the results. The time column is a datetime column,
or a numeric one of seconds (such as a Unix time). The distance between points in longitude and
latitude is that through the Earth (the chord of the great circle), which is shorter than the
great circle by less than 0.1% for points up to 1,000 km apart, so a speed is never overstated.
Between points in a projected CRS, it's a straight line in the CRS's unit (feet, for a CRS in US
survey feet). A missing point, time, or van fails (or passes with `na_pass=True`) and is left off
its track, so the next row's speed is from the row before it.

The `pacific_tracks` dataset has 2,302 pings of three ships crossing the Pacific, one every 20
minutes. A ship goes well under 60 km/h (about 32 knots), so a ping that it would need more to
reach is a fault:

```{.python .cell-code}
tracks = pb.load_dataset("pacific_tracks")

validation = (
    pb.Validate(data=tracks, tbl_name="pacific_tracks")
    .col_vals_geo_speed(columns=point, max_speed=60, order_by="time", by="vessel")
    .interrogate()
)

validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

Each ship crosses the antimeridian, where its longitude goes from 180 to -180 (or back) from one
ping to the next, and the distance between those pings is the short one, across the antimeridian,
so the crossings pass. Six pings fail. A ping of Aroha is half a degree off its track, so it fails
with the ping after it, as a spike. Coral Star has two pings at 09:00, 2 km apart. A ping of Kaiyo
Maru has a longitude of 180.1302 (in \[0, 360) rather than \[-180, 180)), which is out of range, so
it fails and is left off the track. Another of its pings was stamped 50 minutes late, at 17:10, so
in the order of the times it comes after the ping of 17:00, and the ship would have gone back
26 km in 10 minutes, then forward again to its ping of 17:20:

# Checks Across Rows

The checks so far look at one row at a time. Some faults are only seen between rows: two polygons
that should tile an area but overlap, or leave a gap between them; a polygon loaded twice, the
second time a little off; a road that stops just short of the one it should join, or crosses
another with no junction; or a point far from all the others. Each row is still a test unit, which
fails when it overlaps another row, when its edges don't fit with its neighbours\', when too many
rows are near it, when one of its ends dangles, when it crosses another line away from a vertex, or
when too few rows are near it, so a row's result depends on the other rows. The steps first find
the pairs of rows that are near each other (with a spatial index in memory, by their bounds in
DuckDB, with the column's spatial index in PostGIS, and by a grid join in PySpark, as in
[In PySpark](#in-pyspark)), so that a table with many thousands of
rows doesn't have each row compared to every other one; the check of isolated points puts the
points in the cells of a grid instead. With `segments=`, the rows of each segment are compared
apart.

## Overlapping Polygons

The service areas overlap one another, which they're allowed to do, but the delivery districts
that the company plans its routes by should tile the city, with each street in one district. The
`toronto_districts` dataset has the districts, in UTM zone 17N (EPSG:32617), whose coordinates are
in metres. Four things went wrong with them: the Centre district was redrawn 200 m into the East
district, the boundary between the North and North-East districts was digitized twice and is 2 cm
off, the North-West district was loaded twice, and the Waterfront district stops 30 cm short of
the West district:

```{.python .cell-code}
districts = pb.load_dataset("toronto_districts", tbl_type="geopandas")

validation = (
    pb.Validate(data=districts, tbl_name="toronto_districts")
    .col_vals_geo_not_overlapping(columns="geometry")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Every district fails but West, which only touches its neighbours, and Waterfront, which doesn't
touch any: two polygons overlap when their interiors meet, so a shared edge or corner is fine (and
so is a gap, which [Polygons That Tile an Area](#polygons-that-tile-an-area) finds). The step report
gives the number of other districts that each failing one overlaps and the area of its largest
overlap, and the note lists the largest overlaps of two different polygons, each with a point inside
it, and counts the rows that are copies of another:

```{.python .cell-code}
validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

The copies of North-West overlap in their whole area of 25 km², and Centre and East in 1 km². The
sliver between North and North-East is only 100 m², which comes from a boundary digitized twice
rather than from two districts that claim the same streets. With `max_overlap=1000`, overlaps of up
to 1,000 m² pass:

```{.python .cell-code}
(
    pb.Validate(data=districts, tbl_name="toronto_districts")
    .col_vals_geo_not_overlapping(columns="geometry", max_overlap=1000)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Now North and North-East pass. The tolerance is an area in the units of the CRS, squared, so it's
in square degrees for geometries in longitude and latitude (and the note says so): project them
with `pre=` to give it in square metres. An invalid polygon is made valid before it's compared, and
a geometry that isn't a polygon or a multipolygon is treated as missing. On a DuckDB or PostGIS
table, the polygons are paired and compared in the database.

## Polygons That Tile an Area

Districts that don't overlap can still fail to fit together. GEOS's coverage operations, such as
simplifying the districts together for a web map or merging them into larger regions, need a valid
coverage: polygons that meet only along shared edges, with the same vertices on both sides of each
edge. Let's say the districts were redrawn without the copy of North-West and without the 200 m
overlap, but two faults are left: the Centre district has a vertex halfway along its east edge
that East doesn't have, and the North-East district was digitized 2 cm to the east of North, so
that its corner isn't one of East's vertices and there's a gap of 2 cm between it and North:

```{.python .cell-code}
districts_fixed = gpd.GeoDataFrame(
    {
        "district": ["West", "Centre", "East", "North-West", "North", "North-East"],
        "geometry": [
            shapely.box(620_000, 4_830_000, 625_000, 4_835_000),
            shapely.Polygon(
                [
                    (625_000, 4_830_000),
                    (630_000, 4_830_000),
                    (630_000, 4_832_500),
                    (630_000, 4_835_000),
                    (625_000, 4_835_000),
                ]
            ),
            shapely.box(630_000, 4_830_000, 635_000, 4_835_000),
            shapely.box(620_000, 4_835_000, 625_000, 4_840_000),
            shapely.box(625_000, 4_835_000, 630_000, 4_840_000),
            shapely.box(630_000.02, 4_835_000, 635_000, 4_840_000),
        ],
    },
    crs="EPSG:32617",
)

validation = (
    pb.Validate(data=districts_fixed, tbl_name="districts")
    .col_vals_geo_not_overlapping(columns="geometry")
    .col_vals_geo_coverage(columns="geometry")
    .col_vals_geo_coverage(columns="geometry", gap_width=1)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

No two districts overlap, so the first step passes, but the second fails Centre, East, and
North-East: Centre and East meet along an edge whose vertices aren't the same on both sides, and so
do East and North-East. The step report gives the length of each failing district's invalid edges,
and where they start:

```{.python .cell-code}
validation.get_step_report(i=2)
```

*\[Rich HTML output --- view on the documentation site\]*

The gap between North and North-East isn't checked by default. With `gap_width=1`, the edges that
border a gap narrower than 1 m are invalid too, so the third step fails North as well. The width
is in the units of the CRS, and it must be less than the width of the polygons (here, 5 km): with
a larger one, the results stop making sense, since a gap can go unfound, or the space around the
polygons can be taken for a gap. The copies of a polygon fail, with all of their edges invalid,
and a geometry that isn't a polygon or a multipolygon is treated as missing. To make the polygons a
valid coverage, clean them with shapely's `coverage_clean()` or DuckDB's `ST_CoverageClean()`,
which snap their vertices together and merge the narrow gaps into a neighbour. For polygons
digitized apart, whose vertices rarely match, see [Gaps Between Parcels](#gaps-between-parcels).

A DuckDB table (from DuckDB 1.5) or a PostGIS table (from PostGIS 3.4, built with GEOS 3.12) is
checked in the database. On an earlier version, or on another database, the distinct polygons are
collected and checked with shapely.

Back in the `toronto_districts` dataset, with its overlaps and its copy, the gap between West and
Waterfront is found in the same way:

```{.python .cell-code}
(
    pb.Validate(data=districts, tbl_name="toronto_districts")
    .col_vals_geo_not_overlapping(columns="geometry")
    .col_vals_geo_coverage(columns="geometry", gap_width=1)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The first step fails the same six districts as in
[Overlapping Polygons](#overlapping-polygons). The second fails all eight: the six that overlap,
whose edges can't be valid in a coverage, and West and Waterfront, along the 30 cm gap between
them:

## Gaps Between Parcels

Parcels from different surveys meet along edges whose vertices rarely match, since one parcel has
a vertex in the middle of an edge where its neighbour has none. Their edges are then invalid in a
coverage, so [`Validate.col_vals_geo_coverage()`](../../reference/Validate.col_vals_geo_coverage.md#pointblank.Validate.col_vals_geo_coverage) fails nearly
every parcel, and the gaps and overlaps that matter are lost among them. Here are six parcels of a
block, digitized apart, in metres. 3 Elm St has a vertex halfway up its west edge, and 2 Oak St one
in the middle of its south edge, which their neighbours don't have. Two of them have faults: 5 Elm
St was drawn 30 cm short of 3 Elm St, which leaves a gap between them, and 6 Oak St runs 1 m into 4
Oak St:

```{.python .cell-code}
from shapely.affinity import translate


def parcel(*corners):
    # A polygon with its corners in metres from a corner of the block
    return translate(shapely.Polygon(corners), 600_000, 4_830_000)


parcels = gpd.GeoDataFrame(
    {
        "parcel": ["1 Elm St", "3 Elm St", "5 Elm St", "2 Oak St", "4 Oak St", "6 Oak St"],
        "geometry": [
            parcel((0, 0), (30, 0), (30, 40), (0, 40)),
            parcel((30, 0), (60, 0), (60, 40), (30, 40), (30, 20)),
            parcel((60.3, 0), (90, 0), (90, 40), (60.3, 40)),
            parcel((0, 40), (15, 40), (30, 40), (30, 80), (0, 80)),
            parcel((30, 40), (60, 40), (60, 80), (30, 80)),
            parcel((59, 40), (90, 40), (90, 80), (59, 80)),
        ],
    },
    crs="EPSG:32617",
)

validation = (
    pb.Validate(data=parcels, tbl_name="parcels")
    .col_vals_geo_coverage(columns="geometry")
    .col_vals_geo_coverage(columns="geometry", gap_width=0.5, match_vertices=False)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The first step fails all six parcels, since each one meets a neighbour along an edge whose vertices
don't match. With `match_vertices=False`, the vertices don't have to match: a parcel fails when it
overlaps another (in more than a sliver), or when its boundary runs along a gap narrower than
`gap_width=` (here, 50 cm). So the second step fails only the two parcels on either side of the gap
and the two that overlap. The step report gives the largest overlap of each failing parcel or, if
it has none, its widest gap, and where it starts:

```{.python .cell-code}
validation.get_step_report(i=2)
```

*\[Rich HTML output --- view on the documentation site\]*

4 Oak St and 6 Oak St also border the end of the gap, but their overlap is what the reason gives,
being the larger fault. The gaps are found by closing the union of the parcels: the union is grown
by half of `gap_width=` and shrunk back, which fills every gap narrower than `gap_width=`, and what
was filled is a gap. So a gap is found whether or not parcels enclose it (this one opens onto the
street), `gap_width=` can be of any size, and a larger `gap_width=` never finds fewer gaps. Overlaps
and gaps narrower than the snapping distance (the diameter of the column's extent over
10`<sup>`{=html}8`</sup>`{=html}, about a micrometre here) are ignored, so an edge digitized twice, with float noise
between the two, passes.

Use the default, `match_vertices=True`, for polygons that GEOS's coverage operations will use, and
`match_vertices=False` for polygons digitized apart. Where only overlaps matter, and some can be
allowed, [`Validate.col_vals_geo_not_overlapping()`](../../reference/Validate.col_vals_geo_not_overlapping.md#pointblank.Validate.col_vals_geo_not_overlapping) has
a tolerance of an area (`max_overlap=`).

The `lisbon_parcels` dataset has 85 parcels in six blocks of Lisbon, in the Portuguese TM06
(EPSG:3763), whose coordinates are in metres. They were digitized apart, so their vertices don't
match from one strip of parcels to the next, and the default coverage check fails 84 of them. With
`match_vertices=False`, and with the checks of validity, of the area of use, and of slivers and
spikes (see [Dimensions, Slivers, and Spikes](#dimensions-slivers-and-spikes)), these steps find
each of their faults:

```{.python .cell-code}
lisbon = pb.load_dataset("lisbon_parcels", tbl_type="geopandas")

(
    pb.Validate(data=lisbon, tbl_name="lisbon_parcels")
    .col_vals_geo_valid(columns="geometry", crs_area=True)
    .col_vals_ge(columns=pb.geo.inscribed_radius("geometry"), value=1)
    .col_vals_ge(columns=pb.geo.clearance("geometry"), value=0.5)
    .col_vals_geo_coverage(columns="geometry", match_vertices=False, gap_width=1)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

P019 crosses itself and P077 has a hole outside its shell, so neither is valid, and P046 fails with
the reason `degrees`, since its coordinates were left in longitude and latitude. P030 is a sliver 40
cm wide, and P072 has a spike into the street (P046, a speck in degrees, fails both measures too).
The coverage step fails the four parcels around a gap 30 cm wide, and the three that overlap by up
to 1.5 m:

## Near Copies

The copy of North-West in the `toronto_districts` dataset was exact, so it was easy to find. A layer
that's loaded a second time through another CRS (say, saved in WGS 84 and projected back) has
coordinates that differ in their last digits, so it's a *near copy*:

```{.python .cell-code}
import pandas as pd

reloaded = districts_fixed.iloc[[3]].to_crs("EPSG:4326").to_crs("EPSG:32617")
districts_reloaded = pd.concat([districts_fixed, reloaded], ignore_index=True)

validation = (
    pb.Validate(data=districts_reloaded, tbl_name="districts")
    .col_vals_geo_not_stacked(columns="geometry")
    .col_vals_geo_not_stacked(columns="geometry", within=0.01)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The first step passes, since no two districts are at exactly the same location. With `within=0.01`,
two geometries are at the same location when every point of each is within 1 cm of the other (the
Hausdorff distance between them is no more than 1 cm), so the second step fails North-West and its
copy. [`Validate.col_vals_geo_not_overlapping()`](../../reference/Validate.col_vals_geo_not_overlapping.md#pointblank.Validate.col_vals_geo_not_overlapping) fails
them too, but as an overlap of 25 km², and a near copy of a line or a point has no area to overlap.
A polygon inside a much larger one overlaps it, but isn't near it, so the two checks find different
faults.

## Lines That Should Meet

Lines that should form a network, such as roads, rivers, or pipes, are often digitized one at a
time, with their ends placed by eye. A road that stops just short of the one that it should join
(an *undershoot*), or runs just past it (an *overshoot*), looks connected on a map, but a route
along the network can't pass through the gap. The `toronto_roads` dataset has some of the city's
roads, in the same CRS: Bay St, Church St, and Jarvis St meet King St and King St E at
T-junctions, King St E carries on from the end of King St, Queen St crosses Bay St, Yonge St, and
Church St, and Gardiner Expy crosses Sherbourne St on a bridge. Yonge St was digitized to stop 30 cm
short of King St, and Sherbourne St runs 20 cm past King St E:

```{.python .cell-code}
roads = pb.load_dataset("toronto_roads", tbl_type="geopandas")

validation = (
    pb.Validate(data=roads, tbl_name="toronto_roads")
    .col_vals_geo_not_dangling(columns="geometry", tolerance=1)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

An end of a line *dangles* when it doesn't touch any other line but is within `tolerance=` of one
(here, 1 m). An end that touches another line, at its end or anywhere along it, is connected, and an
end that's further than the tolerance from every line is a real dead end (such as the north ends of
the roads that run north), so only Yonge St and Sherbourne St fail. The step report gives where each
dangling end is, and how far it is from the nearest line:

```{.python .cell-code}
validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

Touching is exact, so an end that's off a line by a rounding error dangles too, as it should for a
network. The ends of a multiline are checked against its other parts as well as the other rows\'
lines; a closed line (a ring) has no ends; and the copies of a line touch each other, so their ends
never dangle. The tolerance is a distance in the units of the CRS, so for lines in longitude and
latitude it's in degrees (and the note says so). A geometry that isn't a line or a multiline is
treated as missing. To fix a dangle, snap the end to the line that it's near (and, at a T-junction,
add the end to that line as a vertex), or extend or trim its line to meet it.

## Unnoded Crossings

A road network is joined where its lines meet: a route can turn from one road onto another only at
a vertex that's on both. Two roads digitized one at a time can cross with no vertex where they
cross, and a road can end on another that has no vertex there. No end dangles, and each line is
valid on its own, but a route can't turn at either junction. In the Toronto roads, King St has
vertices where Bay St and Church St meet it, but Queen St was digitized with vertices where it
crosses Bay St and Yonge St and none where it crosses Church St, and King St E has no vertex where
Jarvis St ends on it. Gardiner Expy is on a bridge, so the `layer` of its row is 1, where the
others\' is 0:

```{.python .cell-code}
validation = (
    pb.Validate(data=roads, tbl_name="toronto_roads")
    .col_vals_geo_noded(columns="geometry")
    .col_vals_geo_noded(columns="geometry", pre=lambda df: df[df["layer"] == 0])
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

[`Validate.col_vals_geo_noded()`](../../reference/Validate.col_vals_geo_noded.md#pointblank.Validate.col_vals_geo_noded) checks each line against its own
vertices, so a row fails when another line meets it at a point that isn't one of them. A road on a
bridge and the road under it cross without meeting, but they fail since their lines cross, so
Gardiner Expy and Sherbourne St fail the first step. The second step leaves the bridge out with
`pre=`, and the step report gives where each failing line meets another:

```{.python .cell-code}
validation.get_step_report(i=2)
```

*\[Rich HTML output --- view on the documentation site\]*

Church St and Queen St cross with no vertex on either, so both fail. Queen St has a vertex where it
crosses Bay St, but Bay St has none, so Bay St fails too, while Queen St and Yonge St each have a
vertex where they cross, so Yonge St passes. Jarvis St ends on King St E, which fails, while Jarvis
St passes, since it meets King St E at its own end. These are the faults of the `toronto_roads`
dataset, with those of the check of dangling ends:

Two lines that share a stretch fail too, whatever their vertices, and so do the copies of a line.
The points where lines meet are compared exactly. To fix a crossing, add a vertex where the lines
meet, or split the lines there: shapely's `node()`, and `ST_Node()` in DuckDB (from 1.5) and
PostGIS, node a set of lines.

Each line is checked against itself as well. A line that loops across itself where it has no vertex
fails, and so does one that runs back over itself, while one that passes through one of its own
vertices passes, and so does a ring, which meets itself at its ends. Such lines are valid, so
[`Validate.col_vals_geo_valid()`](../../reference/Validate.col_vals_geo_valid.md#pointblank.Validate.col_vals_geo_valid) doesn't find them. The reason in
the step report says that a line crosses or overlaps itself, but only when it doesn't also meet
another line, whose reason comes first.

For a routing graph, whose edges join only at their nodes, `at="ends"` checks that the lines meet
only at their ends:

```{.python .cell-code}
(
    pb.Validate(data=roads, tbl_name="toronto_roads")
    .col_vals_geo_noded(columns="geometry", at="ends", pre=lambda df: df[df["layer"] == 0])
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

King St, Yonge St, and Sherbourne St fail as well now. Bay St and Church St meet King St at its
vertices, but in the middle of it, so it isn't split where they meet; Queen St isn't split where it
crosses Bay St and Yonge St, nor Yonge St where Queen St crosses it; and King St E meets Sherbourne
St at a vertex short of its end, since Sherbourne St runs past it. Jarvis St still passes, since it
meets King St E at one of its ends.

## Larger Networks

The `australia_roads` dataset has 433 rural roads between Castlemaine and Bendigo, in Victoria, in
GDA2020 / MGA zone 55 (EPSG:7855), each from one junction to the next. Midland Hwy crosses another
road on a bridge (its `layer` is 1). With the checks of
[Checking Geometries](#checking-geometries) and
[Dimensions, Slivers, and Spikes](#dimensions-slivers-and-spikes), these steps find its faults:

```{.python .cell-code}
rural_roads = pb.load_dataset("australia_roads", tbl_type="geopandas")

(
    pb.Validate(data=rural_roads, tbl_name="australia_roads")
    .col_vals_geo_not_dangling(columns="geometry", tolerance=10)
    .col_vals_geo_noded(columns="geometry", pre=lambda df: df[df["layer"] == 0])
    .col_vals_geo_valid(columns="geometry")
    .col_vals_geo_type(columns="geometry", types="LineString", dims="xy")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Seven ends dangle. Two roads stop 4 m short of a junction, and two run 3 m past one. The other
three are at four sections of School Rd that are in GDA94 rather than GDA2020, 1.57 m from where
they should be: the two ends of those sections, and the end of Sedgwick Rd, which met School Rd
before it moved. The other roads that met those sections now cross them with no vertex, which
makes four of the seven crossings that the second step finds. The others are two crossroads with
no vertex, and Mandurang Rd, which was digitized twice, so that its two copies cross. One section
of School Rd has no length, which isn't a valid line, and the nine sections of Myrtle Creek Rd have
Z values:

The `china_rail_lines` dataset has the 126 sections of 13 high-speed lines in China, in CGCS2000
(EPSG:4490), from station to station. The sections of a line should meet only at their ends, and
those of two lines at a station that they share:

```{.python .cell-code}
rail_lines = pb.load_dataset("china_rail_lines", tbl_type="geopandas")

(
    pb.Validate(data=rail_lines, tbl_name="china_rail_lines")
    .col_vals_geo_not_dangling(columns="geometry", tolerance=0.01)
    .col_vals_geo_noded(columns="geometry", at="ends")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The coordinates are in degrees, so `tolerance=0.01` is about 1 km. Three ends dangle: a section that
starts 466 m short of Xi'an North, and the two sections that meet at Changchun West, 80 cm apart,
since one of them is in WGS 84, which is about 0.8 m from CGCS2000 there. Five sections meet another
away from their ends: Zaozhuang--Suzhou East runs through Xuzhou East, where another line starts;
Changzhou North--Wuxi East was loaded twice, so its two copies share their whole length; and two
lines cross at Zhengzhou East with no vertex there:

## Isolated Points

A point far from all the others is often a fault that no check of the row alone finds: a customer
geocoded to a town of the same name in another country, or coordinates in the wrong columns that
still land on land. The depots are all near one another, in Ontario and Québec, so a depot with no
other depot within 2 degrees of it is one to look at:

```{.python .cell-code}
validation = (
    pb.Validate(data=depots, tbl_name="depots")
    .col_vals_geo_not_isolated(columns=point, max_distance=2)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

[`Validate.col_vals_geo_not_isolated()`](../../reference/Validate.col_vals_geo_not_isolated.md#pointblank.Validate.col_vals_geo_not_isolated) fails a row when
fewer than `min_rows=` other rows (by default, 1) have a point within `max_distance=` of its point.
Five depots fail: North Bay, whose latitude is past the pole, Rouyn-Noranda, at (0, 0), Kingston and
Sherbrooke, with their coordinates swapped, and London, whose longitude lost its minus sign. The
note lists where the failing points are, with the country that each one is in, so London's point is
in China and the swapped points are in Antarctica. The step report gives the number of rows near
each one:

```{.python .cell-code}
validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

Burlington passes, though its point is in Vermont: it's within a degree of Saint-Jean-sur-Richelieu,
so a point placed in the wrong town isn't found when that town is near the other rows. The distance
is a trade-off: a smaller one finds more faults, but also fails the depots that are far from the
others for good reason (with `max_distance=1`, Saguenay, 1.6 degrees from Québec, fails too). It's
in the units of the CRS, so it's in degrees here.

Rows at the same location count as each other's neighbours, so two rows at one point far from the
others both pass, which is why the step goes well with
[`Validate.col_vals_geo_not_stacked()`](../../reference/Validate.col_vals_geo_not_stacked.md#pointblank.Validate.col_vals_geo_not_stacked). With a higher
`min_rows=`, a row needs that many other rows near it, which finds small clusters far from the rest:

```{.python .cell-code}
(
    pb.Validate(data=depots, tbl_name="depots")
    .col_vals_geo_not_isolated(columns=point, max_distance=2, min_rows=3)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Windsor (with only Sarnia near it) and Saguenay (with Québec and Lévis) fail as well. The points
are compared by a join in the table's own backend, which puts them in the cells of a grid rather
than comparing each pair, so the step takes about as long as a group-by of the table, even on
millions of rows. A [`geo.point()`](../../reference/geo.point.md#pointblank.geo.point) needs nothing installed and is checked
on every backend.

The `german_wind_turbines` dataset has 503 wind turbines in Germany and in its part of the North
Sea, in ETRS89 / UTM zone 32N (EPSG:25832), whose coordinates are in metres. So the distances are
in metres too: a turbine with no other within 20 km is one to look at, and two within 5 m of each
other are likely the same turbine:

```{.python .cell-code}
turbines = pb.load_dataset("german_wind_turbines", tbl_type="geopandas")

(
    pb.Validate(data=turbines, tbl_name="german_wind_turbines")
    .col_vals_geo_valid(columns="geometry", crs_area=True)
    .col_vals_geo_not_stacked(columns="geometry", within=5)
    .col_vals_geo_not_isolated(columns="geometry", max_distance=20_000)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Four turbines are outside the area of use of the CRS, with the reason `crs_area` since their
coordinates aren't in degrees: WT0141, whose easting and northing are swapped, and WT0218 to WT0220,
whose coordinates are in Gauss--Krüger zone 3, another CRS in metres. One turbine was registered
twice, and another has a second record 2 m away, so the second step fails both rows of each. Only
two turbines are isolated: WT0141, and WT0491, which is far out in the North Sea, past Germany's
exclusive economic zone. The three turbines in Gauss--Krüger coordinates are near one another, so
they pass, which is why a check of isolated points goes well with a check of the area of use:

The geometries can be lines and polygons too, compared by the distance between their closest parts,
so two parcels that share an edge are at a distance of 0. The `lisbon_parcels` dataset has 85 land
parcels of Lisbon, in the Portuguese TM06 (EPSG:3763), in metres:

```{.python .cell-code}
parcels = pb.load_dataset("lisbon_parcels")

(
    pb.Validate(data=parcels, tbl_name="lisbon_parcels")
    .col_vals_geo_not_isolated(columns="geometry", max_distance=1, format="wkt")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Only P046 fails: its vertices are in longitude and latitude, which puts it more than 100 km from the
other parcels. The geometries that aren't points are paired by a spatial index rather than by the
grid, and those of a DuckDB or PostGIS table are compared in the database.

# In Polars

A Polars table can hold geometries as WKB, in a `Binary` column, or as WKT, in a `String` column
(checked with `format="wkt"`). Polars 2 reads the geometry column of a GeoParquet file as WKB with
its CRS, so `pl.read_parquet("zones.parquet")` gives the same results as the GeoDataFrame, and
[`Validate.col_geo_crs_match()`](../../reference/Validate.col_geo_crs_match.md#pointblank.Validate.col_geo_crs_match) finds the CRS.

The steps also check the native geometry types of [GeoPolars](https://github.com/geopolars/geopolars)
(e.g., `PointXY` and `PolygonXY`), which needs Polars 2. Here, the depots are given a column of
points in WGS 84:

```python
import geopolars as gp

depots_gp = depots.with_columns(location=gp.point("lon", "lat", crs="EPSG:4326"))

(
    pb.Validate(data=depots_gp, tbl_name="depots")
    .col_vals_geo_valid(columns="location")
    .col_vals_geo_in_region(columns="location", region="CA")
    .col_geo_crs_match(columns="location", crs="EPSG:4326")
    .interrogate()
)
```

The first two steps fail the same rows as those of [`geo.point()`](../../reference/geo.point.md#pointblank.geo.point) in
[Checking Coordinates](#checking-coordinates), and the third step passes. The geometries are
decoded with GeoPolars and checked with shapely, so both need to be installed (shapely with the
`geo` extra). The data extracts and the sundered data keep the column's native type and its CRS.

# In the Database

The same steps work on a database table through Ibis, and run in the database when it has spatial
functions, so that the geometries aren't collected. Let's load the zones in DuckDB, with its
`spatial` extension:

```{.python .cell-code}
import ibis

con = ibis.duckdb.connect()
con.load_extension("spatial")

con.raw_sql(
    """
    CREATE VIEW zones AS
    SELECT * REPLACE (CAST(geometry AS GEOMETRY) AS geometry)
    FROM read_parquet('zones.parquet')
    """
)
zones_db = con.table("zones")
```

DuckDB reads the geometry column of a GeoParquet file with its CRS in its type (as
`GEOMETRY('EPSG:4326')`, say), which Ibis can't read at present. The view casts the column to a
plain `GEOMETRY`, which Ibis reads. (The same table comes from
`pb.load_dataset("service_zones", tbl_type="duckdb")`, whose `GEOMETRY` column has no CRS either.)
Then the steps are the same as before:

```{.python .cell-code}
(
    pb.Validate(data=zones_db, tbl_name="zones")
    .col_vals_geo_valid(columns="geometry")
    .col_vals_geo_type(columns="geometry", types=["Polygon", "MultiPolygon"])
    .col_vals_ge(columns=pb.geo.n_points("geometry"), value=5)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The results match the ones from the GeoDataFrame. The view's cast drops the CRS, so check the CRS
on the file itself, as in [Checking the CRS](#checking-the-crs). The depots\' points are checked in
the database too:

```{.python .cell-code}
depots_db = con.create_table("depots", depots)

(
    pb.Validate(data=depots_db, tbl_name="depots")
    .col_vals_geo_valid(columns=point)
    .col_vals_geo_in_region(columns=point, region="CA")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

A region in each row, the land, and the checks across rows run in the database too: the regions
are sent to the database as the cells of a grid, and the rows are joined to them (or to each other)
there. A PostGIS table works in the same way, and its `geometry` and `geography` columns keep their
CRS (their SRID). The steps on another database table collect the distinct points (or
geometries) and check them in memory, but for those of
[`Validate.col_vals_geo_not_isolated()`](../../reference/Validate.col_vals_geo_not_isolated.md#pointblank.Validate.col_vals_geo_not_isolated) on a
[`geo.point()`](../../reference/geo.point.md#pointblank.geo.point), whose join runs in any backend.

## BigQuery

A BigQuery `GEOGRAPHY` column is checked in BigQuery too, but a geography isn't a geometry: its
edges are geodesics (the shortest paths on the sphere) rather than straight lines in longitude and
latitude, and BigQuery lacks some of the functions that DuckDB and PostGIS have. So some steps
check a `GEOGRAPHY` in their own way, and say so in a note:

* [`Validate.col_vals_geo_valid()`](../../reference/Validate.col_vals_geo_valid.md#pointblank.Validate.col_vals_geo_valid) checks only for empty
  geographies and those at (0, 0). BigQuery removes the self-intersections of a geography when it
  makes one, and orients its rings itself, and its edges can't jump across the antimeridian, so a
  `GEOGRAPHY` is always valid.
* [`Validate.col_vals_geo_in_region()`](../../reference/Validate.col_vals_geo_in_region.md#pointblank.Validate.col_vals_geo_in_region) checks the geographies
  against the region with the region's edges cut into pieces of at most 0.1°, so that they follow
  the region's own edges, which are straight in longitude and latitude. BigQuery takes a polygon to
  be the smaller of the two parts of the Earth that its rings enclose, so a region of about half
  the Earth or more can't be checked (the step fails with an evaluation error). Only the points are
  checked with their coordinates swapped or their signs changed.
* [`Validate.col_vals_geo_precision()`](../../reference/Validate.col_vals_geo_precision.md#pointblank.Validate.col_vals_geo_precision) reads the coordinates
  from each geography's WKT, rounded to 9 decimals, since BigQuery may not give back exactly the
  coordinates it was given. A `min_decimals=` above 9 can't pass.
* A geodesic measure (with `geodesic=True`) is BigQuery's own `ST_AREA()` or `ST_LENGTH()` (and
  `ST_PERIMETER()`), which measure on a sphere, within about 1% of the WGS 84 ellipsoid. A planar
  area or length (in degrees), [`geo.inscribed_radius()`](../../reference/geo.inscribed_radius.md#pointblank.geo.inscribed_radius), and
  [`geo.clearance()`](../../reference/geo.clearance.md#pointblank.geo.clearance) are computed with shapely.
* The checks across rows read the distinct geographies as WKB and check them with shapely, as they
  do for a database without spatial functions.

Wherever shapely checks a geography, it takes the edges to be straight in longitude and latitude,
which differs from BigQuery's geodesics for long edges. A `GEOGRAPHY` has no Z or M, so
[`Validate.col_vals_geo_type()`](../../reference/Validate.col_vals_geo_type.md#pointblank.Validate.col_vals_geo_type) finds only XY geographies.

`<i class="callout-icon"></i>`{=html}

Note

The steps on BigQuery are tested by compiling their SQL for BigQuery, and haven't been run against
a BigQuery database at present.

# In PySpark

A PySpark DataFrame can hold geometries as WKB, in a `binary` column (as Spark reads the geometry
column of a GeoParquet file), or as WKT, in a `string` column (checked with `format="wkt"`). The
steps check them on the executors, so the geometries aren't collected to the driver:

```python
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
zones_spark = spark.read.parquet("zones.parquet")

(
    pb.Validate(data=zones_spark, tbl_name="zones")
    .col_vals_geo_valid(columns="geometry")
    .col_vals_geo_type(columns="geometry", types=["Polygon", "MultiPolygon"])
    .col_vals_geo_not_overlapping(columns="geometry")
    .interrogate()
)
```

The steps fail the same rows as they do on the GeoDataFrame. Spark doesn't read the file's CRS, so
check the CRS on the file itself, as in [Checking the CRS](#checking-the-crs). Here's what runs
where:

* **The checks of each row**, which are those of
  [`Validate.col_vals_geo_valid()`](../../reference/Validate.col_vals_geo_valid.md#pointblank.Validate.col_vals_geo_valid),
  [`Validate.col_vals_geo_type()`](../../reference/Validate.col_vals_geo_type.md#pointblank.Validate.col_vals_geo_type),
  [`Validate.col_vals_geo_in_region()`](../../reference/Validate.col_vals_geo_in_region.md#pointblank.Validate.col_vals_geo_in_region) (with a region in each
  row too), [`Validate.col_vals_geo_precision()`](../../reference/Validate.col_vals_geo_precision.md#pointblank.Validate.col_vals_geo_precision), and the
  measures of `pb.geo`, decode the geometries and check them with shapely in pandas UDFs, a batch
  of rows at a time. So do the x and y of the points of
  [`Validate.col_vals_geo_not_stacked()`](../../reference/Validate.col_vals_geo_not_stacked.md#pointblank.Validate.col_vals_geo_not_stacked),
  [`Validate.col_vals_geo_speed()`](../../reference/Validate.col_vals_geo_speed.md#pointblank.Validate.col_vals_geo_speed), and
  [`Validate.col_vals_geo_not_isolated()`](../../reference/Validate.col_vals_geo_not_isolated.md#pointblank.Validate.col_vals_geo_not_isolated), whose checks then
  run in Spark, as they do for a [`geo.point()`](../../reference/geo.point.md#pointblank.geo.point).
* **The checks across rows**, which are those of
  [`Validate.col_vals_geo_not_overlapping()`](../../reference/Validate.col_vals_geo_not_overlapping.md#pointblank.Validate.col_vals_geo_not_overlapping),
  [`Validate.col_vals_geo_not_dangling()`](../../reference/Validate.col_vals_geo_not_dangling.md#pointblank.Validate.col_vals_geo_not_dangling),
  [`Validate.col_vals_geo_noded()`](../../reference/Validate.col_vals_geo_noded.md#pointblank.Validate.col_vals_geo_noded), and the near copies and the
  isolated geometries other than points, put the distinct geometries in groups of those near each
  other, by a grid join of their bounds in Spark. Each group is checked with shapely in a pandas
  UDF, with every geometry that its own geometries\' results depend on.
* **The coverage** of [`Validate.col_vals_geo_coverage()`](../../reference/Validate.col_vals_geo_coverage.md#pointblank.Validate.col_vals_geo_coverage) is of
  all the polygons at once, so its distinct polygons are collected and checked on the driver.

Only the counts of each step and the few examples of its note come back to the driver otherwise.

The executors need shapely (2.1.1 or later) and pointblank installed in their Python environment, as
the driver does, since the UDFs call pointblank's own functions. If shapely is missing there, the
interrogation stops with an error that says so. A Spark Connect session takes the slower path of a
database table without spatial functions, with the distinct geometries collected.

# In YAML and CI

The helpers of `pb.geo` are written in YAML as they are in Python, and a YAML configuration can use
them (and any region but a table) without `allow_python=True`. Here are the checks of the zones,
on the GeoParquet file (`tbl: service_zones` with `df_library: geopandas` would load the dataset in
the same way, as a GeoDataFrame in its CRS):

```{.python .cell-code}
yaml_config = """
tbl: zones.parquet
tbl_name: zones
steps:
  - col_vals_geo_valid:
      columns: geometry
  - col_vals_geo_type:
      columns: geometry
      types: [Polygon, MultiPolygon]
  - col_vals_ge:
      columns: pb.geo.n_points("geometry")
      value: 5
  - col_geo_crs_match:
      columns: geometry
      crs: EPSG:4326
"""

with open("zones.yaml", "w") as f:
    f.write(yaml_config)

pb.yaml_interrogate("zones.yaml")
```

*\[Rich HTML output --- view on the documentation site\]*

The checks of the depots\' points are written the same way, with the point as the column:

```yaml
steps:
  - col_vals_geo_valid:
      columns: pb.geo.point(lon="lon", lat="lat")
  - col_vals_geo_in_region:
      columns: pb.geo.point(lon="lon", lat="lat")
      region: CA
```

A bounding box is written as a list (`region: [-95.2, 41.6, -57.1, 62.6]`), and a polygon as WKT,
as GeoJSON, or as the path of a `.geojson` file. The land is `region: land`, and a country in each
row is `region: pb.col("country")`, neither of which needs `allow_python=True`; a region in each
row from a `ref_table=` needs the table, so it's written in Python.

In a CI job, or before the zones are published, `pb run` interrogates the configuration, and with
`--fail-on any` it exits with an error when any step has a failing test unit:

```bash
pb run zones.yaml --fail-on any
```

So a zone that's invalid, or a layer saved in the wrong CRS, stops the job before it reaches the
maps and the routing that use it.

# Not Yet Supported

These aren't supported at present:

* points that must be at sea, such as ships\' positions (the land's coasts have a margin, so a ship
  in a harbour is on land);
* the native GeoArrow types (such as GeoPolars\' `PointXY`) in a PyArrow table, which can be
  converted to WKB first, or read into Polars with GeoPolars.

For a check that needs the geometries of other rows, the
[`Validate.specially()`](../../reference/Validate.specially.md#pointblank.Validate.specially) method can run a function of your own on the table.
