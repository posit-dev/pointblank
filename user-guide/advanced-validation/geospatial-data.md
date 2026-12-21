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
  point has other rows\' points near it (so that a point geocoded far from the others is found)

The checks of points made from two numeric columns need nothing installed. Geometries in memory,
and regions other than bounding boxes, need shapely, which comes with pyproj in the `geo` extra
(`pip install "pointblank[geo]"`).

# The Data

Let's make the data of a delivery company with depots in Ontario and Québec. The `depots` table has
the latitude and longitude of each depot, as two numeric columns. A few of them have problems:
two depots have their latitude and longitude swapped (Kingston and Sherbrooke), one has lost the
minus sign of its longitude (London), one is at (0, 0) (Rouyn-Noranda, whose location was missing),
one has a latitude of 91 (North Bay), and one was placed in Burlington, Vermont, rather than
Burlington, Ontario.

```{.python .cell-code}
import pointblank as pb
import polars as pl

depots = pl.DataFrame(
    [
        ("D01", "Toronto", 43.653, -79.383),
        ("D02", "Mississauga", 43.589, -79.644),
        ("D03", "Brampton", 43.731, -79.762),
        ("D04", "Markham", 43.857, -79.337),
        ("D05", "Vaughan", 43.837, -79.508),
        ("D06", "Oshawa", 43.897, -78.866),
        ("D07", "Hamilton", 43.256, -79.869),
        ("D08", "Burlington", 44.476, -73.212),
        ("D09", "St. Catharines", 43.159, -79.247),
        ("D10", "Kitchener", 43.452, -80.493),
        ("D11", "Waterloo", 43.465, -80.522),
        ("D12", "Guelph", 43.545, -80.248),
        ("D13", "London", 42.984, 81.246),
        ("D14", "Sarnia", 42.975, -82.404),
        ("D15", "Windsor", 42.317, -83.036),
        ("D16", "Barrie", 44.389, -79.690),
        ("D17", "Peterborough", 44.304, -78.320),
        ("D18", "Kingston", -76.486, 44.231),
        ("D19", "Belleville", 44.162, -77.383),
        ("D20", "Ottawa", 45.421, -75.697),
        ("D21", "Oakville", 43.467, -79.687),
        ("D22", "North Bay", 91.309, -79.461),
        ("D23", "Cambridge", 43.360, -80.312),
        ("D24", "Ajax", 43.851, -79.020),
        ("D25", "Montréal", 45.502, -73.567),
        ("D26", "Laval", 45.606, -73.712),
        ("D27", "Longueuil", 45.531, -73.518),
        ("D28", "Terrebonne", 45.700, -73.647),
        ("D29", "Saint-Jérôme", 45.780, -74.003),
        ("D30", "Saint-Jean-sur-Richelieu", 45.307, -73.262),
        ("D31", "Gatineau", 45.477, -75.701),
        ("D32", "Québec", 46.813, -71.208),
        ("D33", "Lévis", 46.803, -71.178),
        ("D34", "Trois-Rivières", 46.343, -72.543),
        ("D35", "Drummondville", 45.884, -72.484),
        ("D36", "Sherbrooke", -71.893, 45.404),
        ("D37", "Granby", 45.400, -72.733),
        ("D38", "Saguenay", 48.428, -71.068),
        ("D39", "Brossard", 45.458, -73.466),
        ("D40", "Rouyn-Noranda", 0.0, 0.0),
    ],
    schema=["depot", "city", "lat", "lon"],
    orient="row",
)

pb.preview(depots)
```

*\[Rich HTML output --- view on the documentation site\]*

The `zones` table has the company's service areas, as a GeoPandas `GeoDataFrame` whose geometries
are in WGS 84 (longitude and latitude, in degrees). Most of the areas are drawn around a city, and
four of them have problems: the outline of the Kingston zone crosses itself (it's a bow tie), the
Mauricie zone is empty, the Estrie zone is a `GeometryCollection` of a polygon and a stray line,
and the Saguenay zone was only roughed in as a triangle.

```{.python .cell-code}
import geopandas as gpd
import shapely


def area_around(lon, lat, radius):
    # A polygon of 16 sides around a point
    return shapely.Point(lon, lat).buffer(radius, quad_segs=4)


zones = gpd.GeoDataFrame(
    {
        "zone": [
            "Toronto", "Hamilton-Niagara", "Waterloo", "Southwest", "Central", "Kingston",
            "Ottawa", "Montréal", "Mauricie", "Québec", "Estrie", "Saguenay",
        ],
        "geometry": [
            area_around(-79.45, 43.75, 0.6),
            area_around(-79.55, 43.2, 0.4),
            area_around(-80.4, 43.5, 0.3),
            shapely.Polygon(
                [(-83.3, 42.1), (-81.0, 42.6), (-81.0, 43.2), (-82.6, 43.2), (-83.3, 42.5)]
            ),
            area_around(-79.0, 44.35, 0.8),
            shapely.Polygon([(-77.6, 44.0), (-76.3, 44.4), (-76.3, 44.0), (-77.6, 44.4)]),
            area_around(-75.4, 45.3, 0.7),
            area_around(-73.6, 45.6, 0.5),
            shapely.Polygon(),
            area_around(-71.2, 46.8, 0.3),
            shapely.GeometryCollection(
                [area_around(-72.3, 45.5, 0.6), shapely.LineString([(-72.3, 45.5), (-71.5, 45.3)])]
            ),
            shapely.Polygon([(-71.4, 48.2), (-70.7, 48.2), (-71.05, 48.7)]),
        ],
    },
    crs="EPSG:4326",
)

pb.preview(zones)
```

*\[Rich HTML output --- view on the documentation site\]*

The preview, the reports, and the data extracts show a geometry as its WKT (well-known text), cut
short when it's long. The zones are also saved as a GeoParquet file, which keeps the geometries and
their CRS:

```{.python .cell-code}
zones.to_parquet("zones.parquet")
```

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
ring is counted), and the empty zone has none.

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
zone, and a depot outside its own zone is a fault even when it's inside another. Let's redraw the
three zones that were left out, and give each depot the zone that it serves. Two of the zones are
wrong: Gatineau was put in the Montréal zone with the rest of Québec's depots, though it's across
the river from Ottawa, and Rouyn-Noranda's zone, Abitibi, hasn't been drawn yet:

```{.python .cell-code}
zones_fixed = zones.copy()
redrawn = {
    "Kingston": area_around(-76.9, 44.2, 0.6),
    "Mauricie": area_around(-72.6, 46.4, 0.4),
    "Estrie": area_around(-72.3, 45.5, 0.6),
}
for zone, geometry in redrawn.items():
    zones_fixed.loc[zones_fixed["zone"] == zone, "geometry"] = geometry

served_by = {
    "Toronto": ["Toronto", "Mississauga", "Brampton", "Markham", "Vaughan", "Oakville"],
    "Hamilton-Niagara": ["Hamilton", "Burlington", "St. Catharines"],
    "Waterloo": ["Kitchener", "Waterloo", "Guelph", "Cambridge"],
    "Southwest": ["London", "Sarnia", "Windsor"],
    "Central": ["Oshawa", "Barrie", "Peterborough", "North Bay", "Ajax"],
    "Kingston": ["Kingston", "Belleville"],
    "Ottawa": ["Ottawa"],
    "Montréal": [
        "Montréal", "Laval", "Longueuil", "Terrebonne", "Saint-Jérôme",
        "Saint-Jean-sur-Richelieu", "Gatineau", "Brossard",
    ],
    "Mauricie": ["Trois-Rivières"],
    "Québec": ["Québec", "Lévis"],
    "Estrie": ["Drummondville", "Sherbrooke", "Granby"],
    "Saguenay": ["Saguenay"],
    "Abitibi": ["Rouyn-Noranda"],
}
zone_of = {city: zone for zone, cities in served_by.items() for city in cities}
depots_zoned = depots.with_columns(zone=pl.col("city").replace_strict(zone_of))

validation = (
    pb.Validate(data=depots_zoned, tbl_name="depots")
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

With no `ref_table=`, the values of the column are country codes, and each row is checked against
the bundled boundary of its own country. The company also ships parcels abroad, and its `shipments`
table has the city of each address, the country that the customer gave, and the location that a
geocoder found for the address:

```{.python .cell-code}
shipments = pl.DataFrame(
    [
        ("S01", "Toronto", "CA", 43.653, -79.383),
        ("S02", "Chicago", "US", 41.878, -87.630),
        ("S03", "Paris", "FRA", 48.857, 2.352),
        ("S04", "Paris", "FR", 33.661, -95.556),
        ("S05", "London", "GB", 42.984, -81.246),
        ("S06", "Berlin", "de", 52.520, 13.405),
        ("S07", "Sydney", "AU", 33.869, 151.209),
        ("S08", "Tokyo", "JP", 35.690, 139.692),
        ("S09", "Manchester", "UK", 53.481, -2.243),
        ("S10", "Cayenne", "GF", 4.938, -52.335),
        ("S11", "Lyon", None, 45.764, 4.836),
        ("S12", "São Paulo", "BR", -46.633, -23.551),
    ],
    schema=["shipment", "city", "country", "lat", "lon"],
    orient="row",
)

validation = (
    pb.Validate(data=shipments, tbl_name="shipments")
    .col_vals_geo_in_region(columns=point, region=pb.col("country"))
    .interrogate()
)

validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

Two addresses were matched to a town of the same name in another country: the Paris in France to
Paris, Texas, and the London in England to London, Ontario. Each is a valid point, on land, and in
a country that the table has, so only the row's own country finds the fault. For the rows outside
their country, the note gives the country that was given and the one that the point is in
(`1 given FR is in US and 1 given GB is in CA`). The Sydney address lost the minus sign of its
latitude, and São Paulo's coordinates are swapped, which the note counts too.

A code can be alpha-2 or alpha-3 (`FRA`), in any case (`de`), and a territory that the bundled
boundaries draw as part of another country, such as French Guiana (`GF`), is checked against that
country's boundary. A code with no boundary fails its row: `UK` isn't an ISO code (Britain's is
`GB`), so Manchester fails with the reason `region: no boundary for 'UK'`, and the note lists such
codes. A missing code is a missing value, so Lyon fails (or passes with `na_pass=True`).

## On Land

When a table has no column of countries, `region="land"` checks that each location is on land: in
any country, with the same margin of about 5 km along the coasts. It's for locations that can't be
at sea, such as addresses, stores, and weather stations:

```{.python .cell-code}
(
    pb.Validate(data=shipments, tbl_name="shipments")
    .col_vals_geo_in_region(columns=point, region="land")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Only Sydney and São Paulo fail, both of them at sea, and the note says that one would be on land
with its coordinates swapped and the other with the sign of a coordinate changed. Paris, Texas, and
London, Ontario, are on land, so a check of land finds lost signs and swapped coordinates, which
often put a point at sea, and not a point in the wrong country. Lakes are land, since the
countries\' boundaries cover them (a point in Lake Superior passes), but an inland sea that no
country covers, such as the Caspian Sea, isn't. The land is built once in a session, the first
time it's used.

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

# Checks Across Rows

The checks so far look at one row at a time. Some faults are only seen between rows: two polygons
that should tile an area but overlap, or leave a gap between them; a polygon loaded twice, the
second time a little off; a road that stops just short of the one it should join, or crosses
another with no junction; or a point far from all the others. Each row is still a test unit, which
fails when it overlaps another row, when its edges don't fit with its neighbours\', when too many
rows are near it, when one of its ends dangles, when it crosses another line away from a vertex, or
when too few rows are near it, so a row's result depends on the other rows. The steps first find
the pairs of rows that are near each other (with a spatial index in memory, by their bounds in
DuckDB, and with the column's spatial index in PostGIS), so that a table with many thousands of
rows doesn't have each row compared to every other one; the check of isolated points puts the
points in the cells of a grid instead. With `segments=`, the rows of each segment are compared
apart.

## Overlapping Polygons

The service areas overlap one another, which they're allowed to do, but the delivery districts
that the company plans its routes by should tile the city, with each street in one district. Here
are the districts, in UTM zone 17N (EPSG:32617), whose coordinates are in metres. Three things went
wrong with them: the Centre district was redrawn 200 m into the East district, the boundary
between the North and North-East districts was digitized twice and is 2 cm off, and the North-West
district was loaded twice:

```{.python .cell-code}
districts = gpd.GeoDataFrame(
    {
        "district": ["West", "Centre", "East", "North-West", "North", "North-East", "North-West"],
        "geometry": [
            shapely.box(620_000, 4_830_000, 625_000, 4_835_000),
            shapely.box(625_000, 4_830_000, 630_200, 4_835_000),
            shapely.box(630_000, 4_830_000, 635_000, 4_835_000),
            shapely.box(620_000, 4_835_000, 625_000, 4_840_000),
            shapely.box(625_000, 4_835_000, 630_000, 4_840_000),
            shapely.box(629_999.98, 4_835_000, 635_000, 4_840_000),
            shapely.box(620_000, 4_835_000, 625_000, 4_840_000),
        ],
    },
    crs="EPSG:32617",
)

validation = (
    pb.Validate(data=districts, tbl_name="districts")
    .col_vals_geo_not_overlapping(columns="geometry")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Every district fails but West, which only touches its neighbours: two polygons overlap when their
interiors meet, so a shared edge or corner is fine. The step report gives the number of other
districts that each failing one overlaps and the area of its largest overlap, and the note lists
the largest overlaps of two different polygons, each with a point inside it, and counts the rows
that are copies of another:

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
    pb.Validate(data=districts, tbl_name="districts")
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
being the larger fault. The gaps are
found by closing the union of the parcels: the union is grown by half of `gap_width=` and shrunk
back, which fills every gap narrower than `gap_width=`, and what was filled is a gap. So a gap is
found whether or not parcels enclose it (this one opens onto the street), `gap_width=` can be of
any size, and a larger `gap_width=` never finds fewer gaps. Overlaps and gaps narrower than the
snapping distance (the diameter of the column's extent over 10`<sup>`{=html}8`</sup>`{=html}, about a micrometre
here) are ignored, so an edge digitized twice, with float noise between the two, passes.

Use the default, `match_vertices=True`, for polygons that GEOS's coverage operations will use, and
`match_vertices=False` for polygons digitized apart. Where only overlaps matter, and some can be
allowed, [`Validate.col_vals_geo_not_overlapping()`](../../reference/Validate.col_vals_geo_not_overlapping.md#pointblank.Validate.col_vals_geo_not_overlapping) has
a tolerance of an area (`max_overlap=`).

## Near Copies

The copy of North-West in the first districts table was exact, so it was easy to find. A layer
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
along the network can't pass through the gap. Here are some of the city's roads, in the same CRS:
Bay St meets King St at a T-junction, King St E carries on from the end of King St, and Sherbourne
St meets King St E. Church St was digitized to stop 30 cm short of King St, and Jarvis St runs
20 cm past King St E:

```{.python .cell-code}
roads = gpd.GeoDataFrame(
    {
        "road": ["King St", "Bay St", "Church St", "King St E", "Jarvis St", "Sherbourne St"],
        "geometry": [
            shapely.LineString([(625_000, 4_832_000), (630_000, 4_832_000)]),
            shapely.LineString([(627_000, 4_832_000), (627_000, 4_834_000)]),
            shapely.LineString([(628_500, 4_832_000.3), (628_500, 4_834_000)]),
            shapely.LineString([(630_000, 4_832_000), (633_000, 4_832_000)]),
            shapely.LineString([(631_500, 4_834_000), (631_500, 4_831_999.8)]),
            shapely.LineString([(632_500, 4_832_000), (632_500, 4_830_500)]),
        ],
    },
    crs="EPSG:32617",
)

validation = (
    pb.Validate(data=roads, tbl_name="roads")
    .col_vals_geo_not_dangling(columns="geometry", tolerance=1)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

An end of a line *dangles* when it doesn't touch any other line but is within `tolerance=` of one
(here, 1 m). An end that touches another line, at its end or anywhere along it, is connected, and
an end that's further than the tolerance from every line is a real dead end (the far ends of Bay
St and Sherbourne St), so only Church St and Jarvis St fail. The step report gives where each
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
valid on its own, but a route can't turn at either junction. Here are the roads again, with the
dangles fixed and Queen St added. King St now has vertices where Bay St and Church St meet it, but
Queen St was digitized with a vertex where it crosses Bay St and none where it crosses Church St,
and King St E has no vertex where Jarvis St ends on it:

```{.python .cell-code}
streets = gpd.GeoDataFrame(
    {
        "road": ["King St", "Bay St", "Church St", "King St E", "Jarvis St", "Queen St"],
        "geometry": [
            shapely.LineString(
                [
                    (625_000, 4_832_000),
                    (627_000, 4_832_000),
                    (628_500, 4_832_000),
                    (630_000, 4_832_000),
                ]
            ),
            shapely.LineString([(627_000, 4_832_000), (627_000, 4_834_000)]),
            shapely.LineString([(628_500, 4_832_000), (628_500, 4_834_000)]),
            shapely.LineString([(630_000, 4_832_000), (633_000, 4_832_000)]),
            shapely.LineString([(631_500, 4_834_000), (631_500, 4_832_000)]),
            shapely.LineString([(626_000, 4_833_000), (627_000, 4_833_000), (630_000, 4_833_000)]),
        ],
    },
    crs="EPSG:32617",
)

validation = (
    pb.Validate(data=streets, tbl_name="streets")
    .col_vals_geo_noded(columns="geometry")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

[`Validate.col_vals_geo_noded()`](../../reference/Validate.col_vals_geo_noded.md#pointblank.Validate.col_vals_geo_noded) checks each line against its own
vertices, so a row fails when another line meets it at a point that isn't one of them. Church St and
Queen St cross with no vertex on either, so both fail. Queen St has a vertex where it crosses Bay
St, but Bay St has none, so Bay St fails too. Jarvis St ends on King St E, which fails, while Jarvis
St passes, since it meets King St E at its own end. The step report gives where each failing line
meets another:

```{.python .cell-code}
validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

Two lines that share a stretch fail too, whatever their vertices, and so do the copies of a line.
The points where lines meet are compared exactly. To fix a crossing, add a vertex where the lines
meet, or split the lines there: shapely's `node()`, and `ST_Node()` in DuckDB (from 1.5) and
PostGIS, node a set of lines. A road on a bridge and the road under it cross without meeting, but
fail since their lines cross, so leave the bridges and tunnels out with `pre=` (e.g., on a column
that gives the level of each road, `pre=lambda df: df[df["layer"] == 0]`).

For a routing graph, whose edges join only at their nodes, `at="ends"` checks that the lines meet
only at their ends:

```{.python .cell-code}
(
    pb.Validate(data=streets, tbl_name="streets")
    .col_vals_geo_noded(columns="geometry", at="ends")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

King St and Queen St fail as well now. Bay St and Church St meet King St at its vertices, but in the
middle of it, so it isn't split where they meet, and Queen St isn't split where it crosses Bay St.
Jarvis St still passes, since it meets King St E at one of its ends.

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
on every backend. A geometry that isn't a point is treated as missing.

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
plain `GEOMETRY`, which Ibis reads. Then the steps are the same as before:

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
CRS (their SRID). The steps on another database table, or on a PySpark DataFrame, collect the
distinct points (or geometries) and check them in memory, but for those of
[`Validate.col_vals_geo_not_isolated()`](../../reference/Validate.col_vals_geo_not_isolated.md#pointblank.Validate.col_vals_geo_not_isolated) on a
[`geo.point()`](../../reference/geo.point.md#pointblank.geo.point), whose join runs in any backend.

# In YAML and CI

The helpers of `pb.geo` are written in YAML as they are in Python, and a YAML configuration can use
them (and any region but a table) without `allow_python=True`. Here are the checks of the zones,
on the GeoParquet file:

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

* isolated geometries other than points, such as a polygon far from all the others;
* lines that cross themselves, which are valid (shapely's `is_simple()` finds them);
* points that must be at sea, such as ships\' positions (the land's coasts have a margin, so a ship
  in a harbour is on land);
* the native GeoArrow types (such as GeoPolars\' `PointXY`) in a PyArrow table, which can be
  converted to WKB first, or read into Polars with GeoPolars.

For a check that needs the geometries of other rows, the
[`Validate.specially()`](../../reference/Validate.specially.md#pointblank.Validate.specially) method can run a function of your own on the table.
