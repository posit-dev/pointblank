# geo.length()

Get the length of each geometry of a column, as the column of a validation step.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/geo.py#L380-L511)

```python
geo.length(
    column,
    *,
    format=None,
    geodesic=False,
)
```

Given to the `columns=` argument of a comparison method (e.g.,
[`Validate.col_vals_between()`](Validate.col_vals_between.md#pointblank.Validate.col_vals_between)),
`pb.geo.length("route")` makes the step check the length of each row's geometry: that no road
segment is longer than it can be, say. The length of a polygon is its perimeter, and a point
has a length of 0 (as shapely has it, and as `ST_Length()` and `ST_Perimeter()` together give
in a database).

The length is in the units of the column's CRS: metres for most projected CRSs, but degrees
for a geographic one (such as WGS 84), which aren't the same length everywhere. The step's note
says so when the CRS is geographic. For lengths in metres, project the geometries first (e.g.,
with `to_crs()` in a `pre=` function), or use `geodesic=True`.

With `geodesic=True`, the length of geometries in longitude and latitude is measured on the
ellipsoid of their CRS, in metres, with each segment taken as the shortest path between its
two points (a geodesic). A column with no CRS is taken to be in WGS 84, and the step's note
says so; a column in a projected CRS is an error. A geometry with a coordinate out of the range
of longitudes and latitudes has no length. Geodesic lengths are measured with pyproj in memory,
and by the database for a DuckDB table (on the WGS 84 ellipsoid) or a PostGIS one (as a
`geography`).

The measure is computed from the geometries of the column when the step is interrogated, and
the step checks it as a numeric column. A missing geometry has no measure, and neither does an
empty one or one that can't be decoded: they pass or fail as `na_pass=` says, and the step's
note says how many there were. Geometry columns in memory are measured with shapely
(`pip install "pointblank[geo]"`), and the geometry column of a DuckDB or PostGIS table in the
database.

The step is shown as `length(route)` in the reports, or `length(route, geodesic)`.

## Parameters

::: {.definition-list}

* `column: str`
  - The name of the geometry column: a GeoPandas `GeoSeries`, a column of WKB (binary) or
    GeoArrow values, a column of WKT text (with `format="wkt"`), or the spatial type of a
    DuckDB or PostGIS table.
* `format: str | None = None`
  - How the geometries of a column of text or binary values are written: `"wkt"` for text
    (which is required, since a text column isn't taken to hold geometries otherwise) or
    `"wkb"` for binary values. The default, `None`, finds the format from the column's type.
* `geodesic: bool = False`
  - Whether to measure the length on the ellipsoid, in metres, for geometries in longitude and
    latitude. The default, `False`, gives it in the units of the column's CRS.

:::

## Returns

::: {.definition-list}

* `GeoLength`
  - The lengths, for the `columns=` argument of a comparison method.

:::

## Examples

Here's a table of road segments, with their routes as WKT text in metres:

```{.python .cell-code}
import pointblank as pb
import polars as pl

roads = pl.DataFrame(
    {
        "segment": [1, 2, 3],
        "route": [
            "LINESTRING (0 0, 300 400)",
            "LINESTRING (300 400, 300 900, 600 900)",
            "LINESTRING (600 900, 600 900.5)",
        ],
    }
)
```

Let's check that each segment is between 1 and 1,000 metres long:

```{.python .cell-code}
validation = (
    pb.Validate(data=roads)
    .col_vals_between(columns=pb.geo.length("route", format="wkt"), left=1, right=1000)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The first segment is 500 metres long and the second 800, but the last, at half a metre, is
too short.

Routes recorded by a GPS are in longitude and latitude. Here are three stages of a walk in
the Lake District, as a GeoPandas `GeoDataFrame` in WGS 84:

```{.python .cell-code}
import geopandas as gpd
import shapely

stages = gpd.GeoDataFrame(
    {
        "stage": [1, 2, 3],
        "route": [
            shapely.LineString([(-3.21, 54.45), (-3.20, 54.46), (-3.18, 54.47)]),
            shapely.LineString([(-3.18, 54.47), (-3.05, 54.55), (-2.95, 54.60)]),
            shapely.LineString([(-2.95, 54.60), (-2.95, 54.601)]),
        ],
    },
    geometry="route",
    crs="EPSG:4326",
)
```

With `geodesic=True`, their lengths are in metres. Let's check that no stage is longer than
10 km:

```{.python .cell-code}
validation = (
    pb.Validate(data=stages)
    .col_vals_le(columns=pb.geo.length("route", geodesic=True), value=10_000)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The second stage, at about 20.8 km, fails. The first is about 3 km long, and the last about
110 metres.
