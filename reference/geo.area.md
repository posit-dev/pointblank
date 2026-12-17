# geo.area()

Get the area of each geometry of a column, as the column of a validation step.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/geo.py#L248-L377)

```python
geo.area(
    column,
    *,
    format=None,
    geodesic=False,
)
```

Given to the `columns=` argument of a comparison method (e.g.,
[`Validate.col_vals_gt()`](Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt) or
[`Validate.col_vals_between()`](Validate.col_vals_between.md#pointblank.Validate.col_vals_between)),
`pb.geo.area("geometry")` makes the step check the area of each row's geometry: that every
parcel has some area, say, or that none is implausibly large. A point or a line has an area of
0\.

The area is in the units of the column's CRS, squared: square metres for most projected CRSs,
but square degrees for a geographic one (such as WGS 84), which aren't the same size
everywhere. The step's note says so when the CRS is geographic. For areas in square metres,
project the geometries first (e.g., with `to_crs()` in a `pre=` function), or use
`geodesic=True`.

With `geodesic=True`, the area of geometries in longitude and latitude is measured on the
ellipsoid of their CRS, in square metres, with each edge taken as the shortest path between
its two points (a geodesic). A column with no CRS is taken to be in WGS 84, and the step's note
says so; a column in a projected CRS is an error. A geometry with a coordinate out of the range
of longitudes and latitudes has no area. Geodesic areas are measured with pyproj in memory, and
by the database for a DuckDB table (on the WGS 84 ellipsoid) or a PostGIS one (as a
`geography`).

The measure is computed from the geometries of the column when the step is interrogated, and
the step checks it as a numeric column. A missing geometry has no measure, and neither does an
empty one or one that can't be decoded: they pass or fail as `na_pass=` says, and the step's
note says how many there were. Geometry columns in memory are measured with shapely
(`pip install "pointblank[geo]"`), and the geometry column of a DuckDB or PostGIS table in the
database.

The step is shown as `area(geometry)` in the reports, or `area(geometry, geodesic)`.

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
  - Whether to measure the area on the ellipsoid, in square metres, for geometries in
    longitude and latitude. The default, `False`, gives it in the units of the column's CRS.

:::

## Returns

::: {.definition-list}

* `GeoArea`
  - The areas, for the `columns=` argument of a comparison method.

:::

## Examples

Here's a table of parcels, with their outlines as WKT text in metres. One of them is a
sliver, with almost no area:

```{.python .cell-code}
import pointblank as pb
import polars as pl

parcels = pl.DataFrame(
    {
        "parcel": ["A", "B", "C"],
        "outline": [
            "POLYGON ((0 0, 40 0, 40 25, 0 25, 0 0))",
            "POLYGON ((40 0, 70 0, 70 30, 40 30, 40 0))",
            "POLYGON ((0 25, 40 25, 40 25.1, 0 25.1, 0 25))",
        ],
    }
)
```

Let's check that each parcel has an area of at least 100 square metres:

```{.python .cell-code}
validation = (
    pb.Validate(data=parcels)
    .col_vals_ge(columns=pb.geo.area("outline", format="wkt"), value=100)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The sliver, with an area of 4 square metres, is the one row that fails.

Fields mapped from a GPS are in longitude and latitude, where a square degree isn't a fixed
area. Here are three fields near Cambridge, England:

```{.python .cell-code}
fields = pl.DataFrame(
    {
        "field": ["Long Meadow", "Brook Field", "Paddock"],
        "outline": [
            "POLYGON ((0.1 52.2, 0.103 52.2, 0.103 52.202, 0.1 52.202, 0.1 52.2))",
            "POLYGON ((0.103 52.2, 0.106 52.2, 0.106 52.201, 0.103 52.201, 0.103 52.2))",
            "POLYGON ((0.106 52.2, 0.107 52.2, 0.107 52.201, 0.106 52.201, 0.106 52.2))",
        ],
    }
)
```

With `geodesic=True`, their areas are in square metres. Let's check that each field is at
least a hectare (10,000 square metres):

```{.python .cell-code}
validation = (
    pb.Validate(data=fields)
    .col_vals_ge(
        columns=pb.geo.area("outline", format="wkt", geodesic=True), value=10_000
    )
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The paddock, at about 7,600 square metres, fails. The outlines are WKT text with no CRS, so
the step's note says that they were taken to be in WGS 84.
