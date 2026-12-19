# geo.inscribed\_radius()

Get the radius of the largest circle inside each polygon of a column, as the column of a validation step.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/geo.py#L771-L864)

```python
geo.inscribed_radius(
    column,
    *,
    format=None,
)
```

Given to the `columns=` argument of a comparison method (e.g.,
[`Validate.col_vals_ge()`](Validate.col_vals_ge.md#pointblank.Validate.col_vals_ge)),
`pb.geo.inscribed_radius("outline")` makes the step check how wide each row's polygon is at
its widest: the radius of the largest circle that fits inside it. A sliver (a thin polygon
left between two shapes that should meet) has a radius of half its width, however long it
is, so a minimum radius finds slivers that a minimum area misses. The radius of a
multipolygon is that of its widest part. A geometry that isn't a polygon or a multipolygon has
no inscribed radius, so it passes or fails as `na_pass=` says, and the step's note says how
many there were.

The radius is found to within a thousandth of the width or height of the polygon's bounds
(as shapely's `maximum_inscribed_circle()` and the database's `ST_MaximumInscribedCircle()`
find it), so compare it with a minimum that isn't too close to the radius of a good polygon.
It's in the units of the column's CRS: metres for most projected CRSs, but degrees for a
geographic one (such as WGS 84), and the step's note says so. For radii in metres, project the
geometries first (e.g., with `to_crs()` in a `pre=` function).

The measure is computed from the geometries of the column when the step is interrogated, and
the step checks it as a numeric column. A missing geometry has no measure, and neither does an
empty one or one that can't be decoded: they pass or fail as `na_pass=` says, and the step's
note says how many there were. Geometry columns in memory are measured with shapely
(`pip install "pointblank[geo]"`), and the geometry column of a DuckDB or PostGIS table in the
database (DuckDB 1.2, which has no `ST_MaximumInscribedCircle()`, has its distinct geometries
measured with shapely).

The step is shown as `inscribed_radius(outline)` in the reports.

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

:::

## Returns

::: {.definition-list}

* `GeoInscribedRadius`
  - The inscribed radii, for the `columns=` argument of a comparison method.

:::

## Examples

Here's a table of delivery zones, with their outlines as WKT text in metres. The third zone is
a sliver, 200 metres long but only 1 metre wide, left where two zones should have met:

```{.python .cell-code}
import pointblank as pb
import polars as pl

zones = pl.DataFrame(
    {
        "zone": ["north", "south", "gap"],
        "outline": [
            "POLYGON ((0 0, 100 0, 100 60, 0 60, 0 0))",
            "POLYGON ((100 0, 140 0, 140 40, 100 40, 100 0))",
            "POLYGON ((0 60, 200 60, 200 61, 0 61, 0 60))",
        ],
    }
)
```

Let's check that each zone is at least 10 metres wide, as an inscribed radius of at least 5
metres:

```{.python .cell-code}
validation = (
    pb.Validate(data=zones)
    .col_vals_ge(columns=pb.geo.inscribed_radius("outline", format="wkt"), value=5)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The north zone has a radius of 30 metres and the south zone 20, while the sliver, with a
radius of half a metre, fails. Its area of 200 square metres would pass a check of a
minimum area of 100.
