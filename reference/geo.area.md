# geo.area()

Get the area of each geometry of a column, as the column of a validation step.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/geo.py#L235-L318)

```python
geo.area(
    column,
    *,
    format=None,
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
everywhere. The step's note says so when the CRS is geographic; project the geometries first
(e.g., with `to_crs()` in a `pre=` function) to get areas in metres.

The measure is computed from the geometries of the column when the step is interrogated, and
the step checks it as a numeric column. A missing geometry has no measure, and neither does an
empty one or one that can't be decoded: they pass or fail as `na_pass=` says, and the step's
note says how many there were. Geometry columns in memory are measured with shapely
(`pip install "pointblank[geo]"`), and the geometry column of a DuckDB or PostGIS table in the
database.

The step is shown as `area(geometry)` in the reports.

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
