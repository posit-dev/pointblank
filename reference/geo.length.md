# geo.length()

Get the length of each geometry of a column, as the column of a validation step.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/geo.py#L321-L404)

```python
geo.length(
    column,
    *,
    format=None,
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
says so when the CRS is geographic; project the geometries first (e.g., with `to_crs()` in a
`pre=` function) to get lengths in metres.

The measure is computed from the geometries of the column when the step is interrogated, and
the step checks it as a numeric column. A missing geometry has no measure, and neither does an
empty one or one that can't be decoded: they pass or fail as `na_pass=` says, and the step's
note says how many there were. Geometry columns in memory are measured with shapely
(`pip install "pointblank[geo]"`), and the geometry column of a DuckDB or PostGIS table in the
database.

The step is shown as `length(route)` in the reports.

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
