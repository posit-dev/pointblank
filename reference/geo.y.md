# geo.y()

Get the y coordinate (the latitude) of each point of a column, as the column of a validation step.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/geo.py#L690-L768)

```python
geo.y(
    column,
    *,
    format=None,
)
```

Given to the `columns=` argument of a comparison method (e.g.,
[`Validate.col_vals_between()`](Validate.col_vals_between.md#pointblank.Validate.col_vals_between)), `pb.geo.y("site")`
makes the step check the y coordinate of each row's point, which in a geographic CRS (such as
WGS 84) is its latitude. A geometry that isn't a point has no y coordinate, so it passes or
fails as `na_pass=` says, and the step's note says how many there were.

For the points of two numeric columns, check the latitude column itself. To check that points
are in an area, [`Validate.col_vals_geo_in_region()`](Validate.col_vals_geo_in_region.md#pointblank.Validate.col_vals_geo_in_region)
checks both coordinates at once, and says which points have them swapped.

The measure is computed from the geometries of the column when the step is interrogated, and
the step checks it as a numeric column. A missing geometry has no measure, and neither does an
empty one or one that can't be decoded: they pass or fail as `na_pass=` says, and the step's
note says how many there were. Geometry columns in memory are measured with shapely
(`pip install "pointblank[geo]"`), and the geometry column of a DuckDB or PostGIS table in the
database.

The step is shown as `y(site)` in the reports.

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

* `GeoY`
  - The y coordinates, for the `columns=` argument of a comparison method.

:::

## Examples

Here's a table of weather stations in Norway, with their sites as WKT points of longitude and
latitude:

```{.python .cell-code}
import pointblank as pb
import polars as pl

stations = pl.DataFrame(
    {
        "station": ["Oslo", "Bergen", "Tromsø"],
        "site": ["POINT (10.75 59.91)", "POINT (5.32 60.39)", "POINT (18.96 96.65)"],
    }
)
```

Let's check that each station's latitude is between 57 and 72 degrees north:

```{.python .cell-code}
validation = (
    pb.Validate(data=stations)
    .col_vals_between(columns=pb.geo.y("site", format="wkt"), left=57, right=72)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The Tromsø station fails, with a latitude of 96.65 that's a typo for 69.65.
