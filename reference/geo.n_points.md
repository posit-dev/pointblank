# geo.n\_points()

Get the number of points of each geometry of a column, as the column of a validation step.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/geo.py#L514-L591)

```python
geo.n_points(
    column,
    *,
    format=None,
)
```

Given to the `columns=` argument of a comparison method (e.g.,
[`Validate.col_vals_le()`](Validate.col_vals_le.md#pointblank.Validate.col_vals_le)), `pb.geo.n_points("outline")`
makes the step check the number of points (vertices) of each row's geometry: that no outline
is too detailed to draw quickly, say, or that a route has at least two points. The points are
counted as shapely's `get_num_coordinates()` and the database's `ST_NPoints()` count them, so
the point that closes a ring is counted (a square has 5).

The measure is computed from the geometries of the column when the step is interrogated, and
the step checks it as a numeric column. A missing geometry has no measure, and neither does an
empty one or one that can't be decoded: they pass or fail as `na_pass=` says, and the step's
note says how many there were. Geometry columns in memory are measured with shapely
(`pip install "pointblank[geo]"`), and the geometry column of a DuckDB or PostGIS table in the
database.

The step is shown as `n_points(outline)` in the reports.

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

* `GeoNPoints`
  - The numbers of points, for the `columns=` argument of a comparison method.

:::

## Examples

Here's a table of zones, with their outlines as WKT text:

```{.python .cell-code}
import pointblank as pb
import polars as pl

zones = pl.DataFrame(
    {
        "zone": ["north", "south"],
        "outline": [
            "POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0))",
            "POLYGON ((0 -4, 1 -5, 2 -4.5, 3 -5, 4 -4, 4 0, 0 0, 0 -4))",
        ],
    }
)
```

Let's check that no outline has more than 6 points:

```{.python .cell-code}
validation = (
    pb.Validate(data=zones)
    .col_vals_le(columns=pb.geo.n_points("outline", format="wkt"), value=6)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The north zone's square has 5 points (with the one that closes it), and passes, while the
south zone's outline has 8, and fails.
