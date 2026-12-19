# geo.clearance()

Get the minimum clearance of each geometry of a column, as the column of a validation step.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/geo.py#L867-L957)

```python
geo.clearance(
    column,
    *,
    format=None,
)
```

Given to the `columns=` argument of a comparison method (e.g.,
[`Validate.col_vals_ge()`](Validate.col_vals_ge.md#pointblank.Validate.col_vals_ge)), `pb.geo.clearance("outline")`
makes the step check the minimum clearance of each row's geometry: the smallest distance that
a vertex can be moved before the geometry becomes invalid, which is about the shortest
distance between a vertex and another vertex or edge that it isn't next to. Spikes (a vertex
far out on a thin wedge), near-duplicate vertices, and slivers all give a small clearance,
which a validity check doesn't catch, and which can make a geometry invalid once its
coordinates are rounded (e.g., when it's written to a file with fewer decimals).

A geometry of a single point has no clearance, so it passes or fails as `na_pass=` says, and
the step's note says how many there were. The clearance is in the units of the column's CRS:
metres for most projected CRSs, but degrees for a geographic one (such as WGS 84), and the
step's note says so. For clearances in metres, project the geometries first (e.g., with
`to_crs()` in a `pre=` function).

The measure is computed from the geometries of the column when the step is interrogated, and
the step checks it as a numeric column. A missing geometry has no measure, and neither does an
empty one or one that can't be decoded: they pass or fail as `na_pass=` says, and the step's
note says how many there were. Geometry columns in memory are measured with shapely
(`pip install "pointblank[geo]"`), and the geometry column of a PostGIS table in the database
(with `ST_MinimumClearance()`). DuckDB has no such function, so the distinct geometries of a
DuckDB table are measured with shapely, and the measures joined back to the table.

The step is shown as `clearance(outline)` in the reports.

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

* `GeoClearance`
  - The minimum clearances, for the `columns=` argument of a comparison method.

:::

## Examples

Here's a table of building footprints, with their outlines as WKT text in metres. The second
has a spike, from a vertex digitized 10 metres out, and the third a vertex 1 millimetre from
a corner:

```{.python .cell-code}
import pointblank as pb
import polars as pl

buildings = pl.DataFrame(
    {
        "building": ["depot", "office", "shed"],
        "outline": [
            "POLYGON ((20 0, 30 0, 30 10, 20 10, 20 0))",
            "POLYGON ((0 0, 10 0, 10 10, 5.01 10, 5 20, 4.99 10, 0 10, 0 0))",
            "POLYGON ((40 0, 50 0, 50 0.001, 50 10, 40 10, 40 0))",
        ],
    }
)
```

Let's check that each footprint has a clearance of at least 10 centimetres:

```{.python .cell-code}
validation = (
    pb.Validate(data=buildings)
    .col_vals_ge(columns=pb.geo.clearance("outline", format="wkt"), value=0.1)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The depot's square has a clearance of 10 metres and passes. The office's spike is 2
centimetres wide at its base and the shed's extra vertex is 1 millimetre from the corner, so
both fail, though each is a valid polygon.
