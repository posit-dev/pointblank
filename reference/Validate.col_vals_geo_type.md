# Validate.col\_vals\_geo\_type()

Validate whether geometries are of the given types.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L19112-L19340)

```python
Validate.col_vals_geo_type(
    columns,
    types,
    dims=None,
    format=None,
    na_pass=False,
    pre=None,
    segments=None,
    thresholds=None,
    actions=None,
    brief=None,
    active=True,
    dimension=None,
)
```

The `col_vals_geo_type()` validation method checks that the type of each geometry of a
column is one of `types=`: that a column of parcels holds only polygons, say, or that a
column of stores holds only points. Each row is a test unit. The types are
`"Point"`, `"LineString"`, `"Polygon"`, `"MultiPoint"`, `"MultiLineString"`,
`"MultiPolygon"`, and `"GeometryCollection"`, in any case. A type doesn't include its multi
type: list both `"Polygon"` and `"MultiPolygon"` when both are allowed, as they often are
(a country with islands is a multipolygon).

With `dims=`, each geometry must have those dimensions too: `"xy"` for 2D geometries,
`"xyz"` for ones with a Z (a height), `"xym"` for ones with an M (a measure, such as the
distance along a route), and `"xyzm"` for both. Without it, the step's note says when every
geometry with Z has Z values of 0 only, since that's most often a 2D geometry that was
written as 3D (by a GPS export or a CAD drawing, say), which some tools reject and others
handle differently from a 2D one.

An empty geometry, or a value that can't be decoded as one, is treated as missing, so it
passes or fails as `na_pass=` says. The step's note says how many geometries have each
type that isn't allowed, and how many have other dimensions than `dims=`.

Geometry columns in memory are checked with shapely (`pip install "pointblank[geo]"`).
The geometry column of a DuckDB or PostGIS table is checked in the database (with
`ST_GeometryType()`), and its binary or text columns have their distinct values decoded
and checked.

## Parameters

::: {.definition-list}

* `columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals`
  - A single column or a list of columns to validate. Can also use
    [`col()`](col.md#pointblank.col) with column selectors to specify one or more columns. If
    multiple columns are supplied or resolved, there will be a separate validation step
    generated for each column. A geometry column is a GeoPandas `GeoSeries`, a column of
    WKB (binary) or GeoArrow values, a column of WKT text (with `format="wkt"`), or the
    spatial type of a DuckDB or PostGIS table.
* `types: str | list[str]`
  - The allowed type, or a list of them (e.g., `["Polygon", "MultiPolygon"]`).
* `dims: Literal["xy", "xyz", "xym", "xyzm"] | None = None`
  - The dimensions that each geometry must have: `"xy"`, `"xyz"`, `"xym"`, or `"xyzm"`
    (in any case). The default, `None`, allows any.
* `format: str | None = None`
  - How the geometries of a column of text or binary values are written: `"wkt"` for
    text (which is required, since a text column isn't taken to hold geometries
    otherwise) or `"wkb"` for binary values. The default, `None`, finds the format from
    the column's type.
* `na_pass: bool = False`
  - Should a missing value pass? An empty geometry, or a value that can't be decoded as
    one, is treated as missing. The default is `False`.
* `pre: Callable | None = None`
  - An optional preprocessing function or lambda to apply to the data table during
    interrogation. This function should take a table as input and return a modified table.
* `segments: SegmentSpec | None = None`
  - An optional directive on segmentation, which serves to split a validation step into
    multiple (one step per segment). Can be a single column name, a tuple that specifies a
    column name and its corresponding values to segment on, or a combination of both
    (provided as a list).
* `thresholds: int | float | bool | tuple | dict | Thresholds | None = None`
  - Set threshold failure levels for reporting and reacting to exceedences of the levels.
    The thresholds are set at the step level and will override any global thresholds set in
    `Validate(thresholds=...)`. The default is `None`, which means that no thresholds will
    be set locally and global thresholds (if any) will take effect.
* `actions: Actions | None = None`
  - Optional actions to take when the validation step meets or exceeds any set threshold
    levels. If provided, the [`Actions`](Actions.md#pointblank.Actions) class should be used to
    define the actions.
* `brief: str | bool | None = None`
  - An optional brief description of the validation step that will be displayed in the
    reporting table. You can use the templating elements like `"{step}"` to insert
    the step number, or `"{auto}"` to include an automatically generated brief. If `True`
    the entire brief will be automatically generated. If `None` (the default) then there
    won't be a brief.
* `active: bool | Callable = True`
  - A boolean value or callable that determines whether the validation step should be
    active. Using `False` will make the validation step inactive (still reporting its
    presence and keeping indexes for the steps unchanged). A callable can also be
    provided; it will receive the data table as its single argument and must return a
    boolean value. The callable is evaluated *before* any `pre=` processing.
* `dimension: str | None = None`
  - An optional data quality dimension to categorize this validation step for health
    scoring. One of `"completeness"`, `"validity"`, `"uniqueness"`, `"consistency"`,
    `"timeliness"`, or `"volume"` (or any custom string). If `None` (the default), the
    dimension is `"validity"`. This label appears in the validation report and feeds the
    overall and per-dimension health scores.

:::

## Returns

::: {.definition-list}

* `Validate`
  - The [Validate](Validate.md#pointblank.Validate) object with the added validation step.

:::

## Raises

::: {.definition-list}

* `ValueError`
  - If `types=` is empty or has a type that isn't one of the geometry types, if `dims=`
    isn't `None`, `"xy"`, `"xyz"`, `"xym"`, or `"xyzm"`, if `format=` isn't `None`,
    `"wkt"`, or `"wkb"`, or if a column is a
    [`geo.point()`](geo.point.md#pointblank.geo.point), which is always a point.

:::

## Examples

For the examples here, we'll use a small table of parks, with their outlines as WKT text.
One of them was drawn as a line instead of a polygon.

```{.python .cell-code}
import pointblank as pb
import polars as pl

parks = pl.DataFrame(
    {
        "park": ["Riverside", "Harbour Islands", "Hilltop"],
        "outline": [
            "POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))",
            "MULTIPOLYGON (((5 5, 6 5, 6 6, 5 5)), ((7 7, 8 7, 8 8, 7 7)))",
            "LINESTRING (3 3, 4 3, 4 4, 3 4)",
        ],
    }
)
```

Let's validate that each outline is a polygon or a multipolygon:

```{.python .cell-code}
validation = (
    pb.Validate(data=parks)
    .col_vals_geo_type(
        columns="outline", types=["Polygon", "MultiPolygon"], format="wkt"
    )
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The Hilltop park fails, and the step's note says that its outline is a LineString. With
`types="Polygon"` alone, the Harbour Islands park would fail too.

Next, a table of survey plots, two of which came from a GPS export that wrote each corner
with a height of 0. Let's validate that each plot is a 2D polygon, with `dims="xy"`:

```{.python .cell-code}
plots = pl.DataFrame(
    {
        "plot": ["A", "B", "C"],
        "boundary": [
            "POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0))",
            "POLYGON Z ((5 0 0, 9 0 0, 9 4 0, 5 4 0, 5 0 0))",
            "POLYGON Z ((10 0 0, 14 0 0, 14 4 0, 10 4 0, 10 0 0))",
        ],
    }
)

validation = (
    pb.Validate(data=plots)
    .col_vals_geo_type(columns="boundary", types="Polygon", dims="xy", format="wkt")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Plots B and C fail, and the note says that they're XYZ. Without `dims=`, all three plots
would pass, but the note would say that every Z value of the geometries with Z is 0, which
is the sign of 2D geometries written as 3D.
