# Validate.col\_vals\_geo\_type()

Validate whether geometries are of the given types.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L19492-L19702)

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

Geometry columns in memory are checked with shapely (`pip install "pointblank[geo]"`). The
geometry column of a DuckDB, PostGIS, or BigQuery table is checked in the database (with
`ST_GeometryType()`), and its binary or text columns have their distinct values decoded and
checked. A BigQuery `GEOGRAPHY` has no Z or M.

## Parameters

::: {.definition-list}

* `columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals`
  - A single column or a list of columns to validate. Can also use
    [`col()`](col.md#pointblank.col) with column selectors to specify one or more columns. If
    multiple columns are supplied or resolved, there will be a separate validation step
    generated for each column. A geometry column is a GeoPandas `GeoSeries`, a column of
    WKB (binary) or GeoArrow values, a column of WKT text (with `format="wkt"`), or the
    spatial type of a DuckDB, PostGIS, or BigQuery table.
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

For the first example, we'll use the `service_zones` dataset, of 12 service zones in
Ontario and Québec, with their polygons as WKT text in the `geometry` column. Let's
validate that each zone is a polygon or a multipolygon:

```{.python .cell-code}
import pointblank as pb

service_zones = pb.load_dataset(dataset="service_zones")

validation = (
    pb.Validate(data=service_zones)
    .col_vals_geo_type(
        columns="geometry", types=["Polygon", "MultiPolygon"], format="wkt"
    )
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Two zones fail. The Estrie zone is a `GeometryCollection` of a polygon and a stray line,
and the step's note says so. The Mauricie zone is empty, and an empty geometry fails like
a missing value.

Next, the `australia_roads` dataset, of 433 rural roads in Victoria as lines. The 9
sections of Myrtle Creek Rd came from an export that wrote each vertex with a height of 0.
Let's validate that each road is a 2D line, with `dims="xy"`:

```{.python .cell-code}
australia_roads = pb.load_dataset(dataset="australia_roads")

validation = (
    pb.Validate(data=australia_roads)
    .col_vals_geo_type(
        columns="geometry", types="LineString", dims="xy", format="wkt"
    )
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The sections of Myrtle Creek Rd fail, and the note says that they're XYZ. Without
`dims=`, every road would pass, but the note would say that every Z value of the
geometries with Z is 0, which is the sign of 2D geometries written as 3D.
