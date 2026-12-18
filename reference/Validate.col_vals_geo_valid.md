# Validate.col\_vals\_geo\_valid()

Validate whether geometries (or points) are valid.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L18731-L18944)

```python
Validate.col_vals_geo_valid(
    columns,
    allow_empty=False,
    allow_null_island=False,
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

The `col_vals_geo_valid()` validation method checks that each geometry of a column can be
decoded, is valid, and isn't empty, and that it isn't at (0, 0). A geometry is valid if
it's valid in the sense of the OGC Simple Features standard, as `shapely.is_valid()` and
the database's `ST_IsValid()` say: a polygon with a ring that crosses itself, for example,
isn't. In a geographic CRS (such as WGS 84), the coordinates must also be in
\[-180, 180\] for the longitude and \[-90, 90\] for the latitude. Each row is a test unit.

The column can also be a point made from two numeric columns with
[`geo.point()`](geo.point.md#pointblank.geo.point), whose coordinates are always checked for their
range and for (0, 0). A point at exactly (0, 0) (in the Gulf of Guinea, and nicknamed
Null Island) is very often a missing location that was filled with zeros.

## Parameters

::: {.definition-list}

* `columns: str | list[str] | GeoPoint | Column | ColumnSelector | ColumnSelectorNarwhals`
  - A single column or a list of columns to validate. Can also use
    [`col()`](col.md#pointblank.col) with column selectors to specify one or more columns, or
    [`geo.point()`](geo.point.md#pointblank.geo.point) for a point made from a longitude and a
    latitude column. If multiple columns are supplied or resolved, there will be a
    separate validation step generated for each column. A geometry column is a
    GeoPandas `GeoSeries`, a column of WKB (binary) or GeoArrow values, a column of WKT
    text (with `format="wkt"`), or the spatial type of a DuckDB or PostGIS table.
* `allow_empty: bool = False`
  - Can a geometry be empty (e.g., `POINT EMPTY`)? The default is `False`.
* `allow_null_island: bool = False`
  - Can a geometry be at exactly (0, 0)? The default is `False`, since a location of
    (0, 0) is usually a missing one.
* `format: str | None = None`
  - How the geometries of a column of text or binary values are written: `"wkt"` for
    text (which is required, since a text column isn't taken to hold geometries
    otherwise) or `"wkb"` for binary values. The default, `None`, finds the format from
    the column's type.
* `na_pass: bool = False`
  - Should a missing value pass? The default is `False`.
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
  - If `format=` isn't `None`, `"wkt"`, or `"wkb"`, or if it's given for a
    [`geo.point()`](geo.point.md#pointblank.geo.point).

:::

## The Reasons

The reason that a geometry fails is in a column of the results called `pb_reason_`,
which is in the extracts of failing rows and in the step report. The step's note says how
many rows fail for each reason. The reasons are checked in this order:

* `undecodable`: the value can't be decoded as a geometry (e.g., it's malformed WKT)
* `invalid`: the geometry isn't valid; shapely gives the kind of problem and where it is
  (e.g., `invalid: self-intersection at (0.5, 0.5)`), and so do DuckDB and PostGIS
* `empty`: the geometry is empty (unless `allow_empty=True`)
* `out_of_range`: a coordinate is outside \[-180, 180\] × \[-90, 90\] (for a point, or for a
  geometry in a geographic CRS)
* `null_island`: the geometry is at exactly (0, 0) (unless `allow_null_island=True`)
* `missing`: the value is missing (unless `na_pass=True`)

Geometry columns in memory are checked with shapely (`pip install "pointblank[geo]"`).
The geometry column of a DuckDB or PostGIS table is checked in the database, and its
binary or text columns have their distinct values decoded and checked. The checks of a
[`geo.point()`](geo.point.md#pointblank.geo.point) are comparisons that run on every backend, and
need nothing installed.

## Examples

For the examples here, we'll use a small table of parcels, with their outlines as WKT
text.

```{.python .cell-code}
import pointblank as pb
import polars as pl

tbl = pl.DataFrame(
    {
        "parcel": ["A", "B", "C", "D"],
        "outline": [
            "POLYGON ((0 50, 1 50, 1 51, 0 51, 0 50))",
            "POLYGON ((0 50, 1 51, 1 50, 0 51, 0 50))",
            "POLYGON EMPTY",
            "POLYGON ((2 50, 3 50, 3 51, 2 50",
        ],
    }
)
```

Let's validate that each outline is a valid geometry. The column is text, so it's given
`format="wkt"`.

```{.python .cell-code}
validation = (
    pb.Validate(data=tbl)
    .col_vals_geo_valid(columns="outline", format="wkt")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Three of the four outlines fail: the second is a bow tie (its ring crosses itself), the
third is empty, and the last can't be read as WKT. The step report shows the reason for
each failing row in the `pb_reason_` column.

```{.python .cell-code}
validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

Only the first parcel, a simple square, passes.
