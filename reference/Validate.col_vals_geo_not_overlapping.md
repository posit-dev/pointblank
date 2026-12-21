# Validate.col\_vals\_geo\_not\_overlapping()

Validate whether the polygons of a column overlap each other.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L20660-L20896)

```python
Validate.col_vals_geo_not_overlapping(
    columns,
    max_overlap=0,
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

The `col_vals_geo_not_overlapping()` validation method checks that the polygon of each
row doesn't overlap the polygon of any other row. A row fails when its polygon shares an
area of more than `max_overlap=` with that of another row. Each row is a test unit.

Polygons that should tile an area without gaps or overlaps (land parcels, sales
territories, school catchments, or census tracts) often don't: a boundary digitized twice
leaves a sliver where two polygons overlap, a polygon loaded twice overlaps its copy, and
a polygon drawn over its neighbour claims the same ground twice. Each such polygon is
valid on its own, so only comparing it to the other rows finds the fault.

Two polygons overlap when their interiors meet, so polygons that only touch (along an
edge, or at a corner) pass. A polygon inside another overlaps it, and the copies of a
polygon overlap each other in their whole area, so they all fail. An invalid polygon
(such as one whose boundary crosses itself) is made valid before it's compared, and
multipolygons are compared as a whole. With `segments=`, each segment's polygons are
compared apart.

The default, `max_overlap=0`, fails any overlap at all. A tolerance lets through the
slivers that come from coordinates rounded or snapped a little differently. The area is in
the units of the CRS, squared: square metres for a CRS in metres, and square degrees for
coordinates in longitude and latitude, which shrink away from the equator (to give the
tolerance in square metres, transform the column to a CRS in metres with `pre=`).

A geometry that isn't a polygon or a multipolygon, an empty geometry, or a value that
can't be decoded as one, is treated as missing, so it passes or fails as `na_pass=` says,
and it isn't compared to the other rows. The reason that a row fails is in a column of the
results called `pb_reason_`, with the number of other rows that its polygon overlaps and
the area of its largest overlap (e.g., `overlap: 2 rows, largest 12.5`). The step's note
gives the number of pairs of rows that overlap and lists the 5 largest overlaps, each
with a point inside it (and, for coordinates in longitude and latitude, the country of the
bundled boundaries that the point is in, with shapely).

Geometry columns in memory are compared with shapely (`pip install "pointblank[geo]"`).
The geometry column of a DuckDB or PostGIS table is compared in the database, with its
polygons paired by their bounds (in DuckDB) or by the column's spatial index (in
PostGIS), and its binary or text columns have their distinct values decoded and compared.

## Parameters

::: {.definition-list}

* `columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals`
  - A single column or a list of columns to validate. Can also use
    [`col()`](col.md#pointblank.col) with column selectors to specify one or more columns. If
    multiple columns are supplied or resolved, there will be a separate validation step
    generated for each column. A geometry column is a GeoPandas `GeoSeries`, a column of
    WKB (binary) or GeoArrow values, a column of WKT text (with `format="wkt"`), or the
    spatial type of a DuckDB or PostGIS table.
* `max_overlap: float = 0`
  - The largest area that a polygon can share with that of another row, in the units of
    the CRS, squared, as a number of at least 0. The default is `0`, with which polygons
    can only touch.
* `format: str | None = None`
  - How the geometries of a column of text or binary values are written: `"wkt"` for
    text (which is required, since a text column isn't taken to hold geometries
    otherwise) or `"wkb"` for binary values. The default, `None`, finds the format from
    the column's type.
* `na_pass: bool = False`
  - Should a missing value pass? A geometry that isn't a polygon or a multipolygon, an
    empty geometry, or a value that can't be decoded as one, is treated as missing. The
    default is `False`.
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
    dimension is `"consistency"`. This label appears in the validation report and feeds
    the overall and per-dimension health scores.

:::

## Returns

::: {.definition-list}

* `Validate`
  - The [Validate](Validate.md#pointblank.Validate) object with the added validation step.

:::

## Raises

::: {.definition-list}

* `ValueError`
  - If `max_overlap=` isn't a number of at least 0, if `format=` isn't `None`, `"wkt"`, or
    `"wkb"`, or if a column is a [`geo.point()`](geo.point.md#pointblank.geo.point).

:::

## Examples

For the examples here, we'll use a small table of land parcels, with their outlines in a
local survey grid in metres. Parcel `B` was drawn 5 m over parcel `A`, and parcel `E`
was digitized 0.1 m over its neighbour `D`.

```{.python .cell-code}
import pointblank as pb
import polars as pl

parcels = pl.DataFrame(
    {
        "parcel": ["A", "B", "C", "D", "E"],
        "outline": [
            "POLYGON ((1000 2000, 1100 2000, 1100 2050, 1000 2050, 1000 2000))",
            "POLYGON ((1095 2000, 1200 2000, 1200 2050, 1095 2050, 1095 2000))",
            "POLYGON ((1200 2000, 1300 2000, 1300 2050, 1200 2050, 1200 2000))",
            "POLYGON ((1000 2050, 1100 2050, 1100 2100, 1000 2100, 1000 2050))",
            "POLYGON ((1099.9 2050, 1200 2050, 1200 2100, 1099.9 2100, 1099.9 2050))",
        ],
    }
)
```

Let's validate that no two parcels overlap:

```{.python .cell-code}
validation = (
    pb.Validate(data=parcels)
    .col_vals_geo_not_overlapping(columns="outline", format="wkt")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Four parcels fail: `A` and `B`, which share 250 m², and `D` and `E`, which share a
sliver of 5 m². Parcel `C` only touches `B`, so it passes. The step report shows the
number of other parcels that each failing parcel overlaps, and the area of its largest
overlap:

```{.python .cell-code}
validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

A sliver as small as that of `D` and `E` usually comes from a boundary digitized twice
rather than from two claims to the same ground. With `max_overlap=10`, overlaps of up to
10 m² pass:

```{.python .cell-code}
(
    pb.Validate(data=parcels)
    .col_vals_geo_not_overlapping(columns="outline", max_overlap=10, format="wkt")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Only `A` and `B` fail now, since their overlap of 250 m² is more than the tolerance.
