# Validate.col\_vals\_geo\_not\_isolated()

Validate whether each point has other rows\' points near it.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L21683-L21922)

```python
Validate.col_vals_geo_not_isolated(
    columns,
    max_distance,
    min_rows=1,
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

The `col_vals_geo_not_isolated()` validation method checks that at least `min_rows=` other
rows have a point within `max_distance=` of each row's point. A row fails when fewer rows
than that are near it. Each row is a test unit.

A point far from all the others is often a fault that no check of the row alone can find:
a customer geocoded to a town of the same name in another country, a reading with its
longitude and latitude in the wrong columns that still lands on land, or a vehicle's
position that jumps to a default point. Each of those is a valid point, often in a valid
country, but it's alone, while the rows of the table are all near one another. The step's
note lists up to 5 of the failing locations, with the country of the bundled boundaries
that each one is in (with shapely, for coordinates in longitude and latitude).

Points are near each other when the distance between them is no more than `max_distance=`.
Rows at the same location count as each other's neighbours, so two rows at one point far
from the others both pass with the default, `min_rows=1`; `col_vals_geo_not_stacked()`
finds the rows that share a location, and the two steps are often used together. With a
higher `min_rows=`, a row needs that many other rows near it, which finds small clusters
far from the others too. With `segments=`, the rows of each segment are compared apart.

The column has points: a [`geo.point()`](geo.point.md#pointblank.geo.point) made from two numeric
columns, which is checked on every backend and needs nothing installed, or a geometry
column of points. A geometry that isn't a point, an empty geometry, or a value that can't
be decoded as one, is treated as missing, so it passes or fails as `na_pass=` says, and it
isn't near any other row. The reason that a row fails is in a column of the results called
`pb_reason_`, with the number of other rows near it (e.g., `isolated: 0 rows within 0.5`,
or `isolated: 1 row within 0.5, needs 3` with `min_rows=3`).

The distances are found by a join in the table's own backend: the distinct points are put
in the cells of a grid, and those of a cell with more than `min_rows=` rows pass, since
they're all within `max_distance=` of each other. Each of the other points is compared
with the points of the cells around its own, so the step takes about as long as a group-by
of the table, even on millions of rows. The points of a geometry column in memory are
decoded with shapely (`pip install "pointblank[geo]"`), and those of a DuckDB or PostGIS
table in the database.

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
* `max_distance: float`
  - The distance within which other rows\' points count as near, as a number greater than
    0, in the units of the column's CRS. For coordinates in longitude and latitude it's
    in degrees, where `0.001` is about 110 m, `0.01` about 1.1 km, and `0.1` about 11 km
    from north to south; from east to west a degree is shorter away from the equator
    (about 0.7 times as long at 45 degrees of latitude).
* `min_rows: int = 1`
  - The fewest other rows that must have a point within `max_distance=` of each row's
    point, as a whole number of at least 1. The default is `1`, with which a row fails
    only when no other row is near it.
* `format: str | None = None`
  - How the geometries of a column of text or binary values are written: `"wkt"` for
    text (which is required, since a text column isn't taken to hold geometries
    otherwise) or `"wkb"` for binary values. The default, `None`, finds the format from
    the column's type.
* `na_pass: bool = False`
  - Should a missing value pass? A geometry that isn't a point, an empty geometry, or a
    value that can't be decoded as one, is treated as missing. The default is `False`.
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
  - If `max_distance=` isn't a number greater than 0, if `min_rows=` isn't a whole number
    of at least 1, or if `format=` isn't `None`, `"wkt"`, or `"wkb"`, or if it's given for
    a [`geo.point()`](geo.point.md#pointblank.geo.point).

:::

## Examples

For the examples here, we'll use a small table of the customers of a shop in London, with
the locations that a geocoder gave for their addresses. The geocoder put Diaz in London,
Ontario, rather than in London, England.

```{.python .cell-code}
import pointblank as pb
import polars as pl

customers = pl.DataFrame(
    {
        "customer": ["Ames", "Baker", "Chen", "Diaz", "Evans", "Ford"],
        "lon": [-0.1276, -0.1410, -0.0877, -81.2453, -0.1180, -0.1050],
        "lat": [51.5072, 51.5155, 51.5079, 42.9849, 51.5090, 51.5200],
    }
)
```

Let's validate that each customer has another customer within 0.1 degrees (about 11 km
from north to south, and 7 km from east to west in London):

```{.python .cell-code}
validation = (
    pb.Validate(data=customers)
    .col_vals_geo_not_isolated(columns=pb.geo.point(lon="lon", lat="lat"), max_distance=0.1)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Diaz fails, and the step's note says that the point is at (-81.2453, 42.9849), in Canada.
The step report has the number of other rows near each failing row's point in the
`pb_reason_` column:

```{.python .cell-code}
validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

To ask for more than one neighbour, so that a small group of points far from the others
fails too, we can use `min_rows=`:

```{.python .cell-code}
(
    pb.Validate(data=customers)
    .col_vals_geo_not_isolated(
        columns=pb.geo.point(lon="lon", lat="lat"), max_distance=0.1, min_rows=3
    )
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The customers in London each have four others near them, so only Diaz fails. Had the
geocoder put two customers at the same point in Ontario, they'd each have one row near
them: they'd pass with `min_rows=1`, and fail with `min_rows=3`.
