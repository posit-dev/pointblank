# Validate.col\_vals\_geo\_not\_stacked()

Validate whether too many rows share a location.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L20108-L20404)

```python
Validate.col_vals_geo_not_stacked(
    columns,
    max_rows=1,
    decimals=None,
    within=None,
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

The `col_vals_geo_not_stacked()` validation method checks that no more than `max_rows=`
rows have the location of each geometry (or point) of a column. A row fails when more
rows than that are at its location. Each row is a test unit.

Many rows at one point are the mark of a fallback: a geocoder that gives the centre of a
postcode, a city, or a country when it can't find an address, or an IP lookup that puts
every unknown address at a default point. Each of those rows is a valid point in the
right country, so the fault shows up only as rows stacked at one place. The step's note
lists the 5 locations with the most rows, with the country of the bundled boundaries that
each point is in (with shapely, for coordinates in longitude and latitude), which makes a
fallback easy to recognize.

Points are at the same location when their x and y are equal, and with `decimals=`,
when they're equal once rounded to that many decimals, so that points a few metres apart
count as one. Rounding to a grid can split a cluster that straddles a grid line, so
points just either side of it stay apart; a coarser `decimals=` (fewer decimals) joins
more of them. Geometries are at the same location when they're the same geometry,
whatever the start of their rings or the order of their parts (they're compared in
their normalized form), with their coordinates snapped to a grid of `10 ** -decimals`
with `decimals=`. Z and M values aren't part of a location.

With `within=`, there's no grid: a row's count is the number of rows whose location is
within that distance of its own, the row itself included, and the row fails when the
count is over `max_rows=`. That finds near copies, such as a fallback point that a
geocoder moves by a few metres each time. Points are near each other when the distance
between them is no more than `within=`. Geometries are near each other when each one is
within `within=` of every point of the other (their Hausdorff distance is no more than
`within=`), which is tested as each one being covered by the other's buffer of
`within=`; since a buffer is drawn with straight segments, two geometries at almost
exactly that distance may not count as near. The counts aren't transitive: in a line of
points spaced just under `within=` apart, each point is near its neighbours but not
those two along, so each row is counted against its own neighbourhood rather than as
part of one cluster. The note then lists the location with the most rows near it, and
then, in turn, the location with the most rows near it that isn't within `within=` of
one already listed, so that one cluster isn't listed many times.

The default, `max_rows=1`, asks for every location to be distinct. Some locations are
rightly shared: the flats of one building usually have its point, and so a table of
addresses needs a higher `max_rows=`. With `segments=`, the rows are counted within each
segment.

An empty geometry, or a value that can't be decoded as one, is treated as missing, so it
passes or fails as `na_pass=` says, and it isn't counted at any location. The reason that
a row fails is in a column of the results called `pb_reason_`, with the number of rows
at its location (e.g., `stacked: 12 rows`, or `stacked: 12 rows within 0.001` with
`within=`).

The column can also be a point made from two numeric columns with
[`geo.point()`](geo.point.md#pointblank.geo.point), which is counted on every backend, and needs
nothing installed. Geometry columns in memory are compared with shapely
(`pip install "pointblank[geo]"`). The geometry column of a DuckDB or PostGIS table is
compared in the database, and its binary or text columns have their distinct values
decoded and compared.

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
* `max_rows: int = 1`
  - The most rows that can be at one location, as a whole number of at least 1. The
    default is `1`, with which every location must be distinct.
* `decimals: int | None = None`
  - The number of decimals to round the coordinates to before comparing locations, as a
    whole number from -10 to 10 (e.g., `4` for points in degrees to about 11 m, or `-1`
    for coordinates in metres to 10 m). The default, `None`, compares the coordinates as
    they are. It can't be given with `within=`.
* `within: float | None = None`
  - The distance within which other rows\' locations count as the row's own, as a number
    greater than 0, in the units of the column's CRS (see above). For coordinates in
    longitude and latitude it's in degrees, where `0.0001` is about 11 m, `0.001` about
    110 m, and `0.01` about 1.1 km from north to south; from east to west a degree is
    shorter away from the equator (about 0.7 times as long at 45 degrees of latitude). The
    default, `None`, counts only the rows at the same location. It can't be given with
    `decimals=`.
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
    dimension is `"uniqueness"`. This label appears in the validation report and feeds the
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
  - If `max_rows=` isn't a whole number of at least 1, if `decimals=` isn't `None` or a
    whole number from -10 to 10, if `within=` isn't `None` or a number greater than 0, if
    both `decimals=` and `within=` are given, or if `format=` isn't `None`, `"wkt"`, or
    `"wkb"`, or if it's given for a [`geo.point()`](geo.point.md#pointblank.geo.point).

:::

## Examples

For the examples here, we'll use a small table of customers, with the locations that a
geocoder gave for their addresses. The geocoder couldn't find three of the addresses,
and gave each of them its fallback point for the United States, at (-97, 38).

```{.python .cell-code}
import pointblank as pb
import polars as pl

customers = pl.DataFrame(
    {
        "customer": ["Ames", "Baker", "Chen", "Diaz", "Evans", "Ford"],
        "lon": [-93.61981, -97.0, -96.79702, -97.0, -97.0, -95.36938],
        "lat": [42.03471, 38.0, 32.77666, 38.0, 38.0, 29.76043],
    }
)
```

Let's validate that no two customers are at the same location:

```{.python .cell-code}
validation = (
    pb.Validate(data=customers)
    .col_vals_geo_not_stacked(columns=pb.geo.point(lon="lon", lat="lat"))
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The three customers at the fallback point fail, and the step's note says that they're
at (-97, 38), in the US. The step report shows the number of rows at each failing row's
location in the `pb_reason_` column.

```{.python .cell-code}
validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

For a table of addresses, where the flats of a building share its point, a few rows at
one location are expected. With `max_rows=2`, two customers can share a location, and
with `decimals=3`, points within about 100 m of each other count as one:

```{.python .cell-code}
(
    pb.Validate(data=customers)
    .col_vals_geo_not_stacked(
        columns=pb.geo.point(lon="lon", lat="lat"), max_rows=2, decimals=3
    )
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The three customers at the fallback point still fail, since three rows are more than
`max_rows=2`.

Some geocoders move their fallback point by a few metres each time, so the rows aren't
at exactly one point, and rounding can split them: `-97.0004` and `-97.0006` round to
different values with `decimals=3`. Here, three customers are within about 50 m of
(-97, 38). With `within=0.001` (about 100 m), each row counts the rows within that
distance of it:

```{.python .cell-code}
jittered = pl.DataFrame(
    {
        "customer": ["Ames", "Baker", "Chen", "Diaz", "Evans", "Ford"],
        "lon": [-93.61981, -97.0004, -96.79702, -97.0006, -97.0001, -95.36938],
        "lat": [42.03471, 38.0002, 32.77666, 37.9998, 38.0, 29.76043],
    }
)

(
    pb.Validate(data=jittered)
    .col_vals_geo_not_stacked(columns=pb.geo.point(lon="lon", lat="lat"), within=0.001)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The three customers near the fallback point fail, each with three rows within 0.001
degrees of it, and the note lists the location with the most rows near it.
