# Validate.col\_vals\_geo\_speed()

Validate whether the points of a track move faster than they can.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L20467-L20737)

```python
Validate.col_vals_geo_speed(
    columns,
    max_speed,
    order_by,
    by=None,
    units="km/h",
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

The `col_vals_geo_speed()` validation method checks the speed from each row's point to the
one before it on its track: the distance between them divided by the time between them. A
row fails when its speed is over `max_speed=` (in `units=`). Each row is a test unit.

A track is the rows with the same values of the `by=` columns (e.g., one vehicle's pings),
in the order of the `order_by=` column, and without `by=`, the whole table is one track.
The first row of a track has no point before it, so it passes. Two rows of a track at the
same time fail if they're in different places (an infinite speed), since a duplicated
timestamp is a fault in itself, and pass if they're in the same place.

A GPS track gets a bad fix now and then: a point that jumps far off the track, from a
reflection off a building or a receiver that's lost its satellites. Each such point is
valid and in range, so only its speed gives it away. It makes two rows fail, the jump out
and the jump back, and the step's note counts these *spikes* (rows that fail after a
failing row), which are usually a bad point rather than a gap in the track.

The `order_by=` column is a datetime column, or a numeric one of seconds (such as a Unix
time). The distance between points in longitude and latitude (a
[`geo.point()`](geo.point.md#pointblank.geo.point), or a geometry column with a geographic CRS or no
CRS) is the chord of the great circle between them (on a sphere of the Earth's mean
radius, 6,371 km), which is a little shorter than the great circle for points far apart
(by 0.1% at 1,000 km). That between points in another CRS is a straight line in the CRS's
unit (found with pyproj). The geometries of a geometry column must be points: for other
geometries, give their centroids (e.g., with `pre=`).

A missing point, time, or `by=` value, an empty point, or a value that can't be decoded as
one, is treated as missing, so it passes or fails as `na_pass=` says, and the row isn't
part of its track (the next row's speed is from the row before it). A point out of the
range of longitude and latitude fails, and isn't part of its track either. The reason
that a row fails is in a column of the results called `pb_reason_` (`too fast`, `same time`, or `out of range`), and the results keep the point before each row on its track
(`pb_prev_x_` and `pb_prev_y_`), the distance to it (`pb_distance_`, in km for `"km/h"`,
m for `"m/s"`, miles for `"mph"`, and nautical miles for `"kn"`), the time since it
(`pb_time_`, in seconds), and the speed (`pb_speed_`), which the step report shows. With
`segments=`, each segment's tracks are checked apart.

A [`geo.point()`](geo.point.md#pointblank.geo.point) is checked on every backend, and needs nothing
installed. Geometry columns in memory are read with shapely
(`pip install "pointblank[geo]"`). The geometry column of a DuckDB or PostGIS table is
read in the database, and its binary or text columns have their distinct values decoded.

## Parameters

::: {.definition-list}

* `columns: str | list[str] | GeoPoint | Column | ColumnSelector | ColumnSelectorNarwhals`
  - A single column or a list of columns to validate. Can also use
    [`col()`](col.md#pointblank.col) with column selectors to specify one or more columns, or
    [`geo.point()`](geo.point.md#pointblank.geo.point) for a point made from a longitude and a
    latitude column. If multiple columns are supplied or resolved, there will be a
    separate validation step generated for each column. A geometry column is a
    GeoPandas `GeoSeries`, a column of WKB (binary) or GeoArrow values, a column of WKT
    text (with `format="wkt"`), or the spatial type of a DuckDB or PostGIS table, and its
    geometries must be points.
* `max_speed: float`
  - The fastest speed that a row can have, in `units=`, as a number greater than 0.
* `order_by: str`
  - The column with the time of each row: a datetime column, or a numeric one of seconds.
* `by: str | list[str] | None = None`
  - The column (or a list of columns) whose values make up a track, such as the ID of a
    vehicle. The default, `None`, takes the whole table as one track.
* `units: Literal["km/h", "m/s", "mph", "kn"] = "km/h"`
  - The units of `max_speed=` and of the speeds in the results: `"km/h"` (the default),
    `"m/s"`, `"mph"` (miles per hour), or `"kn"` (knots).
* `format: str | None = None`
  - How the geometries of a column of text or binary values are written: `"wkt"` for
    text (which is required, since a text column isn't taken to hold geometries
    otherwise) or `"wkb"` for binary values. The default, `None`, finds the format from
    the column's type.
* `na_pass: bool = False`
  - Should a missing value pass? A missing time or `by=` value, an empty geometry, or a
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
  - If `max_speed=` isn't a number greater than 0, if `order_by=` isn't a column name, if
    `by=` isn't `None`, a column name, or a list of them (other than `order_by=`), if
    `units=` isn't one of `"km/h"`, `"m/s"`, `"mph"`, or `"kn"`, or if `format=` isn't
    `None`, `"wkt"`, or `"wkb"`, or if it's given for a
    [`geo.point()`](geo.point.md#pointblank.geo.point).

:::

## Examples

For the examples here, we'll use a small table of pings from two delivery vans in
Toronto, one a minute. The third ping of van `A` is a bad fix, about 34 km east of the
others, and van `B` sent two pings with the same time.

```{.python .cell-code}
import pointblank as pb
import polars as pl

pings = pl.DataFrame(
    {
        "van": ["A", "A", "A", "A", "A", "B", "B", "B", "B"],
        "time": [
            "08:00", "08:01", "08:02", "08:03", "08:04", "08:00", "08:01", "08:01", "08:02"
        ],
        "lon": [
            -79.3832, -79.3700, -78.9500, -79.3450, -79.3320,
            -79.4000, -79.3900, -79.3850, -79.3800,
        ],
        "lat": [43.6532, 43.6560, 43.6600, 43.6610, 43.6640, 43.7000, 43.7050, 43.7080, 43.7100],
    }
).with_columns(
    pl.concat_str(pl.lit("2024-05-01 "), pl.col("time")).str.to_datetime().alias("time")
)
```

Let's validate that no van goes faster than 150 km/h:

```{.python .cell-code}
validation = (
    pb.Validate(data=pings)
    .col_vals_geo_speed(
        columns=pb.geo.point(lon="lon", lat="lat"),
        max_speed=150,
        order_by="time",
        by="van",
    )
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Three rows fail: the jump out to the bad fix of van `A` and the jump back from it, which
the step's note counts as a spike, and the second of van `B`\'s two pings at 08:01. The
step report shows the point before each failing row, the distance to it, the time since
it, and the speed:

```{.python .cell-code}
validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

The speed of the jumps is about 2,000 km/h, and that of the ping at the same time as the
one before is missing, since it has no time to cover its distance in.
