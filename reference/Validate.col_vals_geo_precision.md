# Validate.col\_vals\_geo\_precision()

Validate whether coordinates have enough decimals.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L20180-L20417)

```python
Validate.col_vals_geo_precision(
    columns,
    min_decimals,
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

The `col_vals_geo_precision()` validation method checks that each geometry (or point) of
a column has a coordinate with at least `min_decimals=` decimals. Coordinates are often
rounded on their way into a table: by a geocoder that gives only a postcode's location, by
a spreadsheet's display format, or by an export that writes 2 decimals. Rounded points are
still valid and in the right country, but they're kilometres from where they should be.
Each row is a test unit.

The decimals of a coordinate are the fewest that it can be written with, so `43.10` has 1.
A coordinate is compared with its rounded value to within a tolerance that grows with its
size, so that a float's error (as in `0.1 + 0.2`) doesn't count as decimals. A geometry
fails only when every one of its x and y coordinates has fewer than `min_decimals`
decimals: a point with one coordinate that happens to be round (such as one on the prime
meridian) passes. Z and M values aren't checked.

The decimals are in the units of the coordinates. In degrees of latitude (and of
longitude at the equator), they give these distances:

| Decimals | Degrees  | Distance |
| -------- | -------- | -------- |
| 0        | 1        | 111 km   |
| 1        | 0.1      | 11 km    |
| 2        | 0.01     | 1.1 km   |
| 3        | 0.001    | 110 m    |
| 4        | 0.0001   | 11 m     |
| 5        | 0.00001  | 1.1 m    |
| 6        | 0.000001 | 11 cm    |

For coordinates in metres (or feet), `min_decimals=0` or less checks for coordinates that
were rounded to tens, hundreds, and so on: a geometry fails with `min_decimals=0` when
every coordinate is a multiple of 10, and with `min_decimals=-1` when every one is a
multiple of 100.

An empty geometry, or a value that can't be decoded as one, is treated as missing, so it
passes or fails as `na_pass=` says. The reason that a row fails is in a column of the
results called `pb_reason_` (e.g., `decimals: 2`, or `multiple of 100`), and the step's
note says how many rows fail with each number of decimals.

The column can also be a point made from two numeric columns with
[`geo.point()`](geo.point.md#pointblank.geo.point), which is checked with comparisons that run on every
backend, and need nothing installed. Geometry columns in memory are checked with shapely
(`pip install "pointblank[geo]"`). The geometry column of a DuckDB, PostGIS, or BigQuery
table is checked in the database, and its binary or text columns have their distinct values
decoded and checked. BigQuery's coordinates are read from WKT and rounded to 9 decimals, so
a `min_decimals=` above 9 can't pass there.

## Parameters

::: {.definition-list}

* `columns: str | list[str] | GeoPoint | Column | ColumnSelector | ColumnSelectorNarwhals`
  - A single column or a list of columns to validate. Can also use
    [`col()`](col.md#pointblank.col) with column selectors to specify one or more columns, or
    [`geo.point()`](geo.point.md#pointblank.geo.point) for a point made from a longitude and a
    latitude column. If multiple columns are supplied or resolved, there will be a
    separate validation step generated for each column. A geometry column is a
    GeoPandas `GeoSeries`, a column of WKB (binary) or GeoArrow values, a column of WKT
    text (with `format="wkt"`), or the spatial type of a DuckDB, PostGIS, or BigQuery table.
* `min_decimals: int`
  - The fewest decimals that one of the x and y coordinates of each geometry must have, as
    a whole number from -10 to 15 (e.g., `4` for points in degrees to about 11 m). With
    `0` or less, a geometry fails when every coordinate is a multiple of
    `10 ** (1 - min_decimals)`.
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
  - If `min_decimals=` isn't a whole number from -10 to 15, or if `format=` isn't `None`,
    `"wkt"`, or `"wkb"`, or if it's given for a [`geo.point()`](geo.point.md#pointblank.geo.point).

:::

## Examples

For the first example, we'll use the `china_rail_stations` dataset, of 125 stations of
China's high-speed rail network, with their longitudes and latitudes in two columns. One
of them, Chengdu East, was put at the centre of its city, to 2 decimals, rather than at
the station. Let's validate that each location has 3 decimals or more, which is about
110 m:

```{.python .cell-code}
import pointblank as pb
import polars as pl

china_rail_stations = pb.load_dataset(dataset="china_rail_stations")

validation = (
    pb.Validate(data=china_rail_stations)
    .col_vals_geo_precision(columns=pb.geo.point(lon="lon", lat="lat"), min_decimals=3)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Chengdu East fails, and the step's note says that it has 2 decimals. The step report
shows the reason for the failing row in the `pb_reason_` column.

```{.python .cell-code}
validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

A geometry column is checked in the same way, with every vertex of a line or a polygon
counted. Here are parcels in metres (in a projected CRS), one of which was snapped to a
grid of 10 m, which `min_decimals=0` finds:

```{.python .cell-code}
parcels = pl.DataFrame(
    {
        "parcel": ["A", "B"],
        "outline": [
            "POLYGON ((630084.2 4833438.7, 630120.5 4833438.7, 630120.5 4833470.1, 630084.2 4833438.7))",
            "POLYGON ((630150 4833440, 630190 4833440, 630190 4833470, 630150 4833440))",
        ],
    }
)

(
    pb.Validate(data=parcels)
    .col_vals_geo_precision(columns="outline", min_decimals=0, format="wkt")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Parcel B fails, since every one of its coordinates is a multiple of 10, and its reason is
`multiple of 10`.
