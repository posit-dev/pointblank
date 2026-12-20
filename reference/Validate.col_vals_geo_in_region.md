# Validate.col\_vals\_geo\_in\_region()

Validate whether geometries (or points) are inside a region.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L19301-L19540)

```python
Validate.col_vals_geo_in_region(
    columns,
    region,
    boundary=True,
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

The `col_vals_geo_in_region()` validation method checks that each geometry of a column is
inside a region: a bounding box, a country, or any polygon. It's how to check that
delivery addresses are in the country they should be in, or that sensor readings come from
the area under study. Each row is a test unit. With `boundary=True` (the default), a
geometry can touch the edge of the region (it's *covered by* the region); with
`boundary=False`, it must be strictly inside (*within* the region).

For the geometries that fail, the step also checks whether they'd be inside the region with
their coordinates swapped, or with the sign of one or both changed, and says how many would
be in its note. A latitude and a longitude given in the wrong order is the most common
fault of location data, and a lost minus sign (a western longitude written as an eastern
one) is the next; the note points straight at either. The reason that each row fails
(`outside`, `empty`, `undecodable`, or `missing`) is in a column of the results called
`pb_reason_`, which is in the extracts of failing rows and in the step report.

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
* `region: Any`
  - The region, which can be a bounding box `(xmin, ymin, xmax, ymax)` (one with `xmin`
    greater than `xmax` crosses the antimeridian, as Fiji's does), the ISO 3166-1
    alpha-2 code of a country (e.g., `"CA"`) or a list of them (e.g., `["CA", "US"]`),
    WKT, GeoJSON (as text, a dictionary, or the path of a `.geojson` file), a shapely
    polygon, or a table of polygons (such as a GeoDataFrame), which is the union of its
    polygons. See the *Regions* section for more.
* `boundary: bool = True`
  - Can a geometry touch the edge of the region? The default is `True`. With `False`, a
    geometry must be strictly inside the region.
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
  - If `region=` can't be read (e.g., an unknown country code, malformed WKT, or a
    polygon that isn't valid), or if `format=` isn't `None`, `"wkt"`, or `"wkb"`, or if
    it's given for a [`geo.point()`](geo.point.md#pointblank.geo.point).
* `TypeError`
  - If `region=` isn't one of the kinds of region.

:::

## Regions

A region is read when the step is made, so that a mistake in it is found at once. The
report's values cell shows it briefly, e.g., `CA`, `CA or US`,
`bbox [-80, 43, -78.5, 44.5]`, `polygon [12 points]`, or `table zones [8 polygons]`.

A country's boundary comes with Pointblank (from Natural Earth's 1:10m map of countries,
which is in the public domain), so no download is needed. The boundaries are simplified to
about 1 km, and are widened by 0.05 degrees (about 5 km) so that points on a coast or a
border pass; the step's note says how many geometries passed only within that margin. For
a precise boundary, give your own polygon. A list of country codes (e.g.,
`["CA", "US"]`) is the union of the countries\' boundaries: a geometry passes if it's in
any of them, and one that crosses the border between two of them passes too.

A table of polygons (such as service areas) is the union of its polygons: a geometry
passes if it's inside any of them. Its geometries that are empty, invalid, or not
polygons are left out, and the step's note says how many were.

A bounding box and a point are checked with four comparisons on every backend, which
need nothing installed. Other regions need shapely (`pip install "pointblank[geo]"`),
with which they're checked in memory. The geometry column of a DuckDB or PostGIS table
(and a point of a DuckDB table) is checked in the database: the region is cut into the
cells of a grid, and each geometry is checked against its cell's piece of the region.
Other database tables, and PySpark DataFrames, have their distinct points (or geometries)
collected and checked, and the results joined back to the table.

The coordinates of the geometries must be in the CRS of the region. The regions of
country codes are in WGS 84 (longitude and latitude, in degrees), as are the points of
[`geo.point()`](geo.point.md#pointblank.geo.point). When the CRS of the column and the CRS of the
region (a country's, or a table's) are both known and differ, the step is an evaluation
error. (Two CRSs in longitude and latitude, such as WGS 84 and NAD83, are taken to match.)

## Examples

For the examples here, we'll use a small table of stores in Canada, with their longitudes
and latitudes. One of them has its coordinates in the wrong order.

```{.python .cell-code}
import pointblank as pb
import polars as pl

stores = pl.DataFrame(
    {
        "store": ["Toronto", "Montréal", "Vancouver", "Halifax"],
        "lon": [-79.38, -73.57, 49.28, -63.57],
        "lat": [43.65, 45.50, -123.12, 44.65],
    }
)
```

Let's validate that each store is in Canada, by its country code:

```{.python .cell-code}
validation = (
    pb.Validate(data=stores)
    .col_vals_geo_in_region(columns=pb.geo.point(lon="lon", lat="lat"), region="CA")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The Vancouver store fails, and the step's note says that it would be in Canada with its
latitude and longitude swapped.

A bounding box is a quicker check, and needs nothing installed. Here, the stores are
checked to be in the box of southern Ontario and Québec:

```{.python .cell-code}
validation = (
    pb.Validate(data=stores)
    .col_vals_geo_in_region(
        columns=pb.geo.point(lon="lon", lat="lat"), region=(-83, 41.5, -70, 47.5)
    )
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Toronto and Montréal are in the box, while Vancouver and Halifax are outside it.
