# Validate.col\_vals\_geo\_in\_region()

Validate whether geometries (or points) are inside a region.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L19704-L19999)

```python
Validate.col_vals_geo_in_region(
    columns,
    region,
    boundary=True,
    format=None,
    na_pass=False,
    ref_table=None,
    ref_column=None,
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
inside a region: a bounding box, a country, land, or any polygon, or a region named in
each row (such as the row's country). It's how to check that delivery addresses are in the
country they should be in, or that sensor readings come from the area under study. Each
row is a test unit. With `boundary=True` (the default), a
geometry can touch the edge of the region (it's *covered by* the region); with
`boundary=False`, it must be strictly inside (*within* the region).

For the geometries that fail, the step also checks whether they'd be inside the region with
their coordinates swapped, or with the sign of one or both changed, and says how many would
be in its note. A latitude and a longitude given in the wrong order is the most common
fault of location data, and a lost minus sign (a western longitude written as an eastern
one) is the next; the note points straight at either. The reason that each row fails
(`outside`, `empty`, `undecodable`, or `missing`, or, for a region in each row, a code or
key with no region) is in a column of the results called `pb_reason_`, which is in the
extracts of failing rows and in the step report.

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
* `region: Any`
  - The region, which can be a bounding box `(xmin, ymin, xmax, ymax)` (one with `xmin`
    greater than `xmax` crosses the antimeridian, as Fiji's does), the ISO 3166-1
    alpha-2 or alpha-3 code of a country (e.g., `"CA"` or `"CAN"`) or a list of them
    (e.g., `["CA", "US"]`), `"land"` (every country), WKT, GeoJSON (as text, a
    dictionary, or the path of a `.geojson` file), a shapely polygon, or a table of
    polygons (such as a GeoDataFrame), which is the union of its polygons. A column, given
    with [`col()`](col.md#pointblank.col) (e.g., `pb.col("country")`), is a region in each
    row: the country of the row's code, or, with `ref_table=` and `ref_column=`, the
    polygons of the row's key. See the *Regions* section for more.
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
    one, is treated as missing, as is a missing code or key of a region in each row. The
    default is `False`.
* `ref_table: Any = None`
  - For a region in each row (`region=pb.col(...)`), a table of polygons (such as a
    GeoDataFrame of districts), whose polygons with a row's key are the region of the row.
    Its geometry column can be of any kind but WKT text. It goes with `ref_column=`. The
    default, `None`, takes the column's values as country codes.
* `ref_column: str | None = None`
  - The column of `ref_table=` that has the keys that the column in `region=` has.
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
    it's given for a [`geo.point()`](geo.point.md#pointblank.geo.point), or if only one of
    `ref_table=` and `ref_column=` is given, or `ref_column=` isn't a column of the table.
* `TypeError`
  - If `region=` isn't one of the kinds of region, or `ref_table=` isn't a table.

:::

## Regions

A region is read when the step is made, so that a mistake in it is found at once. The
report's values cell shows it briefly, e.g., `CA`, `CA or US`, `land`,
`bbox [-80, 43, -78.5, 44.5]`, `polygon [12 points]`, `table zones [8 polygons]`, or
`country (by row)`.

A country's boundary comes with Pointblank (from Natural Earth's 1:10m map of countries,
which is in the public domain), so no download is needed. The boundaries are simplified to
about 1 km, and are widened by 0.05 degrees (about 5 km) so that points on a coast or a
border pass; the step's note says how many geometries passed only within that margin. For
a precise boundary, give your own polygon. A list of country codes (e.g.,
`["CA", "US"]`) is the union of the countries\' boundaries: a geometry passes if it's in
any of them, and one that crosses the border between two of them passes too. An alpha-3
code is taken as its alpha-2 code, and codes can be in any case. A territory that the map
draws as part of another country (such as French Guiana, `GF`, and the other overseas
departments of France, the Cocos Islands, `CC`, and Christmas Island, `CX`, of Australia,
and Svalbard, `SJ`, of Norway) is checked against that country's boundary. Small islands
may be missing from the map (Tokelau, `TK`, has no boundary).

`region="land"` is the union of every country's boundary, with the same margin, for
locations that should be on land (such as addresses and weather stations). Lakes are land,
since the boundaries cover them, but inland seas that no country covers (such as the
Caspian Sea) aren't. Its grid is built once in a session, the first time it's used.

A region in each row, `region=pb.col("country")`, checks each row against the country of
the code in its column (alpha-2 or alpha-3), so that each customer's address is checked
against the country they gave. A row whose code has no boundary fails, with the reason
`region: no boundary for 'XX'`, and the note gives the most common such codes; a row with
a missing code is missing. For the rows outside their country, the note gives the most
common pairs of the country given and the country where the rows are (e.g., `DE` given for
locations in `FR`). With `ref_table=` and `ref_column=`, the column's values are keys into
a table of polygons instead, and each row is checked against the union of the polygons with
its key (e.g., each store against its sales district). A row whose key isn't in the table
fails, with the reason `region: no polygon for 'X'`.

A table of polygons (such as service areas) is the union of its polygons: a geometry
passes if it's inside any of them. Its geometries that are empty, invalid, or not
polygons are left out, and the step's note says how many were.

A bounding box and a point are checked with four comparisons on every backend, which need
nothing installed. Other regions need shapely (`pip install "pointblank[geo]"`), with which
they're checked in memory. The geometry column of a DuckDB, PostGIS, or BigQuery table (and
a point of a DuckDB table) is checked in the database: the region is cut into the cells of a
grid, and each geometry is checked against its cell's piece of the region (for a region in
each row, the cells of the row's region). BigQuery's edges are geodesics, so the pieces\'
edges are cut into ones of at most 0.1° for it, and a region of about half the Earth or more
can't be checked. Other database tables, and PySpark DataFrames, have their distinct points
(or geometries) collected and checked, and the results joined back to the table.

The coordinates of the geometries must be in the CRS of the region. The regions of
country codes are in WGS 84 (longitude and latitude, in degrees), as are the points of
[`geo.point()`](geo.point.md#pointblank.geo.point). When the CRS of the column and the CRS of the
region (a country's, or a table's) are both known and differ, the step is an evaluation
error. (Two CRSs in longitude and latitude, such as WGS 84 and NAD83, are taken to match.)

## Examples

For the examples here, we'll use the `depots` dataset, of 40 delivery depots in Ontario
and Québec, with their longitudes and latitudes. Let's validate that each depot is in
Canada, by its country code:

```{.python .cell-code}
import pointblank as pb

depots = pb.load_dataset(dataset="depots")

validation = (
    pb.Validate(data=depots)
    .col_vals_geo_in_region(columns=pb.geo.point(lon="lon", lat="lat"), region="CA")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Six depots fail, and the step's note says that two of them would be in Canada with their
latitude and longitude swapped, and one with the sign of a coordinate changed. Of the
other three, one is at (0, 0), one has a latitude past the pole, and one (Burlington) was
put in Burlington, Vermont, rather than in Burlington, Ontario.

A bounding box is a quicker check, and needs nothing installed. Here, the depots are
checked to be in the box of Ontario and Québec:

```{.python .cell-code}
validation = (
    pb.Validate(data=depots)
    .col_vals_geo_in_region(
        columns=pb.geo.point(lon="lon", lat="lat"), region=(-95.2, 41.6, -57.1, 62.6)
    )
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Five depots fail now: Burlington passes, since Vermont is inside the box, which doesn't
follow the border.

When each row has its own region, give its column with [`col()`](col.md#pointblank.col). Here,
with the `eu_shipments` dataset, each shipment's location is checked against the country
of its address, which can be an alpha-2 or an alpha-3 code:

```{.python .cell-code}
eu_shipments = pb.load_dataset(dataset="eu_shipments")

validation = (
    pb.Validate(data=eu_shipments)
    .col_vals_geo_in_region(
        columns=pb.geo.point(lon="lon", lat="lat"), region=pb.col("country")
    )
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Nine of the 300 shipments fail. Four were geocoded to a town of the same name in another
country, and the step's note says which country each one is in (Valencia, given `ES`, is
in `VE`). Porto lost the minus sign of its longitude, three have the EU's code for Greece
(`EL`) rather than ISO's (`GR`), and one has no country code.
