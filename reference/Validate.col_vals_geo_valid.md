# Validate.col\_vals\_geo\_valid()

Validate whether geometries (or points) are valid.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L19189-L19490)

```python
Validate.col_vals_geo_valid(
    columns,
    allow_empty=False,
    allow_null_island=False,
    allow_antimeridian_jump=False,
    orientation=None,
    crs_area=False,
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
isn't. A line that crosses itself is valid, though; use
[`col_vals_geo_noded()`](Validate.col_vals_geo_noded.md#pointblank.Validate.col_vals_geo_noded) to find it. In a
geographic CRS (such as WGS 84), the coordinates must also be in
\[-180, 180\] for the longitude and \[-90, 90\] for the latitude, and no segment can jump
across the antimeridian. Each row is a test unit.

Some problems are checked only when they're asked for: that polygons are wound in a
given direction (with `orientation=`), and that geometries in a projected CRS are inside
the CRS's area of use (with `crs_area=True`). The CRS of a PostGIS column is the SRID of
its type, or else the SRID that all of its geometries have.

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
    text (with `format="wkt"`), or the spatial type of a DuckDB, PostGIS, or BigQuery table.
* `allow_empty: bool = False`
  - Can a geometry be empty (e.g., `POINT EMPTY`)? The default is `False`.
* `allow_null_island: bool = False`
  - Can a geometry be at exactly (0, 0)? The default is `False`, since a location of
    (0, 0) is usually a missing one.
* `allow_antimeridian_jump: bool = False`
  - Can a segment of a geometry jump more than 180 degrees of longitude? The default is
    `False`, since such a segment is almost always one that crosses the antimeridian (at
    180°) with its longitudes wrapped, so that it goes the long way around the world
    instead. It's checked in a geographic CRS, and in a column with no CRS whose
    geometries have their coordinates in \[-180, 180\] × \[-90, 90\], but not in a projected
    CRS or for a [`geo.point()`](geo.point.md#pointblank.geo.point).
* `orientation: Literal["ccw", "cw"] | None = None`
  - The direction that the rings of polygons must be wound in: `"ccw"` for exterior rings
    counterclockwise and holes clockwise (as RFC 7946 has for GeoJSON), or `"cw"` for the
    reverse (as shapefiles and d3-geo have). The orientation is that of the coordinates
    as given, in x and y. Geometries that aren't polygons pass. The default, `None`,
    doesn't check it.
* `crs_area: bool = False`
  - Must a geometry in a projected CRS be inside the CRS's area of use? With `True`, a
    geometry fails if its bounds are outside the area of use that pyproj has for the
    CRS (in the CRS's units), or if they're within 180 × 90 units of (0, 0), which
    usually means that the coordinates are longitudes and latitudes. It needs pyproj,
    and isn't checked in a geographic CRS (where the range is) or in a column with no
    CRS (the step's note says so). The default is `False`.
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
    [`geo.point()`](geo.point.md#pointblank.geo.point), or if `orientation=` isn't `None`, `"ccw"`,
    or `"cw"`.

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
* `antimeridian`: a segment jumps more than 180° of longitude, away from the poles
  (unless `allow_antimeridian_jump=True`), with where the first one starts (e.g.,
  `antimeridian: jump at (179.9, -17)`); the lines of a geometry are looked at before the
  rings of its polygons
* `orientation`: a polygon is wound the other way from `orientation=` (e.g.,
  `orientation: exterior ring clockwise`, or `orientation: hole counterclockwise` when
  the exterior rings are right)
* `degrees`: with `crs_area=True`, the geometry is within 180 × 90 units of (0, 0) in a
  projected CRS, so its coordinates are probably longitudes and latitudes
* `crs_area`: with `crs_area=True`, the geometry is outside the area of use of its
  projected CRS (e.g., `crs_area: outside the area of use of EPSG:2227`)
* `missing`: the value is missing (unless `na_pass=True`)

A segment with both ends at a pole (at a latitude of 89.999° or more), or with both on
the antimeridian (at -180 or 180), doesn't jump: such segments run along the edge of
Antarctica and of a box of the whole world (e.g., one from -85° to 85°, as Web Mercator
has it). A box that's nearly as wide, such as one from -179° to 179°, does fail, since
its top and bottom edges can't be told from jumps.

Without `orientation=`, the polygons of a column read from a GeoParquet file whose
metadata declares them counterclockwise are checked against it, and the step's note
says how many break it, but they don't fail. The area of use catches coordinates in
the wrong units or CRS when they're far from where the CRS applies, but not those in a
neighbouring UTM zone, coordinates in UTM labelled as Web Mercator (whose area of use is
the whole world), or a shift between datums.

Geometry columns in memory are checked with shapely (`pip install "pointblank[geo]"`). The
geometry column of a DuckDB or PostGIS table is checked in the database, and its binary or
text columns have their distinct values decoded and checked. A BigQuery `GEOGRAPHY` is
always valid (BigQuery makes it so), so only its emptiness and Null Island are checked, in
the database. The checks of a [`geo.point()`](geo.point.md#pointblank.geo.point) are comparisons that
run on every backend, and need nothing installed.

## Examples

For the first example, we'll use the `service_zones` dataset, of 12 service zones in
Ontario and Québec, with their polygons as WKT text in the `geometry` column. Let's
validate that each zone is a valid geometry. The column is text, so it's given
`format="wkt"`.

```{.python .cell-code}
import pointblank as pb
import polars as pl

service_zones = pb.load_dataset(dataset="service_zones")

validation = (
    pb.Validate(data=service_zones)
    .col_vals_geo_valid(columns="geometry", format="wkt")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Two of the zones fail: the Kingston zone is a bow tie (its ring crosses itself), and the
Mauricie zone is empty. The step report shows the reason for each failing row in the
`pb_reason_` column.

```{.python .cell-code}
validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

The Estrie zone passes, though it's a `GeometryCollection` of a polygon and a stray line,
since a valid geometry can be of any type. A check of its type, with
[`col_vals_geo_type()`](Validate.col_vals_geo_type.md#pointblank.Validate.col_vals_geo_type), fails it.

Only the first parcel, a simple square, passes.

Here's a table of flight routes as lines of longitude and latitude, and of the polygons
of the areas that they serve. The route from Tokyo to San Francisco crosses the Pacific,
but its longitudes go from 139.7 to -122.4, so as a line in x and y it goes the long way
around the world. The second area is wound clockwise.

```{.python .cell-code}
routes = pl.DataFrame(
    {
        "route": ["HND-SFO", "LHR-JFK"],
        "path": [
            "LINESTRING (139.7 35.7, -122.4 37.8)",
            "LINESTRING (-0.45 51.47, -73.78 40.64)",
        ],
        "area": [
            "POLYGON ((139 35, 141 35, 141 37, 139 37, 139 35))",
            "POLYGON ((-1 51, -1 52, 0 52, 0 51, -1 51))",
        ],
    }
)

(
    pb.Validate(data=routes)
    .col_vals_geo_valid(columns="path", format="wkt")
    .col_vals_geo_valid(columns="area", orientation="ccw", format="wkt")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

The first step fails for the route across the Pacific, with the reason
`antimeridian: jump at (139.7, 35.7)`: it should be split into two lines at 180°. The
second step fails for the area wound clockwise, since `orientation="ccw"` asks for
counterclockwise exterior rings, as GeoJSON has them.
