# Validate.col\_geo\_crs\_match()

Validate whether the CRS of a geometry column is the expected one.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L19327-L19520)

```python
Validate.col_geo_crs_match(
    columns,
    crs,
    exact=False,
    pre=None,
    thresholds=None,
    actions=None,
    brief=None,
    active=True,
    dimension=None,
)
```

The `col_geo_crs_match()` validation method checks the coordinate reference system (CRS)
of a geometry column: the system its coordinates are in, such as longitude and latitude in
WGS 84 (EPSG:4326), or metres in Web Mercator (EPSG:3857). Coordinates in the wrong CRS
look like valid numbers, so a mismatch is easy to miss and puts every geometry in the
wrong place. The step has a single test unit, which passes if the column's CRS matches
`crs=`. A column with no CRS fails, and the step's note says why it has none.

By default, two CRSs match if they have the same authority code, and EPSG:4326 matches
OGC:CRS84, which differ only in the order of their axes (latitude first for EPSG:4326, as
its definition has it, but longitude first in nearly all data). With `exact=True`, the
CRSs must be the same in every respect, as pyproj's `CRS.equals()` says, so the order of
the axes matters too.

## Parameters

::: {.definition-list}

* `columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals`
  - A single column or a list of columns to validate. Can also use
    [`col()`](col.md#pointblank.col) with column selectors to specify one or more columns. If
    multiple columns are supplied or resolved, there will be a separate validation step
    generated for each column.
* `crs: Any`
  - The expected CRS: its authority code as text (e.g., `"EPSG:4326"` or `"OGC:CRS84"`),
    an EPSG code as an integer (e.g., `4326`), PROJJSON (as text or a dictionary), or a
    pyproj `CRS`.
* `exact: bool = False`
  - Must the CRSs be the same in every respect (including the order of their axes)? The
    default is `False`, with which the same authority code is enough. `True` needs pyproj
    (`pip install "pointblank[geo]"`).
* `pre: Callable | None = None`
  - An optional preprocessing function or lambda to apply to the data table during
    interrogation. This function should take a table as input and return a modified table.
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
    dimension is `"consistency"`. This label appears in the validation report and feeds the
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
  - If `crs=` is empty, or (with pyproj installed) isn't a CRS that pyproj knows, or if a
    column is a [`geo.point()`](geo.point.md#pointblank.geo.point), whose CRS is WGS 84 by definition.
* `TypeError`
  - If `crs=` isn't text, an integer, a dictionary, or a pyproj `CRS`.

:::

## Where The Crs Comes From

The CRS is read from the column's type or the table's metadata, which needs nothing
installed:

* a GeoPandas `GeoSeries`: its `crs`
* Polars 2 and PyArrow: the CRS of a `geoarrow.*` extension type
* a table read from a GeoParquet file: the file's `geo` metadata
* a PostGIS table: the SRID of the column's type, or else of its geometries
  (`ST_SRID()`); a `GEOGRAPHY` column is WGS 84 unless it says otherwise

A column of plain WKB or WKT has no CRS, and neither does a DuckDB `GEOMETRY` column read
through Ibis. Comparing CRSs that have no authority code (such as a custom PROJJSON),
or with `exact=True`, needs pyproj.

## Examples

For the examples here, we'll use a PyArrow table of stores, with their locations as WKB
in a `geoarrow.wkb` column whose CRS is OGC:CRS84 (longitude and latitude in WGS 84), as
a GeoParquet file has it.

```{.python .cell-code}
import pointblank as pb
import pyarrow as pa
import shapely

location = pa.field(
    "location",
    pa.binary(),
    metadata={
        "ARROW:extension:name": "geoarrow.wkb",
        "ARROW:extension:metadata": '{"crs": "OGC:CRS84"}',
    },
)
stores = pa.Table.from_arrays(
    [
        pa.array(["Toronto", "Ottawa"]),
        pa.array([shapely.Point(-79.38, 43.65).wkb, shapely.Point(-75.70, 45.42).wkb]),
    ],
    schema=pa.schema([pa.field("store", pa.string()), location]),
)
```

Let's validate that the locations are in WGS 84:

```{.python .cell-code}
validation = (
    pb.Validate(data=stores)
    .col_geo_crs_match(columns="location", crs="EPSG:4326")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The step passes, since OGC:CRS84 matches EPSG:4326, and its note says so. A check that
the locations are in Web Mercator (`crs="EPSG:3857"`) would fail.
