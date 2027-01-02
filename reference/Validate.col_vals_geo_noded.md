# Validate.col\_vals\_geo\_noded()

Validate whether the lines of a column meet only at their vertices.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L21679-L21950)

```python
Validate.col_vals_geo_noded(
    columns,
    at="vertices",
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

The `col_vals_geo_noded()` validation method checks that the lines of a column are
*noded*: that wherever a line meets another, the point where they meet is one of its
vertices (or, with `at="ends"`, one of its ends). A row fails when its line meets another
line anywhere else, shares a stretch with one, or crosses itself where it has no vertex.
Each row is a test unit.

Lines that form a network (roads, rivers, pipes, or power lines) are joined where they
meet: a route can turn from one road onto another only at a vertex that's on both. Two
roads digitized one at a time can cross with no vertex at the crossing, and a road can end
on another that has no vertex there. Each line is valid on its own, and no end dangles, so
only comparing each line to the other rows\' lines finds the fault.

Each line is checked against its own vertices: those of each part of a multiline, against
the other rows\' lines and its other parts. So where a road ends on another with no vertex
there (a T-junction), only the road that goes through fails; the one that ends there meets
it at a vertex of its own. Where two roads cross with no vertex on either, both fail. Two
lines that share a stretch (a run of the same segments, rather than a point) both fail,
whatever their vertices, and so do the copies of a line (the same line in more than one
row; `col_vals_geo_not_stacked()` finds them, with their rows). Each line is checked
against itself too: a line that crosses itself with no vertex at the crossing fails, as
does a line that runs back over itself, while a line that passes through one of its own
vertices a second time passes, and so does a closed line (a ring), which meets itself only
at its ends. With `segments=`, the lines of each segment are compared apart.

With `at="ends"`, the lines must meet only at their ends, as in a routing graph whose
edges join only at its nodes. A line then fails when another meets it at any point but
one of its ends, a vertex or not: two roads that cross at a vertex that's on both of them
fail, since neither is split there. So does a line that meets itself anywhere but at its
ends.

Lines that cross without meeting, such as a road on a bridge and the road under it, fail
too, since their lines cross. Leave them out with `pre=`, e.g., on a column that marks
bridges and tunnels: `pre=lambda df: df.filter(pl.col("layer") == 0)`. The points where
lines meet are compared exactly, so a line that meets another at a point that's off a
vertex by a rounding error fails. To fix a crossing, add a vertex where the lines meet (or
split the lines there): shapely's `node()`, and `ST_Node()` in DuckDB (from 1.5) and
PostGIS, node a set of lines.

A geometry that isn't a line or a multiline, an empty geometry, or a value that can't be
decoded as one, is treated as missing, so it passes or fails as `na_pass=` says, and it
isn't a line that another can meet. The reason that a row fails is in a column of the
results called `pb_reason_`, with where its line meets another (e.g., `crossing: meets a line at (1, 1), not at a vertex`, or `crossing: meets lines at 3 points, first at (1, 1), none at a vertex` for a line that meets others at more than one), or the length of the
stretch that it shares and where the stretch starts, at its lowest vertex (e.g.,
`crossing: shares 1.5 of a line, from (1, 0)`). For a line that meets only itself, it's
where (e.g., `crossing: crosses itself at (5, 5)`, or `crossing: overlaps itself for 6, from (4, 0)` for a line that runs back over itself).

Geometry columns in memory are compared with shapely (`pip install "pointblank[geo]"`). The
geometry column of a DuckDB or PostGIS table is compared in the database, with the lines
paired by their bounds (in DuckDB) or by the column's spatial index (in PostGIS), and its
binary or text columns have their distinct values decoded and compared. A BigQuery
`GEOGRAPHY` column has its distinct geographies read as WKB and compared with shapely, which
takes their edges to be straight in longitude and latitude (BigQuery's are geodesics).

## Parameters

::: {.definition-list}

* `columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals`
  - A single column or a list of columns to validate. Can also use
    [`col()`](col.md#pointblank.col) with column selectors to specify one or more columns. If
    multiple columns are supplied or resolved, there will be a separate validation step
    generated for each column. A geometry column is a GeoPandas `GeoSeries`, a column of
    WKB (binary) or GeoArrow values, a column of WKT text (with `format="wkt"`), or the
    spatial type of a DuckDB, PostGIS, or BigQuery table.
* `at: str = "vertices"`
  - Where a line may meet another: `"vertices"` (the default), at any of its vertices,
    or `"ends"`, only at its ends (the first and last points of each of its parts).
* `format: str | None = None`
  - How the geometries of a column of text or binary values are written: `"wkt"` for
    text (which is required, since a text column isn't taken to hold geometries
    otherwise) or `"wkb"` for binary values. The default, `None`, finds the format from
    the column's type.
* `na_pass: bool = False`
  - Should a missing value pass? A geometry that isn't a line or a multiline, an empty
    geometry, or a value that can't be decoded as one, is treated as missing. The default
    is `False`.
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
  - If `at=` isn't `"vertices"` or `"ends"`, if `format=` isn't `None`, `"wkt"`, or
    `"wkb"`, or if a column is a [`geo.point()`](geo.point.md#pointblank.geo.point).

:::

## Examples

For the examples here, we'll use the `toronto_roads` dataset, of nine roads of downtown
Toronto, with their lines as WKT text in the `geometry` column, in UTM zone 17N, whose
coordinates are in metres. Gardiner Expy is on a bridge (its `layer` is 1), so the roads
that it crosses don't meet it, and `pre=` leaves it out. Let's validate that the other
roads meet only at their vertices:

```{.python .cell-code}
import pointblank as pb
import polars as pl

toronto_roads = pb.load_dataset(dataset="toronto_roads")

validation = (
    pb.Validate(data=toronto_roads)
    .col_vals_geo_noded(
        columns="geometry", pre=lambda df: df.filter(pl.col("layer") == 0), format="wkt"
    )
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Four roads fail: Queen St and Church St, which cross with no vertex on either, Bay St,
which Queen St crosses with no vertex on Bay St, and King St E, which Jarvis St ends on.
Jarvis St passes, since it meets King St E at its own end, a vertex. The step report shows
where each failing road meets another:

```{.python .cell-code}
validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

For a routing graph, whose roads should meet only at their ends, we can use `at="ends"`:

```{.python .cell-code}
(
    pb.Validate(data=toronto_roads)
    .col_vals_geo_noded(
        columns="geometry",
        at="ends",
        pre=lambda df: df.filter(pl.col("layer") == 0),
        format="wkt",
    )
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

King St, Yonge St, and Sherbourne St fail now as well: they cross other roads at vertices,
but in the middle of their lines, so they aren't split where they meet. Only Jarvis St
passes.

A line is checked against itself as well. Here, one road loops over itself with no vertex
where it crosses, a ring road is a closed line, and a spur runs out and back over itself:

```{.python .cell-code}
roads = pl.DataFrame(
    {
        "road": ["Loop Rd", "Ring Rd", "Spur Rd"],
        "geometry": [
            "LINESTRING (0 0, 10 10, 10 0, 0 10)",
            "LINESTRING (20 0, 30 0, 30 10, 20 10, 20 0)",
            "LINESTRING (40 0, 50 0, 44 0)",
        ],
    }
)

validation = (
    pb.Validate(data=roads)
    .col_vals_geo_noded(columns="geometry", format="wkt")
    .interrogate()
)

validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

Loop Rd fails, since it crosses itself at (5, 5), where it has no vertex, and so does Spur
Rd, which runs back over 6 units of itself. Ring Rd passes: a closed line meets itself
only at its ends, its first and last points.
