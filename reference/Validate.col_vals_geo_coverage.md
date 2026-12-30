# Validate.col\_vals\_geo\_coverage()

Validate whether the polygons of a column form a valid coverage.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L21165-L21443)

```python
Validate.col_vals_geo_coverage(
    columns,
    gap_width=0,
    match_vertices=True,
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

The `col_vals_geo_coverage()` validation method checks that the polygons of a column fit
together as a coverage: a set of polygons that meet only along shared edges, with the same
vertices on both sides of each edge. A row fails when the edges of its polygon aren't valid
in the coverage. Each row is a test unit.

Polygons that tile an area (land parcels, administrative areas, or zones that should leave
no ground uncovered and none claimed twice) are often digitized apart, so neighbours that
look as if they meet don't quite: one edge runs a little over its neighbour's, or stops a
little short of it, or meets it with vertices that the neighbour doesn't have. GEOS's
coverage operations (such as simplifying the polygons together, or merging them) need a
valid coverage, and give gaps or overlaps for one that isn't valid.

A polygon's edges are invalid where they cross into another polygon, and where they meet
a neighbour's edges without sharing its vertices. This is stricter than having no overlaps
and no gaps: two polygons that meet along an edge, with a vertex in the middle of the
edge on only one side, don't overlap, but their edges are invalid. With `gap_width=`, the
edges that border a gap between polygons narrower than `gap_width` are invalid too.

A gap is only found when `gap_width` is less than the width of the polygons around it.
With a larger `gap_width`, the results stop making sense: the gap can go unfound, or the
space around the polygons can be taken for a gap, so that their outer edges fail. The
copies of a polygon (the same polygon in more than one row) all fail,
since each lies over the others, with all of its edges invalid. An invalid
polygon (such as one whose boundary crosses itself) is made valid before it's checked,
and multipolygons are checked as a whole. With `segments=`, each segment's polygons are
checked as a coverage of their own.

With `match_vertices=False`, the vertices of neighbours don't have to match: a polygon
fails when its interior meets another's in more than a sliver, or when its boundary runs
along a gap narrower than `gap_width` (with `gap_width=0`, only overlaps are found).
Overlaps and gaps narrower than the snapping distance (the diameter of the column's
extent over 1e8) are ignored, so an edge digitized twice, with float noise between the
copies, passes. The gaps are found by closing the union of the polygons (growing it by
half of `gap_width` and shrinking it back), so a gap is found whether or not polygons
enclose it, `gap_width` can be of any size, and a larger one never finds fewer gaps. Use
`match_vertices=False` for polygons digitized apart, whose vertices rarely match, and the
default for polygons that GEOS's coverage operations need to be a valid coverage.

Where only overlaps matter, use
[`col_vals_geo_not_overlapping()`](Validate.col_vals_geo_not_overlapping.md#pointblank.Validate.col_vals_geo_not_overlapping),
which has a tolerance for small overlaps. To make the polygons a valid coverage, clean
them with shapely's `coverage_clean()` (shapely 2.2 with GEOS 3.14) or DuckDB's
`ST_CoverageClean()` (DuckDB 1.5), which snap their vertices together and merge the gaps
narrower than a width into a neighbour.

A geometry that isn't a polygon or a multipolygon, an empty geometry, or a value that
can't be decoded as one, is treated as missing, so it passes or fails as `na_pass=` says,
and it isn't part of the coverage. The reason that a row fails is in a column of the
results called `pb_reason_`, with the length of its invalid edges and where they start
(e.g., `coverage: invalid edges 1.99 long, from (0.99, 0)`). The step's note lists the 5
polygons with the longest invalid edges (and, for coordinates in longitude and latitude,
the country of the bundled boundaries where their edges start, with shapely). With
`match_vertices=False`, the reason gives the polygon's largest overlap or else its
widest gap, from the lowest vertex of each (e.g., `coverage: overlap 0.1, from (0.9, 0)`
or `coverage: gap 0.2 wide, from (1100, 2050)`), and the note lists the 5 widest gaps
and the 5 largest overlaps.

Geometry columns in memory are checked with shapely (`pip install "pointblank[geo]"`). The
geometry column of a DuckDB table (from DuckDB 1.5) or a PostGIS table (from PostGIS 3.4,
with GEOS 3.12) is checked in the database, and its binary or text columns, or those of an
earlier version, have their distinct values decoded and checked. A BigQuery `GEOGRAPHY`
column has its distinct geographies read as WKB and checked with shapely, which takes their
edges to be straight in longitude and latitude (BigQuery's are geodesics).

## Parameters

::: {.definition-list}

* `columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals`
  - A single column or a list of columns to validate. Can also use
    [`col()`](col.md#pointblank.col) with column selectors to specify one or more columns. If
    multiple columns are supplied or resolved, there will be a separate validation step
    generated for each column. A geometry column is a GeoPandas `GeoSeries`, a column of
    WKB (binary) or GeoArrow values, a column of WKT text (with `format="wkt"`), or the
    spatial type of a DuckDB, PostGIS, or BigQuery table.
* `gap_width: float = 0`
  - The width of the narrowest gap between polygons that's allowed, in the units of the
    CRS, as a number of at least 0: the edges of a gap narrower than it are invalid. It
    must be less than the width of the polygons. The default is `0`, with which gaps
    aren't checked.
* `match_vertices: bool = True`
  - Should neighbouring polygons share the vertices of the edges they meet along? With
    `False`, a polygon fails only when it overlaps another or runs along a gap narrower
    than `gap_width`, whatever its vertices are, and `gap_width` can be wider than the
    polygons. The default is `True`.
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
  - If `gap_width=` isn't a number of at least 0, if `format=` isn't `None`, `"wkt"`, or
    `"wkb"`, or if a column is a [`geo.point()`](geo.point.md#pointblank.geo.point).

:::

## Examples

For the first examples, we'll use the `toronto_districts` dataset, of the 8 delivery
districts of Toronto, with their polygons as WKT text in the `geometry` column, in UTM
zone 17N, whose coordinates are in metres. The districts should tile the city. Let's
validate that they form a valid coverage:

```{.python .cell-code}
import pointblank as pb

toronto_districts = pb.load_dataset(dataset="toronto_districts")

validation = (
    pb.Validate(data=toronto_districts)
    .col_vals_geo_coverage(columns="geometry", format="wkt")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Six rows fail. The Centre district was redrawn 200 m into the East district, the boundary
between North and North-East was digitized twice, 2 cm apart, and North-West was loaded
twice. Waterfront stops 30 cm short of West, but they pass, since gaps aren't checked by
default. The step report shows the length of each failing row's invalid edges, and where
they start:

```{.python .cell-code}
validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

With `gap_width=1`, the edges that border a gap narrower than 1 m are invalid too:

```{.python .cell-code}
(
    pb.Validate(data=toronto_districts)
    .col_vals_geo_coverage(columns="geometry", gap_width=1, format="wkt")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

West and Waterfront fail now as well, since their edges border the 30 cm gap.

If the vertices don't have to match, use `match_vertices=False`, which checks only for
overlaps and for gaps narrower than `gap_width=`. The parcels of the `lisbon_parcels`
dataset were digitized apart, so their vertices don't match from one strip of parcels to
the next, and 84 of the 85 parcels would fail by default:

```{.python .cell-code}
lisbon_parcels = pb.load_dataset(dataset="lisbon_parcels")

(
    pb.Validate(data=lisbon_parcels)
    .col_vals_geo_coverage(
        columns="geometry", gap_width=1, match_vertices=False, format="wkt"
    )
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Seven parcels fail: three that overlap by up to 1.5 m, and four along a gap 30 cm wide.
The note gives the width of the widest gap and the areas of the largest overlaps.
