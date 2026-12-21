# Validate.col\_vals\_geo\_not\_dangling()

Validate whether the lines of a column have dangling ends.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L21137-L21382)

```python
Validate.col_vals_geo_not_dangling(
    columns,
    tolerance,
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

The `col_vals_geo_not_dangling()` validation method checks that the lines of a column
connect where they nearly meet. An end of a line *dangles* when it doesn't touch any other
line but is within `tolerance=` of one. A row fails when its line has a dangling end. Each
row is a test unit.

Lines that should form a network (roads, rivers, pipes, or power lines) are often
digitized one at a time, and their ends are placed by eye or snapped to the wrong vertex.
A line that stops just short of the one that it should join (an *undershoot*) or runs just
past it (an *overshoot*) looks connected on a map, but it isn't: a route along the network
can't pass through the gap, and an overshoot leaves a short stub beyond the junction. Each
line is valid on its own, so only comparing its ends to the other rows\' lines finds the
fault.

Each end of a line (its first and last points) is checked against the other lines: those
of the other rows, and the other parts of a multiline. An end that touches another line,
at one of its ends or anywhere along it (as at a T-junction), is connected. An end that
touches no line and is more than `tolerance=` from every one is taken to be a real dead
end, such as that of a cul-de-sac, so it passes too. Only an end in between, near a line
without touching it, dangles. A closed line (a ring, whose first and last points are the
same) has no ends. The copies of a line (the same line in more than one row) touch each
other, so their ends never dangle. With `segments=`, the lines of each segment are
compared apart.

Touching is exact: an end that's off a line by a rounding error (say, 1e-12) doesn't touch
it, and so it dangles. This is what a network needs, since a line that's apart from
another by any distance isn't joined to it. To fix a dangle, snap the end to the line (and,
at a T-junction, add the end to the line as a vertex), or extend or trim the line to meet
the other.

A geometry that isn't a line or a multiline, an empty geometry, or a value that can't be
decoded as one, is treated as missing, so it passes or fails as `na_pass=` says, and it
isn't a line that an end can touch. The reason that a row fails is in a column of the
results called `pb_reason_`, with where its dangling end is, and how far it is from the
nearest line (e.g., `dangle: end at (5, 0.3), 0.3 from a line`, or `dangle: 2 ends, first at (5, 0.3), 0.3 from a line` for a line with more than one). The step's note gives the
number of dangling ends.

Geometry columns in memory are compared with shapely (`pip install "pointblank[geo]"`).
The geometry column of a DuckDB or PostGIS table is compared in the database, with the
ends paired with the lines near them by their bounds (in DuckDB) or by the column's spatial
index (in PostGIS), and its binary or text columns have their distinct values decoded and
compared.

## Parameters

::: {.definition-list}

* `columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals`
  - A single column or a list of columns to validate. Can also use
    [`col()`](col.md#pointblank.col) with column selectors to specify one or more columns. If
    multiple columns are supplied or resolved, there will be a separate validation step
    generated for each column. A geometry column is a GeoPandas `GeoSeries`, a column of
    WKB (binary) or GeoArrow values, a column of WKT text (with `format="wkt"`), or the
    spatial type of a DuckDB or PostGIS table.
* `tolerance: float`
  - The distance within which an end that doesn't touch a line dangles, as a number
    greater than 0, in the units of the column's CRS: an end that's further than this from
    every line is a dead end, and passes. For coordinates in longitude and latitude it's
    in degrees, where `0.00001` is about 1.1 m, `0.0001` about 11 m, and `0.001` about
    110 m from north to south; from east to west a degree is shorter away from the equator
    (about 0.7 times as long at 45 degrees of latitude).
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
  - If `tolerance=` isn't a number greater than 0, if `format=` isn't `None`, `"wkt"`, or
    `"wkb"`, or if a column is a [`geo.point()`](geo.point.md#pointblank.geo.point).

:::

## Examples

For the examples here, we'll use a small table of road centrelines, in a local survey grid
in metres. Oak Ave meets Main St at a T-junction, and Pine Rd carries on from the end of
Main St. Elm St was digitized to stop 0.4 m short of Main St, and Birch Ln runs 0.3 m past
Pine Rd.

```{.python .cell-code}
import pointblank as pb
import polars as pl

roads = pl.DataFrame(
    {
        "road": ["Main St", "Oak Ave", "Elm St", "Pine Rd", "Birch Ln"],
        "centreline": [
            "LINESTRING (1000 2000, 1500 2000)",
            "LINESTRING (1200 2000, 1200 2300)",
            "LINESTRING (1350 2000.4, 1350 2250)",
            "LINESTRING (1500 2000, 1800 2000)",
            "LINESTRING (1650 2200, 1650 1999.7)",
        ],
    }
)
```

Let's validate that no road has an end within 1 m of another road that it doesn't meet:

```{.python .cell-code}
validation = (
    pb.Validate(data=roads)
    .col_vals_geo_not_dangling(columns="centreline", tolerance=1, format="wkt")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Two roads fail: Elm St, which undershoots Main St, and Birch Ln, which overshoots Pine Rd.
The far ends of the roads (such as that of Oak Ave, 300 m from Main St) are dead ends, so
they pass. The step report shows where each failing road's dangling end is, and how far it
is from the nearest road:

```{.python .cell-code}
validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

The tolerance decides which gaps are mistakes. With `tolerance=0.35`, the 0.4 m gap at the
end of Elm St is taken to be a real dead end:

```{.python .cell-code}
(
    pb.Validate(data=roads)
    .col_vals_geo_not_dangling(columns="centreline", tolerance=0.35, format="wkt")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Only Birch Ln fails now, since its end is 0.3 m past Pine Rd.
