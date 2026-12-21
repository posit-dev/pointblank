"""
The checks across rows of a geometry column: `col_vals_geo_not_overlapping()`,
`col_vals_geo_coverage()`, `col_vals_geo_not_dangling()`, `col_vals_geo_noded()`, and
`col_vals_geo_not_stacked()` of geometries with `within=`.

A row's result depends on the other rows. For the overlaps, the pairs of rows that may meet are
found first:

- **in memory** (and in the lookup path of a lazy table without spatial functions), with a shapely
  `STRtree` of the distinct geometries, each with its number of rows;
- **in DuckDB**, by joining the distinct geometries to the rows on their bounds, which DuckDB 1.2
  and 1.5 run as an `IE_JOIN`, with each test as a column after the join (a test in the join, or a
  `filter()` after it, which DuckDB pushes into it, makes it a nested loop, as does a join of the
  distinct geometries to themselves, which DuckDB 1.5 plans on a CTE);
- **in PostGIS**, by joining them on `ST_DWithin()` with a distance of 0, which can use the
  column's GiST index (and, unlike `ST_Intersects()`, which GEOS computes, doesn't raise an error
  for an invalid polygon, such as one whose boundary crosses itself).

The results are summed for each distinct geometry and joined back to the table on its key (its
WKB), so the rows of a database table stay in it. A geometry shared by more than one row is paired
with itself, so the copies of a polygon overlap each other.

The coverage is checked by GEOS on the distinct polygons at once, with a second copy of each
polygon shared by more than one row (whose copies all fail, and give the same edges): with shapely's
`coverage_invalid_edges()` in memory, DuckDB's `ST_CoverageInvalidEdges()` of a list of them (from
DuckDB 1.5; DuckDB 1.2 takes the lookup path), and PostGIS's window function of the same name (from
PostGIS 3.4 with GEOS 3.12, and the lookup path before them).

The near copies of `col_vals_geo_not_stacked(within=)` are found as the overlaps are: the pairs of
distinct geometries within `within` of each other (by `dwithin` in the `STRtree`, by the bounds
grown by `within` in DuckDB, and by `ST_DWithin()` in PostGIS) are kept if each geometry's buffer
of `within` covers the other (two points by their distance), and each geometry counts the rows of
the ones it's near, with its own.

The dangles are found from the ends of the parts of the distinct lines (other than closed parts,
and the lines shared by more than one row, which touch their copies): each end is paired with the
parts of every row whose bounds, grown by `tolerance`, hold it (by `dwithin` in the `STRtree`, by
the bounds in DuckDB, again as an `IE_JOIN`, with the empty parts and the geometries that aren't
lines given null bounds instead of filtered out, which makes DuckDB plan a slower merge join, and
by `ST_DWithin()` in PostGIS), other than its own part. An end dangles if it touches none of them
and is within `tolerance` of one, and a row's reason gives the first of its dangling ends.

The crossings are found from the parts of the distinct lines, each paired with the parts of every
row that it meets (by `intersects` in the `STRtree`, by the bounds of both in DuckDB, as an
`IE_JOIN`, and by `ST_DWithin()` with a distance of 0 in PostGIS), other than itself (but with its
copies, for a line of more than one row). A part fails where the intersection of a pair has a
stretch, or a point that isn't one of the part's vertices (or ends), so each side of a pair is
tested against its own vertices. A row's reason gives its longest stretch, from its lowest vertex,
or else the number of its points and the lowest of them.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from typing import Any, cast

import narwhals as nw
from narwhals.dependencies import is_polars_lazyframe

from pointblank._geo import (
    SQL,
    SQL_BACKENDS,
    Geometries,
    _sql_wkb,
    crs_label,
    geometry_kind,
    sql_function,
    with_geo_values,
)
from pointblank._geo_steps import (
    COUNT_COLUMN,
    KEY_COLUMN,
    MISSING_REASON,
    STACKED_SHOWN,
    UNUSABLE_COLUMN,
    _column_or_database_crs,
    _duckdb_has_function,
    _dump_type,
    _key_location,
    _lazy_if_needed,
    _number_text,
    _sql_coordinate,
    _sql_geometry,
    _sql_geometry_keys,
    _sql_type_name,
    _st,
    _with_countries,
    is_geographic,
    spread_out,
)
from pointblank._interrogation import REASON_COLUMN, _check_step_columns

# The reason of a geometry that isn't a polygon or a multipolygon, which has no overlap
NOT_POLYGON_REASON = "not a polygon"

# The column of the results of a `col_vals_geo_not_overlapping()` or `col_vals_geo_coverage()`
# step with what each row is (`missing`, `empty`, `undecodable`, `not_polygon`, or `overlap` or
# `invalid_edges`, and null for a polygon that passes); it's taken off once the rows are counted by
# it
_STATUS_COLUMN = "pb_geo_status_"

# The columns of the results with the number of other rows that each row overlaps, and whether
# it's one of the copies of a polygon (1 if so), which the pairs of rows and the copies are counted
# by; they're taken off with the status
_ROWS_COLUMN = "pb_geo_rows_"
_COPY_COLUMN = "pb_geo_copy_"

# The columns that the pairs of rows give, with their types
_PAIR_COLUMNS = {REASON_COLUMN: "string", _ROWS_COLUMN: "int64", _COPY_COLUMN: "int64"}

# The columns of the join of the distinct geometries (`a`) to the rows (`b`) in the database, and of
# each geometry's key in the results
_A = "pb_geo_a_"
_B = "pb_geo_b_"
_KEY_COLUMN = "pb_geo_key_"


# ---------------------------------------------------------------------------------------------
# The text of an area
# ---------------------------------------------------------------------------------------------


def _area_text(value: float) -> str:
    """
    An area rounded to 4 significant digits, as text that's the same as the database's (see
    `_sql_area_text()`): `12.5`, `0.0001234`, `1.234e-05`, `123500`.
    """
    if not math.isfinite(value) or value <= 0:
        return _number_text(value)
    e = 3 - math.floor(math.log10(value))
    if e >= 0:
        rounded = math.floor(value * 10.0**e + 0.5) / 10.0**e
    else:
        rounded = math.floor(value / 10.0**-e + 0.5) * 10.0**-e
    if rounded == math.floor(rounded) and rounded < 1e15:
        return str(int(rounded))
    return repr(rounded)


def _sql_area_text(value: Any) -> Any:
    """`_area_text()` in the database (for a positive area)."""
    import ibis

    # (Ibis gives the floor as an integer; DuckDB and PostgreSQL (12+) write a float as the
    # shortest text that reads back as it, as Python's `repr()` does)
    e = 3 - value.log10().floor()
    ten: Any = ibis.literal(10.0, type="float64")
    rounded: Any = ibis.ifelse(
        e >= 0,
        (value * ten.pow(e) + 0.5).floor().cast("float64") / ten.pow(e),
        (value / ten.pow(-e) + 0.5).floor().cast("float64") * ten.pow(-e),
    )
    whole = (rounded == rounded.floor().cast("float64")) & (rounded < 1e15)
    return ibis.ifelse(whole, rounded.cast("int64").cast("string"), rounded.cast("string"))


def _overlap_reason(rows: int, largest: float) -> str:
    return f"overlap: {rows} {'row' if rows == 1 else 'rows'}, largest {_area_text(largest)}"


# ---------------------------------------------------------------------------------------------
# In memory, with shapely
# ---------------------------------------------------------------------------------------------


def _polygonal(geoms: Any) -> Any:
    """
    The geometries, with each invalid one made valid and kept to its polygons (an overlay of an
    invalid polygon fails, and making one valid can give lines too), as in the database.
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    fixed = geoms.copy()
    invalid = np.flatnonzero(~shapely.is_valid(geoms))
    for k in invalid:
        made = shapely.make_valid(geoms[k])
        if shapely.get_type_id(made) not in (3, 6):
            parts = [
                part
                for part in shapely.get_parts(made)
                if shapely.get_type_id(part) in (3, 6) and not shapely.is_empty(part)
            ]
            made = shapely.union_all(parts) if parts else shapely.Polygon()
        fixed[k] = made
    return fixed


def _overlaps(
    geometries: Geometries, counts: Any, max_overlap: float, found: dict[str, Any]
) -> dict[str, Any]:
    """
    The reason that each geometry fails `col_vals_geo_not_overlapping()` (`None` if it passes),
    with the number of other rows it overlaps and whether it's a copy (see `_ROWS_COLUMN`), and why
    it can't be checked (`empty`, `undecodable`, or `not_polygon`), with shapely, for geometries
    that each have `counts` rows. `found` gets the largest overlaps (see `_listed_pairs()`).
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    values = geometries.values
    unusable = np.full(len(values), None, dtype=object)
    out = {name: np.full(len(values), None, dtype=object) for name in _PAIR_COLUMNS}
    found["pairs"] = []
    present = np.flatnonzero([value is not None for value in values])
    geoms = values[present]
    if len(geoms):
        empty = shapely.is_empty(geoms)
        polygonal = np.isin(shapely.get_type_id(geoms), (3, 6))
        flag = np.full(len(geoms), None, dtype=object)
        flag[~empty & ~polygonal] = "not_polygon"
        flag[empty] = "empty"
        unusable[present] = flag
        rows = present[~empty & polygonal]
        if len(rows):
            computed = _distinct_overlaps(values[rows], counts[rows], max_overlap, found)
            for name, value in computed.items():
                out[name][rows] = value
    unusable[geometries.undecodable] = "undecodable"
    return {UNUSABLE_COLUMN: unusable, **out}


def _distinct_overlaps(
    geoms: Any, counts: Any, max_overlap: float, found: dict[str, Any]
) -> dict[str, Any]:
    """The columns of `_PAIR_COLUMNS` for `geoms` (polygons), from the overlaps of the distinct ones."""
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    # (the distinct geometries are sorted by their WKB, so the pairs are in an order that doesn't
    # vary from run to run)
    keys, first, inverse = np.unique(
        shapely.to_wkb(geoms).astype(object), return_index=True, return_inverse=True
    )
    inverse = inverse.reshape(-1)
    weights = np.zeros(len(keys), dtype=np.int64)
    np.add.at(weights, inverse, counts)
    distinct = _polygonal(geoms[first])

    i, j = shapely.STRtree(distinct).query(distinct)
    keep = i < j
    i, j = i[keep], j[keep]
    hit = shapely.intersects(distinct[i], distinct[j]) & ~shapely.touches(distinct[i], distinct[j])
    i, j = i[hit], j[hit]
    area = shapely.area(shapely.intersection(distinct[i], distinct[j]))
    over = area > max_overlap
    i, j, area = i[over], j[over], area[over]

    rows = np.zeros(len(keys), dtype=np.int64)
    largest = np.full(len(keys), np.nan)
    np.add.at(rows, i, weights[j])
    np.add.at(rows, j, weights[i])
    np.fmax.at(largest, i, area)
    np.fmax.at(largest, j, area)
    # (the copies of a polygon overlap each other in its whole area)
    own_area = shapely.area(distinct)
    copies = (weights > 1) & (own_area > max_overlap)
    rows[copies] += weights[copies] - 1
    largest[copies] = np.fmax(largest[copies], own_area[copies])

    # (the largest overlaps, with ties in the order of the pairs, and one more to tell if there are
    # more than are listed)
    order = np.lexsort((j, i))
    order = order[np.argsort(-area[order], kind="stable")][: STACKED_SHOWN + 1]
    if len(order):
        inside = shapely.point_on_surface(
            shapely.intersection(distinct[i[order]], distinct[j[order]])
        )
        found["pairs"] = [
            (float(a), float(shapely.get_x(point)), float(shapely.get_y(point)))
            for a, point in zip(area[order], inside)
        ]

    reasons = np.full(len(keys), None, dtype=object)
    other_rows = np.full(len(keys), None, dtype=object)
    copy = np.full(len(keys), None, dtype=object)
    failing = np.flatnonzero(rows > 0)
    reasons[failing] = [_overlap_reason(int(rows[k]), float(largest[k])) for k in failing]
    other_rows[failing] = rows[failing].tolist()
    copy[copies] = 1
    return {
        REASON_COLUMN: reasons[inverse],
        _ROWS_COLUMN: other_rows[inverse],
        _COPY_COLUMN: copy[inverse],
    }


# ---------------------------------------------------------------------------------------------
# In the database
# ---------------------------------------------------------------------------------------------


def _sql_overlaps(
    native: Any, column: str, backend: str, max_overlap: float
) -> tuple[Any, Callable[[], list]]:
    """
    The table with the columns of `_overlaps()`, in the database, and a function that gives the
    largest overlaps (which is run only if there are any, since it's another join).
    """
    import ibis
    import ibis.expr.datatypes as dt

    G = dt.geometry
    raw = native[column]
    geometry = _sql_geometry(raw, backend)
    if backend == "postgres":
        # (EWKB keeps the SRID, which PostGIS needs to compare geometries)
        key_of = _st("ST_AsEWKB", (G,), dt.binary)
        from_key = _st("ST_GeomFromEWKB", (dt.binary,), G)
    else:
        key_of = lambda g: _sql_wkb(g, backend)  # noqa: E731
        from_key = _st("ST_GeomFromWKB", (dt.binary,), G)
    is_valid = _st("ST_IsValid", (G,), dt.boolean)
    make_valid = _st("ST_MakeValid", (G,), G)
    extract = _st("ST_CollectionExtract", (G, dt.int32), G)
    intersects = _st("ST_Intersects", (G, G), dt.boolean)
    within = _st("ST_DWithin", (G, G, dt.float64), dt.boolean)
    touches = _st("ST_Touches", (G, G), dt.boolean)
    intersection = _st("ST_Intersection", (G, G), G)
    area_of = _st("ST_Area", (G,), dt.float64)
    point_on_surface = _st("ST_PointOnSurface", (G,), G)
    no_geometry = ibis.null(G)
    no_bound = ibis.null("float64")

    def polygonal(g: Any) -> Any:
        is_empty = sql_function(backend, "is_empty", "boolean")(g)
        is_polygon = _sql_type_name(g, backend).isin(["polygon", "multipolygon"])
        return (~is_empty & is_polygon).fill_null(False)

    def fixed(g: Any) -> Any:
        # (an invalid polygon is made valid, and kept to its polygons, as in `_polygonal()`)
        return ibis.ifelse(is_valid(g), g, extract(make_valid(g), ibis.literal(3, type="int32")))

    def bounds(g: Any, usable: Any, prefix: str) -> dict[str, Any]:
        # (the bounds of a geometry that isn't checked are null, so it's never joined)
        return {
            f"{prefix}{name}": ibis.ifelse(
                usable, sql_function(backend, name, "float64")(g), no_bound
            )
            for name in ("x_min", "x_max", "y_min", "y_max")
        }

    # The distinct geometries, each with its number of rows, rebuilt from their keys
    distinct = (
        native.select(**{f"{_A}k": key_of(geometry)})
        .group_by(f"{_A}k")
        .aggregate(**{f"{_A}n": ibis._.count()})
    )
    rebuilt = distinct.mutate(**{f"{_A}raw": from_key(distinct[f"{_A}k"])})
    a_usable = polygonal(rebuilt[f"{_A}raw"])
    a = rebuilt.select(
        f"{_A}k",
        f"{_A}n",
        **{f"{_A}g": ibis.ifelse(a_usable, fixed(rebuilt[f"{_A}raw"]), no_geometry)},
        **bounds(rebuilt[f"{_A}raw"], a_usable, _A),
    )

    # Every row (with no `group_by()`, which would make DuckDB 1.5 plan both sides on a CTE)
    b_usable = polygonal(geometry)
    b_columns = {
        f"{_B}k": key_of(geometry),
        f"{_B}g": ibis.ifelse(b_usable, fixed(geometry), no_geometry),
        **bounds(geometry, b_usable, _B),
    }
    if backend == "postgres":
        # (the column itself, for its GiST index, if it isn't a geography)
        b_columns[f"{_B}join"] = raw if raw.type().geotype != "geography" else geometry
    b = native.select(**b_columns)

    if backend == "postgres":
        # (the column is the raw geometry, which may be invalid, so the join is on a distance of
        # 0, which PostGIS computes itself: `ST_Intersects()` raises GEOS's `TopologyException`)
        on = [within(a[f"{_A}g"], b[f"{_B}join"], ibis.literal(0.0))]
    else:
        on = [
            a[f"{_A}x_min"] <= b[f"{_B}x_max"],
            b[f"{_B}x_min"] <= a[f"{_A}x_max"],
            a[f"{_A}y_min"] <= b[f"{_B}y_max"],
            b[f"{_B}y_min"] <= a[f"{_A}y_max"],
        ]
    joined = a.join(b, on)
    ga, gb = joined[f"{_A}g"], joined[f"{_B}g"]
    same = joined[f"{_A}k"] == joined[f"{_B}k"]
    hit = intersects(ga, gb) & ~touches(ga, gb)
    # (the tests are columns after the join, not a filter, which DuckDB would push into it; the
    # area is a column of its own, so that it's computed once)
    area = ibis.cases(
        (same, area_of(ga)),
        (hit.fill_null(False), area_of(intersection(ga, gb))),
        else_=no_bound,
    )
    scored = joined.select(f"{_A}k", f"{_A}n", f"{_B}k", pb_geo_same_=same, pb_geo_area_=area)
    over = ((scored.pb_geo_area_ > max_overlap) & ~scored.pb_geo_area_.isnan()).fill_null(False)
    pairs = scored.select(
        f"{_A}k",
        f"{_A}n",
        f"{_B}k",
        "pb_geo_same_",
        pb_geo_over_=over,
        pb_geo_area_=ibis.ifelse(over, scored.pb_geo_area_, no_bound),
    )

    # Summed for each distinct geometry (a row is paired with its own geometry once for each of
    # its rows, itself included, and the copies overlap each other if the polygon has an area)
    one, zero = ibis.literal(1, type="int64"), ibis.literal(0, type="int64")
    copy = pairs.pb_geo_over_ & pairs.pb_geo_same_
    n = pairs[f"{_A}n"]
    summed = pairs.group_by(f"{_A}k").aggregate(
        pb_geo_n_=n.max(),
        pb_geo_other_=cast(
            Any, ibis.ifelse(pairs.pb_geo_over_ & ~pairs.pb_geo_same_, one, zero)
        ).sum(),
        pb_geo_copy_=cast(Any, ibis.ifelse(copy, one, zero)).max(),
        pb_geo_largest_=cast(
            Any, ibis.ifelse(~pairs.pb_geo_same_ | (n > 1), pairs.pb_geo_area_, no_bound)
        ).max(),
    )
    rows = summed.pb_geo_other_ + summed.pb_geo_copy_ * (summed.pb_geo_n_ - 1)
    reason = ibis.ifelse(
        rows > 0,
        ibis.literal("overlap: ")
        + rows.cast("string")
        + ibis.ifelse(rows == 1, ibis.literal(" row"), ibis.literal(" rows"))
        + ", largest "
        + _sql_area_text(summed.pb_geo_largest_),
        ibis.null("string"),
    )
    summed = summed.mutate(
        pb_geo_rows_=ibis.ifelse(rows > 0, rows, ibis.null("int64")),
        pb_geo_reason_=reason,
        pb_geo_copied_=ibis.ifelse(
            (summed.pb_geo_copy_ == 1) & (summed.pb_geo_n_ > 1), one, ibis.null("int64")
        ),
    )

    def largest_overlaps() -> list[tuple[float, float, float]]:
        # The largest overlaps of two distinct geometries (each pair is once for each row of the
        # second, so they're grouped)
        listed = pairs.mutate(
            pb_geo_listed_=ibis.ifelse(
                pairs.pb_geo_over_ & (pairs[f"{_A}k"] < pairs[f"{_B}k"]),
                pairs.pb_geo_area_,
                no_bound,
            )
        )
        top = (
            listed.group_by([f"{_A}k", f"{_B}k"])
            .aggregate(pb_geo_area_=listed.pb_geo_listed_.max())
            .order_by([ibis.desc("pb_geo_area_"), f"{_A}k", f"{_B}k"])
            .limit(STACKED_SHOWN + 1)
        )
        inside = point_on_surface(
            intersection(fixed(from_key(top[f"{_A}k"])), fixed(from_key(top[f"{_B}k"])))
        )
        found = top.select(
            "pb_geo_area_",
            pb_geo_x_=ibis.ifelse(top.pb_geo_area_.notnull(), inside.x(), no_bound),
            pb_geo_y_=ibis.ifelse(top.pb_geo_area_.notnull(), inside.y(), no_bound),
        ).to_pyarrow()
        return [
            (row["pb_geo_area_"], row["pb_geo_x_"], row["pb_geo_y_"])
            for row in found.to_pylist()
            if row["pb_geo_area_"] is not None
        ]

    keyed = native.mutate(**{_KEY_COLUMN: key_of(geometry)})
    found = summed.select(f"{_A}k", "pb_geo_reason_", "pb_geo_rows_", "pb_geo_copied_")
    results = keyed.left_join(found, keyed[_KEY_COLUMN] == found[f"{_A}k"])
    is_empty = sql_function(backend, "is_empty", "boolean")(geometry)
    unusable = ibis.cases(
        (is_empty, ibis.literal("empty")),
        (~_sql_type_name(geometry, backend).isin(["polygon", "multipolygon"]), "not_polygon"),
        else_=ibis.null("string"),
    )
    results = results.select(
        *[results[c] for c in native.columns],
        **{
            UNUSABLE_COLUMN: unusable,
            REASON_COLUMN: results.pb_geo_reason_,
            _ROWS_COLUMN: results.pb_geo_rows_,
            _COPY_COLUMN: results.pb_geo_copied_,
        },
    )
    return results, largest_overlaps


# ---------------------------------------------------------------------------------------------
# `col_vals_geo_not_overlapping()`
# ---------------------------------------------------------------------------------------------


def _status_counts(results: Any, summed: tuple[str, ...]) -> tuple[dict[Any, int], dict[str, int]]:
    """
    The number of rows of each status, and the sum of each of the columns `summed` (such as the
    number of other rows that the rows overlap, and the number of rows that are copies), in one
    query.
    """
    counted = results.group_by(_STATUS_COLUMN, drop_null_keys=False).agg(
        nw.len().alias("pb_n_"),
        *[nw.col(name).sum().alias(f"pb_sum_{k}_") for k, name in enumerate(summed)],
    )
    if isinstance(counted, nw.LazyFrame):
        counted = counted.collect()
    counts: dict[Any, int] = {}
    sums = dict.fromkeys(summed, 0)
    for row in counted.rows(named=True):
        # (pandas gives NaN for a missing string, and for the sum of no values)
        status = row[_STATUS_COLUMN] if isinstance(row[_STATUS_COLUMN], str) else None
        counts[status] = counts.get(status, 0) + int(row["pb_n_"])
        for k, name in enumerate(summed):
            value = row[f"pb_sum_{k}_"]
            if value is not None and value == value:
                sums[name] += int(value)
    return counts, sums


def _listed_pairs(
    pairs: list[tuple[float, float, float]], in_lon_lat: bool, name: str = "area"
) -> list[dict]:
    """
    The largest overlaps (or the longest invalid edges, with `name="length"`), for the step's
    note: the area of each, a point inside it (or where the edges start), and the country of the
    bundled boundaries that the point is in, in longitude and latitude (with shapely).
    """
    from pointblank._geo import _shapely_or_none

    listed: list[dict[str, Any]] = [
        {name: value, "location": f"({_number_text(x)}, {_number_text(y)})", "country": None}
        for value, x, y in pairs
    ]
    if in_lon_lat and _shapely_or_none() is not None:
        from pointblank._geo_region import countries_at

        in_range = [
            (k, (x, y)) for k, (_, x, y) in enumerate(pairs) if -180 <= x <= 180 and -90 <= y <= 90
        ]
        for (k, _), code in zip(in_range, countries_at([xy for _, xy in in_range])):
            listed[k]["country"] = code
    return listed


def interrogate_geo_not_overlapping(
    tbl: Any, column: str, max_overlap: float, format: str | None, na_pass: bool
) -> tuple[Any, dict[str, Any]]:
    """
    Check that the interior of each polygon of a column meets those of the other rows' polygons
    in an area of no more than `max_overlap` (in the units of the CRS, squared). A polygon inside
    another fails, as do the copies of a polygon (which overlap each other). A geometry that isn't
    a polygon or a multipolygon, or that's empty or can't be decoded, is treated as missing, so
    `na_pass` decides.

    The reason each row fails is in the `pb_reason_` column of the results (`overlap: 2 rows,
    largest 12.5`: the number of other rows that it overlaps, and the area of its largest
    overlap). Returns the results table and, for the step's note, the number of failing rows, the
    number of overlapping pairs of rows, the `STACKED_SHOWN` largest overlaps of two distinct
    polygons (see `_listed_pairs()`) and whether there are more, and the number of rows that are
    copies.
    """
    step = "col_vals_geo_not_overlapping"
    nw_tbl = nw.from_native(tbl)
    was_polars_lazy = is_polars_lazyframe(nw_tbl.to_native())
    for name in (UNUSABLE_COLUMN, _STATUS_COLUMN, _KEY_COLUMN, *_PAIR_COLUMNS):
        _check_step_columns(nw_tbl, [column], step, name)
    crs = _column_or_database_crs(nw_tbl, column)
    kind = geometry_kind(nw_tbl, column, step=step, format=format)
    backend = None
    if kind == SQL:
        import ibis

        backend = ibis.get_backend(nw_tbl.to_native()).name

    found: dict[str, Any] = {}
    if backend in SQL_BACKENDS:
        results, largest_overlaps = _sql_overlaps(nw_tbl.to_native(), column, backend, max_overlap)
        results = nw.from_native(results)
    else:
        results = with_geo_values(
            nw_tbl,
            column,
            step=step,
            added={UNUSABLE_COLUMN: "string", **_PAIR_COLUMNS},
            compute=lambda geometries, counts: _overlaps(geometries, counts, max_overlap, found),
            format=format,
            counted=True,
        )

        def largest_overlaps() -> list[tuple[float, float, float]]:
            return found.get("pairs", [])

    missing = nw.col(column).is_null()
    unusable = nw.col(UNUSABLE_COLUMN)
    reason = nw.col(REASON_COLUMN)
    results = results.with_columns(
        nw.when(missing)
        .then(nw.lit(MISSING_REASON))
        .otherwise(
            nw.when(~unusable.is_null())
            .then(unusable)
            .otherwise(nw.when(~reason.is_null()).then(nw.lit("overlap")))
        )
        .alias(_STATUS_COLUMN),
    ).with_columns(
        nw.when(missing)
        .then(nw.lit(MISSING_REASON))
        .otherwise(
            # (`is_null()` first, since in PyArrow narwhals 2.11 gives null where a condition is
            # null, whatever the `otherwise()`)
            nw.when(unusable.is_null())
            .then(reason)
            .otherwise(
                nw.when(unusable == "not_polygon")
                .then(nw.lit(NOT_POLYGON_REASON))
                .otherwise(unusable)
            )
        )
        .alias(REASON_COLUMN),
        pb_is_good_=nw.when(nw.col(_STATUS_COLUMN).is_null())
        .then(nw.lit(True))
        .otherwise(
            nw.when(nw.col(_STATUS_COLUMN) == "overlap")
            .then(nw.lit(False))
            .otherwise(nw.lit(na_pass))
        ),
    )
    counts, sums = _status_counts(results, (_ROWS_COLUMN, _COPY_COLUMN))
    n_rows, n_copies = sums[_ROWS_COLUMN], sums[_COPY_COLUMN]
    # (a column with no CRS is taken to be in longitude and latitude if its points are in range)
    in_lon_lat = crs is None or is_geographic(crs)
    n_overlapping = counts.get("overlap", 0)
    pairs = largest_overlaps() if n_overlapping else []
    info = {
        "n_overlapping": n_overlapping,
        # (each pair is counted by both of its rows)
        "n_pairs": n_rows // 2,
        "pairs": _listed_pairs(pairs[:STACKED_SHOWN], in_lon_lat),
        "more_pairs": len(pairs) > STACKED_SHOWN,
        "n_copies": n_copies,
        "max_overlap": max_overlap,
        "n_missing": counts.get(MISSING_REASON, 0),
        "n_empty": counts.get("empty", 0),
        "n_undecodable": counts.get("undecodable", 0),
        "n_not_polygon": counts.get("not_polygon", 0),
        "geographic": is_geographic(crs),
        "crs": crs_label(crs),
    }
    results = results.drop([UNUSABLE_COLUMN, _STATUS_COLUMN, _ROWS_COLUMN, _COPY_COLUMN])
    return _lazy_if_needed(results, was_polars_lazy).to_native(), info


# ---------------------------------------------------------------------------------------------
# `col_vals_geo_coverage()`
# ---------------------------------------------------------------------------------------------

# The columns that the coverage gives, with their types: the length of a polygon's invalid edges
# (for the step's note) is taken off with the status, as is the copy
_LENGTH_COLUMN = "pb_geo_length_"
_COVERAGE_COLUMNS = {REASON_COLUMN: "string", _COPY_COLUMN: "int64", _LENGTH_COLUMN: "float64"}


def _coordinate_text(value: float) -> str:
    """A coordinate where invalid edges start, as text (the same as `_sql_edges_reason()`'s)."""
    return _number_text(value + 0.0)


def _edges_reason(length: float, x: float, y: float) -> str:
    return (
        f"coverage: invalid edges {_area_text(length)} long, "
        f"from ({_coordinate_text(x)}, {_coordinate_text(y)})"
    )


def _coverage(
    geometries: Geometries, counts: Any, gap_width: float, found: dict[str, Any]
) -> dict[str, Any]:
    """
    The reason that each geometry fails `col_vals_geo_coverage()` (`None` if it passes), with
    whether it's a copy and the length of its invalid edges (see `_COVERAGE_COLUMNS`), and why it
    can't be checked (`empty`, `undecodable`, or `not_polygon`), with shapely, for geometries that
    each have `counts` rows. `found` gets the longest invalid edges (see `_listed_pairs()`).
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    values = geometries.values
    unusable = np.full(len(values), None, dtype=object)
    out = {name: np.full(len(values), None, dtype=object) for name in _COVERAGE_COLUMNS}
    found["edges"] = []
    present = np.flatnonzero([value is not None for value in values])
    geoms = values[present]
    if len(geoms):
        empty = shapely.is_empty(geoms)
        polygonal = np.isin(shapely.get_type_id(geoms), (3, 6))
        flag = np.full(len(geoms), None, dtype=object)
        flag[~empty & ~polygonal] = "not_polygon"
        flag[empty] = "empty"
        unusable[present] = flag
        rows = present[~empty & polygonal]
        if len(rows):
            computed = _distinct_coverage(values[rows], counts[rows], gap_width, found)
            for name, value in computed.items():
                out[name][rows] = value
    unusable[geometries.undecodable] = "undecodable"
    return {UNUSABLE_COLUMN: unusable, **out}


def _distinct_coverage(
    geoms: Any, counts: Any, gap_width: float, found: dict[str, Any]
) -> dict[str, Any]:
    """The columns of `_COVERAGE_COLUMNS` for `geoms` (polygons), from the distinct ones."""
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    # (the distinct geometries are sorted by their WKB, so ties are in an order that doesn't vary
    # from run to run)
    keys, first, inverse = np.unique(
        shapely.to_wkb(geoms).astype(object), return_index=True, return_inverse=True
    )
    inverse = inverse.reshape(-1)
    weights = np.zeros(len(keys), dtype=np.int64)
    np.add.at(weights, inverse, counts)
    distinct = _polygonal(geoms[first])

    # (a polygon of more than one row is given twice, and its copies' edges are all invalid; GEOS
    # gives the same edges for more copies)
    copies = weights > 1
    # (shapely 2.1 warns of an invalid value whenever `gap_width` is above 0)
    with np.errstate(invalid="ignore"):
        edges = shapely.coverage_invalid_edges(
            np.concatenate([distinct, distinct[copies]]), gap_width=gap_width
        )[: len(keys)]
    invalid = np.flatnonzero(~shapely.is_empty(edges))
    length = shapely.length(edges)
    starts = [shapely.get_coordinates(edges[k])[0] for k in invalid]

    reasons = np.full(len(keys), None, dtype=object)
    lengths = np.full(len(keys), None, dtype=object)
    copy = np.full(len(keys), None, dtype=object)
    reasons[invalid] = [
        _edges_reason(float(length[k]), float(x), float(y)) for k, (x, y) in zip(invalid, starts)
    ]
    lengths[invalid] = length[invalid].tolist()
    copy[copies] = 1

    # (the longest invalid edges of the polygons that aren't copies, and one more to tell if there
    # are more than are listed)
    listed = [
        (float(length[k]), float(x), float(y))
        for k, (x, y) in zip(invalid, starts)
        if not copies[k]
    ]
    found["edges"] = sorted(listed, key=lambda edge: -edge[0])[: STACKED_SHOWN + 1]
    return {
        REASON_COLUMN: reasons[inverse],
        _COPY_COLUMN: copy[inverse],
        _LENGTH_COLUMN: lengths[inverse],
    }


def _version(text: str) -> tuple[int, ...]:
    """The major and minor version of a version's text (`3.12.1-CAPI-1.18.1` is `(3, 12)`)."""
    import re

    found = re.match(r"(\d+)\.(\d+)", str(text))
    return (int(found.group(1)), int(found.group(2))) if found else (0, 0)


def _sql_has_coverage(native: Any, backend: str) -> bool:
    """
    Whether the database has the coverage function: DuckDB from 1.5 (with spatial), and PostGIS
    from 3.4 when it's built with GEOS 3.12 or later (it raises an error with an earlier GEOS).
    """
    import ibis

    if backend == "duckdb":
        return _duckdb_has_function(native, "ST_CoverageInvalidEdges")
    try:
        # (a SQL backend has `sql()`, which the base class of backends doesn't)
        con: Any = ibis.get_backend(native)
        found = (
            con.sql("SELECT postgis_lib_version() AS postgis, postgis_geos_version() AS geos")
            .to_pyarrow()
            .to_pylist()
        )
    except Exception:  # pragma: no cover
        return False
    return (
        bool(found)
        and _version(found[0]["postgis"]) >= (3, 4)
        and _version(found[0]["geos"]) >= (3, 12)
    )


def _sql_edges_reason(length: Any, x: Any, y: Any, backend: str) -> Any:
    """`_edges_reason()` in the database."""
    # (a coordinate of `-0` is written `0`, as `_coordinate_text()` does)
    return (
        "coverage: invalid edges "
        + _sql_area_text(length)
        + " long, from ("
        + _sql_coordinate(x + 0.0, backend, digits=12)
        + ", "
        + _sql_coordinate(y + 0.0, backend, digits=12)
        + ")"
    )


def _sql_coverage(
    native: Any, column: str, backend: str, gap_width: float
) -> tuple[Any, Callable[[], list]]:
    """
    The table with the columns of `_coverage()`, in the database, and a function that gives the
    longest invalid edges (which is run only if there are any).
    """
    import ibis
    import ibis.expr.datatypes as dt

    G = dt.geometry
    geometry = _sql_geometry(native[column], backend)
    if backend == "postgres":
        # (EWKB keeps the SRID, which PostGIS needs for a coverage)
        key_of = _st("ST_AsEWKB", (G,), dt.binary)
        from_key = _st("ST_GeomFromEWKB", (dt.binary,), G)
    else:
        key_of = lambda g: _sql_wkb(g, backend)  # noqa: E731
        from_key = _st("ST_GeomFromWKB", (dt.binary,), G)
    is_valid = _st("ST_IsValid", (G,), dt.boolean)
    make_valid = _st("ST_MakeValid", (G,), G)
    extract = _st("ST_CollectionExtract", (G, dt.int32), G)
    length_of = _st("ST_Length", (G,), dt.float64)
    is_empty = sql_function(backend, "is_empty", "boolean")
    one, no_number = ibis.literal(1, type="int64"), ibis.null("int64")

    def polygonal(g: Any) -> Any:
        is_polygon = _sql_type_name(g, backend).isin(["polygon", "multipolygon"])
        return (~is_empty(g) & is_polygon).fill_null(False)

    # The distinct polygons, each with its number of rows, rebuilt from their keys, made valid
    # (as in `_polygonal()`), and with a second copy of each one of more than one row
    distinct = (
        native.select(pb_geo_k_=key_of(geometry))
        .group_by("pb_geo_k_")
        .aggregate(pb_geo_n_=ibis._.count())
    )
    rebuilt = distinct.mutate(pb_geo_raw_=from_key(distinct.pb_geo_k_))
    rebuilt = rebuilt.filter(polygonal(rebuilt.pb_geo_raw_))
    raw = rebuilt.pb_geo_raw_
    polygons = rebuilt.select(
        "pb_geo_k_",
        "pb_geo_n_",
        pb_geo_g_=ibis.ifelse(
            is_valid(raw), raw, extract(make_valid(raw), ibis.literal(3, "int32"))
        ),
    )
    inputs = polygons.mutate(pb_geo_dup_=ibis.literal(0, type="int64")).union(
        polygons.filter(polygons.pb_geo_n_ > 1).mutate(pb_geo_dup_=one)
    )

    if backend == "postgres":
        # (a window function over all the polygons, with the invalid edges of each, or `NULL`)
        # pyrefly: ignore[no-matching-overload]  # the overloads don't cover `signature=`
        coverage = ibis.udf.agg.builtin(
            lambda g, gap: None, name="ST_CoverageInvalidEdges", signature=((G, dt.float64), G)
        )
        geometry_n = _st("ST_GeometryN", (G, dt.int32), G)
        point_n = _st("ST_PointN", (G, dt.int32), G)
        edged = inputs.mutate(
            pb_geo_e_=coverage(inputs.pb_geo_g_, ibis.literal(float(gap_width))).over(ibis.window())
        )
        edged = edged.filter(edged.pb_geo_dup_ == 0)
        edges = edged.pb_geo_e_
        edged = edged.filter(edges.notnull() & ~is_empty(edges))
        start = point_n(
            geometry_n(edged.pb_geo_e_, ibis.literal(1, "int32")), ibis.literal(1, "int32")
        )
        found = edged.select(
            "pb_geo_k_",
            "pb_geo_n_",
            pb_geo_length_=length_of(edged.pb_geo_e_),
            pb_geo_x_=start.x(),
            pb_geo_y_=start.y(),
        )
    else:
        # (one collection with the invalid edges of each item of the list, in order, which
        # `ST_Dump()` gives with the item's number first in each path)
        coverage = _st("ST_CoverageInvalidEdges", (dt.Array(value_type=G), dt.float64), G)
        dump = _st("ST_Dump", (G,), _dump_type())
        start_point = _st("ST_StartPoint", (G,), G)
        order = [inputs.pb_geo_dup_, inputs.pb_geo_k_]
        listed = inputs.aggregate(
            pb_geo_gs_=inputs.pb_geo_g_.collect(order_by=order),
            pb_geo_ks_=inputs.pb_geo_k_.collect(order_by=order),
            pb_geo_ns_=inputs.pb_geo_n_.collect(order_by=order),
            pb_geo_dups_=inputs.pb_geo_dup_.collect(order_by=order),
        )
        dumped = listed.select(
            "pb_geo_ks_",
            "pb_geo_ns_",
            "pb_geo_dups_",
            pb_geo_u_=dump(coverage(listed.pb_geo_gs_, ibis.literal(float(gap_width)))).unnest(),
        )
        u = dumped.pb_geo_u_
        item = u.path[0] - 1
        parts = dumped.select(
            pb_geo_k_=dumped.pb_geo_ks_[item],
            pb_geo_n_=dumped.pb_geo_ns_[item],
            pb_geo_dup_=dumped.pb_geo_dups_[item],
            pb_geo_part_=ibis.coalesce(u.path[1], 0),
            pb_geo_e_=u.geom,
        )
        parts = parts.filter((parts.pb_geo_dup_ == 0) & ~is_empty(parts.pb_geo_e_))
        start = start_point(parts.pb_geo_e_)
        parts = parts.mutate(pb_geo_x_=start.x(), pb_geo_y_=start.y())
        found = parts.group_by("pb_geo_k_").aggregate(
            pb_geo_n_=parts.pb_geo_n_.max(),
            pb_geo_length_=length_of(parts.pb_geo_e_).sum(),
            pb_geo_x_=parts.pb_geo_x_.argmin(parts.pb_geo_part_),
            pb_geo_y_=parts.pb_geo_y_.argmin(parts.pb_geo_part_),
        )

    found = found.select(
        "pb_geo_k_",
        "pb_geo_n_",
        "pb_geo_length_",
        "pb_geo_x_",
        "pb_geo_y_",
        pb_geo_reason_=_sql_edges_reason(
            found.pb_geo_length_, found.pb_geo_x_, found.pb_geo_y_, backend
        ),
    )

    def longest_edges() -> list[tuple[float, float, float]]:
        # The longest invalid edges of the polygons that aren't copies
        top = (
            found.filter(found.pb_geo_n_ == 1)
            .order_by([ibis.desc("pb_geo_length_"), "pb_geo_k_"])
            .limit(STACKED_SHOWN + 1)
            .select("pb_geo_length_", "pb_geo_x_", "pb_geo_y_")
            .to_pyarrow()
        )
        return [
            (row["pb_geo_length_"], row["pb_geo_x_"], row["pb_geo_y_"]) for row in top.to_pylist()
        ]

    keyed = native.mutate(**{_KEY_COLUMN: key_of(geometry)})
    results = keyed.left_join(found, keyed[_KEY_COLUMN] == found.pb_geo_k_)
    unusable = ibis.cases(
        (is_empty(geometry), ibis.literal("empty")),
        (~_sql_type_name(geometry, backend).isin(["polygon", "multipolygon"]), "not_polygon"),
        else_=ibis.null("string"),
    )
    results = results.select(
        *[results[c] for c in native.columns],
        **{
            UNUSABLE_COLUMN: unusable,
            REASON_COLUMN: results.pb_geo_reason_,
            _COPY_COLUMN: ibis.ifelse(results.pb_geo_n_ > 1, one, no_number),
            _LENGTH_COLUMN: results.pb_geo_length_,
        },
    )
    return results, longest_edges


def interrogate_geo_coverage(
    tbl: Any, column: str, gap_width: float, format: str | None, na_pass: bool
) -> tuple[Any, dict[str, Any]]:
    """
    Check that the polygons of a column form a valid coverage: that the edges of each are valid
    against those of the other rows' polygons (they don't cross into another polygon, they share
    the vertices of the edges they meet, and, with `gap_width` above 0, they don't border a gap
    narrower than it). The copies of a polygon fail. A geometry that isn't a polygon or a
    multipolygon, or that's empty or can't be decoded, is treated as missing, so `na_pass` decides.

    The reason each row fails is in the `pb_reason_` column of the results (`coverage: invalid
    edges 1.99 long, from (0.99, 0)`: the length of its invalid edges, and where they start).
    Returns the results table and, for the step's note, the number of failing rows, the
    `STACKED_SHOWN` longest invalid edges of polygons that aren't copies (see `_listed_pairs()`)
    and whether there are more, and the number of rows that are copies.
    """
    step = "col_vals_geo_coverage"
    nw_tbl = nw.from_native(tbl)
    was_polars_lazy = is_polars_lazyframe(nw_tbl.to_native())
    for name in (UNUSABLE_COLUMN, _STATUS_COLUMN, _KEY_COLUMN, *_COVERAGE_COLUMNS):
        _check_step_columns(nw_tbl, [column], step, name)
    crs = _column_or_database_crs(nw_tbl, column)
    kind = geometry_kind(nw_tbl, column, step=step, format=format)
    backend = None
    if kind == SQL:
        import ibis

        backend = ibis.get_backend(nw_tbl.to_native()).name

    found: dict[str, Any] = {}
    if backend in SQL_BACKENDS and _sql_has_coverage(nw_tbl.to_native(), backend):
        results, longest_edges = _sql_coverage(nw_tbl.to_native(), column, backend, gap_width)
        results = nw.from_native(results)
    else:
        # (DuckDB 1.2 and PostGIS before 3.4 (or with GEOS before 3.12) take the lookup path)
        results = with_geo_values(
            nw_tbl,
            column,
            step=step,
            added={UNUSABLE_COLUMN: "string", **_COVERAGE_COLUMNS},
            compute=lambda geometries, counts: _coverage(geometries, counts, gap_width, found),
            format=format,
            sql_lookup=lambda native, backend: True,
            counted=True,
        )

        def longest_edges() -> list[tuple[float, float, float]]:
            return found.get("edges", [])

    missing = nw.col(column).is_null()
    unusable = nw.col(UNUSABLE_COLUMN)
    reason = nw.col(REASON_COLUMN)
    results = results.with_columns(
        nw.when(missing)
        .then(nw.lit(MISSING_REASON))
        .otherwise(
            nw.when(~unusable.is_null())
            .then(unusable)
            .otherwise(nw.when(~reason.is_null()).then(nw.lit("invalid_edges")))
        )
        .alias(_STATUS_COLUMN),
    ).with_columns(
        nw.when(missing)
        .then(nw.lit(MISSING_REASON))
        .otherwise(
            # (`is_null()` first, since in PyArrow narwhals 2.11 gives null where a condition is
            # null, whatever the `otherwise()`)
            nw.when(unusable.is_null())
            .then(reason)
            .otherwise(
                nw.when(unusable == "not_polygon")
                .then(nw.lit(NOT_POLYGON_REASON))
                .otherwise(unusable)
            )
        )
        .alias(REASON_COLUMN),
        pb_is_good_=nw.when(nw.col(_STATUS_COLUMN).is_null())
        .then(nw.lit(True))
        .otherwise(
            nw.when(nw.col(_STATUS_COLUMN) == "invalid_edges")
            .then(nw.lit(False))
            .otherwise(nw.lit(na_pass))
        ),
    )
    counts, sums = _status_counts(results, (_COPY_COLUMN,))
    # (a column with no CRS is taken to be in longitude and latitude if its points are in range)
    in_lon_lat = crs is None or is_geographic(crs)
    n_invalid = counts.get("invalid_edges", 0)
    edges = longest_edges() if n_invalid else []
    info = {
        "n_invalid": n_invalid,
        "edges": _listed_pairs(edges[:STACKED_SHOWN], in_lon_lat, name="length"),
        "more_edges": len(edges) > STACKED_SHOWN,
        "n_copies": sums[_COPY_COLUMN],
        "gap_width": gap_width,
        "n_missing": counts.get(MISSING_REASON, 0),
        "n_empty": counts.get("empty", 0),
        "n_undecodable": counts.get("undecodable", 0),
        "n_not_polygon": counts.get("not_polygon", 0),
        "geographic": is_geographic(crs),
        "crs": crs_label(crs),
    }
    results = results.drop([UNUSABLE_COLUMN, _STATUS_COLUMN, _COPY_COLUMN, _LENGTH_COLUMN])
    return _lazy_if_needed(results, was_polars_lazy).to_native(), info


# ---------------------------------------------------------------------------------------------
# `col_vals_geo_not_stacked()` with `within=`
# ---------------------------------------------------------------------------------------------


def _near_copies(
    geometries: Geometries, counts: Any, within: float, found: dict[str, Any]
) -> dict[str, Any]:
    """
    The number of rows whose geometry is within a Hausdorff distance of `within` of each geometry
    (its own row included), and why a geometry can't be checked (`empty` or `undecodable`), with
    shapely, for geometries that each have `counts` rows. `found` gets what the note's locations
    are chosen from (see `_distinct_near_copies()`).
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    values = geometries.values
    unusable = np.full(len(values), None, dtype=object)
    near = np.full(len(values), None, dtype=object)
    found.update(keys=[], counts=[], pairs=set())
    present = np.flatnonzero([value is not None for value in values])
    geoms = values[present]
    if len(geoms):
        empty = shapely.is_empty(geoms)
        flag = np.full(len(geoms), None, dtype=object)
        flag[empty] = "empty"
        unusable[present] = flag
        rows = present[~empty]
        if len(rows):
            near[rows] = _distinct_near_copies(
                values[rows], np.asarray(counts)[rows], within, found
            )
    unusable[geometries.undecodable] = "undecodable"
    return {UNUSABLE_COLUMN: unusable, COUNT_COLUMN: near}


def _distinct_near_copies(geoms: Any, counts: Any, within: float, found: dict[str, Any]) -> Any:
    """
    The number of rows within `within` of each of `geoms` (not empty), from the pairs of the
    distinct ones (by their location's key, as `col_vals_geo_not_stacked()` gives it) whose
    geometries are each covered by the other's buffer of `within` (or, for two points, whose
    distance is no more than it). `found` gets the key and the count of each distinct geometry and
    the pairs that are near each other.
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    flat = shapely.normalize(shapely.force_2d(geoms))
    keys, first, inverse = np.unique(
        shapely.to_wkb(flat, hex=True).astype(object), return_index=True, return_inverse=True
    )
    inverse = inverse.reshape(-1)
    weights = np.zeros(len(keys), dtype=np.int64)
    np.add.at(weights, inverse, counts)
    distinct = flat[first]
    invalid = np.flatnonzero(~shapely.is_valid(distinct))
    distinct[invalid] = shapely.make_valid(distinct[invalid])

    i, j = shapely.STRtree(distinct).query(distinct, predicate="dwithin", distance=within)
    keep = i < j
    i, j = i[keep], j[keep]
    near = _near(distinct, i, j, within)
    i, j = i[near], j[near]

    total = weights.copy()
    np.add.at(total, i, weights[j])
    np.add.at(total, j, weights[i])
    found.update(keys=keys.tolist(), counts=total.tolist(), pairs=set(zip(i.tolist(), j.tolist())))
    return total[inverse].astype(object)


def _near(distinct: Any, i: Any, j: Any, within: float) -> Any:
    """
    Whether each pair of geometries (`distinct[i]` and `distinct[j]`, which are within `within` of
    each other) is within a Hausdorff distance of `within`, with shapely.
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    point = shapely.get_type_id(distinct) == 0
    both = point[i] & point[j]
    near = np.zeros(len(i), dtype=bool)
    near[both] = shapely.distance(distinct[i[both]], distinct[j[both]]) <= within
    other = ~both
    if other.any():
        # (each geometry's buffer is made once)
        buffered = np.unique(np.concatenate([i[other], j[other]]))
        buffers = np.full(len(distinct), None, dtype=object)
        buffers[buffered] = shapely.buffer(distinct[buffered], within)
        a, b = i[other], j[other]
        near[other] = shapely.covers(buffers[a], distinct[b]) & shapely.covers(
            buffers[b], distinct[a]
        )
    return near


def _near_keys(keys: list[str], within: float) -> Callable[[str, str], bool]:
    """
    Whether two geometries (by their keys: their WKB as hex) are within a Hausdorff distance of
    `within`, as `_near()` tests them (two points without shapely are tested by their distance,
    and two other geometries aren't taken to be near each other).
    """
    import numpy as np

    from pointblank._geo import _shapely_or_none

    shapely = _shapely_or_none()
    if shapely is None:

        def near_points(a: str, b: str) -> bool:
            if a == b:
                return True
            (_, p), (_, q) = _key_location(a, None), _key_location(b, None)
            if p is None or q is None:
                return False
            dx, dy = p[0] - q[0], p[1] - q[1]
            return dx * dx + dy * dy <= within * within

        return near_points

    geoms = shapely.from_wkb([bytes.fromhex(key) for key in keys])
    invalid = np.flatnonzero(~shapely.is_valid(geoms))
    geoms[invalid] = shapely.make_valid(geoms[invalid])
    index = {key: k for k, key in enumerate(keys)}

    @functools.cache
    def near(a: str, b: str) -> bool:
        if a == b:
            return True
        i, j = np.array([index[a]]), np.array([index[b]])
        return bool(_near(geoms, i, j, within)[0])

    return near


def _spread_out_geometries(
    fetch: Callable[[int], list[tuple[str, int]]],
    near_of: Callable[[list[str]], Callable[[str, str], bool]],
    in_lon_lat: bool,
) -> list[dict[str, Any]]:
    """
    The geometries that the note lists with `within=` (see `spread_out()`), from `fetch(n)`, which
    gives the keys of the `n` with the most rows near them and their numbers of rows.
    """
    from pointblank._geo import _shapely_or_none

    fetched: dict[str, Any] = {}

    def fetch_with_near(limit: int) -> list[tuple[str, int]]:
        candidates = fetch(limit)
        fetched["near"] = near_of([key for key, _ in candidates])
        return candidates

    listed = spread_out(fetch_with_near, lambda a, b: fetched["near"](a, b))
    shapely = _shapely_or_none()
    entries = [(*_key_location(key, shapely), n) for key, n in listed]
    return _with_countries(entries, in_lon_lat)


def _sql_near_copies(
    native: Any, column: str, backend: str, within: float, max_rows: int
) -> tuple[Any, Callable[[int], list[tuple[str, int]]]]:
    """
    The table with the columns of `_near_copies()`, in the database, and a function that gives
    the `n` geometries with the most rows near them, over `max_rows` (see `spread_out()`), by their
    keys.
    """
    import ibis
    import ibis.expr.datatypes as dt

    G = dt.geometry
    raw = native[column]
    geometry = _sql_geometry(raw, backend)
    if backend == "postgres":
        # (EWKB keeps the SRID, which PostGIS needs to compare geometries)
        key_of = _st("ST_AsEWKB", (G,), dt.binary)
        from_key = _st("ST_GeomFromEWKB", (dt.binary,), G)
    else:
        key_of = lambda g: _sql_wkb(g, backend)  # noqa: E731
        from_key = _st("ST_GeomFromWKB", (dt.binary,), G)
    is_valid = _st("ST_IsValid", (G,), dt.boolean)
    make_valid = _st("ST_MakeValid", (G,), G)
    d_within = _st("ST_DWithin", (G, G, dt.float64), dt.boolean)
    distance = _st("ST_Distance", (G, G), dt.float64)
    buffer = _st("ST_Buffer", (G, dt.float64), G)
    covers = _st("ST_Covers", (G, G), dt.boolean)
    is_empty = sql_function(backend, "is_empty", "boolean")
    no_geometry = ibis.null(G)
    no_bound = ibis.null("float64")
    d = ibis.literal(float(within), type="float64")

    def side(g: Any, prefix: str) -> dict[str, Any]:
        # (the geometry, made valid, its bounds, and whether it's a point; all null for a geometry
        # that isn't checked, so it's never joined)
        usable = (~is_empty(g)).fill_null(False)
        return {
            f"{prefix}g": ibis.ifelse(
                usable, ibis.ifelse(is_valid(g), g, make_valid(g)), no_geometry
            ),
            f"{prefix}point": ibis.ifelse(
                usable, _sql_type_name(g, backend) == "point", ibis.null("boolean")
            ),
            **{
                f"{prefix}{name}": ibis.ifelse(
                    usable, sql_function(backend, name, "float64")(g), no_bound
                )
                for name in ("x_min", "x_max", "y_min", "y_max")
            },
        }

    # The distinct geometries, each with its number of rows, rebuilt from their keys
    distinct = (
        native.select(**{f"{_A}k": key_of(geometry)})
        .group_by(f"{_A}k")
        .aggregate(**{f"{_A}n": ibis._.count()})
    )
    rebuilt = distinct.mutate(**{f"{_A}raw": from_key(distinct[f"{_A}k"])})
    a = rebuilt.select(f"{_A}k", f"{_A}n", **side(rebuilt[f"{_A}raw"], _A))

    # Every row (with no `group_by()`, which would make DuckDB 1.5 plan both sides on a CTE)
    b_columns = {f"{_B}k": key_of(geometry), **side(geometry, _B)}
    if backend == "postgres":
        # (the column itself, for its GiST index, if it isn't a geography)
        b_columns[f"{_B}join"] = raw if raw.type().geotype != "geography" else geometry
    b = native.select(**b_columns)

    if backend == "postgres":
        on = [d_within(a[f"{_A}g"], b[f"{_B}join"], d)]
    else:
        on = [
            a[f"{_A}x_min"] - d <= b[f"{_B}x_max"],
            b[f"{_B}x_min"] <= a[f"{_A}x_max"] + d,
            a[f"{_A}y_min"] - d <= b[f"{_B}y_max"],
            b[f"{_B}y_min"] <= a[f"{_A}y_max"] + d,
        ]
    joined = a.join(b, on)
    ga, gb = joined[f"{_A}g"], joined[f"{_B}g"]
    # (the test is a column after the join, not a filter, which DuckDB would push into it)
    near = ibis.cases(
        (joined[f"{_A}k"] == joined[f"{_B}k"], True),
        (joined[f"{_A}point"] & joined[f"{_B}point"], distance(ga, gb) <= d),
        else_=covers(buffer(ga, d), gb) & covers(buffer(gb, d), ga),
    )
    scored = joined.select(f"{_A}k", pb_geo_near_=near.fill_null(ibis.literal(False)))
    one, zero = ibis.literal(1, type="int64"), ibis.literal(0, type="int64")
    summed = scored.group_by(f"{_A}k").aggregate(
        **{COUNT_COLUMN: cast(Any, ibis.ifelse(scored.pb_geo_near_, one, zero)).sum()}
    )

    def fetch(limit: int) -> list[tuple[str, int]]:
        # (by the key of each location, as `col_vals_geo_not_stacked()` gives it, which ties are
        # in the order of)
        over = summed.filter(summed[COUNT_COLUMN] > max_rows)
        keyed = over.select(
            COUNT_COLUMN,
            pb_geo_text_=_sql_geometry_keys(from_key(over[f"{_A}k"]), backend, None)[KEY_COLUMN],
        )
        top = (
            keyed.order_by([ibis.desc(COUNT_COLUMN), "pb_geo_text_"])
            .limit(limit)
            .to_pyarrow()
            .to_pylist()
        )
        return [(row["pb_geo_text_"], int(row[COUNT_COLUMN])) for row in top]

    keyed = native.mutate(**{_KEY_COLUMN: key_of(geometry)})
    results = keyed.left_join(summed, keyed[_KEY_COLUMN] == summed[f"{_A}k"])
    results = results.select(
        *[results[c] for c in native.columns],
        **{
            UNUSABLE_COLUMN: ibis.cases(
                (is_empty(geometry), ibis.literal("empty")), else_=ibis.null("string")
            ),
            COUNT_COLUMN: results[COUNT_COLUMN],
        },
    )
    return results, fetch


def near_copies(
    nw_tbl: Any, column: str, within: float, max_rows: int, format: str | None, in_lon_lat: bool
) -> tuple[Any, Callable[[], list[dict[str, Any]]]]:
    """
    The table with the number of rows within a Hausdorff distance of `within` of each row's
    geometry (its own included) in `COUNT_COLUMN` (null for a geometry that's missing, empty, or
    can't be decoded, with why in `UNUSABLE_COLUMN`), for `col_vals_geo_not_stacked()`, and a
    function that gives the locations that the note lists (see `spread_out()`).
    """
    step = "col_vals_geo_not_stacked"
    kind = geometry_kind(nw_tbl, column, step=step, format=format)
    backend = None
    if kind == SQL:
        import ibis

        backend = ibis.get_backend(nw_tbl.to_native()).name

    if backend in SQL_BACKENDS:
        results, fetch = _sql_near_copies(nw_tbl.to_native(), column, backend, within, max_rows)

        def locations() -> list[dict[str, Any]]:
            return _spread_out_geometries(fetch, lambda keys: _near_keys(keys, within), in_lon_lat)

        return nw.from_native(results), locations

    found: dict[str, Any] = {}
    results = with_geo_values(
        nw_tbl,
        column,
        step=step,
        added={UNUSABLE_COLUMN: "string", COUNT_COLUMN: "int64"},
        compute=lambda geometries, counts: _near_copies(geometries, counts, within, found),
        format=format,
        counted=True,
    )

    def in_memory_locations() -> list[dict[str, Any]]:
        keys, counts, pairs = found["keys"], found["counts"], found["pairs"]
        order = sorted(
            (k for k in range(len(keys)) if counts[k] > max_rows),
            key=lambda k: (-counts[k], keys[k]),
        )
        index = {key: k for k, key in enumerate(keys)}

        def fetch(limit: int) -> list[tuple[str, int]]:
            return [(keys[k], counts[k]) for k in order[:limit]]

        def near(a: str, b: str) -> bool:
            i, j = sorted((index[a], index[b]))
            return i == j or (i, j) in pairs

        return _spread_out_geometries(fetch, lambda _: near, in_lon_lat)

    return results, in_memory_locations


# ---------------------------------------------------------------------------------------------
# `col_vals_geo_not_dangling()`
# ---------------------------------------------------------------------------------------------

# The reason of a geometry that isn't a line or a multiline, which has no ends
NOT_LINE_REASON = "not a line"

# The columns that the dangles give, with their types: the number of a line's dangling ends (for
# the step's note) is taken off with the status
_ENDS_COLUMN = "pb_geo_ends_"
_DANGLE_COLUMNS = {REASON_COLUMN: "string", _ENDS_COLUMN: "int64"}


def _dangle_reason(ends: int, x: float, y: float, distance: float) -> str:
    where = f"({_coordinate_text(x)}, {_coordinate_text(y)}), {_area_text(distance)} from a line"
    if ends == 1:
        return f"dangle: end at {where}"
    return f"dangle: {ends} ends, first at {where}"


def _dangles(geometries: Geometries, counts: Any, tolerance: float) -> dict[str, Any]:
    """
    The reason that each geometry fails `col_vals_geo_not_dangling()` (`None` if it passes), with
    its number of dangling ends (see `_DANGLE_COLUMNS`), and why it can't be checked (`empty`,
    `undecodable`, or `not_line`), with shapely, for geometries that each have `counts` rows.
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    values = geometries.values
    unusable = np.full(len(values), None, dtype=object)
    out = {name: np.full(len(values), None, dtype=object) for name in _DANGLE_COLUMNS}
    present = np.flatnonzero([value is not None for value in values])
    geoms = values[present]
    if len(geoms):
        empty = shapely.is_empty(geoms)
        # (a linear ring, which a WKB can't hold but shapely can, is a closed line)
        lines = np.isin(shapely.get_type_id(geoms), (1, 2, 5))
        flag = np.full(len(geoms), None, dtype=object)
        flag[~empty & ~lines] = "not_line"
        flag[empty] = "empty"
        unusable[present] = flag
        rows = present[~empty & lines]
        if len(rows):
            computed = _distinct_dangles(values[rows], np.asarray(counts)[rows], tolerance)
            for name, value in computed.items():
                out[name][rows] = value
    unusable[geometries.undecodable] = "undecodable"
    return {UNUSABLE_COLUMN: unusable, **out}


def _distinct_dangles(geoms: Any, counts: Any, tolerance: float) -> dict[str, Any]:
    """
    The columns of `_DANGLE_COLUMNS` for `geoms` (lines), from the ends of the parts of the
    distinct ones: an end dangles if it meets no other part (of any row) but is within `tolerance`
    of one. A closed part has no ends, and the ends of a line of more than one row meet its copies.
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    keys, first, inverse = np.unique(
        shapely.to_wkb(geoms).astype(object), return_index=True, return_inverse=True
    )
    inverse = inverse.reshape(-1)
    weights = np.zeros(len(keys), dtype=np.int64)
    np.add.at(weights, inverse, counts)
    distinct = geoms[first]

    # The parts of the distinct lines (in order, so that a line's parts are together), and the
    # start and the end of each part that isn't closed, of a line of one row
    parts, owner = shapely.get_parts(distinct, return_index=True)
    kept = ~shapely.is_empty(parts)
    parts, owner = parts[kept], owner[kept]
    has_ends = np.flatnonzero(~shapely.is_closed(parts) & (weights[owner] == 1))
    ends = np.concatenate(
        [shapely.get_point(parts[has_ends], 0), shapely.get_point(parts[has_ends], -1)]
    )
    end_part = np.concatenate([has_ends, has_ends])
    end_number = np.repeat([0, 1], len(has_ends))

    # The parts within `tolerance` of each end, other than its own
    i, j = shapely.STRtree(parts).query(ends, predicate="dwithin", distance=tolerance)
    other = j != end_part[i]
    i, j = i[other], j[other]
    meets = np.zeros(len(ends), dtype=bool)
    meets[i[shapely.intersects(ends[i], parts[j])]] = True
    nearest = np.full(len(ends), np.inf)
    np.fmin.at(nearest, i, shapely.distance(ends[i], parts[j]))
    dangling = np.flatnonzero(~meets & (nearest <= tolerance))

    # Each line's dangling ends, the first of which (by its part, and the start before the end)
    # is given in the reason
    dangling = dangling[np.lexsort((end_number[dangling], end_part[dangling]))]
    line = owner[end_part[dangling]]
    n_ends = np.bincount(line, minlength=len(keys))
    lines, first_end = np.unique(line, return_index=True)
    reasons = np.full(len(keys), None, dtype=object)
    numbers = np.full(len(keys), None, dtype=object)
    for k, e in zip(lines, dangling[first_end]):
        reasons[k] = _dangle_reason(
            int(n_ends[k]),
            float(shapely.get_x(ends[e])),
            float(shapely.get_y(ends[e])),
            float(nearest[e]),
        )
    numbers[lines] = n_ends[lines].tolist()
    return {REASON_COLUMN: reasons[inverse], _ENDS_COLUMN: numbers[inverse]}


def _sql_dangle_where(x: Any, y: Any, distance: Any, backend: str) -> Any:
    """Where an end dangles, and how far from a line, in the database (see `_dangle_reason()`)."""
    import ibis

    # (a coordinate of `-0` is written `0`, as `_coordinate_text()` does; a distance of 0, from an
    # end that's off a line only by rounding, isn't given to `_sql_area_text()`, whose logarithm
    # PostgreSQL can't take)
    far = distance > 0
    return (
        "("
        + _sql_coordinate(x + 0.0, backend, digits=12)
        + ", "
        + _sql_coordinate(y + 0.0, backend, digits=12)
        + "), "
        + ibis.ifelse(far, _sql_area_text(ibis.ifelse(far, distance, 1.0)), ibis.literal("0"))
        + " from a line"
    )


def _sql_dangles(native: Any, column: str, backend: str, tolerance: float) -> Any:
    """The table with the columns of `_dangles()`, in the database."""
    import ibis
    import ibis.expr.datatypes as dt

    G = dt.geometry
    raw = native[column]
    geometry = _sql_geometry(raw, backend)
    if backend == "postgres":
        # (EWKB keeps the SRID, which PostGIS needs to compare geometries)
        key_of = _st("ST_AsEWKB", (G,), dt.binary)
        from_key = _st("ST_GeomFromEWKB", (dt.binary,), G)
    else:
        key_of = lambda g: _sql_wkb(g, backend)  # noqa: E731
        from_key = _st("ST_GeomFromWKB", (dt.binary,), G)
    intersects = _st("ST_Intersects", (G, G), dt.boolean)
    distance = _st("ST_Distance", (G, G), dt.float64)
    d_within = _st("ST_DWithin", (G, G, dt.float64), dt.boolean)
    start_point = _st("ST_StartPoint", (G,), G)
    end_point = _st("ST_EndPoint", (G,), G)
    is_closed = _st("ST_IsClosed", (G,), dt.boolean)
    is_empty = sql_function(backend, "is_empty", "boolean")
    no_geometry = ibis.null(G)
    no_bound = no_distance = ibis.null("float64")
    t = ibis.literal(float(tolerance), type="float64")

    def lines(g: Any) -> Any:
        is_line = _sql_type_name(g, backend).isin(["linestring", "multilinestring"])
        return (~is_empty(g) & is_line).fill_null(False)

    def parts_of(table: Any, line: str, kept: list[str], prefix: str) -> Any:
        # (each part of the lines of `line`, with its number from 1, in the order that
        # `shapely.get_parts()` gives them in)
        if backend == "postgres":
            count_parts = _st("ST_NumGeometries", (G,), dt.int64)
            geometry_n = _st("ST_GeometryN", (G, dt.int32), G)
            numbered = table.select(
                *kept,
                line,
                **{f"{prefix}part": ibis.range(1, count_parts(table[line]) + 1, 1).unnest()},
            )
            part = numbered[f"{prefix}part"]
            return numbered.select(
                *kept,
                f"{prefix}part",
                **{f"{prefix}g": geometry_n(numbered[line], part.cast("int32"))},
            )
        dump = _st("ST_Dump", (G,), _dump_type())
        dumped = table.select(*kept, pb_geo_u_=dump(table[line]).unnest())
        u = dumped.pb_geo_u_
        return dumped.select(
            *kept,
            **{f"{prefix}part": ibis.coalesce(u.path[0], 1).cast("int64"), f"{prefix}g": u.geom},
        )

    # The ends of the parts that aren't closed of the distinct lines of one row (a line of more
    # than one row meets its copies), rebuilt from their keys; with no filter, whose estimate
    # makes DuckDB 1.5 plan a `PIECEWISE_MERGE_JOIN` (on one of the bounds) rather than an
    # `IE_JOIN`, so an end that isn't checked has no point, and isn't joined
    distinct = (
        native.select(**{f"{_A}k": key_of(geometry)})
        .group_by(f"{_A}k")
        .aggregate(**{f"{_A}n": ibis._.count()})
    )
    rebuilt = distinct.mutate(**{f"{_A}raw": from_key(distinct[f"{_A}k"])})
    a_usable = (rebuilt[f"{_A}n"] == 1) & lines(rebuilt[f"{_A}raw"])
    rebuilt = rebuilt.select(
        f"{_A}k", **{f"{_A}line": ibis.ifelse(a_usable, rebuilt[f"{_A}raw"], no_geometry)}
    )
    parts = parts_of(rebuilt, f"{_A}line", [f"{_A}k"], _A)
    # (the start and the end of each part, from an array rather than a union, which DuckDB 1.5
    # would plan on a CTE)
    ends = parts.mutate(**{f"{_A}end": ibis.array([0, 1]).unnest()})
    g = ends[f"{_A}g"]
    point = ibis.cases(
        (is_empty(g) | is_closed(g), no_geometry),
        (ends[f"{_A}end"] == 0, start_point(g)),
        else_=end_point(g),
    )
    ends = ends.select(f"{_A}k", f"{_A}part", f"{_A}end", **{f"{_A}p": point})
    a = ends.mutate(**{f"{_A}x": ends[f"{_A}p"].x(), f"{_A}y": ends[f"{_A}p"].y()})

    # Every row (with no `group_by()`, which would make DuckDB 1.5 plan both sides on a CTE): in
    # DuckDB, its parts, joined to the ends on their bounds grown by `tolerance`; in PostGIS, its
    # line, joined on `ST_DWithin()` of the column itself, for its GiST index (if it isn't a
    # geography), and split into its parts after the join
    b_line = ibis.ifelse(lines(geometry), geometry, no_geometry)
    if backend == "postgres":
        join = raw if raw.type().geotype != "geography" else geometry
        b = native.select(**{f"{_B}k": key_of(geometry), f"{_B}line": b_line, f"{_B}join": join})
        rows = a.join(b, [d_within(a[f"{_A}p"], b[f"{_B}join"], t)])
        joined = parts_of(rows, f"{_B}line", [*a.columns, f"{_B}k"], _B)
    else:
        b = native.select(**{f"{_B}k": key_of(geometry), f"{_B}line": b_line})
        b = parts_of(b, f"{_B}line", [f"{_B}k"], _B)
        # (an empty part has no bounds, so it isn't joined)
        b_usable = ~is_empty(b[f"{_B}g"])
        b = b.mutate(
            **{
                f"{_B}{name}": ibis.ifelse(
                    b_usable, sql_function(backend, name, "float64")(b[f"{_B}g"]), no_bound
                )
                for name in ("x_min", "x_max", "y_min", "y_max")
            }
        )
        joined = a.join(
            b,
            [
                a[f"{_A}x"] - t <= b[f"{_B}x_max"],
                b[f"{_B}x_min"] <= a[f"{_A}x"] + t,
                a[f"{_A}y"] - t <= b[f"{_B}y_max"],
                b[f"{_B}y_min"] <= a[f"{_A}y"] + t,
            ],
        )

    # Whether each end meets each part near it, other than its own, and how far it is from it (the
    # tests are columns after the join, not a filter, which DuckDB would push into it; an empty
    # part, whose distance DuckDB gives as 0, is never near)
    pa, pb = joined[f"{_A}p"], joined[f"{_B}g"]
    own = (joined[f"{_A}k"] == joined[f"{_B}k"]) & (joined[f"{_A}part"] == joined[f"{_B}part"])
    skipped = own | is_empty(pb)
    one, zero = ibis.literal(1, type="int64"), ibis.literal(0, type="int64")
    scored = joined.select(
        f"{_A}k",
        f"{_A}part",
        f"{_A}end",
        f"{_A}x",
        f"{_A}y",
        pb_geo_meets_=ibis.ifelse(skipped, zero, ibis.ifelse(intersects(pa, pb), one, zero)),
        pb_geo_d_=ibis.ifelse(skipped, no_distance, distance(pa, pb)),
    )
    by_end = scored.group_by([f"{_A}k", f"{_A}part", f"{_A}end"]).aggregate(
        pb_geo_x_=scored[f"{_A}x"].max(),
        pb_geo_y_=scored[f"{_A}y"].max(),
        pb_geo_meets_=scored.pb_geo_meets_.max(),
        pb_geo_d_=scored.pb_geo_d_.min(),
    )
    dangling = by_end.filter((by_end.pb_geo_meets_ == 0) & (by_end.pb_geo_d_ <= t))

    # Each line's dangling ends, the first of which (by its part, and the start before the end) is
    # given in the reason
    order = dangling[f"{_A}part"] * 2 + dangling[f"{_A}end"]
    found = dangling.group_by(f"{_A}k").aggregate(
        pb_geo_ends_=dangling.count(),
        pb_geo_x_=dangling.pb_geo_x_.argmin(order),
        pb_geo_y_=dangling.pb_geo_y_.argmin(order),
        pb_geo_d_=dangling.pb_geo_d_.argmin(order),
    )
    found = found.select(
        f"{_A}k",
        "pb_geo_ends_",
        pb_geo_where_=_sql_dangle_where(found.pb_geo_x_, found.pb_geo_y_, found.pb_geo_d_, backend),
    )
    found = found.select(
        f"{_A}k",
        "pb_geo_ends_",
        pb_geo_reason_=ibis.ifelse(
            found.pb_geo_ends_ == 1,
            "dangle: end at " + found.pb_geo_where_,
            "dangle: "
            + found.pb_geo_ends_.cast("string")
            + " ends, first at "
            + found.pb_geo_where_,
        ),
    )

    keyed = native.mutate(**{_KEY_COLUMN: key_of(geometry)})
    results = keyed.left_join(found, keyed[_KEY_COLUMN] == found[f"{_A}k"])
    unusable = ibis.cases(
        (is_empty(geometry), ibis.literal("empty")),
        (~_sql_type_name(geometry, backend).isin(["linestring", "multilinestring"]), "not_line"),
        else_=ibis.null("string"),
    )
    return results.select(
        *[results[c] for c in native.columns],
        **{
            UNUSABLE_COLUMN: unusable,
            REASON_COLUMN: results.pb_geo_reason_,
            _ENDS_COLUMN: results.pb_geo_ends_,
        },
    )


def interrogate_geo_not_dangling(
    tbl: Any, column: str, tolerance: float, format: str | None, na_pass: bool
) -> tuple[Any, dict[str, Any]]:
    """
    Check that no end of each line of a column dangles: that each end of each of its parts (other
    than a closed one, which has no ends) meets another line, of another row or another part of
    its own, or is more than `tolerance` (in the units of the CRS) from every other line. An end
    near a line that it doesn't meet is one that undershoots or overshoots it. A geometry that
    isn't a line or a multiline, or that's empty or can't be decoded, is treated as missing, so
    `na_pass` decides; it isn't a line that an end can meet either.

    The reason each row fails is in the `pb_reason_` column of the results (`dangle: end at (5,
    0.3), 0.3 from a line`, or `dangle: 2 ends, first at ...`: where its first dangling end is,
    and how far it is from the nearest line). Returns the results table and, for the step's note,
    the number of failing rows and the number of their dangling ends.
    """
    step = "col_vals_geo_not_dangling"
    nw_tbl = nw.from_native(tbl)
    was_polars_lazy = is_polars_lazyframe(nw_tbl.to_native())
    for name in (UNUSABLE_COLUMN, _STATUS_COLUMN, _KEY_COLUMN, *_DANGLE_COLUMNS):
        _check_step_columns(nw_tbl, [column], step, name)
    crs = _column_or_database_crs(nw_tbl, column)
    kind = geometry_kind(nw_tbl, column, step=step, format=format)
    backend = None
    if kind == SQL:
        import ibis

        backend = ibis.get_backend(nw_tbl.to_native()).name

    if backend in SQL_BACKENDS:
        results = nw.from_native(_sql_dangles(nw_tbl.to_native(), column, backend, tolerance))
    else:
        results = with_geo_values(
            nw_tbl,
            column,
            step=step,
            added={UNUSABLE_COLUMN: "string", **_DANGLE_COLUMNS},
            compute=lambda geometries, counts: _dangles(geometries, counts, tolerance),
            format=format,
            counted=True,
        )

    missing = nw.col(column).is_null()
    unusable = nw.col(UNUSABLE_COLUMN)
    reason = nw.col(REASON_COLUMN)
    results = results.with_columns(
        nw.when(missing)
        .then(nw.lit(MISSING_REASON))
        .otherwise(
            nw.when(~unusable.is_null())
            .then(unusable)
            .otherwise(nw.when(~reason.is_null()).then(nw.lit("dangle")))
        )
        .alias(_STATUS_COLUMN),
    ).with_columns(
        nw.when(missing)
        .then(nw.lit(MISSING_REASON))
        .otherwise(
            # (`is_null()` first, since in PyArrow narwhals 2.11 gives null where a condition is
            # null, whatever the `otherwise()`)
            nw.when(unusable.is_null())
            .then(reason)
            .otherwise(
                nw.when(unusable == "not_line").then(nw.lit(NOT_LINE_REASON)).otherwise(unusable)
            )
        )
        .alias(REASON_COLUMN),
        pb_is_good_=nw.when(nw.col(_STATUS_COLUMN).is_null())
        .then(nw.lit(True))
        .otherwise(
            nw.when(nw.col(_STATUS_COLUMN) == "dangle")
            .then(nw.lit(False))
            .otherwise(nw.lit(na_pass))
        ),
    )
    counts, sums = _status_counts(results, (_ENDS_COLUMN,))
    info = {
        "n_dangling": counts.get("dangle", 0),
        "n_ends": sums[_ENDS_COLUMN],
        "tolerance": tolerance,
        "n_missing": counts.get(MISSING_REASON, 0),
        "n_empty": counts.get("empty", 0),
        "n_undecodable": counts.get("undecodable", 0),
        "n_not_line": counts.get("not_line", 0),
        "geographic": is_geographic(crs),
        "crs": crs_label(crs),
    }
    results = results.drop([UNUSABLE_COLUMN, _STATUS_COLUMN, _ENDS_COLUMN])
    return _lazy_if_needed(results, was_polars_lazy).to_native(), info


# ---------------------------------------------------------------------------------------------
# `col_vals_geo_noded()`
# ---------------------------------------------------------------------------------------------

# The columns that the crossings give, with their types: whether a line's reason is a stretch that
# it shares with another line (1 if so), and whether it's one of the copies of a line (for the
# step's note), which are taken off with the status
_STRETCH_COLUMN = "pb_geo_stretch_"
_CROSSING_COLUMNS = {REASON_COLUMN: "string", _STRETCH_COLUMN: "int64", _COPY_COLUMN: "int64"}

# What a line meets another at, in its reason, for each setting of `at=`
_CROSSING_AT = {"vertices": "a vertex", "ends": "an end"}


def _crossing_reason(points: int, x: float, y: float, at: str) -> str:
    where = f"({_coordinate_text(x)}, {_coordinate_text(y)})"
    if points == 1:
        return f"crossing: meets a line at {where}, not at {_CROSSING_AT[at]}"
    return f"crossing: meets lines at {points} points, first at {where}, none at {_CROSSING_AT[at]}"


def _stretch_reason(length: float, x: float, y: float) -> str:
    return (
        f"crossing: shares {_area_text(length)} of a line, "
        f"from ({_coordinate_text(x)}, {_coordinate_text(y)})"
    )


def _crossings(geometries: Geometries, counts: Any, at: str) -> dict[str, Any]:
    """
    The reason that each geometry fails `col_vals_geo_noded()` (`None` if it passes), with whether
    the reason is a shared stretch and whether it's a copy (see `_CROSSING_COLUMNS`), and why it
    can't be checked (`empty`, `undecodable`, or `not_line`), with shapely, for geometries that
    each have `counts` rows.
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    values = geometries.values
    unusable = np.full(len(values), None, dtype=object)
    out = {name: np.full(len(values), None, dtype=object) for name in _CROSSING_COLUMNS}
    present = np.flatnonzero([value is not None for value in values])
    geoms = values[present]
    if len(geoms):
        empty = shapely.is_empty(geoms)
        # (a linear ring, which a WKB can't hold but shapely can, is a closed line)
        lines = np.isin(shapely.get_type_id(geoms), (1, 2, 5))
        flag = np.full(len(geoms), None, dtype=object)
        flag[~empty & ~lines] = "not_line"
        flag[empty] = "empty"
        unusable[present] = flag
        rows = present[~empty & lines]
        if len(rows):
            computed = _distinct_crossings(values[rows], np.asarray(counts)[rows], at)
            for name, value in computed.items():
                out[name][rows] = value
    unusable[geometries.undecodable] = "undecodable"
    return {UNUSABLE_COLUMN: unusable, **out}


def _distinct_crossings(geoms: Any, counts: Any, at: str) -> dict[str, Any]:
    """
    The columns of `_CROSSING_COLUMNS` for `geoms` (lines), from the parts of the distinct ones:
    each part is paired with every other part that it meets (of any row, its own included), and
    with itself for a line of more than one row. A part fails where the intersection of a pair has
    a stretch, or a point that isn't one of the part's vertices (or ends, with `at="ends"`). A
    line's reason gives its longest stretch, from its lowest vertex (by x, then y), or else the
    number of its points and the lowest of them.
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    keys, first, inverse = np.unique(
        shapely.to_wkb(geoms).astype(object), return_index=True, return_inverse=True
    )
    inverse = inverse.reshape(-1)
    weights = np.zeros(len(keys), dtype=np.int64)
    np.add.at(weights, inverse, counts)
    distinct = geoms[first]

    # The parts of the distinct lines, and the pairs of them that meet (a part of a line of more
    # than one row meets its copy)
    parts, owner = shapely.get_parts(distinct, return_index=True)
    kept = ~shapely.is_empty(parts)
    parts, owner = parts[kept], owner[kept]
    i, j = shapely.STRtree(parts).query(parts, predicate="intersects")
    other = i != j
    copied = np.flatnonzero(weights[owner] > 1)
    i = np.concatenate([i[other], copied])
    j = np.concatenate([j[other], copied])

    # The pieces of each pair's intersection: its stretches, with the pair's length of them, and
    # its points
    pieces, pair = shapely.get_parts(shapely.intersection(parts[i], parts[j]), return_index=True)
    pieces, piece = shapely.get_parts(pieces, return_index=True)
    pair = pair[piece]
    kept = ~shapely.is_empty(pieces)
    pieces, pair = pieces[kept], pair[kept]
    kind = shapely.get_type_id(pieces)
    linear = np.isin(kind, (1, 2))
    length = np.zeros(len(i))
    np.add.at(length, pair[linear], shapely.length(pieces[linear]))
    stretch_xy, vertex = shapely.get_coordinates(pieces[linear], return_index=True)
    stretch_pair = pair[linear][vertex]

    # The points that aren't the part's vertices (or ends)
    points, point_pair = pieces[kind == 0], pair[kind == 0]
    if at == "ends":
        own = shapely.union(shapely.get_point(parts, 0), shapely.get_point(parts, -1))
    else:
        own = shapely.extract_unique_points(parts)
    off = ~shapely.intersects(points, own[i[point_pair]])
    points, point_pair = points[off], point_pair[off]

    # Each line's marks: the vertices of its stretches (kind 0), each with its pair's length, and
    # its points (kind 1), once each, the first of which (by kind, the longest stretch, x and y)
    # is given in the reason
    line = np.concatenate([owner[i[stretch_pair]], owner[i[point_pair]]])
    mark_kind = np.repeat([0, 1], [len(stretch_pair), len(point_pair)])
    mark_length = np.concatenate([length[stretch_pair], np.zeros(len(point_pair))])
    x = np.concatenate([stretch_xy[:, 0], shapely.get_x(points)])
    y = np.concatenate([stretch_xy[:, 1], shapely.get_y(points)])
    order = np.lexsort((y, x, -mark_length, mark_kind, line))
    line, mark_kind, mark_length, x, y = (
        line[order],
        mark_kind[order],
        mark_length[order],
        x[order],
        y[order],
    )
    lines, first_mark = np.unique(line, return_index=True)
    is_point = mark_kind == 1
    marked = np.unique(np.stack([line[is_point], x[is_point], y[is_point]], axis=1), axis=0)
    n_points = np.bincount(marked[:, 0].astype(np.int64), minlength=len(keys))

    reasons = np.full(len(keys), None, dtype=object)
    stretch = np.full(len(keys), None, dtype=object)
    copy = np.full(len(keys), None, dtype=object)
    for k, m in zip(lines, first_mark):
        if mark_kind[m] == 0:
            reasons[k] = _stretch_reason(float(mark_length[m]), float(x[m]), float(y[m]))
            stretch[k] = 1
        else:
            reasons[k] = _crossing_reason(int(n_points[k]), float(x[m]), float(y[m]), at)
    copy[weights > 1] = 1
    return {
        REASON_COLUMN: reasons[inverse],
        _STRETCH_COLUMN: stretch[inverse],
        _COPY_COLUMN: copy[inverse],
    }


def _sql_crossings(native: Any, column: str, backend: str, at: str) -> Any:
    """The table with the columns of `_crossings()`, in the database."""
    import ibis
    import ibis.expr.datatypes as dt

    G = dt.geometry
    raw = native[column]
    geometry = _sql_geometry(raw, backend)
    if backend == "postgres":
        # (EWKB keeps the SRID, which PostGIS needs to compare geometries)
        key_of = _st("ST_AsEWKB", (G,), dt.binary)
        from_key = _st("ST_GeomFromEWKB", (dt.binary,), G)
    else:
        key_of = lambda g: _sql_wkb(g, backend)  # noqa: E731
        from_key = _st("ST_GeomFromWKB", (dt.binary,), G)
    intersects = _st("ST_Intersects", (G, G), dt.boolean)
    intersection = _st("ST_Intersection", (G, G), G)
    difference = _st("ST_Difference", (G, G), G)
    extract = _st("ST_CollectionExtract", (G, dt.int32), G)
    points_of = _st("ST_Points", (G,), G)
    length_of = _st("ST_Length", (G,), dt.float64)
    start_point = _st("ST_StartPoint", (G,), G)
    end_point = _st("ST_EndPoint", (G,), G)
    d_within = _st("ST_DWithin", (G, G, dt.float64), dt.boolean)
    is_empty = sql_function(backend, "is_empty", "boolean")
    no_geometry = ibis.null(G)
    no_bound = ibis.null("float64")
    one, zero = ibis.literal(1, type="int64"), ibis.literal(0, type="int64")
    no_number = ibis.null("int64")

    def lines(g: Any) -> Any:
        is_line = _sql_type_name(g, backend).isin(["linestring", "multilinestring"])
        return (~is_empty(g) & is_line).fill_null(False)

    def parts_of(table: Any, line: str, kept: list[str], prefix: str) -> Any:
        # (each part of the geometries of `line`, with its number from 1, in the order that
        # `shapely.get_parts()` gives them in)
        if backend == "postgres":
            count_parts = _st("ST_NumGeometries", (G,), dt.int64)
            geometry_n = _st("ST_GeometryN", (G, dt.int32), G)
            numbered = table.select(
                *kept,
                line,
                **{f"{prefix}part": ibis.range(1, count_parts(table[line]) + 1, 1).unnest()},
            )
            part = numbered[f"{prefix}part"]
            return numbered.select(
                *kept,
                f"{prefix}part",
                **{f"{prefix}g": geometry_n(numbered[line], part.cast("int32"))},
            )
        dump = _st("ST_Dump", (G,), _dump_type())
        dumped = table.select(*kept, pb_geo_u_=dump(table[line]).unnest())
        u = dumped.pb_geo_u_
        return dumped.select(
            *kept,
            **{f"{prefix}part": ibis.coalesce(u.path[0], 1).cast("int64"), f"{prefix}g": u.geom},
        )

    def bounded(table: Any, prefix: str) -> Any:
        # (an empty part has no bounds, so it isn't joined; with no filter, whose estimate makes
        # DuckDB 1.5 plan a `PIECEWISE_MERGE_JOIN`)
        usable = ~is_empty(table[f"{prefix}g"])
        return table.mutate(
            **{
                f"{prefix}{name}": ibis.ifelse(
                    usable, sql_function(backend, name, "float64")(table[f"{prefix}g"]), no_bound
                )
                for name in ("x_min", "x_max", "y_min", "y_max")
            }
        )

    # The parts of the distinct lines, each with its line's number of rows, rebuilt from their keys
    distinct = (
        native.select(**{f"{_A}k": key_of(geometry)})
        .group_by(f"{_A}k")
        .aggregate(**{f"{_A}n": ibis._.count()})
    )
    rebuilt = distinct.mutate(**{f"{_A}raw": from_key(distinct[f"{_A}k"])})
    rebuilt = rebuilt.select(
        f"{_A}k",
        f"{_A}n",
        **{f"{_A}line": ibis.ifelse(lines(rebuilt[f"{_A}raw"]), rebuilt[f"{_A}raw"], no_geometry)},
    )
    a = parts_of(rebuilt, f"{_A}line", [f"{_A}k", f"{_A}n"], _A)

    # Every row (with no `group_by()`, which would make DuckDB 1.5 plan both sides on a CTE): in
    # DuckDB, its parts, joined to the distinct parts on their bounds; in PostGIS, its line,
    # joined on `ST_DWithin()` of the column itself with a distance of 0, for its GiST index (if
    # it isn't a geography), and split into its parts after the join
    b_line = ibis.ifelse(lines(geometry), geometry, no_geometry)
    if backend == "postgres":
        join = raw if raw.type().geotype != "geography" else geometry
        b = native.select(**{f"{_B}k": key_of(geometry), f"{_B}line": b_line, f"{_B}join": join})
        rows = a.join(b, [d_within(a[f"{_A}g"], b[f"{_B}join"], ibis.literal(0.0))])
        joined = parts_of(rows, f"{_B}line", [*a.columns, f"{_B}k"], _B)
    else:
        a = bounded(a, _A)
        b = native.select(**{f"{_B}k": key_of(geometry), f"{_B}line": b_line})
        b = bounded(parts_of(b, f"{_B}line", [f"{_B}k"], _B), _B)
        joined = a.join(
            b,
            [
                a[f"{_A}x_min"] <= b[f"{_B}x_max"],
                b[f"{_B}x_min"] <= a[f"{_A}x_max"],
                a[f"{_A}y_min"] <= b[f"{_B}y_max"],
                b[f"{_B}y_min"] <= a[f"{_A}y_max"],
            ],
        )

    # The intersection of each part with each part that it meets, other than itself (but with its
    # copies, for a line of more than one row): its stretches, and its points that aren't the
    # part's vertices (or ends); the tests are columns after the join, not a filter, which DuckDB
    # would push into it
    pa, pb = joined[f"{_A}g"], joined[f"{_B}g"]
    own = (
        (joined[f"{_A}k"] == joined[f"{_B}k"])
        & (joined[f"{_A}part"] == joined[f"{_B}part"])
        & (joined[f"{_A}n"] == 1)
    )
    skipped = own | is_empty(pa) | is_empty(pb)
    meeting = ibis.ifelse(
        skipped, no_geometry, ibis.ifelse(intersects(pa, pb), intersection(pa, pb), no_geometry)
    )
    met = joined.select(
        f"{_A}k",
        f"{_A}n",
        f"{_A}g",
        pb_geo_m_=meeting,
    )
    stretches = extract(met.pb_geo_m_, ibis.literal(2, "int32"))
    met = met.mutate(pb_geo_length_=length_of(stretches).fill_null(0.0), pb_geo_s_=stretches)
    met_points = extract(met.pb_geo_m_, ibis.literal(1, "int32"))
    if at == "ends":
        off = difference(
            difference(met_points, start_point(met[f"{_A}g"])), end_point(met[f"{_A}g"])
        )
    else:
        off = difference(met_points, points_of(met[f"{_A}g"]))
    # (a line's marks: the vertices of its stretches, or else its points; as a multipoint, which
    # gives no part when it's empty)
    stretched = met.pb_geo_length_ > 0
    marks = met.select(
        f"{_A}k",
        f"{_A}n",
        "pb_geo_length_",
        pb_geo_kind_=ibis.ifelse(stretched, zero, one),
        pb_geo_marks_=points_of(ibis.ifelse(stretched, met.pb_geo_s_, off)),
    )
    marks = parts_of(
        marks, "pb_geo_marks_", [f"{_A}k", f"{_A}n", "pb_geo_kind_", "pb_geo_length_"], "pb_geo_p_"
    )
    marks = marks.select(
        f"{_A}k",
        f"{_A}n",
        "pb_geo_kind_",
        "pb_geo_length_",
        pb_geo_x_=marks.pb_geo_p_g.x(),
        pb_geo_y_=marks.pb_geo_p_g.y(),
    )

    # Each mark once, and the first of each line's (by kind, the longest stretch, x and y), with
    # its number of points
    marks = marks.group_by([f"{_A}k", "pb_geo_kind_", "pb_geo_x_", "pb_geo_y_"]).aggregate(
        **{f"{_A}n": marks[f"{_A}n"].max()}, pb_geo_length_=marks.pb_geo_length_.max()
    )
    by_line = ibis.window(
        group_by=f"{_A}k",
        order_by=["pb_geo_kind_", ibis.desc("pb_geo_length_"), "pb_geo_x_", "pb_geo_y_"],
    )
    marks = marks.mutate(
        pb_geo_rank_=ibis.row_number().over(by_line),
        pb_geo_points_=marks.pb_geo_kind_.sum().over(ibis.window(group_by=f"{_A}k")),
    )
    found = marks.filter(marks.pb_geo_rank_ == 0)
    # (the length of a point, 0, isn't given to `_sql_area_text()`, whose logarithm PostgreSQL
    # can't take)
    length = found.pb_geo_length_
    length = ibis.ifelse(length > 0, length, ibis.literal(1.0))
    where = (
        "("
        + _sql_coordinate(found.pb_geo_x_ + 0.0, backend, digits=12)
        + ", "
        + _sql_coordinate(found.pb_geo_y_ + 0.0, backend, digits=12)
        + ")"
    )
    found = found.select(
        f"{_A}k",
        f"{_A}n",
        "pb_geo_kind_",
        pb_geo_reason_=ibis.cases(
            (
                found.pb_geo_kind_ == 0,
                "crossing: shares " + _sql_area_text(length) + " of a line, from " + where,
            ),
            (
                found.pb_geo_points_ == 1,
                "crossing: meets a line at " + where + f", not at {_CROSSING_AT[at]}",
            ),
            else_="crossing: meets lines at "
            + found.pb_geo_points_.cast("string")
            + " points, first at "
            + where
            + f", none at {_CROSSING_AT[at]}",
        ),
    )

    keyed = native.mutate(**{_KEY_COLUMN: key_of(geometry)})
    results = keyed.left_join(found, keyed[_KEY_COLUMN] == found[f"{_A}k"])
    unusable = ibis.cases(
        (is_empty(geometry), ibis.literal("empty")),
        (~_sql_type_name(geometry, backend).isin(["linestring", "multilinestring"]), "not_line"),
        else_=ibis.null("string"),
    )
    return results.select(
        *[results[c] for c in native.columns],
        **{
            UNUSABLE_COLUMN: unusable,
            REASON_COLUMN: results.pb_geo_reason_,
            _STRETCH_COLUMN: ibis.ifelse(results.pb_geo_kind_ == 0, one, no_number),
            _COPY_COLUMN: ibis.ifelse(results[f"{_A}n"] > 1, one, no_number),
        },
    )


def interrogate_geo_noded(
    tbl: Any, column: str, at: str, format: str | None, na_pass: bool
) -> tuple[Any, dict[str, Any]]:
    """
    Check that each line of a column meets the other lines only at its vertices (or only at its
    ends, with `at="ends"`): that each part of it meets every other line, of another row or
    another part of its own, at points that are its vertices (or ends), and shares no stretch with
    any (so the copies of a line fail). A line that crosses itself isn't checked. A geometry that
    isn't a line or a multiline, or that's empty or can't be decoded, is treated as missing, so
    `na_pass` decides; it isn't a line that another can meet either.

    The reason each row fails is in the `pb_reason_` column of the results (`crossing: meets a
    line at (1, 1), not at a vertex`, `crossing: meets lines at 3 points, first at ...`, or
    `crossing: shares 1.5 of a line, from (1, 0)`). Returns the results table and, for the step's
    note, the number of failing rows, of those that share a stretch, and of those that are copies.
    """
    step = "col_vals_geo_noded"
    nw_tbl = nw.from_native(tbl)
    was_polars_lazy = is_polars_lazyframe(nw_tbl.to_native())
    for name in (UNUSABLE_COLUMN, _STATUS_COLUMN, _KEY_COLUMN, *_CROSSING_COLUMNS):
        _check_step_columns(nw_tbl, [column], step, name)
    crs = _column_or_database_crs(nw_tbl, column)
    kind = geometry_kind(nw_tbl, column, step=step, format=format)
    backend = None
    if kind == SQL:
        import ibis

        backend = ibis.get_backend(nw_tbl.to_native()).name

    if backend in SQL_BACKENDS:
        results = nw.from_native(_sql_crossings(nw_tbl.to_native(), column, backend, at))
    else:
        results = with_geo_values(
            nw_tbl,
            column,
            step=step,
            added={UNUSABLE_COLUMN: "string", **_CROSSING_COLUMNS},
            compute=lambda geometries, counts: _crossings(geometries, counts, at),
            format=format,
            counted=True,
        )

    missing = nw.col(column).is_null()
    unusable = nw.col(UNUSABLE_COLUMN)
    reason = nw.col(REASON_COLUMN)
    results = results.with_columns(
        nw.when(missing)
        .then(nw.lit(MISSING_REASON))
        .otherwise(
            nw.when(~unusable.is_null())
            .then(unusable)
            .otherwise(nw.when(~reason.is_null()).then(nw.lit("crossing")))
        )
        .alias(_STATUS_COLUMN),
    ).with_columns(
        nw.when(missing)
        .then(nw.lit(MISSING_REASON))
        .otherwise(
            # (`is_null()` first, since in PyArrow narwhals 2.11 gives null where a condition is
            # null, whatever the `otherwise()`)
            nw.when(unusable.is_null())
            .then(reason)
            .otherwise(
                nw.when(unusable == "not_line").then(nw.lit(NOT_LINE_REASON)).otherwise(unusable)
            )
        )
        .alias(REASON_COLUMN),
        pb_is_good_=nw.when(nw.col(_STATUS_COLUMN).is_null())
        .then(nw.lit(True))
        .otherwise(
            nw.when(nw.col(_STATUS_COLUMN) == "crossing")
            .then(nw.lit(False))
            .otherwise(nw.lit(na_pass))
        ),
    )
    counts, sums = _status_counts(results, (_STRETCH_COLUMN, _COPY_COLUMN))
    info = {
        "n_crossing": counts.get("crossing", 0),
        "n_shared": sums[_STRETCH_COLUMN],
        "n_copies": sums[_COPY_COLUMN],
        "at": at,
        "n_missing": counts.get(MISSING_REASON, 0),
        "n_empty": counts.get("empty", 0),
        "n_undecodable": counts.get("undecodable", 0),
        "n_not_line": counts.get("not_line", 0),
        "geographic": is_geographic(crs),
        "crs": crs_label(crs),
    }
    results = results.drop([UNUSABLE_COLUMN, _STATUS_COLUMN, _STRETCH_COLUMN, _COPY_COLUMN])
    return _lazy_if_needed(results, was_polars_lazy).to_native(), info
