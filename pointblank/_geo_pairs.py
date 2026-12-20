"""
The checks across rows of a geometry column: `col_vals_geo_not_overlapping()`.

A row's result depends on the other rows, so the pairs of rows that may meet are found first:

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
"""

from __future__ import annotations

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
    MISSING_REASON,
    STACKED_SHOWN,
    UNUSABLE_COLUMN,
    _column_or_database_crs,
    _lazy_if_needed,
    _number_text,
    _sql_geometry,
    _sql_type_name,
    _st,
    is_geographic,
)
from pointblank._interrogation import REASON_COLUMN, _check_step_columns

# The reason of a geometry that isn't a polygon or a multipolygon, which has no overlap
NOT_POLYGON_REASON = "not a polygon"

# The column of the results of a `col_vals_geo_not_overlapping()` step with what each row is
# (`missing`, `empty`, `undecodable`, `not_polygon`, or `overlap`, and null for a polygon that
# passes); it's taken off once the rows are counted by it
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


def _status_counts(results: Any) -> tuple[dict[Any, int], int, int]:
    """
    The number of rows of each status, the number of other rows that the rows overlap, and the
    number of rows that are copies, in one query.
    """
    counted = results.group_by(_STATUS_COLUMN, drop_null_keys=False).agg(
        nw.len().alias("pb_n_"),
        nw.col(_ROWS_COLUMN).sum().alias("pb_rows_"),
        nw.col(_COPY_COLUMN).sum().alias("pb_copies_"),
    )
    if isinstance(counted, nw.LazyFrame):
        counted = counted.collect()
    counts: dict[Any, int] = {}
    n_rows = n_copies = 0
    for row in counted.rows(named=True):
        # (pandas gives NaN for a missing string, and for the sum of no values)
        status = row[_STATUS_COLUMN] if isinstance(row[_STATUS_COLUMN], str) else None
        counts[status] = counts.get(status, 0) + int(row["pb_n_"])
        for name, value in (("rows", row["pb_rows_"]), ("copies", row["pb_copies_"])):
            if value is not None and value == value:
                if name == "rows":
                    n_rows += int(value)
                else:
                    n_copies += int(value)
    return counts, n_rows, n_copies


def _listed_pairs(pairs: list[tuple[float, float, float]], in_lon_lat: bool) -> list[dict]:
    """
    The largest overlaps, for the step's note: the area of each, a point inside it, and the
    country of the bundled boundaries that the point is in, in longitude and latitude (with
    shapely).
    """
    from pointblank._geo import _shapely_or_none

    listed: list[dict[str, Any]] = [
        {"area": area, "location": f"({_number_text(x)}, {_number_text(y)})", "country": None}
        for area, x, y in pairs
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
    counts, n_rows, n_copies = _status_counts(results)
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
