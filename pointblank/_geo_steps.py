"""
The checks of `col_vals_geo_valid()`, `col_vals_geo_type()`, `col_vals_geo_in_region()`,
`col_geo_crs_match()`, `col_vals_geo_precision()`, `col_vals_geo_not_stacked()`,
`col_vals_geo_speed()`, and `col_vals_geo_not_isolated()`, and the measures of `pb.geo.area()` and
the other `pb.geo` measures.

The column of a step is a geometry column (see `pointblank._geo`) or a `pb.geo.point()` of two
numeric columns. The checks of points that need no geometry (the range, the (0, 0) check, a
bounding box, the decimals, and the rows at each location) are Narwhals expressions, on every
backend. A polygon region is checked with a
prepared shapely geometry in memory, and in the database by joining each geometry to its cell of
the region's grid (see `pointblank._geo_region.grid_cells()`).

The points within `within=` of each other (for `col_vals_geo_not_stacked()`) are found by a join
in Narwhals too: each distinct location, in its cell of a grid with sides of `within`, is joined
to the locations in its cell and the 8 around it, and kept if it's near enough. The geometries
within `within=` of each other are found with the pairs of `pointblank._geo_pairs`. The points
with too few others within `max_distance=` (for `col_vals_geo_not_isolated()`) are found by a
grid join as well, on a grid of side `max_distance / √2`, whose crowded cells pass outright (see
`_isolated_counts()`), and other geometries with the pairs of `pointblank._geo_pairs`.
"""

from __future__ import annotations

import functools
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import narwhals as nw
from narwhals.dependencies import is_polars_lazyframe

from pointblank._geo import (
    GEO_INSTALL_HINT,
    SQL,
    SQL_BACKENDS,
    ROW_SQL_BACKENDS,
    Geometries,
    _is_missing,
    column_crs,
    column_orientation,
    crs_label,
    geometries_as_text,
    geometry_kind,
    is_bigquery_geography,
    require_shapely,
    sql_function,
    with_geo_values,
)
from pointblank._interrogation import (
    REASON_COLUMN,
    StepEvaluationError,
    _check_lazy_backend,
    _check_step_columns,
    _distinct_with_counts,
    _safe_is_nan_or_null_expr,
    _value_lookup,
    _with_eager_columns,
)
from pointblank.geo import GeoPoint

# The column of the results of a `col_vals_geo_in_region()` step that says where each geometry
# is (see `REGION_STATUSES`); it's taken off once the step's counts are made, and the results
# keep the reason that each row fails in `pb_reason_` (see `REGION_REASONS`)
STATUS_COLUMN = "pb_geo_status_"

# Where a geometry is, for `col_vals_geo_in_region()` (a missing value has none)
# (`out_swapped` and `out_sign` are failing geometries that would be inside the region with x and
# y swapped, or with the sign of x, y, or both changed, `in_margin` is a passing one that's
# inside a country region only within the margin around its boundary, see `COUNTRY_BUFFER`, and
# `no_region` is one whose row's key has no region, for a region in each row)
REGION_STATUSES = (
    "in",
    "in_margin",
    "out",
    "out_swapped",
    "out_sign",
    "empty",
    "undecodable",
    "no_region",
)

# The reason in `pb_reason_` of each status of `col_vals_geo_in_region()` that can fail (by
# whether the coordinates are longitude and latitude, for `out_swapped`), and of a missing value
REGION_REASONS = {
    "out": "outside",
    "out_swapped": ("outside: inside with x and y swapped", "outside: inside with lat/lon swapped"),
    "out_sign": "outside: inside with a sign changed",
    "empty": "empty",
    "undecodable": "undecodable",
}
MISSING_REASON = "missing"

# The reason of a row whose key has no region, for a region in each row of country codes and of
# the keys of a table's polygons (it ends with the key, in quotes)
NO_REGION_REASONS = ("region: no boundary for '", "region: no polygon for '")

# The columns of the results of a region in each row of country codes with the location of each
# geometry outside its region (a point on its surface), for the countries where they are in the
# note; they're taken off with `STATUS_COLUMN`
LOCATION_COLUMNS = ("pb_geo_lx_", "pb_geo_ly_")

# The number of the distinct keys and locations of the failing rows of a region in each row whose
# countries are found for the note (the most common ones)
LOCATIONS_FETCHED = 10_000

# The number of the pairs of the country given and the country found, and of the keys without a
# region, that the note gives
PAIRS_SHOWN = 5

# The reasons that a geometry fails `col_vals_geo_valid()`, by code, in the order they're checked
# (a reason can have a detail after the code: an invalid geometry's is the kind of problem that
# shapely or the database finds, with where it is, e.g., `invalid: self-intersection at (0.5,
# 0.5)`, where the database says, and the others are as `antimeridian: jump at (179.9, -17)`,
# `orientation: exterior ring clockwise`, and `crs_area: outside the area of use of EPSG:2227`; a
# missing value's reason is `missing`, which isn't counted with these)
VALID_REASONS = {
    "undecodable": "can't be decoded",
    "invalid": "invalid",
    "empty": "empty",
    "out_of_range": "out of range",
    "null_island": "at (0, 0)",
    "antimeridian": "with a jump across the antimeridian",
    "orientation": "wound the wrong way",
    "degrees": "apparently in degrees",
    "crs_area": "outside the CRS's area of use",
}

# The reasons of a polygon wound the wrong way, by the orientation that `orientation=` asks for:
# that of an exterior ring, and that of a hole (a polygon with both gets the first)
ORIENTATION_REASONS = {
    "ccw": ("orientation: exterior ring clockwise", "orientation: hole counterclockwise"),
    "cw": ("orientation: exterior ring counterclockwise", "orientation: hole clockwise"),
}

# The latitude from which both ends of a segment are taken to be at a pole, where a segment can
# cross every longitude (as along the edge of Antarctica)
_POLAR_LATITUDE = 89.999

# The geographic CRSs known without pyproj
_GEOGRAPHIC_CRS = {
    "EPSG:4326",
    "OGC:CRS84",
    "EPSG:4269",
    "OGC:CRS83",
    "EPSG:4258",
    "EPSG:4283",
    "EPSG:7844",
    "EPSG:4617",
    "EPSG:4979",
}


def is_geographic(crs: Any) -> bool:
    """Whether a CRS is geographic (in degrees of longitude and latitude); `False` if unknown."""
    if crs is None:
        return False
    if hasattr(crs, "is_geographic"):
        return bool(crs.is_geographic)
    try:
        import json

        # pyrefly: ignore[missing-import]  # optional dependency
        import pyproj

        return bool(
            pyproj.CRS.from_user_input(
                json.dumps(crs) if isinstance(crs, dict) else crs
            ).is_geographic
        )
    except Exception:
        return crs_label(crs) in _GEOGRAPHIC_CRS


# ---------------------------------------------------------------------------------------------
# Points
# ---------------------------------------------------------------------------------------------


def _point_exprs(nw_tbl: Any, point: GeoPoint, step: str) -> tuple[nw.Expr, nw.Expr, nw.Expr]:
    """The longitude, the latitude, and whether the point is missing, of a `pb.geo.point()`."""
    schema = nw_tbl.collect_schema()
    for name in point.columns:
        dtype = schema[name]
        if not dtype.is_numeric():
            raise StepEvaluationError(
                f"The column {name!r} of `{point}` in the {step}() step isn't numeric (it's "
                f"{dtype})."
            )
    lon, lat = nw.col(point.lon), nw.col(point.lat)
    # (a NaN coordinate is missing, as it is in the other checks)
    missing = _safe_is_nan_or_null_expr(nw_tbl, lon, point.lon) | _safe_is_nan_or_null_expr(
        nw_tbl, lat, point.lat
    )
    return lon, lat, missing


def _first_case(cases: list[tuple[nw.Expr, str]]) -> nw.Expr:
    """The code of the first case that holds (null if none does)."""
    # (a `when()` without `otherwise()` gives the nulls: a null literal is the text "None" with
    # pandas in older Narwhals; and a condition that's null is taken to be false, since with
    # PyArrow in older Narwhals it gives a null rather than the `otherwise()`)
    condition, code = cases[-1]
    expr = nw.when(condition).then(nw.lit(code))
    for condition, code in reversed(cases[:-1]):
        expr = nw.when(condition.fill_null(False)).then(nw.lit(code)).otherwise(expr)
    return expr


def _first_of(cases: list[tuple[nw.Expr, str]], missing: nw.Expr) -> nw.Expr:
    """The code of the first case that holds (null if none does, or if the value is missing)."""
    return nw.when(~missing).then(_first_case(cases))


def _bbox_expr(x: nw.Expr, y: nw.Expr, bbox: tuple, boundary: bool) -> nw.Expr:
    """Whether a point is in a bounding box (one with `xmin > xmax` crosses the antimeridian)."""
    xmin, ymin, xmax, ymax = bbox

    def above(a: nw.Expr, b: float) -> nw.Expr:
        return a >= b if boundary else a > b

    def below(a: nw.Expr, b: float) -> nw.Expr:
        return a <= b if boundary else a < b

    in_y = above(y, ymin) & below(y, ymax)
    if xmin <= xmax:
        return above(x, xmin) & below(x, xmax) & in_y
    return ((above(x, xmin) & (x <= 180)) | ((x >= -180) & below(x, xmax))) & in_y


# ---------------------------------------------------------------------------------------------
# Counting
# ---------------------------------------------------------------------------------------------


def _value_counts(nw_tbl: Any, column: str) -> dict[Any, int]:
    """The number of rows with each value of a column (with `None` for the missing values)."""
    return {values[0]: n for values, n in _combination_counts(nw_tbl, [column]).items()}


def _combination_counts(nw_tbl: Any, columns: list[str]) -> dict[tuple, int]:
    """
    The number of rows with each combination of the values of text columns (with `None` for the
    missing values), in one query.
    """
    counted = nw_tbl.group_by(*columns, drop_null_keys=False).agg(nw.len().alias("pb_n_"))
    if isinstance(counted, nw.LazyFrame):
        counted = counted.collect()
    counts: dict[tuple, int] = {}
    for row in counted.rows(named=True):
        # (pandas gives NaN for a missing string)
        values = tuple(row[c] if isinstance(row[c], str) else None for c in columns)
        counts[values] = counts.get(values, 0) + int(row["pb_n_"])
    return counts


def _count(nw_tbl: Any, condition: nw.Expr) -> int:
    # (not with a cast of the condition, since PostgreSQL can't cast a boolean to a `BIGINT`)
    ones = (
        nw.when(condition).then(nw.lit(1, dtype=nw.Int64())).otherwise(nw.lit(0, dtype=nw.Int64()))
    )
    counted = nw_tbl.select(ones.sum().alias("pb_n_"))
    if isinstance(counted, nw.LazyFrame):
        counted = counted.collect()
    return int(counted.item(0, "pb_n_") or 0)


def _lazy_if_needed(results: Any, was_polars_lazy: bool) -> Any:
    return results.lazy() if was_polars_lazy and isinstance(results, nw.DataFrame) else results


# ---------------------------------------------------------------------------------------------
# `col_vals_geo_valid()`
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ValidChecks:
    """
    What `col_vals_geo_valid()` checks of the geometries of a column (see `VALID_REASONS`), from
    the step's options and the column's CRS.
    """

    allow_empty: bool = False
    allow_null_island: bool = False
    # (whether the coordinates must be in [-180, 180] x [-90, 90])
    geographic: bool = False
    # (`"geographic"`, `"unknown"` for a column with no CRS, whose geometries are checked when
    # their coordinates are in range, or `None` for no check)
    antimeridian: str | None = None
    orientation: str | None = None
    # (the orientation that a GeoParquet file declares, whose polygons that break it are counted
    # but don't fail, when `orientation=` isn't given)
    declared: str | None = None
    # (the area of use of a projected CRS, in its units, and the name of the CRS, with
    # `crs_area=True`)
    crs_box: tuple[float, float, float, float] | None = None
    crs_name: str | None = None


# The column of the results of a `col_vals_geo_valid()` step that says which polygons break the
# orientation that a GeoParquet file declares; it's taken off once it's counted
DECLARED_COLUMN = "pb_geo_declared_"


def _flat_parts(geoms: Any) -> tuple[Any, Any]:
    """
    The points, lines, and polygons that geometries are made of, in order (with the parts of a
    multi-part geometry or a collection where it was), and the index of the geometry of each.
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    parts, owner = shapely.get_parts(geoms, return_index=True)
    while (nested := shapely.get_type_id(parts) >= 4).any():
        inner, k = shapely.get_parts(parts[nested], return_index=True)
        # (a stable sort by the position of each part, or of the part that it's in)
        order = np.argsort(
            np.concatenate([np.flatnonzero(~nested), np.flatnonzero(nested)[k]]), kind="stable"
        )
        parts = np.concatenate([parts[~nested], inner])[order]
        owner = np.concatenate([owner[~nested], owner[nested][k]])[order]
    return parts, owner


def _orientation_reasons(geoms: Any, orientation: str) -> Any:
    """
    The reason that each geometry's polygons are wound the wrong way for `orientation` (`"ccw"`
    for counterclockwise exterior rings and clockwise holes, or `"cw"`), or `None`.
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    reasons = np.full(len(geoms), None, dtype=object)
    parts, owner = _flat_parts(geoms)
    polygons = shapely.get_type_id(parts) == 3
    rings, polygon = shapely.get_rings(parts[polygons], return_index=True)
    if not len(rings):
        return reasons
    ring_owner = owner[polygons][polygon]
    # (the first ring of each polygon is its exterior)
    exterior = np.concatenate([[True], polygon[1:] != polygon[:-1]])
    ccw = shapely.is_ccw(rings)
    wrong = np.where(exterior, ccw != (orientation == "ccw"), ccw == (orientation == "ccw"))
    exterior_reason, hole_reason = ORIENTATION_REASONS[orientation]
    reasons[ring_owner[wrong & ~exterior]] = hole_reason
    reasons[ring_owner[wrong & exterior]] = exterior_reason
    return reasons


def _antimeridian_reasons(geoms: Any) -> Any:
    """
    The reason of each geometry with a segment that jumps across the antimeridian (more than 180
    degrees of longitude), with where the first such segment starts, or `None`. A segment with both
    ends at a pole, or both on the antimeridian (as the edge of a box of the world has), passes.
    The lines come before the rings of the polygons.
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    reasons = np.full(len(geoms), None, dtype=object)
    parts, owner = _flat_parts(geoms)
    types = shapely.get_type_id(parts)
    polygons = types == 3
    linear = (types == 1) | (types == 2)
    rings, polygon = shapely.get_rings(parts[polygons], return_index=True)
    lines = np.concatenate([parts[linear], rings])
    line_owner = np.concatenate([owner[linear], owner[polygons][polygon]])
    coords, line = shapely.get_coordinates(lines, return_index=True)
    if len(coords) < 2:
        return reasons
    x, y = coords[:, 0], coords[:, 1]
    with np.errstate(invalid="ignore"):
        polar = (np.abs(y[:-1]) >= _POLAR_LATITUDE) & (np.abs(y[1:]) >= _POLAR_LATITUDE)
        along = (np.abs(x[:-1]) == 180) & (np.abs(x[1:]) == 180)
        jump = (line[1:] == line[:-1]) & (np.abs(np.diff(x)) > 180) & ~polar & ~along
    starts = np.flatnonzero(jump)
    if not len(starts):
        return reasons
    # (the first segment of each geometry that jumps)
    owners, first = np.unique(line_owner[line[starts]], return_index=True)
    reasons[owners] = [f"antimeridian: jump at ({x[k]:.6g}, {y[k]:.6g})" for k in starts[first]]
    return reasons


def _valid_reasons(geometries: Geometries, checks: ValidChecks) -> dict[str, Any]:
    """
    The reason that each geometry is invalid (or `None`), with shapely, and with a declared
    orientation (see `ValidChecks.declared`), whether each one breaks it.
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    values = geometries.values
    reasons = np.full(len(values), None, dtype=object)
    declared = np.full(len(values), None, dtype=object)
    present = np.array([value is not None for value in values], dtype=bool)
    geoms = values[present]
    found = np.full(len(geoms), None, dtype=object)
    if len(geoms):
        empty = shapely.is_empty(geoms)
        bounds = shapely.bounds(geoms)
        xmin, ymin, xmax, ymax = bounds.T
        with np.errstate(invalid="ignore"):
            at_origin = ~empty & np.all(bounds == 0, axis=1)
            out_of_range = ~empty & ((xmin < -180) | (xmax > 180) | (ymin < -90) | (ymax > 90))
            in_range = ~empty & ~out_of_range
            wide = ~empty & (xmax - xmin > 180)
        # (in reverse order of the checks, so that the first that fails is kept)
        if checks.crs_box is not None:
            x0, y0, x1, y1 = checks.crs_box
            with np.errstate(invalid="ignore"):
                outside = ~empty & ((xmin < x0) | (xmax > x1) | (ymin < y0) | (ymax > y1))
            found[outside] = f"crs_area: outside the area of use of {checks.crs_name}"
            found[in_range] = "degrees"
        if checks.orientation is not None:
            wound = _orientation_reasons(geoms, checks.orientation)
            found[wound != None] = wound[wound != None]  # noqa: E711
        if checks.antimeridian is not None:
            # (only a geometry over 180 degrees wide can have such a segment)
            candidates = np.flatnonzero(
                wide & in_range if checks.antimeridian == "unknown" else wide
            )
            if len(candidates):
                jumps = _antimeridian_reasons(geoms[candidates])
                found[candidates[jumps != None]] = jumps[jumps != None]  # noqa: E711
        if not checks.allow_null_island:
            found[at_origin] = "null_island"
        if checks.geographic:
            found[out_of_range] = "out_of_range"
        if not checks.allow_empty:
            found[empty] = "empty"
        invalid = ~shapely.is_valid(geoms)
        found[invalid] = [
            invalid_reason(reason) for reason in shapely.is_valid_reason(geoms[invalid])
        ]
        if checks.declared is not None:
            declared[present] = _orientation_reasons(geoms, checks.declared) != None  # noqa: E711
    reasons[present] = found
    reasons[geometries.undecodable] = "undecodable"
    computed = {REASON_COLUMN: reasons}
    if checks.declared is not None:
        computed[DECLARED_COLUMN] = declared
    return computed


_GEOS_REASON = re.compile(r"^\s*(?P<kind>[^\[]*?)\s*(\[(?P<x>\S+)\s+(?P<y>\S+)(\s+\S+)?\])?\s*$")


def invalid_reason(reason: str | None) -> str:
    """
    The reason of an invalid geometry in `pb_reason_`, from the one that GEOS (or PostGIS) gives:
    `Self-intersection[-76.950000001 44.2]` is `invalid: self-intersection at (-76.95, 44.2)`.
    """
    match = _GEOS_REASON.match(reason or "")
    if match is None or not match["kind"]:
        return "invalid"
    text = f"invalid: {match['kind'].lower()}"
    if match["x"] is not None:
        try:
            x, y = float(match["x"]), float(match["y"])
        except ValueError:
            return text
        text += f" at ({x:.6g}, {y:.6g})"
    return text


def _sql_parts(geometry: Any, backend: str, dimension: int) -> Any:
    """
    The lines (`dimension` 1) or polygons (2) that a geometry is made of, in order: an array of
    them in DuckDB, and a multi-part geometry of them in PostGIS (whose `ST_CollectionExtract()`
    gives all those of a collection, where DuckDB's gives a single geometry as it is).
    """
    import ibis.expr.datatypes as dt

    if backend == "postgres":
        extract = _st("ST_CollectionExtract", (dt.geometry, dt.int32), dt.geometry)
        return extract(geometry, dimension + 1)
    dump = _st(
        "ST_Dump",
        (dt.geometry,),
        _dump_type(),
    )
    dimension_of = _st("ST_Dimension", (dt.geometry,), dt.int32)
    return (
        dump(geometry)
        .filter(lambda part: dimension_of(part.geom) == dimension)
        .map(lambda part: part.geom)
    )


def _dump_type() -> Any:
    """The type of DuckDB's `ST_Dump()`: an array of the parts, with the path to each."""
    import ibis.expr.datatypes as dt

    path = dt.Array(value_type=dt.int32)
    return dt.Array(value_type=dt.Struct.from_tuples([("geom", dt.geometry), ("path", path)]))


def _sql_each(parts: Any, backend: str, function: Callable[[Any], Any]) -> Any:
    """An array of `function` of each of the parts of `_sql_parts()` (or of the rings of them)."""
    import ibis
    import ibis.expr.datatypes as dt

    if backend == "postgres":
        count = _st("ST_NumGeometries", (dt.geometry,), dt.int64)
        nth = _st("ST_GeometryN", (dt.geometry, dt.int32), dt.geometry)
        # (the names of the lambdas' parameters are those of the SQL, which mustn't be the same as
        # those of a lambda in `function`)
        return ibis.range(1, count(parts) + 1, 1).map(
            lambda part_number: function(nth(parts, part_number.cast("int32")))
        )
    return parts.map(function)


def _sql_orientation_reason(geometry: Any, backend: str, orientation: str) -> Any:
    """
    The reason of a geometry whose polygons are wound the wrong way for `orientation` (see
    `ORIENTATION_REASONS`), or `NULL`: PostGIS checks a polygon with `ST_IsPolygonCCW()` (or
    `ST_IsPolygonCW()`) and its exterior ring against that of `ST_ForcePolygonCCW()`, and DuckDB
    sums the cross products of the edges of each ring (twice its signed area).
    """
    import ibis
    import ibis.expr.datatypes as dt

    G = dt.geometry
    exterior_ring = _st("ST_ExteriorRing", (G,), G)
    exterior_reason, hole_reason = ORIENTATION_REASONS[orientation]
    polygons = _sql_parts(geometry, backend, 2)

    if backend == "postgres":
        suffix = orientation.upper()
        is_oriented = _st(f"ST_IsPolygon{suffix}", (G,), dt.boolean)
        force = _st(f"ST_ForcePolygon{suffix}", (G,), G)
        same = _st("ST_OrderingEquals", (G, G), dt.boolean)
        exterior_wrong = _sql_each(
            polygons,
            backend,
            lambda polygon: ~same(exterior_ring(polygon), exterior_ring(force(polygon))),
        )
        exterior_wrong = exterior_wrong.anys().fill_null(False)
        # (with every exterior ring as it should be, a hole wound the wrong way)
        wrong = ~is_oriented(polygons).fill_null(True)
    else:
        n_points = _st("ST_NPoints", (G,), dt.int64)
        # (the holes are the rings of the boundary after the first, since the spatial extension
        # of DuckDB 1.2 has no `ST_InteriorRingN()`)
        boundary = _st("ST_Boundary", (G,), G)
        dump = _st("ST_Dump", (G,), _dump_type())
        nth_point = _st("ST_PointN", (G, dt.int32), G)
        x_of = _st("ST_X", (G,), dt.float64)
        y_of = _st("ST_Y", (G,), dt.float64)

        def ccw(ring: Any) -> Any:
            def x(i: Any) -> Any:
                return x_of(nth_point(ring, i.cast("int32")))

            def y(i: Any) -> Any:
                return y_of(nth_point(ring, i.cast("int32")))

            # (from the first point, so that the products are of small numbers)
            one = ibis.literal(1)

            def cross(i: Any) -> Any:
                return (x(i) - x(one)) * (y(i + 1) - y(one)) - (x(i + 1) - x(one)) * (y(i) - y(one))

            area: Any = ibis.range(1, n_points(ring), 1).map(cross).sums()
            return area > 0

        want = orientation == "ccw"
        exterior_wrong = (
            polygons.map(lambda polygon: ccw(exterior_ring(polygon)) != want)
            .anys()
            .fill_null(False)
        )
        # (a hole wound the wrong way)
        wrong = (
            polygons.map(
                lambda polygon: dump(boundary(polygon))[1:]
                .map(lambda hole_part: ccw(hole_part.geom) == want)
                .anys()
                .fill_null(ibis.literal(False))
            )
            .anys()
            .fill_null(False)
        )
    return ibis.cases(
        (exterior_wrong, ibis.literal(exterior_reason)),
        (wrong, ibis.literal(hole_reason)),
        else_=ibis.literal(None, type="string"),
    )


def _sql_coordinate(x: Any, backend: str, digits: int = 6) -> Any:
    """
    A coordinate as text, as `{x:.6g}` gives it in Python (for one of at most 180 or so), or with
    `digits` significant digits (`{x:.12g}`, for one of less than 10 ** `digits`).
    """
    import ibis
    import ibis.expr.datatypes as dt

    if backend == "postgres":
        # (rounded to `digits` significant digits, as a float8, which Postgres writes in its
        # shortest form; 0 is rounded to many digits, which leaves it 0)
        log10 = _st("log", (dt.float64,), dt.float64)
        round_to = _st("round", (dt.decimal, dt.int32), dt.decimal)
        places = (digits - 1 - log10(ibis.greatest(x.abs(), 1e-300)).floor()).cast("int32")
        return round_to(x.cast("decimal"), places).cast("float64").cast("string")
    return _st("format", (dt.string, dt.float64), dt.string)(f"{{:.{digits}g}}", x)


def _sql_first_text(numbers: Any, text_of: Callable[[Any], Any], backend: str) -> Any:
    """
    The first text that isn't `NULL` of `text_of` each of `numbers` (an array of integers, in
    order), or `NULL`. In Postgres, it's the smallest of them with its number before it, rather
    than one taken from an array by its index, which Ibis gets wrong for Postgres. (The names of
    the parameters of `text_of` are those of the SQL, which must be different for each level.)
    """
    import ibis.expr.datatypes as dt

    if backend == "postgres":
        # (with the name of the parameter of `text_of`, which Ibis reads from its signature)
        @functools.wraps(text_of)
        def keyed(*args: Any, **kwargs: Any) -> Any:
            (number,) = (*args, *kwargs.values())
            return number.cast("string").lpad(10, "0") + text_of(number)

        # (Postgres's `substr()` counts from 1)
        substr = _st("substr", (dt.string, dt.int32), dt.string)
        return substr(numbers.map(keyed).mins(), 11)
    return numbers.map(text_of).filter(lambda text: text.notnull())[0]


def _sql_antimeridian_reason(geometry: Any, backend: str) -> Any:
    """
    The reason of a geometry with a segment that jumps across the antimeridian, with where the
    first one starts (see `_antimeridian_reasons()`), or `NULL`.
    """
    import ibis
    import ibis.expr.datatypes as dt

    G = dt.geometry
    n_points = _st("ST_NPoints", (G,), dt.int64)
    nth_point = _st("ST_PointN", (G, dt.int32), G)
    x_of = _st("ST_X", (G,), dt.float64)
    y_of = _st("ST_Y", (G,), dt.float64)
    boundary = _st("ST_Boundary", (G,), G)
    none = ibis.literal(None, type="string")

    def first_jump(line: Any) -> Any:
        def jump_at(point_number: Any) -> Any:
            a = nth_point(line, point_number.cast("int32"))
            b = nth_point(line, (point_number + 1).cast("int32"))
            x1, y1, x2, y2 = x_of(a), y_of(a), x_of(b), y_of(b)
            polar = (y1.abs() >= _POLAR_LATITUDE) & (y2.abs() >= _POLAR_LATITUDE)
            along = (x1.abs() == 180) & (x2.abs() == 180)
            text = (
                ibis.literal("antimeridian: jump at (")
                + _sql_coordinate(x1, backend)
                + ", "
                + _sql_coordinate(y1, backend)
                + ")"
            )
            return ibis.cases((((x2 - x1).abs() > 180) & ~polar & ~along, text), else_=none)

        return _sql_first_text(ibis.range(1, n_points(line), 1), jump_at, backend)

    def first(parts: Any) -> Any:
        """The reason of the first of the parts (of `_sql_parts()`) that has a jump."""
        if backend == "postgres":
            count = _st("ST_NumGeometries", (G,), dt.int64)
            nth = _st("ST_GeometryN", (G, dt.int32), G)
            return _sql_first_text(
                ibis.range(1, count(parts) + 1, 1),
                lambda part_number: first_jump(nth(parts, part_number.cast("int32"))),
                backend,
            )
        return parts.map(first_jump).filter(lambda line_text: line_text.notnull())[0]

    lines = _sql_parts(geometry, backend, 1)
    polygons = _sql_parts(geometry, backend, 2)
    if backend == "postgres":
        # (the boundary of the polygons is all their rings, as a multi-part line)
        rings = boundary(polygons)
    else:
        dump = _st("ST_Dump", (G,), _dump_type())
        rings = polygons.map(lambda polygon: dump(boundary(polygon)).map(lambda r: r.geom))
        rings = rings.flatten()
    return ibis.coalesce(first(lines), first(rings))


def _sql_valid_reason(expr: Any, backend: str, checks: ValidChecks) -> Any:
    import ibis
    import ibis.expr.datatypes as dt

    if backend == "bigquery":
        return _bigquery_valid_reason(expr, checks)
    expr = _sql_geometry(expr, backend)
    is_valid = _st("ST_IsValid", (dt.geometry,), dt.boolean)(expr)
    if backend == "postgres":
        # (as `invalid_reason()` gives it, e.g., `self-intersection at (0.5, 0.5)` for PostGIS's
        # `Self-intersection[0.5 0.5]`)
        reason = _st("ST_IsValidReason", (dt.geometry,), dt.string)(expr)
        reason = reason.lower().re_replace(r"\s*\[(\S+)\s+(\S+)\]\s*$", r" at (\1, \2)")
        invalid = ibis.literal("invalid: ") + reason
    else:
        # (DuckDB has no `ST_IsValidReason()`)
        invalid = ibis.literal("invalid")
    is_empty = sql_function(backend, "is_empty", "boolean")(expr)
    xmin, xmax, ymin, ymax = (
        sql_function(backend, name, "float64")(expr)
        for name in ("x_min", "x_max", "y_min", "y_max")
    )
    none = ibis.literal(None, type="string")
    in_range = ~is_empty & (xmin >= -180) & (xmax <= 180) & (ymin >= -90) & (ymax <= 90)
    # (the reasons of the checks in order, each `NULL` if the geometry passes it: the first that
    # isn't is the geometry's reason, and the ones after it aren't evaluated)
    cases = [(~is_valid, invalid)]
    if not checks.allow_empty:
        cases.append((is_empty, ibis.literal("empty")))
    if checks.geographic:
        cases.append(
            (
                (xmin < -180) | (xmax > 180) | (ymin < -90) | (ymax > 90),
                ibis.literal("out_of_range"),
            )
        )
    if not checks.allow_null_island:
        cases.append(
            (
                ~is_empty & (xmin == 0) & (xmax == 0) & (ymin == 0) & (ymax == 0),
                ibis.literal("null_island"),
            )
        )
    reasons = [ibis.cases(*cases, else_=none)]
    if checks.antimeridian is not None:
        # (only a geometry over 180 degrees wide can have such a segment)
        wide = ~is_empty & (xmax - xmin > 180)
        if checks.antimeridian == "unknown":
            wide = wide & in_range
        reasons.append(ibis.cases((wide, _sql_antimeridian_reason(expr, backend)), else_=none))
    if checks.orientation is not None:
        reasons.append(_sql_orientation_reason(expr, backend, checks.orientation))
    if checks.crs_box is not None:
        x0, y0, x1, y1 = checks.crs_box
        outside = ~is_empty & ((xmin < x0) | (xmax > x1) | (ymin < y0) | (ymax > y1))
        reasons.append(
            ibis.cases(
                (in_range, ibis.literal("degrees")),
                (outside, ibis.literal(f"crs_area: outside the area of use of {checks.crs_name}")),
                else_=none,
            )
        )
    return reasons[0] if len(reasons) == 1 else ibis.coalesce(*reasons)


def _bigquery_valid_reason(expr: Any, checks: ValidChecks) -> Any:
    """
    The reason a BigQuery `GEOGRAPHY` fails `col_vals_geo_valid()`: only an empty one or one at
    (0, 0) can, since a `GEOGRAPHY` is always valid and in range (BigQuery removes
    self-intersections when it makes one), its edges are geodesics (so none jumps across the
    antimeridian), and BigQuery orients its rings itself.
    """
    import ibis

    is_empty = sql_function("bigquery", "is_empty", "boolean")(expr)
    none = ibis.literal(None, type="string")
    cases = []
    if not checks.allow_empty:
        cases.append((is_empty, ibis.literal("empty")))
    if not checks.allow_null_island:
        xmin, xmax, ymin, ymax = (
            sql_function("bigquery", name, "float64")(expr)
            for name in ("x_min", "x_max", "y_min", "y_max")
        )
        cases.append(
            (
                ~is_empty & (xmin == 0) & (xmax == 0) & (ymin == 0) & (ymax == 0),
                ibis.literal("null_island"),
            )
        )
    return ibis.cases(*cases, else_=none) if cases else none


def _crs_area_box(crs: Any, step: str) -> tuple[float, float, float, float] | None:
    """
    The area of use of a projected CRS, in its own units (as the bounds of the transformed
    longitude and latitude bounds of the area that pyproj has), or `None` if pyproj has none.
    """
    pyproj = _pyproj_or_none()
    if pyproj is None:
        raise StepEvaluationError(
            f"{step}(crs_area=True) needs pyproj to find the area of use of a projected CRS: "
            f"install it with {GEO_INSTALL_HINT}."
        )
    try:
        projected = _pyproj_crs(pyproj, crs)
        area = projected.area_of_use
        if area is None:
            return None
        transformer = pyproj.Transformer.from_crs("EPSG:4326", projected, always_xy=True)
        box = transformer.transform_bounds(
            area.west, area.south, area.east, area.north, densify_pts=21
        )
    except Exception:
        return None
    if not all(abs(v) < float("inf") for v in box):
        return None
    west, south, east, north = (float(v) for v in box)
    return west, south, east, north


def interrogate_geo_valid(
    tbl: Any, column: str | GeoPoint, config: dict[str, Any], na_pass: bool
) -> tuple[Any, dict[str, Any]]:
    """
    Check that each geometry (or point) of a column is valid: that it decodes, is valid (as
    `shapely.is_valid()` and `ST_IsValid()` say), isn't empty (unless `allow_empty`), isn't at
    (0, 0) (unless `allow_null_island`), and, for a point or in a geographic CRS, has its
    coordinates in [-180, 180] x [-90, 90]. A geometry in a geographic CRS (or in none, with its
    coordinates in that range) mustn't have a segment that jumps across the antimeridian (unless
    `allow_antimeridian_jump`), the polygons must be wound as `orientation` says (if it's given),
    and with `crs_area`, a geometry in a projected CRS must be in the CRS's area of use (and not
    apparently in degrees).

    The reason each geometry fails is in the `pb_reason_` column of the results (see
    `VALID_REASONS`). Returns the results table and the counts of each reason for the step's note,
    with the polygons that break the orientation that a GeoParquet file declares (when
    `orientation` isn't given), and why the area of use wasn't checked.
    """
    step = "col_vals_geo_valid"
    nw_tbl = nw.from_native(tbl)
    was_polars_lazy = is_polars_lazyframe(nw_tbl.to_native())
    info: dict[str, Any] = {}

    if isinstance(column, GeoPoint):
        _check_step_columns(nw_tbl, column.columns, step, REASON_COLUMN)
        lon, lat, missing = _point_exprs(nw_tbl, column, step)
        cases = [(~((lon >= -180) & (lon <= 180) & (lat >= -90) & (lat <= 90)), "out_of_range")]
        if not config["allow_null_island"]:
            cases.append(((lon == 0) & (lat == 0), "null_island"))
        results = nw_tbl.with_columns(_first_of(cases, missing).alias(REASON_COLUMN))
        geographic = True
    else:
        _check_step_columns(nw_tbl, [column], step, REASON_COLUMN)
        crs = _column_or_database_crs(nw_tbl, column)
        geographic = is_geographic(crs)
        orientation = config.get("orientation")
        antimeridian = None
        if not config.get("allow_antimeridian_jump", False):
            antimeridian = "unknown" if crs is None else "geographic" if geographic else None
        crs_box = None
        if config.get("crs_area", False):
            if crs is None:
                info["crs_area_skipped"] = "no_crs"
            elif not geographic:
                crs_box = _crs_area_box(crs, step)
                if crs_box is None:
                    info["crs_area_skipped"] = "unknown"
                    info["crs"] = crs_label(crs)
        checks = ValidChecks(
            allow_empty=config["allow_empty"],
            allow_null_island=config["allow_null_island"],
            geographic=geographic,
            antimeridian=antimeridian,
            orientation=orientation,
            declared=column_orientation(nw_tbl, column) if orientation is None else None,
            crs_box=crs_box,
            crs_name=crs_label(crs),
        )
        added = {REASON_COLUMN: "string"}
        if checks.declared is not None:
            added[DECLARED_COLUMN] = "boolean"
        results = with_geo_values(
            nw_tbl,
            column,
            step=step,
            added=added,
            compute=lambda geometries: _valid_reasons(geometries, checks),
            compute_sql=lambda expr, backend: {
                REASON_COLUMN: _sql_valid_reason(expr, backend, checks)
            },
            format=config.get("format"),
        )
        missing = nw.col(column).is_null()
        if is_bigquery_geography(nw_tbl, column):
            # (for the note: only the empty geographies and those at (0, 0) were checked)
            info["bigquery"] = True
        if checks.declared is not None:
            info["n_declared_orientation"] = _count(
                results, nw.col(DECLARED_COLUMN).fill_null(False)
            )
            results = results.drop(DECLARED_COLUMN)

    results = results.with_columns(
        nw.when(missing)
        .then(nw.lit(MISSING_REASON))
        .otherwise(nw.col(REASON_COLUMN))
        .alias(REASON_COLUMN),
        pb_is_good_=nw.when(missing)
        .then(nw.lit(na_pass))
        .otherwise(nw.col(REASON_COLUMN).is_null()),
    )
    counts = _value_counts(results, REASON_COLUMN)
    info = {
        "reasons": {
            reason: n for reason, n in counts.items() if reason not in (None, MISSING_REASON)
        },
        "n_missing": _count(results, missing),
        "point": isinstance(column, GeoPoint),
        "geographic": geographic,
        **info,
    }
    return _lazy_if_needed(results, was_polars_lazy).to_native(), info


def with_invalid_reasons(extract: Any, column: Any) -> Any:
    """
    The extract of a `col_vals_geo_valid()` step (a Narwhals DataFrame) with the reasons of its
    invalid geometries where the database gave none (DuckDB has no `ST_IsValidReason()`): shapely
    finds them in the extract's rows, if it's installed.
    """
    from pointblank._geo import _shapely_or_none

    if not isinstance(column, str) or not {column, REASON_COLUMN} <= set(extract.columns):
        return extract
    reasons = extract[REASON_COLUMN].to_list()
    rows = [k for k, reason in enumerate(reasons) if reason == "invalid"]
    shapely = _shapely_or_none()
    if not rows or shapely is None:
        return extract
    values = extract[column].to_list()
    for k in rows:
        value = values[k]
        try:
            if isinstance(value, (bytes, bytearray, memoryview)):
                geometry = shapely.from_wkb(bytes(value))
            elif isinstance(value, str):
                geometry = shapely.from_wkt(value)
            else:
                continue
        except Exception:
            continue
        if not shapely.is_valid(geometry):
            reasons[k] = invalid_reason(shapely.is_valid_reason(geometry))
    return extract.with_columns(
        nw.new_series(REASON_COLUMN, reasons, nw.String(), backend=extract.implementation)
    )


def reason_code(reason: str) -> str:
    """The code of a reason in `pb_reason_` (e.g., `invalid` for `invalid: self-intersection`)."""
    return reason.split(":")[0]


def invalid_kind(reason: str) -> str | None:
    """
    The kind of an invalid geometry's reason (e.g., `self-intersection` for `invalid:
    self-intersection at (0.5, 0.5)`, and for GEOS's `invalid: Self-intersection[0.5 0.5]`), if it
    has one.
    """
    if ":" not in reason:
        return None
    kind = reason.split(":", 1)[1].split("[")[0]
    return kind.split(" at (")[0].strip().lower() or None


# ---------------------------------------------------------------------------------------------
# `col_vals_geo_in_region()`
# ---------------------------------------------------------------------------------------------


def _predicate(boundary: bool) -> Any:
    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    # (the prepared region is the first argument, which is much faster)
    return shapely.covers if boundary else shapely.contains


def _sign_changes(x: Any, y: Any) -> list[tuple[Any, Any]]:
    """A point's coordinates with the sign of x, of y, and of both changed (arrays or expressions)."""
    # (`* -1` rather than `-x`, since an expression of Narwhals 2.11 can't be negated)
    return [(x * -1, y), (x, y * -1), (x * -1, y * -1)]


# The factors of x and y that change the sign of x, of y, and of both
_SIGN_FACTORS = ((-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0))


def _outside_status(geoms: Any, region: Any, boundary: bool) -> Any:
    """
    Why each geometry outside a region fails: `out_swapped` if it'd be inside with x and y
    swapped, `out_sign` if it'd be inside with the sign of x, y, or both changed, or else `out`.
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    predicate = _predicate(boundary)
    status = np.full(len(geoms), "out", dtype=object)
    swapped = shapely.transform(geoms, lambda coords: coords[:, [1, 0]])
    status[predicate(region, swapped)] = "out_swapped"
    unexplained = np.flatnonzero(status == "out")
    if len(unexplained):
        signed = np.zeros(len(unexplained), dtype=bool)
        for factors in _SIGN_FACTORS:
            changed = shapely.transform(
                geoms[unexplained], lambda coords, f=np.array(factors): coords * f
            )
            signed |= predicate(region, changed)
        status[unexplained[signed]] = "out_sign"
    return status


def _statuses(geoms: Any, region: Any, boundary: bool, margin: Any) -> Any:
    """
    Where each geometry is (none missing or empty): `in` (or `in_margin`, if it's not inside the
    region without its margin, `margin`, when the region has one), or why it's outside.
    """
    import numpy as np

    predicate = _predicate(boundary)
    inside = predicate(region, geoms)
    status = np.where(inside, "in", "out").astype(object)
    if (~inside).any():
        status[~inside] = _outside_status(geoms[~inside], region, boundary)
    if margin is not None and inside.any():
        within = np.flatnonzero(inside)
        status[within[~predicate(margin, geoms[within])]] = "in_margin"
    return status


def _coordinates(values: Any) -> Any:
    import numpy as np

    # (a missing coordinate can be `None`, NaN, or `pd.NA`, as pandas nullable columns have)
    return np.asarray([np.nan if _is_missing(v) else v for v in values], dtype=float)


def _point_status(
    xs: Any, ys: Any, missing: Any, region: Any, boundary: bool, margin: Any = None
) -> Any:
    """Where each point is (see `REGION_STATUSES`), with shapely (`None` if missing)."""
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    xs, ys = _coordinates(xs), _coordinates(ys)
    present = ~np.asarray(missing, dtype=bool)
    status = np.full(len(xs), None, dtype=object)
    points = shapely.points(xs[present], ys[present])
    status[present] = _statuses(points, region, boundary, margin)
    return status


def _by_row_status(
    keys: list[Any], usable: Any, region: Any, step: str, check: Callable[[Any, Any], Any]
) -> Any:
    """
    Where each geometry is, against the region of its row's key (see `Region.row_region()`), for
    a region in each row: `check` gets the positions of the geometries of a key and the key's
    region, and gives where they are. A geometry that isn't `usable` (it's missing or empty), or
    whose key is missing, gets `None`, and one whose key has no region gets `no_region`.
    """
    import numpy as np

    status = np.full(len(keys), None, dtype=object)
    groups: dict[Any, list[int]] = {}
    for k, (key, ok) in enumerate(zip(keys, usable)):
        if ok and not _is_missing(key):
            groups.setdefault(key, []).append(k)
    for key, rows in groups.items():
        positions = np.asarray(rows, dtype=np.int64)
        row_region = region.row_region(key)
        if row_region is None:
            status[positions] = "no_region"
        else:
            status[positions] = check(positions, row_region)
    return status


def _by_row_point_status(
    xs: Any, ys: Any, missing: Any, keys: list[Any], region: Any, boundary: bool, step: str
) -> Any:
    """Where each point is against the region of its row (see `_by_row_status()`)."""
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    xs, ys = _coordinates(xs), _coordinates(ys)

    def check(positions: Any, row_region: Any) -> Any:
        points = shapely.points(xs[positions], ys[positions])
        return _statuses(
            points, row_region.geometry(step), boundary, row_region.margin_geometry(step)
        )

    return _by_row_status(keys, ~np.asarray(missing, dtype=bool), region, step, check)


def _by_row_geometry_status(
    geometries: Geometries, keys: list[Any], region: Any, boundary: bool, step: str
) -> dict[str, Any]:
    """
    Where each geometry is against the region of its row (see `_by_row_status()`), as the values
    of `STATUS_COLUMN`, and, for country codes, the location of each geometry outside its region
    (see `LOCATION_COLUMNS`).
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    values = geometries.values
    status = np.full(len(values), None, dtype=object)
    present = np.array([value is not None for value in values], dtype=bool)
    empty = np.zeros(len(values), dtype=bool)
    if present.any():
        empty[present] = shapely.is_empty(values[present])
    status[empty] = "empty"
    usable = present & ~empty

    def check(positions: Any, row_region: Any) -> Any:
        return _statuses(
            values[positions],
            row_region.geometry(step),
            boundary,
            row_region.margin_geometry(step),
        )

    by_row = _by_row_status(keys, usable, region, step, check)
    status[usable] = by_row[usable]
    status[geometries.undecodable] = "undecodable"
    out = {STATUS_COLUMN: status}
    if region.of_countries:
        # (the swapped and the sign-changed geometries are left out, as the note explains them)
        outside = status == "out"
        lx, ly = (np.full(len(values), None, dtype=object) for _ in LOCATION_COLUMNS)
        if outside.any():
            locations = shapely.point_on_surface(values[outside])
            lx[outside], ly[outside] = shapely.get_x(locations), shapely.get_y(locations)
        out.update(zip(LOCATION_COLUMNS, (lx, ly)))
    return out


def _geometry_status(
    geometries: Geometries, region: Any, boundary: bool, margin: Any = None
) -> Any:
    """Where each geometry is (see `REGION_STATUSES`), with shapely (`None` if missing)."""
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    values = geometries.values
    status = np.full(len(values), None, dtype=object)
    present = np.array([value is not None for value in values], dtype=bool)
    geoms = values[present]
    found = np.full(len(geoms), "empty", dtype=object)
    if len(geoms):
        empty = shapely.is_empty(geoms)
        if (~empty).any():
            found[~empty] = _statuses(geoms[~empty], region, boundary, margin)
    status[present] = found
    status[geometries.undecodable] = "undecodable"
    return status


def _st(name: str, inputs: tuple, output: Any) -> Any:
    """An `ST_` function of the database as an Ibis builtin function."""
    import ibis

    # (Ibis reads the number of arguments from the function's parameters)
    functions = {
        1: lambda a: None,
        2: lambda a, b: None,
        3: lambda a, b, c: None,
        6: lambda a, b, c, d, e, f: None,
    }
    # pyrefly: ignore[no-matching-overload]  # the overloads don't cover `signature=`
    return ibis.udf.scalar.builtin(functions[len(inputs)], name=name, signature=(inputs, output))


def _sql_geometry(expr: Any, backend: str) -> Any:
    """A geometry expression, with a PostGIS geography cast to geometry."""
    import ibis.expr.datatypes as dt

    if backend == "postgres" and expr.type().geotype == "geography":
        return _st("geometry", (dt.geography,), dt.geometry)(expr)
    return expr


def _duckdb_spatial(native: Any) -> bool:
    """Whether the DuckDB database of an Ibis table has (or can load) the `spatial` extension."""
    import ibis

    backend = ibis.get_backend(native)
    if backend.name != "duckdb":
        return False
    try:
        # pyrefly: ignore[missing-attribute]  # (a DuckDB backend has it)
        backend.load_extension("spatial")
    except Exception:
        return False
    return True


def _duckdb_has_scale(native: Any) -> bool:
    """Whether the DuckDB database of an Ibis table has `ST_Scale()` (from spatial 1.3)."""
    return _duckdb_has_function(native, "ST_Scale")


def _duckdb_has_function(native: Any, name: str) -> bool:
    """Whether the DuckDB database of an Ibis table has the function `name`."""
    import ibis

    try:
        # (a DuckDB backend has `raw_sql()`, which the base class of backends doesn't)
        backend: Any = ibis.get_backend(native)
        found = backend.raw_sql(
            f"SELECT 1 FROM duckdb_functions() WHERE function_name = '{name}' LIMIT 1"
        ).fetchall()
    except Exception:  # pragma: no cover
        return False
    return bool(found)


def _sql_in_region(
    native: Any, column: str | GeoPoint, region: Any, boundary: bool, backend: str
) -> Any:
    """
    Where each geometry (or point) of an Ibis table is, in the database: each is joined to its
    cell of the region's grid on integer keys, and checked against the cell's piece of the region
    (a geometry that spans cells, or any geometry of a small region, against the whole region).
    The geometries are also joined to the cells of their swapped coordinates and of their
    coordinates with changed signs, for the ones that fail, and, for a country region, to the
    cells of the region without its margin, for the ones that pass.

    For a region in each row, the cells of the regions of the column's keys are in one table, and
    each row is joined to the cells of its key's region (see `_sql_row_grids()`).

    A BigQuery `GEOGRAPHY` is checked against the cells' pieces as geographies (see
    `_geography_cells()`), and only a point is checked with its coordinates swapped (when its
    longitude is a latitude) or with their signs changed.
    """
    import ibis
    import ibis.expr.datatypes as dt

    from pointblank._geo_region import WHOLE_REGION_KEY

    bigquery = backend == "bigquery"
    geometry_of = _st("ST_GEOGFROMWKB" if bigquery else "ST_GeomFromWKB", (dt.binary,), dt.geometry)
    by_row = region.kind == "by_row"
    columns = list(native.columns)
    geography_cells: dict[int, Any] = {}

    def cells(grid: dict[str, Any], prefix: str) -> Any:
        data = grid["cells"]
        if bigquery:
            if id(data) not in geography_cells:
                geography_cells[id(data)] = _geography_cells(data)
            data = geography_cells[id(data)]
        table = ibis.memtable(data)
        return table.select(
            **{
                f"{prefix}x_": table.pb_cx_,
                f"{prefix}y_": table.pb_cy_,
                f"{prefix}full_": table.pb_full_,
                f"{prefix}piece_": geometry_of(table.pb_piece_),
                f"{prefix}edge_": geometry_of(table.pb_edge_),
                **({f"{prefix}k_": table.pb_rk_} if by_row else {}),
            }
        )

    if bigquery:
        geog_point = _st("ST_GEOGPOINT", (dt.float64, dt.float64), dt.geometry)

        def point(x: Any, y: Any) -> Any:
            # (BigQuery raises an error for a latitude outside [-90, 90], so it's clamped, and
            # the keys of such a point are null, so that it joins no cell)
            return geog_point(x, ibis.greatest(ibis.least(y, 90.0), -90.0))

    else:
        point = _st("ST_Point", (dt.float64, dt.float64), dt.geometry)
    covered_by = _st("ST_CoveredBy", (dt.geometry, dt.geometry), dt.boolean)
    whole = ibis.literal(WHOLE_REGION_KEY, type="int64")

    def keys(x0: Any, y0: Any, x1: Any, y1: Any, step: Any) -> tuple[Any, Any]:
        if step is None:
            return whole, whole
        # (a coordinate that's NaN or huge can't be a key, and is checked against the whole
        # region; NaN is greater than any number in DuckDB and PostgreSQL)
        finite = (x0 >= -1e15) & (x1 <= 1e15) & (y0 >= -1e15) & (y1 <= 1e15)
        if not isinstance(step, float):
            # (for a region in each row, the step of the row's region, which is null for one
            # small enough to be checked whole)
            finite = finite & step.notnull()

        def key(value: Any) -> Any:
            # (such a coordinate is made 0 first, since DuckDB casts the values of both branches
            # of a CASE, and NaN can't be an integer)
            return (ibis.ifelse(finite, value, 0.0) / step).floor()

        kx0, ky0, kx1, ky1 = key(x0), key(y0), key(x1), key(y1)
        one_cell = finite & (kx0 == kx1) & (ky0 == ky1)
        return (
            ibis.ifelse(one_cell, kx0.cast("int64"), whole),
            ibis.ifelse(one_cell, ky0.cast("int64"), whole),
        )

    if by_row:
        key_table, row_cells, row_margin_cells = _sql_row_grids(native, region)
        key_table = ibis.memtable(key_table)
        native = native.left_join(key_table, native[region.column] == key_table.pb_geo_key_).select(
            *columns, "pb_geo_rk_", "pb_geo_rs_", "pb_geo_rm_"
        )
        grid: dict[str, Any] = {"cells": row_cells}
        step = native.pb_geo_rs_
        margin_grid = (
            None
            if row_margin_cells is None
            else {"cells": row_margin_cells, "step": native.pb_geo_rm_}
        )
    else:
        grid = region.grid()
        step = grid["step"]
        margin_grid = region.margin_grid()

    if isinstance(column, GeoPoint):
        x, y = native[column.lon].cast("float64"), native[column.lat].cast("float64")
        # (a NaN coordinate is missing, as it is in the other checks)
        missing = x.isnull() | x.isnan() | y.isnull() | y.isnan()
        empty = ibis.literal(False)
        bounds = (x, y, x, y)
        # The point, then with x and y swapped, then with the signs changed
        variants = [(point(x, y), keys(*bounds, step)), (point(y, x), keys(y, x, y, x, step))]
        for x_signed, y_signed in _sign_changes(x, y):
            variants.append(
                (point(x_signed, y_signed), keys(x_signed, y_signed, x_signed, y_signed, step))
            )
    else:
        geometry = _sql_geometry(native[column], backend)
        if backend == "postgres":
            # (PostGIS compares only geometries of the same SRID, and the region's pieces have
            # none; the SRID can differ by row in a column of the plain `geometry` type)
            geometry = _st("ST_SetSRID", (dt.geometry, dt.int32), dt.geometry)(
                geometry, ibis.literal(0, type="int32")
            )
        missing = native[column].isnull()
        empty = sql_function(backend, "is_empty", "boolean")(geometry)
        xmin, xmax, ymin, ymax = (
            sql_function(backend, name, "float64")(geometry)
            for name in ("x_min", "x_max", "y_min", "y_max")
        )
        bounds = (xmin, ymin, xmax, ymax)
        n_points = _st("ST_NUMPOINTS" if bigquery else "ST_NPoints", (dt.geometry,), dt.int64)
        is_point = ~empty & (n_points(geometry) == 1)
        no_key = ibis.literal(None, type="int64")

        def point_keys(condition: Any, x: Any, y: Any) -> tuple[Any, Any]:
            # (the keys of a point of x and y, null unless `condition`, so that it joins no cell)
            kx, ky = keys(x, y, x, y, step)
            return ibis.ifelse(condition, kx, no_key), ibis.ifelse(condition, ky, no_key)

        if bigquery:
            # (BigQuery has no `ST_FlipCoordinates()`, so only a point is checked with its
            # coordinates swapped, if its longitude can be a latitude)
            swappable = is_point & (xmin >= -90) & (xmin <= 90)
            variants = [
                (geometry, keys(*bounds, step)),
                (point(ymin, xmin), point_keys(swappable, ymin, xmin)),
            ]
        else:
            flipped = _st("ST_FlipCoordinates", (dt.geometry,), dt.geometry)(geometry)
            variants = [
                (geometry, keys(*bounds, step)),
                (flipped, keys(ymin, xmin, ymax, xmax, step)),
            ]
        if not bigquery and (backend == "postgres" or _duckdb_has_scale(native)):
            scale = _st("ST_Scale", (dt.geometry, dt.float64, dt.float64), dt.geometry)
            for fx, fy in _SIGN_FACTORS:
                # (the bounds of the geometry with the signs changed)
                x0, x1 = (xmin, xmax) if fx > 0 else (xmax * -1, xmin * -1)
                y0, y1 = (ymin, ymax) if fy > 0 else (ymax * -1, ymin * -1)
                changed = scale(geometry, ibis.literal(fx), ibis.literal(fy))
                variants.append((changed, keys(x0, y0, x1, y1, step)))
        else:
            # (without `ST_Scale()`, which BigQuery hasn't either, only a point is checked with
            # the signs changed, as a point of its minimum x and y, which are its coordinates)
            for x, y in _sign_changes(xmin, ymin):
                variants.append((point(x, y), point_keys(is_point, x, y)))

    grids = [grid] * len(variants)
    if margin_grid is not None:
        # (the geometry, checked against the region without its margin)
        variants.append((variants[0][0], keys(*bounds, margin_grid["step"])))
        grids.append(margin_grid)

    keyed = native.mutate(
        pb_geo_missing_=missing,
        pb_geo_empty_=empty,
        **{
            name: value
            for i, (geom, (kx, ky)) in enumerate(variants)
            for name, value in (
                (f"pb_geo_g{i}_", geom),
                (f"pb_geo_x{i}_", kx),
                (f"pb_geo_y{i}_", ky),
            )
        },
    )
    joined = keyed
    for i in range(len(variants)):
        cells_i = cells(grids[i], f"pb_c{i}_")
        on = [
            joined[f"pb_geo_x{i}_"] == cells_i[f"pb_c{i}_x_"],
            joined[f"pb_geo_y{i}_"] == cells_i[f"pb_c{i}_y_"],
        ]
        if by_row:
            on.append(joined.pb_geo_rk_ == cells_i[f"pb_c{i}_k_"])
        joined = joined.left_join(cells_i, on)

    def inside(i: int) -> Any:
        geom, prefix = joined[f"pb_geo_g{i}_"], f"pb_c{i}_"
        covered = covered_by(geom, joined[f"{prefix}piece_"])
        if not boundary:
            covered = covered & ~covered_by(geom, joined[f"{prefix}edge_"])
        return joined[f"{prefix}full_"].fill_null(False) | covered.fill_null(False)

    no_status = ibis.literal(None, type="string")
    cases = [(joined.pb_geo_missing_, no_status)]
    if by_row:
        cases.append((joined[region.column].isnull(), no_status))
    cases.append((joined.pb_geo_empty_.fill_null(False), ibis.literal("empty")))
    if by_row:
        cases.append((joined.pb_geo_rk_.isnull(), ibis.literal("no_region")))
    if margin_grid is not None:
        cases.append((inside(0) & ~inside(5), ibis.literal("in_margin")))
    cases += [
        (inside(0), ibis.literal("in")),
        (inside(1), ibis.literal("out_swapped")),
        (inside(2) | inside(3) | inside(4), ibis.literal("out_sign")),
    ]
    status = ibis.cases(*cases, else_=ibis.literal("out"))
    added = {STATUS_COLUMN: status}
    if by_row and region.of_countries and not isinstance(column, GeoPoint):
        # (the location of each geometry outside its region, for the note)
        if bigquery:
            # (BigQuery has no `ST_PointOnSurface()`: the point of the geometry closest to its
            # centroid)
            centroid = _st("ST_CENTROID", (dt.geometry,), dt.geometry)(joined.pb_geo_g0_)
            on_surface = _st("ST_CLOSESTPOINT", (dt.geometry, dt.geometry), dt.geometry)(
                joined.pb_geo_g0_, centroid
            )
        else:
            on_surface = _st("ST_PointOnSurface", (dt.geometry,), dt.geometry)(joined.pb_geo_g0_)
        outside = status == "out"
        no_value = ibis.literal(None, type="float64")
        for name, coordinate in zip(LOCATION_COLUMNS, ("ST_X", "ST_Y")):
            value = _st(coordinate, (dt.geometry,), dt.float64)(on_surface)
            added[name] = ibis.ifelse(outside, value, no_value)
    return joined.select(*[joined[c] for c in columns], **added)


# The longest edge (in degrees) of the pieces of a region checked on BigQuery (see
# `_geography_cells()`)
_GEOGRAPHY_SEGMENT = 0.1


def _geography_cells(cells: Any) -> Any:
    """
    The cells of a region's grid (see `grid_cells()`) for BigQuery, whose edges are geodesics:
    each piece and part of the boundary has its edges cut into ones of at most
    `_GEOGRAPHY_SEGMENT` degrees, so that they follow the region's own (straight in longitude and
    latitude). BigQuery takes a polygon to be the smaller of the two parts of the sphere that its
    rings divide it into, so a piece of about half the sphere or more (by its area in an
    equal-area projection) raises a `StepEvaluationError`.
    """
    import numpy as np
    import pyarrow as pa

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    def segmentized(name: str) -> Any:
        geoms = shapely.from_wkb(np.array(cells.column(name).to_pylist(), dtype=object))
        return shapely.segmentize(geoms, _GEOGRAPHY_SEGMENT)

    pieces = segmentized("pb_piece_")
    # (the area of each piece on the unit sphere, in Lambert's cylindrical projection)
    areas = shapely.area(
        shapely.transform(
            pieces, lambda c: np.column_stack([np.radians(c[:, 0]), np.sin(np.radians(c[:, 1]))])
        )
    )
    if np.any(np.nan_to_num(areas) >= 0.95 * 2 * math.pi):
        raise StepEvaluationError(
            "col_vals_geo_in_region() can't check a BigQuery `GEOGRAPHY` column against a region "
            "of about half the Earth or more, since BigQuery would take the rest of the Earth "
            "for it: use a smaller region."
        )
    for name, geoms in (("pb_piece_", pieces), ("pb_edge_", segmentized("pb_edge_"))):
        index = cells.schema.get_field_index(name)
        cells = cells.set_column(index, name, pa.array(shapely.to_wkb(geoms), pa.binary()))
    return cells


def _sql_row_grids(native: Any, region: Any) -> tuple[Any, Any, Any]:
    """
    The grids of a region in each row, for the database: a PyArrow table of the distinct keys of
    the column (`pb_geo_key_`), with the number of each key's region (`pb_geo_rk_`, null for a key
    with none), the step of its grid (`pb_geo_rs_`), and that of its grid without the margin
    (`pb_geo_rm_`, for a country); the cells of the grids of the regions, with the number of the
    region of each (`pb_rk_`); and the cells of the grids without the margin (`None` if the
    regions aren't countries). The regions of the keys that the column hasn't are left out.
    """
    import pyarrow as pa

    keys = native.select(region.column).distinct().to_pyarrow().column(0).combine_chunks()
    numbers: dict[int, int] = {}
    steps: list[tuple[float | None, float | None]] = []
    grids: list[Any] = []
    margin_grids: list[Any] = []
    rk: list[int | None] = []
    for key in keys.to_pylist():
        row_region = None if _is_missing(key) else region.row_region(key)
        if row_region is None:
            rk.append(None)
            continue
        number = numbers.get(id(row_region))
        if number is None:
            number = numbers[id(row_region)] = len(numbers)
            grid = row_region.grid()
            margin_grid = row_region.margin_grid()
            grids.append(_numbered_cells(grid["cells"], number))
            if margin_grid is not None:
                margin_grids.append(_numbered_cells(margin_grid["cells"], number))
            steps.append((grid["step"], None if margin_grid is None else margin_grid["step"]))
        rk.append(number)
    key_table = pa.table(
        {
            "pb_geo_key_": keys,
            "pb_geo_rk_": pa.array(rk, pa.int64()),
            "pb_geo_rs_": pa.array([None if n is None else steps[n][0] for n in rk], pa.float64()),
            "pb_geo_rm_": pa.array([None if n is None else steps[n][1] for n in rk], pa.float64()),
        }
    )
    margin_cells = None
    if region.of_countries:
        margin_cells = _concat_cells(margin_grids)
    return key_table, _concat_cells(grids), margin_cells


def _numbered_cells(cells: Any, number: int) -> Any:
    import pyarrow as pa

    return cells.append_column("pb_rk_", pa.array([number] * cells.num_rows, pa.int64()))


def _concat_cells(tables: list[Any]) -> Any:
    import pyarrow as pa

    if tables:
        return pa.concat_tables(tables)
    # (no key of the column has a region)
    schema = pa.schema(
        [
            ("pb_cx_", pa.int64()),
            ("pb_cy_", pa.int64()),
            ("pb_full_", pa.bool_()),
            ("pb_piece_", pa.binary()),
            ("pb_edge_", pa.binary()),
            ("pb_rk_", pa.int64()),
        ]
    )
    return schema.empty_table()


def _points_in_polygon(nw_tbl: Any, point: GeoPoint, region: Any, boundary: bool, step: str) -> Any:
    """
    The table with where each point is (`STATUS_COLUMN`), for a polygon region or a region in
    each row.
    """
    native = nw_tbl.to_native()
    _, _, missing = _point_exprs(nw_tbl, point, step)

    if nw_tbl.implementation == nw.Implementation.IBIS and _duckdb_spatial(native):
        return nw.from_native(_sql_in_region(native, point, region, boundary, "duckdb"))

    by_row = region.kind == "by_row"
    columns = [*point.columns, region.column] if by_row else list(point.columns)

    def status_of(xs: list[Any], ys: list[Any], missing: list[Any], keys: list[Any]) -> Any:
        if by_row:
            return _by_row_point_status(xs, ys, missing, keys, region, boundary, step)
        return _point_status(
            xs, ys, missing, region.geometry(step), boundary, region.margin_geometry(step)
        )

    if isinstance(nw_tbl, nw.LazyFrame) and not is_polars_lazyframe(native):
        _check_lazy_backend(nw_tbl, step)
        distinct = _distinct_with_counts(nw_tbl, columns)
        rows = [row for row, _ in distinct]
        status = status_of(
            [row[point.lon] for row in rows],
            [row[point.lat] for row in rows],
            [False] * len(rows),
            [row[region.column] for row in rows] if by_row else [],
        )
        lookup = _value_lookup(
            nw_tbl, columns, rows, {STATUS_COLUMN: (list(status), "string")}, step=step
        )
        joined = nw_tbl.join(lookup, on=columns, how="left")
        # (a value that the join can't match, like NaN, is outside)
        unmatched = nw.col(STATUS_COLUMN).is_null() & ~missing
        if by_row:
            unmatched = unmatched & ~nw.col(region.column).is_null()
        return joined.with_columns(
            nw.when(unmatched)
            .then(nw.lit("out"))
            .otherwise(nw.col(STATUS_COLUMN))
            .alias(STATUS_COLUMN)
        )

    selected = [nw.col(point.lon), nw.col(point.lat), missing.alias("pb_geo_missing_")]
    if by_row:
        selected.append(nw.col(region.column))
    frame = nw_tbl.select(*selected)
    if isinstance(frame, nw.LazyFrame):
        frame = frame.collect()
    status = status_of(
        frame[point.lon].to_list(),
        frame[point.lat].to_list(),
        frame["pb_geo_missing_"].to_list(),
        frame[region.column].to_list() if by_row else [],
    )
    values = {STATUS_COLUMN: (list(status), "string")}
    if is_polars_lazyframe(native):
        from pointblank._geo import _with_polars_lazy_columns

        return nw.from_native(_with_polars_lazy_columns(native, values))
    return _with_eager_columns(nw_tbl, values)


def _check_region_crs(region: Any, crs: Any, subject: str, step: str) -> None:
    """
    Raise a `StepEvaluationError` if the CRS of the column (`crs`) and of the region are both known
    and differ, since their coordinates can't then be compared. Two CRSs in longitude and latitude
    are taken to match (their datums differ by metres, or a few hundred metres at most).
    """
    if region.crs is None or crs is None:
        return
    if is_geographic(region.crs) and is_geographic(crs):
        return
    try:
        if _crs_matches(crs, region.crs, False, step):
            return
    except Exception:
        # (CRSs that can't be compared, without pyproj)
        return
    raise StepEvaluationError(
        f"{subject} {crs_label(crs)}, but `region=` is in {crs_label(region.crs)}, so their "
        f"coordinates can't be compared: transform one of them to the CRS of the other (e.g., "
        "with GeoPandas' `to_crs()`)."
    )


def interrogate_geo_in_region(
    tbl: Any, column: str | GeoPoint, region: Any, config: dict[str, Any], na_pass: bool
) -> tuple[Any, dict[str, Any]]:
    """
    Check that each geometry (or point) of a column is inside a region (a `Region`), touching its
    edge or not (`boundary`). An empty geometry, or one that can't be decoded, is treated as
    missing, so `na_pass` decides.

    For a region in each row, each geometry is checked against the region of its row's key, and
    a row whose key is missing is missing; one whose key has no region fails (with the reason in
    `NO_REGION_REASONS`).

    The reason each row fails is in the `pb_reason_` column of the results (see `REGION_REASONS`).
    Returns the results table and, for the step's note, the counts of where the geometries are
    (see `REGION_STATUSES`), and, for a region in each row, the most common keys without a region
    and pairs of the country given and the country found (see `_by_row_failures()`).
    """
    step = "col_vals_geo_in_region"
    boundary = bool(config.get("boundary", True))
    nw_tbl = nw.from_native(tbl)
    was_polars_lazy = is_polars_lazyframe(nw_tbl.to_native())
    geographic = True
    by_row = region.kind == "by_row"
    key_columns = [region.column] if by_row else []
    locations = by_row and region.of_countries and not isinstance(column, GeoPoint)
    added_columns = [STATUS_COLUMN, REASON_COLUMN, *(LOCATION_COLUMNS if locations else ())]

    if isinstance(column, GeoPoint):
        for added in added_columns:
            _check_step_columns(nw_tbl, [*column.columns, *key_columns], step, added)
        _check_region_crs(region, "EPSG:4326", "The points of `pb.geo.point()` are in", step)
        lon, lat, missing = _point_exprs(nw_tbl, column, step)
        if region.kind == "bbox":
            signed = [_bbox_expr(x, y, region.bbox, boundary) for x, y in _sign_changes(lon, lat)]
            status = nw.when(_bbox_expr(lon, lat, region.bbox, boundary)).then(nw.lit("in"))
            status = status.otherwise(
                nw.when(_bbox_expr(lat, lon, region.bbox, boundary))
                .then(nw.lit("out_swapped"))
                .otherwise(
                    nw.when(signed[0] | signed[1] | signed[2])
                    .then(nw.lit("out_sign"))
                    .otherwise(nw.lit("out"))
                )
            )
            results = nw_tbl.with_columns(nw.when(~missing).then(status).alias(STATUS_COLUMN))
        else:
            results = _points_in_polygon(nw_tbl, column, region, boundary, step)
    else:
        for added in added_columns:
            _check_step_columns(nw_tbl, [column, *key_columns], step, added)
        crs = column_crs(nw_tbl, column)
        geographic = is_geographic(crs)
        kind = geometry_kind(nw_tbl, column, step=step, format=config.get("format"))
        _check_region_crs(region, crs, f"The column {column!r} is in", step)
        missing = nw.col(column).is_null()
        if kind == SQL:
            import ibis

            native = nw_tbl.to_native()
            backend = ibis.get_backend(native).name
            if backend not in ROW_SQL_BACKENDS:
                raise StepEvaluationError(
                    f"{step}() can't check the geometry column {column!r} of a {backend} table."
                )
            require_shapely(step)
            results = nw.from_native(_sql_in_region(native, column, region, boundary, backend))
        elif by_row:
            require_shapely(step)
            added_types = {STATUS_COLUMN: "string"}
            if locations:
                added_types.update({name: "float64" for name in LOCATION_COLUMNS})
            results = with_geo_values(
                nw_tbl,
                column,
                step=step,
                added=added_types,
                compute=lambda geometries, keys: _by_row_geometry_status(
                    geometries, keys, region, boundary, step
                ),
                format=config.get("format"),
                by=region.column,
            )
        else:
            geometry = region.geometry(step)
            margin = region.margin_geometry(step)
            results = with_geo_values(
                nw_tbl,
                column,
                step=step,
                added={STATUS_COLUMN: "string"},
                compute=lambda geometries: {
                    STATUS_COLUMN: _geometry_status(geometries, geometry, boundary, margin)
                },
                format=config.get("format"),
            )

    status_col = nw.col(STATUS_COLUMN)
    reasons = [(status_col.is_null(), MISSING_REASON)]
    for status, reason in REGION_REASONS.items():
        if isinstance(reason, tuple):
            reason = reason[geographic]
        reasons.append((status_col == status, reason))
    reason_expr = _first_case(reasons)
    if by_row:
        # (the reason of a key without a region ends with the key)
        no_region = nw.concat_str(
            [
                nw.lit(NO_REGION_REASONS[not region.of_countries]),
                nw.col(region.column).cast(nw.String()),
                nw.lit("'"),
            ]
        )
        reason_expr = (
            nw.when((status_col == "no_region").fill_null(False))
            .then(no_region)
            .otherwise(reason_expr)
        )
    results = results.with_columns(
        reason_expr.alias(REASON_COLUMN),
        pb_is_good_=nw.when(status_col.is_null() | status_col.is_in(["empty", "undecodable"]))
        .then(nw.lit(na_pass))
        .otherwise(status_col.is_in(["in", "in_margin"])),
    )
    counts = _value_counts(results, STATUS_COLUMN)
    statuses = {status: n for status, n in counts.items() if status is not None}
    info: dict[str, Any] = {
        "statuses": statuses,
        "n_missing": counts.get(None, 0),
        "point": isinstance(column, GeoPoint),
        "geographic": geographic,
        "excluded": dict(region.excluded),
    }
    if by_row:
        info["by_row"] = "country" if region.of_countries else "table"
        info.update(_by_row_failures(results, column, region, statuses))
    results = results.drop(STATUS_COLUMN, *(LOCATION_COLUMNS if locations else ()))
    return _lazy_if_needed(results, was_polars_lazy).to_native(), info


def _quoted_key(key: Any) -> str:
    # (a key as the reason of a row without a region gives it, in quotes)
    return f"'{key}'"


def _by_row_failures(
    results: Any, column: str | GeoPoint, region: Any, statuses: dict[str, int]
) -> dict[str, Any]:
    """
    For the note of a region in each row: the most common keys of the rows whose key has no
    region (`no_region`, with the number of rows of each), and, for country codes, the most common
    pairs of the country given and the country where the failing geometries are (`pairs`, with
    the code of the country found, `None` for none, and the number of rows). The countries are
    found with `countries_at()` for the `LOCATIONS_FETCHED` most common keys and locations of the
    rows outside their region (but not of those inside it with their coordinates swapped or a sign
    changed, which the note gives already); `pairs_partial` is that number if there were more.
    """
    from pointblank._geo_region import boundary_codes, countries_at, country_code

    out: dict[str, Any] = {}
    key = region.column
    if statuses.get("no_region"):
        counted = (
            results.filter(nw.col(STATUS_COLUMN) == "no_region")
            .group_by(key)
            .agg(nw.len().alias("pb_n_"))
        )
        if isinstance(counted, nw.LazyFrame):
            counted = counted.collect()
        found = [(row[key], int(row["pb_n_"])) for row in counted.rows(named=True)]
        found.sort(key=lambda item: (-item[1], repr(item[0])))
        out["no_region"] = [(_quoted_key(k), n) for k, n in found[:PAIRS_SHOWN]]
    if not (region.of_countries and statuses.get("out")):
        return out

    x, y = column.columns if isinstance(column, GeoPoint) else LOCATION_COLUMNS
    counted = (
        results.filter(nw.col(STATUS_COLUMN) == "out")
        .group_by(key, x, y)
        .agg(nw.len().alias("pb_n_"))
        .sort("pb_n_", descending=True)
        .head(LOCATIONS_FETCHED)
    )
    if isinstance(counted, nw.LazyFrame):
        counted = counted.collect()
    rows = [
        row
        for row in counted.rows(named=True)
        if not (_is_missing(row[x]) or _is_missing(row[y]) or _is_missing(row[key]))
    ]
    places = countries_at([(float(row[x]), float(row[y])) for row in rows])
    pairs: dict[tuple[str, str | None], int] = {}
    for row, place in zip(rows, places):
        given = country_code(row[key])
        if given is None or place in boundary_codes((given,)):  # pragma: no cover
            continue
        pairs[(given, place)] = pairs.get((given, place), 0) + int(row["pb_n_"])
    listed = sorted(pairs.items(), key=lambda item: (-item[1], item[0][0], item[0][1] or ""))
    out["pairs"] = [(given, place, n) for (given, place), n in listed[:PAIRS_SHOWN]]
    out["pairs_partial"] = LOCATIONS_FETCHED if len(counted) == LOCATIONS_FETCHED else None
    return out


# ---------------------------------------------------------------------------------------------
# `col_vals_geo_type()`
# ---------------------------------------------------------------------------------------------

# The geometry types, as `types=` takes them (and as the note gives them)
GEO_TYPES = (
    "Point",
    "LineString",
    "Polygon",
    "MultiPoint",
    "MultiLineString",
    "MultiPolygon",
    "GeometryCollection",
)

# The names of the types by their lowercase names (shapely gives `Polygon`, DuckDB `POLYGON`, and
# PostGIS `ST_Polygon`; all are compared in lowercase, without the `ST_`)
_TYPE_NAMES = {name.lower(): name for name in (*GEO_TYPES, "LinearRing")}

# The column of the results of a `col_vals_geo_type()` step with each geometry's lowercase type (or
# `empty` or `undecodable`); it's taken off once the step's counts are made
TYPE_COLUMN = "pb_geo_type_"

# The dimensions that `dims=` takes, in the order of shapely's `has_z() + 2 * has_m()`
DIMS = ("xy", "xyz", "xym", "xyzm")

# The dimensions by the codes of DuckDB's `ST_ZMFlag()` and PostGIS's `ST_Zmflag()`
_ZM_FLAGS = {0: "xy", 1: "xym", 2: "xyz", 3: "xyzm"}

# The columns of the results of a `col_vals_geo_type()` step with each geometry's dimensions,
# and whether its Z values are all 0 (`zero`, or `nonzero`, for one with Z); they're taken off with
# `TYPE_COLUMN`
DIMS_COLUMN = "pb_geo_dims_"
Z_COLUMN = "pb_geo_z_"

# The lowercase names of the types by shapely's type ids
_SHAPELY_TYPES = (
    "point",
    "linestring",
    "linearring",
    "polygon",
    "multipoint",
    "multilinestring",
    "multipolygon",
    "geometrycollection",
)


def type_name(name: str) -> str:
    """The name of a geometry type, as `types=` takes it, from its lowercase name."""
    return _TYPE_NAMES.get(name, name.upper())


def _geometry_types(geometries: Geometries) -> Any:
    """The lowercase type of each geometry (`empty` or `undecodable` instead), with shapely."""
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    names = np.array(_SHAPELY_TYPES, dtype=object)
    values = geometries.values
    types = np.full(len(values), None, dtype=object)
    present = np.array([value is not None for value in values], dtype=bool)
    geoms = values[present]
    if len(geoms):
        found = names[shapely.get_type_id(geoms)]
        found[shapely.is_empty(geoms)] = "empty"
        types[present] = found
    types[geometries.undecodable] = "undecodable"
    return types


def _geometry_dims(geometries: Geometries) -> tuple[Any, Any]:
    """
    The dimensions of each geometry (`xy`, `xyz`, `xym`, or `xyzm`), and whether the Z values of
    one with Z are all 0 (`zero`) or not (`nonzero`), with shapely; `None` for an empty geometry.
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    values = geometries.values
    dims = np.full(len(values), None, dtype=object)
    z_values = np.full(len(values), None, dtype=object)
    present = np.array([value is not None for value in values], dtype=bool)
    geoms = values[present]
    if len(geoms):
        has_z = shapely.has_z(geoms)
        found = np.array(DIMS, dtype=object)[has_z.astype(int) + 2 * shapely.has_m(geoms)]
        empty = shapely.is_empty(geoms)
        found[empty] = None
        dims[present] = found
        with_z = has_z & ~empty
        if with_z.any():
            coords, index = shapely.get_coordinates(
                geoms[with_z], include_z=True, return_index=True
            )
            nonzero = np.zeros(int(with_z.sum()), dtype=bool)
            # (a NaN Z isn't 0)
            np.logical_or.at(nonzero, index, coords[:, 2] != 0)
            found_z = np.full(len(geoms), None, dtype=object)
            found_z[with_z] = np.where(nonzero, "nonzero", "zero")
            z_values[present] = found_z
    return dims, z_values


def _sql_geometry_type(expr: Any, backend: str) -> Any:
    import ibis

    geometry = _sql_geometry(expr, backend)
    is_empty = sql_function(backend, "is_empty", "boolean")(geometry)
    return ibis.cases((is_empty, ibis.literal("empty")), else_=_sql_type_name(geometry, backend))


def _sql_geometry_dims(expr: Any, backend: str) -> tuple[Any, Any]:
    """The dimensions of each geometry, and whether its Z values are all 0, in the database."""
    import ibis
    import ibis.expr.datatypes as dt

    geometry = _sql_geometry(expr, backend)
    is_empty = sql_function(backend, "is_empty", "boolean")(geometry)
    if backend == "bigquery":
        # (a `GEOGRAPHY` has no Z or M)
        no_z = ibis.literal(None, type="string")
        return ibis.cases((~is_empty, ibis.literal("xy")), else_=no_z), no_z
    # (DuckDB's `ST_ZMFlag()` and PostGIS's `ST_Zmflag()` give 0 for XY, 1 for XYM, 2 for XYZ,
    # and 3 for XYZM)
    flag = _st("ST_ZMFlag", (dt.geometry,), dt.int32)(geometry)
    dims = ibis.cases(
        *((~is_empty & (flag == code), ibis.literal(name)) for code, name in _ZM_FLAGS.items())
    )
    # (`ST_ZMin()` and `ST_ZMax()` are null for a geometry without Z in DuckDB, and 0 in PostGIS,
    # so they're only taken with Z)
    z_min, z_max = (
        _st(name, (dt.geometry,), dt.float64)(geometry) for name in ("ST_ZMin", "ST_ZMax")
    )
    has_z = ~is_empty & ((flag == 2) | (flag == 3))
    z_values = ibis.cases(
        (has_z & (z_min == 0) & (z_max == 0), ibis.literal("zero")),
        (has_z, ibis.literal("nonzero")),
    )
    return dims, z_values


def _sql_type_name(geometry: Any, backend: str) -> Any:
    import ibis

    # (DuckDB gives `POLYGON`, as an enum that Ibis takes for text, so text functions fail on it and
    # a cast is dropped; it can only be compared to the enum's own names. PostGIS and BigQuery
    # give `ST_Polygon`. Other types, like PostGIS's curves, are `unknown`)
    found = geometry.geometry_type()
    prefixed = backend in ("postgres", "bigquery")
    cases = [
        (found == (f"ST_{name}" if prefixed else name.upper()), name.lower()) for name in GEO_TYPES
    ]
    return ibis.cases(*cases, (found.notnull(), ibis.literal("unknown")))


def interrogate_geo_type(
    tbl: Any,
    column: str,
    types: list[str],
    format: str | None,
    na_pass: bool,
    dims: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """
    Check that the type of each geometry of a column is one of `types` (names in `GEO_TYPES`),
    and, with `dims`, that it has those dimensions (`xy`, `xyz`, `xym`, or `xyzm`). An empty
    geometry, or one that can't be decoded, is treated as missing, so `na_pass` decides.

    Returns the results table and, for the step's note, the number of geometries of each type
    (lowercase, with `empty` and `undecodable`), the number with each dimensions, and the numbers
    of geometries with Z whose Z values are all 0 and of those whose aren't.
    """
    step = "col_vals_geo_type"
    nw_tbl = nw.from_native(tbl)
    was_polars_lazy = is_polars_lazyframe(nw_tbl.to_native())
    added = {TYPE_COLUMN: "string", DIMS_COLUMN: "string", Z_COLUMN: "string"}
    _check_step_columns(nw_tbl, [column], step, TYPE_COLUMN)

    def compute(geometries: Geometries) -> dict[str, Any]:
        found_dims, z_values = _geometry_dims(geometries)
        return {
            TYPE_COLUMN: _geometry_types(geometries),
            DIMS_COLUMN: found_dims,
            Z_COLUMN: z_values,
        }

    def compute_sql(expr: Any, backend: str) -> dict[str, Any]:
        found_dims, z_values = _sql_geometry_dims(expr, backend)
        return {
            TYPE_COLUMN: _sql_geometry_type(expr, backend),
            DIMS_COLUMN: found_dims,
            Z_COLUMN: z_values,
        }

    results = with_geo_values(
        nw_tbl,
        column,
        step=step,
        added=added,
        compute=compute,
        compute_sql=compute_sql,
        format=format,
    )
    type_col = nw.col(TYPE_COLUMN)
    passes = type_col.is_in([name.lower() for name in types])
    if dims is not None:
        passes = passes & (nw.col(DIMS_COLUMN) == dims)
    results = results.with_columns(
        pb_is_good_=nw.when(type_col.is_null() | type_col.is_in(["empty", "undecodable"]))
        .then(nw.lit(na_pass))
        .otherwise(passes)
    )
    counts = _combination_counts(results, list(added))
    allowed = [name.lower() for name in types]
    types_found: dict[str, int] = {}
    dims_found: dict[str, int] = {}
    z_found: dict[str, int] = {}
    # (the dimensions of the geometries that have an allowed type but fail for their dimensions)
    other_dims: dict[str, int] = {}
    for (name, found_dims, z_value), n in counts.items():
        for found, key in ((types_found, name), (dims_found, found_dims), (z_found, z_value)):
            if key is not None:
                found[key] = found.get(key, 0) + n
        if dims is not None and name in allowed and found_dims not in (None, dims):
            other_dims[found_dims] = other_dims.get(found_dims, 0) + n
    info = {
        "types": types_found,
        "n_missing": sum(n for (name, _, _), n in counts.items() if name is None),
        "allowed": allowed,
        "dims": dims_found,
        "wanted_dims": dims,
        "other_dims": other_dims,
        "n_zero_z": z_found.get("zero", 0),
        "n_nonzero_z": z_found.get("nonzero", 0),
    }
    results = results.drop(list(added))
    return _lazy_if_needed(results, was_polars_lazy).to_native(), info


# ---------------------------------------------------------------------------------------------
# `col_vals_geo_precision()`
# ---------------------------------------------------------------------------------------------

# The column of the results of a `col_vals_geo_precision()` step with the number of decimals of
# each geometry (or point), from `decimals_floor()` to `min_decimals` (for that many or more); it's
# taken off once the step's counts are made
DECIMALS_COLUMN = "pb_geo_decimals_"

# The column of the results of a `col_vals_geo_precision()` or `col_vals_geo_not_stacked()` step
# that says which geometries are empty (`empty`) or can't be decoded (`undecodable`); it's taken
# off with the others
UNUSABLE_COLUMN = "pb_geo_unusable_"

# A coordinate times a power of 10 that's this large is taken to be a whole number (as a float it
# nearly is, and Narwhals rounds to an integer type on Ibis, which it would overflow)
_WHOLE_ABOVE = 1e15


def decimals_floor(min_decimals: int) -> int:
    """
    The fewest decimals that a coordinate is counted with for `min_decimals`: 0 (a whole number),
    or for a `min_decimals` of 0 or less, one less than it (a multiple of `10 ** (1 - min_decimals)`).
    """
    return min(0, min_decimals - 1)


def decimals_reason(decimals: int) -> str:
    """The reason of a row whose coordinates have `decimals` decimals (as `decimals_floor()`)."""
    return f"decimals: {decimals}" if decimals >= 0 else f"multiple of {10**-decimals}"


def _tolerance(v: Any) -> Any:
    # (relative, since the float error of a coordinate times a power of 10 grows with it)
    return 1e-9 + 1e-12 * v.abs()


def _np_decimals(values: Any, min_decimals: int) -> Any:
    """The decimals of each coordinate (from `decimals_floor()` to `min_decimals`), in NumPy."""
    import numpy as np

    found = np.full(len(values), min_decimals, dtype=np.int64)
    undecided = np.ones(len(values), dtype=bool)
    for d in range(decimals_floor(min_decimals), min_decimals):
        v = values * 10.0**d
        with np.errstate(invalid="ignore"):
            whole = (np.abs(v) >= _WHOLE_ABOVE) | (
                np.abs(v - np.round(v)) < 1e-9 + 1e-12 * np.abs(v)
            )
        found[undecided & whole] = d
        undecided &= ~whole
    return found


def _nw_decimals(x: nw.Expr, min_decimals: int) -> nw.Expr:
    """The decimals of a coordinate (from `decimals_floor()` to `min_decimals`), in Narwhals."""
    found = nw.lit(min_decimals, dtype=nw.Int64())
    for d in reversed(range(decimals_floor(min_decimals), min_decimals)):
        v = x * 10.0**d
        small = nw.when(v.abs() < _WHOLE_ABOVE).then(v).otherwise(nw.lit(0.0))
        whole = (small - small.round(0)).abs() < _tolerance(v)
        found = nw.when(whole).then(nw.lit(d, dtype=nw.Int64())).otherwise(found)
    return found


def _sql_decimals(x: Any, min_decimals: int) -> Any:
    """The decimals of a coordinate (from `decimals_floor()` to `min_decimals`), in the database."""
    import ibis
    import ibis.expr.datatypes as dt

    # (`round()` of a float is a float in both databases, where Ibis's casts it to an integer)
    round_float = _st("round", (dt.float64,), dt.float64)
    cases = []
    for d in range(decimals_floor(min_decimals), min_decimals):
        v = x * 10.0**d
        whole = (v.abs() >= _WHOLE_ABOVE) | ((v - round_float(v)).abs() < _tolerance(v))
        cases.append((whole, ibis.literal(d, type="int64")))
    return ibis.cases(*cases, else_=ibis.literal(min_decimals, type="int64"))


def _geometry_decimals(geometries: Geometries, min_decimals: int) -> dict[str, Any]:
    """
    The decimals of each geometry (the most of any of its x and y coordinates), and which are
    empty or can't be decoded, with shapely.
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    values = geometries.values
    decimals = np.full(len(values), None, dtype=object)
    unusable = np.full(len(values), None, dtype=object)
    present = np.array([value is not None for value in values], dtype=bool)
    geoms = values[present]
    if len(geoms):
        empty = shapely.is_empty(geoms)
        coords, index = shapely.get_coordinates(geoms, return_index=True)
        found = np.full(len(geoms), decimals_floor(min_decimals), dtype=np.int64)
        if len(coords):
            per_point = np.maximum(
                _np_decimals(coords[:, 0], min_decimals), _np_decimals(coords[:, 1], min_decimals)
            )
            np.maximum.at(found, index, per_point)
        found_decimals = found.astype(object)
        found_decimals[empty] = None
        decimals[present] = found_decimals
        found_unusable = np.full(len(geoms), None, dtype=object)
        found_unusable[empty] = "empty"
        unusable[present] = found_unusable
    unusable[geometries.undecodable] = "undecodable"
    return {DECIMALS_COLUMN: decimals, UNUSABLE_COLUMN: unusable}


def _sql_points(geometry: Any, backend: str) -> Any:
    """The points of a geometry (all its vertices), as `_sql_parts()` gives parts."""
    import ibis.expr.datatypes as dt

    points = _st("ST_Points", (dt.geometry,), dt.geometry)(geometry)
    if backend == "postgres":
        return points
    return _st("ST_Dump", (dt.geometry,), _dump_type())(points).map(
        lambda point_part: point_part.geom
    )


# A number of the WKT of a geometry (as BigQuery's `ST_ASTEXT()` writes it)
_WKT_NUMBER = r"-?[0-9]+(?:[.][0-9]*)?(?:[eE][-+]?[0-9]+)?"

# The decimals that the coordinates of a BigQuery `GEOGRAPHY` are rounded to before theirs are
# counted (BigQuery keeps a geography's points as unit vectors, so the coordinates it gives back
# may not be exactly those it was given)
_GEOGRAPHY_DECIMALS = 9


def _sql_geometry_decimals(expr: Any, backend: str, min_decimals: int) -> dict[str, Any]:
    import ibis
    import ibis.expr.datatypes as dt

    geometry = _sql_geometry(expr, backend)
    is_empty = sql_function(backend, "is_empty", "boolean")(geometry)
    if backend == "bigquery":
        # (BigQuery has no `ST_Points()` or `ST_Dump()` of the vertices, so the coordinates are
        # the numbers of the geography's WKT)
        numbers = _st("REGEXP_EXTRACT_ALL", (dt.string, dt.string), dt.Array(value_type=dt.string))(
            geometry.as_text(), ibis.literal(_WKT_NUMBER)
        )
        round_to = _st("ROUND", (dt.float64, dt.int64), dt.float64)
        per_point = numbers.map(
            lambda wkt_number: _sql_decimals(
                round_to(wkt_number.cast("float64"), ibis.literal(_GEOGRAPHY_DECIMALS)),
                min_decimals,
            )
        )
    else:
        x_of = _st("ST_X", (dt.geometry,), dt.float64)
        y_of = _st("ST_Y", (dt.geometry,), dt.float64)
        per_point = _sql_each(
            _sql_points(geometry, backend),
            backend,
            lambda point: ibis.greatest(
                _sql_decimals(x_of(point), min_decimals), _sql_decimals(y_of(point), min_decimals)
            ),
        )
    return {
        DECIMALS_COLUMN: ibis.cases((~is_empty, per_point.maxs())),
        UNUSABLE_COLUMN: ibis.cases((is_empty, ibis.literal("empty"))),
    }


def interrogate_geo_precision(
    tbl: Any, column: str | GeoPoint, min_decimals: int, format: str | None, na_pass: bool
) -> tuple[Any, dict[str, Any]]:
    """
    Check that each geometry (or point) of a column has a coordinate with at least `min_decimals`
    decimals (for a `min_decimals` of 0 or less, a coordinate that isn't a multiple of
    `10 ** (1 - min_decimals)`). The x and y coordinates are checked, and not Z or M. An empty
    geometry, or one that can't be decoded, is treated as missing, so `na_pass` decides.

    The reason each row fails is in the `pb_reason_` column of the results (see
    `decimals_reason()`). Returns the results table and, for the step's note, the number of
    failing rows with each number of decimals.
    """
    step = "col_vals_geo_precision"
    nw_tbl = nw.from_native(tbl)
    was_polars_lazy = is_polars_lazyframe(nw_tbl.to_native())
    added = {DECIMALS_COLUMN: "int64", UNUSABLE_COLUMN: "string"}

    if isinstance(column, GeoPoint):
        for name in (*added, REASON_COLUMN):
            _check_step_columns(nw_tbl, column.columns, step, name)
        lon, lat, missing = _point_exprs(nw_tbl, column, step)
        # (not `max_horizontal()`, which in older Narwhals with pandas refuses two expressions of
        # literals, both named "literal")
        lon_decimals, lat_decimals = (
            _nw_decimals(lon, min_decimals),
            _nw_decimals(lat, min_decimals),
        )
        decimals = nw.when(lon_decimals >= lat_decimals).then(lon_decimals).otherwise(lat_decimals)
        results = nw_tbl.with_columns(
            nw.when(~missing).then(decimals).alias(DECIMALS_COLUMN),
            nw.lit(None, dtype=nw.String()).alias(UNUSABLE_COLUMN),
        )
    else:
        _check_step_columns(nw_tbl, [column], step, REASON_COLUMN)
        results = with_geo_values(
            nw_tbl,
            column,
            step=step,
            added=added,
            compute=lambda geometries: _geometry_decimals(geometries, min_decimals),
            compute_sql=lambda expr, backend: _sql_geometry_decimals(expr, backend, min_decimals),
            format=format,
        )
        missing = nw.col(column).is_null()

    decimals_col = nw.col(DECIMALS_COLUMN)
    unusable_col = nw.col(UNUSABLE_COLUMN)
    floor = decimals_floor(min_decimals)
    reasons = [
        (missing, MISSING_REASON),
        (unusable_col == "empty", "empty"),
        (unusable_col == "undecodable", "undecodable"),
        *((decimals_col == d, decimals_reason(d)) for d in range(floor, min_decimals)),
    ]
    results = results.with_columns(
        _first_case(reasons).alias(REASON_COLUMN),
        pb_is_good_=nw.when(decimals_col.is_null())
        .then(nw.lit(na_pass))
        .otherwise(decimals_col >= min_decimals),
    )
    counts = _value_counts(results, REASON_COLUMN)
    info = {
        "decimals": {
            d: counts[decimals_reason(d)]
            for d in range(floor, min_decimals)
            if counts.get(decimals_reason(d))
        },
        "min_decimals": min_decimals,
        "n_missing": counts.get(MISSING_REASON, 0),
        "n_empty": counts.get("empty", 0),
        "n_undecodable": counts.get("undecodable", 0),
        "point": isinstance(column, GeoPoint),
    }
    results = results.drop(list(added))
    return _lazy_if_needed(results, was_polars_lazy).to_native(), info


# ---------------------------------------------------------------------------------------------
# `col_vals_geo_not_stacked()`
# ---------------------------------------------------------------------------------------------

# The columns of the results of a `col_vals_geo_not_stacked()` step with each row's location (the
# x and y of a point, rounded to `decimals=`, or the normalized WKB of a geometry, as hex text, in
# the first), the location with its missing values filled in and whether it's missing (which the
# rows are counted by), and the number of rows at it; they're taken off once the step's counts are
# made
KEY_COLUMN = "pb_geo_key_"
KEY_Y_COLUMN = "pb_geo_key_y_"
FILLED_COLUMNS = {KEY_COLUMN: "pb_geo_key_filled_", KEY_Y_COLUMN: "pb_geo_key_y_filled_"}
KEY_MISSING_COLUMN = "pb_geo_key_missing_"
COUNT_COLUMN = "pb_geo_n_"

# The number of the most stacked locations that the note gives
STACKED_SHOWN = 5


def _point_key(x: nw.Expr, decimals: int | None) -> nw.Expr:
    # (a coordinate rounded to `decimals` is kept as a whole number of `10 ** -decimals`, so that
    # equal ones are equal as floats; adding 0.0 makes -0.0 the same as 0.0; and the cast is for
    # PostGIS, where `round()` gives a numeric, which comes back as decimals)
    if decimals is not None:
        x = (x * 10.0**decimals).round(0).cast(nw.Float64())
    return x + 0.0


def _geometry_keys(geometries: Geometries, decimals: int | None) -> dict[str, Any]:
    """
    The location of each geometry: the WKB of it in 2D, with its coordinates on the grid of
    `decimals` (if given), normalized (so that the start of a ring and the order of the parts don't
    matter), as hex text; with which are empty or can't be decoded, with shapely.
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    values = geometries.values
    keys = np.full(len(values), None, dtype=object)
    unusable = np.full(len(values), None, dtype=object)
    present = np.array([value is not None for value in values], dtype=bool)
    geoms = values[present]
    if len(geoms):
        empty = shapely.is_empty(geoms)
        flat = shapely.force_2d(geoms)
        if decimals is not None:
            flat = shapely.set_precision(flat, 10.0**-decimals)
        found = shapely.to_wkb(shapely.normalize(flat), hex=True).astype(object)
        found[empty] = None
        keys[present] = found
        found_unusable = np.full(len(geoms), None, dtype=object)
        found_unusable[empty] = "empty"
        unusable[present] = found_unusable
    unusable[geometries.undecodable] = "undecodable"
    return {KEY_COLUMN: keys, UNUSABLE_COLUMN: unusable}


def _sql_geometry_keys(expr: Any, backend: str, decimals: int | None) -> dict[str, Any]:
    import ibis
    import ibis.expr.datatypes as dt

    G = dt.geometry
    geometry = _sql_geometry(expr, backend)
    is_empty = sql_function(backend, "is_empty", "boolean")(geometry)
    flat = _st("ST_Force2D", (G,), G)(geometry)
    if decimals is not None:
        flat = _st("ST_ReducePrecision", (G, dt.float64), G)(flat, 10.0**-decimals)
    normalized = _st("ST_Normalize", (G,), G)(flat)
    if backend == "postgres":
        as_binary = _st("ST_AsBinary", (G,), dt.binary)
        key = _st("encode", (dt.binary, dt.string), dt.string)(as_binary(normalized), "hex")
    else:
        key = _st("ST_AsHEXWKB", (G,), dt.string)(normalized)
    return {
        KEY_COLUMN: ibis.cases((~is_empty, key)),
        UNUSABLE_COLUMN: ibis.cases((is_empty, ibis.literal("empty"))),
    }


def _number_text(value: float) -> str:
    text = f"{value:.12g}"
    return "0" if text == "-0" else text


def _key_location(key: str, shapely: Any) -> tuple[str, tuple[float, float] | None]:
    """
    The text of a geometry's location from its key (its WKB as hex): `(x, y)` for a point, and
    abbreviated WKT for others (or the type, without shapely); with the point, if it's one.
    """
    data = bytes.fromhex(key)
    if shapely is not None:
        geometry = shapely.from_wkb(data)
        if shapely.get_type_id(geometry) == 0 and not shapely.is_empty(geometry):
            x, y = shapely.get_x(geometry), shapely.get_y(geometry)
            return f"({_number_text(x)}, {_number_text(y)})", (float(x), float(y))
        return geometries_as_text([geometry], shapely)[0], None
    import struct

    order = "<" if data[0] == 1 else ">"
    (code,) = struct.unpack(f"{order}I", data[1:5])
    if code == 1 and len(data) == 21:
        x, y = struct.unpack(f"{order}dd", data[5:21])
        return f"({_number_text(x)}, {_number_text(y)})", (x, y)
    names = {1: "Point", 2: "LineString", 3: "Polygon", 4: "MultiPoint", 5: "MultiLineString"}
    names.update({6: "MultiPolygon", 7: "GeometryCollection"})
    return f"a {names.get(code % 1000, 'geometry')}", None


def _with_countries(
    entries: list[tuple[str, tuple[float, float] | None, int]], in_lon_lat: bool
) -> list[dict[str, Any]]:
    """
    The locations that a note lists, from the text, the point (if it's one), and the number of
    rows of each, with the country of the bundled boundaries that each point is in, for a point in
    longitude and latitude (with shapely).
    """
    from pointblank._geo import _shapely_or_none

    locations: list[dict[str, Any]] = [
        {"location": text, "n": n, "country": None} for text, _, n in entries
    ]
    if _shapely_or_none() is not None and in_lon_lat:
        from pointblank._geo_region import countries_at

        in_range = [
            (k, xy)
            for k, (_, xy, _) in enumerate(entries)
            if xy is not None and -180 <= xy[0] <= 180 and -90 <= xy[1] <= 90
        ]
        codes = countries_at([xy for _, xy in in_range])
        for (k, _), code in zip(in_range, codes):
            locations[k]["country"] = code
    return locations


def _stacked_locations(
    stacked: Any, keys: list[str], point: bool, decimals: int | None, in_lon_lat: bool
) -> tuple[int, list[dict[str, Any]]]:
    """
    The number of locations of the rows in `stacked` (those over `max_rows`), and the
    `STACKED_SHOWN` of them with the most rows: the text of each, its number of rows, and the
    country of the bundled boundaries that it's in, for a point in longitude and latitude (with
    shapely).
    """
    from pointblank._geo import _shapely_or_none

    grouped = stacked.group_by(*keys).agg(nw.len().alias("pb_n_"))
    n_locations = grouped.select(nw.len().alias("pb_n_"))
    if isinstance(n_locations, nw.LazyFrame):
        n_locations = n_locations.collect()
    n_locations = int(n_locations.item(0, "pb_n_") or 0)
    if not n_locations:
        return 0, []
    top = grouped.sort(["pb_n_", *keys], descending=[True] + [False] * len(keys)).head(
        STACKED_SHOWN
    )
    if isinstance(top, nw.LazyFrame):
        top = top.collect()
    shapely = _shapely_or_none()
    entries: list[tuple[str, tuple[float, float] | None, int]] = []
    for row in top.rows(named=True):
        if point:
            scale = 1.0 if decimals is None else 10.0**decimals
            x, y = float(row[KEY_COLUMN]) / scale, float(row[KEY_Y_COLUMN]) / scale
            text, xy = f"({_number_text(x)}, {_number_text(y)})", (x, y)
        else:
            text, xy = _key_location(str(row[KEY_COLUMN]), shapely)
        entries.append((text, xy, int(row["pb_n_"])))
    return n_locations, _with_countries(entries, in_lon_lat)


# The columns of the join of the point locations on a grid of cells of side `within=` (see
# `_near_point_counts()`): the cell of a location, and the other location of a pair with its number
# of rows; and the column of the row numbers of an eager table, which the counts are joined back in
# the order of
_CELL_X = "pb_geo_cell_x_"
_CELL_Y = "pb_geo_cell_y_"
_NEAR_X = "pb_geo_near_x_"
_NEAR_Y = "pb_geo_near_y_"
_NEAR_N = "pb_geo_near_n_"
_ROW_COLUMN = "pb_geo_row_"

# The number of the locations with the most rows that are first fetched to choose those that the
# note lists with `within=` (see `spread_out()`), which is multiplied by 8 while too few are found
_FETCHED = 64


def _cell(x: nw.Expr, within: float) -> nw.Expr:
    # (a coordinate far beyond the others is in the last cell, rather than in one whose number
    # overflows; a cell number is a whole number, as a float or an integer)
    return (x / within).clip(-_WHOLE_ABOVE, _WHOLE_ABOVE).floor()


def _near_point_counts(results: Any, within: float) -> Any:
    """
    The number of rows within `within` of each point location of `results` (in `KEY_COLUMN` and
    `KEY_Y_COLUMN`), its own included, in `COUNT_COLUMN`: the distinct locations are put in cells
    of side `within`, each is joined to the locations of the 9 cells around its own, and the pairs
    are kept by their distance.
    """
    x, y = nw.col(KEY_COLUMN), nw.col(KEY_Y_COLUMN)
    distinct = (
        results.filter(~x.is_null())
        .group_by(KEY_COLUMN, KEY_Y_COLUMN)
        .agg(nw.len().alias(_NEAR_N))
        .with_columns(_cell(x, within).alias(_CELL_X), _cell(y, within).alias(_CELL_Y))
    )
    others = distinct.select(
        nw.col(_CELL_X), nw.col(_CELL_Y), x.alias(_NEAR_X), y.alias(_NEAR_Y), nw.col(_NEAR_N)
    )
    around = nw.concat(
        [
            distinct.select(
                x,
                y,
                (nw.col(_CELL_X) + dx).alias(_CELL_X),
                (nw.col(_CELL_Y) + dy).alias(_CELL_Y),
            )
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
        ]
    )
    pairs = around.join(others, on=[_CELL_X, _CELL_Y], how="inner")
    dx, dy = x - nw.col(_NEAR_X), y - nw.col(_NEAR_Y)
    # (a location is near itself whatever its coordinates, even infinite ones)
    near = ((x == nw.col(_NEAR_X)) & (y == nw.col(_NEAR_Y))) | (
        dx * dx + dy * dy <= within * within
    )
    # (the rows of the pairs that aren't near count as 0, rather than being filtered out: Polars
    # 2.0 pushes a filter of the pairs into the join and loses the columns of its right side; each
    # location is paired with itself, so it keeps its own rows)
    return (
        pairs.with_columns(nw.when(near).then(nw.col(_NEAR_N)).otherwise(0).alias(_NEAR_N))
        .group_by(KEY_COLUMN, KEY_Y_COLUMN)
        .agg(nw.col(_NEAR_N).sum().alias(COUNT_COLUMN))
    )


def _join_in_order(nw_tbl: Any, other: Any, on: list[str]) -> Any:
    """
    The left join of `other` to a table on `on`, with the rows of an eager table or a Polars
    LazyFrame in their order (a join doesn't keep it with PyArrow, and needn't with Polars).
    """
    native = nw_tbl.to_native()
    if isinstance(nw_tbl, nw.DataFrame):
        indexed = nw_tbl.with_row_index(_ROW_COLUMN)
    elif is_polars_lazyframe(native):
        indexed = nw.from_native(native.with_row_index(_ROW_COLUMN))
    else:
        return nw_tbl.join(other, on=on, how="left")
    return indexed.join(other, on=on, how="left").sort(_ROW_COLUMN).drop(_ROW_COLUMN)


def spread_out(
    fetch: Callable[[int], list[tuple[Any, int]]], near: Callable[[Any, Any], bool]
) -> list[tuple[Any, int]]:
    """
    The locations that the note of a step with `within=` lists: the location with the most rows
    near it, and then each next one with the most that isn't `near` one already listed, up to
    `STACKED_SHOWN` of them (and one more, to tell if there are more). `fetch(n)` gives the `n`
    locations with the most rows near them (those over `max_rows`), each with its number of rows,
    the most first.
    """
    limit = _FETCHED
    while True:
        candidates = fetch(limit)
        listed: list[tuple[Any, int]] = []
        for candidate in candidates:
            if not any(near(candidate[0], other[0]) for other in listed):
                listed.append(candidate)
                if len(listed) > STACKED_SHOWN:
                    return listed
        if len(candidates) < limit:
            return listed
        limit *= 8


def _spread_out_points(
    counts: Any, max_rows: int, within: float, in_lon_lat: bool
) -> list[dict[str, Any]]:
    """The point locations that the note lists with `within=` (see `spread_out()`)."""

    def fetch(limit: int) -> list[tuple[Any, int]]:
        top = (
            counts.filter(nw.col(COUNT_COLUMN) > max_rows)
            .sort([COUNT_COLUMN, KEY_COLUMN, KEY_Y_COLUMN], descending=[True, False, False])
            .head(limit)
        )
        if isinstance(top, nw.LazyFrame):
            top = top.collect()
        return [
            ((float(row[KEY_COLUMN]), float(row[KEY_Y_COLUMN])), int(row[COUNT_COLUMN]))
            for row in top.rows(named=True)
        ]

    def near(a: tuple[float, float], b: tuple[float, float]) -> bool:
        dx, dy = a[0] - b[0], a[1] - b[1]
        return a == b or dx * dx + dy * dy <= within * within

    entries: list[tuple[str, tuple[float, float] | None, int]] = [
        (f"({_number_text(x)}, {_number_text(y)})", (x, y), n)
        for (x, y), n in spread_out(fetch, near)
    ]
    return _with_countries(entries, in_lon_lat)


def stacked_reason(count: nw.Expr, within: float | None) -> nw.Expr:
    """The reason of a row at a location with `count` rows (`stacked: 12 rows within 0.5`)."""
    # (a count that a join left missing is a float with pandas, so it's made a whole number)
    end = " rows" if within is None else f" rows within {within_text(within)}"
    text = count.fill_null(0).cast(nw.Int64()).cast(nw.String())
    return nw.concat_str([nw.lit("stacked: "), text, nw.lit(end)])


def within_text(within: float) -> str:
    """The `within=` of a `col_vals_geo_not_stacked()` step, as it was given."""
    return str(int(within)) if float(within).is_integer() else f"{within:g}"


def interrogate_geo_not_stacked(
    tbl: Any,
    column: str | GeoPoint,
    max_rows: int,
    decimals: int | None,
    format: str | None,
    na_pass: bool,
    within: float | None = None,
) -> tuple[Any, dict[str, Any]]:
    """
    Check that no more than `max_rows` rows have the location of each geometry (or point) of a
    column: the same point (with its coordinates rounded to `decimals`, if given), or the same
    geometry, whatever the start of its rings or the order of its parts (with its coordinates on
    the grid of `decimals`). Z and M aren't part of a location. An empty geometry, or one that can't
    be decoded, is treated as missing, so `na_pass` decides.

    With `within`, a row's count is of the rows whose location is within `within` of its own, its
    own included: points within that distance, and geometries within that Hausdorff distance (each
    covered by the other's buffer of `within`; see `pointblank._geo_pairs`).

    The reason each row fails is in the `pb_reason_` column of the results (`stacked: 12 rows`).
    Returns the results table and, for the step's note, the number of failing rows, the number of
    their locations, and the locations with the most rows (see `_stacked_locations()`, and
    `spread_out()` with `within`).
    """
    step = "col_vals_geo_not_stacked"
    nw_tbl = nw.from_native(tbl)
    was_polars_lazy = is_polars_lazyframe(nw_tbl.to_native())
    added = [
        KEY_COLUMN,
        KEY_Y_COLUMN,
        *FILLED_COLUMNS.values(),
        KEY_MISSING_COLUMN,
        UNUSABLE_COLUMN,
        COUNT_COLUMN,
        REASON_COLUMN,
        _ROW_COLUMN,
    ]
    point = isinstance(column, GeoPoint)
    # (with `within=`, the locations that the note lists; see `spread_out()`)
    listing: Callable[[], list[dict[str, Any]]] = list

    if isinstance(column, GeoPoint):
        for name in added:
            _check_step_columns(nw_tbl, column.columns, step, name)
        lon, lat, missing = _point_exprs(nw_tbl, column, step)
        results = nw_tbl.with_columns(
            nw.when(~missing).then(_point_key(lon, decimals)).alias(KEY_COLUMN),
            nw.when(~missing).then(_point_key(lat, decimals)).alias(KEY_Y_COLUMN),
            nw.lit(None, dtype=nw.String()).alias(UNUSABLE_COLUMN),
        )
        keys = [KEY_COLUMN, KEY_Y_COLUMN]
        fill: float | str = 0.0
        in_lon_lat = True
    else:
        for name in added:
            _check_step_columns(nw_tbl, [column], step, name)
        crs = _column_or_database_crs(nw_tbl, column)
        missing = nw.col(column).is_null()
        keys = [KEY_COLUMN]
        fill = ""
        # (a column with no CRS is taken to be in longitude and latitude if its points are in
        # range)
        in_lon_lat = crs is None or is_geographic(crs)
        if within is not None:
            from pointblank._geo_pairs import near_copies

            results, listing = near_copies(nw_tbl, column, within, max_rows, format, in_lon_lat)
        else:
            results = with_geo_values(
                nw_tbl,
                column,
                step=step,
                added={KEY_COLUMN: "string", UNUSABLE_COLUMN: "string"},
                compute=lambda geometries: _geometry_keys(geometries, decimals),
                compute_sql=lambda expr, backend: _sql_geometry_keys(expr, backend, decimals),
                format=format,
                # (BigQuery has no `ST_Normalize()` or `ST_ReducePrecision()`)
                sql_lookup=lambda native, backend: backend == "bigquery",
            )

    count = nw.col(COUNT_COLUMN)
    if within is not None:
        if point:
            counts = _near_point_counts(results, within)
            results = _join_in_order(results, counts, keys)

            def listing() -> list[dict[str, Any]]:
                return _spread_out_points(counts, max_rows, within, in_lon_lat)

        # (a row with no count is missing, empty, or can't be decoded)
        key_missing = count.is_null()
    else:
        # (the rows are counted by keys with no missing values, since `over()` of a missing key
        # gives the counts in the wrong rows, or fails, with pandas and PyArrow in older Narwhals)
        key_missing = nw.col(KEY_COLUMN).is_null()
        filled = [FILLED_COLUMNS[key] for key in keys]
        results = results.with_columns(
            *(nw.col(key).fill_null(fill).alias(FILLED_COLUMNS[key]) for key in keys),
            key_missing.alias(KEY_MISSING_COLUMN),
        ).with_columns(nw.len().over(*filled, KEY_MISSING_COLUMN).alias(COUNT_COLUMN))
    is_stacked = ~key_missing & (count > max_rows)
    unusable_col = nw.col(UNUSABLE_COLUMN)
    results = results.with_columns(
        nw.when(missing)
        .then(nw.lit(MISSING_REASON))
        .otherwise(
            nw.when(~unusable_col.is_null())
            .then(unusable_col)
            .otherwise(nw.when(is_stacked).then(stacked_reason(count, within)))
        )
        .alias(REASON_COLUMN),
        pb_is_good_=nw.when(key_missing).then(nw.lit(na_pass)).otherwise(count <= max_rows),
    )
    n_stacked = _count(results, is_stacked)
    if within is None:
        n_locations, locations = _stacked_locations(
            results.filter(is_stacked), keys, point, decimals, in_lon_lat
        )
    else:
        n_locations = None
        locations = listing() if n_stacked else []
    unusable = _value_counts(results, UNUSABLE_COLUMN)
    info = {
        "n_stacked": n_stacked,
        "n_locations": n_locations,
        "locations": locations[:STACKED_SHOWN],
        "more_locations": len(locations) > STACKED_SHOWN,
        "max_rows": max_rows,
        "decimals": decimals,
        "within": within,
        "n_missing": _count(results, missing),
        "n_empty": unusable.get("empty", 0),
        "n_undecodable": unusable.get("undecodable", 0),
        "point": point,
    }
    present = set(results.collect_schema().names())
    taken_off = [KEY_COLUMN, KEY_Y_COLUMN, *FILLED_COLUMNS.values(), KEY_MISSING_COLUMN]
    results = results.drop(
        [name for name in [*taken_off, UNUSABLE_COLUMN, COUNT_COLUMN] if name in present]
    )
    return _lazy_if_needed(results, was_polars_lazy).to_native(), info


# ---------------------------------------------------------------------------------------------
# `col_vals_geo_speed()`
# ---------------------------------------------------------------------------------------------

# The units of `col_vals_geo_speed()`: each one's factor from metres per second, and the unit of
# the distances in the results, with its length in metres
SPEED_UNITS = {
    "km/h": (3.6, "km", 1000.0),
    "m/s": (1.0, "m", 1.0),
    "mph": (3600 / 1609.344, "mi", 1609.344),
    "kn": (3600 / 1852, "nmi", 1852.0),
}

# The mean radius of the Earth, in metres (that of the IUGG)
EARTH_RADIUS = 6_371_008.8

# The columns of the results of a `col_vals_geo_speed()` step that the step report shows: the
# point before each row's on its track, the distance to it (in the unit of `SPEED_UNITS`), the time
# since it (in seconds), and the speed (in the step's units); they're missing for the first row of
# a track, and the speed is missing for a row at the same time as the one before
PREV_X_COLUMN = "pb_prev_x_"
PREV_Y_COLUMN = "pb_prev_y_"
DISTANCE_COLUMN = "pb_distance_"
ELAPSED_COLUMN = "pb_time_"
SPEED_COLUMN = "pb_speed_"
SPEED_COLUMNS = (PREV_X_COLUMN, PREV_Y_COLUMN, DISTANCE_COLUMN, ELAPSED_COLUMN, SPEED_COLUMN)

# The columns of the results of a `col_vals_geo_speed()` step with each row's x and y, its time in
# seconds (and that time, or 0 for a row that isn't on a track, to order the rows by), whether it's
# on a track, and its `by=` values with the missing ones filled in; with those of the row before
# and the row before that (as `pb_geo_x_1_`, `pb_geo_x_2_`, ...), and the distances to them; they're
# taken off once the step's counts are made
X_COLUMN = "pb_geo_x_"
Y_COLUMN = "pb_geo_y_"
TIME_COLUMN = "pb_geo_t_"
TIME_ORDER_COLUMN = "pb_geo_t_order_"
ON_TRACK_COLUMN = "pb_geo_on_track_"
BY_COLUMN = "pb_geo_by_{}_"
DISTANCE_COLUMNS = ("pb_geo_distance_1_", "pb_geo_distance_2_")


def _shifted(name: str, n: int) -> str:
    return f"{name}{n}_"


def _series(u: nw.Expr, coefficients: list[float]) -> nw.Expr:
    """The sum of `coefficients[k] * u ** k`, in Horner's form."""
    total = nw.lit(coefficients[-1])
    for c in reversed(coefficients[:-1]):
        total = total * u + c
    return total


def _sin_squared(a: nw.Expr) -> nw.Expr:
    """
    The square of the sine of an angle `a` in radians, from 0 to π/2, as its Taylor series (with
    no subtraction from 1, so it's as precise for a small angle as for a large one).
    """
    # (sin²(a) = Σ (-1)^(n+1) 2^(2n-1) a^(2n) / (2n)!, for n from 1; Narwhals has no `sin()` before
    # version 2.12, and to 13 terms the error is less than 1e-14)
    u = a * a
    terms = [(-1) ** (n + 1) * 2 ** (2 * n - 1) / math.factorial(2 * n) for n in range(1, 14)]
    return u * _series(u, terms)


def _cos(a: nw.Expr) -> nw.Expr:
    """The cosine of an angle `a` in radians, from -π/2 to π/2, as its Taylor series."""
    terms = [(-1) ** n / math.factorial(2 * n) for n in range(11)]
    return _series(a * a, terms)


def _with_distances(
    results: Any, segments: list[tuple[str, str, str, str]], geographic: bool, unit: float
) -> Any:
    """
    Add the distance, in metres, of each of the segments (the x and y columns of its start and of
    its end) as `DISTANCE_COLUMNS`: the chord of a great circle for longitudes and latitudes (with
    the mean radius of the Earth), and the straight line, in the CRS's units of `unit` metres,
    otherwise.
    """
    names = DISTANCE_COLUMNS[: len(segments)]
    if not geographic:
        return results.with_columns(
            (((nw.col(x1) - nw.col(x0)) ** 2 + (nw.col(y1) - nw.col(y0)) ** 2).sqrt() * unit).alias(
                name
            )
            for (x0, y0, x1, y1), name in zip(segments, names)
        )

    # The chord is 2R √(sin²(Δφ / 2) + cos φ₁ cos φ₂ sin²(Δλ / 2)); half of each difference is
    # taken first (with that of the longitudes folded into 0 to 90 degrees, which has the same
    # sine), so that the series are given angles they're precise for
    radians = math.pi / 180
    halves = {}
    for k, (x0, y0, x1, y1) in enumerate(segments):
        half_lon = (nw.col(x1) - nw.col(x0)).abs() / 2
        folded = nw.when(half_lon > 90).then(180 - half_lon).otherwise(half_lon)
        halves.update(
            {
                f"pb_geo_half_lat_{k}_": (nw.col(y1) - nw.col(y0)) / 2 * radians,
                f"pb_geo_half_lon_{k}_": folded * radians,
                f"pb_geo_lat_0_{k}_": nw.col(y0) * radians,
                f"pb_geo_lat_1_{k}_": nw.col(y1) * radians,
            }
        )
    results = results.with_columns(expr.alias(name) for name, expr in halves.items())
    distances = []
    for k, name in enumerate(names):
        haversine = _sin_squared(nw.col(f"pb_geo_half_lat_{k}_")) + _cos(
            nw.col(f"pb_geo_lat_0_{k}_")
        ) * _cos(nw.col(f"pb_geo_lat_1_{k}_")) * _sin_squared(nw.col(f"pb_geo_half_lon_{k}_"))
        distances.append((haversine.sqrt() * (2 * EARTH_RADIUS)).alias(name))
    return results.with_columns(distances).drop(list(halves))


def _metres_per_unit(crs: Any, step: str, column: str) -> float:
    """The length in metres of the unit of a CRS that isn't geographic (with pyproj)."""
    pyproj = _pyproj_or_none()
    if pyproj is None:
        raise StepEvaluationError(
            f"{step}() needs pyproj for the unit of the CRS of {column!r} ({crs_label(crs)}), "
            f"which isn't longitude and latitude: install it with {GEO_INSTALL_HINT}."
        )
    try:
        factor = _pyproj_crs(pyproj, crs).axis_info[0].unit_conversion_factor
    except Exception:
        factor = None
    if not factor:
        raise StepEvaluationError(
            f"{step}() can't find the unit of the CRS of {column!r} ({crs_label(crs)})."
        )
    return float(factor)


def _geometry_xy(geometries: Geometries) -> dict[str, Any]:
    """The x and y of each point, and why a geometry has none, with shapely."""
    x, flags = _measures(geometries, "x")
    y, _ = _measures(geometries, "y")
    return {X_COLUMN: x, Y_COLUMN: y, UNUSABLE_COLUMN: flags}


def _sql_geometry_xy(expr: Any, backend: str) -> dict[str, Any]:
    x, flag = _sql_measures(expr, backend, "x")
    y, _ = _sql_measures(expr, backend, "y")
    return {X_COLUMN: x, Y_COLUMN: y, UNUSABLE_COLUMN: flag}


def _with_seconds(results: Any, order_by: str, step: str) -> Any:
    """
    Add the time of each row, in seconds, as `TIME_COLUMN`: that of a datetime `order_by` since
    1970 (or, for a numeric one, its value).
    """
    dtype = results.collect_schema()[order_by]
    if dtype.is_numeric():
        return results.with_columns(nw.col(order_by).cast(nw.Float64()).alias(TIME_COLUMN))
    if dtype != nw.Datetime:
        raise StepEvaluationError(
            f"The column {order_by!r} of the {step}() step (in `order_by=`) isn't a datetime or "
            f"numeric column (it's {dtype})."
        )
    native = results.to_native()
    if results.implementation == nw.Implementation.IBIS:
        import ibis
        import ibis.expr.datatypes as dt

        t = native[order_by]
        if ibis.get_backend(native).name == "sqlite":
            # (SQLite's seconds are whole numbers, but its Julian days have the fractions)
            julian_day = _st("julianday", (dt.timestamp,), dt.float64)
            seconds = (julian_day(t) - 2440587.5) * 86400.0
        else:
            # (Ibis has the seconds as a 32-bit integer, which a fraction of a second fails)
            seconds = t.epoch_seconds().cast("float64")
        return nw.from_native(native.mutate(**{TIME_COLUMN: seconds}))
    if results.implementation.is_pyspark() or results.implementation.is_pyspark_connect():
        from pyspark.sql import functions as F

        return nw.from_native(native.withColumn(TIME_COLUMN, F.col(order_by).cast("double")))
    return results.with_columns((nw.col(order_by).dt.timestamp("us") / 1e6).alias(TIME_COLUMN))


def _fill_expr(results: Any, name: str) -> nw.Expr:
    """A column with its missing values filled in, with a value of its type."""
    dtype = results.collect_schema()[name]
    if dtype == nw.String:
        return nw.col(name).fill_null("")
    if dtype == nw.Boolean:
        return nw.col(name).fill_null(False)
    if dtype.is_numeric():
        return nw.col(name).fill_null(0)
    return nw.col(name).cast(nw.String()).fill_null("")


def _counts(nw_tbl: Any, conditions: dict[str, nw.Expr]) -> dict[str, int]:
    """The number of rows for which each condition holds, in one query."""
    one, zero = nw.lit(1, dtype=nw.Int64()), nw.lit(0, dtype=nw.Int64())
    counted = nw_tbl.select(
        nw.when(condition).then(one).otherwise(zero).sum().alias(name)
        for name, condition in conditions.items()
    )
    if isinstance(counted, nw.LazyFrame):
        counted = counted.collect()
    return {name: int(counted.item(0, name) or 0) for name in conditions}


def interrogate_geo_speed(
    tbl: Any,
    column: str | GeoPoint,
    max_speed: float,
    order_by: str,
    by: list[str],
    units: str,
    format: str | None,
    na_pass: bool,
) -> tuple[Any, dict[str, Any]]:
    """
    Check that the speed from the point before each row's on its track to the row's point isn't
    over `max_speed` (in `units`). A track is the rows with the same `by` values, in the order of
    `order_by` (a datetime column, or a numeric one of seconds), and its first row passes. Two rows
    of a track at the same time fail in different places, and pass in the same place.

    The distance between points in longitude and latitude (a `pb.geo.point()`, or a geometry
    column with a geographic CRS or none) is the chord of a great circle, a little shorter than
    the great circle for points far apart; that between points in another CRS is a straight line,
    in the CRS's unit (with pyproj). A geometry column must have points. A missing point, time, or
    `by` value, an empty point, or one that can't be decoded is treated as missing, so `na_pass`
    decides, and the row isn't part of its track; so is a point out of the range of longitude and
    latitude, which fails.

    The reason each row fails is in the `pb_reason_` column of the results (`too fast`, `same
    time`, or `out of range`), and the results keep the columns of `SPEED_COLUMNS`. Returns the
    results table and, for the step's note, the numbers of rows too fast, at the same time, and in
    spikes (failing after a failing row: a point that's off the track gives two in a row), and
    the fastest speed.
    """
    step = "col_vals_geo_speed"
    nw_tbl = nw.from_native(tbl)
    was_polars_lazy = is_polars_lazyframe(nw_tbl.to_native())
    point = isinstance(column, GeoPoint)
    checked = [*(column.columns if point else [column]), order_by, *by]
    by_columns = [BY_COLUMN.format(k) for k in range(len(by))]
    names = [X_COLUMN, Y_COLUMN, TIME_COLUMN, ON_TRACK_COLUMN, *by_columns]
    added = [
        *names,
        *(_shifted(name, n) for n in (1, 2) for name in names),
        TIME_ORDER_COLUMN,
        UNUSABLE_COLUMN,
        *DISTANCE_COLUMNS,
        *SPEED_COLUMNS,
        REASON_COLUMN,
    ]
    for name in added:
        _check_step_columns(nw_tbl, checked, step, name)

    if point:
        lon, lat, missing = _point_exprs(nw_tbl, column, step)
        results = nw_tbl.with_columns(
            nw.when(~missing).then(lon.cast(nw.Float64())).alias(X_COLUMN),
            nw.when(~missing).then(lat.cast(nw.Float64())).alias(Y_COLUMN),
        )
        geographic, unit = True, 1.0
    else:
        crs = _column_or_database_crs(nw_tbl, column)
        results = with_geo_values(
            nw_tbl,
            column,
            step=step,
            added={X_COLUMN: "float64", Y_COLUMN: "float64", UNUSABLE_COLUMN: "string"},
            compute=_geometry_xy,
            compute_sql=_sql_geometry_xy,
            format=format,
        )
        n_not_points = _count(results, nw.col(UNUSABLE_COLUMN) == "not_point")
        if n_not_points:
            some = (
                "1 geometry of {!r} isn't a point"
                if n_not_points == 1
                else f"{n_not_points} geometries of {{!r}} aren't points"
            ).format(column)
            raise StepEvaluationError(
                f"{step}() measures the speed between points, but {some}: give it "
                "`pb.geo.point()` of the longitude and latitude columns, or the centroids of the "
                "geometries (e.g., with `pre=`)."
            )
        # (a column with no CRS is taken to be in longitude and latitude)
        geographic = crs is None or is_geographic(crs)
        unit = 1.0 if geographic else _metres_per_unit(crs, step, column)
        missing = nw.col(column).is_null()

    results = _with_seconds(results, order_by, step)
    x, y, t = nw.col(X_COLUMN), nw.col(Y_COLUMN), nw.col(TIME_COLUMN)
    missing = missing | _safe_is_nan_or_null_expr(results, t, TIME_COLUMN)
    for name in by:
        missing = missing | nw.col(name).is_null()
    # (a point has no `UNUSABLE_COLUMN`, since a missing text literal is the text "None" with
    # pandas in older Narwhals)
    unusable = nw.col(UNUSABLE_COLUMN)
    usable = (~missing if point else ~missing & unusable.is_null()).fill_null(False)
    unusable_cases = (
        [] if point else [(unusable == code, code) for code in ("empty", "undecodable")]
    )
    # (NaN is out of range too, as is a point of a geometry with no CRS that isn't in longitude
    # and latitude)
    out_of_range: nw.Expr | None = None
    on_track = usable
    if geographic:
        in_range = (x >= -180) & (x <= 180) & (y >= -90) & (y <= 90)
        out_of_range = (usable & ~in_range).fill_null(False)
        on_track = (usable & in_range).fill_null(False)

    # The row before each one on its track, and the one before that, are the rows before it in the
    # order of the tracks, with their times (those not on a track are put before the others, so
    # the row before the first of a track isn't on it); this needs no partition, which PyArrow
    # lacks, and the rows are shifted in one go, so that rows at the same time are in the same
    # order for each
    results = results.with_columns(
        on_track.alias(ON_TRACK_COLUMN),
        nw.when(on_track).then(t).otherwise(nw.lit(0.0)).alias(TIME_ORDER_COLUMN),
        *(_fill_expr(results, name).alias(filled) for name, filled in zip(by, by_columns)),
    )
    order = [*by_columns, ON_TRACK_COLUMN, TIME_ORDER_COLUMN]
    results = results.with_columns(
        nw.col(name).shift(n).over(order_by=order).alias(_shifted(name, n))
        for n in (1, 2)
        for name in names
    )

    def same_track(n: int) -> nw.Expr:
        same = nw.col(ON_TRACK_COLUMN) & nw.col(_shifted(ON_TRACK_COLUMN, n))
        for name in by_columns:
            same = same & (nw.col(_shifted(name, n)) == nw.col(name))
        return same.fill_null(False)

    x1, y1, t1 = (_shifted(name, 1) for name in (X_COLUMN, Y_COLUMN, TIME_COLUMN))
    x2, y2, t2 = (_shifted(name, 2) for name in (X_COLUMN, Y_COLUMN, TIME_COLUMN))
    results = _with_distances(
        results, [(x1, y1, X_COLUMN, Y_COLUMN), (x2, y2, x1, y1)], geographic, unit
    )
    factor, distance_unit, unit_length = SPEED_UNITS[units]

    def failing(on_track: nw.Expr, distance: nw.Expr, elapsed: nw.Expr) -> tuple[Any, Any, Any]:
        # (whether a row is at the same time as the one before, in another place, and whether
        # it's too fast; with its speed, if it's on a track after a row at another time)
        # (not dividing by 0, which fails in PostgreSQL, even where it isn't used)
        moved = (on_track & (elapsed > 0)).fill_null(False)
        raw_speed = distance / nw.when((elapsed > 0).fill_null(False)).then(elapsed) * factor
        same_time = (on_track & (elapsed == 0) & (distance > 0)).fill_null(False)
        too_fast = (moved & (raw_speed > max_speed)).fill_null(False)
        return same_time, too_fast, nw.when(moved).then(raw_speed)

    distance_1, distance_2 = (nw.col(name) for name in DISTANCE_COLUMNS)
    on_track_1 = same_track(1)
    same_time, too_fast, speed = failing(on_track_1, distance_1, t - nw.col(t1))
    before_same_time, before_too_fast, _ = failing(
        same_track(2), distance_2, nw.col(t1) - nw.col(t2)
    )
    fails = same_time | too_fast
    in_spike = fails & (before_same_time | before_too_fast)
    results = results.with_columns(
        nw.when(on_track_1).then(nw.col(x1)).alias(PREV_X_COLUMN),
        nw.when(on_track_1).then(nw.col(y1)).alias(PREV_Y_COLUMN),
        nw.when(on_track_1).then(distance_1 / unit_length).alias(DISTANCE_COLUMN),
        nw.when(on_track_1).then(t - nw.col(t1)).alias(ELAPSED_COLUMN),
        # (no speed for a row at the same time as the one before, unless it hasn't moved)
        nw.when((on_track_1 & (distance_1 == 0)).fill_null(False))
        .then(nw.lit(0.0))
        .otherwise(speed)
        .alias(SPEED_COLUMN),
        _first_case(
            [
                (missing, MISSING_REASON),
                *unusable_cases,
                *([] if out_of_range is None else [(out_of_range, "out of range")]),
                (same_time, "same time"),
                (too_fast, "too fast"),
            ]
        ).alias(REASON_COLUMN),
        pb_is_good_=nw.when(usable)
        .then(~(fails if out_of_range is None else out_of_range | fails))
        .otherwise(nw.lit(na_pass)),
    )

    conditions = {
        "n_too_fast": too_fast,
        "n_same_time": same_time,
        "n_spikes": in_spike,
        "n_missing": missing,
        **{f"n_{code}": condition for condition, code in unusable_cases},
    }
    if out_of_range is not None:
        conditions["n_out_of_range"] = out_of_range
    counts = {"n_empty": 0, "n_undecodable": 0, "n_out_of_range": 0}
    counts.update(_counts(results, conditions))
    fastest = None
    if counts["n_too_fast"]:
        found = results.select(nw.when(too_fast).then(nw.col(SPEED_COLUMN)).max().alias("pb_max_"))
        if isinstance(found, nw.LazyFrame):
            found = found.collect()
        fastest = float(found.item(0, "pb_max_"))
    info = {
        **counts,
        "fastest": fastest,
        "max_speed": max_speed,
        "units": units,
        "distance_unit": distance_unit,
        "point": point,
    }
    results = results.drop(
        [name for name in added if name not in (*SPEED_COLUMNS, REASON_COLUMN)],
        strict=False,
    )
    return _lazy_if_needed(results, was_polars_lazy).to_native(), info


# ---------------------------------------------------------------------------------------------
# `col_vals_geo_not_isolated()`
# ---------------------------------------------------------------------------------------------

# The column of the distinct point locations of a `col_vals_geo_not_isolated()` step with the
# number of rows in the cell of each (see `_isolated_counts()`)
_CELL_N = "pb_geo_cell_n_"

# The cells around a location's own (and its own) that can hold a point within `max_distance=` of
# it, on a grid of cells of side `max_distance / √2`: those of the 5 × 5 around it but the corners,
# whose points are more than a side away in both x and y, and so farther than `max_distance`
_AROUND = tuple((dx, dy) for dx in range(-2, 3) for dy in range(-2, 3) if abs(dx) + abs(dy) < 4)


def _isolated_counts(results: Any, max_distance: float, min_rows: int) -> Any:
    """
    The number of rows within `max_distance` of each point location of `results` (in `X_COLUMN` and
    `Y_COLUMN`), its own included, in `COUNT_COLUMN`; or, for a location that has more than
    `min_rows` rows near it for sure, the number of rows in its cell, which is enough to pass.

    The distinct locations are put in cells of side `max_distance / √2`, whose locations are all
    within `max_distance` of each other: a location in a cell with more than `min_rows` rows passes
    with the cell's count, and each of the others is joined to the locations of the 21 cells around
    its own that can be near it (see `_AROUND`), and the pairs are kept by their distance.
    """
    x, y = nw.col(X_COLUMN), nw.col(Y_COLUMN)
    cell_x, cell_y = nw.col(_CELL_X), nw.col(_CELL_Y)
    side = max_distance / math.sqrt(2)
    distinct = (
        results.filter(~x.is_null())
        .group_by(X_COLUMN, Y_COLUMN)
        .agg(nw.len().alias(_NEAR_N))
        .with_columns(
            nw.col(_NEAR_N).cast(nw.Int64()),
            _cell(x, side).alias(_CELL_X),
            _cell(y, side).alias(_CELL_Y),
        )
        .with_columns(nw.col(_NEAR_N).sum().over(_CELL_X, _CELL_Y).alias(_CELL_N))
    )
    # (a cell at the edge of the grid also holds the locations beyond it, which needn't be near
    # each other)
    inside = (cell_x.abs() < _WHOLE_ABOVE) & (cell_y.abs() < _WHOLE_ABOVE)
    crowded = inside & (nw.col(_CELL_N) > min_rows)
    passing = distinct.filter(crowded).select(
        x, y, nw.col(_CELL_N).cast(nw.Int64()).alias(COUNT_COLUMN)
    )
    others = distinct.select(cell_x, cell_y, x.alias(_NEAR_X), y.alias(_NEAR_Y), nw.col(_NEAR_N))
    sparse = distinct.filter(~crowded)
    around = nw.concat(
        [
            sparse.select(x, y, (cell_x + dx).alias(_CELL_X), (cell_y + dy).alias(_CELL_Y))
            for dx, dy in _AROUND
        ]
    )
    pairs = around.join(others, on=[_CELL_X, _CELL_Y], how="inner")
    dx, dy = x - nw.col(_NEAR_X), y - nw.col(_NEAR_Y)
    # (a location is near itself whatever its coordinates, even infinite ones)
    near = ((x == nw.col(_NEAR_X)) & (y == nw.col(_NEAR_Y))) | (
        dx * dx + dy * dy <= max_distance * max_distance
    )
    # (the pairs that aren't near count as 0, rather than being filtered out, as in
    # `_near_point_counts()`)
    counted = (
        pairs.with_columns(nw.when(near).then(nw.col(_NEAR_N)).otherwise(0).alias(_NEAR_N))
        .group_by(X_COLUMN, Y_COLUMN)
        .agg(nw.col(_NEAR_N).sum().alias(COUNT_COLUMN))
        .select(x, y, nw.col(COUNT_COLUMN).cast(nw.Int64()))
    )
    return nw.concat([passing, counted])


def _isolated_locations(
    counts: Any, min_rows: int, in_lon_lat: bool
) -> tuple[int, list[dict[str, Any]]]:
    """
    The number of the locations with too few rows near them in `counts`, and the `STACKED_SHOWN`
    of them with the fewest (then by x and y): the text of each, its number of other rows near it,
    and the country of the bundled boundaries that it's in, for a point in longitude and latitude
    (with shapely).
    """
    isolated = counts.filter(nw.col(COUNT_COLUMN) <= min_rows)
    found = isolated.select(nw.len().alias("pb_n_"))
    if isinstance(found, nw.LazyFrame):
        found = found.collect()
    n_locations = int(found.item(0, "pb_n_") or 0)
    if not n_locations:
        return 0, []
    top = isolated.sort([COUNT_COLUMN, X_COLUMN, Y_COLUMN]).head(STACKED_SHOWN)
    if isinstance(top, nw.LazyFrame):
        top = top.collect()
    entries: list[tuple[str, tuple[float, float] | None, int]] = []
    for row in top.rows(named=True):
        x, y = float(row[X_COLUMN]), float(row[Y_COLUMN])
        entries.append(
            (f"({_number_text(x)}, {_number_text(y)})", (x, y), int(row[COUNT_COLUMN]) - 1)
        )
    return n_locations, _with_countries(entries, in_lon_lat)


def isolated_reason(count: nw.Expr, max_distance: float, min_rows: int) -> nw.Expr:
    """
    The reason of a row with `count` rows within `max_distance` of it, its own included (`isolated:
    0 rows within 0.5`, or `isolated: 1 row within 0.5, needs 3` with a `min_rows` over 1).
    """
    if min_rows == 1:
        return nw.lit(f"isolated: 0 rows within {within_text(max_distance)}")
    # (a count that a join left missing is a float with pandas, so it's made a whole number)
    others = count.fill_null(0).cast(nw.Int64()) - 1
    rows = nw.when(others == 1).then(nw.lit(" row within ")).otherwise(nw.lit(" rows within "))
    end = f"{within_text(max_distance)}, needs {min_rows}"
    return nw.concat_str([nw.lit("isolated: "), others.cast(nw.String()), rows, nw.lit(end)])


def interrogate_geo_not_isolated(
    tbl: Any,
    column: str | GeoPoint,
    max_distance: float,
    min_rows: int,
    format: str | None,
    na_pass: bool,
) -> tuple[Any, dict[str, Any]]:
    """
    Check that at least `min_rows` other rows have a geometry within `max_distance` of each row's
    geometry (rows at the same geometry count as each other's). Points are counted with the grid
    join of `_isolated_counts()`, in Narwhals, and a geometry column with a geometry that isn't a
    point by the pairs of `isolated_counts()` (in `_geo_pairs.py`). An empty geometry, or one that
    can't be decoded, is treated as missing, so `na_pass` decides, and it isn't near any other row.

    The reason each row fails is in the `pb_reason_` column of the results (see
    `isolated_reason()`). Returns the results table and, for the step's note, the number of failing
    rows, the number of their locations, and the locations with the fewest rows near them (see
    `_isolated_locations()`).
    """
    step = "col_vals_geo_not_isolated"
    nw_tbl = nw.from_native(tbl)
    was_polars_lazy = is_polars_lazyframe(nw_tbl.to_native())
    point = isinstance(column, GeoPoint)
    checked = column.columns if isinstance(column, GeoPoint) else [column]
    added = [X_COLUMN, Y_COLUMN, UNUSABLE_COLUMN, COUNT_COLUMN, REASON_COLUMN, _ROW_COLUMN]
    for name in added:
        _check_step_columns(nw_tbl, checked, step, name)

    if isinstance(column, GeoPoint):
        lon, lat, missing = _point_exprs(nw_tbl, column, step)
        # (adding 0.0 makes -0.0 the same location as 0.0)
        results = nw_tbl.with_columns(
            nw.when(~missing).then(lon.cast(nw.Float64()) + 0.0).alias(X_COLUMN),
            nw.when(~missing).then(lat.cast(nw.Float64()) + 0.0).alias(Y_COLUMN),
        )
        in_lon_lat = True
    else:
        crs = _column_or_database_crs(nw_tbl, column)
        missing = nw.col(column).is_null()
        results = with_geo_values(
            nw_tbl,
            column,
            step=step,
            added={X_COLUMN: "float64", Y_COLUMN: "float64", UNUSABLE_COLUMN: "string"},
            compute=_geometry_xy,
            compute_sql=_sql_geometry_xy,
            format=format,
        )
        results = results.with_columns(
            (nw.col(X_COLUMN) + 0.0).alias(X_COLUMN), (nw.col(Y_COLUMN) + 0.0).alias(Y_COLUMN)
        )
        # (a column with no CRS is taken to be in longitude and latitude if its points are in
        # range)
        in_lon_lat = crs is None or is_geographic(crs)

    # (the note says "point" when every geometry is one)
    points = point or not _count(results, nw.col(UNUSABLE_COLUMN) == "not_point")
    if not points:
        from pointblank._geo_pairs import isolated_counts

        assert isinstance(column, str)
        results, listing = isolated_counts(
            nw_tbl, column, max_distance, min_rows, format, in_lon_lat
        )
    else:
        counts = _isolated_counts(results, max_distance, min_rows)
        results = _join_in_order(results, counts, [X_COLUMN, Y_COLUMN])

        def listing() -> tuple[int, list[dict[str, Any]]]:
            return _isolated_locations(counts, min_rows, in_lon_lat)

    count = nw.col(COUNT_COLUMN)
    # (a row with no count is missing, or has a geometry that's empty or can't be decoded)
    key_missing = count.is_null()
    is_isolated = ~key_missing & (count <= min_rows)
    reason = nw.when(is_isolated).then(isolated_reason(count, max_distance, min_rows))
    if not point:
        # (a point has no `UNUSABLE_COLUMN`, since a missing text literal is the text "None" with
        # pandas in older Narwhals)
        unusable = nw.col(UNUSABLE_COLUMN)
        reason = nw.when(~unusable.is_null()).then(unusable).otherwise(reason)
    results = results.with_columns(
        nw.when(missing).then(nw.lit(MISSING_REASON)).otherwise(reason).alias(REASON_COLUMN),
        pb_is_good_=nw.when(key_missing).then(nw.lit(na_pass)).otherwise(count > min_rows),
    )
    n_isolated = _count(results, is_isolated)
    n_locations, locations = listing() if n_isolated else (0, [])
    unusable_counts = {} if point else _value_counts(results, UNUSABLE_COLUMN)
    info = {
        "n_isolated": n_isolated,
        "n_locations": n_locations,
        "locations": locations,
        "max_distance": max_distance,
        "min_rows": min_rows,
        "n_missing": _count(results, missing),
        "n_empty": unusable_counts.get("empty", 0),
        "n_undecodable": unusable_counts.get("undecodable", 0),
        "point": point,
        "points": points,
    }
    results = results.drop([X_COLUMN, Y_COLUMN, UNUSABLE_COLUMN, COUNT_COLUMN], strict=False)
    return _lazy_if_needed(results, was_polars_lazy).to_native(), info


# ---------------------------------------------------------------------------------------------
# `col_geo_crs_match()`
# ---------------------------------------------------------------------------------------------

# The OGC CRSs that are an EPSG CRS with the axes in the other order (longitude first)
_OGC_EQUIVALENTS = {"OGC:CRS84": "EPSG:4326", "OGC:CRS83": "EPSG:4269", "OGC:CRS27": "EPSG:4267"}


def _pyproj_or_none() -> Any:
    try:
        # pyrefly: ignore[missing-import]  # optional dependency
        import pyproj
    except ImportError:
        return None
    return pyproj


def _pyproj_crs(pyproj: Any, crs: Any) -> Any:
    import json

    if isinstance(crs, pyproj.CRS):
        return crs
    return pyproj.CRS.from_user_input(json.dumps(crs) if isinstance(crs, dict) else crs)


def normalize_crs(crs: Any) -> str | dict[str, Any]:
    """
    The `crs=` of a `col_geo_crs_match()` step as text or a PROJJSON dict (so that it can be
    written out): an integer is an EPSG code, and a pyproj `CRS` is its authority code or its
    PROJJSON. With pyproj installed, the CRS is also checked to be one that it knows.
    """
    if isinstance(crs, bool) or not (
        isinstance(crs, (str, int, dict)) or hasattr(crs, "to_json_dict")
    ):
        raise TypeError(
            '`crs=` must be a CRS as text (e.g., "EPSG:4326"), an EPSG code, a PROJJSON '
            f"dictionary, or a pyproj `CRS`, not {type(crs).__name__}."
        )
    if isinstance(crs, int):
        if crs <= 0:
            raise ValueError(f"`crs=` must be a positive EPSG code, not {crs}.")
        crs = f"EPSG:{crs}"
    elif isinstance(crs, str):
        crs = crs.strip()
        if not crs:
            raise ValueError("`crs=` can't be empty.")
    elif hasattr(crs, "to_json_dict"):
        authority = crs.to_authority()
        return ":".join(authority) if authority else crs.to_json_dict()

    pyproj = _pyproj_or_none()
    if pyproj is not None:
        try:
            _pyproj_crs(pyproj, crs)
        except Exception as e:
            raise ValueError(f"`crs=` isn't a CRS that pyproj knows ({e}).") from None
    return crs


def _authority_code(crs: Any, pyproj: Any) -> str | None:
    """The authority code of a CRS (e.g., `EPSG:4326`, for OGC:CRS84 too), or `None`."""
    label = crs_label(crs)
    if label is None or ":" not in label or " " in label:
        if pyproj is None:
            return None
        try:
            authority = _pyproj_crs(pyproj, crs).to_authority()
        except Exception:
            return None
        if not authority:
            return None
        label = ":".join(authority)
    label = label.upper()
    return _OGC_EQUIVALENTS.get(label, label)


def _crs_matches(actual: Any, expected: Any, exact: bool, step: str) -> bool:
    pyproj = _pyproj_or_none()
    if exact:
        if pyproj is None:
            raise StepEvaluationError(
                f"{step}() needs pyproj to compare CRSs with `exact=True`: install it with "
                "`pip install pyproj`."
            )
        return bool(_pyproj_crs(pyproj, actual).equals(_pyproj_crs(pyproj, expected)))
    actual_code, expected_code = _authority_code(actual, pyproj), _authority_code(expected, pyproj)
    if actual_code is not None and expected_code is not None:
        return actual_code == expected_code
    if pyproj is None:
        raise StepEvaluationError(
            f"{step}() needs pyproj to compare a CRS that has no authority code (such as "
            "EPSG:4326): install it with `pip install pyproj`."
        )
    return bool(
        _pyproj_crs(pyproj, actual).equals(_pyproj_crs(pyproj, expected), ignore_axis_order=True)
    )


def _database_crs(native: Any, column: str, backend: str) -> tuple[list[Any], str]:
    """
    The distinct CRSs of the geometries of an Ibis column, from the database (PostGIS's
    `ST_SRID()`, or DuckDB's `ST_CRS()`), with the function's name. A database that can't say
    gives none.
    """
    import ibis.expr.datatypes as dt

    if backend == "postgres":
        name, output = "ST_SRID", dt.int32
    else:
        name, output = "ST_CRS", dt.string
    function = _st(name, (dt.geometry,), output)
    try:
        found = (
            native.select(pb_crs_=function(_sql_geometry(native[column], backend)))
            .filter(lambda t: t.pb_crs_.notnull())
            .distinct()
            .limit(5)
            .to_pyarrow()
            .column("pb_crs_")
            .to_pylist()
        )
    except Exception:
        return [], name
    if backend == "postgres":
        # (an SRID of 0 is no SRID)
        return sorted(f"EPSG:{srid}" for srid in found if srid), name
    return sorted(found), name


def _column_or_database_crs(nw_tbl: Any, column: str) -> Any:
    """
    The CRS of a geometry column (see `column_crs()`), or, for an Ibis column whose type has none
    (such as PostGIS's plain `geometry` type), the CRS that all of its geometries have in the
    database. `None` if they have none, or don't all have the same one.
    """
    from pointblank._geo import _native_kind

    crs = column_crs(nw_tbl, column)
    if crs is not None or _native_kind(nw_tbl, column) != SQL:
        return crs
    import ibis

    native = nw_tbl.to_native()
    backend = ibis.get_backend(native).name
    if backend not in SQL_BACKENDS:
        return None
    found, _ = _database_crs(native, column, backend)
    return found[0] if len(found) == 1 else None


def interrogate_geo_crs(tbl: Any, column: str, crs: Any, exact: bool) -> dict[str, Any]:
    """
    Check that the CRS of a geometry column is `crs`: with `exact=False`, a CRS with the same
    authority code matches (and EPSG:4326 matches OGC:CRS84), and with `exact=True`, pyproj's
    `CRS.equals()` decides. A column with no CRS fails.

    Returns the details for the step's note and report: `passed`, the column's CRS (`actual`, a
    label), and why it has none (`missing`), or the CRSs of its geometries if they differ
    (`mixed`).
    """
    from pointblank._geo import _native_kind

    step = "col_geo_crs_match"
    nw_tbl = nw.from_native(tbl)
    if column not in nw_tbl.collect_schema().names():
        raise StepEvaluationError(f"The column {column!r} of the {step}() step isn't in the table.")
    kind = _native_kind(nw_tbl, column)
    if kind is None:
        dtype = nw_tbl.collect_schema()[column]
        raise StepEvaluationError(
            f"The column {column!r} of the {step}() step isn't a geometry column (it's {dtype})."
        )

    info: dict[str, Any] = {
        "passed": False,
        "actual": None,
        "expected": crs_label(crs),
        "exact": exact,
        "missing": None,
        "mixed": None,
        "source": None,
    }
    actual = column_crs(nw_tbl, column)
    missing = kind
    if actual is None and kind == SQL:
        import ibis

        native = nw_tbl.to_native()
        missing = ibis.get_backend(native).name
        if missing in SQL_BACKENDS:
            found, function = _database_crs(native, column, missing)
            if len(found) > 1:
                info["mixed"] = found
                return info
            if found:
                actual, info["source"] = found[0], function
    if actual is None:
        info["missing"] = missing
        return info

    info["actual"] = crs_label(actual)
    info["passed"] = _crs_matches(actual, crs, exact, step)
    if exact and not info["passed"]:
        # (whether it would match without `exact=True`, which the note says)
        try:
            info["loose"] = _crs_matches(actual, crs, False, step)
        except StepEvaluationError:  # pragma: no cover
            info["loose"] = False
    return info


# ---------------------------------------------------------------------------------------------
# `pb.geo.area()`, `length()`, `n_points()`, `x()`, `y()`, `inscribed_radius()`, and
# `clearance()`
# ---------------------------------------------------------------------------------------------

# The type of the values of each measure
MEASURE_TYPES = {
    "area": "float64",
    "length": "float64",
    "n_points": "int64",
    "x": "float64",
    "y": "float64",
    "inscribed_radius": "float64",
    "clearance": "float64",
}

# The measures in the units of the CRS, which are in degrees in a geographic CRS (`x()` and `y()`
# are too, but as coordinates they're meant to be)
MEASURES_WITH_UNITS = ("area", "length", "inscribed_radius", "clearance")

# The column with why a geometry has no measure (`empty`, `undecodable`, `not_point` for `x()`
# and `y()`, `not_polygon` for `inscribed_radius()`, `no_clearance` for a single point, or
# `out_of_range` for a geodesic one); it's taken off once it's counted
_MEASURE_FLAG = "pb_geo_flag_"


def _check_geodesic_crs(crs: Any, step: str, column: str) -> None:
    """A geodesic measure is of longitudes and latitudes, so the CRS must be geographic (or none)."""
    if crs is None or is_geographic(crs):
        return
    unsure = (
        " (pyproj, which knows more CRSs, isn't installed)" if _pyproj_or_none() is None else ""
    )
    raise StepEvaluationError(
        f"{step}(geodesic=True) measures geometries in longitude and latitude, but the CRS of "
        f"{column!r} ({crs_label(crs)}) isn't geographic{unsure}: leave out `geodesic=True` for "
        "the measure in the units of the CRS."
    )


def _geod(crs: Any, step: str) -> Any:
    """The pyproj `Geod` of the ellipsoid of a geographic CRS (WGS 84 for no CRS)."""
    pyproj = _pyproj_or_none()
    if pyproj is None:
        raise StepEvaluationError(
            f"{step}(geodesic=True) needs pyproj to measure geometries: install it with "
            f"{GEO_INSTALL_HINT}."
        )
    geod = None
    if crs is not None:
        try:
            geod = _pyproj_crs(pyproj, crs).get_geod()
        except Exception:
            geod = None
    return geod if geod is not None else pyproj.Geod(ellps="WGS84")


def _geodesic_measures(geoms: Any, measure: str, geod: Any) -> Any:
    """
    The geodesic area (in square metres) or length (in metres) of each geometry, whose edges are
    geodesics on the ellipsoid of `geod`. The area of a polygon is that of its exterior less those
    of its holes, and its length is that of all its rings (as shapely has it).
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    parts, owner = _flat_parts(geoms)
    types = shapely.get_type_id(parts)
    polygons = types == 3
    rings, polygon = shapely.get_rings(parts[polygons], return_index=True)
    ring_owner = owner[polygons][polygon]
    totals = np.zeros(len(geoms))

    if measure == "area":
        # (the first ring of each polygon is its exterior)
        exterior = np.concatenate([[True], polygon[1:] != polygon[:-1]])[: len(rings)]
        for ring, k, outer in zip(rings, ring_owner, exterior):
            x, y = shapely.get_coordinates(ring).T
            area = abs(geod.polygon_area_perimeter(x, y)[0])
            totals[k] += area if outer else -area
        return totals

    linear = (types == 1) | (types == 2)
    lines = np.concatenate([parts[linear], rings])
    line_owner = np.concatenate([owner[linear], ring_owner])
    coords, line = shapely.get_coordinates(lines, return_index=True)
    if len(coords) < 2:
        return totals
    # (the distances between consecutive points, of which those within a line are its segments)
    distances = np.asarray(geod.line_lengths(coords[:, 0], coords[:, 1]))
    same = line[1:] == line[:-1]
    np.add.at(totals, line_owner[line[:-1][same]], distances[same])
    return totals


def _measures(geometries: Geometries, measure: str, geod: Any = None) -> tuple[Any, Any]:
    """
    The measure of each geometry, and why it has none (`None` if missing), with shapely; with a
    pyproj `Geod`, the geodesic area or length.
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    def inscribed_radius(geoms: Any) -> Any:
        # (the circle is given as a line from its centre to the nearest point of the boundary)
        return shapely.length(shapely.maximum_inscribed_circle(geoms))

    functions = {
        "area": shapely.area,
        "length": shapely.length,
        "n_points": shapely.get_num_coordinates,
        "x": shapely.get_x,
        "y": shapely.get_y,
        "inscribed_radius": inscribed_radius,
        "clearance": shapely.minimum_clearance,
    }
    values = geometries.values
    measured = np.full(len(values), None, dtype=object)
    flags = np.full(len(values), None, dtype=object)
    present = np.array([value is not None for value in values], dtype=bool)
    geoms = values[present]
    if len(geoms):
        found = np.full(len(geoms), None, dtype=object)
        flag = np.full(len(geoms), None, dtype=object)
        empty = shapely.is_empty(geoms)
        usable = ~empty
        if measure in ("x", "y"):
            point = shapely.get_type_id(geoms) == 0
            flag[usable & ~point] = "not_point"
            usable &= point
        elif measure == "inscribed_radius":
            polygonal = np.isin(shapely.get_type_id(geoms), (3, 6))
            flag[usable & ~polygonal] = "not_polygon"
            usable &= polygonal
        if geod is not None:
            # (NaN coordinates are out of range too)
            xmin, ymin, xmax, ymax = shapely.bounds(geoms).T
            in_range = (xmin >= -180) & (xmax <= 180) & (ymin >= -90) & (ymax <= 90)
            flag[usable & ~in_range] = "out_of_range"
            usable &= in_range
        flag[empty] = "empty"
        if usable.any():
            if geod is not None:
                found[usable] = _geodesic_measures(geoms[usable], measure, geod).tolist()
            else:
                found[usable] = functions[measure](geoms[usable]).tolist()
        if measure == "clearance":
            # (a geometry of a single point has no clearance, which shapely gives as infinite)
            single = np.array([value == np.inf for value in found], dtype=bool)
            found[single] = None
            flag[single] = "no_clearance"
        if measure == "area":
            # (an invalid polygon, such as a bow tie, has an area, but it may be wrong; it's
            # flagged for the note, and keeps its area)
            flag[usable & ~shapely.is_valid(geoms)] = "invalid"
        measured[present] = found
        flags[present] = flag
    flags[geometries.undecodable] = "undecodable"
    return measured, flags


def _sql_geodesic(expr: Any, backend: str, measure: str) -> Any:
    """
    The geodesic area or length of a geometry, in the database: DuckDB's `_Spheroid` functions
    (on WGS 84) take latitude first, and PostGIS measures a `geography` on its ellipsoid. The
    length is that of the lines and the perimeter of the polygons, as for the planar length.
    """
    import ibis
    import ibis.expr.datatypes as dt

    if backend == "bigquery":
        # (BigQuery measures a geography on a sphere)
        if measure == "area":
            return expr.area()
        return expr.length() + expr.perimeter()
    if backend == "postgres":
        # (the length and the perimeter of a geography are each of all the parts of a
        # collection, so they're given its lines and its polygons apart)
        geometry = _sql_geometry(expr, backend)
        extract = _st("ST_CollectionExtract", (dt.geometry, dt.int32), dt.geometry)
        geography = _st("geography", (dt.geometry,), dt.geography)
        lines, polygons = (
            geography(extract(geometry, ibis.literal(kind, type="int32"))) for kind in (2, 3)
        )
        if measure == "area":
            return _st("ST_Area", (dt.geography,), dt.float64)(polygons)
        return _st("ST_Length", (dt.geography,), dt.float64)(lines) + _st(
            "ST_Perimeter", (dt.geography,), dt.float64
        )(polygons)

    # (DuckDB 1.2 gives 0 for a multi-part geometry, so the parts, from `ST_Dump`, are measured
    # one by one)
    part_type = dt.Struct.from_tuples(
        [("geom", dt.geometry), ("path", dt.Array(value_type=dt.int32))]
    )
    parts = _st("ST_Dump", (dt.geometry,), dt.Array(value_type=part_type))(expr)

    def part_measure(part: Any) -> Any:
        flipped = _st("ST_FlipCoordinates", (dt.geometry,), dt.geometry)(part.geom)
        if measure == "area":
            return _st("ST_Area_Spheroid", (dt.geometry,), dt.float64)(flipped)
        return _st("ST_Length_Spheroid", (dt.geometry,), dt.float64)(flipped) + _st(
            "ST_Perimeter_Spheroid", (dt.geometry,), dt.float64
        )(flipped)

    return parts.map(part_measure).sums()


def _sql_inscribed_radius(geometry: Any, backend: str) -> Any:
    """
    The radius of the largest circle inside a polygon, from `ST_MaximumInscribedCircle()`, which
    gives the circle's centre, the nearest point of the boundary, and the radius.
    """
    import ibis.expr.datatypes as dt

    circle_type = dt.Struct.from_tuples(
        [("center", dt.geometry), ("nearest", dt.geometry), ("radius", dt.float64)]
    )
    circle = _st("ST_MaximumInscribedCircle", (dt.geometry,), circle_type)(geometry)
    if backend == "postgres":
        # (Ibis takes a field of a PostgreSQL record by its position, as `f3`, but PostGIS's has
        # names, so the field is taken from the record as JSON)
        record = _st("to_jsonb", (circle_type,), dt.JSON(binary=True))(circle)
        return record["radius"].cast("float64")
    return circle.radius


def _sql_measures(expr: Any, backend: str, measure: str, geodesic: bool = False) -> tuple[Any, Any]:
    import ibis
    import ibis.expr.datatypes as dt

    geometry = _sql_geometry(expr, backend)
    is_empty = sql_function(backend, "is_empty", "boolean")(geometry)
    output = MEASURE_TYPES[measure]
    none = ibis.literal(None, type=output)
    cases = [(is_empty, ibis.literal("empty"))]
    if geodesic:
        xmin, xmax, ymin, ymax = (
            sql_function(backend, name, "float64")(geometry)
            for name in ("x_min", "x_max", "y_min", "y_max")
        )
        # (NaN is greater than any number in DuckDB and PostgreSQL, so it's out of range too)
        out_of_range = ~((xmin >= -180) & (xmax <= 180) & (ymin >= -90) & (ymax <= 90))
        cases.append((out_of_range, ibis.literal("out_of_range")))
        value = ibis.ifelse(is_empty | out_of_range, none, _sql_geodesic(expr, backend, measure))
    elif measure in ("x", "y"):
        is_point = _sql_type_name(geometry, backend) == "point"
        cases.append((~is_point, ibis.literal("not_point")))
        # (`ST_X()` fails on a geometry that isn't a point, so it's only given points)
        value = ibis.ifelse(
            ~is_empty & is_point, geometry.x() if measure == "x" else geometry.y(), none
        )
    elif measure == "inscribed_radius":
        is_polygonal = _sql_type_name(geometry, backend).isin(["polygon", "multipolygon"])
        cases.append((~is_polygonal, ibis.literal("not_polygon")))
        # (`ST_MaximumInscribedCircle()` fails on an empty geometry or one that isn't a polygon)
        value = ibis.ifelse(
            ~is_empty & is_polygonal, _sql_inscribed_radius(geometry, backend), none
        )
    elif measure == "clearance":
        # (only PostGIS has `ST_MinimumClearance()`: a DuckDB table takes the lookup path; a
        # geometry of a single point has no clearance, which PostGIS gives as infinite)
        found = _st("ST_MinimumClearance", (dt.geometry,), dt.float64)(geometry)
        cases.append((found.isinf(), ibis.literal("no_clearance")))
        value = ibis.ifelse(is_empty | found.isinf(), none, found)
    elif measure == "length":
        # (`ST_Length()` of a polygon is 0, and its perimeter is shapely's length)
        perimeter = _st("ST_Perimeter", (dt.geometry,), dt.float64)(geometry)
        value = ibis.ifelse(is_empty, none, geometry.length() + perimeter)
    else:
        value = ibis.ifelse(
            is_empty, none, geometry.area() if measure == "area" else geometry.n_points()
        )
    if measure == "area" and backend != "bigquery":
        # (a BigQuery `GEOGRAPHY` is always valid, and BigQuery has no `ST_ISVALID()`)
        is_valid = _st("ST_IsValid", (dt.geometry,), dt.boolean)(geometry)
        cases.append((~is_valid, ibis.literal("invalid")))
    flag = ibis.cases(*cases, else_=ibis.literal(None, type="string"))
    return value.cast(output), flag


def with_geo_measure(tbl: Any, measure: Any, name: str) -> tuple[Any, dict[str, Any]]:
    """
    Add the measure of a `pb.geo.area()` (or `length()`, ...) column to a table, as `name`.

    Returns the table (as Narwhals) and, for the step's note, the numbers of geometries with no
    measure by why (`empty`, `undecodable`, `not_point`, `not_polygon`, `no_clearance`,
    `out_of_range`), the number of invalid geometries (for an area, which may be wrong for them),
    whether the column's CRS is geographic (for a planar measure in the units of the CRS), and
    whether a geodesic measure was made.
    """
    kind = measure._measure
    step = f"pb.{measure._name}"
    nw_tbl = nw.from_native(tbl)
    crs = column_crs(nw_tbl, measure.column)
    geodesic = measure.geodesic
    if geodesic:
        _check_geodesic_crs(crs, step, measure.column)

    def compute(geometries: Geometries) -> dict[str, Any]:
        values, flags = _measures(geometries, kind, _geod(crs, step) if geodesic else None)
        return {name: values, _MEASURE_FLAG: flags}

    def compute_sql(expr: Any, backend: str) -> dict[str, Any]:
        value, flag = _sql_measures(expr, backend, kind, geodesic=geodesic)
        return {name: value, _MEASURE_FLAG: flag}

    def sql_lookup(native: Any, backend: str) -> bool:
        # (DuckDB has no `ST_MinimumClearance()`, and DuckDB 1.2 no `ST_MaximumInscribedCircle()`,
        # so their geometries are measured with shapely. BigQuery has neither, and measures only
        # on the sphere, so its planar areas and lengths, in degrees, are shapely's too)
        if backend == "bigquery":
            return kind in ("inscribed_radius", "clearance") or (
                kind in ("area", "length") and not geodesic
            )
        if backend != "duckdb":
            return False
        return kind == "clearance" or (
            kind == "inscribed_radius"
            and not _duckdb_has_function(native, "ST_MaximumInscribedCircle")
        )

    results = with_geo_values(
        nw_tbl,
        measure.column,
        step=step,
        added={name: MEASURE_TYPES[kind], _MEASURE_FLAG: "string"},
        compute=compute,
        compute_sql=compute_sql,
        format=measure.format,
        sql_lookup=sql_lookup,
    )
    counts = _value_counts(results, _MEASURE_FLAG)
    info = {
        "measure": kind,
        "column": measure.column,
        "flags": {flag: n for flag, n in counts.items() if flag is not None and flag != "invalid"},
        "n_invalid": counts.get("invalid", 0),
        "geographic": kind in MEASURES_WITH_UNITS and not geodesic and is_geographic(crs),
        "geodesic": geodesic,
        "has_crs": crs is not None,
        "crs": crs_label(crs),
        "bigquery": is_bigquery_geography(nw_tbl, measure.column),
    }
    return results.drop(_MEASURE_FLAG), info
