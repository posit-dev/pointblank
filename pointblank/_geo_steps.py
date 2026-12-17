"""
The checks of `col_vals_geo_valid()`, `col_vals_geo_type()`, `col_vals_geo_in_region()`, and
`col_geo_crs_match()`, and the measures of `pb.geo.area()` and the other `pb.geo` measures.

The column of a step is a geometry column (see `pointblank._geo`) or a `pb.geo.point()` of two
numeric columns. The checks of points that need no geometry (the range, the (0, 0) check, and a
bounding box) are Narwhals comparisons, on every backend. A polygon region is checked with a
prepared shapely geometry in memory, and in the database by joining each geometry to its cell of
the region's grid (see `pointblank._geo_region.grid_cells()`).
"""

from __future__ import annotations

from typing import Any

import narwhals as nw
from narwhals.dependencies import is_polars_lazyframe

from pointblank._geo import (
    GEO_INSTALL_HINT,
    SQL,
    SQL_BACKENDS,
    Geometries,
    _is_missing,
    column_crs,
    crs_label,
    geometry_kind,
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
# is (see `REGION_STATUSES`); it's taken off once the step's counts are made
STATUS_COLUMN = "pb_geo_status_"

# Where a geometry is, for `col_vals_geo_in_region()` (a missing value has none)
# (`out_swapped` and `out_sign` are failing points that would be inside the region with x and y
# swapped, or with the sign of x, y, or both changed)
REGION_STATUSES = ("in", "out", "out_swapped", "out_sign", "empty", "undecodable")

# The reasons that a geometry fails `col_vals_geo_valid()`, by code, in the order they're checked
# (an invalid geometry's reason is `invalid: ` and the reason shapely or the database gives, e.g.,
# `invalid: Self-intersection[0.5 0.5]`, where the database has one)
VALID_REASONS = {
    "undecodable": "can't be decoded",
    "invalid": "invalid",
    "empty": "empty",
    "out_of_range": "out of range",
    "null_island": "at (0, 0)",
}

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


def _first_of(cases: list[tuple[nw.Expr, str]], missing: nw.Expr) -> nw.Expr:
    """The code of the first case that holds (null if none does, or if the value is missing)."""
    # (a `when()` without `otherwise()` gives the nulls: a null literal is the text "None" with
    # pandas in older Narwhals)
    condition, code = cases[-1]
    expr = nw.when(condition).then(nw.lit(code))
    for condition, code in reversed(cases[:-1]):
        expr = nw.when(condition).then(nw.lit(code)).otherwise(expr)
    return nw.when(~missing).then(expr)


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
    counted = nw_tbl.group_by(column, drop_null_keys=False).agg(nw.len().alias("pb_n_"))
    if isinstance(counted, nw.LazyFrame):
        counted = counted.collect()
    counts: dict[Any, int] = {}
    for row in counted.rows(named=True):
        # (pandas gives NaN for a missing string)
        value = row[column] if isinstance(row[column], str) else None
        counts[value] = counts.get(value, 0) + int(row["pb_n_"])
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


def _valid_reasons(geometries: Geometries, config: dict[str, Any], geographic: bool) -> Any:
    """The reason that each geometry is invalid (or `None`), with shapely."""
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    values = geometries.values
    reasons = np.full(len(values), None, dtype=object)
    present = np.array([value is not None for value in values], dtype=bool)
    geoms = values[present]
    found = np.full(len(geoms), None, dtype=object)
    if len(geoms):
        empty = shapely.is_empty(geoms)
        bounds = shapely.bounds(geoms)
        with np.errstate(invalid="ignore"):
            at_origin = ~empty & np.all(bounds == 0, axis=1)
            out_of_range = ~empty & (
                (bounds[:, 0] < -180)
                | (bounds[:, 2] > 180)
                | (bounds[:, 1] < -90)
                | (bounds[:, 3] > 90)
            )
        # (in reverse order of the checks, so that the first that fails is kept)
        if not config["allow_null_island"]:
            found[at_origin] = "null_island"
        if geographic:
            found[out_of_range] = "out_of_range"
        if not config["allow_empty"]:
            found[empty] = "empty"
        invalid = ~shapely.is_valid(geoms)
        found[invalid] = [
            f"invalid: {reason}" for reason in shapely.is_valid_reason(geoms[invalid])
        ]
    reasons[present] = found
    reasons[geometries.undecodable] = "undecodable"
    return reasons


def _sql_valid_reason(expr: Any, backend: str, config: dict[str, Any], geographic: bool) -> Any:
    import ibis
    import ibis.expr.datatypes as dt

    expr = _sql_geometry(expr, backend)
    is_valid = _st("ST_IsValid", (dt.geometry,), dt.boolean)(expr)
    if backend == "postgres":
        reason = _st("ST_IsValidReason", (dt.geometry,), dt.string)(expr)
        invalid = ibis.literal("invalid: ") + reason
    else:
        # (DuckDB has no `ST_IsValidReason()`)
        invalid = ibis.literal("invalid")
    is_empty = sql_function(backend, "is_empty", "boolean")(expr)
    xmin, xmax, ymin, ymax = (
        sql_function(backend, name, "float64")(expr)
        for name in ("x_min", "x_max", "y_min", "y_max")
    )
    cases = [(~is_valid, invalid)]
    if not config["allow_empty"]:
        cases.append((is_empty, ibis.literal("empty")))
    if geographic:
        cases.append(
            (
                (xmin < -180) | (xmax > 180) | (ymin < -90) | (ymax > 90),
                ibis.literal("out_of_range"),
            )
        )
    if not config["allow_null_island"]:
        cases.append(
            (
                ~is_empty & (xmin == 0) & (xmax == 0) & (ymin == 0) & (ymax == 0),
                ibis.literal("null_island"),
            )
        )
    return ibis.cases(*cases, else_=ibis.literal(None, type="string"))


def interrogate_geo_valid(
    tbl: Any, column: str | GeoPoint, config: dict[str, Any], na_pass: bool
) -> tuple[Any, dict[str, Any]]:
    """
    Check that each geometry (or point) of a column is valid: that it decodes, is valid (as
    `shapely.is_valid()` and `ST_IsValid()` say), isn't empty (unless `allow_empty`), isn't at
    (0, 0) (unless `allow_null_island`), and, for a point or in a geographic CRS, has its
    coordinates in [-180, 180] x [-90, 90].

    The reason each geometry fails is in the `pb_reason_` column of the results (see
    `VALID_REASONS`). Returns the results table and the counts of each reason for the step's note.
    """
    step = "col_vals_geo_valid"
    nw_tbl = nw.from_native(tbl)
    was_polars_lazy = is_polars_lazyframe(nw_tbl.to_native())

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
        geographic = is_geographic(column_crs(nw_tbl, column))
        results = with_geo_values(
            nw_tbl,
            column,
            step=step,
            added={REASON_COLUMN: "string"},
            compute=lambda geometries: {
                REASON_COLUMN: _valid_reasons(geometries, config, geographic)
            },
            compute_sql=lambda expr, backend: {
                REASON_COLUMN: _sql_valid_reason(expr, backend, config, geographic)
            },
            format=config.get("format"),
        )
        missing = nw.col(column).is_null()

    results = results.with_columns(
        pb_is_good_=nw.when(missing)
        .then(nw.lit(na_pass))
        .otherwise(nw.col(REASON_COLUMN).is_null())
    )
    counts = _value_counts(results, REASON_COLUMN)
    info = {
        "reasons": {reason: n for reason, n in counts.items() if reason is not None},
        "n_missing": _count(results, missing),
        "point": isinstance(column, GeoPoint),
        "geographic": geographic,
    }
    return _lazy_if_needed(results, was_polars_lazy).to_native(), info


def reason_code(reason: str) -> str:
    """The code of a reason in `pb_reason_` (e.g., `invalid` for `invalid: Self-intersection`)."""
    return reason.split(":")[0]


def invalid_kind(reason: str) -> str | None:
    """The kind of an invalid geometry's reason (e.g., `Self-intersection`), if it has one."""
    if ":" not in reason:
        return None
    return reason.split(":", 1)[1].split("[")[0].strip() or None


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


def _outside_status(xs: Any, ys: Any, region: Any, boundary: bool) -> Any:
    """
    Why each point outside a region fails: `out_swapped` if it'd be inside with x and y swapped,
    `out_sign` if it'd be inside with the sign of x, y, or both changed, or else `out`.
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    predicate = _predicate(boundary)
    status = np.full(len(xs), "out", dtype=object)
    status[predicate(region, shapely.points(ys, xs))] = "out_swapped"
    unexplained = np.flatnonzero(status == "out")
    if len(unexplained):
        signed = np.zeros(len(unexplained), dtype=bool)
        for x, y in _sign_changes(xs[unexplained], ys[unexplained]):
            signed |= predicate(region, shapely.points(x, y))
        status[unexplained[signed]] = "out_sign"
    return status


def _point_status(xs: Any, ys: Any, missing: Any, region: Any, boundary: bool) -> Any:
    """Where each point is (see `REGION_STATUSES`), with shapely (`None` if missing)."""
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    # (a missing coordinate can be `None`, NaN, or `pd.NA`, as pandas nullable columns have)
    xs = np.asarray([np.nan if _is_missing(v) else v for v in xs], dtype=float)
    ys = np.asarray([np.nan if _is_missing(v) else v for v in ys], dtype=float)
    missing = np.asarray(missing, dtype=bool)
    predicate = _predicate(boundary)
    status = np.full(len(xs), None, dtype=object)
    present = ~missing
    inside = predicate(region, shapely.points(xs[present], ys[present]))
    found = np.where(inside, "in", "out").astype(object)
    outside = ~inside
    found[outside] = _outside_status(xs[present][outside], ys[present][outside], region, boundary)
    status[present] = found
    return status


def _geometry_status(geometries: Geometries, region: Any, boundary: bool) -> Any:
    """Where each geometry is (see `REGION_STATUSES`), with shapely (`None` if missing)."""
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    values = geometries.values
    predicate = _predicate(boundary)
    status = np.full(len(values), None, dtype=object)
    present = np.array([value is not None for value in values], dtype=bool)
    geoms = values[present]
    found = np.full(len(geoms), "empty", dtype=object)
    if len(geoms):
        empty = shapely.is_empty(geoms)
        tested = geoms[~empty]
        inside = predicate(region, tested)
        where = np.where(inside, "in", "out").astype(object)
        # The failing points that would pass with x and y swapped, or a sign changed
        candidates = ~inside & (shapely.get_type_id(tested) == 0)
        if candidates.any():
            coords = shapely.get_coordinates(tested[candidates])
            where[candidates] = _outside_status(coords[:, 0], coords[:, 1], region, boundary)
        found[~empty] = where
    status[present] = found
    status[geometries.undecodable] = "undecodable"
    return status


def _st(name: str, inputs: tuple, output: Any) -> Any:
    """An `ST_` function of the database as an Ibis builtin function."""
    import ibis

    # (Ibis reads the number of arguments from the function's parameters)
    functions = {1: lambda a: None, 2: lambda a, b: None}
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


def _sql_in_region(
    native: Any, column: str | GeoPoint, region: Any, boundary: bool, backend: str
) -> Any:
    """
    Where each geometry (or point) of an Ibis table is, in the database: each is joined to its
    cell of the region's grid on integer keys, and checked against the cell's piece of the region
    (a geometry that spans cells, or any geometry of a small region, against the whole region).
    The points are also joined to the cells of their swapped coordinates and of their coordinates
    with changed signs, for the ones that fail.
    """
    import ibis
    import ibis.expr.datatypes as dt

    from pointblank._geo_region import WHOLE_REGION_KEY

    grid = region.grid()
    step = grid["step"]
    geometry_of = _st("ST_GeomFromWKB", (dt.binary,), dt.geometry)

    def cells(prefix: str) -> Any:
        table = ibis.memtable(grid["cells"])
        return table.select(
            **{
                f"{prefix}x_": table.pb_cx_,
                f"{prefix}y_": table.pb_cy_,
                f"{prefix}full_": table.pb_full_,
                f"{prefix}piece_": geometry_of(table.pb_piece_),
                f"{prefix}edge_": geometry_of(table.pb_edge_),
            }
        )

    point = _st("ST_Point", (dt.float64, dt.float64), dt.geometry)
    covered_by = _st("ST_CoveredBy", (dt.geometry, dt.geometry), dt.boolean)
    whole = ibis.literal(WHOLE_REGION_KEY, type="int64")

    def keys(x0: Any, y0: Any, x1: Any, y1: Any) -> tuple[Any, Any]:
        if step is None:
            return whole, whole
        # (a coordinate that's NaN or huge can't be a key, and is checked against the whole
        # region; NaN is greater than any number in DuckDB and PostgreSQL)
        finite = (x0 >= -1e15) & (x1 <= 1e15) & (y0 >= -1e15) & (y1 <= 1e15)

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

    if isinstance(column, GeoPoint):
        x, y = native[column.lon].cast("float64"), native[column.lat].cast("float64")
        # (a NaN coordinate is missing, as it is in the other checks)
        missing = x.isnull() | x.isnan() | y.isnull() | y.isnan()
        empty = ibis.literal(False)
        # The point, then with x and y swapped, then with the signs changed
        variants = [(point(x, y), keys(x, y, x, y)), (point(y, x), keys(y, x, y, x))]
        for x_signed, y_signed in _sign_changes(x, y):
            variants.append(
                (point(x_signed, y_signed), keys(x_signed, y_signed, x_signed, y_signed))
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
        n_points = _st("ST_NPoints", (dt.geometry,), dt.int64)(geometry)
        is_point = ~empty & (n_points == 1)
        no_key = ibis.literal(None, type="int64")

        def point_keys(kx: Any, ky: Any) -> tuple[Any, Any]:
            # (only a point is checked with its coordinates swapped or its signs changed)
            return ibis.ifelse(is_point, kx, no_key), ibis.ifelse(is_point, ky, no_key)

        flipped = _st("ST_FlipCoordinates", (dt.geometry,), dt.geometry)(geometry)
        variants = [
            (geometry, keys(xmin, ymin, xmax, ymax)),
            (flipped, point_keys(*keys(ymin, xmin, ymax, xmax))),
        ]
        # (a point's minimum x and y are its coordinates)
        for x, y in _sign_changes(xmin, ymin):
            variants.append((point(x, y), point_keys(*keys(x, y, x, y))))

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
        cells_i = cells(f"pb_c{i}_")
        joined = joined.left_join(
            cells_i,
            [
                joined[f"pb_geo_x{i}_"] == cells_i[f"pb_c{i}_x_"],
                joined[f"pb_geo_y{i}_"] == cells_i[f"pb_c{i}_y_"],
            ],
        )

    def inside(i: int) -> Any:
        geom, prefix = joined[f"pb_geo_g{i}_"], f"pb_c{i}_"
        covered = covered_by(geom, joined[f"{prefix}piece_"])
        if not boundary:
            covered = covered & ~covered_by(geom, joined[f"{prefix}edge_"])
        return joined[f"{prefix}full_"].fill_null(False) | covered.fill_null(False)

    status = ibis.cases(
        (joined.pb_geo_missing_, ibis.literal(None, type="string")),
        (joined.pb_geo_empty_.fill_null(False), ibis.literal("empty")),
        (inside(0), ibis.literal("in")),
        (inside(1), ibis.literal("out_swapped")),
        (inside(2) | inside(3) | inside(4), ibis.literal("out_sign")),
        else_=ibis.literal("out"),
    )
    return joined.select(*[joined[c] for c in native.columns], **{STATUS_COLUMN: status})


def _points_in_polygon(nw_tbl: Any, point: GeoPoint, region: Any, boundary: bool, step: str) -> Any:
    """The table with where each point is (`STATUS_COLUMN`), for a polygon region."""
    native = nw_tbl.to_native()
    _, _, missing = _point_exprs(nw_tbl, point, step)

    if nw_tbl.implementation == nw.Implementation.IBIS and _duckdb_spatial(native):
        return nw.from_native(_sql_in_region(native, point, region, boundary, "duckdb"))

    geometry = region.geometry(step)

    if isinstance(nw_tbl, nw.LazyFrame) and not is_polars_lazyframe(native):
        _check_lazy_backend(nw_tbl, step)
        distinct = _distinct_with_counts(nw_tbl, point.columns)
        rows = [row for row, _ in distinct]
        status = _point_status(
            [row[point.lon] for row in rows],
            [row[point.lat] for row in rows],
            [False] * len(rows),
            geometry,
            boundary,
        )
        lookup = _value_lookup(
            nw_tbl, point.columns, rows, {STATUS_COLUMN: (list(status), "string")}, step=step
        )
        joined = nw_tbl.join(lookup, on=point.columns, how="left")
        # (a value that the join can't match, like NaN, is outside)
        return joined.with_columns(
            nw.when(nw.col(STATUS_COLUMN).is_null() & ~missing)
            .then(nw.lit("out"))
            .otherwise(nw.col(STATUS_COLUMN))
            .alias(STATUS_COLUMN)
        )

    frame = nw_tbl.select(nw.col(point.lon), nw.col(point.lat), missing.alias("pb_geo_missing_"))
    if isinstance(frame, nw.LazyFrame):
        frame = frame.collect()
    status = _point_status(
        frame[point.lon].to_list(),
        frame[point.lat].to_list(),
        frame["pb_geo_missing_"].to_list(),
        geometry,
        boundary,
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

    Returns the results table and, for the step's note, the counts of where the geometries are
    (see `REGION_STATUSES`).
    """
    step = "col_vals_geo_in_region"
    boundary = bool(config.get("boundary", True))
    nw_tbl = nw.from_native(tbl)
    was_polars_lazy = is_polars_lazyframe(nw_tbl.to_native())
    geographic = True

    if isinstance(column, GeoPoint):
        _check_step_columns(nw_tbl, column.columns, step, STATUS_COLUMN)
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
        _check_step_columns(nw_tbl, [column], step, STATUS_COLUMN)
        crs = column_crs(nw_tbl, column)
        geographic = is_geographic(crs)
        kind = geometry_kind(nw_tbl, column, step=step, format=config.get("format"))
        _check_region_crs(region, crs, f"The column {column!r} is in", step)
        missing = nw.col(column).is_null()
        if kind == SQL:
            import ibis

            native = nw_tbl.to_native()
            backend = ibis.get_backend(native).name
            if backend not in SQL_BACKENDS:
                raise StepEvaluationError(
                    f"{step}() can't check the geometry column {column!r} of a {backend} table."
                )
            require_shapely(step)
            results = nw.from_native(_sql_in_region(native, column, region, boundary, backend))
        else:
            geometry = region.geometry(step)
            results = with_geo_values(
                nw_tbl,
                column,
                step=step,
                added={STATUS_COLUMN: "string"},
                compute=lambda geometries: {
                    STATUS_COLUMN: _geometry_status(geometries, geometry, boundary)
                },
                format=config.get("format"),
            )

    status_col = nw.col(STATUS_COLUMN)
    results = results.with_columns(
        pb_is_good_=nw.when(status_col.is_null() | status_col.is_in(["empty", "undecodable"]))
        .then(nw.lit(na_pass))
        .otherwise(status_col == "in")
    )
    counts = _value_counts(results, STATUS_COLUMN)
    info = {
        "statuses": {status: n for status, n in counts.items() if status is not None},
        "n_missing": counts.get(None, 0),
        "point": isinstance(column, GeoPoint),
        "geographic": geographic,
        "excluded": dict(region.excluded),
    }
    results = results.drop(STATUS_COLUMN)
    return _lazy_if_needed(results, was_polars_lazy).to_native(), info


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


def _sql_geometry_type(expr: Any, backend: str) -> Any:
    import ibis

    geometry = _sql_geometry(expr, backend)
    is_empty = sql_function(backend, "is_empty", "boolean")(geometry)
    return ibis.cases((is_empty, ibis.literal("empty")), else_=_sql_type_name(geometry, backend))


def _sql_type_name(geometry: Any, backend: str) -> Any:
    import ibis

    # (DuckDB gives `POLYGON`, as an enum that Ibis takes for text, so text functions fail on it and
    # a cast is dropped; it can only be compared to the enum's own names. PostGIS gives
    # `ST_Polygon`. Other types, like PostGIS's curves, are `unknown`)
    found = geometry.geometry_type()
    cases = [
        (found == (f"ST_{name}" if backend == "postgres" else name.upper()), name.lower())
        for name in GEO_TYPES
    ]
    return ibis.cases(*cases, (found.notnull(), ibis.literal("unknown")))


def interrogate_geo_type(
    tbl: Any, column: str, types: list[str], format: str | None, na_pass: bool
) -> tuple[Any, dict[str, Any]]:
    """
    Check that the type of each geometry of a column is one of `types` (names in `GEO_TYPES`). An
    empty geometry, or one that can't be decoded, is treated as missing, so `na_pass` decides.

    Returns the results table and, for the step's note, the number of geometries of each type
    (lowercase, with `empty` and `undecodable`).
    """
    step = "col_vals_geo_type"
    nw_tbl = nw.from_native(tbl)
    was_polars_lazy = is_polars_lazyframe(nw_tbl.to_native())
    _check_step_columns(nw_tbl, [column], step, TYPE_COLUMN)

    results = with_geo_values(
        nw_tbl,
        column,
        step=step,
        added={TYPE_COLUMN: "string"},
        compute=lambda geometries: {TYPE_COLUMN: _geometry_types(geometries)},
        compute_sql=lambda expr, backend: {TYPE_COLUMN: _sql_geometry_type(expr, backend)},
        format=format,
    )
    type_col = nw.col(TYPE_COLUMN)
    results = results.with_columns(
        pb_is_good_=nw.when(type_col.is_null() | type_col.is_in(["empty", "undecodable"]))
        .then(nw.lit(na_pass))
        .otherwise(type_col.is_in([name.lower() for name in types]))
    )
    counts = _value_counts(results, TYPE_COLUMN)
    info = {
        "types": {name: n for name, n in counts.items() if name is not None},
        "n_missing": counts.get(None, 0),
        "allowed": [name.lower() for name in types],
    }
    results = results.drop(TYPE_COLUMN)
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
# `pb.geo.area()`, `length()`, `n_points()`, `x()`, and `y()`
# ---------------------------------------------------------------------------------------------

# The type of the values of each measure
MEASURE_TYPES = {
    "area": "float64",
    "length": "float64",
    "n_points": "int64",
    "x": "float64",
    "y": "float64",
}

# The column with why a geometry has no measure (`empty`, `undecodable`, `not_point` for `x()`
# and `y()`, or `out_of_range` for a geodesic one); it's taken off once it's counted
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

    # The points, lines, and polygons that the geometries are made of, with the geometry of each
    parts, owner = shapely.get_parts(geoms, return_index=True)
    while (nested := shapely.get_type_id(parts) >= 4).any():
        inner, k = shapely.get_parts(parts[nested], return_index=True)
        parts = np.concatenate([parts[~nested], inner])
        owner = np.concatenate([owner[~nested], owner[nested][k]])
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

    functions = {
        "area": shapely.area,
        "length": shapely.length,
        "n_points": shapely.get_num_coordinates,
        "x": shapely.get_x,
        "y": shapely.get_y,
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
    elif measure == "length":
        # (`ST_Length()` of a polygon is 0, and its perimeter is shapely's length)
        perimeter = _st("ST_Perimeter", (dt.geometry,), dt.float64)(geometry)
        value = ibis.ifelse(is_empty, none, geometry.length() + perimeter)
    else:
        value = ibis.ifelse(
            is_empty, none, geometry.area() if measure == "area" else geometry.n_points()
        )
    flag = ibis.cases(*cases, else_=ibis.literal(None, type="string"))
    return value.cast(output), flag


def with_geo_measure(tbl: Any, measure: Any, name: str) -> tuple[Any, dict[str, Any]]:
    """
    Add the measure of a `pb.geo.area()` (or `length()`, ...) column to a table, as `name`.

    Returns the table (as Narwhals) and, for the step's note, the numbers of geometries with no
    measure by why (`empty`, `undecodable`, `not_point`, `out_of_range`), whether the column's
    CRS is geographic (for a planar area or length), and whether a geodesic measure was made.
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

    results = with_geo_values(
        nw_tbl,
        measure.column,
        step=step,
        added={name: MEASURE_TYPES[kind], _MEASURE_FLAG: "string"},
        compute=compute,
        compute_sql=compute_sql,
        format=measure.format,
    )
    counts = _value_counts(results, _MEASURE_FLAG)
    info = {
        "measure": kind,
        "column": measure.column,
        "flags": {flag: n for flag, n in counts.items() if flag is not None},
        "geographic": kind in ("area", "length") and not geodesic and is_geographic(crs),
        "geodesic": geodesic,
        "has_crs": crs is not None,
        "crs": crs_label(crs),
    }
    return results.drop(_MEASURE_FLAG), info
