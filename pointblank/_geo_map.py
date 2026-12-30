"""
The map in the step report of a geospatial step.

A row-based geospatial step with failing rows gets a static SVG map under the header of its step
report (see `step_map()`):

- the failing rows of the extract in red, those shown in the table labelled with their row
  numbers, and the other rows near them in grey
- the locations that the reasons name (`at (x, y)`), as small crosses
- for longitude and latitude, the bundled country boundaries in light grey; for projected data, a
  scale bar in the CRS's units

The view covers the bulk of the table: the rows whose centres (of their bounding boxes) are inside
Tukey's far-out fence (3 IQRs) on x and on y, padded by 6%. A failing row outside it is a marker at
the edge, pointing towards it, with its distance. Longitudes are shifted to [0, 360) when that spans
less (as for tracks across the Pacific). The view is drawn in an equirectangular projection,
with the x axis scaled by the cosine of the middle latitude.

The size of the SVG is kept small: coordinates are rounded to 0.1 px, geometries are simplified
to half a pixel (those under 1.5 px across are dots), and at most `MAX_CONTEXT` other rows and
`MAX_VERTICES` of their vertices are drawn, chosen by a seeded sample. There's no script.

An in-memory table has its geometries decoded with shapely. A DuckDB or PostGIS table with a
spatial column has the view computed in the database, and the other rows in the view are fetched
(as WKB, at most `MAX_CONTEXT` of them). Other lazy tables send their first `LAZY_ROWS` rows. The
points of a `pb.geo.point()` are drawn without shapely (the basemap needs it, and is left out).
"""

from __future__ import annotations

import html
import math
import re
from dataclasses import dataclass
from typing import Any, cast

import narwhals as nw
from narwhals.dependencies import is_polars_lazyframe

from pointblank import _geo
from pointblank._geo import (
    GEOARROW,
    GEOSERIES,
    SQL,
    ROW_SQL_BACKENDS,
    WKB,
    WKT,
    _eager_values,
    _native_kind,
    _sql_wkb,
    column_crs,
    decode,
    sql_function,
)
from pointblank.geo import GeoPoint

# The largest width and height of the map, in pixels
WIDTH = 600
MAX_HEIGHT = 380

# The least height of the view, as a share of its width (and the least width, of its height)
MIN_ASPECT = 0.25

# The room around the bulk of the table, as a share of its larger side
PADDING = 0.06

# Tukey's far-out fence, in IQRs
FENCE = 3.0

# The most other rows drawn (and fetched from a database), and the most of their vertices
MAX_CONTEXT = 5_000
MAX_VERTICES = 50_000

# The number of rows that a lazy table that isn't checked in the database sends for the map
LAZY_ROWS = 10_000

# The seed of the sample of the other rows, when there are more than can be drawn
SEED = 23

# The radius of the Earth, in kilometres (the mean radius, for the haversine distance)
EARTH_RADIUS_KM = 6371.0088

FAIL_COLOR = "#D62728"
CONTEXT_COLOR = "#9A9A9A"
LAND_FILL = "#F1F1F1"
LAND_STROKE = "#CFCFCF"
TEXT_COLOR = "#666666"
FONT_SIZE = 10

# (the width of a character of a label, roughly, at `FONT_SIZE`)
CHAR_WIDTH = 5.6

# The locations that the reasons name, e.g., `invalid: self-intersection at (0.5, 0.5)` or
# `coverage: invalid edges 2 long, from (3, 4)`
_NUMBER = r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
_LOCATION = re.compile(rf"\b(?:at|from) \(({_NUMBER}), ({_NUMBER})\)")

# The names of the columns of the bounds of each geometry in the queries of a database table
_BOUNDS = ("pb_map_x0_", "pb_map_y0_", "pb_map_x1_", "pb_map_y1_")


def _numpy_or_none() -> Any:
    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        return None
    return np


# ---------------------------------------------------------------------------------------------
# The shapes to draw
# ---------------------------------------------------------------------------------------------


@dataclass
class _Shapes:
    """
    Geometries to draw: shapely geometries (`geoms`), or points without shapely (`geoms` is
    `None`), with the bounds of each (`x0`, `y0`, `x1` and `y1`, NumPy arrays).
    """

    geoms: Any
    x0: Any
    y0: Any
    x1: Any
    y1: Any

    def __len__(self) -> int:
        return len(self.x0)

    @property
    def cx(self) -> Any:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> Any:
        return (self.y0 + self.y1) / 2

    def take(self, index: Any) -> _Shapes:
        return _Shapes(
            None if self.geoms is None else self.geoms[index],
            self.x0[index],
            self.y0[index],
            self.x1[index],
            self.y1[index],
        )

    def shifted(self, np: Any, shapely: Any) -> _Shapes:
        """The shapes with their negative longitudes moved by 360°."""
        if self.geoms is None:
            x = np.where(self.x0 < 0, self.x0 + 360, self.x0)
            return _Shapes(None, x, self.y0, x, self.y1)

        def shift(coords: Any) -> Any:
            return np.column_stack(
                [np.where(coords[:, 0] < 0, coords[:, 0] + 360, coords[:, 0]), coords[:, 1]]
            )

        return _of_geometries(shapely.transform(self.geoms, shift), np, shapely)


def _of_geometries(geoms: Any, np: Any, shapely: Any) -> _Shapes:
    geoms = np.asarray(geoms, dtype=object)
    x0, y0, x1, y1 = shapely.bounds(geoms).T if len(geoms) else (np.empty(0),) * 4
    return _Shapes(geoms, x0, y0, x1, y1)


def _of_points(x: Any, y: Any) -> _Shapes:
    return _Shapes(None, x, y, x, y)


def _concat(np: Any, *shapes: _Shapes) -> _Shapes:
    with_geoms = [s.geoms for s in shapes if s.geoms is not None]
    return _Shapes(
        np.concatenate(with_geoms) if len(with_geoms) == len(shapes) else None,
        *(np.concatenate([getattr(s, name) for s in shapes]) for name in ("x0", "y0", "x1", "y1")),
    )


def _drawable(geometries: Any, np: Any, shapely: Any) -> Any:
    """Whether each of the (decoded) geometries can be drawn: there, not empty, and finite."""
    values = geometries.values
    ok = np.array([value is not None for value in values], dtype=bool)
    ok[ok] = ~shapely.is_empty(values[ok])
    if ok.any():
        bounds = shapely.bounds(values[ok])
        ok[ok] = np.isfinite(bounds).all(axis=1)
    return ok


def _point_values(frame: Any, point: GeoPoint, np: Any) -> tuple[Any, Any]:
    """The longitudes and latitudes of a `pb.geo.point()` of an eager frame (NaN if missing)."""

    def values(name: str) -> Any:
        return np.array(
            [np.nan if _geo._is_missing(v) else float(v) for v in frame[name].to_list()],
            dtype=float,
        )

    return values(point.lon), values(point.lat)


def _shapes_of_frame(
    frame: Any, column: str | GeoPoint, np: Any, shapely: Any
) -> tuple[_Shapes, Any, int]:
    """
    The shapes of the rows of an eager frame that have a geometry, the index of each row, and the
    number of rows without one (missing, empty, or that can't be decoded).
    """
    if isinstance(column, GeoPoint):
        x, y = _point_values(frame, column, np)
        ok = np.isfinite(x) & np.isfinite(y)
        return _of_points(x[ok], y[ok]), np.flatnonzero(ok), int((~ok).sum())

    kind = _native_kind(frame, column)
    kind = WKT if kind == "text" else kind
    if kind not in (GEOSERIES, WKB, WKT, GEOARROW):
        raise ValueError(f"{column!r} isn't a geometry column")
    geometries = decode(_eager_values(frame, column, kind), kind, shapely)
    ok = _drawable(geometries, np, shapely)
    shapes = _of_geometries(geometries.values[ok], np, shapely)
    return shapes, np.flatnonzero(ok), int((~ok).sum())


# ---------------------------------------------------------------------------------------------
# The rows of the extract
# ---------------------------------------------------------------------------------------------


@dataclass
class _Failing:
    """The failing rows of the extract that have a geometry, and the count of those without."""

    shapes: _Shapes
    rows: list[int]
    shown: Any
    reasons: list[str]
    n_no_geometry: int


def _failing_rows(
    extract: Any, column: str | GeoPoint, shown: int | None, np: Any, shapely: Any
) -> _Failing:
    frame = nw.from_native(extract, eager_only=True)
    shapes, index, n_no_geometry = _shapes_of_frame(frame, column, np, shapely)
    n = len(frame)
    rows = (
        [int(row) for row in frame["_row_num_"].to_list()]
        if "_row_num_" in frame.columns
        else list(range(1, n + 1))
    )
    shown = n if shown is None else shown
    reasons = (
        [str(r) for r in frame["pb_reason_"].to_list() if r is not None]
        if "pb_reason_" in frame.columns
        else []
    )
    return _Failing(
        shapes=shapes,
        rows=[rows[k] for k in index],
        shown=index < shown,
        reasons=reasons,
        n_no_geometry=n_no_geometry,
    )


# ---------------------------------------------------------------------------------------------
# The view
# ---------------------------------------------------------------------------------------------


@dataclass
class _Spread:
    """The low and high values, and the quartiles, of the centres' x (or y)."""

    lo: float
    hi: float
    q1: float
    q3: float

    @classmethod
    def of(cls, values: Any, np: Any) -> _Spread:
        q1, q3 = np.quantile(values, [0.25, 0.75])
        return cls(float(values.min()), float(values.max()), float(q1), float(q3))

    def fence(self) -> tuple[float, float]:
        """Tukey's far-out fence, within the values (all of them, if the IQR is 0)."""
        iqr = self.q3 - self.q1
        if iqr <= 0:
            return self.lo, self.hi
        return max(self.lo, self.q1 - FENCE * iqr), min(self.hi, self.q3 + FENCE * iqr)


@dataclass
class _Frame:
    """
    Whether the map is of longitude and latitude, whether longitudes are shifted to [0, 360),
    and the fence (`x0`, `x1`, `y0`, `y1`, in the shifted longitudes if they are).
    """

    geographic: bool
    shift: bool
    fence: tuple[float, float, float, float]


def _framing(x: _Spread, sx: _Spread, y: _Spread, geographic: bool | None) -> _Frame:
    """
    The frame of the map from the spreads of the centres' x, of the shifted x, and of y. With
    `geographic=None` (no CRS), the map is of longitude and latitude if the quartiles are within
    their ranges (as the steps take coordinates without a CRS to be, unless they can't be).
    """
    fx0, fx1 = x.fence()
    fy0, fy1 = y.fence()
    if geographic is None:
        geographic = -180 <= x.q1 and x.q3 <= 180 and -90 <= y.q1 and y.q3 <= 90
    shift = geographic and (sx.hi - sx.lo) < (x.hi - x.lo) - 1e-9
    if shift:
        fx0, fx1 = sx.fence()
    return _Frame(geographic=geographic, shift=shift, fence=(fx0, fx1, fy0, fy1))


def _in_fence(shapes: _Shapes, fence: tuple[float, float, float, float]) -> Any:
    fx0, fx1, fy0, fy1 = fence
    cx, cy = shapes.cx, shapes.cy
    return (cx >= fx0) & (cx <= fx1) & (cy >= fy0) & (cy <= fy1)


def _hits(shapes: _Shapes, box: tuple[float, float, float, float]) -> Any:
    """Whether the bounds of each shape meet a box."""
    bx0, by0, bx1, by1 = box
    return (shapes.x1 >= bx0) & (shapes.x0 <= bx1) & (shapes.y1 >= by0) & (shapes.y0 <= by1)


@dataclass
class _Projection:
    """The view (in data units, padded) and its projection to pixels."""

    xmin: float
    ymin: float
    xmax: float
    ymax: float
    kx: float
    scale: float
    width: float
    height: float

    @property
    def box(self) -> tuple[float, float, float, float]:
        return self.xmin, self.ymin, self.xmax, self.ymax

    @property
    def tolerance(self) -> float:
        """Half a pixel, in data units."""
        return 0.5 / self.scale

    def px(self, x: Any) -> Any:
        return (x - self.xmin) * self.kx * self.scale

    def py(self, y: Any) -> Any:
        return (self.ymax - y) * self.scale


def _projection(bounds: tuple[float, float, float, float], geographic: bool) -> _Projection:
    """The projection of the view of the bulk's bounds, padded, at most `WIDTH` × `MAX_HEIGHT`."""
    xmin, ymin, xmax, ymax = bounds
    kx = math.cos(math.radians(min(max((ymin + ymax) / 2, -80), 80))) if geographic else 1.0
    # (the room around the bulk; a single point gets a view of 1° or 1,000 units)
    span = max(xmax - xmin, ymax - ymin) or (1.0 if geographic else 1000.0)
    pad = PADDING * span
    xmin, xmax = xmin - pad, xmax + pad
    ymin, ymax = ymin - pad, ymax + pad
    # (a narrow view is widened, so that the map isn't a sliver)
    w, h = (xmax - xmin) * kx, ymax - ymin
    if h < MIN_ASPECT * w:
        extra = (MIN_ASPECT * w - h) / 2
        ymin, ymax, h = ymin - extra, ymax + extra, MIN_ASPECT * w
    elif w < MIN_ASPECT * h:
        extra = (MIN_ASPECT * h - w) / 2 / kx
        xmin, xmax, w = xmin - extra, xmax + extra, MIN_ASPECT * h
    scale = min(WIDTH / w, MAX_HEIGHT / h)
    return _Projection(xmin, ymin, xmax, ymax, kx, scale, w * scale, h * scale)


# ---------------------------------------------------------------------------------------------
# The context: the other rows of the table
# ---------------------------------------------------------------------------------------------


@dataclass
class _Context:
    """
    The frame and projection of the map, the other rows to draw, and the count of the other rows
    outside the view.
    """

    frame: _Frame
    projection: _Projection
    shapes: _Shapes
    n_outside: int


def _sample(shapes: _Shapes, np: Any, shapely: Any) -> _Shapes:
    """The shapes, or a seeded sample of at most `MAX_CONTEXT` of them and `MAX_VERTICES`."""
    rng = np.random.default_rng(SEED)
    keep = np.arange(len(shapes))
    if len(keep) > MAX_CONTEXT:
        keep = np.sort(rng.choice(keep, MAX_CONTEXT, replace=False))
    if shapes.geoms is not None and len(keep):
        vertices = shapely.get_num_coordinates(shapes.geoms[keep])
        if vertices.sum() > MAX_VERTICES:
            order = rng.permutation(len(keep))
            keep = np.sort(keep[order[np.cumsum(vertices[order]) <= MAX_VERTICES]])
    return shapes.take(keep)


def _context_in_memory(
    others: _Shapes, failing: _Shapes, geographic: bool | None, np: Any, shapely: Any
) -> _Context:
    """The context of the other rows of a table, and the failing rows (both unshifted)."""
    table = _concat(np, others, failing)
    shifted = table.shifted(np, shapely)
    frame = _framing(
        _Spread.of(table.cx, np), _Spread.of(shifted.cx, np), _Spread.of(table.cy, np), geographic
    )
    if frame.shift:
        table, others = shifted, others.shifted(np, shapely)
    bulk = table.take(_in_fence(table, frame.fence))
    projection = _projection(
        (bulk.x0.min(), bulk.y0.min(), bulk.x1.max(), bulk.y1.max()), frame.geographic
    )
    hit = _hits(others, projection.box)
    return _Context(
        frame=frame,
        projection=projection,
        shapes=_sample(others.take(hit), np, shapely),
        n_outside=int((~hit).sum()),
    )


def _sql_context(
    native: Any,
    column: str,
    failing: _Shapes,
    geographic: bool | None,
    np: Any,
    shapely: Any,
) -> _Context:
    """
    The context of a DuckDB, PostGIS, or BigQuery table with a spatial column: the spreads and the
    bounds of the bulk are computed in the database, and the rows that meet the view are fetched
    as WKB.
    """
    import ibis

    from pointblank._geo_steps import _sql_geometry

    backend = ibis.get_backend(native).name
    geometry = _sql_geometry(native[column], backend)
    bounds = {
        name: sql_function(backend, fn, "float64")(geometry)
        for name, fn in zip(_BOUNDS, ("x_min", "y_min", "x_max", "y_max"))
    }
    is_empty = sql_function(backend, "is_empty", "boolean")(geometry)
    t = native.filter(native[column].notnull() & ~is_empty).select(
        **bounds, pb_map_wkb_=_sql_wkb(geometry, backend)
    )
    t = t.filter(t[_BOUNDS[0]].notnull())
    x0, y0, x1, y1 = (t[name] for name in _BOUNDS)
    # (BigQuery has only approximate quantiles)
    quantile = "approx_quantile" if backend == "bigquery" else "quantile"

    def shift(x: Any) -> Any:
        return ibis.ifelse(x < 0, x + 360, x)

    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    spreads = {
        "x": cx,
        "sx": shift(cx),
        "y": cy,
    }
    stats = (
        t.aggregate(
            n=t.count(),
            **{
                f"{key}_{stat}": fn(expr)
                for key, expr in spreads.items()
                for stat, fn in (
                    ("lo", lambda e: e.min()),
                    ("hi", lambda e: e.max()),
                    ("q1", lambda e: getattr(e, quantile)(0.25)),
                    ("q3", lambda e: getattr(e, quantile)(0.75)),
                )
            },
        )
        .to_pyarrow()
        .to_pylist()[0]
    )
    if not stats["n"]:
        raise ValueError("no geometries")
    spread = {
        key: _Spread(*(float(stats[f"{key}_{stat}"]) for stat in ("lo", "hi", "q1", "q3")))
        for key in spreads
    }
    frame = _framing(spread["x"], spread["sx"], spread["y"], geographic)
    if frame.shift:
        failing = failing.shifted(np, shapely)
        sx0, sx1 = shift(x0), shift(x1)
        x0, x1, cx = ibis.least(sx0, sx1), ibis.greatest(sx0, sx1), shift(cx)

    fx0, fx1, fy0, fy1 = frame.fence
    bulk = (
        t.filter((cx >= fx0) & (cx <= fx1) & (cy >= fy0) & (cy <= fy1))
        .aggregate(x0=x0.min(), y0=y0.min(), x1=x1.max(), y1=y1.max())
        .to_pyarrow()
        .to_pylist()[0]
    )
    projection = _projection((bulk["x0"], bulk["y0"], bulk["x1"], bulk["y1"]), frame.geographic)
    vx0, vy0, vx1, vy1 = projection.box
    in_view = t.filter((x1 >= vx0) & (x0 <= vx1) & (y1 >= vy0) & (y0 <= vy1))
    n_in_view = int(in_view.count().to_pyarrow().as_py())
    wkb = in_view.select("pb_map_wkb_").limit(MAX_CONTEXT).to_pyarrow()
    geoms = shapely.from_wkb(
        np.asarray(wkb.column(0).to_pylist(), dtype=object), on_invalid="ignore"
    )
    geoms = geoms[[g is not None and not shapely.is_empty(g) for g in geoms]]
    others = _of_geometries(geoms, np, shapely)
    if frame.shift:
        others = others.shifted(np, shapely)
    n_failing_outside = int((~_hits(failing, projection.box)).sum())
    return _Context(
        frame=frame,
        projection=projection,
        shapes=_sample(others, np, shapely),
        n_outside=max(0, int(stats["n"]) - n_in_view - n_failing_outside),
    )


def _context(
    data: Any,
    column: str | GeoPoint,
    failing: _Failing,
    geographic: bool | None,
    np: Any,
    shapely: Any,
) -> _Context:
    nw_tbl = nw.from_native(data)
    native = nw_tbl.to_native()
    names = column.columns if isinstance(column, GeoPoint) else [column]

    if not isinstance(column, GeoPoint) and nw_tbl.implementation == nw.Implementation.IBIS:
        import ibis

        if _native_kind(nw_tbl, column) == SQL:
            if ibis.get_backend(native).name not in ROW_SQL_BACKENDS:
                raise ValueError("the spatial column can't be read")
            return _sql_context(native, column, failing.shapes, geographic, np, shapely)

    if isinstance(nw_tbl, nw.DataFrame) or is_polars_lazyframe(native):
        # An in-memory table: every row, with the failing rows of the extract left out of the
        # others (by their row numbers)
        frame = (
            nw.from_native(native.select(names).collect(), eager_only=True)
            if is_polars_lazyframe(native)
            else nw_tbl
        )
        shapes, index, _ = _shapes_of_frame(frame, column, np, shapely)
        others = ~np.isin(index + 1, np.asarray(failing.rows, dtype=np.int64))
        return _context_in_memory(shapes.take(others), failing.shapes, geographic, np, shapely)

    # Another lazy table: its first rows (which can include failing ones, drawn over in red)
    frame = nw.from_native(nw_tbl.select(names).head(LAZY_ROWS).collect(), eager_only=True)
    shapes, _, _ = _shapes_of_frame(frame, column, np, shapely)
    context = _context_in_memory(shapes, failing.shapes, geographic, np, shapely)
    failing_shapes = failing.shapes.shifted(np, shapely) if context.frame.shift else failing.shapes
    n_failing_outside = int((~_hits(failing_shapes, context.projection.box)).sum())
    context.n_outside = max(0, context.n_outside - n_failing_outside)
    return context


# ---------------------------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------------------------


def _num(value: float) -> str:
    """A coordinate in pixels, to 0.1 px (e.g., `12.3`, `7`)."""
    text = f"{value:.1f}"
    if text.endswith(".0"):
        text = text[:-2]
    return "0" if text == "-0" else text


def _parts(geoms: Any, shapely: Any) -> Any:
    """The single parts of geometries (points, lines, and polygons), flattening collections."""
    parts = shapely.get_parts(geoms)
    while len(parts) and (shapely.get_type_id(parts) >= 4).any():
        parts = shapely.get_parts(parts)
    return parts


def _rings_path(rings: Any, projection: _Projection, closed: bool, np: Any, shapely: Any) -> str:
    """The SVG path data of rings or lines, in pixels, without repeated points."""
    if not len(rings):
        return ""
    coords, index = shapely.get_coordinates(rings, return_index=True)
    if not len(coords):
        return ""
    if closed:
        # (a ring's closing point is the `Z`)
        last = np.r_[index[1:] != index[:-1], True]
        coords, index = coords[~last], index[~last]
    tenths = np.column_stack(
        [np.round(projection.px(coords[:, 0]) * 10), np.round(projection.py(coords[:, 1]) * 10)]
    )
    starts = np.r_[True, index[1:] != index[:-1]]
    repeated = np.r_[False, (tenths[1:] == tenths[:-1]).all(axis=1)] & ~starts
    tenths, starts = tenths[~repeated], starts[~repeated]
    out = []
    end = "Z" if closed else ""
    for k, ((x, y), start) in enumerate(zip(tenths / 10, starts)):
        if start:
            if k:
                out.append(end)
            out.append(f"M{_num(x)} {_num(y)}")
        else:
            out.append(f"L{_num(x)} {_num(y)}")
    out.append(end)
    return "".join(out)


def _dots_path(x: Any, y: Any, projection: _Projection, np: Any) -> str:
    """The path data of dots at points, one for each half pixel."""
    xy = np.column_stack([projection.px(x), projection.py(y)])
    xy = np.unique(np.round(xy * 2) / 2, axis=0)
    return "".join(f"M{x:g} {y:g}h0" for x, y in xy)


def _draw(
    shapes: _Shapes,
    projection: _Projection,
    color: str,
    np: Any,
    shapely: Any,
    stroke: float = 0.8,
    dot: float = 3.5,
    keep_topology: bool = False,
) -> tuple[list[str], Any, Any]:
    """
    The SVG elements of the shapes: polygons, lines, and dots (for points, and for geometries
    under 1.5 px across). Gives also where each is anchored for a label (in pixels).
    """
    out: list[str] = []
    if not len(shapes):
        return out, np.empty(0), np.empty(0)
    tol = projection.tolerance
    ax, ay = projection.px(shapes.cx), projection.py(shapes.cy)
    if shapes.geoms is None:
        out.append(_dots_element(_dots_path(shapes.x0, shapes.y0, projection, np), color, dot))
        return out, ax, ay

    geoms = shapes.geoms
    tiny = np.maximum(shapes.x1 - shapes.x0, shapes.y1 - shapes.y0) < 3 * tol
    points = shapely.get_type_id(geoms) == 0
    dots = tiny | points

    # (a geometry far bigger than the view is cut to it, so that its parts outside aren't drawn)
    margin = 0.05 * (projection.xmax - projection.xmin)
    cut_box = (
        projection.xmin - margin,
        projection.ymin - margin,
        projection.xmax + margin,
        projection.ymax + margin,
    )
    big = ~dots & ~(
        (shapes.x0 >= cut_box[0])
        & (shapes.y0 >= cut_box[1])
        & (shapes.x1 <= cut_box[2])
        & (shapes.y1 <= cut_box[3])
    )
    if big.any():
        geoms = geoms.copy()
        for k in np.flatnonzero(big):
            try:
                geoms[k] = shapely.clip_by_rect(geoms[k], *cut_box)
            except Exception:  # pragma: no cover
                pass

    drawn = geoms[~dots]
    if len(drawn):
        drawn = shapely.simplify(drawn, tol, preserve_topology=keep_topology)
        parts = _parts(drawn[~shapely.is_empty(drawn)], shapely)
        types = shapely.get_type_id(parts)
        polygons, lines = parts[types == 3], parts[(types == 1) | (types == 2)]
        if len(polygons):
            rings = shapely.get_rings(polygons)
            out.append(
                f'<path d="{_rings_path(rings, projection, True, np, shapely)}" '
                f'fill="{color}" fill-opacity="0.25" stroke="{color}" stroke-width="{stroke}" '
                'fill-rule="evenodd" stroke-linejoin="round"/>'
            )
        if len(lines):
            out.append(
                f'<path d="{_rings_path(lines, projection, False, np, shapely)}" fill="none" '
                f'stroke="{color}" stroke-width="{stroke}" stroke-linejoin="round"/>'
            )
        # (the parts of collections and multipoints that are points)
        loose = parts[types == 0]
        if len(loose):
            out.append(
                _dots_element(
                    _dots_path(shapely.get_x(loose), shapely.get_y(loose), projection, np),
                    color,
                    dot,
                )
            )
    if dots.any():
        out.append(
            _dots_element(_dots_path(shapes.cx[dots], shapes.cy[dots], projection, np), color, dot)
        )

    # The anchors of the labels: a line's midpoint, and a point on the surface of a polygon
    for k in np.flatnonzero(~dots):
        anchor = _anchor(shapes.geoms[k], shapely)
        if anchor is not None:
            ax[k], ay[k] = projection.px(anchor[0]), projection.py(anchor[1])
    return out, ax, ay


def _dots_element(path: str, color: str, width: float) -> str:
    return (
        f'<path d="{path}" stroke="{color}" stroke-width="{width}" stroke-linecap="round" '
        'fill="none"/>'
    )


def _anchor(geom: Any, shapely: Any) -> tuple[float, float] | None:
    """Where a geometry's label goes: a line's midpoint, else a point on its surface."""
    try:
        type_id = shapely.get_type_id(geom)
        if type_id == 5:
            merged = shapely.line_merge(geom)
            if shapely.get_type_id(merged) == 5:
                parts = shapely.get_parts(merged)
                merged = parts[shapely.length(parts).argmax()]
            geom, type_id = merged, shapely.get_type_id(merged)
        if type_id in (1, 2):
            point = shapely.line_interpolate_point(geom, 0.5, normalized=True)
        elif type_id == 4:
            point = shapely.get_parts(geom)[0]
        else:
            point = shapely.point_on_surface(geom)
        if shapely.is_empty(point):
            return None
        return float(shapely.get_x(point)), float(shapely.get_y(point))
    except Exception:
        return None


def _basemap(projection: _Projection, np: Any, shapely: Any) -> str:
    """The bundled country boundaries in the view, in light grey."""
    from pointblank._geo_region import _boundaries_tree

    tree, _ = _boundaries_tree()
    countries = tree.geometries
    xmin, ymin, xmax, ymax = projection.box
    ymin, ymax = max(ymin, -90.0), min(ymax, 90.0)
    # (a view shifted past 180° has its part there drawn from the countries moved by 360°)
    boxes = [(xmin, min(xmax, 180.0), 0.0)]
    if xmax > 180:
        boxes.append((max(xmin, 180.0) - 360, xmax - 360, 360.0))
    if xmin < -180:
        boxes.append((xmin + 360, -180.0 + 360, -360.0))
    paths = []
    for bx0, bx1, dx in boxes:
        if bx1 <= bx0 or ymax <= ymin:
            continue
        found = countries[tree.query(shapely.box(bx0, ymin, bx1, ymax))]
        if not len(found):
            continue
        clipped = shapely.clip_by_rect(found, bx0, ymin, bx1, ymax)
        clipped = clipped[~shapely.is_empty(clipped)]
        if dx:
            clipped = shapely.transform(clipped, lambda c, dx=dx: c + [dx, 0])
        # (simplified to a pixel, which halves the world's boundaries)
        clipped = shapely.simplify(clipped, 2 * projection.tolerance, preserve_topology=False)
        parts = _parts(clipped[~shapely.is_empty(clipped)], shapely)
        polygons = parts[shapely.get_type_id(parts) == 3]
        if len(polygons):
            paths.append(_rings_path(shapely.get_rings(polygons), projection, True, np, shapely))
    path = "".join(paths)
    if not path:
        return ""
    return (
        f'<path d="{path}" fill="{LAND_FILL}" stroke="{LAND_STROKE}" stroke-width="0.6" '
        'fill-rule="evenodd" stroke-linejoin="round"/>'
    )


# ---------------------------------------------------------------------------------------------
# Units and distances
# ---------------------------------------------------------------------------------------------


def _haversine_km(x1: float, y1: float, x2: float, y2: float) -> float:
    """The great-circle distance between two points, in km (latitudes clamped to ±90°)."""
    y1, y2 = min(max(y1, -90.0), 90.0), min(max(y2, -90.0), 90.0)
    p1, p2 = math.radians(y1), math.radians(y2)
    a = (
        math.sin((p2 - p1) / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(math.radians(x2 - x1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(min(max(a, 0.0), 1.0)))


# The abbreviations of the units of projected CRSs (by pyproj's names)
_UNIT_NAMES = {
    "metre": "m",
    "meter": "m",
    "kilometre": "km",
    "foot": "ft",
    "US survey foot": "ftUS",
    "International foot": "ft",
}


def _units(crs: Any) -> str:
    """The units of a projected CRS (`m` if it's unknown, as most projected CRSs are in metres)."""
    if crs is None:
        return "m"
    try:
        import json

        # pyrefly: ignore[missing-import]  # optional dependency
        import pyproj

        parsed = pyproj.CRS.from_user_input(json.dumps(crs) if isinstance(crs, dict) else crs)
        name = parsed.axis_info[0].unit_name
    except Exception:
        return "m"
    return _UNIT_NAMES.get(name, name)


def _number(value: float, locale: str) -> str:
    """A distance as text: a whole number, or two significant digits if it's under 10."""
    from great_tables import vals

    if value >= 10:
        texts = vals.fmt_integer(round(value), locale=locale)
    else:
        decimals = 1 if value >= 1 else max(1, 1 - math.floor(math.log10(value or 1)))
        texts = vals.fmt_number(value, decimals=decimals, drop_trailing_zeros=True, locale=locale)
    return str(cast(list[str], texts)[0])


def _distances_text(distances: list[float], units: str, locale: str) -> str:
    """The distances of merged markers (e.g., `15,112–15,240 km`)."""
    lo, hi = min(distances), max(distances)
    if units == "m" and lo >= 10_000:
        lo, hi, units = lo / 1000, hi / 1000, "km"
    lo_text, hi_text = _number(lo, locale), _number(hi, locale)
    return f"{lo_text} {units}" if lo_text == hi_text else f"{lo_text}–{hi_text} {units}"


def _scale_bar(projection: _Projection, units: str, locale: str) -> tuple[str, float]:
    """
    A scale bar of a round length (1, 2, or 5 × 10ⁿ) near a fifth of the view's width, at the
    bottom left, and where it ends on the right (in pixels).
    """
    target = (projection.xmax - projection.xmin) / 5
    step = 10 ** math.floor(math.log10(target))
    for multiple in (5, 2, 1):
        if multiple * step <= target:
            step *= multiple
            break
    length = step * projection.scale
    label = f"{_number(step, locale)} {units}"
    if units == "m" and step >= 1000:
        label = f"{_number(step / 1000, locale)} km"
    y = projection.height - 10
    svg = (
        f'<path d="M10 {_num(y)}h{_num(length)}" stroke="{TEXT_COLOR}" stroke-width="2"/>'
        f'<text x="10" y="{_num(y - 5)}" fill="{TEXT_COLOR}">{html.escape(label)}</text>'
    )
    return svg, 10 + max(length, CHAR_WIDTH * len(label))


# ---------------------------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------------------------


def _rows_text(rows: list[int]) -> str:
    """Row numbers as a label: at most three, and how many others (e.g., `4, 9, 12 +3`)."""
    rows = sorted(rows)
    text = ", ".join(str(row) for row in rows[:3])
    return text + (f" +{len(rows) - 3}" if len(rows) > 3 else "")


class _Labels:
    """Labels placed so that they don't overlap (each at the first free place of a few)."""

    def __init__(self, width: float, height: float) -> None:
        self.width, self.height = width, height
        self.boxes: list[tuple[float, float, float, float]] = []
        self.out: list[str] = []

    def reserve(self, box: tuple[float, float, float, float]) -> None:
        self.boxes.append(box)

    def _free(self, box: tuple[float, float, float, float]) -> bool:
        x0, y0, x1, y1 = box
        if x0 < 0 or y0 < 0 or x1 > self.width or y1 > self.height:
            return False
        return not any(b[0] < x1 and x0 < b[2] and b[1] < y1 and y0 < b[3] for b in self.boxes)

    def place(self, text: str, places: list[tuple[float, float, str]], color: str) -> None:
        """Put text at the first free place of `(x, y, anchor)` (or the first, if none is)."""
        w, h = CHAR_WIDTH * len(text), FONT_SIZE
        chosen = None
        for x, y, anchor in places:
            x0 = x if anchor == "start" else x - w
            box = (x0, y - h, x0 + w, y + 2)
            if self._free(box):
                chosen = (x, y, anchor, box)
                break
        if chosen is None:
            x, y, anchor = places[0]
            x0 = min(max(x if anchor == "start" else x - w, 0), self.width - w)
            x, anchor = x0, "start"
            y = min(max(y, h), self.height - 2)
            chosen = (x, y, anchor, (x0, y - h, x0 + w, y + 2))
        x, y, anchor, box = chosen
        self.boxes.append(box)
        self.out.append(
            f'<text x="{_num(x)}" y="{_num(y)}" text-anchor="{anchor}" fill="{color}">'
            f"{html.escape(text)}</text>"
        )


def _merged(points: list[tuple[float, float, Any]], within: float) -> list[list[Any]]:
    """Points (with an item each) merged with the first earlier one within `within` px."""
    merged: list[list[Any]] = []
    for x, y, item in points:
        for group in merged:
            if math.hypot(group[0] - x, group[1] - y) < within:
                group[2].append(item)
                break
        else:
            merged.append([x, y, [item]])
    return merged


# ---------------------------------------------------------------------------------------------
# The map
# ---------------------------------------------------------------------------------------------


def _svg(
    failing: _Failing,
    context: _Context,
    units: str,
    texts: dict[str, str],
    locale: str,
    np: Any,
    shapely: Any,
) -> str:
    frame, projection = context.frame, context.projection
    width, height = projection.width, projection.height
    shapes = failing.shapes.shifted(np, shapely) if frame.shift else failing.shapes
    out: list[str] = []

    if frame.geographic and shapely is not None:
        out.append(_basemap(projection, np, shapely))

    drawn, _, _ = _draw(context.shapes, projection, CONTEXT_COLOR, np, shapely)
    out.extend(drawn)

    in_view = _hits(shapes, projection.box)
    inside = shapes.take(in_view)
    drawn, ax, ay = _draw(
        inside, projection, FAIL_COLOR, np, shapely, stroke=1.6, dot=4.5, keep_topology=True
    )
    out.extend(drawn)

    # The locations named by the reasons, as crosses
    crosses = []
    for reason in failing.reasons:
        for match in _LOCATION.finditer(reason):
            x, y = float(match.group(1)), float(match.group(2))
            if frame.shift and x < 0:
                x += 360
            if projection.xmin <= x <= projection.xmax and projection.ymin <= y <= projection.ymax:
                px, py = projection.px(x), projection.py(y)
                crosses.append(f"M{_num(px - 3)} {_num(py - 3)}l6 6m0 -6l-6 6")
    if crosses:
        out.append(
            f'<path d="{"".join(dict.fromkeys(crosses))}" stroke="#111" stroke-width="1.2"/>'
        )

    labels = _Labels(width, height)

    # The scale bar of projected coordinates, at the bottom left
    scale_bar, scale_bar_end = "", 0.0
    if not frame.geographic:
        scale_bar, scale_bar_end = _scale_bar(projection, units, locale)
        labels.reserve((0, height - 28, scale_bar_end + 4, height))

    # The caption, at the bottom right (or the top right, if the scale bar leaves no room)
    captions = []
    if failing.n_no_geometry:
        captions.append(texts["no_geometry"].format(n=_number(failing.n_no_geometry, locale)))
    if context.n_outside:
        captions.append(texts["outside"].format(n=_number(context.n_outside, locale)))
    caption = " · ".join(captions)
    if caption:
        w = CHAR_WIDTH * len(caption)
        y = height - 6 if width - 6 - w > scale_bar_end + 8 else 6 + FONT_SIZE
        labels.reserve((width - 6 - w, y - FONT_SIZE, width, y + 4))
        out.append(
            f'<text x="{_num(width - 6)}" y="{_num(y)}" text-anchor="end" '
            f'fill="{TEXT_COLOR}">{html.escape(caption)}</text>'
        )

    # The failing rows outside the view: a marker at its edge, on the ray from the centre
    # towards each, with its distance (merged with those within 14 px)
    cx, cy = (projection.xmin + projection.xmax) / 2, (projection.ymin + projection.ymax) / 2
    px0, py0 = projection.px(cx), projection.py(cy)
    markers = []
    outside = np.flatnonzero(~in_view)
    for k in outside:
        gx, gy = float(shapes.cx[k]), float(shapes.cy[k])
        nx = min(max(gx, projection.xmin), projection.xmax)
        ny = min(max(gy, projection.ymin), projection.ymax)
        if frame.geographic:
            distance = _haversine_km(nx, ny, gx, gy)
        else:
            distance = math.hypot(gx - nx, gy - ny)
        dx, dy = float(projection.px(gx)) - px0, float(projection.py(gy)) - py0
        if not (math.isfinite(dx) and math.isfinite(dy)) or (dx == 0 and dy == 0):
            continue
        t = min(
            (width / 2 - 8) / abs(dx) if dx else math.inf,
            (height / 2 - 8) / abs(dy) if dy else math.inf,
        )
        ex, ey = px0 + dx * t, py0 + dy * t
        markers.append((ex, ey, (math.degrees(math.atan2(dy, dx)), failing.rows[k], distance)))
    arrows = []
    for ex, ey, items in _merged(markers, 14):
        angle = items[0][0]
        arrows.append(
            f'<path d="M6 0L-4 -5L-4 5Z" fill="{FAIL_COLOR}" '
            f'transform="translate({_num(ex)} {_num(ey)}) rotate({angle:.0f})"/>'
        )
        labels.reserve((ex - 7, ey - 7, ex + 7, ey + 7))
    for ex, ey, items in _merged(markers, 14):
        rows = [item[1] for item in items]
        text = (
            f"{_rows_text(rows)}: "
            f"{_distances_text([item[2] for item in items], 'km' if frame.geographic else units, locale)}"
        )
        anchor = "end" if ex > width / 2 else "start"
        lx = ex - 10 if anchor == "end" else ex + 10
        base = ey + (14 if ey < height / 2 else -8)
        labels.place(
            text,
            [(lx, base + dy, anchor) for dy in (0, 12, -12, 24, -24)],
            FAIL_COLOR,
        )

    # The labels of the failing rows shown in the table (merged with those within 12 px), at
    # the first of 4 places around each that's free
    shown = failing.shown[in_view]
    rows_in_view = [row for row, there in zip(failing.rows, in_view) if there]
    anchors = [(float(ax[k]), float(ay[k]), rows_in_view[k]) for k in np.flatnonzero(shown)]
    for x, y, rows in _merged(anchors, 12):
        x = min(max(x, 0.0), width)
        y = min(max(y, 0.0), height)
        labels.place(
            _rows_text(rows),
            [
                (x + 4, y - 4, "start"),
                (x + 4, y + 12, "start"),
                (x - 4, y - 4, "end"),
                (x - 4, y + 12, "end"),
            ],
            FAIL_COLOR,
        )

    out.extend(arrows)
    out.append("".join(labels.out))
    out.append(scale_bar)

    w, h = _num(width), _num(height)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" font-family="sans-serif" font-size="{FONT_SIZE}" '
        'style="display: block; overflow: hidden;">'
        f'<rect width="100%" height="100%" fill="#FFFFFF" stroke="#E5E5E5"/>'
        f"{''.join(out)}</svg>"
    )


def step_map(
    data: Any,
    column: str | GeoPoint,
    extract: Any,
    *,
    shown: int | None = None,
    lang: str = "en",
    locale: str = "en",
) -> str:
    """
    The map of the step report of a geospatial step (an inline SVG in a `<div>`), or `""` if
    there's none to draw (no failing rows with a geometry, no NumPy, no shapely for a geometry
    column, or a table that the map can't be made of).

    `data` is the table that the step checked, `extract` its extract of the failing rows (with
    `_row_num_` and `pb_reason_`), and `shown` the number of them shown in the report's table
    (which are labelled with their row numbers).
    """
    try:
        return _step_map(data, column, extract, shown=shown, lang=lang, locale=locale)
    except Exception:
        return ""


def _step_map(
    data: Any,
    column: str | GeoPoint,
    extract: Any,
    *,
    shown: int | None,
    lang: str,
    locale: str,
) -> str:
    from pointblank._constants_translations import STEP_REPORT_TEXT
    from pointblank._geo_steps import is_geographic

    np = _numpy_or_none()
    shapely = _geo._shapely_or_none()
    if np is None or extract is None or (shapely is None and not isinstance(column, GeoPoint)):
        return ""

    failing = _failing_rows(extract, column, shown, np, shapely)
    if not len(failing.shapes):
        return ""

    # A point is in longitude and latitude; a column without a CRS is if its values look so
    crs = None if isinstance(column, GeoPoint) else column_crs(data, column)
    geographic = (
        True if isinstance(column, GeoPoint) else (is_geographic(crs) if crs is not None else None)
    )
    context = _context(data, column, failing, geographic, np, shapely)
    units = "km" if context.frame.geographic else _units(crs)

    def text(key: str) -> str:
        texts = STEP_REPORT_TEXT[key]
        return texts.get(lang, texts["en"])

    texts = {"outside": text("map_rows_outside"), "no_geometry": text("map_no_geometry")}
    svg = _svg(failing, context, units, texts, locale, np, shapely)
    return f"<div style='padding-top: 10px;'>{svg}</div>"
