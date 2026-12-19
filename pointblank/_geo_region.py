"""
The regions of `col_vals_geo_in_region()`.

A region is given as a bounding box, an ISO 3166-1 alpha-2 country code or a list of them (with
the bundled Natural Earth boundaries, see `scripts/generate_geo_boundaries.py`), WKT, GeoJSON (a
dict, text, or a file), a shapely geometry, or a table of polygons. It's read when the step is made, so that a
region that can't be read is an error then; without shapely, a region that needs it is read when
the step runs, which is then an evaluation error with an install hint.

For a database, a large region is cut into the cells of a grid (see `grid_cells()`), so that most
points are checked by joining them to their cell on integer keys.
"""

from __future__ import annotations

import functools
import json
import lzma
import math
import numbers
import re
from pathlib import Path
from typing import Any


BOUNDARIES_FILE = Path(__file__).parent / "data" / "geo" / "country_boundaries.xz"

# How far a country's boundary is buffered when it's loaded (in degrees, about 5.5 km), so that
# the points on its coasts and borders pass despite the simplified boundary
COUNTRY_BUFFER = 0.05

# A region with more points than this is cut into grid cells for a database
GRID_MIN_POINTS = 2_000

# The number of grid cells along the longer side of a region's bounding box (about)
GRID_CELLS = 64

# The key of the grid cell that holds the whole region, for the geometries that span cells
WHOLE_REGION_KEY = -(2**31)

_COUNTRY_CODE = re.compile(r"^[A-Za-z]{2}$")
_GEOJSON_SUFFIXES = (".geojson", ".json")


# ---------------------------------------------------------------------------------------------
# The bundled country boundaries
# ---------------------------------------------------------------------------------------------


def decode_boundaries(data: bytes) -> dict[str, Any]:
    """
    The country boundaries of the bundle's bytes, as shapely multipolygons by country code (see
    `scripts/generate_geo_boundaries.py` for the format).
    """
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    raw = lzma.decompress(data)
    newline = raw.index(b"\n")
    header = json.loads(raw[:newline])
    counts = header["counts"]
    arrays = np.frombuffer(raw, dtype="<i4", offset=newline + 1)
    sizes = [
        2 * counts["coords"],
        counts["rings"] + 1,
        counts["polygons"] + 1,
        len(header["codes"]) + 1,
    ]
    parts = np.split(arrays, np.cumsum(sizes)[:-1])
    coords = np.cumsum(parts[0].astype(np.int64)).reshape(-1, 2) / header["scale"]
    offsets = tuple(part.astype(np.int64) for part in parts[1:])
    geometries = shapely.from_ragged_array(shapely.GeometryType.MULTIPOLYGON, coords, offsets)
    return dict(zip(header["codes"], geometries))


@functools.cache
def _boundaries_header() -> dict[str, Any]:
    # (only the start of the stream is decompressed)
    with lzma.open(BOUNDARIES_FILE) as stream:
        return json.loads(stream.readline())


def country_codes() -> list[str]:
    """The country codes of the bundled boundaries."""
    return list(_boundaries_header()["codes"])


@functools.cache
def _boundaries() -> dict[str, Any]:
    return decode_boundaries(BOUNDARIES_FILE.read_bytes())


@functools.cache
def country_boundary(code: str) -> Any:
    """A country's bundled boundary, buffered by `COUNTRY_BUFFER`."""
    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    boundary = shapely.buffer(_boundaries()[code], COUNTRY_BUFFER)
    shapely.prepare(boundary)
    return boundary


@functools.cache
def countries_boundary(codes: tuple[str, ...]) -> Any:
    """The union of the bundled boundaries of countries (see `country_boundary()`)."""
    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    if len(codes) == 1:
        return country_boundary(codes[0])
    boundary = shapely.union_all([country_boundary(code) for code in codes])
    shapely.prepare(boundary)
    return boundary


@functools.cache
def countries_unbuffered(codes: tuple[str, ...]) -> Any:
    """The union of the bundled boundaries of countries, without the buffer."""
    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    boundary = shapely.union_all([_boundaries()[code] for code in codes])
    shapely.prepare(boundary)
    return boundary


@functools.cache
def _boundaries_tree() -> tuple[Any, list[str]]:
    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    boundaries = _boundaries()
    return shapely.STRtree(list(boundaries.values())), list(boundaries)


def countries_at(points: list[tuple[float, float]]) -> list[str | None]:
    """
    The code of the country whose bundled boundary (without the buffer) has each point (longitude
    and latitude), or `None` for a point in none of them.
    """
    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    if not points:
        return []
    tree, codes = _boundaries_tree()
    found: list[str | None] = [None] * len(points)
    point_index, boundary_index = tree.query(shapely.points(points), predicate="intersects")
    for k, b in zip(point_index.tolist(), boundary_index.tolist()):
        if found[k] is None:
            found[k] = codes[b]
    return found


# ---------------------------------------------------------------------------------------------
# Regions
# ---------------------------------------------------------------------------------------------


def _number_text(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


class Region:
    """
    The region of a `col_vals_geo_in_region()` step.

    `kind` is `"bbox"`, `"country"` (one or more countries, whose codes are `codes`; `code` is
    the code of a single country), `"geometry"` (WKT, GeoJSON or a shapely geometry) or `"table"`.
    `source` is the region as it was given (for a table, `None`), and `label` is the text of the
    step's values cell (e.g., `CA`, `CA or US`, `bbox [-80, 43, -78.5, 44.5]`, or
    `polygon [12 points]`). `excluded` counts the polygons of a table that were left out of it
    (by reason: `"invalid"`, `"empty"`, or `"not_polygonal"`). `crs` is the CRS of the region
    when it's known (WGS 84 for a country, and a table's CRS), as `_geo.column_crs()` gives it.
    """

    def __init__(
        self,
        kind: str,
        source: Any,
        *,
        bbox: tuple[float, float, float, float] | None = None,
        code: str | None = None,
        codes: tuple[str, ...] | None = None,
        geometry: Any = None,
        unread: Any = None,
        table_name: str | None = None,
        crs: Any = None,
    ) -> None:
        self.kind = kind
        self.source = source
        self.bbox = bbox
        if codes is None and code is not None:
            codes = (code,)
        self.codes = None if codes is None else tuple(codes)
        self.code = self.codes[0] if self.codes is not None and len(self.codes) == 1 else None
        self.table_name = table_name
        self.crs = "EPSG:4326" if kind == "country" else crs
        self.excluded: dict[str, int] = {}
        self.n_polygons: int | None = None
        self._geometry = geometry
        # A region that needs shapely to be read, when shapely isn't installed
        self._unread = unread
        self._grid: dict[str, Any] | None = None
        self._margin_grid: dict[str, Any] | None = None

    # The grids and the prepared geometry aren't kept when the step is copied or pickled
    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_grid"] = None
        state["_margin_grid"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        # (a region pickled before regions of several countries has only `code`)
        if "codes" not in state:
            state["codes"] = None if state.get("code") is None else (state["code"],)
        self.__dict__.update(state)

    def __repr__(self) -> str:
        return f"Region({self.label})"

    @property
    def bbox_literal(self) -> tuple[float, ...] | None:
        # The bounding box as it would be written (whole numbers without a decimal point)
        if self.bbox is None:
            return None
        return tuple(int(v) if float(v).is_integer() else float(v) for v in self.bbox)

    @property
    def crosses_antimeridian(self) -> bool:
        return self.bbox is not None and self.bbox[0] > self.bbox[2]

    @property
    def label(self) -> str:
        return self.label_with("or")

    def label_with(self, or_text: str) -> str:
        """The label, with the countries of a region of several joined with `or_text`."""
        if self.kind == "country":
            codes = list(self.codes or ())
            if len(codes) > 1:
                return f"{', '.join(codes[:-1])} {or_text} {codes[-1]}"
            return ", ".join(codes)
        if self.kind == "bbox":
            assert self.bbox is not None
            return f"bbox [{', '.join(_number_text(v) for v in self.bbox)}]"
        if self.kind == "table":
            name = f"table {self.table_name}" if self.table_name else "table"
            if self.n_polygons is None:
                return name
            return f"{name} [{self.n_polygons:,} polygon{'' if self.n_polygons == 1 else 's'}]"
        if self._geometry is None:
            return "region"
        # pyrefly: ignore[missing-import]  # optional dependency
        import shapely

        n_points = int(shapely.get_num_coordinates(self._geometry))
        kind = self._geometry.geom_type.lower()
        return f"{kind} [{n_points:,} point{'' if n_points == 1 else 's'}]"

    def geometry(self, step: str = "col_vals_geo_in_region") -> Any:
        """The region as a prepared shapely geometry (a country's boundary is buffered)."""
        from pointblank._geo import require_shapely

        shapely = require_shapely(step)
        if self.kind == "country":
            assert self.codes is not None
            return countries_boundary(self.codes)
        if self._geometry is None and self.kind == "bbox":
            assert self.bbox is not None
            xmin, ymin, xmax, ymax = self.bbox
            if xmin > xmax:
                self._geometry = shapely.union(
                    shapely.box(xmin, ymin, 180, ymax), shapely.box(-180, ymin, xmax, ymax)
                )
            else:
                self._geometry = shapely.box(xmin, ymin, xmax, ymax)
        if self._geometry is None:
            _read_unread(self)
        shapely.prepare(self._geometry)
        return self._geometry

    def grid(self) -> dict[str, Any]:
        """The grid cells of the region for a database (see `grid_cells()`)."""
        if self._grid is None:
            self._grid = grid_cells(self.geometry())
        return self._grid

    def margin_geometry(self, step: str = "col_vals_geo_in_region") -> Any:
        """
        The region without the margin around a country's boundary (see `COUNTRY_BUFFER`), as a
        prepared shapely geometry, for the geometries that are inside only within the margin;
        `None` for a region that isn't of countries.
        """
        if self.kind != "country":
            return None
        from pointblank._geo import require_shapely

        require_shapely(step)
        assert self.codes is not None
        return countries_unbuffered(self.codes)

    def margin_grid(self) -> dict[str, Any] | None:
        """The grid cells of `margin_geometry()` for a database (`None` if it has none)."""
        if self.kind != "country":
            return None
        if getattr(self, "_margin_grid", None) is None:
            self._margin_grid = grid_cells(self.margin_geometry())
        return self._margin_grid


def parse_region(region: Any) -> Region:
    """
    Read the `region=` of a `col_vals_geo_in_region()` step, or raise a `ValueError` (or
    `TypeError`) if it can't be read.
    """
    from pointblank._geo import _shapely_or_none

    if isinstance(region, Region):
        return region

    if type(region).__module__ == "numpy" and getattr(region, "ndim", None) == 1:
        # (a bounding box as a NumPy array, which is kept as a list of numbers)
        region = region.tolist()

    if isinstance(region, (list, tuple)):
        if any(isinstance(value, str) for value in region):
            return _countries_region(region)
        return _bbox_region(region)

    shapely = _shapely_or_none()

    if isinstance(region, Path) or (
        isinstance(region, str) and region.strip().lower().endswith(_GEOJSON_SUFFIXES)
    ):
        path = Path(region)
        if not path.is_file():
            raise ValueError(f"The GeoJSON file of `region=` ({str(region)!r}) doesn't exist.")
        if shapely is None:
            return Region("geometry", region, unread=("geojson", path.read_text()))
        return Region("geometry", region, geometry=_geojson_geometry(path.read_text(), region))

    if isinstance(region, str):
        text = region.strip()
        if _COUNTRY_CODE.match(text):
            return Region("country", region, code=_country_code(region))
        if text.startswith("{"):
            if shapely is None:
                return Region("geometry", region, unread=("geojson", text))
            return Region("geometry", region, geometry=_geojson_geometry(text, "region"))
        if not re.match(r"^[A-Za-z]+\s*(Z|M|ZM)?\s*(\(|EMPTY)", text, re.IGNORECASE):
            raise ValueError(
                f"`region=` ({_short(region)!r}) can't be read: it isn't a country code (two "
                "letters, like `CA`), the path of a GeoJSON file, GeoJSON text, or WKT."
            )
        if shapely is None:
            return Region("geometry", region, unread=("wkt", text))
        return Region("geometry", region, geometry=_wkt_geometry(text))

    if isinstance(region, dict):
        text = json.dumps(region)
        if shapely is None:
            return Region("geometry", region, unread=("geojson", text))
        return Region("geometry", region, geometry=_geojson_geometry(text, "region"))

    if type(region).__module__.startswith("shapely"):
        return Region("geometry", region, geometry=_checked_region(region))

    if _is_table(region):
        import narwhals as nw

        from pointblank._geo import column_crs

        crs = column_crs(region, _table_geometry_column(nw.from_native(region)))
        out = Region("table", None, table_name=_table_name(region), crs=crs)
        if shapely is None:
            out._unread = ("table", region)
        else:
            _read_table_region(out, region)
        return out

    raise TypeError(
        "`region=` must be a bounding box `(xmin, ymin, xmax, ymax)`, a country code, WKT, "
        f"GeoJSON, a shapely geometry, or a table of polygons, not {type(region).__name__}."
    )


def _country_code(value: str) -> str:
    code = value.strip().upper()
    if not _COUNTRY_CODE.match(code) or code not in country_codes():
        raise ValueError(
            f"`region=` ({value!r}) isn't the ISO 3166-1 alpha-2 code of a country with "
            "bundled boundaries. Give a bounding box, WKT, GeoJSON, a shapely geometry or "
            "a table of polygons for other regions."
        )
    return code


def _countries_region(region: Any) -> Region:
    """A region of the countries of a list of country codes (e.g., `["CA", "US"]`)."""
    values = list(region)
    if not all(isinstance(value, str) for value in values):
        raise ValueError(
            "A list of countries in `region=` must have only country codes (e.g., "
            f'`["CA", "US"]`), and a bounding box only numbers, not {region!r}.'
        )
    # (a country given twice is kept once, in the order given)
    codes = tuple(dict.fromkeys(_country_code(value) for value in values))
    return Region("country", region, codes=codes)


def _short(text: str, limit: int = 40) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _bbox_region(region: Any) -> Region:
    values = list(region)
    if len(values) != 4 or not all(
        isinstance(v, numbers.Real) and not isinstance(v, bool) for v in values
    ):
        raise ValueError(
            "A bounding box in `region=` must be four numbers, `(xmin, ymin, xmax, ymax)`, not "
            f"{region!r}."
        )
    xmin, ymin, xmax, ymax = (float(v) for v in values)
    if not all(math.isfinite(v) for v in (xmin, ymin, xmax, ymax)):
        raise ValueError(f"The bounding box in `region=` ({region!r}) must be finite numbers.")
    if ymin > ymax:
        raise ValueError(
            f"The bounding box in `region=` ({region!r}) has `ymin` greater than `ymax`: it's "
            "`(xmin, ymin, xmax, ymax)`. (An `xmin` greater than `xmax` is a box that crosses "
            "the antimeridian.)"
        )
    return Region("bbox", region, bbox=(xmin, ymin, xmax, ymax))


def _wkt_geometry(text: str) -> Any:
    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    try:
        geometry = shapely.from_wkt(text)
    except Exception as e:
        raise ValueError(f"`region=` can't be read as WKT ({str(e).splitlines()[0]}).") from None
    return _checked_region(geometry)


def _geojson_geometry(text: str, source: Any) -> Any:
    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    try:
        geometry = shapely.from_geojson(text)
    except Exception as e:
        raise ValueError(
            f"`region=` ({_short(str(source))!r}) can't be read as GeoJSON "
            f"({str(e).splitlines()[0]})."
        ) from None
    if geometry.geom_type == "GeometryCollection":
        # (a FeatureCollection): the union of its polygons
        parts = [part for part in shapely.get_parts(geometry) if _is_polygonal(part)]
        if parts:
            geometry = shapely.union_all(parts)
    return _checked_region(geometry)


def _is_polygonal(geometry: Any) -> bool:
    return geometry.geom_type in ("Polygon", "MultiPolygon")


def _checked_region(geometry: Any) -> Any:
    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    if geometry is None or not hasattr(geometry, "geom_type"):
        raise TypeError(f"`region=` must be a shapely geometry, not {type(geometry).__name__}.")
    if not _is_polygonal(geometry):
        raise ValueError(
            f"`region=` must be a polygon or a multipolygon, not a {geometry.geom_type}."
        )
    if geometry.is_empty:
        raise ValueError("`region=` is an empty polygon.")
    if not shapely.is_valid(geometry):
        raise ValueError(
            f"`region=` isn't a valid polygon ({shapely.is_valid_reason(geometry)}); fix it "
            "first, e.g., with `shapely.make_valid()`."
        )
    return geometry


def _is_table(value: Any) -> bool:
    import narwhals as nw

    try:
        nw.from_native(value)
    except TypeError:
        return False
    return True


def _table_name(tbl: Any) -> str | None:
    get_name = getattr(tbl, "get_name", None)
    if type(tbl).__module__.startswith("ibis") and callable(get_name):
        try:
            name = get_name()
        except Exception:
            return None
        return None if name.startswith("ibis_") else name
    return None


def _table_geometry_column(nw_tbl: Any) -> str:
    """The geometry column of a table region: its active geometry, or else its only one."""
    from pointblank._geo import _native_kind

    native = nw_tbl.to_native()
    active = getattr(native, "_geometry_column_name", None)
    if isinstance(active, str) and active in native.columns:
        return active
    names = [
        name
        for name in nw_tbl.collect_schema().names()
        if _native_kind(nw_tbl, name) not in (None, "text")
    ]
    if len(names) != 1:
        found = "no geometry column" if not names else f"{len(names)} geometry columns"
        raise ValueError(
            f"A table in `region=` must have one geometry column, and this one has {found}."
        )
    return names[0]


def _table_values(tbl: Any) -> tuple[list[Any], str]:
    """The geometry values of a table region (as `_geo._eager_values()` gives them)."""
    import narwhals as nw

    from pointblank._geo import SQL, _eager_values, _native_kind

    nw_tbl = nw.from_native(tbl)
    column = _table_geometry_column(nw_tbl)
    kind = _native_kind(nw_tbl, column)
    if kind == SQL:
        import ibis
        import ibis.expr.datatypes as dt

        @ibis.udf.scalar.builtin(name="ST_AsWKB", signature=((dt.geometry,), dt.binary))
        def as_wkb(geometry): ...  # pragma: no cover

        native = nw_tbl.to_native()
        frame = native.select(**{column: as_wkb(native[column])}).to_pyarrow()
        return frame.column(column).to_pylist(), "wkb"
    if isinstance(nw_tbl, nw.LazyFrame):
        nw_tbl = nw_tbl.select(column).collect()
    assert kind is not None
    return _eager_values(nw_tbl, column, kind), kind


def _read_table_region(region: Region, tbl: Any) -> None:
    import numpy as np

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    from pointblank._geo import decode

    values, kind = _table_values(tbl)
    geometries = decode(values, kind, shapely).values
    present = np.array([g is not None for g in geometries], dtype=bool)
    present_geometries = geometries[present]
    empty = shapely.is_empty(present_geometries)
    polygonal = np.isin(shapely.get_type_id(present_geometries), [3, 6])  # Polygon, MultiPolygon
    valid = shapely.is_valid(present_geometries)
    excluded = {
        "empty": int(empty.sum()),
        "not_polygonal": int((~empty & ~polygonal).sum()),
        "invalid": int((~empty & polygonal & ~valid).sum()),
    }
    kept = present_geometries[~empty & polygonal & valid]
    if not len(kept):
        raise ValueError("The table in `region=` has no valid polygons.")
    region.excluded = {reason: n for reason, n in excluded.items() if n}
    region.n_polygons = len(kept)
    region._geometry = shapely.union_all(kept)


def _read_unread(region: Region) -> None:
    """Read a region that was given when shapely wasn't installed."""
    how, source = region._unread
    if how == "wkt":
        region._geometry = _wkt_geometry(source)
    elif how == "geojson":
        region._geometry = _geojson_geometry(source, region.source)
    else:
        _read_table_region(region, source)
    region._unread = None


# ---------------------------------------------------------------------------------------------
# Grid cells for a database
# ---------------------------------------------------------------------------------------------


def grid_step(bounds: tuple[float, float, float, float]) -> float:
    """
    The side of a region's grid cells: a power of 2 (so that the cells' edges and the keys of the
    points are exact), with about `GRID_CELLS` cells along the longer side of its bounding box.
    """
    xmin, ymin, xmax, ymax = bounds
    size = max(xmax - xmin, ymax - ymin, 1e-9)
    return float(2.0 ** round(math.log2(size / GRID_CELLS)))


def grid_cells(geometry: Any) -> dict[str, Any]:
    """
    The cells of a region for a database: `step` is their side (`None` if the region is small
    enough to check whole), and `cells` is a PyArrow table with the integer keys of each cell
    (`pb_cx_` and `pb_cy_`, its lower-left corner divided by the step), whether the cell is in the
    region's interior (`pb_full_`), and, for the cells on the region's edge, the WKB of the part
    of the region in the cell (`pb_piece_`) and of the part of its boundary (`pb_edge_`).

    The first row is the whole region, with both keys `WHOLE_REGION_KEY`, for the geometries that
    span more than one cell (and every geometry if `step` is `None`).

    A geometry in a cell is covered by the region if it's covered by the cell's piece, and within
    it if it's also not covered by the cell's part of the boundary.
    """
    import numpy as np
    import pyarrow as pa

    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    boundary = shapely.boundary(geometry)
    keys_x, keys_y = [WHOLE_REGION_KEY], [WHOLE_REGION_KEY]
    full, pieces, edges = [False], [shapely.to_wkb(geometry)], [shapely.to_wkb(boundary)]
    step = None

    if shapely.get_num_coordinates(geometry) > GRID_MIN_POINTS:
        step = grid_step(geometry.bounds)
        xmin, ymin, xmax, ymax = geometry.bounds
        ix = np.arange(math.floor(xmin / step), math.floor(xmax / step) + 1)
        iy = np.arange(math.floor(ymin / step), math.floor(ymax / step) + 1)
        gx, gy = (a.reshape(-1) for a in np.meshgrid(ix, iy))
        cells = shapely.box(gx * step, gy * step, (gx + 1) * step, (gy + 1) * step)
        shapely.prepare(geometry)
        is_full = shapely.contains_properly(geometry, cells)
        on_edge = ~is_full & shapely.intersects(geometry, cells)
        keys_x += [*gx[is_full].tolist(), *gx[on_edge].tolist()]
        keys_y += [*gy[is_full].tolist(), *gy[on_edge].tolist()]
        n_full = int(is_full.sum())
        full += [True] * n_full + [False] * int(on_edge.sum())
        pieces += [None] * n_full + list(
            shapely.to_wkb(shapely.intersection(geometry, cells[on_edge]))
        )
        edges += [None] * n_full + list(
            shapely.to_wkb(shapely.intersection(boundary, cells[on_edge]))
        )

    table = pa.table(
        {
            "pb_cx_": pa.array(keys_x, pa.int64()),
            "pb_cy_": pa.array(keys_y, pa.int64()),
            "pb_full_": pa.array(full, pa.bool_()),
            "pb_piece_": pa.array(pieces, pa.binary()),
            "pb_edge_": pa.array(edges, pa.binary()),
        }
    )
    return {"step": step, "cells": table}
