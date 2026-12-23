"""
Geometry values for `geo_field()`: points, lines and polygons in longitude and latitude
(EPSG:4326), with 6 decimals, as WKT or WKB.

The geometries are valid by construction. A polygon is star-shaped around its centre: the angles
of its vertices go once around the centre, with gaps of less than half a turn between them. A line
is a monotone walk: each vertex is further along one direction than the one before. So neither
crosses itself. The parts of a multi-line or multipolygon are in disjoint discs along a line, so
they don't cross or overlap each other. `geo_field()` keeps the vertices far enough apart (see
`_GEO_MIN_EXTENT_PER_VERTEX`) that the rounding to 6 decimals doesn't change any of this.

A geometry's centre is drawn in the bounds of the row's city (with no `region=`), in a bounding
box, or in the polygons of a region (a part of the region drawn by its area, then a point of its
bounds until one is inside). A line or polygon that isn't inside its region, or that would cross
the antimeridian or a pole, is drawn again.
"""

from __future__ import annotations

import functools
import math
import random
from typing import TYPE_CHECKING, Any

from pointblank.field import _GEO_PART_SHARE, GEO_MULTI_PARTS

if TYPE_CHECKING:
    from pointblank._geo_region import Region
    from pointblank.field import GeoField

__all__ = ["generate_geometry", "parse_geo_region"]

# The number of tries to place a geometry inside its region
_MAX_TRIES = 1000

_DECIMALS = 6

# The kinds of `region=` of a geometry field (of `pointblank._geo_region.Region`)
_REGION_KINDS = ("bbox", "country", "land", "geometry")

# A list of the parts of a geometry, each a list of its lines or rings, each a list of points
Parts = list[list[list[tuple[float, float]]]]


def parse_geo_region(region: Any) -> Region:
    """Read the `region=` of a `geo_field()`, or raise a `ValueError` (or `TypeError`)."""
    from pointblank._geo_region import parse_region

    parsed = parse_region(region)
    if parsed.kind not in _REGION_KINDS:
        raise TypeError(
            "The `region=` of `geo_field()` must be a country code (or a list of them), "
            '`"land"`, a bounding box `(xmin, ymin, xmax, ymax)`, or a polygon (WKT, GeoJSON or a '
            "shapely geometry), not a table or a column."
        )
    return parsed


def _shapely(reason: str) -> Any:
    from pointblank._geo import GEO_INSTALL_HINT, _shapely_or_none

    shapely = _shapely_or_none()
    if shapely is None:
        raise ImportError(
            f"geo_field() needs shapely 2.1.1 or later for {reason}: install it with "
            f"{GEO_INSTALL_HINT}."
        )
    return shapely


@functools.lru_cache(maxsize=64)
def _region_parts(region: Region) -> tuple[Any, list[Any], list[float]]:
    """
    The prepared geometry of a region of countries or of a polygon (a country's boundary without
    its margin, so that a geometry inside it is inside the step's buffered boundary too), its
    prepared polygons, and their areas.
    """
    shapely = _shapely("a region= of countries or of a polygon")
    if region.kind in ("country", "land"):
        geometry = region.margin_geometry("geo_field")
    else:
        geometry = region.geometry("geo_field")
    parts = list(shapely.get_parts(geometry))
    for part in parts:
        shapely.prepare(part)
    return geometry, parts, [float(part.area) for part in parts]


def _round(value: float) -> float:
    # (adding 0.0 makes a rounded -0.0 a 0.0)
    return round(value, _DECIMALS) + 0.0


def _number_text(value: float) -> str:
    return f"{value:.{_DECIMALS}f}".rstrip("0").rstrip(".")


def _points_text(points: list[tuple[float, float]]) -> str:
    return ", ".join(f"{_number_text(x)} {_number_text(y)}" for x, y in points)


def _wkt(geom_type: str, parts: Parts) -> str:
    """The WKT of a geometry's parts."""
    if geom_type == "Point":
        return f"POINT ({_points_text(parts[0][0])})"
    if geom_type == "LineString":
        return f"LINESTRING ({_points_text(parts[0][0])})"
    if geom_type == "Polygon":
        return f"POLYGON (({_points_text(parts[0][0])}))"
    if geom_type == "MultiPoint":
        return f"MULTIPOINT ({', '.join(f'({_points_text(part[0])})' for part in parts)})"
    if geom_type == "MultiLineString":
        return f"MULTILINESTRING ({', '.join(f'({_points_text(part[0])})' for part in parts)})"
    return f"MULTIPOLYGON ({', '.join(f'(({_points_text(part[0])}))' for part in parts)})"


def _star_ring(
    cx: float, cy: float, extent: float, n: int, rng: random.Random
) -> list[tuple[float, float]]:
    """
    The closed ring of a polygon with `n` vertices, star-shaped around `(cx, cy)`: vertex `i` is
    at an angle of `(i + u) / n` of a turn (with `u` from 0 to 0.5, so the gaps are less than half a
    turn), and from a quarter to a half of `extent` away from the centre.
    """
    start = rng.uniform(0, 2 * math.pi)
    radius = extent / 2
    points = []
    for i in range(n):
        angle = start + 2 * math.pi * (i + rng.uniform(0, 0.5)) / n
        r = radius * rng.uniform(0.5, 1.0)
        points.append((_round(cx + r * math.cos(angle)), _round(cy + r * math.sin(angle))))
    return points + [points[0]]


def _walk(
    cx: float, cy: float, extent: float, n: int, rng: random.Random
) -> list[tuple[float, float]]:
    """
    A line of `n` vertices around `(cx, cy)` that goes steadily along a random direction (over
    0.8 of `extent`, with the vertices a little off the line), so it can't cross itself; it's
    within `0.45 * extent` of the centre.
    """
    angle = rng.uniform(0, 2 * math.pi)
    ux, uy = math.cos(angle), math.sin(angle)
    points = []
    for i in range(n):
        step = i + (rng.uniform(-0.25, 0.25) if 0 < i < n - 1 else 0.0)
        along = extent * (0.8 * step / (n - 1) - 0.4)
        off = extent * rng.uniform(-0.2, 0.2)
        points.append((_round(cx + along * ux - off * uy), _round(cy + along * uy + off * ux)))
    return points


def _parts(geom_type: str, cx: float, cy: float, field: GeoField, rng: random.Random) -> Parts:
    """The parts of a geometry of the field around `(cx, cy)`."""
    extent = field.extent
    if geom_type == "Point":
        return [[[(_round(cx), _round(cy))]]]
    if geom_type == "MultiPoint":
        parts: Parts = []
        for _ in range(rng.randint(*GEO_MULTI_PARTS)):
            angle = rng.uniform(0, 2 * math.pi)
            r = extent / 2 * math.sqrt(rng.random())
            parts.append([[(_round(cx + r * math.cos(angle)), _round(cy + r * math.sin(angle)))]])
        return parts

    # A line or polygon, or the parts of a multi-geometry along a random direction, each in a
    # disc of its share of the extent (with a gap between the discs)
    multi = geom_type.startswith("Multi")
    n_parts = rng.randint(*GEO_MULTI_PARTS) if multi else 1
    angle = rng.uniform(0, 2 * math.pi)
    spacing = extent / n_parts
    part_extent = _GEO_PART_SHARE * spacing if multi else extent
    low, high = field.vertex_range(geom_type)
    make = _star_ring if geom_type.endswith("Polygon") else _walk
    parts = []
    for i in range(n_parts):
        offset = (i - (n_parts - 1) / 2) * spacing
        px, py = cx + offset * math.cos(angle), cy + offset * math.sin(angle)
        parts.append([make(px, py, part_extent, rng.randint(low, high), rng)])
    return parts


def _points(parts: Parts) -> list[tuple[float, float]]:
    return [point for part in parts for line in part for point in line]


def _wrapped(parts: Parts) -> Parts | None:
    """
    The parts with their longitudes from -180 to 180 (moved by a turn if they're all past the
    antimeridian), or `None` for a geometry that crosses the antimeridian or is past a pole.
    """
    points = _points(parts)
    if any(abs(y) >= 90 for _, y in points):
        return None
    shift = 0.0
    if all(x > 180 for x, _ in points):
        shift = -360.0
    elif all(x < -180 for x, _ in points):
        shift = 360.0
    elif any(abs(x) > 180 for x, _ in points):
        return None
    if not shift:
        return parts
    return [[[(_round(x + shift), y) for x, y in line] for line in part] for part in parts]


def _in_box(parts: Parts, box: tuple[float, float, float, float]) -> bool:
    # (a geometry on the edge of a bounding box is inside it, as `col_vals_geo_in_region()` has it)
    xmin, ymin, xmax, ymax = box
    return all(xmin <= x <= xmax and ymin <= y <= ymax for x, y in _points(parts))


def _value(geom_type: str, parts: Parts, field: GeoField) -> str | bytes:
    text = _wkt(geom_type, parts)
    if field.format == "wkb":
        shapely = _shapely('format="wkb"')
        return shapely.to_wkb(shapely.from_wkt(text), byte_order=1)
    return text


def generate_geometry(
    field: GeoField, rng: random.Random, locale_gen: Any | None = None
) -> str | bytes:
    """
    A geometry of a `geo_field()`, as WKT or WKB. With no `region=`, it's in the bounds of the
    current location of `locale_gen` (the row's city).
    """
    geom_type = field._types[0] if len(field._types) == 1 else rng.choice(field._types)
    region = field._region
    if field.format == "wkb":
        _shapely('format="wkb"')

    if region is None or region.kind == "bbox":
        if region is None:
            box = (-180.0, -90.0, 180.0, 90.0)
            if locale_gen is not None:
                box = locale_gen.location_bounds()
        else:
            assert region.bbox is not None
            xmin, ymin, xmax, ymax = region.bbox
            # (a box that crosses the antimeridian goes on past 180)
            box = (xmin, ymin, xmax + 360 if xmin > xmax else xmax, ymax)
        for _ in range(_MAX_TRIES):
            cx, cy = rng.uniform(box[0], box[2]), rng.uniform(box[1], box[3])
            parts = _parts(geom_type, cx, cy, field, rng)
            if region is not None and not _in_box(parts, box):
                continue
            wrapped = _wrapped(parts)
            if wrapped is not None:
                return _value(geom_type, wrapped, field)
    else:
        shapely = _shapely("a region= of countries or of a polygon")
        geometry, polygons, areas = _region_parts(region)
        for _ in range(_MAX_TRIES):
            polygon = polygons[0] if len(polygons) == 1 else rng.choices(polygons, areas)[0]
            xmin, ymin, xmax, ymax = polygon.bounds
            cx, cy = rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)
            parts = _parts(geom_type, cx, cy, field, rng)
            if geom_type == "Point":
                x, y = parts[0][0][0]
                inside = bool(shapely.contains_xy(geometry, x, y))
            else:
                inside = bool(shapely.contains(geometry, shapely.from_wkt(_wkt(geom_type, parts))))
            if inside:
                return _value(geom_type, parts, field)

    where = "the bounds of the row's city" if region is None else f"region={region.label}"
    raise ValueError(
        f"geo_field() couldn't place a {geom_type} of size={field.extent} inside {where} in "
        f"{_MAX_TRIES} tries: use a smaller size= (or a larger region)."
    )
