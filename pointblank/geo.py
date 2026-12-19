"""
Helpers for the geospatial validation methods.

`point()` makes a point from two numeric columns, for the `columns=` argument of
[`Validate.col_vals_geo_valid()`](`pointblank.Validate.col_vals_geo_valid`) and
[`Validate.col_vals_geo_in_region()`](`pointblank.Validate.col_vals_geo_in_region`). `area()`,
`length()`, `n_points()`, `x()`, `y()`, `inscribed_radius()`, and `clearance()` make a measure of
each geometry of a column, for the `columns=` argument of the comparison methods (e.g.,
[`Validate.col_vals_gt()`](`pointblank.Validate.col_vals_gt`)).
"""

from __future__ import annotations

import json
from typing import Any, ClassVar

from pointblank._nested import ListColumn

__all__ = ["point", "area", "length", "n_points", "x", "y", "inscribed_radius", "clearance"]


class GeoPoint:
    """
    A point made from a longitude and a latitude column (see `point()`), in WGS 84.

    It's an object rather than a string so that it's checked when it's made, can be compared and
    pickled, and is written out exactly (as `pb.geo.point(lon="lon", lat="lat")`) by `to_code()`,
    `to_yaml()`, step keys, and results files. In the report, it's shown as `point(lon, lat)`.
    """

    __slots__ = ("lon", "lat")

    def __init__(self, lon: str, lat: str) -> None:
        for name, param in ((lon, "lon"), (lat, "lat")):
            if not isinstance(name, str) or not name:
                raise ValueError(
                    f"`{param}=` in `pb.geo.point()` must be the name of a numeric column (or a "
                    f"path to a field of a struct column), not {name!r}."
                )
        if lon == lat:
            raise ValueError(
                f"`lon=` and `lat=` in `pb.geo.point()` are the same column ({lon!r})."
            )
        self.lon = lon
        self.lat = lat

    @property
    def columns(self) -> list[str]:
        return [self.lon, self.lat]

    def _to_code(self) -> str:
        # (JSON strings are Python strings, and the declarative YAML subset reads them too)
        return (
            f"pb.geo.point(lon={json.dumps(self.lon, ensure_ascii=False)}, "
            f"lat={json.dumps(self.lat, ensure_ascii=False)})"
        )

    def __repr__(self) -> str:
        return self._to_code()

    def __str__(self) -> str:
        return f"point({self.lon}, {self.lat})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, GeoPoint) and (other.lon, other.lat) == (self.lon, self.lat)

    def __hash__(self) -> int:
        return hash((GeoPoint, self.lon, self.lat))

    def __getstate__(self) -> tuple[Any, ...]:
        return (self.lon, self.lat)

    def __setstate__(self, state: tuple[Any, ...]) -> None:
        self.lon, self.lat = state


def point(*, lon: str, lat: str) -> GeoPoint:
    """
    Make a point from a longitude and a latitude column, as the column of a validation step.

    Most location data is two numeric columns, a longitude and a latitude. Given to the
    `columns=` argument of
    [`Validate.col_vals_geo_valid()`](`pointblank.Validate.col_vals_geo_valid`) or
    [`Validate.col_vals_geo_in_region()`](`pointblank.Validate.col_vals_geo_in_region`),
    `pb.geo.point(lon="lon", lat="lat")` makes the step check each row's point: whether its
    coordinates are in range and not at (0, 0), or whether it's inside a region. The coordinates
    are in degrees of WGS 84 (EPSG:4326), as from a GPS.

    The arguments are keyword-only, since swapping the latitude and the longitude is the very
    mistake that these checks are often meant to catch. A row with either value missing is a
    missing point, so it passes or fails as `na_pass=` says.

    The checks of points are comparisons that run on every backend (including databases, through
    Ibis), and need nothing installed, except a region that's a polygon (such as a country), which
    needs shapely (`pip install "pointblank[geo]"`), or a database with spatial functions.

    The step is shown as `point(lon, lat)` in the reports. Either column can be a field of a struct
    column, given by its path (e.g., `"location.lon"`).

    Parameters
    ----------
    lon
        The name of the column of longitudes (from -180 to 180).
    lat
        The name of the column of latitudes (from -90 to 90).

    Returns
    -------
    GeoPoint
        The point, for the `columns=` argument of a geospatial validation method.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_header=False, report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Here's a table of depots with their coordinates, one of them at (0, 0) and one with a latitude
    of 91:

    ```{python}
    import pointblank as pb
    import polars as pl

    depots = pl.DataFrame(
        {
            "depot": ["Toronto", "Ottawa", "Unknown", "Typo"],
            "lon": [-79.38, -75.70, 0.0, -73.57],
            "lat": [43.65, 45.42, 0.0, 91.0],
        }
    )
    ```

    Let's check that each depot's point is valid:

    ```{python}
    validation = (
        pb.Validate(data=depots)
        .col_vals_geo_valid(columns=pb.geo.point(lon="lon", lat="lat"))
        .interrogate()
    )

    validation
    ```

    The point at (0, 0) and the point with a latitude of 91 failed, and the step's note says why.
    """
    return GeoPoint(lon=lon, lat=lat)


class GeoMeasure(ListColumn):
    """
    A measure of each geometry of a column (see `area()`, `length()`, `n_points()`, `x()`, `y()`,
    `inscribed_radius()`, and `clearance()`), which a step checks as a numeric column.

    It's a `ListColumn`, like `pb.list_len()`, so that the methods that take a computed column
    take it too. It's written out as `pb.geo.area("geometry")`, and shown as `area(geometry)` in
    the report (or `area(geometry, geodesic)` for a geodesic area or length).
    """

    __slots__ = ("format", "geodesic")

    # The measure (e.g., `area`)
    _measure: ClassVar[str]

    def __init__(self, column: str, format: str | None = None, geodesic: bool = False) -> None:
        if not isinstance(column, str) or not column:
            raise ValueError(
                f"`pb.{self._name}()` needs the name of a geometry column, not {column!r}."
            )
        if format is not None and format not in ("wkt", "wkb"):
            raise ValueError(
                f'`format=` in `pb.{self._name}()` must be None, "wkt", or "wkb", not {format!r}.'
            )
        if not isinstance(geodesic, bool):
            raise ValueError(
                f"`geodesic=` in `pb.{self._name}()` must be True or False, not {geodesic!r}."
            )
        self.column = column
        self.format = format
        self.geodesic = geodesic

    def _args(self) -> tuple[Any, ...]:
        return (self.column, self.format, self.geodesic)

    def _code_args(self) -> list[str]:
        args = [json.dumps(self.column, ensure_ascii=False)]
        if self.format is not None:
            args.append(f'format="{self.format}"')
        if self.geodesic:
            args.append("geodesic=True")
        return args

    def __str__(self) -> str:
        if self.geodesic:
            return f"{self._measure}({self.column}, geodesic)"
        return f"{self._measure}({self.column})"

    def __setstate__(self, state: tuple[Any, ...]) -> None:
        # (a measure pickled before `geodesic=` has only a column and a format)
        self.column, self.format, *geodesic = state
        self.geodesic = bool(geodesic and geodesic[0])


class GeoArea(GeoMeasure):
    """The area of each geometry (see `area()`)."""

    __slots__ = ()
    _name = "geo.area"
    _measure = "area"


class GeoLength(GeoMeasure):
    """The length of each geometry (see `length()`)."""

    __slots__ = ()
    _name = "geo.length"
    _measure = "length"


class GeoNPoints(GeoMeasure):
    """The number of points of each geometry (see `n_points()`)."""

    __slots__ = ()
    _name = "geo.n_points"
    _measure = "n_points"


class GeoX(GeoMeasure):
    """The x coordinate of each point (see `x()`)."""

    __slots__ = ()
    _name = "geo.x"
    _measure = "x"


class GeoY(GeoMeasure):
    """The y coordinate of each point (see `y()`)."""

    __slots__ = ()
    _name = "geo.y"
    _measure = "y"


class GeoInscribedRadius(GeoMeasure):
    """The radius of the largest circle inside each polygon (see `inscribed_radius()`)."""

    __slots__ = ()
    _name = "geo.inscribed_radius"
    _measure = "inscribed_radius"


class GeoClearance(GeoMeasure):
    """The minimum clearance of each geometry (see `clearance()`)."""

    __slots__ = ()
    _name = "geo.clearance"
    _measure = "clearance"


def area(column: str, *, format: str | None = None, geodesic: bool = False) -> GeoArea:
    """
    Get the area of each geometry of a column, as the column of a validation step.

    Given to the `columns=` argument of a comparison method (e.g.,
    [`Validate.col_vals_gt()`](`pointblank.Validate.col_vals_gt`) or
    [`Validate.col_vals_between()`](`pointblank.Validate.col_vals_between`)),
    `pb.geo.area("geometry")` makes the step check the area of each row's geometry: that every
    parcel has some area, say, or that none is implausibly large. A point or a line has an area of
    0.

    The area is in the units of the column's CRS, squared: square metres for most projected CRSs,
    but square degrees for a geographic one (such as WGS 84), which aren't the same size
    everywhere. The step's note says so when the CRS is geographic. For areas in square metres,
    project the geometries first (e.g., with `to_crs()` in a `pre=` function), or use
    `geodesic=True`.

    With `geodesic=True`, the area of geometries in longitude and latitude is measured on the
    ellipsoid of their CRS, in square metres, with each edge taken as the shortest path between
    its two points (a geodesic). A column with no CRS is taken to be in WGS 84, and the step's note
    says so; a column in a projected CRS is an error. A geometry with a coordinate out of the range
    of longitudes and latitudes has no area. Geodesic areas are measured with pyproj in memory, and
    by the database for a DuckDB table (on the WGS 84 ellipsoid) or a PostGIS one (as a
    `geography`).

    The measure is computed from the geometries of the column when the step is interrogated, and
    the step checks it as a numeric column. A missing geometry has no measure, and neither does an
    empty one or one that can't be decoded: they pass or fail as `na_pass=` says, and the step's
    note says how many there were. Geometry columns in memory are measured with shapely
    (`pip install "pointblank[geo]"`), and the geometry column of a DuckDB or PostGIS table in the
    database.

    The step is shown as `area(geometry)` in the reports, or `area(geometry, geodesic)`.

    Parameters
    ----------
    column
        The name of the geometry column: a GeoPandas `GeoSeries`, a column of WKB (binary) or
        GeoArrow values, a column of WKT text (with `format="wkt"`), or the spatial type of a
        DuckDB or PostGIS table.
    format
        How the geometries of a column of text or binary values are written: `"wkt"` for text
        (which is required, since a text column isn't taken to hold geometries otherwise) or
        `"wkb"` for binary values. The default, `None`, finds the format from the column's type.
    geodesic
        Whether to measure the area on the ellipsoid, in square metres, for geometries in
        longitude and latitude. The default, `False`, gives it in the units of the column's CRS.

    Returns
    -------
    GeoArea
        The areas, for the `columns=` argument of a comparison method.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_header=False, report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Here's a table of parcels, with their outlines as WKT text in metres. One of them is a
    sliver, with almost no area:

    ```{python}
    import pointblank as pb
    import polars as pl

    parcels = pl.DataFrame(
        {
            "parcel": ["A", "B", "C"],
            "outline": [
                "POLYGON ((0 0, 40 0, 40 25, 0 25, 0 0))",
                "POLYGON ((40 0, 70 0, 70 30, 40 30, 40 0))",
                "POLYGON ((0 25, 40 25, 40 25.1, 0 25.1, 0 25))",
            ],
        }
    )
    ```

    Let's check that each parcel has an area of at least 100 square metres:

    ```{python}
    validation = (
        pb.Validate(data=parcels)
        .col_vals_ge(columns=pb.geo.area("outline", format="wkt"), value=100)
        .interrogate()
    )

    validation
    ```

    The sliver, with an area of 4 square metres, is the one row that fails.

    Fields mapped from a GPS are in longitude and latitude, where a square degree isn't a fixed
    area. Here are three fields near Cambridge, England:

    ```{python}
    fields = pl.DataFrame(
        {
            "field": ["Long Meadow", "Brook Field", "Paddock"],
            "outline": [
                "POLYGON ((0.1 52.2, 0.103 52.2, 0.103 52.202, 0.1 52.202, 0.1 52.2))",
                "POLYGON ((0.103 52.2, 0.106 52.2, 0.106 52.201, 0.103 52.201, 0.103 52.2))",
                "POLYGON ((0.106 52.2, 0.107 52.2, 0.107 52.201, 0.106 52.201, 0.106 52.2))",
            ],
        }
    )
    ```

    With `geodesic=True`, their areas are in square metres. Let's check that each field is at
    least a hectare (10,000 square metres):

    ```{python}
    validation = (
        pb.Validate(data=fields)
        .col_vals_ge(
            columns=pb.geo.area("outline", format="wkt", geodesic=True), value=10_000
        )
        .interrogate()
    )

    validation
    ```

    The paddock, at about 7,600 square metres, fails. The outlines are WKT text with no CRS, so
    the step's note says that they were taken to be in WGS 84.
    """
    return GeoArea(column, format=format, geodesic=geodesic)


def length(column: str, *, format: str | None = None, geodesic: bool = False) -> GeoLength:
    """
    Get the length of each geometry of a column, as the column of a validation step.

    Given to the `columns=` argument of a comparison method (e.g.,
    [`Validate.col_vals_between()`](`pointblank.Validate.col_vals_between`)),
    `pb.geo.length("route")` makes the step check the length of each row's geometry: that no road
    segment is longer than it can be, say. The length of a polygon is its perimeter, and a point
    has a length of 0 (as shapely has it, and as `ST_Length()` and `ST_Perimeter()` together give
    in a database).

    The length is in the units of the column's CRS: metres for most projected CRSs, but degrees
    for a geographic one (such as WGS 84), which aren't the same length everywhere. The step's note
    says so when the CRS is geographic. For lengths in metres, project the geometries first (e.g.,
    with `to_crs()` in a `pre=` function), or use `geodesic=True`.

    With `geodesic=True`, the length of geometries in longitude and latitude is measured on the
    ellipsoid of their CRS, in metres, with each segment taken as the shortest path between its
    two points (a geodesic). A column with no CRS is taken to be in WGS 84, and the step's note
    says so; a column in a projected CRS is an error. A geometry with a coordinate out of the range
    of longitudes and latitudes has no length. Geodesic lengths are measured with pyproj in memory,
    and by the database for a DuckDB table (on the WGS 84 ellipsoid) or a PostGIS one (as a
    `geography`).

    The measure is computed from the geometries of the column when the step is interrogated, and
    the step checks it as a numeric column. A missing geometry has no measure, and neither does an
    empty one or one that can't be decoded: they pass or fail as `na_pass=` says, and the step's
    note says how many there were. Geometry columns in memory are measured with shapely
    (`pip install "pointblank[geo]"`), and the geometry column of a DuckDB or PostGIS table in the
    database.

    The step is shown as `length(route)` in the reports, or `length(route, geodesic)`.

    Parameters
    ----------
    column
        The name of the geometry column: a GeoPandas `GeoSeries`, a column of WKB (binary) or
        GeoArrow values, a column of WKT text (with `format="wkt"`), or the spatial type of a
        DuckDB or PostGIS table.
    format
        How the geometries of a column of text or binary values are written: `"wkt"` for text
        (which is required, since a text column isn't taken to hold geometries otherwise) or
        `"wkb"` for binary values. The default, `None`, finds the format from the column's type.
    geodesic
        Whether to measure the length on the ellipsoid, in metres, for geometries in longitude and
        latitude. The default, `False`, gives it in the units of the column's CRS.

    Returns
    -------
    GeoLength
        The lengths, for the `columns=` argument of a comparison method.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_header=False, report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Here's a table of road segments, with their routes as WKT text in metres:

    ```{python}
    import pointblank as pb
    import polars as pl

    roads = pl.DataFrame(
        {
            "segment": [1, 2, 3],
            "route": [
                "LINESTRING (0 0, 300 400)",
                "LINESTRING (300 400, 300 900, 600 900)",
                "LINESTRING (600 900, 600 900.5)",
            ],
        }
    )
    ```

    Let's check that each segment is between 1 and 1,000 metres long:

    ```{python}
    validation = (
        pb.Validate(data=roads)
        .col_vals_between(columns=pb.geo.length("route", format="wkt"), left=1, right=1000)
        .interrogate()
    )

    validation
    ```

    The first segment is 500 metres long and the second 800, but the last, at half a metre, is
    too short.

    Routes recorded by a GPS are in longitude and latitude. Here are three stages of a walk in
    the Lake District, as a GeoPandas `GeoDataFrame` in WGS 84:

    ```{python}
    import geopandas as gpd
    import shapely

    stages = gpd.GeoDataFrame(
        {
            "stage": [1, 2, 3],
            "route": [
                shapely.LineString([(-3.21, 54.45), (-3.20, 54.46), (-3.18, 54.47)]),
                shapely.LineString([(-3.18, 54.47), (-3.05, 54.55), (-2.95, 54.60)]),
                shapely.LineString([(-2.95, 54.60), (-2.95, 54.601)]),
            ],
        },
        geometry="route",
        crs="EPSG:4326",
    )
    ```

    With `geodesic=True`, their lengths are in metres. Let's check that no stage is longer than
    10 km:

    ```{python}
    validation = (
        pb.Validate(data=stages)
        .col_vals_le(columns=pb.geo.length("route", geodesic=True), value=10_000)
        .interrogate()
    )

    validation
    ```

    The second stage, at about 20.8 km, fails. The first is about 3 km long, and the last about
    110 metres.
    """
    return GeoLength(column, format=format, geodesic=geodesic)


def n_points(column: str, *, format: str | None = None) -> GeoNPoints:
    """
    Get the number of points of each geometry of a column, as the column of a validation step.

    Given to the `columns=` argument of a comparison method (e.g.,
    [`Validate.col_vals_le()`](`pointblank.Validate.col_vals_le`)), `pb.geo.n_points("outline")`
    makes the step check the number of points (vertices) of each row's geometry: that no outline
    is too detailed to draw quickly, say, or that a route has at least two points. The points are
    counted as shapely's `get_num_coordinates()` and the database's `ST_NPoints()` count them, so
    the point that closes a ring is counted (a square has 5).

    The measure is computed from the geometries of the column when the step is interrogated, and
    the step checks it as a numeric column. A missing geometry has no measure, and neither does an
    empty one or one that can't be decoded: they pass or fail as `na_pass=` says, and the step's
    note says how many there were. Geometry columns in memory are measured with shapely
    (`pip install "pointblank[geo]"`), and the geometry column of a DuckDB or PostGIS table in the
    database.

    The step is shown as `n_points(outline)` in the reports.

    Parameters
    ----------
    column
        The name of the geometry column: a GeoPandas `GeoSeries`, a column of WKB (binary) or
        GeoArrow values, a column of WKT text (with `format="wkt"`), or the spatial type of a
        DuckDB or PostGIS table.
    format
        How the geometries of a column of text or binary values are written: `"wkt"` for text
        (which is required, since a text column isn't taken to hold geometries otherwise) or
        `"wkb"` for binary values. The default, `None`, finds the format from the column's type.

    Returns
    -------
    GeoNPoints
        The numbers of points, for the `columns=` argument of a comparison method.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_header=False, report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Here's a table of zones, with their outlines as WKT text:

    ```{python}
    import pointblank as pb
    import polars as pl

    zones = pl.DataFrame(
        {
            "zone": ["north", "south"],
            "outline": [
                "POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0))",
                "POLYGON ((0 -4, 1 -5, 2 -4.5, 3 -5, 4 -4, 4 0, 0 0, 0 -4))",
            ],
        }
    )
    ```

    Let's check that no outline has more than 6 points:

    ```{python}
    validation = (
        pb.Validate(data=zones)
        .col_vals_le(columns=pb.geo.n_points("outline", format="wkt"), value=6)
        .interrogate()
    )

    validation
    ```

    The north zone's square has 5 points (with the one that closes it), and passes, while the
    south zone's outline has 8, and fails.
    """
    return GeoNPoints(column, format=format)


def x(column: str, *, format: str | None = None) -> GeoX:
    """
    Get the x coordinate (the longitude) of each point of a column, as the column of a validation
    step.

    Given to the `columns=` argument of a comparison method (e.g.,
    [`Validate.col_vals_between()`](`pointblank.Validate.col_vals_between`)), `pb.geo.x("site")`
    makes the step check the x coordinate of each row's point, which in a geographic CRS (such as
    WGS 84) is its longitude. A geometry that isn't a point has no x coordinate, so it passes or
    fails as `na_pass=` says, and the step's note says how many there were.

    For the points of two numeric columns, check the longitude column itself. To check that points
    are in an area, [`Validate.col_vals_geo_in_region()`](`pointblank.Validate.col_vals_geo_in_region`)
    checks both coordinates at once, and says which points have them swapped.

    The measure is computed from the geometries of the column when the step is interrogated, and
    the step checks it as a numeric column. A missing geometry has no measure, and neither does an
    empty one or one that can't be decoded: they pass or fail as `na_pass=` says, and the step's
    note says how many there were. Geometry columns in memory are measured with shapely
    (`pip install "pointblank[geo]"`), and the geometry column of a DuckDB or PostGIS table in the
    database.

    The step is shown as `x(site)` in the reports.

    Parameters
    ----------
    column
        The name of the geometry column: a GeoPandas `GeoSeries`, a column of WKB (binary) or
        GeoArrow values, a column of WKT text (with `format="wkt"`), or the spatial type of a
        DuckDB or PostGIS table.
    format
        How the geometries of a column of text or binary values are written: `"wkt"` for text
        (which is required, since a text column isn't taken to hold geometries otherwise) or
        `"wkb"` for binary values. The default, `None`, finds the format from the column's type.

    Returns
    -------
    GeoX
        The x coordinates, for the `columns=` argument of a comparison method.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_header=False, report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Here's a table of weather stations, with their sites as WKT points of longitude and latitude:

    ```{python}
    import pointblank as pb
    import polars as pl

    stations = pl.DataFrame(
        {
            "station": ["Oslo", "Bergen", "Tromsø"],
            "site": ["POINT (10.75 59.91)", "POINT (5.32 60.39)", "POINT (69.65 18.96)"],
        }
    )
    ```

    Let's check that each station's longitude is in Norway's range, from 4 to 32 degrees east:

    ```{python}
    validation = (
        pb.Validate(data=stations)
        .col_vals_between(columns=pb.geo.x("site", format="wkt"), left=4, right=32)
        .interrogate()
    )

    validation
    ```

    The Tromsø station fails, as its coordinates are in the wrong order.
    """
    return GeoX(column, format=format)


def y(column: str, *, format: str | None = None) -> GeoY:
    """
    Get the y coordinate (the latitude) of each point of a column, as the column of a validation
    step.

    Given to the `columns=` argument of a comparison method (e.g.,
    [`Validate.col_vals_between()`](`pointblank.Validate.col_vals_between`)), `pb.geo.y("site")`
    makes the step check the y coordinate of each row's point, which in a geographic CRS (such as
    WGS 84) is its latitude. A geometry that isn't a point has no y coordinate, so it passes or
    fails as `na_pass=` says, and the step's note says how many there were.

    For the points of two numeric columns, check the latitude column itself. To check that points
    are in an area, [`Validate.col_vals_geo_in_region()`](`pointblank.Validate.col_vals_geo_in_region`)
    checks both coordinates at once, and says which points have them swapped.

    The measure is computed from the geometries of the column when the step is interrogated, and
    the step checks it as a numeric column. A missing geometry has no measure, and neither does an
    empty one or one that can't be decoded: they pass or fail as `na_pass=` says, and the step's
    note says how many there were. Geometry columns in memory are measured with shapely
    (`pip install "pointblank[geo]"`), and the geometry column of a DuckDB or PostGIS table in the
    database.

    The step is shown as `y(site)` in the reports.

    Parameters
    ----------
    column
        The name of the geometry column: a GeoPandas `GeoSeries`, a column of WKB (binary) or
        GeoArrow values, a column of WKT text (with `format="wkt"`), or the spatial type of a
        DuckDB or PostGIS table.
    format
        How the geometries of a column of text or binary values are written: `"wkt"` for text
        (which is required, since a text column isn't taken to hold geometries otherwise) or
        `"wkb"` for binary values. The default, `None`, finds the format from the column's type.

    Returns
    -------
    GeoY
        The y coordinates, for the `columns=` argument of a comparison method.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_header=False, report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Here's a table of weather stations in Norway, with their sites as WKT points of longitude and
    latitude:

    ```{python}
    import pointblank as pb
    import polars as pl

    stations = pl.DataFrame(
        {
            "station": ["Oslo", "Bergen", "Tromsø"],
            "site": ["POINT (10.75 59.91)", "POINT (5.32 60.39)", "POINT (18.96 96.65)"],
        }
    )
    ```

    Let's check that each station's latitude is between 57 and 72 degrees north:

    ```{python}
    validation = (
        pb.Validate(data=stations)
        .col_vals_between(columns=pb.geo.y("site", format="wkt"), left=57, right=72)
        .interrogate()
    )

    validation
    ```

    The Tromsø station fails, with a latitude of 96.65 that's a typo for 69.65.
    """
    return GeoY(column, format=format)


def inscribed_radius(column: str, *, format: str | None = None) -> GeoInscribedRadius:
    """
    Get the radius of the largest circle inside each polygon of a column, as the column of a
    validation step.

    Given to the `columns=` argument of a comparison method (e.g.,
    [`Validate.col_vals_ge()`](`pointblank.Validate.col_vals_ge`)),
    `pb.geo.inscribed_radius("outline")` makes the step check how wide each row's polygon is at
    its widest: the radius of the largest circle that fits inside it. A sliver (a thin polygon
    left between two shapes that should meet) has a radius of half its width, however long it
    is, so a minimum radius finds slivers that a minimum area misses. The radius of a
    multipolygon is that of its widest part. A geometry that isn't a polygon or a multipolygon has
    no inscribed radius, so it passes or fails as `na_pass=` says, and the step's note says how
    many there were.

    The radius is found to within a thousandth of the width or height of the polygon's bounds
    (as shapely's `maximum_inscribed_circle()` and the database's `ST_MaximumInscribedCircle()`
    find it), so compare it with a minimum that isn't too close to the radius of a good polygon.
    It's in the units of the column's CRS: metres for most projected CRSs, but degrees for a
    geographic one (such as WGS 84), and the step's note says so. For radii in metres, project the
    geometries first (e.g., with `to_crs()` in a `pre=` function).

    The measure is computed from the geometries of the column when the step is interrogated, and
    the step checks it as a numeric column. A missing geometry has no measure, and neither does an
    empty one or one that can't be decoded: they pass or fail as `na_pass=` says, and the step's
    note says how many there were. Geometry columns in memory are measured with shapely
    (`pip install "pointblank[geo]"`), and the geometry column of a DuckDB or PostGIS table in the
    database (DuckDB 1.2, which has no `ST_MaximumInscribedCircle()`, has its distinct geometries
    measured with shapely).

    The step is shown as `inscribed_radius(outline)` in the reports.

    Parameters
    ----------
    column
        The name of the geometry column: a GeoPandas `GeoSeries`, a column of WKB (binary) or
        GeoArrow values, a column of WKT text (with `format="wkt"`), or the spatial type of a
        DuckDB or PostGIS table.
    format
        How the geometries of a column of text or binary values are written: `"wkt"` for text
        (which is required, since a text column isn't taken to hold geometries otherwise) or
        `"wkb"` for binary values. The default, `None`, finds the format from the column's type.

    Returns
    -------
    GeoInscribedRadius
        The inscribed radii, for the `columns=` argument of a comparison method.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_header=False, report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Here's a table of delivery zones, with their outlines as WKT text in metres. The third zone is
    a sliver, 200 metres long but only 1 metre wide, left where two zones should have met:

    ```{python}
    import pointblank as pb
    import polars as pl

    zones = pl.DataFrame(
        {
            "zone": ["north", "south", "gap"],
            "outline": [
                "POLYGON ((0 0, 100 0, 100 60, 0 60, 0 0))",
                "POLYGON ((100 0, 140 0, 140 40, 100 40, 100 0))",
                "POLYGON ((0 60, 200 60, 200 61, 0 61, 0 60))",
            ],
        }
    )
    ```

    Let's check that each zone is at least 10 metres wide, as an inscribed radius of at least 5
    metres:

    ```{python}
    validation = (
        pb.Validate(data=zones)
        .col_vals_ge(columns=pb.geo.inscribed_radius("outline", format="wkt"), value=5)
        .interrogate()
    )

    validation
    ```

    The north zone has a radius of 30 metres and the south zone 20, while the sliver, with a
    radius of half a metre, fails. Its area of 200 square metres would pass a check of a
    minimum area of 100.
    """
    return GeoInscribedRadius(column, format=format)


def clearance(column: str, *, format: str | None = None) -> GeoClearance:
    """
    Get the minimum clearance of each geometry of a column, as the column of a validation step.

    Given to the `columns=` argument of a comparison method (e.g.,
    [`Validate.col_vals_ge()`](`pointblank.Validate.col_vals_ge`)), `pb.geo.clearance("outline")`
    makes the step check the minimum clearance of each row's geometry: the smallest distance that
    a vertex can be moved before the geometry becomes invalid, which is about the shortest
    distance between a vertex and another vertex or edge that it isn't next to. Spikes (a vertex
    far out on a thin wedge), near-duplicate vertices, and slivers all give a small clearance,
    which a validity check doesn't catch, and which can make a geometry invalid once its
    coordinates are rounded (e.g., when it's written to a file with fewer decimals).

    A geometry of a single point has no clearance, so it passes or fails as `na_pass=` says, and
    the step's note says how many there were. The clearance is in the units of the column's CRS:
    metres for most projected CRSs, but degrees for a geographic one (such as WGS 84), and the
    step's note says so. For clearances in metres, project the geometries first (e.g., with
    `to_crs()` in a `pre=` function).

    The measure is computed from the geometries of the column when the step is interrogated, and
    the step checks it as a numeric column. A missing geometry has no measure, and neither does an
    empty one or one that can't be decoded: they pass or fail as `na_pass=` says, and the step's
    note says how many there were. Geometry columns in memory are measured with shapely
    (`pip install "pointblank[geo]"`), and the geometry column of a PostGIS table in the database
    (with `ST_MinimumClearance()`). DuckDB has no such function, so the distinct geometries of a
    DuckDB table are measured with shapely, and the measures joined back to the table.

    The step is shown as `clearance(outline)` in the reports.

    Parameters
    ----------
    column
        The name of the geometry column: a GeoPandas `GeoSeries`, a column of WKB (binary) or
        GeoArrow values, a column of WKT text (with `format="wkt"`), or the spatial type of a
        DuckDB or PostGIS table.
    format
        How the geometries of a column of text or binary values are written: `"wkt"` for text
        (which is required, since a text column isn't taken to hold geometries otherwise) or
        `"wkb"` for binary values. The default, `None`, finds the format from the column's type.

    Returns
    -------
    GeoClearance
        The minimum clearances, for the `columns=` argument of a comparison method.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_header=False, report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Here's a table of building footprints, with their outlines as WKT text in metres. The second
    has a spike, from a vertex digitized 10 metres out, and the third a vertex 1 millimetre from
    a corner:

    ```{python}
    import pointblank as pb
    import polars as pl

    buildings = pl.DataFrame(
        {
            "building": ["depot", "office", "shed"],
            "outline": [
                "POLYGON ((20 0, 30 0, 30 10, 20 10, 20 0))",
                "POLYGON ((0 0, 10 0, 10 10, 5.01 10, 5 20, 4.99 10, 0 10, 0 0))",
                "POLYGON ((40 0, 50 0, 50 0.001, 50 10, 40 10, 40 0))",
            ],
        }
    )
    ```

    Let's check that each footprint has a clearance of at least 10 centimetres:

    ```{python}
    validation = (
        pb.Validate(data=buildings)
        .col_vals_ge(columns=pb.geo.clearance("outline", format="wkt"), value=0.1)
        .interrogate()
    )

    validation
    ```

    The depot's square has a clearance of 10 metres and passes. The office's spike is 2
    centimetres wide at its base and the shed's extra vertex is 1 millimetre from the corner, so
    both fail, though each is a valid polygon.
    """
    return GeoClearance(column, format=format)
