"""
Helpers for the geospatial validation methods.

`point()` makes a point from two numeric columns, for the `columns=` argument of
[`Validate.col_vals_geo_valid()`](`pointblank.Validate.col_vals_geo_valid`) and
[`Validate.col_vals_geo_in_region()`](`pointblank.Validate.col_vals_geo_in_region`).
"""

from __future__ import annotations

import json
from typing import Any

__all__ = ["point"]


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
