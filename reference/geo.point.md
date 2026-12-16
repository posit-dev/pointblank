# geo.point()

Make a point from a longitude and a latitude column, as the column of a validation step.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/geo.py#L77-L151)

```python
geo.point(
    *,
    lon,
    lat,
)
```

Most location data is two numeric columns, a longitude and a latitude. Given to the
`columns=` argument of
[`Validate.col_vals_geo_valid()`](Validate.col_vals_geo_valid.md#pointblank.Validate.col_vals_geo_valid) or
[`Validate.col_vals_geo_in_region()`](Validate.col_vals_geo_in_region.md#pointblank.Validate.col_vals_geo_in_region),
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

## Parameters

::: {.definition-list}

* `lon: str`
  - The name of the column of longitudes (from -180 to 180).
* `lat: str`
  - The name of the column of latitudes (from -90 to 90).

:::

## Returns

::: {.definition-list}

* `GeoPoint`
  - The point, for the `columns=` argument of a geospatial validation method.

:::

## Examples

Here's a table of depots with their coordinates, one of them at (0, 0) and one with a latitude
of 91:

```{.python .cell-code}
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

```{.python .cell-code}
validation = (
    pb.Validate(data=depots)
    .col_vals_geo_valid(columns=pb.geo.point(lon="lon", lat="lat"))
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The point at (0, 0) and the point with a latitude of 91 failed, and the step's note says why.
