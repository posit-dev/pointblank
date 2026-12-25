# geo\_field()

Create a geometry column specification for use in a schema.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/field.py#L2349-L2552)

```python
geo_field(
    types="Point",
    region=None,
    size=None,
    n_points=None,
    format="wkt",
    nullable=False,
    null_probability=0.0,
    unique=False,
    generator=None,
)
```

The [geo\_field()](geo_field.md#pointblank.geo_field) function defines a column of geometries (points, lines, polygons, and their
multi types) when generating synthetic data with [generate\_dataset()](generate_dataset.md#pointblank.generate_dataset). The geometries are in
longitude and latitude (EPSG:4326), with 6 decimals, as WKT text or as WKB, so the geospatial
validation steps (e.g., `col_vals_geo_valid()` and `col_vals_geo_in_region()`) can check
them.

With no `region=`, each geometry is placed in the bounds of the row's city (the city that the
address presets of [string\_field()](string_field.md#pointblank.string_field) use, in the country of the `country=` of
[generate\_dataset()](generate_dataset.md#pointblank.generate_dataset)), so a point is near the row's `city=`, `address=` and `latitude=`
values. With `region=`, the geometries are placed at random inside the region: a country's
bundled boundary, a bounding box, or a polygon.

The lines and polygons are valid by construction: a polygon is star-shaped around its centre
and a line is a monotone walk, so neither crosses itself, and the parts of a multi-geometry
don't overlap. Faulty geometries for a test of the validation steps can come from a custom
`generator=`.

## Parameters

::: {.definition-list}

* `types: str | list[str] = "Point"`
  - The geometry type: `"Point"` (the default), `"LineString"`, `"Polygon"`, `"MultiPoint"`,
    `"MultiLineString"`, or `"MultiPolygon"` (in any case). With a list of them, each row
    takes one of them at random.
* `region: Any = None`
  - Where the geometries go. It can be a country code (ISO 3166-1 alpha-2 or alpha-3, e.g.,
    `"CA"` or `"CAN"`), a list of them, or `"land"` (all of the bundled country boundaries,
    the same as `col_vals_geo_in_region()` uses), a bounding box `(xmin, ymin, xmax, ymax)`
    (with `xmin` greater than `xmax` for a box that crosses the antimeridian), or a polygon
    (WKT, GeoJSON, or a shapely geometry). Each geometry is inside the region, so the data
    passes `col_vals_geo_in_region()` with the same region. Default is `None` (in the bounds
    of the row's city).
* `size: float | None = None`
  - The extent of a line or polygon, in degrees (up to `90`). A polygon's vertices are up to
    `size / 2` from its centre, and the parts of a multi-geometry together span about `size`.
    Has no effect on points. Default is `None` (`0.01`, about 1 km).
* `n_points: int | tuple[int, int] | None = None`
  - The number of vertices of each line or polygon (or of each part of a multi-geometry), as
    a number or a `(min, max)` tuple (each geometry takes a number at random between them). A
    polygon's closing point isn't counted, and a polygon has at least 3 vertices. Default is
    `None` (2 to 5 for a line, and 4 to 8 for a polygon).
* `format: Literal["wkt", "wkb"] = "wkt"`
  - `"wkt"` (the default) gives a `String` column of WKT, and `"wkb"` a `Binary` column of WKB.
    A WKT column is checked by the geospatial steps with their `format="wkt"`.
* `nullable: bool = False`
  - Whether the column can contain null values. Default is `False`.
* `null_probability: float = 0.0`
  - Probability of generating a null value for each row when `nullable=True`. Must be
    between `0.0` and `1.0`. Default is `0.0`.
* `unique: bool = False`
  - Whether all values must be unique. Default is `False`.
* `generator: Callable[[], Any] | None = None`
  - Custom callable that generates values. When provided, it's used instead of the other
    constraints, while `unique=` and `nullable=` still apply. The callable should take no
    arguments and return a single value (WKT text for `format="wkt"`, WKB bytes for
    `format="wkb"`). It isn't controlled by the `seed=` of [generate\_dataset()](generate_dataset.md#pointblank.generate_dataset), so it needs
    its own seeded random number generator for reproducible data.

:::

## Returns

::: {.definition-list}

* `GeoField`
  - A geometry field specification that can be passed to [Schema()](Schema.md#pointblank.Schema).

:::

## Raises

::: {.definition-list}

* `ValueError`
  - If `types` has an unknown geometry type, if `size` isn't a number greater than `0` and at
    most `90`, if [n\_points](geo.n_points.md#pointblank.geo.n_points) isn't a number of at least 2 or a `(min, max)` tuple of them (at
    least 3 for a polygon), if the vertices would be too close together for 6 decimals, if
    `format` isn't `"wkt"` or `"wkb"`, if `region` can't be read, or if `null_probability` is
    not between `0.0` and `1.0`. When the data is generated, a `ValueError` is raised if a
    line or polygon of `size` can't be placed inside `region`.
* `ImportError`
  - When the data is generated, if `format="wkb"` or a `region=` of countries or of a polygon
    is used without shapely 2.1.1 or later. Points and shapes as WKT, with no `region=` or a
    bounding box, need nothing installed.

:::

## Examples

With no `region=`, the points are near each row's city, in the country given to
[generate\_dataset()](generate_dataset.md#pointblank.generate_dataset):

```{.python .cell-code}
import pointblank as pb

schema = pb.Schema(
    depot=pb.string_field(preset="city"),
    location=pb.geo_field(),
)

depots = pb.generate_dataset(schema, n=20, seed=23, country="CA")

pb.preview(depots)
```

*\[Rich HTML output --- view on the documentation site\]*

Each point is in the bounds of its depot's city, so the points also pass a check against
Canada's boundary (with `format="wkt"`, since the column is WKT text). In a larger dataset, a
few points of a city on a coast or a border can fall just outside it; a `region=` of the
country keeps every geometry inside.

```{.python .cell-code}
(
    pb.Validate(data=depots)
    .col_vals_geo_in_region(columns="location", region="CA", format="wkt")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

A `region=` places the geometries anywhere inside it. Here, polygons of about half a degree
are inside Portugal's boundary, and lines with 3 to 6 vertices are inside a bounding box:

```{.python .cell-code}
schema = pb.Schema(
    zone=pb.geo_field(types="Polygon", region="PT", size=0.5),
    route=pb.geo_field(
        types="LineString", region=(-9.5, 38.6, -8.9, 38.9), size=0.05, n_points=(3, 6)
    ),
)

zones = pb.generate_dataset(schema, n=10, seed=23)

(
    pb.Validate(data=zones)
    .col_vals_geo_valid(columns=["zone", "route"], format="wkt")
    .col_vals_geo_in_region(columns="zone", region="PT", format="wkt")
    .col_vals_geo_in_region(columns="route", region=(-9.5, 38.6, -8.9, 38.9), format="wkt")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Several geometry types can share a column, and `format="wkb"` gives a `Binary` column, which
the geospatial steps read as geometry without a `format=`:

```{.python .cell-code}
schema = pb.Schema(
    site=pb.geo_field(
        types=["Point", "MultiPoint", "MultiPolygon"],
        region="NZ",
        format="wkb",
        nullable=True,
        null_probability=0.2,
    ),
)

sites = pb.generate_dataset(schema, n=20, seed=10)

(
    pb.Validate(data=sites)
    .col_vals_geo_type(
        columns="site", types=["Point", "MultiPoint", "MultiPolygon"], na_pass=True
    )
    .col_vals_geo_in_region(columns="site", region="NZ", na_pass=True)
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Faulty geometries can come from a `generator=`. This one gives a polygon that crosses itself
(a bow tie) in about one row in ten, which `col_vals_geo_valid()` finds:

```{.python .cell-code}
import random

rng = random.Random(0)

def parcel():
    if rng.random() < 0.1:
        return "POLYGON ((0 0, 1 1, 1 0, 0 1, 0 0))"
    x, y = rng.uniform(-9, -8), rng.uniform(39, 40)
    return f"POLYGON (({x} {y}, {x + 0.01} {y}, {x + 0.01} {y + 0.01}, {x} {y}))"

schema = pb.Schema(parcel=pb.geo_field(types="Polygon", generator=parcel))

parcels = pb.generate_dataset(schema, n=50, seed=23)

pb.Validate(data=parcels).col_vals_geo_valid(columns="parcel", format="wkt").interrogate()
```

*\[Rich HTML output --- view on the documentation site\]*

The bow ties fail the step, and the other parcels pass. The generator has its own seeded
`random.Random(0)`, since the `seed=` of [generate\_dataset()](generate_dataset.md#pointblank.generate_dataset) doesn't reach it.
