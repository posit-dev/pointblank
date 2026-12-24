# float\_field()

Create a floating-point column specification for use in a schema.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/field.py#L568-L760)

```python
float_field(
    min_val=None,
    max_val=None,
    allowed=None,
    precision=None,
    nullable=False,
    null_probability=0.0,
    unique=False,
    generator=None,
    dtype="Float64",
    preset=None,
)
```

The [float\_field()](float_field.md#pointblank.float_field) function defines the constraints and behavior for a floating-point column
when generating synthetic data with [generate\_dataset()](generate_dataset.md#pointblank.generate_dataset). You can control the range of values
with `min_val=` and `max_val=`, restrict values to a specific set with `allowed=`, enforce
uniqueness with `unique=True`, and introduce null values with `nullable=True` and
`null_probability=`. The `dtype=` parameter sets the float type in the schema (`"Float32"` or
`"Float64"`).

When both `min_val=` and `max_val=` are provided, values are drawn from a uniform
distribution across that range. If neither is specified, values are drawn uniformly from a
large default range. If `allowed=` is provided, values are sampled from that specific list.
With `preset="latitude"` or `preset="longitude"`, the values are coordinates near the row's
city, as with the presets of [string\_field()](string_field.md#pointblank.string_field), but as numbers.

## Parameters

::: {.definition-list}

* `min_val: float | None = None`
  - Minimum value (inclusive). Default is `None` (no minimum).
* `max_val: float | None = None`
  - Maximum value (inclusive). Default is `None` (no maximum).
* `allowed: list[float] | None = None`
  - List of allowed values (categorical constraint). When provided, values are sampled from
    this list. Cannot be combined with `min_val=`/`max_val=`.
* `precision: int | None = None`
  - Number of decimal places to round generated values to. Default is `None` (no rounding).
    Must be a non-negative integer. The rounded values stay within `min_val=` and `max_val=`.
    Has no effect when `allowed=` or `generator=` is used.
* `nullable: bool = False`
  - Whether the column can contain null values. Default is `False`.
* `null_probability: float = 0.0`
  - Probability of generating a null value for each row when `nullable=True`. Must be
    between `0.0` and `1.0`. Default is `0.0`.
* `unique: bool = False`
  - Whether all values must be unique. Default is `False`. When `True`, the generator will
    retry until it produces `n` distinct values.
* `generator: Callable[[], Any] | None = None`
  - Custom callable that generates values. When provided, it's used instead of `min_val=`,
    `max_val=`, `allowed=` and `precision=`, while `unique=` and `nullable=` still apply. The
    callable should take no arguments and return a single float value. It isn't controlled by
    the `seed=` of [generate\_dataset()](generate_dataset.md#pointblank.generate_dataset), so it needs its own seeded random number generator
    for reproducible data.
* `dtype: str = "Float64"`
  - Float dtype. Default is `"Float64"`. Options: `"Float32"`, `"Float64"`. It's the dtype of
    the column that [generate\_dataset()](generate_dataset.md#pointblank.generate_dataset) creates.
* `preset: str | None = None`
  - `"latitude"` or `"longitude"` for coordinates in degrees, with 6 decimals, inside the
    bounds of each row's city. They agree with the address presets of [string\_field()](string_field.md#pointblank.string_field) (and
    with a [geo\_field()](geo_field.md#pointblank.geo_field) with no `region=`) in the same row, and with the `country=` of
    [generate\_dataset()](generate_dataset.md#pointblank.generate_dataset). Cannot be combined with `min_val=`, `max_val=` or `allowed=`.
    Default is `None`.

:::

## Returns

::: {.definition-list}

* `FloatField`
  - A float field specification that can be passed to [Schema()](Schema.md#pointblank.Schema).

:::

## Raises

::: {.definition-list}

* `ValueError`
  - If `min_val` is greater than `max_val`, if `allowed` is an empty list, if
    `null_probability` is not between `0.0` and `1.0`, if `precision` is negative,
    if `dtype` is not a valid float type, or if `preset` isn't `"latitude"` or `"longitude"`
    (or is combined with `min_val`, `max_val` or `allowed`).

:::

## Examples

The `min_val=` and `max_val=` parameters define the generated value ranges:

```{.python .cell-code}
import pointblank as pb

schema = pb.Schema(
    price=pb.float_field(min_val=0.01, max_val=9999.99),
    probability=pb.float_field(min_val=0.0, max_val=1.0),
    temperature=pb.float_field(min_val=-40.0, max_val=50.0),
)

pb.preview(pb.generate_dataset(schema, n=100, seed=23))
```

*\[Rich HTML output --- view on the documentation site\]*

It's also possible to restrict values to a discrete set with `allowed=`, which is useful
for fixed pricing tiers or measurement levels:

```{.python .cell-code}
schema = pb.Schema(
    discount=pb.float_field(allowed=[0.05, 0.10, 0.15, 0.20, 0.25]),
    weight_kg=pb.float_field(min_val=0.5, max_val=100.0),
)

pb.preview(pb.generate_dataset(schema, n=50, seed=23))
```

*\[Rich HTML output --- view on the documentation site\]*

We can simulate missing measurements by introducing null values:

```{.python .cell-code}
schema = pb.Schema(
    reading=pb.float_field(
        min_val=0.0, max_val=500.0,
        nullable=True, null_probability=0.2,
    ),
    calibration=pb.float_field(min_val=0.9, max_val=1.1),
)

pb.preview(pb.generate_dataset(schema, n=30, seed=23))
```

*\[Rich HTML output --- view on the documentation site\]*

Use `precision=` to round generated values to a fixed number of decimal places. This is useful
for prices, scores, or any measurement where full floating-point precision is unwanted:

```{.python .cell-code}
schema = pb.Schema(
    price=pb.float_field(min_val=1.0, max_val=200.0, precision=2),
    score=pb.float_field(min_val=0.0, max_val=100.0, precision=1),
    probability=pb.float_field(min_val=0.0, max_val=1.0, precision=4),
)

pb.preview(pb.generate_dataset(schema, n=20, seed=23))
```

*\[Rich HTML output --- view on the documentation site\]*

The `"latitude"` and `"longitude"` presets give the coordinates of a place near each row's
city, as numbers that `pb.geo.point()` can check:

```{.python .cell-code}
schema = pb.Schema(
    city=pb.string_field(preset="city"),
    lat=pb.float_field(preset="latitude"),
    lon=pb.float_field(preset="longitude"),
)

depots = pb.generate_dataset(schema, n=20, seed=23, country="CA")

pb.preview(depots)
```

*\[Rich HTML output --- view on the documentation site\]*

Each row's coordinates lie within the bounds of its city, so they pass a check of the points
against Canada's boundary (in a larger dataset, a few points of a city on a coast or a border
can fall just outside it):

```{.python .cell-code}
(
    pb.Validate(data=depots)
    .col_vals_geo_in_region(columns=pb.geo.point(lon="lon", lat="lat"), region="CA")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

A custom `generator=` provides full control over value generation, such as values from a
distribution other than the uniform one:

```{.python .cell-code}
import random, math

rng = random.Random(0)

schema = pb.Schema(
    sensor_value=pb.float_field(min_val=-10.0, max_val=10.0),
    log_value=pb.float_field(generator=lambda: math.log(rng.uniform(1, 1000))),
)

pb.preview(pb.generate_dataset(schema, n=20, seed=23))
```

*\[Rich HTML output --- view on the documentation site\]*

The `log_value` column holds the logarithm of a uniform value between 1 and 1000, so its
values lie between 0 and about 6.9 and are bunched toward the top of that range. The
generator has its own seeded `random.Random(0)`, since the `seed=` of [generate\_dataset()](generate_dataset.md#pointblank.generate_dataset)
doesn't reach it.
