# int\_field()

Create an integer column specification for use in a schema.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/field.py#L299-L437)

```python
int_field(
    min_val=None,
    max_val=None,
    allowed=None,
    nullable=False,
    null_probability=0.0,
    unique=False,
    generator=None,
    dtype="Int64",
)
```

The [int\_field()](int_field.md#pointblank.int_field) function defines the constraints and behavior for an integer column when
generating synthetic data with [generate\_dataset()](generate_dataset.md#pointblank.generate_dataset). You can control the range of values
with `min_val=` and `max_val=`, restrict values to a specific set with `allowed=`, enforce
uniqueness with `unique=True`, and introduce null values with `nullable=True` and
`null_probability=`. The `dtype=` parameter sets the integer type in the schema (e.g.,
`"Int8"`, `"UInt16"`, `"Int64"`), which also limits the range of values.

When no constraints are specified, values are drawn uniformly from the full range of the
chosen integer dtype. If both `min_val=` and `max_val=` are provided, values are drawn
uniformly from that range. If `allowed=` is provided, values are sampled from that specific
list.

## Parameters

::: {.definition-list}

* `min_val: int | None = None`
  - Minimum value (inclusive). Default is `None` (no minimum, uses dtype lower bound).
* `max_val: int | None = None`
  - Maximum value (inclusive). Default is `None` (no maximum, uses dtype upper bound).
* `allowed: list[int] | None = None`
  - List of allowed values (categorical constraint). When provided, values are sampled from
    this list. Cannot be combined with `min_val=`/`max_val=`.
* `nullable: bool = False`
  - Whether the column can contain null values. Default is `False`.
* `null_probability: float = 0.0`
  - Probability of generating a null value for each row when `nullable=True`. Must be
    between `0.0` and `1.0`. Default is `0.0`.
* `unique: bool = False`
  - Whether all values must be unique. Default is `False`. When `True`, the generator will
    retry until it produces `n` distinct values (subject to retry limits).
* `generator: Callable[[], Any] | None = None`
  - Custom callable that generates values. When provided, it's used instead of `min_val=`,
    `max_val=` and `allowed=`, while `unique=` and `nullable=` still apply. The callable should
    take no arguments and return a single integer value. It isn't controlled by the `seed=` of
    [generate\_dataset()](generate_dataset.md#pointblank.generate_dataset), so it needs its own seeded random number generator for reproducible
    data.
* `dtype: str = "Int64"`
  - Integer dtype. Default is `"Int64"`. Options: `"Int8"`, `"Int16"`, `"Int32"`,
    `"Int64"`, `"UInt8"`, `"UInt16"`, `"UInt32"`, `"UInt64"`. The dtype limits the range of
    values (e.g., `0` to `255` for `"UInt8"`) and is the dtype of the column that
    [generate\_dataset()](generate_dataset.md#pointblank.generate_dataset) creates. With `output="pandas"`, the column is a NumPy integer (e.g.,
    `int32`), or a pandas nullable integer (e.g., `Int32`) when `nullable=True`.

:::

## Returns

::: {.definition-list}

* `IntField`
  - An integer field specification that can be passed to [Schema()](Schema.md#pointblank.Schema).

:::

## Raises

::: {.definition-list}

* `ValueError`
  - If `min_val` is greater than `max_val`, if `allowed` is an empty list, if
    `null_probability` is not between `0.0` and `1.0`, or if `dtype` is not a valid
    integer type.

:::

## Examples

The `min_val=` and `max_val=` parameters constrain generated ranges, while `allowed=`
restricts values to a specific set:

```{.python .cell-code}
import pointblank as pb

schema = pb.Schema(
    user_id=pb.int_field(min_val=1, unique=True),
    age=pb.int_field(min_val=0, max_val=120),
    rating=pb.int_field(allowed=[1, 2, 3, 4, 5]),
)

pb.preview(pb.generate_dataset(schema, n=100, seed=23))
```

*\[Rich HTML output --- view on the documentation site\]*

It's possible to introduce missing values with `nullable=True` and `null_probability=`,
and to limit the range of values with a smaller `dtype=`:

```{.python .cell-code}
schema = pb.Schema(
    score=pb.int_field(min_val=0, max_val=255, dtype="UInt8"),
    optional_val=pb.int_field(
        min_val=1, max_val=50,
        nullable=True, null_probability=0.3,
    ),
)

pb.preview(pb.generate_dataset(schema, n=50, seed=23))
```

*\[Rich HTML output --- view on the documentation site\]*

We can also enforce uniqueness with `unique=True` to produce distinct identifiers within
a range:

```{.python .cell-code}
schema = pb.Schema(
    record_id=pb.int_field(min_val=1000, max_val=9999, unique=True),
    priority=pb.int_field(allowed=[1, 2, 3]),
)

pb.preview(pb.generate_dataset(schema, n=30, seed=10))
```

*\[Rich HTML output --- view on the documentation site\]*

For complete control, a custom `generator=` callable can be provided:

```{.python .cell-code}
import random

rng = random.Random(0)

schema = pb.Schema(
    even_numbers=pb.int_field(generator=lambda: rng.choice(range(0, 100, 2))),
)

pb.preview(pb.generate_dataset(schema, n=20, seed=5))
```

*\[Rich HTML output --- view on the documentation site\]*

The generator is called once for each row, so every value is an even number below 100. The
`seed=` of [generate\_dataset()](generate_dataset.md#pointblank.generate_dataset) doesn't reach the generator, which is why it uses its own
`random.Random(0)`: that makes the data the same on every run.
