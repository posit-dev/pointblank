# datetime\_field()

Create a datetime column specification for use in a schema.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/field.py#L1592-L1717)

```python
datetime_field(
    min_date=None,
    max_date=None,
    nullable=False,
    null_probability=0.0,
    unique=False,
    generator=None,
)
```

The [datetime\_field()](datetime_field.md#pointblank.datetime_field) function defines the constraints and behavior for a datetime column
when generating synthetic data with [generate\_dataset()](generate_dataset.md#pointblank.generate_dataset). You can control the datetime range
with `min_date=` and `max_date=`, enforce uniqueness with `unique=True`, and introduce null
values with `nullable=True` and `null_probability=`.

Datetime values are generated uniformly (at second-level resolution, or in microseconds if the
range is less than a second) within the specified range. If no range is provided, the default
range is 2000-01-01T00:00:00 to 2030-12-31T23:59:59. If only one of the datetimes is given and
it's outside of that range, the range starts or ends at it and has the same length. Both
`min_date=` and `max_date=` accept `datetime` objects, `date` objects (which are converted to
datetimes at midnight), or ISO 8601 datetime strings.

## Parameters

::: {.definition-list}

* `min_date: str | datetime | None = None`
  - Minimum datetime (inclusive). Can be an ISO format string (e.g.,
    `"2024-01-01T00:00:00"`), a `datetime.datetime` object, or a `datetime.date` object.
    Default is `None` (defaults to `2000-01-01 00:00:00`).
* `max_date: str | datetime | None = None`
  - Maximum datetime (inclusive). Can be an ISO format string, a `datetime.datetime`
    object, or a `datetime.date` object. Default is `None` (defaults to
    `2030-12-31 23:59:59`).
* `nullable: bool = False`
  - Whether the column can contain null values. Default is `False`.
* `null_probability: float = 0.0`
  - Probability of generating a null value for each row when `nullable=True`. Must be
    between `0.0` and `1.0`. Default is `0.0`.
* `unique: bool = False`
  - Whether all values must be unique. Default is `False`. With second-level resolution
    over a wide range, collisions are unlikely for moderate dataset sizes.
* `generator: Callable[[], Any] | None = None`
  - Custom callable that generates values. When provided, it's used instead of the other
    constraints, while `unique=` and `nullable=` still apply. The callable should take no
    arguments and return a single `datetime.datetime` value. It isn't controlled by the `seed=`
    of [generate\_dataset()](generate_dataset.md#pointblank.generate_dataset), so it needs its own seeded random number generator for reproducible
    data.

:::

## Returns

::: {.definition-list}

* `DatetimeField`
  - A datetime field specification that can be passed to [Schema()](Schema.md#pointblank.Schema).

:::

## Raises

::: {.definition-list}

* `ValueError`
  - If `min_date` is later than `max_date`, or if a datetime string cannot be parsed.

:::

## Examples

The `min_date=` and `max_date=` parameters accept `datetime` objects for precise range
definitions:

```{.python .cell-code}
import pointblank as pb
from datetime import datetime

schema = pb.Schema(
    created_at=pb.datetime_field(
        min_date=datetime(2024, 1, 1),
        max_date=datetime(2024, 12, 31),
    ),
    updated_at=pb.datetime_field(
        min_date=datetime(2024, 6, 1),
        max_date=datetime(2024, 12, 31),
    ),
)

pb.preview(pb.generate_dataset(schema, n=100, seed=23))
```

*\[Rich HTML output --- view on the documentation site\]*

For a quick setup, ISO format strings work just as well:

```{.python .cell-code}
schema = pb.Schema(
    event_time=pb.datetime_field(
        min_date="2024-03-01T08:00:00",
        max_date="2024-03-01T18:00:00",
    ),
)

pb.preview(pb.generate_dataset(schema, n=30, seed=23))
```

*\[Rich HTML output --- view on the documentation site\]*

Optional timestamps can be simulated with `nullable=True`, and datetime fields work
nicely alongside other field types:

```{.python .cell-code}
schema = pb.Schema(
    order_id=pb.int_field(min_val=1000, max_val=9999, unique=True),
    placed_at=pb.datetime_field(
        min_date=datetime(2024, 1, 1),
        max_date=datetime(2024, 12, 31),
    ),
    shipped_at=pb.datetime_field(
        min_date=datetime(2024, 1, 2),
        max_date=datetime(2025, 1, 15),
        nullable=True, null_probability=0.3,
    ),
)

pb.preview(pb.generate_dataset(schema, n=30, seed=7))
```

*\[Rich HTML output --- view on the documentation site\]*

About 30% of the `shipped_at` values are missing (13 of 30 here). Since each column is
generated independently, some `shipped_at` values come before `placed_at` in the same row, so
these columns aren't suited for checks of date ordering without some extra processing.
