# date\_field()

Create a date column specification for use in a schema.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/field.py#L1372-L1492)

```python
date_field(
    min_date=None,
    max_date=None,
    nullable=False,
    null_probability=0.0,
    unique=False,
    generator=None,
)
```

The [date\_field()](date_field.md#pointblank.date_field) function defines the constraints and behavior for a date column when
generating synthetic data with [generate\_dataset()](generate_dataset.md#pointblank.generate_dataset). You can control the date range with
`min_date=` and `max_date=`, enforce uniqueness with `unique=True`, and introduce null
values with `nullable=True` and `null_probability=`.

Dates are generated uniformly within the specified range. If no range is provided, the
default range is 2000-01-01 to 2030-12-31. If only one of the dates is given and it's outside
of that range, the range starts or ends at it and has the same length. Both `min_date=` and
`max_date=` accept either `datetime.date` objects or ISO 8601 date strings (e.g.,
`"2024-06-15"`).

## Parameters

::: {.definition-list}

* `min_date: str | date | None = None`
  - Minimum date (inclusive). Can be an ISO format string (e.g., `"2020-01-01"`) or a
    `datetime.date` object. Default is `None` (defaults to `2000-01-01`).
* `max_date: str | date | None = None`
  - Maximum date (inclusive). Can be an ISO format string (e.g., `"2024-12-31"`) or a
    `datetime.date` object. Default is `None` (defaults to `2030-12-31`).
* `nullable: bool = False`
  - Whether the column can contain null values. Default is `False`.
* `null_probability: float = 0.0`
  - Probability of generating a null value for each row when `nullable=True`. Must be
    between `0.0` and `1.0`. Default is `0.0`.
* `unique: bool = False`
  - Whether all values must be unique. Default is `False`. When `True`, the generator will
    retry until it produces `n` distinct dates. Ensure the date range is large enough to
    accommodate the requested number of unique dates.
* `generator: Callable[[], Any] | None = None`
  - Custom callable that generates values. When provided, it's used instead of the other
    constraints, while `unique=` and `nullable=` still apply. The callable should take no
    arguments and return a single `datetime.date` value. It isn't controlled by the `seed=` of
    [generate\_dataset()](generate_dataset.md#pointblank.generate_dataset), so it needs its own seeded random number generator for reproducible
    data.

:::

## Returns

::: {.definition-list}

* `DateField`
  - A date field specification that can be passed to [Schema()](Schema.md#pointblank.Schema).

:::

## Raises

::: {.definition-list}

* `ValueError`
  - If `min_date` is later than `max_date`, or if a date string cannot be parsed.

:::

## Examples

The `min_date=` and `max_date=` parameters accept `datetime.date` objects to define date
ranges:

```{.python .cell-code}
import pointblank as pb
from datetime import date

schema = pb.Schema(
    birth_date=pb.date_field(
        min_date=date(1960, 1, 1),
        max_date=date(2005, 12, 31),
    ),
    hire_date=pb.date_field(
        min_date=date(2020, 1, 1),
        max_date=date(2024, 12, 31),
    ),
)

pb.preview(pb.generate_dataset(schema, n=100, seed=23))
```

*\[Rich HTML output --- view on the documentation site\]*

For convenience, ISO format strings can be used instead of `date` objects:

```{.python .cell-code}
schema = pb.Schema(
    event_date=pb.date_field(min_date="2024-01-01", max_date="2024-12-31"),
    signup_date=pb.date_field(min_date="2023-06-01", max_date="2024-06-01"),
)

pb.preview(pb.generate_dataset(schema, n=50, seed=23))
```

*\[Rich HTML output --- view on the documentation site\]*

We can introduce missing dates with `nullable=True` and enforce distinct values using
`unique=True`:

```{.python .cell-code}
schema = pb.Schema(
    order_date=pb.date_field(
        min_date="2024-01-01", max_date="2024-03-31",
        unique=True,
    ),
    cancel_date=pb.date_field(
        min_date="2024-01-01", max_date="2024-12-31",
        nullable=True, null_probability=0.5,
    ),
)

pb.preview(pb.generate_dataset(schema, n=30, seed=7))
```

*\[Rich HTML output --- view on the documentation site\]*

All 30 `order_date` values are distinct, which is possible because the first quarter of 2024
has 91 days to choose from. About half of the `cancel_date` values are missing (20 of 30 here).
Each column is generated independently, so a few cancellation dates fall before the order
date in the same row.
