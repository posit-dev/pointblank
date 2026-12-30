# duration\_field()

Create a duration column specification for use in a schema.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/field.py#L2046-L2168)

```python
duration_field(
    min_duration=None,
    max_duration=None,
    nullable=False,
    null_probability=0.0,
    unique=False,
    generator=None,
)
```

The [duration\_field()](duration_field.md#pointblank.duration_field) function defines the constraints and behavior for a duration
(timedelta) column when generating synthetic data with [generate\_dataset()](generate_dataset.md#pointblank.generate_dataset). You can
control the duration range with `min_duration=` and `max_duration=`, enforce uniqueness
with `unique=True`, and introduce null values with `nullable=True` and `null_probability=`.

Duration values are generated uniformly (at second-level resolution, or in microseconds if the
range is less than a second) within the specified range. If no range is provided, the default
range is 0 seconds to 30 days. If only one of the durations is given and it's outside of that
range, the range starts or ends at it and has the same length. Both `min_duration=` and
`max_duration=` accept `datetime.timedelta` objects or colon-separated strings in `"HH:MM:SS"`
or `"MM:SS"` format, with a leading `-` for a negative duration (e.g., `"-00:45:00"`).

## Parameters

::: {.definition-list}

* `min_duration: str | timedelta | None = None`
  - Minimum duration (inclusive). Can be a `"HH:MM:SS"` or `"MM:SS"` string, or a
    `datetime.timedelta` object. Default is `None` (defaults to 0 seconds).
* `max_duration: str | timedelta | None = None`
  - Maximum duration (inclusive). Can be a `"HH:MM:SS"` or `"MM:SS"` string, or a
    `datetime.timedelta` object. Default is `None` (defaults to 30 days).
* `nullable: bool = False`
  - Whether the column can contain null values. Default is `False`.
* `null_probability: float = 0.0`
  - Probability of generating a null value for each row when `nullable=True`. Must be
    between `0.0` and `1.0`. Default is `0.0`.
* `unique: bool = False`
  - Whether all values must be unique. Default is `False`. With second-level resolution
    within a duration range, uniqueness is feasible for moderate dataset sizes.
* `generator: Callable[[], Any] | None = None`
  - Custom callable that generates values. When provided, it's used instead of the other
    constraints, while `unique=` and `nullable=` still apply. The callable should take no
    arguments and return a single `datetime.timedelta` value. It isn't controlled by the `seed=`
    of [generate\_dataset()](generate_dataset.md#pointblank.generate_dataset), so it needs its own seeded random number generator for reproducible
    data.

:::

## Returns

::: {.definition-list}

* `DurationField`
  - A duration field specification that can be passed to [Schema()](Schema.md#pointblank.Schema).

:::

## Raises

::: {.definition-list}

* `ValueError`
  - If `min_duration` is greater than `max_duration`, or if a duration string cannot be
    parsed.

:::

## Examples

The `min_duration=` and `max_duration=` parameters accept `timedelta` objects for
defining duration ranges:

```{.python .cell-code}
import pointblank as pb
from datetime import timedelta

schema = pb.Schema(
    session_length=pb.duration_field(
        min_duration=timedelta(minutes=5),
        max_duration=timedelta(hours=2),
    ),
    wait_time=pb.duration_field(
        min_duration=timedelta(seconds=30),
        max_duration=timedelta(minutes=15),
    ),
)

pb.preview(pb.generate_dataset(schema, n=100, seed=23))
```

*\[Rich HTML output --- view on the documentation site\]*

Colon-separated strings can also be used for quick duration definitions:

```{.python .cell-code}
schema = pb.Schema(
    call_duration=pb.duration_field(min_duration="0:01:00", max_duration="1:30:00"),
    break_time=pb.duration_field(min_duration="0:05:00", max_duration="0:30:00"),
)

pb.preview(pb.generate_dataset(schema, n=30, seed=23))
```

*\[Rich HTML output --- view on the documentation site\]*

Optional durations can be created with `nullable=True`, and duration fields work well
alongside other field types:

```{.python .cell-code}
schema = pb.Schema(
    task_id=pb.int_field(min_val=1, max_val=500, unique=True),
    time_spent=pb.duration_field(
        min_duration=timedelta(minutes=1),
        max_duration=timedelta(hours=8),
    ),
    overtime=pb.duration_field(
        min_duration=timedelta(0),
        max_duration=timedelta(hours=4),
        nullable=True, null_probability=0.6,
    ),
)

pb.preview(pb.generate_dataset(schema, n=30, seed=7))
```

*\[Rich HTML output --- view on the documentation site\]*

The `time_spent` values range from one minute to eight hours, while the `overtime` column is
missing in most rows (20 of 30 here, in line with the `null_probability=` of `0.6`). Both
columns have a duration dtype, so they can take part in arithmetic with dates and datetimes.
