from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import TYPE_CHECKING, Any, Callable, Literal

if TYPE_CHECKING:
    pass

__all__ = [
    # Helper functions (primary API)
    "int_field",
    "float_field",
    "string_field",
    "bool_field",
    "date_field",
    "datetime_field",
    "time_field",
    "duration_field",
    "geo_field",
    "profile_fields",
    # Classes (for type hints and advanced usage)
    "Field",
    "IntField",
    "FloatField",
    "StringField",
    "BoolField",
    "DateField",
    "DatetimeField",
    "TimeField",
    "DurationField",
    "GeoField",
]


# Available presets for realistic data generation
AVAILABLE_PRESETS = frozenset(
    {
        # Personal
        "name",
        "name_full",
        "first_name",
        "last_name",
        "gender",
        "email",
        "phone_number",
        "address",
        "city",
        "state",
        "country",
        "country_code_2",
        "country_code_3",
        "postcode",
        "latitude",
        "longitude",
        # Business
        "company",
        "job",
        "catch_phrase",
        # Internet
        "url",
        "domain_name",
        "ipv4",
        "ipv6",
        "user_name",
        "password",
        # Text
        "text",
        "sentence",
        "paragraph",
        "word",
        # Financial
        "credit_card_number",
        "credit_card_provider",
        "iban",
        "currency_code",
        # Identifiers
        "uuid4",
        "md5",
        "sha1",
        "sha256",
        "ssn",
        "license_plate",
        # Barcodes
        "ean8",
        "ean13",
        # Date/Time (for string representations)
        "date_this_year",
        "date_this_decade",
        "date_between",
        "date_range",
        "future_date",
        "past_date",
        "time",
        # Misc
        "color_name",
        "file_name",
        "file_extension",
        "mime_type",
        "user_agent",
        "locale_code",
    }
)


# =============================================================================
# Base Field Class
# =============================================================================


@dataclass
class Field:
    """
    Base class for column specifications in schema definition.

    This is the base class used internally. For creating fields, use the
    purpose-built field classes or helper functions:

    - `int_field()` / `IntField` for integer columns
    - `float_field()` / `FloatField` for floating-point columns
    - `string_field()` / `StringField` for string columns
    - `bool_field()` / `BoolField` for boolean columns
    - `date_field()` / `DateField` for date columns
    - `datetime_field()` / `DatetimeField` for datetime columns
    - `time_field()` / `TimeField` for time columns
    - `duration_field()` / `DurationField` for duration columns
    - `geo_field()` / `GeoField` for geometry columns
    """

    dtype: str

    # Nullability
    nullable: bool = False
    null_probability: float = 0.0

    # Uniqueness
    unique: bool = False

    # Custom generator
    generator: Callable[[], Any] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Validate field constraints after initialization."""
        self._validate()

    def _validate(self) -> None:
        """Validate that all field constraints are consistent and valid."""
        # Validate null_probability
        if not 0.0 <= self.null_probability <= 1.0:
            raise ValueError(
                f"null_probability must be between 0.0 and 1.0, got {self.null_probability}"
            )

        if self.null_probability > 0.0 and not self.nullable:
            raise ValueError("null_probability > 0 requires nullable=True")

    def is_numeric(self) -> bool:
        """Check if this field has a numeric dtype."""
        return self.dtype in {
            "Int8",
            "Int16",
            "Int32",
            "Int64",
            "UInt8",
            "UInt16",
            "UInt32",
            "UInt64",
            "Float32",
            "Float64",
        }

    def is_integer(self) -> bool:
        """Check if this field has an integer dtype."""
        return self.dtype in {
            "Int8",
            "Int16",
            "Int32",
            "Int64",
            "UInt8",
            "UInt16",
            "UInt32",
            "UInt64",
        }

    def is_float(self) -> bool:
        """Check if this field has a float dtype."""
        return self.dtype in {"Float32", "Float64"}

    def is_string(self) -> bool:
        """Check if this field has a string dtype."""
        return self.dtype == "String"

    def is_boolean(self) -> bool:
        """Check if this field has a boolean dtype."""
        return self.dtype == "Boolean"

    def is_temporal(self) -> bool:
        """Check if this field has a temporal dtype."""
        return self.dtype in {"Date", "Datetime", "Time", "Duration"}

    def has_custom_generator(self) -> bool:
        """Check if this field uses a custom generator."""
        return self.generator is not None


# =============================================================================
# Integer Field
# =============================================================================

# Valid integer dtypes
INT_DTYPES = frozenset({"Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64"})


@dataclass
class IntField(Field):
    """
    Integer column specification for schema definition.

    Parameters
    ----------
    min_val
        Minimum value (inclusive). Default is `None` (no minimum).
    max_val
        Maximum value (inclusive). Default is `None` (no maximum).
    allowed
        List of allowed values (categorical constraint). When provided,
        values are sampled from this list.
    nullable
        Whether the column can contain null values. Default is `False`.
    null_probability
        Probability of generating null when `nullable=True`. Default is `0.0`.
    unique
        Whether all values must be unique. Default is `False`.
    generator
        Custom callable that generates values. Overrides other settings.
    dtype
        Integer dtype. Default is `"Int64"`. Options: `"Int8"`, `"Int16"`,
        `"Int32"`, `"Int64"`, `"UInt8"`, `"UInt16"`, `"UInt32"`, `"UInt64"`.

    Raises
    ------
    ValueError
        If constraints are invalid (e.g., `min_val > max_val`).

    Examples
    --------
    Define a schema with integer fields and generate test data:

    ```python
    import pointblank as pb

    # Define a schema with integer field specifications
    schema = pb.Schema(
        user_id=pb.int_field(min_val=1, unique=True),
        age=pb.int_field(min_val=0, max_val=120),
        rating=pb.int_field(allowed=[1, 2, 3, 4, 5]),
    )

    # Generate 100 rows of test data
    pb.preview(pb.generate_dataset(schema, n=100, seed=23))
    ```

    The generated data will have unique user IDs starting from `1`, ages between `0`-`120`,
    and ratings sampled from the allowed values.
    """

    # Integer-specific constraints
    min_val: int | None = None
    max_val: int | None = None
    allowed: list[int] | None = field(default=None)

    # Override dtype with default
    dtype: str = "Int64"

    def _validate(self) -> None:
        """Validate integer field constraints."""
        super()._validate()

        # Validate dtype
        if self.dtype not in INT_DTYPES:
            raise ValueError(
                f"Invalid dtype '{self.dtype}' for IntField. Valid options: {sorted(INT_DTYPES)}"
            )

        # Validate min/max
        if self.min_val is not None and self.max_val is not None:
            if self.min_val > self.max_val:
                raise ValueError(
                    f"min_val ({self.min_val}) cannot be greater than max_val ({self.max_val})"
                )

        # Validate allowed list
        if self.allowed is not None:
            if len(self.allowed) == 0:
                raise ValueError("allowed list cannot be empty")

    def has_allowed_values(self) -> bool:
        """Check if this field has a set of allowed values."""
        return self.allowed is not None


def int_field(
    min_val: int | None = None,
    max_val: int | None = None,
    allowed: list[int] | None = None,
    nullable: bool = False,
    null_probability: float = 0.0,
    unique: bool = False,
    generator: Callable[[], Any] | None = None,
    dtype: str = "Int64",
) -> IntField:
    """
    Create an integer column specification for use in a schema.

    The `int_field()` function defines the constraints and behavior for an integer column when
    generating synthetic data with `generate_dataset()`. You can control the range of values
    with `min_val=` and `max_val=`, restrict values to a specific set with `allowed=`, enforce
    uniqueness with `unique=True`, and introduce null values with `nullable=True` and
    `null_probability=`. The `dtype=` parameter sets the integer type in the schema (e.g.,
    `"Int8"`, `"UInt16"`, `"Int64"`), which also limits the range of values.

    When no constraints are specified, values are drawn uniformly from the full range of the
    chosen integer dtype. If both `min_val=` and `max_val=` are provided, values are drawn
    uniformly from that range. If `allowed=` is provided, values are sampled from that specific
    list.

    Parameters
    ----------
    min_val
        Minimum value (inclusive). Default is `None` (no minimum, uses dtype lower bound).
    max_val
        Maximum value (inclusive). Default is `None` (no maximum, uses dtype upper bound).
    allowed
        List of allowed values (categorical constraint). When provided, values are sampled from
        this list. Cannot be combined with `min_val=`/`max_val=`.
    nullable
        Whether the column can contain null values. Default is `False`.
    null_probability
        Probability of generating a null value for each row when `nullable=True`. Must be
        between `0.0` and `1.0`. Default is `0.0`.
    unique
        Whether all values must be unique. Default is `False`. When `True`, the generator will
        retry until it produces `n` distinct values (subject to retry limits).
    generator
        Custom callable that generates values. When provided, it's used instead of `min_val=`,
        `max_val=` and `allowed=`, while `unique=` and `nullable=` still apply. The callable should
        take no arguments and return a single integer value. It isn't controlled by the `seed=` of
        `generate_dataset()`, so it needs its own seeded random number generator for reproducible
        data.
    dtype
        Integer dtype. Default is `"Int64"`. Options: `"Int8"`, `"Int16"`, `"Int32"`,
        `"Int64"`, `"UInt8"`, `"UInt16"`, `"UInt32"`, `"UInt64"`. The dtype limits the range of
        values (e.g., `0` to `255` for `"UInt8"`) and is the dtype of the column that
        `generate_dataset()` creates. With `output="pandas"`, the column is a NumPy integer (e.g.,
        `int32`), or a pandas nullable integer (e.g., `Int32`) when `nullable=True`.

    Returns
    -------
    IntField
        An integer field specification that can be passed to `Schema()`.

    Raises
    ------
    ValueError
        If `min_val` is greater than `max_val`, if `allowed` is an empty list, if
        `null_probability` is not between `0.0` and `1.0`, or if `dtype` is not a valid
        integer type.

    Examples
    --------
    The `min_val=` and `max_val=` parameters constrain generated ranges, while `allowed=`
    restricts values to a specific set:

    ```{python}
    import pointblank as pb

    schema = pb.Schema(
        user_id=pb.int_field(min_val=1, unique=True),
        age=pb.int_field(min_val=0, max_val=120),
        rating=pb.int_field(allowed=[1, 2, 3, 4, 5]),
    )

    pb.preview(pb.generate_dataset(schema, n=100, seed=23))
    ```

    It's possible to introduce missing values with `nullable=True` and `null_probability=`,
    and to limit the range of values with a smaller `dtype=`:

    ```{python}
    schema = pb.Schema(
        score=pb.int_field(min_val=0, max_val=255, dtype="UInt8"),
        optional_val=pb.int_field(
            min_val=1, max_val=50,
            nullable=True, null_probability=0.3,
        ),
    )

    pb.preview(pb.generate_dataset(schema, n=50, seed=23))
    ```

    We can also enforce uniqueness with `unique=True` to produce distinct identifiers within
    a range:

    ```{python}
    schema = pb.Schema(
        record_id=pb.int_field(min_val=1000, max_val=9999, unique=True),
        priority=pb.int_field(allowed=[1, 2, 3]),
    )

    pb.preview(pb.generate_dataset(schema, n=30, seed=10))
    ```

    For complete control, a custom `generator=` callable can be provided:

    ```{python}
    import random

    rng = random.Random(0)

    schema = pb.Schema(
        even_numbers=pb.int_field(generator=lambda: rng.choice(range(0, 100, 2))),
    )

    pb.preview(pb.generate_dataset(schema, n=20, seed=5))
    ```

    The generator is called once for each row, so every value is an even number below 100. The
    `seed=` of `generate_dataset()` doesn't reach the generator, which is why it uses its own
    `random.Random(0)`: that makes the data the same on every run.
    """
    return IntField(
        min_val=min_val,
        max_val=max_val,
        allowed=allowed,
        nullable=nullable,
        null_probability=null_probability,
        unique=unique,
        generator=generator,
        dtype=dtype,
    )


# =============================================================================
# Float Field
# =============================================================================

FLOAT_DTYPES = frozenset({"Float32", "Float64"})

# The presets of a float field
FLOAT_PRESETS = frozenset({"latitude", "longitude"})


@dataclass
class FloatField(Field):
    """
    Floating-point column specification for schema definition.

    Parameters
    ----------
    min_val
        Minimum value (inclusive). Default is `None` (no minimum).
    max_val
        Maximum value (inclusive). Default is `None` (no maximum).
    allowed
        List of allowed values (categorical constraint). When provided,
        values are sampled from this list.
    precision
        Number of decimal places to round generated values to. Default is `None`.
    preset
        `"latitude"` or `"longitude"`, for coordinates near the row's city. Default is `None`.
    nullable
        Whether the column can contain null values. Default is `False`.
    null_probability
        Probability of generating null when `nullable=True`. Default is `0.0`.
    unique
        Whether all values must be unique. Default is `False`.
    generator
        Custom callable that generates values. Overrides other settings.
    dtype
        Float dtype. Default is `"Float64"`. Options: `"Float32"`, `"Float64"`.

    Raises
    ------
    ValueError
        If constraints are invalid (e.g., `min_val > max_val`).

    Examples
    --------
    Define a schema with float fields and generate test data:

    ```python
    import pointblank as pb

    # Define a schema with float field specifications
    schema = pb.Schema(
        price=pb.float_field(min_val=0.01, max_val=9999.99),
        probability=pb.float_field(min_val=0.0, max_val=1.0),
        temperature=pb.float_field(min_val=-40.0, max_val=50.0),
    )

    # Generate 100 rows of test data
    pb.preview(pb.generate_dataset(schema, n=100, seed=23))
    ```

    Values are uniformly distributed across the specified ranges.
    """

    # Float-specific constraints
    min_val: float | None = None
    max_val: float | None = None
    allowed: list[float] | None = field(default=None)
    precision: int | None = None
    preset: str | None = None

    # Override dtype with default
    dtype: str = "Float64"

    def _validate(self) -> None:
        """Validate float field constraints."""
        super()._validate()

        # Validate dtype
        if self.dtype not in FLOAT_DTYPES:
            raise ValueError(
                f"Invalid dtype '{self.dtype}' for FloatField. "
                f"Valid options: {sorted(FLOAT_DTYPES)}"
            )

        # Validate preset (the coordinates of the row's location, which have their own range)
        if self.preset is not None:
            if self.preset not in FLOAT_PRESETS:
                raise ValueError(
                    f"Unknown preset '{self.preset}' for FloatField. "
                    f"Available presets: {sorted(FLOAT_PRESETS)}"
                )
            specified = [
                name
                for name in ("min_val", "max_val", "allowed")
                if getattr(self, name) is not None
            ]
            if specified:
                raise ValueError(
                    f"preset='{self.preset}' can't be combined with {', '.join(specified)}"
                )

        # Validate min/max
        if self.min_val is not None and self.max_val is not None:
            if self.min_val > self.max_val:
                raise ValueError(
                    f"min_val ({self.min_val}) cannot be greater than max_val ({self.max_val})"
                )

        # Validate allowed list
        if self.allowed is not None:
            if len(self.allowed) == 0:
                raise ValueError("allowed list cannot be empty")

        # Validate precision
        if self.precision is not None and self.precision < 0:
            raise ValueError(f"precision ({self.precision}) must be a non-negative integer")

    def has_allowed_values(self) -> bool:
        """Check if this field has a set of allowed values."""
        return self.allowed is not None


def float_field(
    min_val: float | None = None,
    max_val: float | None = None,
    allowed: list[float] | None = None,
    precision: int | None = None,
    nullable: bool = False,
    null_probability: float = 0.0,
    unique: bool = False,
    generator: Callable[[], Any] | None = None,
    dtype: str = "Float64",
    preset: str | None = None,
) -> FloatField:
    """
    Create a floating-point column specification for use in a schema.

    The `float_field()` function defines the constraints and behavior for a floating-point column
    when generating synthetic data with `generate_dataset()`. You can control the range of values
    with `min_val=` and `max_val=`, restrict values to a specific set with `allowed=`, enforce
    uniqueness with `unique=True`, and introduce null values with `nullable=True` and
    `null_probability=`. The `dtype=` parameter sets the float type in the schema (`"Float32"` or
    `"Float64"`).

    When both `min_val=` and `max_val=` are provided, values are drawn from a uniform
    distribution across that range. If neither is specified, values are drawn uniformly from a
    large default range. If `allowed=` is provided, values are sampled from that specific list.
    With `preset="latitude"` or `preset="longitude"`, the values are coordinates near the row's
    city, as with the presets of `string_field()`, but as numbers.

    Parameters
    ----------
    min_val
        Minimum value (inclusive). Default is `None` (no minimum).
    max_val
        Maximum value (inclusive). Default is `None` (no maximum).
    allowed
        List of allowed values (categorical constraint). When provided, values are sampled from
        this list. Cannot be combined with `min_val=`/`max_val=`.
    precision
        Number of decimal places to round generated values to. Default is `None` (no rounding).
        Must be a non-negative integer. The rounded values stay within `min_val=` and `max_val=`.
        Has no effect when `allowed=` or `generator=` is used.
    nullable
        Whether the column can contain null values. Default is `False`.
    null_probability
        Probability of generating a null value for each row when `nullable=True`. Must be
        between `0.0` and `1.0`. Default is `0.0`.
    unique
        Whether all values must be unique. Default is `False`. When `True`, the generator will
        retry until it produces `n` distinct values.
    generator
        Custom callable that generates values. When provided, it's used instead of `min_val=`,
        `max_val=`, `allowed=` and `precision=`, while `unique=` and `nullable=` still apply. The
        callable should take no arguments and return a single float value. It isn't controlled by
        the `seed=` of `generate_dataset()`, so it needs its own seeded random number generator
        for reproducible data.
    dtype
        Float dtype. Default is `"Float64"`. Options: `"Float32"`, `"Float64"`. It's the dtype of
        the column that `generate_dataset()` creates.
    preset
        `"latitude"` or `"longitude"` for coordinates in degrees, with 6 decimals, inside the
        bounds of each row's city. They agree with the address presets of `string_field()` (and
        with a `geo_field()` with no `region=`) in the same row, and with the `country=` of
        `generate_dataset()`. Cannot be combined with `min_val=`, `max_val=` or `allowed=`.
        Default is `None`.

    Returns
    -------
    FloatField
        A float field specification that can be passed to `Schema()`.

    Raises
    ------
    ValueError
        If `min_val` is greater than `max_val`, if `allowed` is an empty list, if
        `null_probability` is not between `0.0` and `1.0`, if `precision` is negative,
        if `dtype` is not a valid float type, or if `preset` isn't `"latitude"` or `"longitude"`
        (or is combined with `min_val`, `max_val` or `allowed`).

    Examples
    --------
    The `min_val=` and `max_val=` parameters define the generated value ranges:

    ```{python}
    import pointblank as pb

    schema = pb.Schema(
        price=pb.float_field(min_val=0.01, max_val=9999.99),
        probability=pb.float_field(min_val=0.0, max_val=1.0),
        temperature=pb.float_field(min_val=-40.0, max_val=50.0),
    )

    pb.preview(pb.generate_dataset(schema, n=100, seed=23))
    ```

    It's also possible to restrict values to a discrete set with `allowed=`, which is useful
    for fixed pricing tiers or measurement levels:

    ```{python}
    schema = pb.Schema(
        discount=pb.float_field(allowed=[0.05, 0.10, 0.15, 0.20, 0.25]),
        weight_kg=pb.float_field(min_val=0.5, max_val=100.0),
    )

    pb.preview(pb.generate_dataset(schema, n=50, seed=23))
    ```

    We can simulate missing measurements by introducing null values:

    ```{python}
    schema = pb.Schema(
        reading=pb.float_field(
            min_val=0.0, max_val=500.0,
            nullable=True, null_probability=0.2,
        ),
        calibration=pb.float_field(min_val=0.9, max_val=1.1),
    )

    pb.preview(pb.generate_dataset(schema, n=30, seed=23))
    ```

    Use `precision=` to round generated values to a fixed number of decimal places. This is useful
    for prices, scores, or any measurement where full floating-point precision is unwanted:

    ```{python}
    schema = pb.Schema(
        price=pb.float_field(min_val=1.0, max_val=200.0, precision=2),
        score=pb.float_field(min_val=0.0, max_val=100.0, precision=1),
        probability=pb.float_field(min_val=0.0, max_val=1.0, precision=4),
    )

    pb.preview(pb.generate_dataset(schema, n=20, seed=23))
    ```

    The `"latitude"` and `"longitude"` presets give the coordinates of a place near each row's
    city, as numbers that `pb.geo.point()` can check:

    ```{python}
    schema = pb.Schema(
        city=pb.string_field(preset="city"),
        lat=pb.float_field(preset="latitude"),
        lon=pb.float_field(preset="longitude"),
    )

    depots = pb.generate_dataset(schema, n=20, seed=23, country="CA")

    pb.preview(depots)
    ```

    Each row's coordinates lie within the bounds of its city, so they pass a check of the points
    against Canada's boundary (in a larger dataset, a few points of a city on a coast or a border
    can fall just outside it):

    ```{python}
    (
        pb.Validate(data=depots)
        .col_vals_geo_in_region(columns=pb.geo.point(lon="lon", lat="lat"), region="CA")
        .interrogate()
    )
    ```

    A custom `generator=` provides full control over value generation, such as values from a
    distribution other than the uniform one:

    ```{python}
    import random, math

    rng = random.Random(0)

    schema = pb.Schema(
        sensor_value=pb.float_field(min_val=-10.0, max_val=10.0),
        log_value=pb.float_field(generator=lambda: math.log(rng.uniform(1, 1000))),
    )

    pb.preview(pb.generate_dataset(schema, n=20, seed=23))
    ```

    The `log_value` column holds the logarithm of a uniform value between 1 and 1000, so its
    values lie between 0 and about 6.9 and are bunched toward the top of that range. The
    generator has its own seeded `random.Random(0)`, since the `seed=` of `generate_dataset()`
    doesn't reach it.
    """
    return FloatField(
        min_val=min_val,
        max_val=max_val,
        allowed=allowed,
        precision=precision,
        nullable=nullable,
        null_probability=null_probability,
        unique=unique,
        generator=generator,
        dtype=dtype,
        preset=preset,
    )


# =============================================================================
# String Field
# =============================================================================


@dataclass
class StringField(Field):
    """
    String column specification for schema definition.

    Parameters
    ----------
    min_length
        Minimum string length. Default is `None` (no minimum).
    max_length
        Maximum string length. Default is `None` (no maximum).
    pattern
        Regular expression pattern for generated strings.
    preset
        Preset for realistic data (e.g., `"email"`, `"name"`, `"phone_number"`).
    allowed
        List of allowed values (categorical constraint).
    nullable
        Whether the column can contain null values. Default is `False`.
    null_probability
        Probability of generating null when `nullable=True`. Default is `0.0`.
    unique
        Whether all values must be unique. Default is `False`.
    generator
        Custom callable that generates values. Overrides other settings.
    dtype
        Always `"String"` for StringField.

    Raises
    ------
    ValueError
        If constraints are invalid or incompatible.

    Examples
    --------
    Define a schema with string fields and generate test data:

    ```python
    import pointblank as pb

    # Define a schema with string field specifications
    schema = pb.Schema(
        name=pb.string_field(preset="name"),
        email=pb.string_field(preset="email", unique=True),
        status=pb.string_field(allowed=["active", "pending", "inactive"]),
        code=pb.string_field(pattern=r"[A-Z]{3}-[0-9]{4}"),
    )

    # Generate 100 rows of test data
    pb.preview(pb.generate_dataset(schema, n=100, seed=23))
    ```

    The generated data will have coherent names and emails (derived from the name),
    statuses sampled from the allowed values, and codes matching the regex pattern.
    """

    # String-specific constraints
    min_length: int | None = None
    max_length: int | None = None
    pattern: str | None = None
    preset: str | None = None
    allowed: list[str] | None = field(default=None)

    # Override dtype with fixed value
    dtype: str = "String"

    # Set by `profile_fields(prefix=)` so that each prefixed profile gets its own coherent row
    # context (person, location, employer) during generation
    _coherence_group: str | None = field(default=None, init=False, repr=False, compare=False)

    def _validate(self) -> None:
        """Validate string field constraints."""
        super()._validate()

        # Validate dtype (must be String)
        if self.dtype != "String":
            raise ValueError(f"StringField dtype must be 'String', got '{self.dtype}'")

        # Validate length constraints
        if self.min_length is not None and self.min_length < 0:
            raise ValueError(f"min_length must be non-negative, got {self.min_length}")

        if self.max_length is not None and self.max_length < 0:
            raise ValueError(f"max_length must be non-negative, got {self.max_length}")

        if self.min_length is not None and self.max_length is not None:
            if self.min_length > self.max_length:
                raise ValueError(
                    f"min_length ({self.min_length}) cannot be greater than "
                    f"max_length ({self.max_length})"
                )

        # Validate preset
        if self.preset is not None and self.preset not in AVAILABLE_PRESETS:
            raise ValueError(
                f"Unknown preset '{self.preset}'. Available presets: {sorted(AVAILABLE_PRESETS)}"
            )

        # Validate allowed list
        if self.allowed is not None:
            if len(self.allowed) == 0:
                raise ValueError("allowed list cannot be empty")

        # Validate incompatible combinations
        specified = []
        if self.preset is not None:
            specified.append("preset")
        if self.pattern is not None:
            specified.append("pattern")
        if self.allowed is not None:
            specified.append("allowed")

        if len(specified) > 1:
            raise ValueError(
                f"Only one of preset, pattern, or allowed can be specified. "
                f"Got: {', '.join(specified)}"
            )

    def has_preset(self) -> bool:
        """Check if this field uses a preset for generation."""
        return self.preset is not None

    def has_allowed_values(self) -> bool:
        """Check if this field has a set of allowed values."""
        return self.allowed is not None

    def has_pattern(self) -> bool:
        """Check if this field has a regex pattern constraint."""
        return self.pattern is not None


def string_field(
    min_length: int | None = None,
    max_length: int | None = None,
    pattern: str | None = None,
    preset: str | None = None,
    allowed: list[str] | None = None,
    nullable: bool = False,
    null_probability: float = 0.0,
    unique: bool = False,
    generator: Callable[[], Any] | None = None,
) -> StringField:
    """
    Create a string column specification for use in a schema.

    The `string_field()` function defines the constraints and behavior for a string column when
    generating synthetic data with `generate_dataset()`. It provides three main modes of string
    generation: (1) controlled random strings with `min_length=`/`max_length=`, (2) strings
    matching a regular expression via `pattern=`, or (3) realistic data using `preset=` (e.g.,
    `"email"`, `"name"`, `"address"`). You can also restrict values to a fixed set with
    `allowed=`. Only one of `preset=`, `pattern=`, or `allowed=` can be specified at a time.

    When no special mode is selected, random alphanumeric strings are generated with lengths
    between `min_length=` and `max_length=` (defaulting to 1--20 characters). If only one of the
    lengths is given and it's outside of that range, the range starts or ends at it and has the
    same length (but no length is below 0).

    Parameters
    ----------
    min_length
        Minimum string length (for random string generation). Default is `None` (defaults to
        `1`). Only applies when `preset=`, `pattern=`, and `allowed=` are all `None`.
    max_length
        Maximum string length (for random string generation). Default is `None` (defaults to
        `20`). Only applies when `preset=`, `pattern=`, and `allowed=` are all `None`.
    pattern
        Regular expression pattern that generated strings must match. Supports character
        classes (e.g., `[A-Z]`, `[0-9]`), quantifiers (e.g., `{3}`, `{2,5}`), alternation,
        and groups. Cannot be combined with `preset=` or `allowed=`.
    preset
        Preset name for generating realistic data. When specified, values are produced using
        locale-aware data generation, and the `country=` parameter of `generate_dataset()`
        controls the locale. Cannot be combined with `pattern=` or `allowed=`. See the
        **Available Presets** section below for the full list.
    allowed
        List of allowed string values (categorical constraint). Values are sampled uniformly
        from this list. Cannot be combined with `preset=` or `pattern=`.
    nullable
        Whether the column can contain null values. Default is `False`.
    null_probability
        Probability of generating a null value for each row when `nullable=True`. Must be
        between `0.0` and `1.0`. Default is `0.0`.
    unique
        Whether all values must be unique. Default is `False`. When `True`, the generator will
        retry until it produces `n` distinct values.
    generator
        Custom callable that generates values. When provided, it's used instead of the other
        constraints, while `unique=` and `nullable=` still apply. The callable should take no
        arguments and return a single string value. It isn't controlled by the `seed=` of
        `generate_dataset()`, so it needs its own seeded random number generator for reproducible
        data.

    Returns
    -------
    StringField
        A string field specification that can be passed to `Schema()`.

    Raises
    ------
    ValueError
        If more than one of `preset=`, `pattern=`, or `allowed=` is specified; if `allowed=`
        is an empty list; if `min_length` or `max_length` is negative; if `min_length` exceeds
        `max_length`; or if `preset` is not a recognized preset name.

    Available Presets
    -----------------
    The `preset=` parameter accepts one of the following preset names, organized by category.
    When a preset is used, the `country=` parameter of `generate_dataset()` controls the locale
    for region-specific formatting (e.g., address formats, phone number patterns).

    **Personal:** `"name"` (first + last name), `"name_full"` (full name with possible prefix
    or suffix), `"first_name"`, `"last_name"`, `"gender"` (person's gender, coherent with
    name), `"email"` (realistic email address), `"phone_number"`, `"address"` (full street
    address), `"city"`, `"state"`, `"country"`,
    `"country_code_2"` (ISO 3166-1 alpha-2 code, e.g., `"US"`), `"country_code_3"` (ISO
    3166-1 alpha-3 code, e.g., `"USA"`), `"postcode"`, `"latitude"`, `"longitude"`

    **Business:** `"company"` (company name), `"job"` (job title), `"catch_phrase"`

    **Internet:** `"url"`, `"domain_name"`, `"ipv4"`, `"ipv6"`, `"user_name"`, `"password"`

    **Text:** `"text"` (paragraph of text), `"sentence"`, `"paragraph"`, `"word"`

    **Financial:** `"credit_card_number"`, `"credit_card_provider"` (Visa, Mastercard,
    American Express, or Discover), `"iban"`, `"currency_code"`

    **Identifiers:** `"uuid4"`, `"md5"` (MD5 hash, 32 hex chars), `"sha1"` (SHA-1 hash,
    40 hex chars), `"sha256"` (SHA-256 hash, 64 hex chars), `"ssn"` (social security number),
    `"license_plate"`

    **Barcodes:** `"ean8"` (EAN-8 barcode with valid check digit), `"ean13"` (EAN-13 barcode
    with valid check digit)

    **Date/Time (as strings):** `"date_this_year"`, `"date_this_decade"`, `"date_between"`
    (random date between 2000–2025), `"date_range"` (two dates joined with an en-dash, e.g.,
    `"2012-05-12 – 2015-11-22"`), `"future_date"` (up to 1 year ahead), `"past_date"`
    (up to 10 years back), `"time"`

    **Miscellaneous:** `"color_name"`, `"file_name"`, `"file_extension"`, `"mime_type"`,
    `"user_agent"` (browser user agent string with country-specific browser weighting),
    `"locale_code"` (locale identifier like `"en_US"`, `"de_DE"`; multilingual countries
    return a random official locale)

    Coherent Data Generation
    ------------------------
    When multiple columns in the same schema use related presets, the generated data will be
    coherent across those columns within each row. Specifically:

    - **Person-related presets** (`"name"`, `"name_full"`, `"first_name"`, `"last_name"`,
      `"gender"`, `"email"`, `"user_name"`): the email and username will be derived from the
      person's name, and `"gender"` will match the person's first name.
    - **Address-related presets** (`"address"`, `"city"`, `"state"`, `"postcode"`,
      `"phone_number"`, `"latitude"`, `"longitude"`): the city, state, and postcode will
      correspond to the same location within the address.
    - **Credit card presets** (`"credit_card_number"`, `"credit_card_provider"`): the card
      number prefix and provider name will be consistent (e.g., "Visa" with a "4"-prefixed number).

    This coherence is automatic and requires no additional configuration.

    Examples
    --------
    The `preset=` parameter generates realistic personal data, while `allowed=` restricts
    values to a categorical set:

    ```{python}
    import pointblank as pb

    schema = pb.Schema(
        name=pb.string_field(preset="name"),
        email=pb.string_field(preset="email", unique=True),
        status=pb.string_field(allowed=["active", "pending", "inactive"]),
    )

    pb.preview(pb.generate_dataset(schema, n=100, seed=23))
    ```

    We can also generate strings that match a regular expression with `pattern=` (e.g.,
    product codes, identifiers):

    ```{python}
    schema = pb.Schema(
        product_code=pb.string_field(pattern=r"[A-Z]{3}-[0-9]{4}"),
        batch_id=pb.string_field(pattern=r"BATCH-[A-Z][0-9]{3}"),
        sku=pb.string_field(pattern=r"[A-Z]{2}[0-9]{6}"),
    )

    pb.preview(pb.generate_dataset(schema, n=30, seed=23))
    ```

    For random alphanumeric strings, `min_length=` and `max_length=` control the length.
    Adding `nullable=True` introduces missing values:

    ```{python}
    schema = pb.Schema(
        short_code=pb.string_field(min_length=3, max_length=5),
        notes=pb.string_field(
            min_length=10, max_length=50,
            nullable=True, null_probability=0.4,
        ),
    )

    pb.preview(pb.generate_dataset(schema, n=30, seed=7))
    ```

    It's possible to combine business and internet presets to build a company directory:

    ```{python}
    schema = pb.Schema(
        company=pb.string_field(preset="company"),
        domain=pb.string_field(preset="domain_name"),
        industry_tag=pb.string_field(allowed=["tech", "finance", "health", "retail"]),
    )

    pb.preview(pb.generate_dataset(schema, n=20, seed=55))
    ```

    Unlike the person and address presets, `"domain_name"` isn't coherent with `"company"`, so
    each domain is unrelated to the company in its row. The `industry_tag` values come from the
    `allowed=` list, also independently of the company.
    """
    return StringField(
        min_length=min_length,
        max_length=max_length,
        pattern=pattern,
        preset=preset,
        allowed=allowed,
        nullable=nullable,
        null_probability=null_probability,
        unique=unique,
        generator=generator,
    )


# =============================================================================
# Boolean Field
# =============================================================================


@dataclass
class BoolField(Field):
    """
    Boolean column specification for schema definition.

    Parameters
    ----------
    p_true
        Probability of generating `True`. Default is `0.5` (equal probability).
        Must be between 0.0 and 1.0.
    nullable
        Whether the column can contain null values. Default is `False`.
    null_probability
        Probability of generating null when `nullable=True`. Default is `0.0`.
    unique
        Whether all values must be unique. Default is `False`.
        Note: Boolean can only have 2 unique non-null values.
    generator
        Custom callable that generates values. Overrides other settings.
    dtype
        Always `"Boolean"` for BoolField.

    Examples
    --------
    Define a schema with boolean fields and generate test data:

    ```python
    import pointblank as pb

    # Define a schema with boolean field specifications
    schema = pb.Schema(
        is_active=pb.bool_field(p_true=0.8),      # 80% True
        is_premium=pb.bool_field(p_true=0.2),     # 20% True
        is_verified=pb.bool_field(),              # 50% True (default)
    )

    # Generate 100 rows of test data
    pb.preview(pb.generate_dataset(schema, n=100, seed=23))
    ```

    The `p_true` parameter controls the probability of generating `True` values,
    which is helpful for simulating real-world distributions.
    """

    # Boolean-specific parameter
    p_true: float = 0.5

    # Override dtype with fixed value
    dtype: str = "Boolean"

    def _validate(self) -> None:
        """Validate boolean field constraints."""
        super()._validate()

        # Validate dtype (must be Boolean)
        if self.dtype != "Boolean":
            raise ValueError(f"BoolField dtype must be 'Boolean', got '{self.dtype}'")

        # Validate p_true
        if not 0.0 <= self.p_true <= 1.0:
            raise ValueError(f"p_true must be between 0.0 and 1.0, got {self.p_true}")


def bool_field(
    p_true: float = 0.5,
    nullable: bool = False,
    null_probability: float = 0.0,
    unique: bool = False,
    generator: Callable[[], Any] | None = None,
) -> BoolField:
    """
    Create a boolean column specification for use in a schema.

    The `bool_field()` function defines the constraints and behavior for a boolean column when
    generating synthetic data with `generate_dataset()`. The `p_true=` parameter controls the
    probability of generating `True` values, which is useful for simulating real-world
    distributions where events may be rare or common (e.g., 5% fraud rate, 80% active users).

    By default, `True` and `False` are equally likely (`p_true=0.5`). Setting `p_true=0.0`
    produces all `False` values, and `p_true=1.0` produces all `True` values.

    Parameters
    ----------
    p_true
        Probability of generating `True`. Default is `0.5` (equal probability).
        Must be between `0.0` and `1.0`.
    nullable
        Whether the column can contain null values. Default is `False`.
    null_probability
        Probability of generating a null value for each row when `nullable=True`. Must be
        between `0.0` and `1.0`. Default is `0.0`.
    unique
        Whether all values must be unique. Default is `False`. Note that boolean columns can
        only have 2 unique non-null values, so `n` must be `<= 2` when `unique=True` (or
        `<= 3` with `nullable=True`).
    generator
        Custom callable that generates values. When provided, it's used instead of the other
        constraints, while `unique=` and `nullable=` still apply. The callable should take no
        arguments and return a single boolean value. It isn't controlled by the `seed=` of
        `generate_dataset()`, so it needs its own seeded random number generator for reproducible
        data.

    Returns
    -------
    BoolField
        A boolean field specification that can be passed to `Schema()`.

    Raises
    ------
    ValueError
        If `p_true` is not between `0.0` and `1.0`, or if `null_probability` is not between
        `0.0` and `1.0`.

    Examples
    --------
    The `p_true=` parameter controls the distribution of `True`/`False` values, allowing
    you to simulate different probabilities:

    ```{python}
    import pointblank as pb

    schema = pb.Schema(
        is_active=pb.bool_field(p_true=0.8),
        is_premium=pb.bool_field(p_true=0.2),
        is_verified=pb.bool_field(),
    )

    pb.preview(pb.generate_dataset(schema, n=100, seed=23))
    ```

    Optional boolean flags can be simulated by combining `nullable=True` with
    `null_probability=`:

    ```{python}
    schema = pb.Schema(
        opted_in=pb.bool_field(p_true=0.6),
        has_referral=pb.bool_field(
            p_true=0.3,
            nullable=True, null_probability=0.25,
        ),
    )

    pb.preview(pb.generate_dataset(schema, n=50, seed=23))
    ```

    Boolean fields can be combined with other field types in a realistic schema:

    ```{python}
    schema = pb.Schema(
        user_id=pb.int_field(min_val=1, max_val=9999, unique=True),
        name=pb.string_field(preset="name"),
        email_verified=pb.bool_field(p_true=0.9),
        is_admin=pb.bool_field(p_true=0.05),
    )

    pb.preview(pb.generate_dataset(schema, n=30, seed=10))
    ```

    Here, `email_verified` is `True` in 24 of the 30 rows and `is_admin` in 1 of them. These
    counts are close to, but not exactly, the `p_true=` values of `0.9` and `0.05`, since each
    value is drawn independently.
    """
    return BoolField(
        p_true=p_true,
        nullable=nullable,
        null_probability=null_probability,
        unique=unique,
        generator=generator,
    )


# =============================================================================
# Date Field
# =============================================================================


@dataclass
class DateField(Field):
    """
    Date column specification for schema definition.

    Parameters
    ----------
    min_date
        Minimum date (inclusive). Can be ISO string or `date` object.
    max_date
        Maximum date (inclusive). Can be ISO string or `date` object.
    nullable
        Whether the column can contain null values. Default is `False`.
    null_probability
        Probability of generating null when `nullable=True`. Default is `0.0`.
    unique
        Whether all values must be unique. Default is `False`.
    generator
        Custom callable that generates values. Overrides other settings.
    dtype
        Always `"Date"` for DateField.

    Examples
    --------
    Define a schema with date fields and generate test data:

    ```python
    import pointblank as pb
    from datetime import date

    # Define a schema with date field specifications
    schema = pb.Schema(
        birth_date=pb.date_field(
            min_date=date(1960, 1, 1),
            max_date=date(2005, 12, 31)
        ),
        hire_date=pb.date_field(
            min_date=date(2020, 1, 1),
            max_date=date(2024, 12, 31)
        ),
    )

    # Generate 100 rows of test data
    pb.preview(pb.generate_dataset(schema, n=100, seed=23))
    ```

    Date values are uniformly distributed within the specified range.
    """

    # Date-specific constraints
    min_date: str | date | None = None
    max_date: str | date | None = None

    # Override dtype with fixed value
    dtype: str = "Date"

    def _validate(self) -> None:
        """Validate date field constraints."""
        super()._validate()

        # Validate dtype (must be Date)
        if self.dtype != "Date":
            raise ValueError(f"DateField dtype must be 'Date', got '{self.dtype}'")

        # Validate date range
        if self.min_date is not None and self.max_date is not None:
            min_dt = self._parse_date(self.min_date)
            max_dt = self._parse_date(self.max_date)
            if min_dt > max_dt:
                raise ValueError(
                    f"min_date ({self.min_date}) cannot be greater than max_date ({self.max_date})"
                )

    @staticmethod
    def _parse_date(value: str | date | datetime) -> datetime:
        """Parse a date value to datetime for comparison."""
        if isinstance(value, datetime):
            return value
        if isinstance(value, date):
            return datetime.combine(value, datetime.min.time())
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value)
            except ValueError:
                raise ValueError(
                    f"Unable to parse date string '{value}'. Use ISO format (YYYY-MM-DD)."
                )
        raise ValueError(f"Invalid date type: {type(value)}")


def date_field(
    min_date: str | date | None = None,
    max_date: str | date | None = None,
    nullable: bool = False,
    null_probability: float = 0.0,
    unique: bool = False,
    generator: Callable[[], Any] | None = None,
) -> DateField:
    """
    Create a date column specification for use in a schema.

    The `date_field()` function defines the constraints and behavior for a date column when
    generating synthetic data with `generate_dataset()`. You can control the date range with
    `min_date=` and `max_date=`, enforce uniqueness with `unique=True`, and introduce null
    values with `nullable=True` and `null_probability=`.

    Dates are generated uniformly within the specified range. If no range is provided, the
    default range is 2000-01-01 to 2030-12-31. If only one of the dates is given and it's outside
    of that range, the range starts or ends at it and has the same length. Both `min_date=` and
    `max_date=` accept either `datetime.date` objects or ISO 8601 date strings (e.g.,
    `"2024-06-15"`).

    Parameters
    ----------
    min_date
        Minimum date (inclusive). Can be an ISO format string (e.g., `"2020-01-01"`) or a
        `datetime.date` object. Default is `None` (defaults to `2000-01-01`).
    max_date
        Maximum date (inclusive). Can be an ISO format string (e.g., `"2024-12-31"`) or a
        `datetime.date` object. Default is `None` (defaults to `2030-12-31`).
    nullable
        Whether the column can contain null values. Default is `False`.
    null_probability
        Probability of generating a null value for each row when `nullable=True`. Must be
        between `0.0` and `1.0`. Default is `0.0`.
    unique
        Whether all values must be unique. Default is `False`. When `True`, the generator will
        retry until it produces `n` distinct dates. Ensure the date range is large enough to
        accommodate the requested number of unique dates.
    generator
        Custom callable that generates values. When provided, it's used instead of the other
        constraints, while `unique=` and `nullable=` still apply. The callable should take no
        arguments and return a single `datetime.date` value. It isn't controlled by the `seed=` of
        `generate_dataset()`, so it needs its own seeded random number generator for reproducible
        data.

    Returns
    -------
    DateField
        A date field specification that can be passed to `Schema()`.

    Raises
    ------
    ValueError
        If `min_date` is later than `max_date`, or if a date string cannot be parsed.

    Examples
    --------
    The `min_date=` and `max_date=` parameters accept `datetime.date` objects to define date
    ranges:

    ```{python}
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

    For convenience, ISO format strings can be used instead of `date` objects:

    ```{python}
    schema = pb.Schema(
        event_date=pb.date_field(min_date="2024-01-01", max_date="2024-12-31"),
        signup_date=pb.date_field(min_date="2023-06-01", max_date="2024-06-01"),
    )

    pb.preview(pb.generate_dataset(schema, n=50, seed=23))
    ```

    We can introduce missing dates with `nullable=True` and enforce distinct values using
    `unique=True`:

    ```{python}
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

    All 30 `order_date` values are distinct, which is possible because the first quarter of 2024
    has 91 days to choose from. About half of the `cancel_date` values are missing (20 of 30 here).
    Each column is generated independently, so a few cancellation dates fall before the order
    date in the same row.
    """
    return DateField(
        min_date=min_date,
        max_date=max_date,
        nullable=nullable,
        null_probability=null_probability,
        unique=unique,
        generator=generator,
    )


# =============================================================================
# Datetime Field
# =============================================================================


@dataclass
class DatetimeField(Field):
    """
    Datetime column specification for schema definition.

    Parameters
    ----------
    min_date
        Minimum datetime (inclusive). Can be ISO string or `datetime` object.
    max_date
        Maximum datetime (inclusive). Can be ISO string or `datetime` object.
    nullable
        Whether the column can contain null values. Default is `False`.
    null_probability
        Probability of generating null when `nullable=True`. Default is `0.0`.
    unique
        Whether all values must be unique. Default is `False`.
    generator
        Custom callable that generates values. Overrides other settings.
    dtype
        Always `"Datetime"` for DatetimeField.

    Examples
    --------
    Define a schema with datetime fields and generate test data:

    ```python
    import pointblank as pb
    from datetime import datetime

    # Define a schema with datetime field specifications
    schema = pb.Schema(
        created_at=pb.datetime_field(
            min_date=datetime(2024, 1, 1),
            max_date=datetime(2024, 12, 31)
        ),
        updated_at=pb.datetime_field(
            min_date=datetime(2024, 6, 1),
            max_date=datetime(2024, 12, 31)
        ),
    )

    # Generate 100 rows of test data
    pb.preview(pb.generate_dataset(schema, n=100, seed=23))
    ```

    Datetime values are uniformly distributed within the specified range.
    """

    # Datetime-specific constraints
    min_date: str | datetime | None = None
    max_date: str | datetime | None = None

    # Override dtype with fixed value
    dtype: str = "Datetime"

    def _validate(self) -> None:
        """Validate datetime field constraints."""
        super()._validate()

        # Validate dtype (must be Datetime)
        if self.dtype != "Datetime":
            raise ValueError(f"DatetimeField dtype must be 'Datetime', got '{self.dtype}'")

        # Validate date range
        if self.min_date is not None and self.max_date is not None:
            min_dt = self._parse_datetime(self.min_date)
            max_dt = self._parse_datetime(self.max_date)
            if min_dt > max_dt:
                raise ValueError(
                    f"min_date ({self.min_date}) cannot be greater than max_date ({self.max_date})"
                )

    @staticmethod
    def _parse_datetime(value: str | datetime) -> datetime:
        """Parse a datetime value for comparison."""
        if isinstance(value, datetime):
            return value
        if isinstance(value, date):
            return datetime.combine(value, datetime.min.time())
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value)
            except ValueError:
                raise ValueError(
                    f"Unable to parse datetime string '{value}'. "
                    "Use ISO format (YYYY-MM-DDTHH:MM:SS)."
                )
        raise ValueError(f"Invalid datetime type: {type(value)}")


def datetime_field(
    min_date: str | datetime | None = None,
    max_date: str | datetime | None = None,
    nullable: bool = False,
    null_probability: float = 0.0,
    unique: bool = False,
    generator: Callable[[], Any] | None = None,
) -> DatetimeField:
    """
    Create a datetime column specification for use in a schema.

    The `datetime_field()` function defines the constraints and behavior for a datetime column
    when generating synthetic data with `generate_dataset()`. You can control the datetime range
    with `min_date=` and `max_date=`, enforce uniqueness with `unique=True`, and introduce null
    values with `nullable=True` and `null_probability=`.

    Datetime values are generated uniformly (at second-level resolution, or in microseconds if the
    range is less than a second) within the specified range. If no range is provided, the default
    range is 2000-01-01T00:00:00 to 2030-12-31T23:59:59. If only one of the datetimes is given and
    it's outside of that range, the range starts or ends at it and has the same length. Both
    `min_date=` and `max_date=` accept `datetime` objects, `date` objects (which are converted to
    datetimes at midnight), or ISO 8601 datetime strings.

    Parameters
    ----------
    min_date
        Minimum datetime (inclusive). Can be an ISO format string (e.g.,
        `"2024-01-01T00:00:00"`), a `datetime.datetime` object, or a `datetime.date` object.
        Default is `None` (defaults to `2000-01-01 00:00:00`).
    max_date
        Maximum datetime (inclusive). Can be an ISO format string, a `datetime.datetime`
        object, or a `datetime.date` object. Default is `None` (defaults to
        `2030-12-31 23:59:59`).
    nullable
        Whether the column can contain null values. Default is `False`.
    null_probability
        Probability of generating a null value for each row when `nullable=True`. Must be
        between `0.0` and `1.0`. Default is `0.0`.
    unique
        Whether all values must be unique. Default is `False`. With second-level resolution
        over a wide range, collisions are unlikely for moderate dataset sizes.
    generator
        Custom callable that generates values. When provided, it's used instead of the other
        constraints, while `unique=` and `nullable=` still apply. The callable should take no
        arguments and return a single `datetime.datetime` value. It isn't controlled by the `seed=`
        of `generate_dataset()`, so it needs its own seeded random number generator for reproducible
        data.

    Returns
    -------
    DatetimeField
        A datetime field specification that can be passed to `Schema()`.

    Raises
    ------
    ValueError
        If `min_date` is later than `max_date`, or if a datetime string cannot be parsed.

    Examples
    --------
    The `min_date=` and `max_date=` parameters accept `datetime` objects for precise range
    definitions:

    ```{python}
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

    For a quick setup, ISO format strings work just as well:

    ```{python}
    schema = pb.Schema(
        event_time=pb.datetime_field(
            min_date="2024-03-01T08:00:00",
            max_date="2024-03-01T18:00:00",
        ),
    )

    pb.preview(pb.generate_dataset(schema, n=30, seed=23))
    ```

    Optional timestamps can be simulated with `nullable=True`, and datetime fields work
    nicely alongside other field types:

    ```{python}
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

    About 30% of the `shipped_at` values are missing (13 of 30 here). Since each column is
    generated independently, some `shipped_at` values come before `placed_at` in the same row, so
    these columns aren't suited for checks of date ordering without some extra processing.
    """
    return DatetimeField(
        min_date=min_date,
        max_date=max_date,
        nullable=nullable,
        null_probability=null_probability,
        unique=unique,
        generator=generator,
    )


# =============================================================================
# Time Field
# =============================================================================


@dataclass
class TimeField(Field):
    """
    Time column specification for schema definition.

    Parameters
    ----------
    min_time
        Minimum time (inclusive). Can be ISO string or `time` object.
    max_time
        Maximum time (inclusive). Can be ISO string or `time` object.
    nullable
        Whether the column can contain null values. Default is `False`.
    null_probability
        Probability of generating null when `nullable=True`. Default is `0.0`.
    unique
        Whether all values must be unique. Default is `False`.
    generator
        Custom callable that generates values. Overrides other settings.
    dtype
        Always `"Time"` for TimeField.

    Examples
    --------
    Define a schema with time fields and generate test data:

    ```python
    import pointblank as pb
    from datetime import time

    # Define a schema with time field specifications
    schema = pb.Schema(
        start_time=pb.time_field(
            min_time=time(9, 0, 0),
            max_time=time(12, 0, 0)
        ),
        end_time=pb.time_field(
            min_time=time(13, 0, 0),
            max_time=time(17, 0, 0)
        ),
    )

    # Generate 100 rows of test data
    pb.preview(pb.generate_dataset(schema, n=100, seed=23))
    ```

    Time values are uniformly distributed within the specified range.
    """

    # Time-specific constraints
    min_time: str | time | None = None
    max_time: str | time | None = None

    # Override dtype with fixed value
    dtype: str = "Time"

    def _validate(self) -> None:
        """Validate time field constraints."""
        super()._validate()

        # Validate dtype (must be Time)
        if self.dtype != "Time":
            raise ValueError(f"TimeField dtype must be 'Time', got '{self.dtype}'")

        # Validate time range
        if self.min_time is not None and self.max_time is not None:
            min_t = self._parse_time(self.min_time)
            max_t = self._parse_time(self.max_time)
            if min_t > max_t:
                raise ValueError(
                    f"min_time ({self.min_time}) cannot be greater than max_time ({self.max_time})"
                )

    @staticmethod
    def _parse_time(value: str | time) -> time:
        """Parse a time value for comparison."""
        if isinstance(value, time):
            return value
        if isinstance(value, str):
            try:
                return time.fromisoformat(value)
            except ValueError:
                raise ValueError(
                    f"Unable to parse time string '{value}'. Use ISO format (HH:MM:SS)."
                )
        raise ValueError(f"Invalid time type: {type(value)}")


def time_field(
    min_time: str | time | None = None,
    max_time: str | time | None = None,
    nullable: bool = False,
    null_probability: float = 0.0,
    unique: bool = False,
    generator: Callable[[], Any] | None = None,
) -> TimeField:
    """
    Create a time column specification for use in a schema.

    The `time_field()` function defines the constraints and behavior for a time-of-day column
    when generating synthetic data with `generate_dataset()`. You can control the time range
    with `min_time=` and `max_time=`, enforce uniqueness with `unique=True`, and introduce null
    values with `nullable=True` and `null_probability=`.

    Time values are generated uniformly (at second-level resolution, or in microseconds if the range
    is less than a second) within the specified range. If no range is provided, the default range is
    00:00:00 to 23:59:59. Both `min_time=` and `max_time=` accept `datetime.time` objects or ISO
    format time strings (e.g., `"09:30:00"`). The column that `generate_dataset()` creates holds
    `datetime.time` values: a `Time` column in Polars, and an `object` column in pandas (which has
    no time dtype).

    Parameters
    ----------
    min_time
        Minimum time (inclusive). Can be an ISO format string (e.g., `"08:00:00"`) or a
        `datetime.time` object. Default is `None` (defaults to `00:00:00`).
    max_time
        Maximum time (inclusive). Can be an ISO format string (e.g., `"17:30:00"`) or a
        `datetime.time` object. Default is `None` (defaults to `23:59:59`).
    nullable
        Whether the column can contain null values. Default is `False`.
    null_probability
        Probability of generating a null value for each row when `nullable=True`. Must be
        between `0.0` and `1.0`. Default is `0.0`.
    unique
        Whether all values must be unique. Default is `False`. With second-level resolution
        within a time range, uniqueness is feasible for moderate dataset sizes.
    generator
        Custom callable that generates values. When provided, it's used instead of the other
        constraints, while `unique=` and `nullable=` still apply. The callable should take no
        arguments and return a single value. It isn't controlled by the `seed=` of
        `generate_dataset()`, so it needs its own seeded random number generator for reproducible
        data.

    Returns
    -------
    TimeField
        A time field specification that can be passed to `Schema()`.

    Raises
    ------
    ValueError
        If `min_time` is later than `max_time`, or if a time string cannot be parsed.

    Examples
    --------
    The `min_time=` and `max_time=` parameters accept `datetime.time` objects, making it
    easy to define business-hours ranges:

    ```{python}
    import pointblank as pb
    from datetime import time

    schema = pb.Schema(
        start_time=pb.time_field(
            min_time=time(9, 0, 0),
            max_time=time(12, 0, 0),
        ),
        end_time=pb.time_field(
            min_time=time(13, 0, 0),
            max_time=time(17, 0, 0),
        ),
    )

    pb.preview(pb.generate_dataset(schema, n=100, seed=23))
    ```

    ISO format strings can also be used for convenience:

    ```{python}
    schema = pb.Schema(
        login_time=pb.time_field(min_time="06:00:00", max_time="23:59:59"),
        alarm_time=pb.time_field(min_time="05:00:00", max_time="09:00:00"),
    )

    pb.preview(pb.generate_dataset(schema, n=30, seed=23))
    ```

    It's possible to introduce optional time values with `nullable=True` and combine them
    with other field types:

    ```{python}
    schema = pb.Schema(
        employee_id=pb.int_field(min_val=100, max_val=999, unique=True),
        check_in=pb.time_field(min_time="07:00:00", max_time="10:00:00"),
        check_out=pb.time_field(
            min_time="16:00:00", max_time="20:00:00",
            nullable=True, null_probability=0.15,
        ),
    )

    pb.preview(pb.generate_dataset(schema, n=30, seed=7))
    ```

    Every `check_in` time falls in the morning window and every non-missing `check_out` time in the
    late afternoon or evening one, with 7 of the 30 `check_out` values missing. The `employee_id`
    values are distinct three-digit numbers.
    """
    return TimeField(
        min_time=min_time,
        max_time=max_time,
        nullable=nullable,
        null_probability=null_probability,
        unique=unique,
        generator=generator,
    )


# =============================================================================
# Duration Field
# =============================================================================


@dataclass
class DurationField(Field):
    """
    Duration column specification for schema definition.

    Parameters
    ----------
    min_duration
        Minimum duration (inclusive). Can be a `"HH:MM:SS"` or `"MM:SS"` string, or a `timedelta`
        object.
    max_duration
        Maximum duration (inclusive). Can be a `"HH:MM:SS"` or `"MM:SS"` string, or a `timedelta`
        object.
    nullable
        Whether the column can contain null values. Default is `False`.
    null_probability
        Probability of generating null when `nullable=True`. Default is `0.0`.
    unique
        Whether all values must be unique. Default is `False`.
    generator
        Custom callable that generates values. Overrides other settings.
    dtype
        Always `"Duration"` for DurationField.

    Examples
    --------
    Define a schema with duration fields and generate test data:

    ```python
    import pointblank as pb
    from datetime import timedelta

    # Define a schema with duration field specifications
    schema = pb.Schema(
        session_length=pb.duration_field(
            min_duration=timedelta(minutes=5),
            max_duration=timedelta(hours=2)
        ),
        wait_time=pb.duration_field(
            min_duration=timedelta(seconds=30),
            max_duration=timedelta(minutes=15)
        ),
    )

    # Generate 100 rows of test data
    pb.preview(pb.generate_dataset(schema, n=100, seed=23))
    ```

    Duration values are uniformly distributed within the specified range.
    """

    # Duration-specific constraints
    min_duration: str | timedelta | None = None
    max_duration: str | timedelta | None = None

    # Override dtype with fixed value
    dtype: str = "Duration"

    def _validate(self) -> None:
        """Validate duration field constraints."""
        super()._validate()

        # Validate dtype (must be Duration)
        if self.dtype != "Duration":
            raise ValueError(f"DurationField dtype must be 'Duration', got '{self.dtype}'")

        # Validate duration range (parsing each bound that's given, so that a bad string fails here
        # rather than when data is generated)
        min_d = None if self.min_duration is None else self._parse_duration(self.min_duration)
        max_d = None if self.max_duration is None else self._parse_duration(self.max_duration)
        if min_d is not None and max_d is not None and min_d > max_d:
            raise ValueError(
                f"min_duration ({self.min_duration}) cannot be greater than "
                f"max_duration ({self.max_duration})"
            )

    @staticmethod
    def _parse_duration(value: str | timedelta) -> timedelta:
        """Parse a duration value for comparison."""
        if isinstance(value, timedelta):
            return value
        if isinstance(value, str):
            text = value.strip()
            sign = -1 if text.startswith("-") else 1
            if text.startswith(("+", "-")):
                text = text[1:]
            try:
                parts = text.split(":")
                if len(parts) in (2, 3):
                    if any(part.strip().startswith(("+", "-")) for part in parts):
                        raise ValueError
                    nums = [float(part) for part in parts]
                    if not all(math.isfinite(x) and x >= 0 for x in nums):
                        raise ValueError
                    if len(nums) == 3:
                        hours, minutes, seconds = nums
                        return sign * timedelta(hours=hours, minutes=minutes, seconds=seconds)
                    minutes, seconds = nums
                    return sign * timedelta(minutes=minutes, seconds=seconds)
            except (ValueError, OverflowError):
                pass
            raise ValueError(
                f"Unable to parse duration string '{value}'. "
                "Use format 'HH:MM:SS' or timedelta object."
            )
        raise ValueError(f"Invalid duration type: {type(value)}")


def duration_field(
    min_duration: str | timedelta | None = None,
    max_duration: str | timedelta | None = None,
    nullable: bool = False,
    null_probability: float = 0.0,
    unique: bool = False,
    generator: Callable[[], Any] | None = None,
) -> DurationField:
    """
    Create a duration column specification for use in a schema.

    The `duration_field()` function defines the constraints and behavior for a duration
    (timedelta) column when generating synthetic data with `generate_dataset()`. You can
    control the duration range with `min_duration=` and `max_duration=`, enforce uniqueness
    with `unique=True`, and introduce null values with `nullable=True` and `null_probability=`.

    Duration values are generated uniformly (at second-level resolution, or in microseconds if the
    range is less than a second) within the specified range. If no range is provided, the default
    range is 0 seconds to 30 days. If only one of the durations is given and it's outside of that
    range, the range starts or ends at it and has the same length. Both `min_duration=` and
    `max_duration=` accept `datetime.timedelta` objects or colon-separated strings in `"HH:MM:SS"`
    or `"MM:SS"` format, with a leading `-` for a negative duration (e.g., `"-00:45:00"`).

    Parameters
    ----------
    min_duration
        Minimum duration (inclusive). Can be a `"HH:MM:SS"` or `"MM:SS"` string, or a
        `datetime.timedelta` object. Default is `None` (defaults to 0 seconds).
    max_duration
        Maximum duration (inclusive). Can be a `"HH:MM:SS"` or `"MM:SS"` string, or a
        `datetime.timedelta` object. Default is `None` (defaults to 30 days).
    nullable
        Whether the column can contain null values. Default is `False`.
    null_probability
        Probability of generating a null value for each row when `nullable=True`. Must be
        between `0.0` and `1.0`. Default is `0.0`.
    unique
        Whether all values must be unique. Default is `False`. With second-level resolution
        within a duration range, uniqueness is feasible for moderate dataset sizes.
    generator
        Custom callable that generates values. When provided, it's used instead of the other
        constraints, while `unique=` and `nullable=` still apply. The callable should take no
        arguments and return a single `datetime.timedelta` value. It isn't controlled by the `seed=`
        of `generate_dataset()`, so it needs its own seeded random number generator for reproducible
        data.

    Returns
    -------
    DurationField
        A duration field specification that can be passed to `Schema()`.

    Raises
    ------
    ValueError
        If `min_duration` is greater than `max_duration`, or if a duration string cannot be
        parsed.

    Examples
    --------
    The `min_duration=` and `max_duration=` parameters accept `timedelta` objects for
    defining duration ranges:

    ```{python}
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

    Colon-separated strings can also be used for quick duration definitions:

    ```{python}
    schema = pb.Schema(
        call_duration=pb.duration_field(min_duration="0:01:00", max_duration="1:30:00"),
        break_time=pb.duration_field(min_duration="0:05:00", max_duration="0:30:00"),
    )

    pb.preview(pb.generate_dataset(schema, n=30, seed=23))
    ```

    Optional durations can be created with `nullable=True`, and duration fields work well
    alongside other field types:

    ```{python}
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

    The `time_spent` values range from one minute to eight hours, while the `overtime` column is
    missing in most rows (20 of 30 here, in line with the `null_probability=` of `0.6`). Both
    columns have a duration dtype, so they can take part in arithmetic with dates and datetimes.
    """
    return DurationField(
        min_duration=min_duration,
        max_duration=max_duration,
        nullable=nullable,
        null_probability=null_probability,
        unique=unique,
        generator=generator,
    )


# =============================================================================
# Geometry Field
# =============================================================================

# The geometry types of a geometry field, and the dtype of each format of its values
GEO_TYPES = ("Point", "LineString", "Polygon", "MultiPoint", "MultiLineString", "MultiPolygon")
GEO_FORMATS = {"wkt": "String", "wkb": "Binary"}

# The default extent of a line or polygon, in degrees (about 1 km), and the default number of
# vertices of a line and of a polygon
GEO_DEFAULT_SIZE = 0.01
GEO_DEFAULT_N_POINTS = {"line": (2, 5), "polygon": (4, 8)}

# The number of parts of a multi-geometry (each part of a multi-line or multipolygon gets 0.9 of
# its share of the extent, see `pointblank.generate.geometry`)
GEO_MULTI_PARTS = (2, 4)
_GEO_PART_SHARE = 0.9

# The smallest extent per vertex of a line or polygon: its vertices are then at least 1e-5
# degrees apart, so that rounding them to 6 decimals can't make the shape cross itself
_GEO_MIN_EXTENT_PER_VERTEX = 2.5e-5


@dataclass
class GeoField(Field):
    """
    Geometry column specification for schema definition.

    Parameters
    ----------
    types
        The geometry type, or a list of them (each row takes one at random). Default is
        `"Point"`.
    region
        Where the geometries go: a country code, a bounding box, or a polygon. Default is `None`
        (near the row's city).
    size
        The extent of a line or polygon, in degrees. Default is `None` (`0.01`).
    n_points
        The number of vertices of a line or polygon, or a `(min, max)` tuple. Default is `None`.
    format
        `"wkt"` (a `String` column) or `"wkb"` (a `Binary` column). Default is `"wkt"`.
    nullable
        Whether the column can contain null values. Default is `False`.
    null_probability
        Probability of generating null when `nullable=True`. Default is `0.0`.
    unique
        Whether all values must be unique. Default is `False`.
    generator
        Custom callable that generates values. Overrides other settings.

    Raises
    ------
    ValueError
        If constraints are invalid (e.g., an unknown geometry type).

    Examples
    --------
    Define a schema with geometry fields and generate test data:

    ```python
    import pointblank as pb

    schema = pb.Schema(
        depot=pb.string_field(preset="city"),
        location=pb.geo_field(types="Point", region="CA"),
        zone=pb.geo_field(types="Polygon", size=0.5),
    )

    pb.preview(pb.generate_dataset(schema, n=100, seed=23, country="CA"))
    ```

    The locations are inside Canada's boundary, and the zones are polygons of about half a degree
    around the cities of the depots.
    """

    types: str | list[str] = "Point"
    region: Any = None
    size: float | None = None
    n_points: int | tuple[int, int] | None = None
    format: str = "wkt"

    # Set from `format=`: `"String"` for WKT and `"Binary"` for WKB
    dtype: str = field(default="String", init=False)

    # The geometry types as they're written in `GEO_TYPES`, the `(min, max)` of `n_points=`, and
    # the region as `pointblank._geo_region.parse_region()` reads it
    _types: tuple[str, ...] = field(default=(), init=False, repr=False, compare=False)
    _n_points: tuple[int, int] | None = field(default=None, init=False, repr=False, compare=False)
    _region: Any = field(default=None, init=False, repr=False, compare=False)

    def _validate(self) -> None:
        """Validate geometry field constraints."""
        super()._validate()

        # Validate the format, which sets the dtype
        if self.format not in GEO_FORMATS:
            raise ValueError(f"format must be 'wkt' or 'wkb', got {self.format!r}")
        self.dtype = GEO_FORMATS[self.format]

        # Validate the geometry types (in any case, each kept once)
        names = [self.types] if isinstance(self.types, str) else self.types
        if (
            not isinstance(names, (list, tuple))
            or not names
            or not all(isinstance(name, str) for name in names)
        ):
            raise ValueError(
                "types must be a geometry type (e.g., 'Point') or a non-empty list of them, "
                f"got {self.types!r}"
            )
        known = {geom_type.lower(): geom_type for geom_type in GEO_TYPES}
        unknown = [name for name in names if name.lower() not in known]
        if unknown:
            raise ValueError(
                f"Unknown geometry type '{unknown[0]}'. Available types: {', '.join(GEO_TYPES)}"
            )
        self._types = tuple(dict.fromkeys(known[name.lower()] for name in names))

        # Validate the size
        if self.size is not None and (
            isinstance(self.size, bool)
            or not isinstance(self.size, numbers.Real)
            or not 0 < self.size <= 90
        ):
            raise ValueError(
                f"size must be a number of degrees greater than 0 and at most 90, got {self.size!r}"
            )

        # Validate the number of vertices
        self._n_points = None
        if self.n_points is not None:
            bounds = (
                (self.n_points, self.n_points)
                if isinstance(self.n_points, int)
                else tuple(self.n_points)
                if isinstance(self.n_points, (list, tuple))
                else ()
            )
            if (
                len(bounds) != 2
                or not all(isinstance(v, int) and not isinstance(v, bool) for v in bounds)
                or not 2 <= bounds[0] <= bounds[1]
            ):
                raise ValueError(
                    "n_points must be a number of vertices (at least 2) or a (min, max) tuple of "
                    f"them, got {self.n_points!r}"
                )
            self._n_points = (bounds[0], bounds[1])
            if bounds[1] < 3 and any(t.endswith("Polygon") for t in self._types):
                raise ValueError(
                    f"A polygon has at least 3 vertices, but n_points is {self.n_points!r}"
                )

        # Check that the vertices of the lines and polygons are far enough apart for 6 decimals
        for geom_type in self._types:
            if geom_type in ("Point", "MultiPoint"):
                continue
            extent = self.extent
            if geom_type.startswith("Multi"):
                extent *= _GEO_PART_SHARE / GEO_MULTI_PARTS[1]
            most = self.vertex_range(geom_type)[1]
            if extent / most < _GEO_MIN_EXTENT_PER_VERTEX:
                raise ValueError(
                    f"A {geom_type} of size={self.extent} with up to {most} vertices is too small "
                    "for coordinates with 6 decimals: use a larger size= or fewer n_points="
                )

        # Validate the region (a country code, a bounding box, or a polygon)
        self._region = None
        if self.region is not None:
            from pointblank.generate.geometry import parse_geo_region

            self._region = parse_geo_region(self.region)

    @property
    def extent(self) -> float:
        """The extent of a line or polygon, in degrees (`size=`, or its default)."""
        return GEO_DEFAULT_SIZE if self.size is None else float(self.size)

    def vertex_range(self, geom_type: str) -> tuple[int, int]:
        """The `(min, max)` number of vertices of a line or of a polygon of the field."""
        polygon = geom_type.endswith("Polygon")
        if self._n_points is None:
            return GEO_DEFAULT_N_POINTS["polygon" if polygon else "line"]
        low, high = self._n_points
        return (max(low, 3), high) if polygon else (low, high)


def geo_field(
    types: str | list[str] = "Point",
    region: Any = None,
    size: float | None = None,
    n_points: int | tuple[int, int] | None = None,
    format: Literal["wkt", "wkb"] = "wkt",
    nullable: bool = False,
    null_probability: float = 0.0,
    unique: bool = False,
    generator: Callable[[], Any] | None = None,
) -> GeoField:
    """
    Create a geometry column specification for use in a schema.

    The `geo_field()` function defines a column of geometries (points, lines, polygons, and their
    multi types) when generating synthetic data with `generate_dataset()`. The geometries are in
    longitude and latitude (EPSG:4326), with 6 decimals, as WKT text or as WKB, so the geospatial
    validation steps (e.g., `col_vals_geo_valid()` and `col_vals_geo_in_region()`) can check
    them.

    With no `region=`, each geometry is placed in the bounds of the row's city (the city that the
    address presets of `string_field()` use, in the country of the `country=` of
    `generate_dataset()`), so a point is near the row's `city=`, `address=` and `latitude=`
    values. With `region=`, the geometries are placed at random inside the region: a country's
    bundled boundary, a bounding box, or a polygon.

    The lines and polygons are valid by construction: a polygon is star-shaped around its centre
    and a line is a monotone walk, so neither crosses itself, and the parts of a multi-geometry
    don't overlap. Faulty geometries for a test of the validation steps can come from a custom
    `generator=`.

    Parameters
    ----------
    types
        The geometry type: `"Point"` (the default), `"LineString"`, `"Polygon"`, `"MultiPoint"`,
        `"MultiLineString"`, or `"MultiPolygon"` (in any case). With a list of them, each row
        takes one of them at random.
    region
        Where the geometries go. It can be a country code (ISO 3166-1 alpha-2 or alpha-3, e.g.,
        `"CA"` or `"CAN"`), a list of them, or `"land"` (all of the bundled country boundaries,
        the same as `col_vals_geo_in_region()` uses), a bounding box `(xmin, ymin, xmax, ymax)`
        (with `xmin` greater than `xmax` for a box that crosses the antimeridian), or a polygon
        (WKT, GeoJSON, or a shapely geometry). Each geometry is inside the region, so the data
        passes `col_vals_geo_in_region()` with the same region. Default is `None` (in the bounds
        of the row's city).
    size
        The extent of a line or polygon, in degrees (up to `90`). A polygon's vertices are up to
        `size / 2` from its centre, and the parts of a multi-geometry together span about `size`.
        Has no effect on points. Default is `None` (`0.01`, about 1 km).
    n_points
        The number of vertices of each line or polygon (or of each part of a multi-geometry), as
        a number or a `(min, max)` tuple (each geometry takes a number at random between them). A
        polygon's closing point isn't counted, and a polygon has at least 3 vertices. Default is
        `None` (2 to 5 for a line, and 4 to 8 for a polygon).
    format
        `"wkt"` (the default) gives a `String` column of WKT, and `"wkb"` a `Binary` column of WKB.
        A WKT column is checked by the geospatial steps with their `format="wkt"`.
    nullable
        Whether the column can contain null values. Default is `False`.
    null_probability
        Probability of generating a null value for each row when `nullable=True`. Must be
        between `0.0` and `1.0`. Default is `0.0`.
    unique
        Whether all values must be unique. Default is `False`.
    generator
        Custom callable that generates values. When provided, it's used instead of the other
        constraints, while `unique=` and `nullable=` still apply. The callable should take no
        arguments and return a single value (WKT text for `format="wkt"`, WKB bytes for
        `format="wkb"`). It isn't controlled by the `seed=` of `generate_dataset()`, so it needs
        its own seeded random number generator for reproducible data.

    Returns
    -------
    GeoField
        A geometry field specification that can be passed to `Schema()`.

    Raises
    ------
    ValueError
        If `types` has an unknown geometry type, if `size` isn't a number greater than `0` and at
        most `90`, if `n_points` isn't a number of at least 2 or a `(min, max)` tuple of them (at
        least 3 for a polygon), if the vertices would be too close together for 6 decimals, if
        `format` isn't `"wkt"` or `"wkb"`, if `region` can't be read, or if `null_probability` is
        not between `0.0` and `1.0`. When the data is generated, a `ValueError` is raised if a
        line or polygon of `size` can't be placed inside `region`.
    ImportError
        When the data is generated, if `format="wkb"` or a `region=` of countries or of a polygon
        is used without shapely 2.1.1 or later. Points and shapes as WKT, with no `region=` or a
        bounding box, need nothing installed.

    Examples
    --------
    With no `region=`, the points are near each row's city, in the country given to
    `generate_dataset()`:

    ```{python}
    import pointblank as pb

    schema = pb.Schema(
        depot=pb.string_field(preset="city"),
        location=pb.geo_field(),
    )

    depots = pb.generate_dataset(schema, n=20, seed=23, country="CA")

    pb.preview(depots)
    ```

    Each point is in the bounds of its depot's city, so the points also pass a check against
    Canada's boundary (with `format="wkt"`, since the column is WKT text). In a larger dataset, a
    few points of a city on a coast or a border can fall just outside it; a `region=` of the
    country keeps every geometry inside.

    ```{python}
    (
        pb.Validate(data=depots)
        .col_vals_geo_in_region(columns="location", region="CA", format="wkt")
        .interrogate()
    )
    ```

    A `region=` places the geometries anywhere inside it. Here, polygons of about half a degree
    are inside Portugal's boundary, and lines with 3 to 6 vertices are inside a bounding box:

    ```{python}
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

    Several geometry types can share a column, and `format="wkb"` gives a `Binary` column, which
    the geospatial steps read as geometry without a `format=`:

    ```{python}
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

    Faulty geometries can come from a `generator=`. This one gives a polygon that crosses itself
    (a bow tie) in about one row in ten, which `col_vals_geo_valid()` finds:

    ```{python}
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

    The bow ties fail the step, and the other parcels pass. The generator has its own seeded
    `random.Random(0)`, since the `seed=` of `generate_dataset()` doesn't reach it.
    """
    return GeoField(
        types=types,
        region=region,
        size=size,
        n_points=n_points,
        format=format,
        nullable=nullable,
        null_probability=null_probability,
        unique=unique,
        generator=generator,
    )


# =============================================================================
# Profile Fields Helper
# =============================================================================

# All presets that can appear in any profile set
_PROFILE_PRESETS = frozenset(
    {
        "first_name",
        "last_name",
        "name",
        "email",
        "address",
        "city",
        "state",
        "postcode",
        "phone_number",
        "company",
        "job",
    }
)

# Name-related subsets for split_name validation
_SPLIT_NAME_PRESETS = frozenset({"first_name", "last_name"})
_COMBINED_NAME_PRESETS = frozenset({"name"})

# Base sets keyed by set name. Each list defines the column order.
# When split_name=True, "first_name"/"last_name" are used; when False, "name" is used.
_PROFILE_SETS: dict[str, list[str]] = {
    "minimal": ["first_name", "last_name", "email", "phone_number"],
    "standard": ["first_name", "last_name", "email", "city", "state", "postcode", "phone_number"],
    "full": [
        "first_name",
        "last_name",
        "email",
        "address",
        "city",
        "state",
        "postcode",
        "phone_number",
        "company",
        "job",
    ],
}

# Canonical ordering for all profile presets (used when include= adds new presets)
_PROFILE_ORDER = [
    "first_name",
    "last_name",
    "name",
    "email",
    "address",
    "city",
    "state",
    "postcode",
    "phone_number",
    "company",
    "job",
]

# Alias for Python's built-in set, since the parameter name `set` shadows it
# inside profile_fields().
_builtin_set = set


def profile_fields(
    *,
    set: Literal["minimal", "standard", "full"] = "standard",
    split_name: bool = True,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    prefix: str | None = None,
) -> dict[str, StringField]:
    """
    Create a dict of string field specifications representing a person profile.

    Returns a dictionary of `StringField` objects suitable for `**`-unpacking into a `Schema()`.
    Each field uses a preset that participates in the existing coherence system, so generated
    data will have coherent names, emails, addresses, and phone numbers within each row.

    Parameters
    ----------
    set
        The base set of profile fields to include. Options are `"minimal"` (name, email, phone;
        3-4 columns depending on `split_name=`), `"standard"` (name, email, city, state,
        postcode, phone; 6-7 columns), and `"full"` (name, email, address, city, state,
        postcode, phone, company, job; 9-10 columns). Default is `"standard"`.
    split_name
        Whether to split the name into separate `first_name` and `last_name` columns (`True`,
        the default) or use a single combined `name` column (`False`).
    include
        List of additional preset names to add to the base set. For example,
        `include=["company"]` adds a company column to the `"standard"` set. Presets already
        in the base set are silently ignored.
    exclude
        List of preset names to remove from the (possibly augmented) set. For example,
        `exclude=["postcode"]` removes the postcode column. Presets not in the set are silently
        ignored.
    prefix
        Optional string to prepend to every column name. For example, `prefix="customer_"`
        produces keys like `"customer_first_name"`, `"customer_email"`, etc. Each prefixed
        profile in a schema is a separate person, with its own name, location, and employer in
        each row. Other preset columns whose names start with the same prefix (e.g., a
        hand-written `"customer_city"` column) belong to that profile.

    Returns
    -------
    dict[str, StringField]
        A dictionary mapping column names to `StringField` objects, ordered logically (name fields
        first, then contact, address, phone, business).

    Raises
    ------
    ValueError
        If `set=` is not one of `"minimal"`, `"standard"`, or `"full"`; if `include=` or `exclude=`
        contain unknown preset names; if a preset appears in both `include=` and `exclude=`; or if
        `include=` contains name presets incompatible with the `split_name=` setting.

    Examples
    --------
    The default call returns the `"standard"` set of profile columns. The `**` operator unpacks the
    returned dictionary directly into `Schema()`, as if each `string_field()` call had been written
    by hand. All coherence rules apply automatically: emails are derived from names, and
    city/state/postcode/phone are internally consistent.

    ```{python}
    import pointblank as pb

    schema = pb.Schema(
        user_id=pb.int_field(unique=True),
        **pb.profile_fields(),
    )

    pb.preview(pb.generate_dataset(schema, n=100, seed=23))
    ```

    Use `set=` to control how many columns are generated. The `"minimal"` set includes only `name`,
    `email`, and `phone`, while `"full"` adds `address`, `company`, and `job`. Setting
    `split_name=False` collapses `first_name` and `last_name` into a single combined `name` column:

    ```{python}
    schema = pb.Schema(
        **pb.profile_fields(set="minimal", split_name=False),
        balance=pb.float_field(min_val=0, max_val=10000),
    )

    pb.preview(pb.generate_dataset(schema, n=50, seed=23))
    ```

    The `include=` and `exclude=` parameters let you customize the column set without switching to a
    different base set. Here we start from the `"full"` set but drop the business columns:

    ```{python}
    schema = pb.Schema(
        **pb.profile_fields(set="full", exclude=["company", "job"]),
    )

    pb.preview(pb.generate_dataset(schema, n=50, seed=23, country="DE"))
    ```

    The `prefix=` parameter prepends a string to every column name, which helps when the profile
    columns sit alongside other columns in a schema:

    ```{python}
    schema = pb.Schema(
        **pb.profile_fields(set="minimal", prefix="customer_"),
        order_total=pb.float_field(min_val=5.0, max_val=500.0, precision=2),
    )

    pb.preview(pb.generate_dataset(schema, n=50, seed=23))
    ```

    The emails are still derived from the names in each row. A schema can hold several prefixed
    profiles, and each one is a different person:

    ```{python}
    schema = pb.Schema(
        **pb.profile_fields(set="minimal", prefix="sender_"),
        **pb.profile_fields(set="minimal", prefix="recipient_"),
    )

    pb.preview(pb.generate_dataset(schema, n=50, seed=23))
    ```

    Each sender's email matches the sender's name and each recipient's email matches the
    recipient's name, but the sender and the recipient in a row are two independent people.
    """

    # --- Validate set parameter ---
    if set not in _PROFILE_SETS:
        raise ValueError(f"Invalid set '{set}'. Must be 'minimal', 'standard', or 'full'.")

    # --- Normalize include/exclude to lists ---
    include = list(include) if include is not None else []
    exclude = list(exclude) if exclude is not None else []

    # --- Validate preset names ---
    for preset_name in include:
        if preset_name not in _PROFILE_PRESETS:
            raise ValueError(
                f"Unknown preset '{preset_name}'. "
                f"Available profile presets: {sorted(_PROFILE_PRESETS)}"
            )

    for preset_name in exclude:
        if preset_name not in _PROFILE_PRESETS:
            raise ValueError(
                f"Unknown preset '{preset_name}'. "
                f"Available profile presets: {sorted(_PROFILE_PRESETS)}"
            )

    # --- Check for include/exclude conflicts ---
    overlap = _builtin_set(include) & _builtin_set(exclude)
    if overlap:
        conflicts = sorted(overlap)
        raise ValueError(
            f"Preset{'s' if len(conflicts) > 1 else ''} {', '.join(repr(p) for p in conflicts)} "
            f"{'appear' if len(conflicts) > 1 else 'appears'} in both include and exclude."
        )

    # --- Validate name preset compatibility with split_name ---
    if split_name:
        # split_name=True: cannot include "name" (the combined preset)
        if "name" in include:
            raise ValueError(
                "Use split_name=False to include 'name', "
                "or include 'first_name'/'last_name' instead."
            )
    else:
        # split_name=False: cannot include "first_name" or "last_name"
        bad = [p for p in include if p in _SPLIT_NAME_PRESETS]
        if bad:
            raise ValueError(
                f"Use split_name=True to include {'/'.join(repr(p) for p in sorted(bad))}, "
                "or include 'name' instead."
            )

    # --- Build the preset list ---
    # Start with the base set
    base = list(_PROFILE_SETS[set])

    # Apply split_name: replace first_name/last_name with name if needed
    if not split_name:
        base = ["name" if p == "first_name" else p for p in base if p != "last_name"]

    # Convert to an ordered set (preserving order)
    presets = dict.fromkeys(base)

    # Add includes (maintaining canonical order)
    for preset_name in include:
        presets[preset_name] = None

    # Remove excludes
    for preset_name in exclude:
        presets.pop(preset_name, None)

    # Sort by canonical order
    ordered_presets = [p for p in _PROFILE_ORDER if p in presets]

    # --- Build the result dict ---
    result: dict[str, StringField] = {}
    for preset_name in ordered_presets:
        col_name = f"{prefix}{preset_name}" if prefix else preset_name
        col_field = StringField(preset=preset_name)
        if prefix:
            col_field._coherence_group = prefix
        result[col_name] = col_field

    return result
