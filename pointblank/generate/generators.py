"""
Per-dtype value generators for synthetic data generation.
"""

from __future__ import annotations

import contextlib
import numbers
import random
import re
import string
from dataclasses import replace as dc_replace
from datetime import date, datetime, time, timedelta
from typing import TYPE_CHECKING, Any, Callable, cast

from pointblank._utils import _is_lib_present
from pointblank.countries import LocaleGenerator
from pointblank.field import Field, GeoField
from pointblank.generate.base import GeneratorConfig
from pointblank.generate.geometry import generate_geometry
from pointblank.generate.regex import generate_from_regex

if TYPE_CHECKING:
    pass

__all__ = ["generate_column", "generate_dataframe"]


# Integer dtype bounds
INTEGER_BOUNDS = {
    "Int8": (-(2**7), 2**7 - 1),
    "Int16": (-(2**15), 2**15 - 1),
    "Int32": (-(2**31), 2**31 - 1),
    "Int64": (-(2**63), 2**63 - 1),
    "UInt8": (0, 2**8 - 1),
    "UInt16": (0, 2**16 - 1),
    "UInt32": (0, 2**32 - 1),
    "UInt64": (0, 2**64 - 1),
}


def _get_locale_generator(
    country: str = "US", seed: int | None = None, weighted: bool = True
) -> LocaleGenerator:
    """Get a LocaleGenerator instance with the specified country."""
    return LocaleGenerator(country=country, seed=seed, weighted=weighted)


def _derive_seed(seed: int | None, *parts: str) -> int | None:
    """
    Derive the seed for one part of the generated data (a column, its nulls, a country, ...).

    Each part gets its own random sequence, so that, e.g., two columns with the same field don't
    get the same values. `random.Random` turns a string seed into an integer with SHA-512, so the
    derived seed is the same in every Python session (unlike `hash()` of a string). Without a seed
    there's nothing to derive, and every part is random.
    """
    if seed is None:
        return None
    return random.Random(":".join([str(seed), *parts])).getrandbits(32)


def _fill_bounds(low: Any, high: Any, default_low: Any, default_high: Any) -> tuple[Any, Any]:
    """
    Fill in the bounds that are `None` with the default ones. If the only given bound is outside of
    the default range, the other one is as far from it as the default range is long.
    """
    length = default_high - default_low
    try:
        if low is None:
            low = default_low if high is None or high >= default_low else high - length
        if high is None:
            high = default_high if low <= default_high else low + length
    except OverflowError:
        # The type has no values that far (e.g., dates after the year 9999)
        given = low if high is None else high
        end = type(given).max if high is None else type(given).min
        if isinstance(given, datetime):
            end = end.replace(tzinfo=given.tzinfo)
        low, high = (given, end) if high is None else (end, given)
    return low, high


def _generate_integer(field: Field, rng: random.Random, generator: Any | None = None) -> int:
    """Generate a random integer value respecting field constraints."""
    dtype_min, dtype_max = INTEGER_BOUNDS.get(field.dtype, (-(2**63), 2**63 - 1))

    min_val = getattr(field, "min_val", None)
    max_val = getattr(field, "max_val", None)

    min_val = min_val if min_val is not None else dtype_min
    max_val = max_val if max_val is not None else dtype_max

    # Clamp to dtype bounds
    min_val = max(min_val, dtype_min)
    max_val = min(max_val, dtype_max)

    return rng.randint(int(min_val), int(max_val))


def _round_within_bounds(value: float, precision: int, min_val: float, max_val: float) -> float:
    """Round a value to a number of decimal places, without going past the bounds it's within."""
    rounded = round(value, precision)
    step = 10.0**-precision
    if rounded > max_val:
        rounded = round(rounded - step, precision)
    elif rounded < min_val:
        rounded = round(rounded + step, precision)
    if not min_val <= rounded <= max_val:
        raise ValueError(
            f"No value with precision={precision} is between min_val ({min_val}) and "
            f"max_val ({max_val})."
        )
    return rounded


def _generate_float(field: Field, rng: random.Random, generator: Any | None = None) -> float:
    """Generate a random float value respecting field constraints."""
    # A latitude or longitude preset comes from the locale generator (the row's city)
    preset = getattr(field, "preset", None)
    if preset is not None:
        if generator is None:
            raise ValueError("LocaleGenerator instance required for preset generation")
        value = float(_generate_from_preset(preset, generator))
        precision = getattr(field, "precision", None)
        return value if precision is None else round(value, precision)

    min_val = getattr(field, "min_val", None)
    max_val = getattr(field, "max_val", None)
    precision = getattr(field, "precision", None)

    min_val, max_val = _fill_bounds(min_val, max_val, -1e10, 1e10)

    value = rng.uniform(float(min_val), float(max_val))

    if precision is not None:
        value = _round_within_bounds(value, precision, min_val, max_val)

    return value


def _generate_string(
    field: Field, rng: random.Random, generator: LocaleGenerator | None = None
) -> str:
    """Generate a random string value respecting field constraints."""
    # If using a preset, delegate to locale generator
    preset = getattr(field, "preset", None)
    if preset is not None:
        if generator is None:
            raise ValueError("LocaleGenerator instance required for preset generation")
        return _generate_from_preset(preset, generator)

    # If using a pattern, generate from regex
    pattern = getattr(field, "pattern", None)
    if pattern is not None:
        return _generate_from_pattern(pattern, rng)

    # Otherwise generate random alphanumeric string
    min_length = getattr(field, "min_length", None)
    max_length = getattr(field, "max_length", None)
    min_len, max_len = _fill_bounds(min_length, max_length, 1, 20)

    length = rng.randint(max(min_len, 0), max_len)
    chars = string.ascii_letters + string.digits
    return "".join(rng.choice(chars) for _ in range(length))


def _generate_from_preset(preset: str, generator: LocaleGenerator) -> str:
    """Generate a value using a LocaleGenerator preset."""
    # Map preset names to LocaleGenerator methods
    preset_mapping = {
        # Personal
        "name": generator.name,
        "name_full": generator.name_full,
        "first_name": generator.first_name,
        "last_name": generator.last_name,
        "gender": generator.gender,
        "email": generator.email,
        "phone_number": generator.phone_number,
        "address": generator.address,
        "city": generator.city,
        "state": generator.state,
        "country": generator.country,
        "country_code_2": generator.country_code_2,
        "country_code_3": generator.country_code_3,
        "postcode": generator.postcode,
        "latitude": generator.latitude,
        "longitude": generator.longitude,
        # Business
        "company": generator.company,
        "job": generator.job,
        "catch_phrase": generator.catch_phrase,
        # Internet
        "url": generator.url,
        "domain_name": generator.domain_name,
        "ipv4": generator.ipv4,
        "ipv6": generator.ipv6,
        "user_name": generator.user_name,
        "password": generator.password,
        # Text
        "text": generator.text,
        "sentence": generator.sentence,
        "paragraph": generator.paragraph,
        "word": generator.word,
        # Financial
        "credit_card_number": generator.credit_card_number,
        "credit_card_provider": generator.credit_card_provider,
        "iban": generator.iban,
        "currency_code": generator.currency_code,
        # Identifiers
        "uuid4": generator.uuid4,
        "md5": generator.md5,
        "sha1": generator.sha1,
        "sha256": generator.sha256,
        "ssn": generator.ssn,
        "license_plate": generator.license_plate,
        # Barcodes
        "ean8": generator.ean8,
        "ean13": generator.ean13,
        # Date/Time
        "date_this_year": generator.date_this_year,
        "date_this_decade": generator.date_this_decade,
        "date_between": generator.date_between,
        "date_range": generator.date_range,
        "future_date": generator.future_date,
        "past_date": generator.past_date,
        "time": generator.time,
        # Misc
        "color_name": generator.color_name,
        "file_name": generator.file_name,
        "file_extension": generator.file_extension,
        "mime_type": generator.mime_type,
        "user_agent": generator.user_agent,
        "locale_code": generator.locale_code,
    }

    gen_method: Any = preset_mapping.get(preset)
    if gen_method is None:
        raise ValueError(f"Unknown preset: {preset}")

    return str(gen_method())


def _generate_from_pattern(pattern: str, rng: random.Random) -> str:
    """Generate a string matching the given regex pattern."""
    return generate_from_regex(pattern, rng)


def _generate_boolean(field: Field, rng: random.Random, generator: Any | None = None) -> bool:
    """Generate a random boolean value."""
    p_true = getattr(field, "p_true", 0.5)
    return rng.random() < p_true


def _generate_date(field: Field, rng: random.Random, generator: Any | None = None) -> date:
    """Generate a random date value respecting field constraints."""
    min_date = getattr(field, "min_date", None)
    max_date = getattr(field, "max_date", None)

    if isinstance(min_date, str):
        min_date = date.fromisoformat(min_date)
    elif isinstance(min_date, datetime):
        min_date = min_date.date()

    if isinstance(max_date, str):
        max_date = date.fromisoformat(max_date)
    elif isinstance(max_date, datetime):
        max_date = max_date.date()

    # Default date range
    min_date, max_date = _fill_bounds(min_date, max_date, date(2000, 1, 1), date(2030, 12, 31))

    days_between = (max_date - min_date).days
    random_days = rng.randint(0, max(0, days_between))
    return min_date + timedelta(days=random_days)


def _generate_datetime(field: Field, rng: random.Random, generator: Any | None = None) -> datetime:
    """Generate a random datetime value respecting field constraints."""
    min_date = getattr(field, "min_date", None)
    max_date = getattr(field, "max_date", None)

    if isinstance(min_date, str):
        min_dt = datetime.fromisoformat(min_date)
    elif isinstance(min_date, date) and not isinstance(min_date, datetime):
        min_dt = datetime.combine(min_date, datetime.min.time())
    else:
        min_dt = min_date

    if isinstance(max_date, str):
        max_dt = datetime.fromisoformat(max_date)
    elif isinstance(max_date, date) and not isinstance(max_date, datetime):
        max_dt = datetime.combine(max_date, datetime.max.time())
    else:
        max_dt = max_date

    # Default datetime range (in the time zone of the given bound, if it has one)
    tz = next((dt.tzinfo for dt in (min_dt, max_dt) if dt is not None), None)
    min_dt, max_dt = _fill_bounds(
        min_dt,
        max_dt,
        datetime(2000, 1, 1, 0, 0, 0, tzinfo=tz),
        datetime(2030, 12, 31, 23, 59, 59, tzinfo=tz),
    )

    seconds_between = int((max_dt - min_dt).total_seconds())
    random_seconds = rng.randint(0, max(0, seconds_between))
    return min_dt + timedelta(seconds=random_seconds)


def _generate_duration(field: Field, rng: random.Random, generator: Any | None = None) -> timedelta:
    """Generate a random duration value, respecting field constraints."""
    min_duration = getattr(field, "min_duration", None)
    max_duration = getattr(field, "max_duration", None)

    # Parse min_duration
    if isinstance(min_duration, str):
        # Parse "HH:MM:SS" format
        parts = min_duration.split(":")
        if len(parts) == 3:
            hours, minutes, seconds = map(float, parts)
            min_d = timedelta(hours=hours, minutes=minutes, seconds=seconds)
        elif len(parts) == 2:
            minutes, seconds = map(float, parts)
            min_d = timedelta(minutes=minutes, seconds=seconds)
        else:
            min_d = timedelta(seconds=0)
    else:
        min_d = min_duration

    # Parse max_duration
    if isinstance(max_duration, str):
        # Parse "HH:MM:SS" format
        parts = max_duration.split(":")
        if len(parts) == 3:
            hours, minutes, seconds = map(float, parts)
            max_d = timedelta(hours=hours, minutes=minutes, seconds=seconds)
        elif len(parts) == 2:
            minutes, seconds = map(float, parts)
            max_d = timedelta(minutes=minutes, seconds=seconds)
        else:
            max_d = timedelta(days=30)
    else:
        max_d = max_duration

    # Default duration range
    min_d, max_d = _fill_bounds(min_d, max_d, timedelta(seconds=0), timedelta(days=30))

    # Generate random duration within range
    min_seconds = int(min_d.total_seconds())
    max_seconds = int(max_d.total_seconds())
    random_seconds = rng.randint(min_seconds, max(min_seconds, max_seconds))

    return timedelta(seconds=random_seconds)


def _generate_time(field: Field, rng: random.Random, generator: Any | None = None) -> time:
    """Generate a random time value (at second resolution), respecting field constraints."""
    min_time = getattr(field, "min_time", None)
    max_time = getattr(field, "max_time", None)

    # Parse min_time
    if min_time is None:
        min_t = time(0, 0, 0)
    elif isinstance(min_time, str):
        min_t = time.fromisoformat(min_time)
    else:
        min_t = min_time

    # Parse max_time
    if max_time is None:
        max_t = time(23, 59, 59)
    elif isinstance(max_time, str):
        max_t = time.fromisoformat(max_time)
    else:
        max_t = max_time

    # Convert to seconds since midnight for random generation
    min_seconds = min_t.hour * 3600 + min_t.minute * 60 + min_t.second
    max_seconds = max_t.hour * 3600 + max_t.minute * 60 + max_t.second

    # Generate random seconds within range
    random_seconds = rng.randint(min_seconds, max(min_seconds, max_seconds))

    # Convert back to time components
    hour = random_seconds // 3600
    minute = (random_seconds % 3600) // 60
    second = random_seconds % 60

    return time(hour, minute, second)


# Mapping from dtype to generator function
DTYPE_GENERATORS: dict[str, Callable[[Field, random.Random, Any | None], Any]] = {
    "Int8": _generate_integer,
    "Int16": _generate_integer,
    "Int32": _generate_integer,
    "Int64": _generate_integer,
    "UInt8": _generate_integer,
    "UInt16": _generate_integer,
    "UInt32": _generate_integer,
    "UInt64": _generate_integer,
    "Float32": _generate_float,
    "Float64": _generate_float,
    "String": _generate_string,
    "Boolean": _generate_boolean,
    "Date": _generate_date,
    "Datetime": _generate_datetime,
    "Duration": _generate_duration,
    "Time": _generate_time,
}


def _generate_value(field: Field, rng: random.Random, locale_gen: Any | None = None) -> Any:
    """Generate a single value for a field."""
    # Check for custom generator first
    if field.generator is not None:
        return field.generator()

    # Check for allowed values (categorical)
    allowed = getattr(field, "allowed", None)
    if allowed is not None:
        return rng.choice(allowed)

    # A geometry field has its own generator (its dtype is that of its format)
    if isinstance(field, GeoField):
        return generate_geometry(field, rng, locale_gen)

    # Use dtype-specific generator
    generator = DTYPE_GENERATORS.get(field.dtype)
    if generator is None:
        raise ValueError(f"No generator available for dtype: {field.dtype}")

    return generator(field, rng, locale_gen)


def _generate_unique_values(
    field: Field,
    n: int,
    rng: random.Random,
    locale_gen: Any | None = None,
    max_retries: int = 1000,
    exclude: set[Any] | None = None,
) -> list[Any]:
    """Generate n unique values for a field, none of them in `exclude` (if given)."""
    # Check if we can even generate enough unique values
    allowed = getattr(field, "allowed", None)
    if allowed is not None and len(set(allowed) - (exclude or set())) < n:
        used = f" ({len(set(allowed) & exclude)} already used)" if exclude else ""
        raise ValueError(
            f"Cannot generate {n} unique values from {len(allowed)} allowed values{used} "
            f"for field with allowed={allowed}"
        )

    seen: set[Any] = set(exclude or ())
    values: list[Any] = []
    consecutive_retries = 0

    while len(values) < n:
        value = _generate_value(field, rng, locale_gen)

        # Handle unhashable types
        try:
            value_key = value
            if isinstance(value, (list, dict)):
                value_key = str(value)

            if value_key not in seen:
                seen.add(value_key)
                values.append(value)
                consecutive_retries = 0
            else:
                consecutive_retries += 1
                if consecutive_retries > max_retries:
                    raise ValueError(
                        f"Unable to generate {n} unique values after {max_retries} "
                        f"consecutive retries. Generated {len(values)} unique values. "
                        "Consider relaxing constraints or reducing n."
                    )
        except TypeError:
            # Unhashable type, just append (can't check uniqueness easily)
            values.append(value)

    return values


def generate_column(
    field: Field,
    config: GeneratorConfig,
    exclude: set[Any] | None = None,
) -> list[Any]:
    """
    Generate a list of values for a single column.

    Parameters
    ----------
    field
        The Field specification for the column.
    config
        Generation configuration. Its `seed` is the column's own seed (`generate_dataframe()`
        derives one for each column from the dataset's seed and the column name).
    exclude
        Values that a column with `unique=True` must not use (e.g., the values already generated
        for the other countries of a multi-country dataset).

    Returns
    -------
    list
        List of generated values.
    """
    # Set up random number generator
    rng = random.Random(config.seed)

    # Set up locale generator if needed
    locale_gen = None
    preset = getattr(field, "preset", None)
    if preset is not None or _follows_row_location(field):
        # Use config country
        locale_gen = _get_locale_generator(cast(Any, config.country), config.seed, config.weighted)

    # Generate values
    if field.unique:
        values = _generate_unique_values(
            field, config.n, rng, locale_gen, config.max_unique_retries, exclude
        )
    else:
        values = [_generate_value(field, rng, locale_gen) for _ in range(config.n)]

    # Apply null probability
    if field.nullable and field.null_probability > 0:
        null_rng = random.Random(_derive_seed(config.seed, "nulls"))
        values = [None if null_rng.random() < field.null_probability else v for v in values]

    return values


# Presets that should share coherent context across columns
ADDRESS_RELATED_PRESETS = {
    "address",
    "city",
    "state",
    "postcode",
    "phone_number",
    "latitude",
    "longitude",
    "license_plate",
}
PERSON_RELATED_PRESETS = {
    "name",
    "name_full",
    "first_name",
    "last_name",
    "gender",
    "email",
    "user_name",
}
BUSINESS_RELATED_PRESETS = {"job", "company"}
CREDIT_CARD_RELATED_PRESETS = {"credit_card_number", "credit_card_provider"}

# Default working-age bounds applied when business coherence is active
_WORKING_AGE_MIN = 22
_WORKING_AGE_MAX = 65

# Pattern to detect age-like integer columns (case-insensitive)
_AGE_COLUMN_RE = re.compile(r"(?:^|_)age(?:$|_)", re.IGNORECASE)


def _follows_row_location(field: Field) -> bool:
    """Whether a field's values are near the row's city (a geometry field with no region)."""
    return isinstance(field, GeoField) and field.region is None


def _get_coherence_needs(fields: dict[str, Field]) -> tuple[bool, bool, bool, bool]:
    """Check what coherence is needed for the given fields."""
    needs_address = False
    needs_person = False
    needs_business = False
    needs_credit_card = False

    found_job = False
    found_company = False
    found_card_number = False
    found_card_provider = False

    for field in fields.values():
        preset = getattr(field, "preset", None)
        if preset in ADDRESS_RELATED_PRESETS or _follows_row_location(field):
            needs_address = True
        if preset in PERSON_RELATED_PRESETS:
            needs_person = True
        if preset == "job":
            found_job = True
        if preset == "company":
            found_company = True
        if preset == "credit_card_number":
            found_card_number = True
        if preset == "credit_card_provider":
            found_card_provider = True

    # Business coherence only needed when BOTH job and company are present
    if found_job and found_company:
        needs_business = True

    # Credit card coherence only needed when BOTH number and provider are present
    if found_card_number and found_card_provider:
        needs_credit_card = True

    return needs_address, needs_person, needs_business, needs_credit_card


def _generate_column_with_row_context(
    field: Field,
    config: GeneratorConfig,
    locale_gen: LocaleGenerator | None,
) -> list[Any]:
    """
    Generate column values with per-row context (location and/or person).

    This is used when columns need to share coherent data per row. As in `generate_column()`,
    `config.seed` is the column's own seed.
    """
    rng = random.Random(config.seed)

    values = []
    for i in range(config.n):
        if locale_gen is not None:
            locale_gen.set_row(i)
        values.append(_generate_value(field, rng, locale_gen))

    # Apply null probability
    if field.nullable and field.null_probability > 0:
        null_rng = random.Random(_derive_seed(config.seed, "nulls"))
        values = [None if null_rng.random() < field.null_probability else v for v in values]

    return values


def _generate_unique_columns_with_row_context(
    fields: dict[str, Field],
    config: GeneratorConfig,
    locale_gen: LocaleGenerator,
    exclude: dict[str, set[Any]] | None = None,
) -> dict[str, list[Any]]:
    """
    Generate a set of coherent columns together, honoring `unique=True` on any of them.

    Coherent values are derived from per-row context (person, location, etc.), so a duplicate
    in one column can't be fixed by simply drawing another value for that column alone. Instead,
    all coherent columns are generated row by row; when a row yields a value already seen in a
    unique column, the row's context is re-drawn and every coherent column is regenerated for
    that row, keeping the row internally consistent.

    Each column uses its own RNG seeded as in `_generate_column_with_row_context()` (with the
    column seed derived from `config.seed`, the dataset's seed), so rows generated before any
    collision are identical to those produced without `unique=True`. A unique column also avoids
    the values given for it in `exclude`.
    """
    col_seeds = {col_name: _derive_seed(config.seed, "column", col_name) for col_name in fields}
    rngs = {col_name: random.Random(col_seeds[col_name]) for col_name in fields}
    unique_cols = [col_name for col_name, field in fields.items() if field.unique]
    seen: dict[str, set[Any]] = {
        col_name: set((exclude or {}).get(col_name, ())) for col_name in unique_cols
    }
    data: dict[str, list[Any]] = {col_name: [] for col_name in fields}

    for i in range(config.n):
        locale_gen.set_row(i)
        retries = 0
        while True:
            row = {
                col_name: _generate_value(field, rngs[col_name], locale_gen)
                for col_name, field in fields.items()
            }
            if all(row[col_name] not in seen[col_name] for col_name in unique_cols):
                break
            retries += 1
            if retries > config.max_unique_retries:
                dup_cols = [col_name for col_name in unique_cols if row[col_name] in seen[col_name]]
                raise ValueError(
                    f"Unable to generate {config.n} unique values for column(s) "
                    f"{', '.join(repr(c) for c in dup_cols)} after {config.max_unique_retries} "
                    f"consecutive retries. Generated {i} unique values. "
                    "Consider relaxing constraints or reducing n."
                )
            locale_gen.reroll_row(i)

        for col_name, value in row.items():
            data[col_name].append(value)
        for col_name in unique_cols:
            seen[col_name].add(row[col_name])

    # Apply null probability
    for col_name, field in fields.items():
        if field.nullable and field.null_probability > 0:
            null_rng = random.Random(_derive_seed(col_seeds[col_name], "nulls"))
            data[col_name] = [
                None if null_rng.random() < field.null_probability else v for v in data[col_name]
            ]

    return data


def generate_dataframe(
    fields: dict[str, Field],
    config: GeneratorConfig,
) -> Any:
    """
    Generate a DataFrame with the specified fields.

    Parameters
    ----------
    fields
        Dictionary mapping column names to Field specifications.
    config
        Generation configuration.

    Returns
    -------
    DataFrame
        Generated DataFrame in the format specified by config.output.
    """
    # Dispatch: single-country fast path vs. multi-country mixing path (a list or dict with a
    # single country, such as `["US"]`, `["US", "US"]` or `{"US": 1.0}`, is the same as `"US"`)
    country = config.country
    if isinstance(country, str):
        weights = {country: 1.0}
    elif isinstance(country, list):
        weights = {c: 1.0 for c in country}
    elif isinstance(country, dict):
        weights = country
    else:
        raise TypeError(
            f"country must be str, list[str], or dict[str, float], got {type(country).__name__}"
        )

    if len(weights) == 1:
        data = _generate_single_country(fields, config, next(iter(weights)))
    else:
        data = _generate_multi_country(fields, config, weights)

    # Convert to requested output format
    return _to_output_format(data, config.output, fields)


def _get_coherence_groups(fields: dict[str, Field]) -> dict[str | None, dict[str, Field]]:
    """
    Split the preset fields (and the geometry fields that follow the row's city) into groups that
    each share one row context.

    Fields from a `profile_fields(prefix=)` call form a group keyed by the prefix, and other
    preset fields whose column names start with one of those prefixes join that group (e.g., a
    hand-written `customer_city` column joins the `"customer_"` profile). All remaining preset
    fields form the `None` group. Groups are ordered by their first column in the schema.
    """
    prefixes: list[str] = sorted(
        {
            group
            for field in fields.values()
            if (group := getattr(field, "_coherence_group", None)) is not None
        },
        key=len,
        reverse=True,
    )

    groups: dict[str | None, dict[str, Field]] = {}
    for col_name, field in fields.items():
        if getattr(field, "preset", None) is None and not _follows_row_location(field):
            continue
        group = getattr(field, "_coherence_group", None)
        if group is None:
            group = next((prefix for prefix in prefixes if col_name.startswith(prefix)), None)
        groups.setdefault(group, {})[col_name] = field

    return groups


def _generate_coherent_group(
    fields: dict[str, Field],
    config: GeneratorConfig,
    country: str,
    seed: int | None,
    exclude: dict[str, set[Any]] | None = None,
) -> dict[str, list[Any]]:
    """
    Generate the coherent columns of one coherence group, sharing one row context.

    Returns only the columns that take part in coherence; the other preset columns of the group
    are left to `generate_column()`. Unique columns avoid the values given for them in `exclude`.
    """
    needs_address, needs_person, needs_business, needs_credit_card = _get_coherence_needs(fields)
    if not (needs_address or needs_person or needs_business or needs_credit_card):
        return {}

    # Set up the shared locale generator for this group
    shared_locale_gen = _get_locale_generator(country, seed, config.weighted)
    if needs_address:
        shared_locale_gen.init_row_locations(config.n)
    if needs_person:
        shared_locale_gen.init_row_persons(config.n)
    if needs_business:
        # Business coherence also needs location context for templates like
        # "{city} General Hospital", so init locations if not already done
        if not needs_address:
            shared_locale_gen.init_row_locations(config.n)
        shared_locale_gen.init_row_employers(config.n)
    if needs_credit_card:
        shared_locale_gen.init_row_card_prefixes(config.n)

    # Determine which presets need row context
    coherent_presets = set()
    if needs_address:
        coherent_presets.update(ADDRESS_RELATED_PRESETS)
    if needs_person:
        coherent_presets.update(PERSON_RELATED_PRESETS)
    if needs_business:
        coherent_presets.update(BUSINESS_RELATED_PRESETS)
    if needs_credit_card:
        coherent_presets.update(CREDIT_CARD_RELATED_PRESETS)

    coherent_fields = {
        col_name: field
        for col_name, field in fields.items()
        if getattr(field, "preset", None) in coherent_presets
        or (needs_address and _follows_row_location(field))
    }

    # Coherent columns with `unique=True` must be generated together, row by row, so that a
    # duplicate can be resolved by re-drawing the row's shared context
    if any(field.unique for field in coherent_fields.values()):
        data = _generate_unique_columns_with_row_context(
            coherent_fields, config, shared_locale_gen, exclude
        )
    else:
        data = {
            col_name: _generate_column_with_row_context(
                field,
                dc_replace(config, seed=_derive_seed(config.seed, "column", col_name)),
                shared_locale_gen,
            )
            for col_name, field in coherent_fields.items()
        }

    # Clean up
    if needs_address or needs_business:
        shared_locale_gen.clear_row_locations()
    if needs_person:
        shared_locale_gen.clear_row_persons()
    if needs_business:
        shared_locale_gen.clear_row_employers()
    if needs_credit_card:
        shared_locale_gen.clear_row_card_prefixes()

    return data


def _generate_single_country(
    fields: dict[str, Field],
    config: GeneratorConfig,
    country: str,
    exclude: dict[str, set[Any]] | None = None,
) -> dict[str, list[Any]]:
    """
    Generate data for a single country (original code path).

    `exclude` maps a column with `unique=True` to values it must not use, so that the batches of a
    multi-country dataset don't repeat each other's values.
    """
    # The columns generated by `generate_column()` read the country from the config, so it must
    # be the single country code (not a one-element list or dict)
    config = dc_replace(config, country=country)

    groups = _get_coherence_groups(fields)

    # When business coherence is active, constrain age-like integer columns to
    # working-age range so generated data doesn't have 15-year-old professionals
    # or 85-year-old active employees with fictitious employers.
    if any(_get_coherence_needs(group_fields)[2] for group_fields in groups.values()):
        fields = dict(fields)  # shallow copy so we don't mutate the caller's dict
        for col_name, col_field in list(fields.items()):
            if col_field.is_integer() and _AGE_COLUMN_RE.search(col_name):
                cur_min = getattr(col_field, "min_val", None)
                cur_max = getattr(col_field, "max_val", None)
                new_min = (
                    max(cur_min, _WORKING_AGE_MIN) if cur_min is not None else _WORKING_AGE_MIN
                )
                new_max = (
                    min(cur_max, _WORKING_AGE_MAX) if cur_max is not None else _WORKING_AGE_MAX
                )
                # Only replace if the bounds actually changed
                if new_min != cur_min or new_max != cur_max:
                    fields[col_name] = dc_replace(
                        cast(Any, col_field), min_val=new_min, max_val=new_max
                    )

    # Each coherence group (e.g., the `customer_` and `seller_` profiles) gets its own row
    # context. The first group uses the base seed, so a schema with a single group generates the
    # same data as with one shared context; later groups get a seed derived from their prefix.
    coherent_data: dict[str, list[Any]] = {}
    for group, group_fields in groups.items():
        if not coherent_data:
            group_seed = config.seed
        else:
            group_seed = _derive_seed(config.seed, group or "")
        coherent_data.update(
            _generate_coherent_group(group_fields, config, country, group_seed, exclude)
        )

    # Generate data for each column; every column gets its own seed, derived from its name, so
    # columns don't share random sequences, and adding, removing or reordering columns doesn't
    # change the others
    data: dict[str, list[Any]] = {}
    for col_name, field in fields.items():
        if col_name in coherent_data:
            data[col_name] = coherent_data[col_name]
        else:
            column_config = dc_replace(config, seed=_derive_seed(config.seed, "column", col_name))
            data[col_name] = generate_column(field, column_config, (exclude or {}).get(col_name))

    return data


# ---------------------------------------------------------------------------
# Multi-country mixing helpers
# ---------------------------------------------------------------------------


def _allocate_rows(weights: dict[str, float], n: int) -> dict[str, int]:
    """Allocate *n* rows across countries proportionally to *weights*.

    Uses largest-remainder allocation so counts always sum to exactly *n*.
    """
    total_weight = sum(weights.values())
    # Initial allocation via floor
    allocations = {k: int(n * w / total_weight) for k, w in weights.items()}
    # Distribute remainder by largest fractional part
    remainder = n - sum(allocations.values())
    fractional = {k: (n * w / total_weight) - allocations[k] for k, w in weights.items()}
    for k in sorted(fractional, key=lambda x: fractional[x], reverse=True)[:remainder]:
        allocations[k] += 1
    return allocations


def _generate_multi_country(
    fields: dict[str, Field],
    config: GeneratorConfig,
    weights: dict[str, float],
) -> dict[str, list[Any]]:
    """Generate data mixing rows from multiple countries.

    Each row is pre-assigned to a country. Then each country's rows are
    generated as an independent single-country batch (preserving coherence).
    Finally the rows are interleaved (shuffled) or left in country blocks
    depending on ``config.shuffle``.
    """
    allocations = _allocate_rows(weights, config.n)

    # Filter out countries with 0 rows
    allocations = {k: v for k, v in allocations.items() if v > 0}

    if not allocations:
        # Edge case: n=0
        return {col_name: [] for col_name in fields}

    # Generate per-country data batches.  Each batch gets a deterministic seed
    # derived from the base seed and the country code so results are reproducible
    # (in any Python session) and independent across countries.
    country_batches: dict[str, dict[str, list[Any]]] = {}
    country_order = list(allocations.keys())

    # The values used so far by each unique column, so that a country's batch doesn't repeat the
    # values of the batches before it
    used: dict[str, set[Any]] = {
        col_name: set() for col_name, field in fields.items() if field.unique
    }
    for col_name in used:
        allowed = getattr(fields[col_name], "allowed", None)
        if allowed is not None and len(set(allowed)) < config.n:
            raise ValueError(
                f"Cannot generate {config.n} unique values from {len(allowed)} allowed values "
                f"for field with allowed={allowed}"
            )

    for idx, country_code in enumerate(country_order):
        n_rows = allocations[country_code]
        if n_rows == 0:
            continue

        # Derive a per-country seed so that adding/removing a country doesn't
        # change the data for the other countries.
        country_seed = _derive_seed(config.seed, "country", country_code)

        from dataclasses import replace as _dc_replace

        country_config = _dc_replace(config, n=n_rows, seed=country_seed, country=country_code)
        country_batches[country_code] = _generate_single_country(
            fields, country_config, country_code, used
        )
        for col_name, values in used.items():
            for value in country_batches[country_code][col_name]:
                with contextlib.suppress(TypeError):
                    if value is not None:
                        values.add(value)

    # Build row-index ordering.  Start with country blocks in dict order.
    row_indices: list[tuple[str, int]] = []
    for country_code in country_order:
        if country_code in country_batches:
            n_rows = allocations[country_code]
            for i in range(n_rows):
                row_indices.append((country_code, i))

    # Shuffle if requested (default)
    if config.shuffle:
        shuffle_rng = random.Random(config.seed)
        shuffle_rng.shuffle(row_indices)

    # Assemble final columns in the shuffled/block order
    data: dict[str, list[Any]] = {col_name: [] for col_name in fields}
    for country_code, local_row_idx in row_indices:
        batch = country_batches[country_code]
        for col_name in fields:
            data[col_name].append(batch[col_name][local_row_idx])

    return data


def _check_numeric_values(col_name: str, field: Field, values: list[Any]) -> None:
    """Check that a numeric column's values fit its field's dtype before the column is cast."""
    if field.is_integer():
        min_val, max_val = INTEGER_BOUNDS[field.dtype]
        for value in values:
            if value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, numbers.Integral)
                or not min_val <= int(value) <= max_val
            ):
                raise ValueError(
                    f"Column '{col_name}' has the dtype {field.dtype}, but it got the value "
                    f"{value!r}, which isn't an integer from {min_val} to {max_val}."
                )
    elif field.is_float():
        for value in values:
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise ValueError(
                    f"Column '{col_name}' has the dtype {field.dtype}, but it got the value "
                    f"{value!r}, which isn't a number."
                )


def _to_output_format(
    data: dict[str, list[Any]], output: str, fields: dict[str, Field] | None = None
) -> Any:
    """Convert a dict-of-lists to the requested output format.

    Numeric columns get the dtype of their field (e.g., `Int32` or `Float32`) rather than the
    `Int64`/`Float64` that would be inferred from Python values. In Polars, a column with no values
    gets its field's dtype too.
    """
    if output == "dict":
        return data

    # The numeric fields whose dtype is set explicitly (other dtypes are inferred correctly)
    numeric_fields = {
        col_name: field
        for col_name, field in (fields or {}).items()
        if field.is_numeric() and col_name in data
    }
    if output in ("polars", "pandas"):
        for col_name, field in numeric_fields.items():
            _check_numeric_values(col_name, field, data[col_name])

    if output == "polars":
        if not _is_lib_present("polars"):
            raise ImportError(
                "The Polars library is not installed but is required when specifying "
                '`output="polars"`.'
            )
        import polars as pl

        schema_overrides = {
            col_name: getattr(pl, field.dtype) for col_name, field in numeric_fields.items()
        }

        # A column with no values (no rows, or only nulls) would otherwise get the `Null` dtype;
        # it can be given its field's dtype as there's no value that could conflict with it
        empty_dtypes = {
            "String": pl.String,
            "Binary": pl.Binary,
            "Boolean": pl.Boolean,
            "Date": pl.Date,
            "Datetime": pl.Datetime("us"),
            "Duration": pl.Duration("us"),
            "Time": pl.Time,
        }
        for col_name, field in (fields or {}).items():
            if (
                field.dtype in empty_dtypes
                and col_name in data
                and all(value is None for value in data[col_name])
            ):
                schema_overrides[col_name] = empty_dtypes[field.dtype]

        return pl.DataFrame(data, schema_overrides=schema_overrides)

    if output == "pandas":
        if not _is_lib_present("pandas"):
            raise ImportError(
                "The Pandas library is not installed but is required when specifying "
                '`output="pandas"`.'
            )
        import pandas as pd

        columns: dict[str, Any] = dict(data)
        for col_name, field in numeric_fields.items():
            values = data[col_name]
            if field.is_float():
                # NumPy floats hold missing values as NaN
                dtype = field.dtype.lower()
            elif field.nullable or any(value is None for value in values):
                # A nullable integer column uses pandas' nullable dtype (e.g., `Int32`), since a
                # NumPy integer can't be missing (and would otherwise become `float64`)
                dtype = field.dtype
            else:
                dtype = field.dtype.lower()
            columns[col_name] = pd.Series(values, dtype=dtype)

        return pd.DataFrame(columns)

    raise ValueError(f"Unknown output format: {output}")
