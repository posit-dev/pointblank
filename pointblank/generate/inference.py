from __future__ import annotations

import datetime
import decimal
import math
import re
from typing import TYPE_CHECKING, Any

from pointblank.field import (
    FLOAT_DTYPES,
    INT_DTYPES,
    BoolField,
    DateField,
    DatetimeField,
    DurationField,
    Field,
    FloatField,
    GeoField,
    IntField,
    StringField,
    TimeField,
)

if TYPE_CHECKING:
    pass

__all__ = ["infer_fields_from_table"]

# ---------------------------------------------------------------------------
# Preset detection: column-name heuristics
# ---------------------------------------------------------------------------

# Normalize a column name to snake_case for matching. Handles:
# - camelCase / PascalCase: "firstName" -> "first_name"
# - dot/space separators: "first.name", "First Name" -> "first_name"
# - multiple separators: "First__Name" -> "first_name"
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def _normalize_col_name(name: str) -> str:
    """Normalize column name to lowercase snake_case for heuristic matching."""
    # Insert underscores at camelCase boundaries
    name = _CAMEL_SPLIT_RE.sub("_", name)
    # Replace dots, spaces, dashes with underscores
    name = re.sub(r"[\s.\-]+", "_", name)
    # Collapse multiple underscores
    name = re.sub(r"_+", "_", name)
    return name.lower().strip("_")


# Maps regex patterns (matched against normalized column names) to preset names.
# Order matters: more specific patterns should come first. Matches across camelCase, PascalCase,
# snake_case, dot.case, and abbreviations.
_NAME_TO_PRESET: list[tuple[re.Pattern[str], str | None]] = [
    # Identifiers
    (re.compile(r"(?:^|_)(?:uu|gu)?id$"), None),  # bare "id" columns → role, not preset
    (re.compile(r"(?:^|_)uuid(?:$|_|\d)"), "uuid4"),
    (re.compile(r"(?:^|_)guid(?:$|_|\d)"), "uuid4"),
    (re.compile(r"(?:^|_)iban(?:$|_|\d)"), "iban"),
    (re.compile(r"(?:^|_)ssn(?:$|_|\d)"), "ssn"),
    # Internet
    (re.compile(r"(?:^|_)ipv6(?:$|_)"), "ipv6"),
    (re.compile(r"(?:^|_)ipv4(?:$|_)"), "ipv4"),
    (re.compile(r"(?:^|_)(?:ip_addr|ip_address|ip)(?:$|_)"), "ipv4"),
    (re.compile(r"(?:^|_)(?:url|website|link|href|web|site|page|www)(?:$|_)"), "url"),
    (re.compile(r"(?:^|_)(?:domain|domain_name)(?:$|_)"), "domain_name"),
    (re.compile(r"(?:^|_)(?:user_?name|username|login)(?:$|_)"), "user_name"),
    # Email (before name patterns)
    (re.compile(r"(?:^|_)e?-?mail(?:$|_)"), "email"),
    (re.compile(r"(?:^|_)email_?addr(?:ess)?(?:$|_)"), "email"),
    # Phone
    (re.compile(r"(?:^|_)(?:phone|tel|telephone|mobile|cell|fax)(?:$|_|_?num)"), "phone_number"),
    # Address components (specific before generic)
    (re.compile(r"(?:^|_)(?:zip|postal|postcode|zip_?code|plz)(?:$|_)"), "postcode"),
    (
        re.compile(r"(?:^|_)(?:state|province|prov|region|division|district|land|pref)(?:$|_)"),
        "state",
    ),
    (re.compile(r"(?:^|_)(?:city|town|municipality|ort)(?:$|_)"), "city"),
    (re.compile(r"(?:^|_)(?:address|street|addr|strasse|rue)(?:$|_)"), "address"),
    (re.compile(r"(?:^|_)(?:country_?code|country_?cd|iso[23]|ctry)(?:$|_)"), "country_code_2"),
    (re.compile(r"(?:^|_)country(?:$|_)"), "country"),
    (re.compile(r"(?:^|_)(?:latitude|lat)(?:$|_)"), "latitude"),
    (re.compile(r"(?:^|_)(?:longitude|lng|lon|long)(?:$|_)"), "longitude"),
    # Person names (specific before generic)
    (re.compile(r"(?:^|_)(?:first_?name|fname|given_?name|vorname)(?:$|_)"), "first_name"),
    (
        re.compile(r"(?:^|_)(?:last_?name|lname|surname|family_?name|nachname)(?:$|_)"),
        "last_name",
    ),
    (re.compile(r"(?:^|_)(?:full_?name|name_full)(?:$|_)"), "name_full"),
    (re.compile(r"(?:^|_)name(?:$|_)"), "name"),
    # Business
    (re.compile(r"(?:^|_)(?:company|org|organization|employer|firma)(?:$|_)"), "company"),
    (re.compile(r"(?:^|_)(?:job|job_?title|position|occupation|beruf)(?:$|_)"), "job"),
    # Financial
    (re.compile(r"(?:^|_)(?:currency|curr|cy)(?:$|_)"), "currency_code"),
]

# Presets matched on the column name alone whose values are not personal data. A column that
# matches one of these but holds a small set of repeated values (e.g., a `region` column with
# three sales regions) is a categorical column, so its values are kept as `allowed=` instead of
# being replaced by the preset.
_CATEGORICAL_PRESETS: frozenset[str] = frozenset(
    {"state", "city", "country", "country_code_2", "currency_code", "company", "job"}
)

# Column-name patterns that indicate a role (not a preset) — used for
# inferring uniqueness and ID-like behavior on non-string columns too.
_ID_COLUMN_RE = re.compile(
    r"(?:^|_)(?:uu|gu)?id(?:$|_)|"  # id, uid, guid, uuid
    r"(?:^|_)\w+_id$|"  # user_id, order_id
    r"^id_\w+",  # id_user
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Preset detection: value-based validators
# ---------------------------------------------------------------------------

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)
_IPV4_RE = re.compile(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$")
_URL_RE = re.compile(r"^https?://")


def _validate_preset_values(preset: str, sample_values: list[str]) -> bool:
    """Check whether a sample of values is consistent with a preset.

    Uses proportion-based thresholds with different confidence levels for different presets.
    """
    if not sample_values:
        return False

    # Only validate presets where we have good heuristics
    validators: dict[str, tuple[re.Pattern[str], float]] = {
        "email": (_EMAIL_RE, 0.7),
        "uuid4": (_UUID_RE, 0.8),
        "ipv4": (_IPV4_RE, 0.8),
        "url": (_URL_RE, 0.7),
    }

    entry = validators.get(preset)
    if entry is None:
        # No validator for this preset — trust the name heuristic
        return True

    pattern, threshold = entry
    matches = sum(1 for v in sample_values if pattern.search(v))
    return matches / len(sample_values) >= threshold


def _validate_numeric_as_latitude(values: list[Any]) -> bool:
    """Check if numeric values fall within valid latitude bounds [-90, 90]."""
    non_null = [v for v in values if v is not None]
    if not non_null:
        return False
    within = sum(1 for v in non_null if -90 <= float(v) <= 90)
    return within / len(non_null) >= 0.9


def _validate_numeric_as_longitude(values: list[Any]) -> bool:
    """Check if numeric values fall within valid longitude bounds [-180, 180]."""
    non_null = [v for v in values if v is not None]
    if not non_null:
        return False
    within = sum(1 for v in non_null if -180 <= float(v) <= 180)
    return within / len(non_null) >= 0.9


def _detect_preset(col_name: str, sample_values: list[str]) -> str | None:
    """Detect a preset for a string column from its name and values.

    Uses a two-phase approach:

    1. Name heuristics with camelCase/snake_case/dot.case normalization
    2. Value-based validation with proportion thresholds
    """
    normalized = _normalize_col_name(col_name)

    for pattern, preset in _NAME_TO_PRESET:
        if preset is None:
            continue  # role-only patterns (e.g., bare "id")
        if pattern.search(normalized):
            # Validate against actual values
            if _validate_preset_values(preset, sample_values):
                return preset

    return None


def _detect_numeric_role(col_name: str, values: list[Any]) -> str | None:
    """Detect if a numeric column has a geographic role based on name + value bounds.

    Returns 'latitude' or 'longitude' if detected, None otherwise. Checks both column name patterns
    AND value bounds.
    """
    normalized = _normalize_col_name(col_name)

    if re.search(r"(?:^|_)(?:latitude|lat)(?:$|_)", normalized):
        if _validate_numeric_as_latitude(values):
            return "latitude"

    if re.search(r"(?:^|_)(?:longitude|lng|lon|long)(?:$|_)", normalized):
        if _validate_numeric_as_longitude(values):
            return "longitude"

    return None


def _is_id_column(col_name: str) -> bool:
    """Detect if a column name suggests it's an identifier/primary key.

    Recognizes patterns like "id", "user_id", "ID", "userId", "recordId", etc.
    """
    normalized = _normalize_col_name(col_name)
    return bool(_ID_COLUMN_RE.search(normalized))


# ---------------------------------------------------------------------------
# Per-dtype inference
# ---------------------------------------------------------------------------


def _infer_int_field(
    col_name: str,
    dtype_str: str,
    values: list[Any],
    null_count: int,
    total_count: int,
    categorical_threshold: int | float,
) -> IntField:
    """Infer an IntField from observed integer values."""
    non_null = [v for v in values if v is not None]

    kwargs: dict[str, Any] = {"dtype": _numeric_field_dtype(dtype_str, INT_DTYPES, "Int64")}

    if non_null:
        min_val = min(non_null)
        max_val = max(non_null)
        kwargs["min_val"] = int(min_val)
        kwargs["max_val"] = int(max_val)

        # Check uniqueness — also force unique if name looks like an ID column
        is_unique = len(non_null) > 1 and len(set(non_null)) == len(non_null)
        if is_unique or (_is_id_column(col_name) and is_unique):
            kwargs["unique"] = True

        # Categorical detection
        unique_count = len(set(non_null))
        threshold = (
            categorical_threshold
            if isinstance(categorical_threshold, int)
            else int(categorical_threshold * total_count)
        )
        if unique_count <= threshold and not kwargs.get("unique", False):
            kwargs["allowed"] = sorted(set(int(v) for v in non_null))
            # Remove min/max when using allowed
            kwargs.pop("min_val", None)
            kwargs.pop("max_val", None)

    # Nullability
    if null_count > 0:
        kwargs["nullable"] = True
        kwargs["null_probability"] = round(null_count / total_count, 4)

    return IntField(**kwargs)


def _infer_float_field(
    col_name: str,
    dtype_str: str,
    values: list[Any],
    null_count: int,
    total_count: int,
) -> FloatField:
    """Infer a FloatField from observed float values.

    A column detected as latitude/longitude (from both its name and the bounds of its values)
    gets the float preset of that role, so its coordinates stay numbers.

    The bounds come from the finite values only. A column without any has no `min_val` or
    `max_val`, so it's generated in the default range of a FloatField (about -10 billion to
    +10 billion).
    """
    finite = [v for v in values if v is not None and math.isfinite(v)]

    kwargs: dict[str, Any] = {"dtype": _numeric_field_dtype(dtype_str, FLOAT_DTYPES, "Float64")}

    # Check for geographic role (name + value bounds validation)
    geo_role = _detect_numeric_role(col_name, values)
    if geo_role in ("latitude", "longitude"):
        kwargs["preset"] = geo_role
        if null_count > 0:
            kwargs["nullable"] = True
            kwargs["null_probability"] = round(null_count / total_count, 4)
        return FloatField(**kwargs)

    if finite:
        kwargs["min_val"] = float(min(finite))
        kwargs["max_val"] = float(max(finite))

    # Nullability
    if null_count > 0:
        kwargs["nullable"] = True
        kwargs["null_probability"] = round(null_count / total_count, 4)

    return FloatField(**kwargs)


# The dtypes of a column of bytes that may be WKB (Polars' and Narwhals' `Binary`, and PyArrow's
# binary types, as in a pandas column with a PyArrow type)
_BINARY_DTYPES = frozenset({"binary", "large_binary", "binary_view"})


def _geometries(dtype_str: str, values: list[Any]) -> list[Any] | None:
    """
    The shapely geometries of a geometry column (a GeoPandas or Ibis geometry column, a pandas
    column of shapely geometries, or a column of WKB bytes), with `None` for a null; `None` if the
    column isn't one, or if shapely isn't installed.
    """
    from pointblank._geo import _is_shapely_geometry, _shapely_or_none

    d = dtype_str.lower().removesuffix("[pyarrow]")
    if d not in ("geometry", "object") and d not in _BINARY_DTYPES:
        return None
    non_null = [v for v in values if v is not None]
    if not non_null:
        return None
    shapely = _shapely_or_none()
    if shapely is None:
        return None
    if all(_is_shapely_geometry(v) for v in non_null):
        return list(values)
    if d == "geometry" or not all(isinstance(v, (bytes, bytearray, memoryview)) for v in non_null):
        return None
    # A column of bytes is of geometries only if every value is WKB
    decoded = shapely.from_wkb([bytes(v) for v in non_null], on_invalid="ignore")
    if any(geometry is None for geometry in decoded):
        return None
    geometries = iter(decoded)
    return [None if v is None else next(geometries) for v in values]


def _infer_geo_field(
    dtype_str: str,
    values: list[Any],
    null_count: int,
    total_count: int,
) -> GeoField | None:
    """
    Infer a GeoField (of WKB) from a geometry column: its geometry types, and, for a column in
    longitude and latitude, a bounding box around its geometries and their typical size. `None`
    if the column isn't of geometries (or if shapely isn't installed).
    """
    from pointblank.field import _GEO_MIN_EXTENT_PER_VERTEX, _GEO_PART_SHARE, GEO_MULTI_PARTS
    from pointblank.field import GEO_DEFAULT_SIZE, GEO_TYPES

    geometries = _geometries(dtype_str, values)
    if geometries is None:
        return None
    # pyrefly: ignore[missing-import]  # optional dependency
    import shapely

    non_null = [g for g in geometries if g is not None and not g.is_empty]
    kwargs: dict[str, Any] = {"format": "wkb"}

    # The geometry types, in the order of `GEO_TYPES` (other types, such as a geometry
    # collection, can't be generated)
    found = {g.geom_type for g in non_null}
    types = [geom_type for geom_type in GEO_TYPES if geom_type in found] or ["Point"]
    kwargs["types"] = types[0] if len(types) == 1 else types
    shapes = [g for g in non_null if g.geom_type in GEO_TYPES and "Point" not in g.geom_type]

    # The typical size of the lines and polygons (the median of their extents, with 2
    # significant digits), for a column in longitude and latitude
    size: float | None = None
    bounds: list[float] | None = None
    if non_null:
        bounds = [float(v) for v in shapely.total_bounds(non_null)]
        xmin, ymin, xmax, ymax = bounds
        if not (-180 <= xmin and xmax <= 180 and -90 <= ymin and ymax <= 90):
            bounds = None
    if bounds is not None:
        extents = sorted(max(b[2] - b[0], b[3] - b[1]) for b in (g.bounds for g in shapes))
        median = extents[len(extents) // 2] if extents else 0.0
        if median > 0:
            size = min(float(f"{median:.2g}"), 90.0)

    # The number of vertices of each line and polygon (a polygon's closing point isn't counted),
    # at most as many as fit the size with 6 decimals
    counts = [
        int(shapely.get_num_coordinates(part.exterior if part.geom_type == "Polygon" else part))
        - (part.geom_type == "Polygon")
        for g in shapes
        for part in shapely.get_parts(g)
    ]
    if counts:
        has_polygons = any(g.geom_type.endswith("Polygon") for g in shapes)
        least = 3 if has_polygons else 2
        share = (
            _GEO_PART_SHARE / GEO_MULTI_PARTS[1]
            if any(g.geom_type.startswith("Multi") for g in shapes)
            else 1.0
        )
        extent = GEO_DEFAULT_SIZE if size is None else size
        cap = int(extent * share / _GEO_MIN_EXTENT_PER_VERTEX)
        if cap < least:
            # (geometries too small for even the fewest vertices are generated a little larger)
            size = float(f"{least * _GEO_MIN_EXTENT_PER_VERTEX / share * 1.1:.2g}")
            cap = least
        most = max(least, min(max(counts), cap))
        kwargs["n_points"] = (min(max(min(counts), 2), most), most)

    # A bounding box around all of the geometries, with each side at least twice the size, so a
    # geometry fits inside it
    if bounds is not None:
        xmin, ymin, xmax, ymax = bounds
        pad = 2 * (GEO_DEFAULT_SIZE if size is None else size)
        if xmax - xmin < pad:
            mid = (xmin + xmax) / 2
            xmin, xmax = max(mid - pad / 2, -180.0), min(mid + pad / 2, 180.0)
        if ymax - ymin < pad:
            mid = (ymin + ymax) / 2
            ymin, ymax = max(mid - pad / 2, -90.0), min(mid + pad / 2, 90.0)
        kwargs["region"] = tuple(round(v, 6) for v in (xmin, ymin, xmax, ymax))
    if size is not None:
        kwargs["size"] = size

    if null_count > 0:
        kwargs["nullable"] = True
        kwargs["null_probability"] = round(null_count / total_count, 4)
    wkb = [g.wkb for g in non_null]
    if len(wkb) > 1 and len(set(wkb)) == len(wkb) == total_count - null_count:
        kwargs["unique"] = True

    return GeoField(**kwargs)


def _infer_string_field(
    col_name: str,
    values: list[Any],
    null_count: int,
    total_count: int,
    categorical_threshold: int | float,
    detect_presets: bool,
) -> StringField:
    """Infer a StringField from observed string values."""
    non_null = [str(v) for v in values if v is not None]
    unique_count = len(set(non_null))
    threshold = (
        categorical_threshold
        if isinstance(categorical_threshold, int)
        else int(categorical_threshold * total_count)
    )
    # A small set of values with at least one repeat is categorical
    is_categorical = unique_count <= threshold and unique_count < len(non_null)

    kwargs: dict[str, Any] = {}

    # Try preset detection first
    if detect_presets and non_null:
        sample = non_null[:200]  # sample for validation
        preset = _detect_preset(col_name, sample)
        # A name-matched, non-personal preset gives way to the observed values when the column
        # is categorical (e.g., a `region` column with three repeated values)
        if preset in _CATEGORICAL_PRESETS and is_categorical:
            preset = None
        if preset is not None:
            kwargs["preset"] = preset
            # When using a preset, skip length/allowed inference
            if null_count > 0:
                kwargs["nullable"] = True
                kwargs["null_probability"] = round(null_count / total_count, 4)
            if len(non_null) > 1 and len(set(non_null)) == len(non_null):
                kwargs["unique"] = True
            return StringField(**kwargs)

    # Categorical detection
    if non_null:
        if unique_count <= threshold:
            kwargs["allowed"] = sorted(set(non_null))
        else:
            # Length constraints
            lengths = [len(s) for s in non_null]
            kwargs["min_length"] = min(lengths)
            kwargs["max_length"] = max(lengths)

            # Uniqueness
            if len(non_null) > 1 and unique_count == len(non_null):
                kwargs["unique"] = True

    # Nullability
    if null_count > 0:
        kwargs["nullable"] = True
        kwargs["null_probability"] = round(null_count / total_count, 4)

    return StringField(**kwargs)


def _infer_bool_field(
    values: list[Any],
    null_count: int,
    total_count: int,
) -> BoolField:
    """Infer a BoolField from observed boolean values."""
    non_null = [v for v in values if v is not None]

    kwargs: dict[str, Any] = {}

    if non_null:
        true_count = sum(1 for v in non_null if v)
        kwargs["p_true"] = round(true_count / len(non_null), 4)

    # Nullability
    if null_count > 0:
        kwargs["nullable"] = True
        kwargs["null_probability"] = round(null_count / total_count, 4)

    return BoolField(**kwargs)


def _infer_date_field(
    values: list[Any],
    null_count: int,
    total_count: int,
) -> DateField:
    """Infer a DateField from observed date values."""
    non_null = [v for v in values if v is not None]

    kwargs: dict[str, Any] = {}

    if non_null:
        kwargs["min_date"] = min(non_null)
        kwargs["max_date"] = max(non_null)

    # Nullability
    if null_count > 0:
        kwargs["nullable"] = True
        kwargs["null_probability"] = round(null_count / total_count, 4)

    return DateField(**kwargs)


def _infer_datetime_field(
    values: list[Any],
    null_count: int,
    total_count: int,
) -> DatetimeField:
    """Infer a DatetimeField from observed datetime values."""
    non_null = [v for v in values if v is not None]

    kwargs: dict[str, Any] = {}

    if non_null:
        kwargs["min_date"] = min(non_null)
        kwargs["max_date"] = max(non_null)

    # Nullability
    if null_count > 0:
        kwargs["nullable"] = True
        kwargs["null_probability"] = round(null_count / total_count, 4)

    return DatetimeField(**kwargs)


def _infer_duration_field(
    values: list[Any],
    null_count: int,
    total_count: int,
) -> DurationField:
    """Infer a DurationField from observed duration values."""
    non_null = [v for v in values if v is not None]

    kwargs: dict[str, Any] = {}

    if non_null:
        kwargs["min_duration"] = min(non_null)
        kwargs["max_duration"] = max(non_null)

    # Nullability
    if null_count > 0:
        kwargs["nullable"] = True
        kwargs["null_probability"] = round(null_count / total_count, 4)

    return DurationField(**kwargs)


def _infer_time_field(
    values: list[Any],
    null_count: int,
    total_count: int,
) -> TimeField:
    """Infer a TimeField from observed time-of-day values."""
    non_null = [v for v in values if v is not None]

    kwargs: dict[str, Any] = {}

    if non_null:
        kwargs["min_time"] = min(non_null)
        kwargs["max_time"] = max(non_null)

    # Nullability
    if null_count > 0:
        kwargs["nullable"] = True
        kwargs["null_probability"] = round(null_count / total_count, 4)

    return TimeField(**kwargs)


# ---------------------------------------------------------------------------
# Dtype classification helpers
# ---------------------------------------------------------------------------


def _classify_dtype(dtype_str: str) -> str:
    """Classify a dtype string into a category: int, float, string, bool, date, datetime, duration,
    or time.

    The names are matched whole (or by their start), since a nested type's name includes the name
    of its elements (e.g., `List(Int64)` or `struct<x: int64>`), and a type that isn't one of these
    is a string.
    """
    # A pandas column with an Arrow type has a name like `int64[pyarrow]`
    d = dtype_str.lower().removesuffix("[pyarrow]")

    if re.fullmatch(r"u?int(8|16|32|64|128)?", d):
        return "int"
    if re.fullmatch(r"float(16|32|64)?|double|halffloat", d) or d.startswith("decimal"):
        return "float"
    if d in ("bool", "boolean"):
        return "bool"
    if d.startswith(("datetime", "timestamp")):
        return "datetime"
    if d == "date" or d.startswith(("date32", "date64")):
        return "date"
    if d.startswith(("duration", "timedelta")):
        return "duration"
    if d == "time" or d.startswith(("time32", "time64")):
        return "time"
    # Default to string
    return "string"


def _numeric_field_dtype(dtype_str: str, field_dtypes: frozenset[str], default: str) -> str:
    """Get the dtype of a numeric field from that of its column (e.g., `Int32` for `int32`), or
    `default` if fields don't have it (e.g., for a decimal column)."""
    d = dtype_str.lower().removesuffix("[pyarrow]")
    # (PyArrow's name of the 32-bit type)
    d = "float32" if d == "float" else d
    return next((dtype for dtype in field_dtypes if dtype.lower() == d), default)


def _classify_values(values: list[Any]) -> str:
    """Classify the values of a column whose dtype doesn't say what they are (a pandas `object`
    column), in the categories of `_classify_dtype()`."""
    non_null = [v for v in values if v is not None]
    if not non_null:
        return "string"
    if all(isinstance(v, bool) for v in non_null):
        return "bool"
    if all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
        return "int"
    if all(
        isinstance(v, (int, float, decimal.Decimal)) and not isinstance(v, bool) for v in non_null
    ):
        return "float"
    # (a `datetime` is also a `date`, so it's checked first)
    if all(isinstance(v, datetime.datetime) for v in non_null):
        return "datetime"
    if all(isinstance(v, datetime.date) for v in non_null):
        return "date"
    if all(isinstance(v, datetime.time) for v in non_null):
        return "time"
    if all(isinstance(v, datetime.timedelta) for v in non_null):
        return "duration"
    return "string"


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def infer_fields_from_table(
    tbl: Any,
    *,
    categorical_threshold: int | float = 20,
    detect_presets: bool = True,
    sample_size: int | None = None,
) -> list[tuple[str, Field]]:
    """
    Inspect a table and infer Field objects for each column.

    Parameters
    ----------
    tbl
        A Polars DataFrame or LazyFrame, Pandas DataFrame, PyArrow table, PySpark DataFrame, or Ibis
        table (DuckDB, SQLite, etc.).
    categorical_threshold
        If a column has <= this many unique values (int) or this fraction of rows (float in 0..1),
        treat as categorical with `allowed=`.
    detect_presets
        Attempt to match string columns to known generation presets.
    sample_size
        If set, sample this many rows before analysis. None uses all rows.

    Returns
    -------
    list[tuple[str, Field]]
        List of (column_name, Field) tuples ready for Schema construction.
    """
    import narwhals as nw

    from pointblank._constants import IBIS_BACKENDS
    from pointblank._utils import _get_tbl_type

    table_type = _get_tbl_type(tbl)

    # Convert to a common representation via Narwhals or native APIs
    if table_type == "polars":
        col_names, col_dtypes, col_values = _extract_polars(tbl, sample_size)
    elif table_type == "pandas":
        col_names, col_dtypes, col_values = _extract_pandas(tbl, sample_size)
    elif table_type in IBIS_BACKENDS:
        col_names, col_dtypes, col_values = _extract_ibis(tbl, sample_size)
    else:
        # Try via Narwhals for other backends (Ibis/DuckDB, SQLite, etc.)
        try:
            nw_df = nw.from_native(tbl)
            col_names, col_dtypes, col_values = _extract_narwhals(nw_df, sample_size)
        except Exception:
            raise TypeError(
                f"Cannot infer fields from table type '{table_type}'. "
                "Supported types: Polars DataFrame or LazyFrame, Pandas DataFrame, PyArrow table, "
                "PySpark DataFrame, Ibis table."
            )

    # Infer a Field for each column
    total_count = len(col_values[0]) if col_values else 0
    result: list[tuple[str, Field]] = []

    for i, (name, dtype_str) in enumerate(zip(col_names, col_dtypes)):
        # Count NaN as missing, as the null checks do, whatever the backend
        values = [None if _is_nan(v) else v for v in col_values[i]]
        null_count = sum(1 for v in values if v is None)

        # A geometry column (of shapely geometries or of WKB) gets a geometry field
        geo_field = _infer_geo_field(dtype_str, values, null_count, total_count)
        if geo_field is not None:
            result.append((name, geo_field))
            continue

        category = _classify_dtype(dtype_str)
        if dtype_str == "object":
            category = _classify_values(values)

        if category == "int":
            field_obj = _infer_int_field(
                name, dtype_str, values, null_count, total_count, categorical_threshold
            )
        elif category == "float":
            field_obj = _infer_float_field(name, dtype_str, values, null_count, total_count)
        elif category == "string":
            field_obj = _infer_string_field(
                name, values, null_count, total_count, categorical_threshold, detect_presets
            )
        elif category == "bool":
            field_obj = _infer_bool_field(values, null_count, total_count)
        elif category == "date":
            field_obj = _infer_date_field(values, null_count, total_count)
        elif category == "datetime":
            field_obj = _infer_datetime_field(values, null_count, total_count)
        elif category == "duration":
            field_obj = _infer_duration_field(values, null_count, total_count)
        elif category == "time":
            field_obj = _infer_time_field(values, null_count, total_count)
        else:
            # Fallback: plain string
            field_obj = _infer_string_field(
                name, values, null_count, total_count, categorical_threshold, detect_presets
            )

        result.append((name, field_obj))

    return result


# ---------------------------------------------------------------------------
# Table extraction helpers
# ---------------------------------------------------------------------------


def _is_nan(value: Any) -> bool:
    """Return True for a float NaN (Python floats and NumPy `float64`, which subclasses `float`)."""
    return isinstance(value, float) and math.isnan(value)


def _extract_polars(
    tbl: Any, sample_size: int | None
) -> tuple[list[str], list[str], list[list[Any]]]:
    """Extract column info from a Polars DataFrame or LazyFrame."""
    import polars as pl

    # Collect a LazyFrame first, so that it's sampled the same way as a DataFrame
    if isinstance(tbl, pl.LazyFrame):
        tbl = tbl.collect()

    if sample_size is not None and len(tbl) > sample_size:
        tbl = tbl.sample(n=sample_size, seed=23)

    col_names = tbl.columns
    col_dtypes = [str(tbl.schema[c]) for c in col_names]
    col_values = [tbl[c].to_list() for c in col_names]
    return col_names, col_dtypes, col_values


def _extract_pandas(
    tbl: Any, sample_size: int | None
) -> tuple[list[str], list[str], list[list[Any]]]:
    """Extract column info from a Pandas DataFrame."""
    if sample_size is not None and len(tbl) > sample_size:
        tbl = tbl.sample(n=sample_size, random_state=42)

    col_names = list(tbl.columns)
    col_dtypes = [str(tbl[c].dtype) for c in col_names]

    col_values = []
    for c in col_names:
        # Convert pandas values, replacing NaN/NaT with None
        series = tbl[c]
        vals = []
        for v in series:
            try:
                import pandas as pd

                if pd.isna(v):
                    vals.append(None)
                else:
                    vals.append(v)
            except (TypeError, ValueError):
                vals.append(v)
        col_values.append(vals)

    return col_names, col_dtypes, col_values


def _extract_ibis(
    tbl: Any, sample_size: int | None
) -> tuple[list[str], list[str], list[list[Any]]]:
    """Extract column info from an Ibis table by executing it to a PyArrow table."""
    import narwhals as nw

    if sample_size is not None:
        tbl = tbl.head(sample_size)

    # (an interval column can't be given to PyArrow, so it's taken as text)
    intervals = {
        name: tbl[name].cast("string") for name, t in tbl.schema().items() if t.is_interval()
    }
    if intervals:
        tbl = tbl.mutate(**intervals)

    # (a geometry column can't be given to PyArrow without GeoArrow either, so it's taken as WKT
    # and read back as shapely geometries)
    geospatial = [name for name, t in tbl.schema().items() if t.is_geospatial()]
    if geospatial:
        tbl = tbl.mutate(**{name: tbl[name].as_text() for name in geospatial})

    # PyArrow keeps the column types (through pandas, an integer or boolean column with nulls
    # would become a float or object column, and a date column a datetime column)
    col_names, col_dtypes, col_values = _extract_narwhals(nw.from_native(tbl.to_pyarrow()), None)

    from pointblank._geo import _shapely_or_none

    shapely = _shapely_or_none()
    if shapely is not None:
        for name in geospatial:
            i = col_names.index(name)
            col_dtypes[i] = "geometry"
            col_values[i] = list(shapely.from_wkt(col_values[i]))
    return col_names, col_dtypes, col_values


def _extract_narwhals(
    nw_df: Any, sample_size: int | None
) -> tuple[list[str], list[str], list[list[Any]]]:
    """Extract column info from a Narwhals-wrapped DataFrame."""
    if sample_size is not None:
        nw_df = nw_df.head(sample_size)

    # Collect if lazy
    if hasattr(nw_df, "collect"):
        nw_df = nw_df.collect()

    schema = dict(nw_df.schema.items())
    col_names = list(schema.keys())
    col_dtypes = [str(v) for v in schema.values()]

    # Extract values through Narwhals, which works for any eager backend (e.g., PyArrow, whose
    # columns have neither `to_list()` nor `tolist()`)
    col_values = [nw_df[c].to_list() for c in col_names]

    return col_names, col_dtypes, col_values
