from __future__ import annotations

import math
import re
from typing import Any

from pointblank.adapters._base import MappedConstraint

# The methods whose `value=`, `left=`, and `right=` are bounds; only a number is exported as a
# bound, since a date or a `col()` reference can't be written in every format
_BOUND_METHODS = frozenset(
    {
        "col_vals_gt",
        "col_vals_ge",
        "col_vals_lt",
        "col_vals_le",
        "col_vals_between",
        "col_vals_outside",
    }
)

# The kinds of values that Pointblank dtypes hold, matched against the lowercase name of a dtype
# (the part before any `(`, `[`, or `<`, so that `Datetime(time_unit='us')`, `datetime64[ns]`,
# and `decimal(10, 2)` are matched by their names, and `List(Int64)` isn't an integer)
_DTYPE_KINDS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (kind, re.compile(pattern))
    for kind, pattern in (
        (
            "integer",
            r"u?int(8|16|32|64|128)?|u?integer|u?(big|small|tiny|huge)int|long|short|byte"
            r"|(integer|long|short|byte)type",
        ),
        ("number", r"float(16|32|64)?|double|real|decimal(128|256)?|numeric|number"),
        ("number", r"(float|double|decimal)type"),
        (
            "string",
            r"string|str|utf8|large_string|large_utf8|varchar|char|text|object|categorical"
            r"|category|enum|character varying|stringtype",
        ),
        ("boolean", r"bool|boolean|booleantype"),
        (
            "datetime",
            r"datetime|datetime64|timestamp( with(out)? time zone)?|timestamp_ntz|timestamp_tz"
            r"|timestamptz|timestamptype|timestampntztype",
        ),
        ("date", r"date|date32|date64|datetype"),
        ("time", r"time|time32|time64"),
        ("duration", r"duration|timedelta|timedelta64|interval"),
    )
)


def _dtype_kind(dtype: Any) -> str | None:
    """The kind of values a dtype holds, or `None` for a dtype of another kind.

    The kinds are `"integer"`, `"number"`, `"string"`, `"boolean"`, `"datetime"`, `"date"`,
    `"time"`, and `"duration"`. A dtype that holds other values (such as a list or a struct), or
    one that isn't recognized, has no kind.
    """
    name = re.split(r"[(\[<]", str(dtype), maxsplit=1)[0].strip().lstrip("!").lower()
    for kind, pattern in _DTYPE_KINDS:
        if pattern.fullmatch(name):
            return kind
    return None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_length(value: Any) -> bool:
    """Whether a value is a length for `col_vals_str_len()`: a whole number of at least 0."""
    return _is_number(value) and value >= 0 and value == int(value)


def _is_plain_value(value: Any) -> bool:
    return isinstance(value, str) or isinstance(value, bool) or _is_number(value)


def _step_columns(kwargs: dict[str, Any]) -> list[str] | None:
    """The names of the columns a step checks, or `None` if it doesn't give plain names."""
    columns = kwargs.get("columns", kwargs.get("column", kwargs.get("columns_subset")))
    if isinstance(columns, str):
        return [columns]
    if isinstance(columns, (list, tuple)) and columns and all(isinstance(c, str) for c in columns):
        return list(columns)
    return None


def _validate_step_kwargs(step_info: Any) -> dict[str, Any]:
    """The arguments of a step in a `Validate` plan, named as in the validation method."""
    method = step_info.assertion_type
    values = step_info.values
    kwargs: dict[str, Any] = {
        "columns": step_info.column,
        "na_pass": step_info.na_pass,
        "missing": step_info.missing,
        "pre": step_info.pre,
        "segments": step_info.segments,
        "active": step_info.active,
    }

    if method in ("col_vals_between", "col_vals_outside"):
        if isinstance(values, (list, tuple)) and len(values) == 2:
            kwargs["left"], kwargs["right"] = values
        if step_info.inclusive is not None:
            kwargs["inclusive"] = step_info.inclusive
    elif method in ("col_vals_in_set", "col_vals_not_in_set"):
        kwargs["set"] = values
    elif isinstance(values, dict):
        # As for `col_vals_regex()` (`pattern=`, `inverse=`), `col_vals_within_spec()`, and
        # `col_vals_str_len()` (`min_val=`, `max_val=`)
        keys = ("pattern", "inverse", "spec", "min_val", "max_val")
        kwargs.update({key: values[key] for key in keys if key in values})
    elif values is not None:
        kwargs["value"] = values

    return kwargs


def _exportable_kwargs(method: str, kwargs: dict[str, Any]) -> dict[str, Any] | None:
    """The arguments of a step in the form the exporters write, or `None` for a step to leave out.

    A step is left out when what it checks isn't a rule for the table's values as they are: it has
    `pre=` or `segments=`, it isn't active, or it lets documented missing values pass (`missing=`).
    Its columns become a list of names, and only the arguments that every format can hold are kept:
    a bound that's a number (not a date or a `col()` reference), a value or a set of values that
    are strings, numbers, or booleans (the set as a list, without `None`), a pattern that values
    must match (not one with `inverse=True`), and a spec.
    """
    if any(kwargs.get(key) is not None for key in ("pre", "segments", "missing")):
        return None
    if kwargs.get("active", True) is not True:
        return None

    columns = _step_columns(kwargs)
    if columns is None:
        return None

    exportable: dict[str, Any] = {"columns": columns, "na_pass": kwargs.get("na_pass") is True}

    for key in ("value", "left", "right"):
        value = kwargs.get(key)
        if _is_number(value) if method in _BOUND_METHODS else _is_plain_value(value):
            exportable[key] = value

    inclusive = kwargs.get("inclusive", (True, True))
    if isinstance(inclusive, (list, tuple)) and len(inclusive) == 2:
        exportable["inclusive"] = (inclusive[0] is not False, inclusive[1] is not False)

    values = kwargs.get("set")
    if isinstance(values, (list, tuple, set, frozenset)):
        if isinstance(values, (set, frozenset)):
            values = sorted(values, key=repr)
        values = [value for value in values if value is not None]
        if values and all(_is_plain_value(value) for value in values):
            exportable["set"] = values

    if isinstance(kwargs.get("pattern"), str) and not kwargs.get("inverse"):
        exportable["pattern"] = kwargs["pattern"]
    if isinstance(kwargs.get("spec"), str):
        exportable["spec"] = kwargs["spec"]

    if method == "col_vals_str_len":
        for key in ("min_val", "max_val"):
            if _is_length(kwargs.get(key)):
                exportable[key] = int(kwargs[key])

    return exportable


# The keywords for the length of a string (the same in every format that has them), and the
# arguments of `col_vals_str_len()` for them
_LENGTH_KEYWORDS = {"minLength": "min_val", "maxLength": "max_val"}


def _length_constraints(col_name: str, rules: dict[str, Any]) -> dict[str, MappedConstraint]:
    """The checks for the `minLength` and `maxLength` among the rules of a column, by keyword."""
    return {
        keyword: MappedConstraint(
            method="col_vals_str_len",
            kwargs={"columns": col_name, argument: int(rules[keyword]), "na_pass": True},
            source_description=f"{keyword}: {rules[keyword]}",
        )
        for keyword, argument in _LENGTH_KEYWORDS.items()
        if _is_length(rules.get(keyword))
    }


def _set_lengths(rules: dict[str, Any], kwargs: dict[str, Any]) -> None:
    """Write the bounds of a `col_vals_str_len()` step (the strictest ones, if there are more)."""
    for (keyword, argument), strictest in zip(_LENGTH_KEYWORDS.items(), (max, min)):
        if argument in kwargs:
            rules[keyword] = strictest(rules.get(keyword, kwargs[argument]), kwargs[argument])


def _with_nulls_allowed(values: list[Any]) -> list[Any]:
    """A set for `col_vals_in_set()` that lets nulls pass, as the source's rule does."""
    return values if any(value is None for value in values) else [*values, None]


def _deduplicated(constraints: list[MappedConstraint]) -> list[MappedConstraint]:
    """The constraints without repeats (e.g., `required` and a primary key on the same column)."""
    seen: set[str] = set()
    unique: list[MappedConstraint] = []
    for constraint in constraints:
        key = repr((constraint.method, sorted(constraint.kwargs.items())))
        if key not in seen:
            seen.add(key)
            unique.append(constraint)
    return unique


def _tighten_bound(rules: dict[str, Any], keyword: str, value: Any) -> None:
    """
    Write a bound of a column (`minimum`, `exclusiveMaximum`, ...) that a step sets, unless an
    earlier step has set a stricter one (the values have to meet both).
    """
    strictest = max if keyword.lower().endswith("minimum") else min
    rules[keyword] = strictest(rules.get(keyword, value), value)
