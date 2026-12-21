"""
Write the results of an interrogated validation to a JSON file (a results file), and read them back.

A results file holds one run of a validation: its metadata (the table name, label, times, ...), any
metadata given when writing it, and every step with its results. It holds no table and no data
extracts. Its values are kept as data, with a tag (a `"$type"` key) for those that JSON has no type
for (e.g., `{"$type": "col", "name": "b"}` for `col("b")`, or `{"$type": "tuple", "items": [1, 2]}`).
Values that can't be kept as data (functions, expressions, tables, and other objects) are kept as a
description, and come back as `StoredValue` objects, which are only for display.
"""

from __future__ import annotations

import dataclasses
import datetime
import decimal
import functools
import inspect
import json
import math
import os
import re
import sys
import uuid
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PurePath
from typing import Any, Callable, cast

# The name of the format (in every results file, to recognize one) and its version, which is
# increased whenever a change would keep an older version of Pointblank from reading the files
RESULTS_FORMAT = "pointblank-results"
RESULTS_FORMAT_VERSION = 1

_TYPE = "$type"

# The longest description kept for an object (whose text could be very long, e.g., a model's)
_MAX_TEXT = 2000

# The deepest nesting of values that's kept as data (anything deeper is kept as its description)
_MAX_DEPTH = 50

# The fields of a step, in the order of the file, as `(field in the file, _ValidationInfo field)`
_STEP_FIELDS = (
    ("i", "i"),
    ("i_o", "i_o"),
    ("step_key", "sha1"),
    ("measure_key", "measure_key"),
    ("assertion_type", "assertion_type"),
    ("column", "column"),
    ("values", "values"),
    ("inclusive", "inclusive"),
    ("na_pass", "na_pass"),
    ("missing", "missing"),
    ("pre", "pre"),
    ("segments", "segments"),
    ("thresholds", "thresholds"),
    ("label", "label"),
    ("brief", "brief"),
    ("autobrief", "autobrief"),
    ("dimension", "dimension"),
    ("expr_source", "expr_source"),
    ("active", "active"),
    ("eval_error", "eval_error"),
    ("all_passed", "all_passed"),
    ("n", "n"),
    ("n_passed", "n_passed"),
    ("n_failed", "n_failed"),
    ("f_passed", "f_passed"),
    ("f_failed", "f_failed"),
    ("measure", "measure"),
    ("baseline", "baseline"),
    ("trend", "trend"),
    ("warning", "warning"),
    ("error", "error"),
    ("critical", "critical"),
    ("failure_text", "failure_text"),
    ("time_processed", "time_processed"),
    ("proc_duration_s", "proc_duration_s"),
    ("notes", "notes"),
)


class _UnreadableResultsFile(ValueError):
    # Raised for a file that isn't a results file, or that can't be read as one (e.g., a file that's
    # still being written). The files of a directory or a glob pattern that raise it are skipped,
    # with a warning (see `_read_runs()`); `reason` is a short description for the warning
    def __init__(self, message: str, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


class _StoredComparison:
    # The comparison results of a `tbl_match()` or `tbl_reconcile()` step read from a results file
    # (in place of the `Comparison` object, for `get_json_report()`)

    def __init__(self, record: dict[str, Any]) -> None:
        self.record = record

    def to_dict(self, samples: bool = True, limit: int = 10) -> dict[str, Any]:
        return self.record


class StoredValue:
    """
    A value of a step that a results file keeps only as a description.

    Functions, expressions, tables, and other objects can't be kept in a results file as they are,
    so the file has a description of each of them: its kind (e.g., `"callable"`), its text (the
    source code of a function, the printed form of an expression, ...), and for some, a few fields
    (e.g., the columns that an expression uses). Reading the file gives a `StoredValue` object for
    each of them, which prints as its text. It's only for display: it can't be called or used to
    interrogate a table.
    """

    def __init__(self, record: dict[str, Any]) -> None:
        self._record = record
        self.kind: str = str(record.get(_TYPE))
        self.text: str = str(record.get("text", ""))
        self.fields: dict[str, Any] = {
            str(name): _decode(value) for name, value in (record.get("fields") or {}).items()
        }
        # The fields can be read as attributes, as on the original object (e.g., the `keywords=`
        # of a `functools.partial` object)
        for name, value in self.fields.items():
            if name.isidentifier() and not hasattr(self, name):
                setattr(self, name, value)

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return self.text

    def __eq__(self, other: object) -> bool:
        return isinstance(other, StoredValue) and other._record == self._record

    def __hash__(self) -> int:
        return hash(json.dumps(self._record, sort_keys=True, default=str))


def _pointblank_version() -> str:
    try:
        return version("pointblank")
    except PackageNotFoundError:  # pragma: no cover
        return "0.0.0"  # pragma: no cover


def _truncate(text: str) -> str:
    return text if len(text) <= _MAX_TEXT else text[: _MAX_TEXT - 1] + "…"


def _qualified_name(obj: Any) -> str:
    target = obj if inspect.isroutine(obj) or inspect.isclass(obj) else type(obj)
    module = getattr(target, "__module__", None)
    name = getattr(target, "__qualname__", None) or getattr(target, "__name__", None) or ""
    return f"{module}.{name}" if module and module != "builtins" else str(name)


def _printed_form(value: Any) -> str:
    # The printed form of a value, without the memory addresses (which differ in every session)
    try:
        text = repr(value)
    except Exception:  # pragma: no cover
        text = _qualified_name(value)  # pragma: no cover
    return re.sub(r" at 0x[0-9a-fA-F]+", "", text)


def _callable_source(fn: Any) -> str:
    # The text of a function: its source code where it can be found with certainty (a lambda as
    # just the lambda, not the line it's on), else its printed form (e.g., that of a scorer)
    from pointblank._step_keys import _function_source
    from pointblank.preprocessing import _RowPreservingFunction, _SqlFilter

    if isinstance(fn, _RowPreservingFunction):
        return f"row_preserving({_callable_source(fn.__wrapped__)})"
    if isinstance(fn, _SqlFilter):
        return fn._to_code()

    code = getattr(fn, "__code__", None)
    if code is not None:
        try:
            source = _function_source(fn, code)
        except Exception:  # pragma: no cover
            source = None
        if source is not None:
            return source

    return _printed_form(fn)


def _is_expression(value: Any) -> bool:
    # A Polars, Narwhals, Ibis, or PySpark expression (tables are found before this is checked)
    module = type(value).__module__.split(".")[0]
    return module in ("polars", "narwhals", "ibis", "pyspark")


def _is_missing_time(value: Any) -> bool:
    # Whether a value is a missing datetime, date, or duration, such as pandas' `NaT` (which is
    # the only one that isn't equal to itself)
    if not isinstance(value, (datetime.date, datetime.timedelta)):
        return False
    try:
        return value != value
    except Exception:  # pragma: no cover
        return False


def _table_type(value: Any) -> str | None:
    from pointblank._utils import _get_tbl_type

    try:
        return _get_tbl_type(value)
    except Exception:
        return None


def _thresholds_record(thresholds: Any) -> dict[str, Any] | None:
    if thresholds is None:
        return None
    record = {
        level: _encode(getattr(thresholds, level, None))
        for level in ("warning", "error", "critical")
    }
    # The `trend()` of the thresholds, as the arguments that differ from the defaults (only when
    # there is one, so that the record of other thresholds is as before)
    trend = getattr(thresholds, "trend", None)
    if trend is not None:
        record["trend"] = _encode(trend._as_dict())
    return record


def _thresholds_from_record(record: Any) -> Any:
    from pointblank.thresholds import Thresholds

    if record is None:
        return None
    trend = record.get("trend")
    return Thresholds(
        **{level: _decode(record.get(level)) for level in ("warning", "error", "critical")},
        trend=None if trend is None else _decode(trend),
    )


def _encode(value: Any, depth: int = 0) -> Any:
    """
    Get a value as JSON data, with a tag (a `"$type"` key) for those that JSON has no type for.
    """
    from pointblank._baseline import Anomaly, Baseline
    from pointblank._geo_region import Region
    from pointblank._nested import ListElements, ListLength
    from pointblank.column import Column, ColumnLiteral, ColumnSelector, ReferenceColumn
    from pointblank.geo import GeoMeasure, GeoPoint
    from pointblank.schema import Schema
    from pointblank.segments import Segment
    from pointblank.thresholds import Thresholds
    from pointblank.validate import _as_python_scalar

    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return float(value)
        return {_TYPE: "float", "value": "nan" if math.isnan(value) else str(value)}
    if isinstance(value, StoredValue):
        return dict(value._record)

    # A NumPy scalar is kept as the Python value
    numpy = sys.modules.get("numpy")
    if numpy is not None and isinstance(value, numpy.generic):
        return _encode(_as_python_scalar(value), depth)

    if depth > _MAX_DEPTH:
        return {_TYPE: "object", "class": _qualified_name(value), "text": _truncate(str(value))}

    if isinstance(value, decimal.Decimal):
        return {_TYPE: "decimal", "value": str(value)}
    if _is_missing_time(value):
        # A missing datetime or duration (pandas' `NaT`, which is a `datetime` and a `timedelta`)
        # is kept as `None`, since it has no ISO form to read back
        return None
    if isinstance(value, datetime.datetime):
        return {_TYPE: "datetime", "value": value.isoformat()}
    if isinstance(value, datetime.date):
        return {_TYPE: "date", "value": value.isoformat()}
    if isinstance(value, datetime.time):
        return {_TYPE: "time", "value": value.isoformat()}
    if isinstance(value, datetime.timedelta):
        return {_TYPE: "timedelta", "seconds": value.total_seconds()}
    if isinstance(value, PurePath):
        return {_TYPE: "path", "value": str(value)}
    if isinstance(value, list):
        return [_encode(item, depth + 1) for item in value]
    if isinstance(value, tuple):
        return {_TYPE: "tuple", "items": [_encode(item, depth + 1) for item in value]}
    if isinstance(value, (set, frozenset)):
        # Sorted, so that the same set is written the same way in every session
        items = [_encode(item, depth + 1) for item in value]
        items.sort(key=lambda item: json.dumps(item, sort_keys=True))
        return {_TYPE: "set", "items": items}
    if isinstance(value, dict):
        if all(isinstance(key, str) for key in value) and _TYPE not in value:
            return {key: _encode(item, depth + 1) for key, item in value.items()}
        return {
            _TYPE: "dict",
            "items": [
                [_encode(key, depth + 1), _encode(item, depth + 1)] for key, item in value.items()
            ],
        }
    if isinstance(value, (bytes, bytearray)):
        return {_TYPE: "bytes", "text": f"<{len(value):,} bytes>", "fields": {"size": len(value)}}

    # Pointblank's own values are kept as data
    if isinstance(value, ColumnLiteral):
        return {_TYPE: "col", "name": value.exprs}
    if isinstance(value, ReferenceColumn):
        return {_TYPE: "ref", "column": value.column_name}
    if isinstance(value, Baseline):
        return {
            _TYPE: "baseline",
            "stat": value.stat,
            "window": value.window,
            "min_runs": value.min_runs,
        }
    if isinstance(value, Anomaly):
        return {
            _TYPE: "anomaly",
            "window": value.window,
            "method": value.method,
            "k": value.k,
            "min_runs": value.min_runs,
        }
    if isinstance(value, (Column, ColumnSelector)):
        return {_TYPE: "column_selector", "text": repr(value)}
    if isinstance(value, ListLength):
        return {_TYPE: "list_len", "column": value.column}
    if isinstance(value, ListElements):
        return {_TYPE: "elements", "column": value.column, "how": value.how}
    if isinstance(value, GeoPoint):
        return {_TYPE: "geo_point", "lon": value.lon, "lat": value.lat}
    if isinstance(value, GeoMeasure):
        record = {
            _TYPE: "geo_measure",
            "measure": value._measure,
            "column": value.column,
            "format": value.format,
        }
        # (only an area or a length can be geodesic)
        return {**record, "geodesic": True} if value.geodesic else record
    if isinstance(value, Region):
        return _region_record(value, depth)
    if isinstance(value, Thresholds):
        return {_TYPE: "thresholds", **(_thresholds_record(value) or {})}
    if isinstance(value, Segment):
        return {_TYPE: "seg_group", "segments": _encode(value.segments, depth + 1)}
    if isinstance(value, Schema):
        columns = value.columns
        return {
            _TYPE: "schema",
            "columns": None
            if columns is None
            else [[_encode(part, depth + 1) for part in column] for column in columns],
        }

    # A table is kept as its type, an expression as its text (and the columns it uses), and a
    # function as its source code
    tbl_type = _table_type(value)
    if tbl_type is not None:
        return {_TYPE: "table", "text": f"<{tbl_type} table>", "fields": {"tbl_type": tbl_type}}
    if isinstance(value, functools.partial):
        return {
            _TYPE: "callable",
            "text": _truncate(_printed_form(value)),
            "fields": {
                "args": _encode(list(value.args), depth + 1),
                "keywords": _encode(dict(value.keywords), depth + 1),
            },
        }
    if _is_expression(value) and not callable(value):
        from pointblank._utils import _get_expr_alias, _get_expr_root_names

        return {
            _TYPE: "expr",
            "text": _truncate(str(value)),
            "fields": {"columns": _get_expr_root_names(value), "alias": _get_expr_alias(value)},
        }
    if callable(value) and not inspect.isclass(value):
        return {_TYPE: "callable", "text": _truncate(_callable_source(value))}

    record: dict[str, Any] = {
        _TYPE: "object",
        "class": _qualified_name(value),
        "text": _truncate(str(value)),
    }
    if dataclasses.is_dataclass(value) and not inspect.isclass(value):
        record["fields"] = {
            field.name: _encode(getattr(value, field.name, None), depth + 1)
            for field in dataclasses.fields(value)
        }
    return record


def _decode(value: Any) -> Any:
    """
    Get a value back from its JSON data (see `_encode()`).
    """
    from pointblank._baseline import Anomaly, Baseline
    from pointblank._nested import ListElements, ListLength
    from pointblank.column import ReferenceColumn, col
    from pointblank.geo import GeoPoint
    from pointblank.preprocessing import _SqlFilter
    from pointblank.schema import Schema
    from pointblank.segments import Segment

    if isinstance(value, list):
        return [_decode(item) for item in value]
    if not isinstance(value, dict):
        return value

    kind = value.get(_TYPE)
    if kind is None:
        return {key: _decode(item) for key, item in value.items()}

    if kind == "float":
        return float(value["value"])
    if kind == "decimal":
        return decimal.Decimal(value["value"])
    if kind in ("datetime", "date", "time") and value.get("value") == "NaT":
        # A missing datetime written as "NaT" (by development versions of Pointblank)
        return None
    if kind == "datetime":
        return datetime.datetime.fromisoformat(value["value"])
    if kind == "date":
        return datetime.date.fromisoformat(value["value"])
    if kind == "time":
        return datetime.time.fromisoformat(value["value"])
    if kind == "timedelta":
        return datetime.timedelta(seconds=value["seconds"])
    if kind == "path":
        return Path(value["value"])
    if kind == "tuple":
        return tuple(_decode(item) for item in value["items"])
    if kind == "set":
        return {_decode(item) for item in value["items"]}
    if kind == "dict":
        return {_decode(key): _decode(item) for key, item in value["items"]}
    if kind == "col":
        return col(value["name"])
    if kind == "ref":
        return ReferenceColumn(column_name=value["column"])
    if kind == "baseline":
        return Baseline(
            stat=value.get("stat", "last"),
            window=value.get("window"),
            min_runs=value.get("min_runs", 1),
        )
    if kind == "anomaly":
        return Anomaly(
            window=value.get("window", 30),
            method=value.get("method", "mad"),
            k=value.get("k"),
            min_runs=value.get("min_runs", 5),
        )
    if kind == "thresholds":
        return _thresholds_from_record(value)
    if kind == "seg_group":
        return Segment(segments=_decode(value["segments"]))
    if kind == "sql_filter":
        return _SqlFilter(value["condition"])
    if kind == "geo_point":
        return GeoPoint(lon=value["lon"], lat=value["lat"])
    if kind == "geo_measure":
        from pointblank import geo

        geodesic = {"geodesic": True} if value.get("geodesic") else {}
        return getattr(geo, value["measure"])(
            value["column"], format=value.get("format"), **geodesic
        )
    if kind == "geo_region":
        return _region_from_record(value)
    if kind == "list_len":
        return ListLength(value["column"])
    if kind == "elements":
        return ListElements(value["column"], how=value.get("how", "all"))
    if kind == "schema":
        schema = Schema.__new__(Schema)
        columns = value.get("columns")
        schema.columns = (
            None
            if columns is None
            else [tuple(_decode(part) for part in column) for column in columns]
        )
        schema.tbl = None
        return schema

    # Functions, expressions, tables, other objects, and kinds of values from a later version of
    # the format are kept as their description
    return StoredValue(value)


def _region_record(region: Any, depth: int) -> dict[str, Any]:
    """
    Get the region of a `col_vals_geo_in_region()` step as JSON data. A geometry region keeps its
    WKT (or, if shapely wasn't installed to read it, the text it was given as), and a table region
    keeps only its name and counts, since the union of its polygons could be large. A region in
    each row keeps its column (and the table's column of keys, without the polygons).
    """
    record: dict[str, Any] = {
        _TYPE: "geo_region",
        "kind": region.kind,
        "bbox": None if region.bbox is None else list(region.bbox),
        "code": region.code,
        "codes": None if region.codes is None else list(region.codes),
        "table_name": region.table_name,
        "n_polygons": region.n_polygons,
        "excluded": dict(region.excluded),
    }
    if region.kind == "by_row":
        record["column"] = region.column
        record["ref_column"] = region.ref_column
    if region.kind == "geometry":
        source = region.source
        record["source"] = (
            None if type(source).__module__.startswith("shapely") else _encode(source, depth + 1)
        )
        if region._geometry is not None:
            record["geometry"] = ["wkt", region._geometry.wkt]
        elif region._unread is not None:
            record["geometry"] = list(region._unread)
    return record


def _region_from_record(value: dict[str, Any]) -> Any:
    from pointblank._geo import _shapely_or_none
    from pointblank._geo_region import Region, _geojson_geometry, _wkt_geometry

    bbox = value.get("bbox")
    region = Region(
        value["kind"],
        _decode(value.get("source")),
        bbox=None if bbox is None else tuple(bbox),
        code=value.get("code"),
        # (results files written before regions of several countries have only `code`)
        codes=None if value.get("codes") is None else tuple(value["codes"]),
        table_name=value.get("table_name"),
        column=value.get("column"),
        ref_column=value.get("ref_column"),
    )
    region.n_polygons = value.get("n_polygons")
    region.excluded = dict(value.get("excluded") or {})
    geometry = value.get("geometry")
    if region.kind == "geometry" and geometry is not None:
        how, text = geometry
        if _shapely_or_none() is None:
            region._unread = (how, text)
        elif how == "wkt":
            region._geometry = _wkt_geometry(text)
        else:
            region._geometry = _geojson_geometry(text, region.source)
        if region.source is None:
            # (a shapely geometry, which is kept as its WKT)
            region.source = region._geometry if region._geometry is not None else text
    return region


def _step_record(step: Any) -> dict[str, Any]:
    from pointblank.preprocessing import _SqlFilter
    from pointblank.scorers import scorer_label

    record: dict[str, Any] = {}
    for name, attribute in _STEP_FIELDS:
        value = getattr(step, attribute, None)
        if attribute == "thresholds":
            record[name] = _thresholds_record(value)
        elif attribute == "pre" and isinstance(value, _SqlFilter):
            # A `pb.where()` filter is kept as its condition, and read back as the filter
            record[name] = {_TYPE: "sql_filter", "condition": value.condition}
        elif attribute == "pre" and value is not None and not isinstance(value, StoredValue):
            record[name] = {_TYPE: "callable", "text": _truncate(_callable_source(value))}
        else:
            record[name] = _encode(value)

    values = step.values
    if step.assertion_type in ("tbl_match", "tbl_reconcile"):
        # The comparison results (as in `get_json_report()`), without the samples of differing
        # rows (a results file has no data extracts)
        comparison = (step.val_info or {}).get("comparison")
        record["comparison"] = (
            None if comparison is None else _encode(comparison.to_dict(samples=False))
        )
    elif step.assertion_type in ("col_vals_increasing", "col_vals_decreasing"):
        # The settings of the step (`allow_stationary=`, the tolerance, and `order_by=`), which the
        # report shows
        record["sequence"] = _encode(step.val_info)
    elif step.assertion_type == "col_vals_scored" and isinstance(values, dict):
        # The report shows the label of the scorer
        scorer = values.get("scorer")
        encoded = record["values"].get("scorer") if isinstance(record["values"], dict) else None
        if isinstance(encoded, dict) and encoded.get(_TYPE) in ("callable", "object"):
            encoded.setdefault("fields", {})["label"] = scorer_label(scorer)

    return record


def _results_record(
    validation: Any, run_id: str | None, metadata: dict[str, Any] | None
) -> dict[str, Any]:
    """
    Get the record of an interrogated validation that a results file holds.
    """
    if validation.time_end is None:
        raise ValueError(
            "Only an interrogated validation can be written to a results file; call "
            "`interrogate()` on the validation first."
        )
    if metadata is not None and not isinstance(metadata, dict):
        raise TypeError(f"`metadata=` must be a dictionary, not a {type(metadata).__name__}.")
    if run_id is not None and not isinstance(run_id, str):
        raise TypeError(f"`run_id=` must be a string, not a {type(run_id).__name__}.")

    # A validation read from a results file keeps the ID and metadata of its run
    previous = getattr(validation, "_results_file", None) or {}
    if run_id is None:
        run_id = previous.get("run_id") or uuid.uuid4().hex
    if metadata is None:
        metadata = previous.get("metadata") or {}

    time_start = validation.time_start
    time_end = validation.time_end

    return {
        "format": RESULTS_FORMAT,
        "format_version": RESULTS_FORMAT_VERSION,
        "run_id": run_id,
        "pointblank_version": _pointblank_version(),
        "tbl_name": validation.tbl_name,
        "tbl_type": validation._report_tbl_type(),
        "label": validation.label,
        "time_start": None if time_start is None else time_start.isoformat(),
        "time_end": time_end.isoformat(),
        "lang": validation.lang,
        "locale": validation.locale,
        "owner": validation.owner,
        "consumers": validation.consumers,
        "version": validation.version,
        "thresholds": _thresholds_record(validation.thresholds),
        "brief": _encode(validation.brief),
        "metadata": _encode(metadata),
        "steps": [_step_record(step) for step in validation.validation_info],
    }


def _validation_from_record(record: Any, source: str) -> Any:
    """
    Get a validation back from the record of a results file (it has the results only).
    """
    if not isinstance(record, dict) or record.get("format") != RESULTS_FORMAT:
        raise _UnreadableResultsFile(
            f"{source} isn't a Pointblank results file (one written by `write_results()`).",
            reason="not a results file",
        )

    format_version = record.get("format_version")
    if not isinstance(format_version, int) or format_version > RESULTS_FORMAT_VERSION:
        raise ValueError(
            f"{source} was written in version {format_version} of the results file format, but this "
            f"version of Pointblank ({_pointblank_version()}) reads versions up to "
            f"{RESULTS_FORMAT_VERSION}; update Pointblank to read it."
        )

    try:
        return _validation_from_valid_record(record, format_version)
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise _UnreadableResultsFile(
            f"{source} can't be read as a results file: {e}", reason=f"unreadable: {e}"
        ) from e


def _validation_from_valid_record(record: dict[str, Any], format_version: int) -> Any:
    from pointblank.validate import Validate, _ValidationInfo

    def time(text: Any) -> datetime.datetime | None:
        return None if text is None else datetime.datetime.fromisoformat(text)

    validation = Validate(
        data=cast(Any, None),
        tbl_name=record.get("tbl_name"),
        label=record.get("label"),
        thresholds=_thresholds_from_record(record.get("thresholds")),
        brief=_decode(record.get("brief")),
        lang=record.get("lang") or "en",
        locale=record.get("locale"),
        owner=record.get("owner"),
        consumers=record.get("consumers"),
        version=record.get("version"),
    )
    validation._saved_tbl_type = record.get("tbl_type")
    validation.time_start = time(record.get("time_start"))
    validation.time_end = time(record.get("time_end"))

    steps = []
    for step_record in record.get("steps") or []:
        step = _ValidationInfo()
        for name, attribute in _STEP_FIELDS:
            value = step_record.get(name)
            if attribute == "thresholds":
                setattr(step, attribute, _thresholds_from_record(value))
            else:
                setattr(step, attribute, _decode(value))
        comparison = step_record.get("comparison")
        if comparison is not None:
            step.val_info = {"comparison": _StoredComparison(_decode(comparison))}
        if step_record.get("sequence") is not None:
            step.val_info = _decode(step_record["sequence"])
        steps.append(step)
    validation.validation_info = steps

    validation._results_only = True
    validation._results_file = {
        "run_id": record.get("run_id"),
        "metadata": _decode(record.get("metadata")) or {},
        "pointblank_version": record.get("pointblank_version"),
        "format_version": format_version,
    }
    return validation


def _results_text(record: dict[str, Any]) -> str:
    # Written with `allow_nan=False`, so that the file is strict JSON (non-finite numbers are
    # tagged values)
    return json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _write_file(text: str, file_path: Path, exclusive: bool = False) -> bool:
    """
    Write a results file in one step, so that a job reading the directory meanwhile (e.g., through
    `history=`) never sees a partly written file: the text goes to a temporary file in the same
    directory, which then takes the file's place. With `exclusive=True`, an existing file is kept,
    and `False` is returned (the check and the write are one step, so that two jobs can't both
    take the same name).
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)

    # The temporary file is created like any other file (`tempfile.mkstemp()` would make it
    # readable by its owner only), and its name doesn't end in `.json`, so it's never read
    tmp_path = file_path.parent / f".{file_path.name}.{uuid.uuid4().hex}.tmp"
    fd = os.open(tmp_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        if not exclusive:
            os.replace(tmp_path, file_path)
            return True
        try:
            # A hard link to the temporary file can't replace an existing file
            os.link(tmp_path, file_path)
        except FileExistsError:
            return False
        except OSError:  # pragma: no cover
            # Without hard links (on some file systems), the name is taken by creating an empty
            # file, which the temporary file then replaces
            try:
                os.close(os.open(file_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666))
            except FileExistsError:
                return False
            os.replace(tmp_path, file_path)
        return True
    finally:
        tmp_path.unlink(missing_ok=True)


def _read_runs(
    paths: list[Path],
    named: set[Path] | frozenset[Path] = frozenset(),
    read_other: Callable[[Path], Any] | None = None,
) -> list[Any]:
    """
    Read the runs of results files (and, with `read_other=`, of the other files), keeping one run
    for each run ID, so that a file that was copied (or a run that was read and written again)
    isn't counted twice. A file that isn't a results file, or that can't be read (e.g., one that's
    still being written), is skipped if it was found in a directory or by a glob pattern, and is
    an error if it was given by name (in `named`). A warning names the files that were skipped. A
    file written in a later version of the format is always an error, since its runs would be
    missing.
    """
    from pointblank.validate import read_results

    runs: list[Any] = []
    unreadable: list[str] = []
    duplicates: list[str] = []
    first_files: dict[str, Path] = {}

    for path in paths:
        if read_other is not None and path.suffix.lower() != ".json":
            run = read_other(path)
        else:
            try:
                run = read_results(path)
            except _UnreadableResultsFile as e:
                if path in named:
                    raise
                unreadable.append(f"{path} ({e.reason})")
                continue

        run_id = (getattr(run, "_results_file", None) or {}).get("run_id")
        if run_id is not None:
            if run_id in first_files:
                duplicates.append(f"{path} (the same run as {first_files[run_id]})")
                continue
            first_files[run_id] = path
        runs.append(run)

    if unreadable:
        warnings.warn(
            "Some files were skipped, since they aren't results files or can't be read:\n- "
            + "\n- ".join(unreadable),
            UserWarning,
            stacklevel=3,
        )
    if duplicates:
        warnings.warn(
            "Some files were skipped, since their runs were already read from other files:\n- "
            + "\n- ".join(duplicates),
            UserWarning,
            stacklevel=3,
        )
    return runs
