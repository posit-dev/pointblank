"""
The geometry layer of the geospatial steps.

A geometry column is one of these kinds:

- `geoseries`: a geopandas geometry column, or a pandas `object` column of shapely geometries
- `wkb`: binary values (Polars, PyArrow and pandas `Binary`, the `geoarrow.wkb` extension type,
  and Ibis and PySpark binary columns)
- `wkt`: text, when the step says `format="wkt"` (or the column has the `geoarrow.wkt` type)
- `geoarrow`: GeoPolars' native types (`geoarrow.point`, `geoarrow.polygon`, ...), decoded with
  `geopolars.to_wkb()`
- `sql`: an Ibis column of a spatial type, checked in the database

In-memory tables are checked with shapely, and an Ibis table with a spatial type with `ST_`
functions. The binary and text columns of a PySpark DataFrame are checked on its executors, with
shapely in pandas UDFs (see `pointblank._geo_spark`), and those of other lazy tables have their
distinct values checked in Python and the results joined back, as `col_vals_scored()` does. The
layer also reads the CRS of a column, and gives the text that shows a geometry in tables.
"""

from __future__ import annotations

import base64
import functools
import json
import re
import sys
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import narwhals as nw
from narwhals.dependencies import (
    is_pandas_dataframe,
    is_polars_dataframe,
    is_polars_lazyframe,
    is_pyarrow_table,
)

from pointblank._interrogation import (
    StepEvaluationError,
    _check_lazy_backend,
    _check_step_columns,
    _distinct_with_counts,
    _value_lookup,
    _with_eager_columns,
)

GEO_INSTALL_HINT = '`pip install "pointblank[geo]"`'

GEOSERIES = "geoseries"
WKB = "wkb"
WKT = "wkt"
GEOARROW = "geoarrow"
SQL = "sql"

# The backends whose spatial types are checked in the database
SQL_BACKENDS = ("duckdb", "postgres")

# The backends whose spatial types are checked in the database by the checks of each row: those
# of `SQL_BACKENDS`, and BigQuery, whose `GEOGRAPHY` is read as WKB (and computed with shapely)
# for the checks across rows (see `with_geo_values()`)
ROW_SQL_BACKENDS = (*SQL_BACKENDS, "bigquery")

# The `ST_` functions that Ibis has no operation for, by name (the same on every backend in
# `SQL_BACKENDS`)
_SQL_FUNCTIONS = {
    "is_empty": "ST_IsEmpty",
    "x_min": "ST_XMin",
    "x_max": "ST_XMax",
    "y_min": "ST_YMin",
    "y_max": "ST_YMax",
}

# The length of the text that shows a geometry in a table (longer ones are abbreviated)
WKT_LIMIT = 60

# The CRS of the geometry columns of the tables read from GeoParquet files (from the file's `geo`
# metadata), by the `id()` of the table, with a weak reference to the table and the orientation
# that the file declares of the polygons of each column that has one (see
# `_geoparquet_orientations()`)
_PARQUET_CRS: dict[int, tuple[weakref.ref, dict[str, Any], dict[str, str]]] = {}


# ---------------------------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------------------------


def _shapely_or_none() -> Any:
    """
    shapely 2.1.1 or later, or `None` if it isn't installed (2.1.0's `from_ragged_array()`
    decodes the bundled country boundaries wrongly).
    """
    try:
        # pyrefly: ignore[missing-import]  # optional dependency
        import shapely
    except ImportError:
        return None
    version = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", shapely.__version__)
    if version is None or tuple(int(v or 0) for v in version.groups()) < (2, 1, 1):
        return None
    return shapely


def require_shapely(step: str) -> Any:
    """shapely, or an evaluation error with an install hint for the step."""
    shapely = _shapely_or_none()
    if shapely is None:
        raise StepEvaluationError(
            f"{step}() needs shapely 2.1.1 or later to check geometries: install it with "
            f"{GEO_INSTALL_HINT}."
        )
    return shapely


# ---------------------------------------------------------------------------------------------
# Detecting a geometry column
# ---------------------------------------------------------------------------------------------


def _polars_extension_name(dtype: Any) -> str | None:
    """The extension name of a Polars 2 dtype (e.g., `geoarrow.wkb`), or `None`."""
    ext_name = getattr(dtype, "ext_name", None)
    if not callable(ext_name):
        return None
    try:
        return ext_name()
    except Exception:  # pragma: no cover
        return None


def _polars_extension_metadata(dtype: Any) -> str | None:
    ext_metadata = getattr(dtype, "ext_metadata", None)
    if not callable(ext_metadata):
        return None
    try:
        return ext_metadata() or None
    except Exception:  # pragma: no cover
        return None


def _arrow_extension(field: Any) -> tuple[str | None, str | None]:
    """
    The extension name and metadata of a PyArrow field: of its type if the type is registered
    (e.g., by `geoarrow-types`), and otherwise of the field's `ARROW:extension:` metadata.
    """
    import pyarrow as pa

    if isinstance(field.type, pa.ExtensionType):
        metadata = field.type.__arrow_ext_serialize__()
        return field.type.extension_name, metadata.decode() if metadata else None
    metadata = field.metadata or {}
    name = metadata.get(b"ARROW:extension:name")
    ext_metadata = metadata.get(b"ARROW:extension:metadata")
    return (
        name.decode() if name else None,
        ext_metadata.decode() if ext_metadata else None,
    )


def _is_shapely_geometry(value: Any) -> bool:
    return type(value).__module__.startswith("shapely")


def _pandas_kind(series: Any) -> str | None:
    if str(series.dtype) == "geometry":
        return GEOSERIES
    pyarrow_dtype = getattr(series.dtype, "pyarrow_dtype", None)
    if pyarrow_dtype is not None:
        # A column of a PyArrow type (e.g., read with `dtype_backend="pyarrow"`), whose values
        # are bytes or text; a native GeoArrow type can only be decoded in Polars
        import pyarrow as pa

        kind = _arrow_kind(pa.field(str(series.name), pyarrow_dtype))
        return None if kind == GEOARROW else kind
    if str(series.dtype) not in ("object", "string", "str", "category"):
        return None
    first = next((value for value in series if not _is_missing(value)), None)
    if _is_shapely_geometry(first):
        return GEOSERIES
    if isinstance(first, (bytes, bytearray, memoryview)):
        return WKB
    if isinstance(first, str):
        return "text"
    return None


def _polars_kind(dtype: Any) -> str | None:
    import polars as pl

    name = _polars_extension_name(dtype)
    if name == "geoarrow.wkb":
        return WKB
    if name == "geoarrow.wkt":
        return WKT
    if name is not None and name.startswith("geoarrow."):
        return GEOARROW
    if dtype == pl.Binary:
        return WKB
    if dtype == pl.String or isinstance(dtype, (pl.Categorical, pl.Enum)):
        return "text"
    return None


def _arrow_kind(field: Any) -> str | None:
    import pyarrow as pa

    name, _ = _arrow_extension(field)
    if name == "geoarrow.wkb":
        return WKB
    if name == "geoarrow.wkt":
        return WKT
    if name is not None and name.startswith("geoarrow."):
        return GEOARROW
    storage = field.type.storage_type if isinstance(field.type, pa.ExtensionType) else field.type
    if pa.types.is_dictionary(storage):
        # (a categorical column, which is text if its values are)
        value_kind = _arrow_kind(pa.field(field.name, storage.value_type))
        return "text" if value_kind == "text" else None
    if pa.types.is_binary(storage) or pa.types.is_large_binary(storage):
        return WKB
    if pa.types.is_string(storage) or pa.types.is_large_string(storage):
        return "text"
    if getattr(pa.types, "is_binary_view", None) and pa.types.is_binary_view(storage):
        return WKB
    if getattr(pa.types, "is_string_view", None) and pa.types.is_string_view(storage):
        return "text"
    return None


def _native_kind(nw_tbl: Any, column: str) -> str | None:
    """The kind of geometry of a column, `"text"` for a string column, or `None`."""
    native = nw_tbl.to_native()
    if nw_tbl.implementation == nw.Implementation.IBIS:
        dtype = native.schema()[column]
        if dtype.is_geospatial():
            return SQL
    elif is_pandas_dataframe(native):
        return _pandas_kind(native[column])
    elif is_polars_dataframe(native) or is_polars_lazyframe(native):
        return _polars_kind(native.collect_schema()[column])
    elif is_pyarrow_table(native):
        return _arrow_kind(native.schema.field(column))

    dtype = nw_tbl.collect_schema()[column]
    if isinstance(dtype, nw.Binary):
        return WKB
    if isinstance(dtype, nw.String):
        return "text"
    return None


def _is_unfilled_object_column(nw_tbl: Any, column: str) -> bool:
    native = nw_tbl.to_native()
    if not is_pandas_dataframe(native) or str(native[column].dtype) != "object":
        return False
    return all(_is_missing(value) for value in native[column])


def _step_text(step: str) -> str:
    # (a measure, like `pb.geo.area()`, goes in the column of a step, and isn't a step itself)
    return f"`{step}()`" if step.startswith("pb.") else f"the {step}() step"


def geometry_kind(tbl: Any, column: str, *, step: str, format: str | None = None) -> str:
    """
    The kind of geometry of a step's column, or an evaluation error if it isn't a geometry
    column. A string column is WKT only with `format="wkt"`.
    """
    nw_tbl = nw.from_native(tbl)
    kind = _native_kind(nw_tbl, column)
    dtype = nw_tbl.collect_schema()[column]

    if kind is None and _is_unfilled_object_column(nw_tbl, column):
        # A pandas `object` column with no values (or an empty table) could hold any kind of
        # geometry, and every row is missing whichever it is
        return {"wkt": WKT, "wkb": WKB}.get(str(format), GEOSERIES)
    if kind == "text" and format == "wkt":
        return WKT
    if kind == "text" and format != "wkb":
        raise StepEvaluationError(
            f"The column {column!r} of {_step_text(step)} isn't a geometry column (it's "
            f'{dtype}); if it holds WKT, use `format="wkt"`.'
        )
    if kind is None:
        raise StepEvaluationError(
            f"The column {column!r} of {_step_text(step)} isn't a geometry column (it's {dtype})."
        )
    if format == "wkt" and kind != WKT:
        raise StepEvaluationError(
            f'The column {column!r} of {_step_text(step)} was given `format="wkt"`, but it '
            f"isn't text (it's {dtype})."
        )
    if format == "wkb" and kind != WKB:
        hint = '; if it holds WKT, use `format="wkt"`' if kind == "text" else ""
        raise StepEvaluationError(
            f'The column {column!r} of {_step_text(step)} was given `format="wkb"`, but it '
            f"isn't binary (it's {dtype}){hint}."
        )
    return kind


def is_bigquery_geography(tbl: Any, column: Any) -> bool:
    """Whether `column` of a table is a BigQuery `GEOGRAPHY` column (of an Ibis table)."""
    nw_tbl = nw.from_native(tbl)
    if not isinstance(column, str) or _native_kind(nw_tbl, column) != SQL:
        return False
    import ibis

    return ibis.get_backend(nw_tbl.to_native()).name == "bigquery"


# ---------------------------------------------------------------------------------------------
# Decoding in memory
# ---------------------------------------------------------------------------------------------


@dataclass
class Geometries:
    """
    The geometries of a column, as shapely geometries.

    `values` is a NumPy array of shapely geometries, with `None` where the value is missing or
    can't be decoded; `missing` and `undecodable` are boolean arrays that say which.
    """

    values: Any
    missing: Any
    undecodable: Any


def _is_missing(value: Any) -> bool:
    # `None`, a float NaN (as pandas `object` columns have), or `pd.NA` (as pandas `string`,
    # nullable, and PyArrow-backed columns have)
    return (
        value is None
        or (isinstance(value, float) and value != value)
        or (type(value).__name__ == "NAType" and type(value).__module__.startswith("pandas"))
    )


def _eager_values(frame: Any, column: str, kind: str) -> list[Any]:
    """The values of an eager frame's column: geometries, bytes, or text (`None` if missing)."""
    native = frame.to_native() if hasattr(frame, "to_native") else frame

    if is_pandas_dataframe(native):
        series = native[column]
        if str(series.dtype) == "geometry":
            return list(series.array)
        return [None if _is_missing(value) else value for value in series.tolist()]

    if kind == GEOARROW:
        native = _geoarrow_as_wkb(native, column)

    if is_pyarrow_table(native):
        import pyarrow as pa

        array: Any = native.column(column)
        if isinstance(array.type, pa.ExtensionType):
            array = array.cast(array.type.storage_type)
        return array.to_pylist()

    return nw.from_native(native, eager_only=True)[column].to_list()


def _geoarrow_as_wkb(native: Any, column: str) -> Any:
    """A Polars frame with a column of GeoPolars' native types as WKB."""
    if not (is_polars_dataframe(native) or is_polars_lazyframe(native)):
        raise StepEvaluationError(
            f"The column {column!r} has a native GeoArrow type, which can be checked only in "
            "Polars (with GeoPolars): convert it to WKB first."
        )
    try:
        # pyrefly: ignore[missing-import]  # optional dependency
        import geopolars
    except ImportError:
        raise StepEvaluationError(
            f"The column {column!r} has a native GeoArrow type, which needs GeoPolars to be "
            "decoded: install it with `pip install geopolars`, or convert the column to WKB."
        ) from None
    return native.with_columns(geopolars.to_wkb(column))


def decode(values: list[Any], kind: str, shapely: Any) -> Geometries:
    """Decode the values of a geometry column (as `_eager_values()` gives them) with shapely."""
    import numpy as np

    missing = np.array([_is_missing(value) for value in values], dtype=bool)
    if kind == GEOSERIES:
        accepted = [value if _is_shapely_geometry(value) else None for value in values]
    elif kind == WKT:
        accepted = [value if isinstance(value, str) else None for value in values]
    else:
        accepted = [
            bytes(value)
            if isinstance(value, (bytearray, memoryview))
            else (value if isinstance(value, bytes) else None)
            for value in values
        ]
    raw = np.empty(len(values), dtype=object)
    raw[:] = accepted

    if kind == GEOSERIES:
        geometries = raw
    elif kind == WKT:
        geometries = shapely.from_wkt(raw, on_invalid="ignore")
    else:
        geometries = shapely.from_wkb(raw, on_invalid="ignore")

    geometries = np.asarray(geometries, dtype=object)
    undecodable = ~missing & np.array([value is None for value in geometries], dtype=bool)
    return Geometries(values=geometries, missing=missing, undecodable=undecodable)


# ---------------------------------------------------------------------------------------------
# Computing values from the geometries of a column
# ---------------------------------------------------------------------------------------------


def _computed_values(
    compute: Callable[..., dict[str, Any]],
    geometries: Geometries,
    added: dict[str, str],
    counts: list[int] | None = None,
    keys: list[Any] | None = None,
) -> dict[str, tuple[list, str]]:
    """
    The values of the new columns (`None` where the geometry is missing). With `counts` (the
    number of rows of each geometry), `compute` gets them too, and with `keys` (the key of each),
    it gets them as `keys=`.
    """
    args: list[Any] = [geometries]
    if counts is not None:
        import numpy as np

        args.append(np.asarray(counts, dtype=np.int64))
    computed = compute(*args, **({} if keys is None else {"keys": keys}))
    out = {}
    for name, dtype in added.items():
        values = computed[name]
        values = values.tolist() if hasattr(values, "tolist") else list(values)
        out[name] = (
            [None if missing else value for value, missing in zip(values, geometries.missing)],
            dtype,
        )
    return out


def _with_polars_lazy_columns(native: Any, values: dict[str, tuple[list, str]]) -> Any:
    import polars as pl

    types = {"float64": pl.Float64, "int64": pl.Int64, "string": pl.String, "boolean": pl.Boolean}
    return native.with_columns(
        [pl.Series(name, v, dtype=types[dtype]) for name, (v, dtype) in values.items()]
    )


def with_geo_values(
    tbl: Any,
    column: str,
    *,
    step: str,
    added: dict[str, str],
    compute: Callable[..., dict[str, Any]],
    compute_sql: Callable[[Any, str], dict[str, Any]] | None = None,
    format: str | None = None,
    sql_lookup: Callable[[Any, str], bool] | None = None,
    counted: bool = False,
    by: str | None = None,
    reach: float | None = None,
    found: dict[str, Any] | None = None,
    merge: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None,
) -> Any:
    """
    Add columns computed from the geometries of `column`.

    `added` maps each new column to its type (`"boolean"`, `"float64"`, `"int64"`, or
    `"string"`). `compute` gets the decoded `Geometries` and gives the values of each new column,
    one for each geometry; a missing geometry gets `None` whatever it gives. On an Ibis table with
    a spatial type, `compute_sql` gets the column's expression and the name of the backend, and
    gives an expression for each new column instead. When `sql_lookup` (given the Ibis table and
    the backend) is true, as for a function the database lacks, the spatial column is read as WKB
    and computed with shapely, as a binary column is; a BigQuery `GEOGRAPHY` with no `compute_sql`
    (that of a check across rows) always is.

    With `counted=True`, `compute` also gets the number of rows of each geometry it's given, for a
    check across rows: each is 1 for a table computed in place, and the number of rows of each
    distinct value for a lazy table (see below).

    With `by` (the name of a column), `compute` also gets the values of that column as `keys=`, one
    for each geometry, and a lazy table has the distinct pairs of a geometry and a key computed (a
    row whose key is missing gets `None`).

    An eager table is computed in place, and a Polars LazyFrame collects only the column. The
    binary and text columns of an Ibis table have their distinct values decoded, and the values
    are joined back to the table on its own backend. Those of a PySpark DataFrame are computed on
    the executors (see `pointblank._geo_spark`): each row's in a pandas UDF, and, with
    `counted=True` and a `reach` (the distance within which lie the geometries that a geometry's
    result depends on, by their bounds), the distinct geometries in groups of those near each
    other, with `found` (the dictionary that `compute` fills in for the step's note) given by
    `merge` from each group's. A check across rows with no `reach` (one of the whole column) has
    the distinct values collected, as an Ibis table has.

    Returns the table with the new columns, as Narwhals.
    """
    nw_tbl = nw.from_native(tbl)
    for name in added:
        _check_step_columns(nw_tbl, [column], step, name)
    kind = geometry_kind(nw_tbl, column, step=step, format=format)
    native = nw_tbl.to_native()

    if kind == SQL:
        import ibis

        backend = ibis.get_backend(native).name
        lookup = sql_lookup is not None and sql_lookup(native, backend)
        if backend == "bigquery" and compute_sql is None:
            lookup = True
        if backend in ROW_SQL_BACKENDS and lookup:
            _check_step_columns(nw_tbl, [column], step, _WKB_COLUMN)
            wkb = _sql_wkb(native[column], backend)
            with_wkb = nw.from_native(native.mutate(**{_WKB_COLUMN: wkb}))
            results = _with_lookup_values(
                with_wkb, _WKB_COLUMN, WKB, step, added, compute, counted, by
            )
            return results.drop(_WKB_COLUMN)
        if compute_sql is None or backend not in ROW_SQL_BACKENDS:
            raise StepEvaluationError(
                f"{step}() can't check the geometry column {column!r} of a {backend} table."
            )
        return nw.from_native(native.mutate(**compute_sql(native[column], backend)))

    shapely = require_shapely(step)

    if is_polars_lazyframe(native):
        frame = native.select(column, *([] if by is None else [by])).collect()
        values = _eager_values(frame, column, kind)
        counts = [1] * len(values) if counted else None
        keys = None if by is None else frame[by].to_list()
        computed = _computed_values(compute, decode(values, kind, shapely), added, counts, keys)
        return nw.from_native(_with_polars_lazy_columns(native, computed))

    if isinstance(nw_tbl, nw.DataFrame):
        values = _eager_values(nw_tbl, column, kind)
        counts = [1] * len(values) if counted else None
        keys = None if by is None else nw_tbl[by].to_list()
        computed = _computed_values(compute, decode(values, kind, shapely), added, counts, keys)
        return _with_eager_columns(nw_tbl, computed)

    from pointblank import _geo_spark

    if _geo_spark.on_executors(nw_tbl) and (not counted or reach is not None):
        _check_step_columns(nw_tbl, [column], step, _geo_spark.VALUES_COLUMN)
        if not counted:
            return _geo_spark.spark_values(nw_tbl, column, kind, step, added, compute, by)
        return _geo_spark.spark_grid_values(
            nw_tbl, column, kind, step, added, compute, float(reach or 0.0), found, merge
        )

    return _with_lookup_values(nw_tbl, column, kind, step, added, compute, counted, by)


# The column of the WKB of a spatial column whose values are computed with shapely (see
# `with_geo_values()`); it's taken off once they're joined to the table
_WKB_COLUMN = "pb_geo_wkb_"


def _sql_wkb(expr: Any, backend: str) -> Any:
    """The WKB of a spatial column, with its Z and M, as a binary column."""
    import ibis
    import ibis.expr.datatypes as dt

    def builtin(name: str, input: Any, output: Any) -> Any:
        # pyrefly: ignore[no-matching-overload]  # the overloads don't cover `signature=`
        return ibis.udf.scalar.builtin(lambda value: None, name=name, signature=((input,), output))

    if backend == "duckdb":
        # (Ibis compiles no `as_binary()` for DuckDB, and DuckDB 1.2's `ST_AsWKB()` gives a
        # `WKB_BLOB`, which can't be joined to a `BLOB`)
        return builtin("from_hex", dt.string, dt.binary)(
            builtin("ST_AsHEXWKB", dt.geometry, dt.string)(expr)
        )
    return builtin("ST_AsBinary", dt.geometry, dt.binary)(expr)


def _with_lookup_values(
    nw_tbl: Any,
    column: str,
    kind: str,
    step: str,
    added: dict[str, str],
    compute: Callable[..., dict[str, Any]],
    counted: bool = False,
    by: str | None = None,
) -> Any:
    """
    Add columns computed from the distinct geometries of `column` of a lazy table, decoded with
    shapely, by joining a lookup table of their values to it on its own backend (with
    `counted=True`, `compute` also gets the number of rows of each, and with `by`, the distinct
    pairs of a geometry and the value of `by` are computed).
    """
    shapely = require_shapely(step)
    _check_lazy_backend(nw_tbl, step)
    on = [column] if by is None else [column, by]
    distinct = _distinct_with_counts(nw_tbl, on)
    geometries = decode([row[column] for row, _ in distinct], kind, shapely)
    counts = [n for _, n in distinct] if counted else None
    keys = None if by is None else [row[by] for row, _ in distinct]
    computed = _computed_values(compute, geometries, added, counts, keys)
    keep = [
        k for k in range(len(distinct)) if any(computed[name][0][k] is not None for name in added)
    ]
    lookup = _value_lookup(
        nw_tbl,
        on,
        [distinct[k][0] for k in keep],
        {name: ([v[k] for k in keep], dtype) for name, (v, dtype) in computed.items()},
        step=step,
    )
    return nw_tbl.join(lookup, on=on, how="left")


def sql_function(backend: str, name: str, output: Any) -> Any:
    """
    An `ST_` function that Ibis has no operation for (see `_SQL_FUNCTIONS`), for a geometry, as an
    Ibis builtin function with the output type `output` (e.g., `"boolean"`). BigQuery has no
    `ST_XMin()` and the like, so its bounds are the fields of `ST_BOUNDINGBOX()` (Ibis's
    `x_min()` and the like).
    """
    import ibis
    import ibis.expr.datatypes as dt

    if backend not in ROW_SQL_BACKENDS:  # pragma: no cover
        raise StepEvaluationError(f"Geometry columns of {backend} tables can't be checked.")
    if backend == "bigquery" and name != "is_empty":
        return lambda geom: getattr(geom, name)().cast(output)
    # pyrefly: ignore[no-matching-overload]  # the overloads don't cover `signature=`
    return ibis.udf.scalar.builtin(
        lambda geom: None,
        name=_SQL_FUNCTIONS[name],
        signature=((dt.geometry,), dt.dtype(output)),
    )


# ---------------------------------------------------------------------------------------------
# The CRS
# ---------------------------------------------------------------------------------------------


def _parquet_metadata(path: Any) -> dict[str, str] | None:
    """The key-value metadata of a Parquet file, or `None` if it can't be read."""
    try:
        if "polars" in sys.modules or _module_available("polars"):
            import polars as pl

            return dict(pl.read_parquet_metadata(path))
        import pyarrow.parquet as pq

        # The file's key-value metadata, not the schema's: the schema's comes from the stored
        # Arrow schema, which a file written by Polars has without the `geo` metadata
        metadata = pq.read_metadata(path).metadata or {}
        return {key.decode(): value.decode() for key, value in metadata.items()}
    except Exception:
        return None


def _module_available(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


def parquet_needs_arrow(paths: list[Any]) -> bool:
    """
    Whether a Parquet file has to be read through PyArrow: Polars before 2.0 panics on a file with
    Arrow extension types (as geopandas writes GeoParquet files), and prints the panic to stderr
    even when it's caught. The first of the files is checked, from its stored Arrow schema.
    """
    if not paths or not _module_available("polars"):
        return False
    import polars as pl

    if int(pl.__version__.split(".")[0]) >= 2:
        return False
    metadata = _parquet_metadata(paths[0]) or {}
    schema = metadata.get("ARROW:schema")
    if not schema:
        return False
    try:
        return b"ARROW:extension:name" in base64.b64decode(schema)
    except Exception:  # pragma: no cover
        return False


def read_parquet_with_arrow(source: Any, lazy: bool = False) -> Any:
    """
    Read Parquet files (a list of paths, or a directory of a partitioned dataset) through PyArrow
    into Polars, with the columns of extension types as their storage (e.g., `geoarrow.wkb` as
    `Binary`).
    """
    import polars as pl

    from pointblank._utils import _arrow_without_extension_types

    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise ImportError(
            "The Parquet file has columns of Arrow extension types (as GeoParquet files written "
            "by geopandas have), which Polars before 2.0 can't read: install PyArrow, or Polars "
            "2.0 or later."
        ) from None

    sources = source if isinstance(source, list) else [source]
    # (`pl.from_arrow` is typed as a DataFrame or a Series; a table gives a DataFrame)
    frames: list[Any] = [
        pl.from_arrow(_arrow_without_extension_types(pq.read_table(s))) for s in sources
    ]
    frame: Any = frames[0] if len(frames) == 1 else pl.concat(frames, how="vertical_relaxed")
    return frame.lazy() if lazy else frame


def _geoparquet_columns(metadata: dict | None) -> dict[str, Any]:
    """
    The CRS of each geometry column in a GeoParquet file's `geo` metadata: a missing `crs` is
    OGC:CRS84, and a null one is unknown (`None`).
    """
    if not metadata or "geo" not in metadata:
        return {}
    try:
        geo = json.loads(metadata["geo"])
        return {
            name: info.get("crs", "OGC:CRS84") if isinstance(info, dict) else None
            for name, info in (geo.get("columns") or {}).items()
        }
    except Exception:
        return {}


def _geoparquet_orientations(metadata: dict | None) -> dict[str, str]:
    """
    The orientation that a GeoParquet file's `geo` metadata declares of the polygons of each
    geometry column that has one: `"ccw"` for `"counterclockwise"`, the only one there is
    (exterior rings counterclockwise and holes clockwise).
    """
    if not metadata or "geo" not in metadata:
        return {}
    try:
        geo = json.loads(metadata["geo"])
        return {
            name: "ccw"
            for name, info in (geo.get("columns") or {}).items()
            if isinstance(info, dict) and info.get("orientation") == "counterclockwise"
        }
    except Exception:
        return {}


def remember_parquet_crs(tbl: Any, path: Any) -> Any:
    """
    Keep the CRS of the geometry columns of a table read from a GeoParquet file (and the
    orientation that the file declares of their polygons).
    """
    metadata = _parquet_metadata(path)
    return _remember_crs(tbl, _geoparquet_columns(metadata), _geoparquet_orientations(metadata))


def keep_parquet_crs(source: Any, copy: Any) -> Any:
    """Keep the CRS remembered for a table read from a GeoParquet file with a copy of it."""
    if copy is source:
        return copy
    return _remember_crs(copy, _remembered_crs(source), _remembered_orientations(source))


def _remember_crs(
    tbl: Any, columns: dict[str, Any], orientations: dict[str, str] | None = None
) -> Any:
    if not columns:
        return tbl
    key = id(tbl)
    try:
        ref = weakref.ref(tbl, lambda _: _PARQUET_CRS.pop(key, None))
    except TypeError:  # pragma: no cover
        return tbl
    _PARQUET_CRS[key] = (ref, columns, orientations or {})
    return tbl


def _remembered_entry(native: Any) -> tuple[Any, dict[str, Any], dict[str, str]] | None:
    entry = _PARQUET_CRS.get(id(native))
    if entry is None or entry[0]() is not native:
        return None
    return entry


def _remembered_crs(native: Any) -> dict[str, Any]:
    entry = _remembered_entry(native)
    return {} if entry is None else entry[1]


def _remembered_orientations(native: Any) -> dict[str, str]:
    entry = _remembered_entry(native)
    return {} if entry is None else entry[2]


def column_orientation(tbl: Any, column: str) -> str | None:
    """
    The orientation that a GeoParquet file declares of the polygons of a geometry column
    (`"ccw"`), for a table that Pointblank read from the file or a PyArrow table read from it, or
    `None`.
    """
    native = nw.to_native(tbl) if isinstance(tbl, (nw.DataFrame, nw.LazyFrame)) else tbl
    if is_polars_dataframe(native) or is_polars_lazyframe(native):
        return _remembered_orientations(native).get(column)
    if is_pyarrow_table(native):
        metadata = {
            key.decode(): value.decode() for key, value in (native.schema.metadata or {}).items()
        }
        return _geoparquet_orientations(metadata).get(column)
    return None


def _crs_from_extension_metadata(metadata: str | None) -> Any:
    if not metadata:
        return None
    try:
        return json.loads(metadata).get("crs")
    except Exception:  # pragma: no cover
        return None


def column_crs(tbl: Any, column: str) -> Any:
    """
    The CRS of a geometry column, as its source gives it (a pyproj `CRS`, a PROJJSON dict, or a
    string such as `"EPSG:4326"`), or `None` if it has none:

    - geopandas: the column's `crs`
    - Polars 2 and PyArrow: the `geoarrow.*` extension metadata
    - a PyArrow table read from a GeoParquet file: its `geo` metadata
    - a table that Pointblank read from a GeoParquet file: the file's `geo` metadata
    - Ibis: the SRID of the column's type (EPSG:4326 for a geography type without one, which is
      what PostGIS and BigQuery take a geography's coordinates to be in)
    """
    native = nw.to_native(tbl) if isinstance(tbl, (nw.DataFrame, nw.LazyFrame)) else tbl

    if is_pandas_dataframe(native):
        series = native[column]
        return getattr(series.array, "crs", None) if str(series.dtype) == "geometry" else None

    if is_polars_dataframe(native) or is_polars_lazyframe(native):
        dtype = native.collect_schema()[column]
        crs = _crs_from_extension_metadata(_polars_extension_metadata(dtype))
        return crs if crs is not None else _remembered_crs(native).get(column)

    if is_pyarrow_table(native):
        _, metadata = _arrow_extension(native.schema.field(column))
        crs = _crs_from_extension_metadata(metadata)
        if crs is not None:
            return crs
        schema_metadata = {
            key.decode(): value.decode() for key, value in (native.schema.metadata or {}).items()
        }
        return _geoparquet_columns(schema_metadata).get(column)

    if "ibis" in sys.modules and nw.from_native(native).implementation == nw.Implementation.IBIS:
        dtype = native.schema()[column]
        if not dtype.is_geospatial():
            return None
        srid = getattr(dtype, "srid", None)
        if not srid and dtype.geotype == "geography":
            srid = 4326
        return f"EPSG:{srid}" if srid else None

    return None


def crs_label(crs: Any) -> str | None:
    """A short name of a CRS (e.g., `EPSG:4326`), without needing pyproj."""
    if crs is None:
        return None
    if hasattr(crs, "to_authority"):
        authority = crs.to_authority()
        return ":".join(authority) if authority else crs.name
    if isinstance(crs, str):
        text = crs.strip()
        if not text.startswith("{"):
            if len(text) <= 40:
                return text
            # WKT2 (e.g., `GEOGCRS["WGS 84", ...]`): its authority code, else its name
            code = re.search(r'ID\["([^"]+)",\s*(\d+)\]\]\s*$', text)
            if code:
                return f"{code.group(1)}:{code.group(2)}"
            name = re.match(r'\w+\["([^"]+)"', text)
            return name.group(1) if name else None
        try:
            crs = json.loads(text)
        except Exception:
            return None
    if isinstance(crs, dict):
        identifier = crs.get("id")
        if isinstance(identifier, dict) and "authority" in identifier and "code" in identifier:
            return f"{identifier['authority']}:{identifier['code']}"
        return crs.get("name")
    return None  # pragma: no cover


@functools.lru_cache(maxsize=64)
def crs_with_name(label: str) -> str:
    """
    A CRS label with the name of its CRS, if pyproj is installed and knows it (e.g.,
    `EPSG:4326 (WGS 84)`); otherwise, the label as it is.
    """
    try:
        import pyproj

        name = pyproj.CRS.from_user_input(label).name
    except Exception:
        return label
    # (a name ending with the label's code, like `WGS 84 (CRS84)` for `OGC:CRS84`, is shown
    # without it)
    code = label.rpartition(":")[2]
    if name and code and name.upper().endswith(f"({code.upper()})"):
        name = name[: -len(code) - 2].rstrip()
    return label if not name or name.upper() == label.upper() else f"{label} ({name})"


# ---------------------------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------------------------


def _with_crs(name: str, crs: Any) -> str:
    label = crs_label(crs)
    return f"{name}[{label}]" if label else name


def geometry_dtype_names(tbl: Any) -> dict[str, str]:
    """
    The short dtype names of the geometry columns of a table for `Schema`: `geometry` (or
    `geography` for a geography type in a database), with the CRS in brackets if there is one
    (e.g., `geometry[EPSG:4326]`). A plain binary column isn't a geometry column, unless it's from
    a GeoParquet file.
    """
    native = nw.to_native(tbl) if isinstance(tbl, (nw.DataFrame, nw.LazyFrame)) else tbl
    names = {}

    if "ibis" in sys.modules and type(native).__module__.startswith("ibis"):
        for name, dtype in native.schema().items():
            if dtype.is_geospatial():
                srid = getattr(dtype, "srid", None)
                geotype = dtype.geotype or "geometry"
                names[name] = f"{geotype}[EPSG:{srid}]" if srid else geotype

    elif is_pandas_dataframe(native):
        for name, dtype in native.dtypes.items():
            if str(dtype) == "geometry":
                names[str(name)] = _with_crs("geometry", column_crs(native, str(name)))

    elif is_polars_dataframe(native) or is_polars_lazyframe(native):
        remembered = _remembered_crs(native)
        for name, dtype in native.collect_schema().items():
            ext_name = _polars_extension_name(dtype)
            if (ext_name or "").startswith("geoarrow.") or (
                name in remembered and _polars_kind(dtype) == WKB
            ):
                names[name] = _with_crs("geometry", column_crs(native, name))

    elif is_pyarrow_table(native):
        geoparquet = _geoparquet_columns(
            {key.decode(): value.decode() for key, value in (native.schema.metadata or {}).items()}
        )
        for field in native.schema:
            ext_name, _ = _arrow_extension(field)
            if (ext_name or "").startswith("geoarrow.") or field.name in geoparquet:
                names[field.name] = _with_crs("geometry", column_crs(native, field.name))

    return names


_LEGACY_DTYPE_NAMES = {"geospatial:geometry": "geometry", "geospatial:geography": "geography"}


def geometry_dtype_matches(expected: str, target: str) -> bool | None:
    """
    Whether a schema's dtype matches the dtype of a geometry column: `geometry` matches every
    geometry column (of any CRS, and a geography), `geography` a geography, and Ibis's
    `geospatial:geometry` is `geometry`. `None` if `target` isn't a geometry dtype, or `expected`
    is to be compared as usual (e.g., `geometry[EPSG:4326]`).
    """
    base = target.split("[")[0]
    if base.lower() not in ("geometry", "geography"):
        return None
    expected = _LEGACY_DTYPE_NAMES.get(expected.lower(), expected)
    if expected == "geometry":
        return True
    if expected == "geography":
        return base == "geography"
    return None


# ---------------------------------------------------------------------------------------------
# Showing geometries
# ---------------------------------------------------------------------------------------------


def count_points(wkt: str) -> int:
    """The number of points of a geometry from its WKT (with the closing point of each ring)."""
    return sum(1 for part in re.split(r"[(),]", wkt) if re.search(r"\d", part))


def abbreviate_wkt(wkt: str, n_points: int | None = None, limit: int | None = WKT_LIMIT) -> str:
    """
    A geometry's WKT, cut at a point after `limit` characters with the parentheses closed and the
    number of points added, e.g., `POLYGON ((0 0, 1 1, …)) [5 points]`.
    """
    if limit is None or len(wkt) <= limit:
        return wkt
    if n_points is None:
        n_points = count_points(wkt)

    depth = 0
    cut, depth_at_cut = None, 0
    for k, char in enumerate(wkt[:limit]):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == ",":
            cut, depth_at_cut = k, depth
    if cut is None:
        head, depth_at_cut = wkt[:limit].rstrip(), depth
        text = f"{head}…{')' * depth_at_cut}"
    else:
        text = f"{wkt[:cut]}, …{')' * depth_at_cut}"
    return f"{text} [{n_points} point{'' if n_points == 1 else 's'}]"


def geometries_as_text(geometries: Any, shapely: Any, limit: int | None = WKT_LIMIT) -> list[Any]:
    """WKT for shapely geometries (`None` stays `None`), abbreviated to `limit`."""
    import numpy as np

    geometries = np.asarray(geometries, dtype=object)
    if limit is None:
        wkt = shapely.to_wkt(geometries, rounding_precision=-1)
        return [None if value is None else str(value) for value in wkt]
    wkt = shapely.to_wkt(geometries)
    n_points = shapely.get_num_coordinates(geometries)
    return [
        None if value is None else abbreviate_wkt(str(value), int(n), limit)
        for value, n in zip(wkt, n_points)
    ]


def _column_as_text(frame: Any, name: str, limit: int | None) -> list[Any] | None:
    """
    The text for the geometries of a column of an eager frame, or `None` if it isn't a geometry
    column (or can't be shown as one). A binary column is shown as geometry only if every value
    is WKB, and its values are shown as is (hex) without shapely.
    """
    native = frame.to_native()
    if is_pandas_dataframe(native):
        kind = _pandas_kind(native[name])
        known = kind == GEOSERIES
    elif is_polars_dataframe(native):
        dtype = native.schema[name]
        kind = _polars_kind(dtype)
        known = _polars_extension_name(dtype) is not None
    elif is_pyarrow_table(native):
        field = native.schema.field(name)
        kind = _arrow_kind(field)
        known = _arrow_extension(field)[0] is not None
    else:
        kind = WKB if isinstance(frame.schema[name], nw.Binary) else None
        known = False

    if kind == WKT and known:
        # A `geoarrow.wkt` column, which needs no decoding
        values = _eager_values(frame, name, kind)
        return [
            None if value is None else abbreviate_wkt(str(value), limit=limit) for value in values
        ]
    if kind not in (GEOSERIES, WKB, GEOARROW):
        return None
    shapely = _shapely_or_none()
    if shapely is None:
        return None
    try:
        geometries = decode(_eager_values(frame, name, kind), kind, shapely)
    except StepEvaluationError:
        return None
    if geometries.undecodable.any() or (not known and geometries.missing.all()):
        return None
    return geometries_as_text(geometries.values, shapely, limit)


def geometry_columns_as_text(
    frame: nw.DataFrame[Any], limit: int | None = WKT_LIMIT
) -> nw.DataFrame[Any]:
    """
    Write the geometry columns of an eager frame as WKT, abbreviated to `limit` characters (see
    `abbreviate_wkt()`), or in full with `limit=None`. The other columns are left as they are.
    """
    text_columns = []
    for name in frame.columns:
        text = _column_as_text(frame, name, limit)
        if text is not None:
            text_columns.append(
                nw.new_series(name, text, nw.String(), backend=frame.implementation)
            )
    if not text_columns:
        return frame
    native = frame.to_native()
    if is_pandas_dataframe(native) and type(native).__module__.startswith("geopandas"):
        # A geopandas table whose geometry is now text is a plain pandas table
        import pandas as pd

        frame = nw.from_native(pd.DataFrame(native), eager_only=True)
    return frame.with_columns(*text_columns)


def ibis_geometry_as_text(table: Any, limit: int = WKT_LIMIT) -> tuple[Any, dict[str, str]]:
    """
    An Ibis table with its geometry columns as the start of their WKT (computed in the database),
    and a column with the number of points of each. Gives the table and the names of the columns
    of points (by geometry column), for `abbreviate_ibis_geometry()`.
    """
    geometry_columns = list(table.schema().geospatial)
    if not geometry_columns:
        return table, {}
    points = {name: f"pb_n_points_{k}_" for k, name in enumerate(geometry_columns)}
    return (
        table.mutate(
            **{name: table[name].as_text().substr(0, 2 * limit) for name in geometry_columns},
            **{points[name]: table[name].n_points() for name in geometry_columns},
        ),
        points,
    )


def abbreviate_ibis_geometry(frame: Any, points: dict[str, str], limit: int = WKT_LIMIT) -> Any:
    """Abbreviate the WKT of a frame collected from `ibis_geometry_as_text()`."""
    if not points:
        return frame
    nw_frame = nw.from_native(frame, eager_only=True)
    columns = []
    for name, points_name in points.items():
        texts = nw_frame[name].to_list()
        counts = nw_frame[points_name].to_list()
        columns.append(
            nw.new_series(
                name,
                [
                    None if text is None else abbreviate_wkt(text, int(n), limit)
                    for text, n in zip(texts, counts)
                ],
                nw.String(),
                backend=nw_frame.implementation,
            )
        )
    return nw_frame.with_columns(*columns).drop(list(points.values())).to_native()


# ---------------------------------------------------------------------------------------------
# The bundled datasets
# ---------------------------------------------------------------------------------------------


def dataset_geometry_column(geometry: str | tuple[str, str]) -> str:
    """
    The name of a geo dataset's geometry column (see `DATASETS`): its column of WKT text, or
    `geometry` for the points made from its longitude and latitude columns.
    """
    return geometry if isinstance(geometry, str) else "geometry"


def dataset_geometries(frame: Any, geometry: str | tuple[str, str]) -> Any:
    """
    The geometries of a geo dataset read from its CSV (a Polars or pandas DataFrame), as an array
    of shapely geometries with `None` for a missing one: its WKT parsed, or the points made from
    its longitude and latitude columns (a point is missing if either of them is).
    """
    shapely = _shapely_or_none()
    if shapely is None:
        raise ImportError(
            "The geometries of a geo dataset are made with shapely 2.1.1 or later: install it "
            f"with {GEO_INSTALL_HINT}."
        )
    import numpy as np

    nw_frame = nw.from_native(frame, eager_only=True)
    if isinstance(geometry, str):
        # (pandas reads an empty value as NaN, which `from_wkt()` doesn't take)
        texts = [
            value if isinstance(value, str) else None for value in nw_frame[geometry].to_list()
        ]
        return shapely.from_wkt(texts)
    x, y = (np.array(nw_frame[name].to_list(), dtype=float) for name in geometry)
    points = shapely.points(x, y)
    points[np.isnan(x) | np.isnan(y)] = None
    return points


def write_dataset_geoparquet(
    frame: Any, geometry: str | tuple[str, str], crs: str, path: str
) -> None:
    """
    Write a geo dataset read from its CSV (a Polars or pandas DataFrame) to a GeoParquet file: its
    geometries as WKB in its geometry column (in place of the WKT, or after the columns that the
    points are made from), and its CRS in the file's `geo` metadata, as PROJJSON.
    """
    geometries = dataset_geometries(frame, geometry)
    shapely = _shapely_or_none()
    try:
        # pyrefly: ignore[missing-import]  # optional dependency
        import pyproj
    except ImportError:
        raise ImportError(
            "The CRS of a geo dataset is written to its GeoParquet file with pyproj: install it "
            f"with {GEO_INSTALL_HINT}."
        ) from None

    name = dataset_geometry_column(geometry)
    geometry_types = sorted(
        {g.geom_type + (" Z" if shapely.has_z(g) else "") for g in geometries if g is not None}
    )
    geo = json.dumps(
        {
            "version": "1.1.0",
            "primary_column": name,
            "columns": {
                name: {
                    "encoding": "WKB",
                    "geometry_types": geometry_types,
                    "crs": pyproj.CRS.from_user_input(crs).to_json_dict(),
                }
            },
        }
    )
    # ISO WKB, as GeoParquet has it (shapely's default flavor writes Z coordinates as EWKB does)
    wkb = shapely.to_wkb(geometries, flavor="iso").tolist()

    if is_polars_dataframe(frame):
        import polars as pl

        frame.with_columns(pl.Series(name, wkb, dtype=pl.Binary)).write_parquet(
            path, metadata={"geo": geo}
        )
    else:
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.Table.from_pandas(frame.assign(**{name: wkb}), preserve_index=False)
        # (the stubs of pyarrow versions type the parameter differently: one dict of bytes or
        # str, or a union of dicts of one each)
        metadata: dict[Any, Any] = {
            **(table.schema.metadata or {}),
            b"geo": geo.encode(),
        }
        pq.write_table(table.replace_schema_metadata(metadata), path)
