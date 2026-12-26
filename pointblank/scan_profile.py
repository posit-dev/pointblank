from __future__ import annotations

import importlib.util
import re
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, cast, ClassVar

import narwhals as nw
from narwhals.dataframe import DataFrame
from narwhals.dependencies import is_narwhals_lazyframe

from pointblank._constants import SVG_ICONS_FOR_DATA_TYPES
from pointblank._interrogation import _string_expr
from pointblank._utils import transpose_dicts
from pointblank.scan_profile_stats import (
    CRSStat,
    FreqStat,
    IQRStat,
    MaxStat,
    MeanStat,
    MedianStat,
    MinStat,
    NEmptyStat,
    NInvalidStat,
    NMissing,
    NUnique,
    P05Stat,
    P95Stat,
    Q1Stat,
    Q3Stat,
    Stat,
    StdStat,
    XMaxStat,
    XMinStat,
    YMaxStat,
    YMinStat,
)

if TYPE_CHECKING:
    from collections.abc import MutableSequence

    from narwhals.typing import Frame


# The type of a geometry column, as it's given in a profile: `geometry`, or a GeoPolars type (e.g.,
# `PointXY` or `MultiPolygonXYZ`)
_GEOMETRY_TYPE = re.compile(
    r"geometry|(?:Multi)?(?:Point|LineString|Polygon)(?:XY|XYZ|XYM|XYZM)?|GeometryCollection\w*"
    r"|Geometry(?:XY|XYZ|XYM|XYZM)?|Wkb|Wkt|Box(?:XY|XYZ)?"
)


class _TypeMap(Enum):
    # TODO: consolidate w/other stats?
    NUMERIC = "numeric"
    STRING = "string"
    DATE = "date"
    BOOL = "bool"
    GEOMETRY = "geometry"

    @classmethod
    def from_dtype(cls, dtype: Any) -> _TypeMap | None:
        """
        The profile type for a Narwhals dtype, or `None` if it can't be profiled.

        The dtype can also be given as its string form (the `coltype` of a profile, e.g.,
        `Enum(categories=['a'])`), which is matched on its class name only. Matching on the dtype
        class, rather than on substrings of its name, keeps nested types such as `List(Int64)` and
        the category names of an `Enum` from picking the profile.

        A geometry column has a dtype that other columns have too (e.g., `Binary`), so it's found
        from its values by `_GeometryProfile.from_column()`; only its `coltype` (`geometry`, or a
        GeoPolars type) is matched here.
        """
        if isinstance(dtype, str):
            if _GEOMETRY_TYPE.fullmatch(dtype):
                return cls.GEOMETRY
            dtype = getattr(nw.dtypes, dtype.split("(")[0].strip(), None)
        base = dtype if isinstance(dtype, type) else type(dtype)
        if not issubclass(base, nw.dtypes.DType):
            return None
        if issubclass(base, nw.Boolean):
            return cls.BOOL
        if base.is_numeric():  # includes `Decimal`
            return cls.NUMERIC
        if issubclass(base, (nw.String, nw.Categorical, nw.Enum)):
            return cls.STRING
        if issubclass(base, (nw.Date, nw.Datetime, nw.Time)):
            return cls.DATE
        # Nested types (`List`, `Array`, `Struct`) and others such as `Duration`, `Binary`,
        # `Object` and `Unknown` have no profile
        return None

    @classmethod
    def fetch_prof_map(cls) -> dict[_TypeMap, type[ColumnProfile]]:
        default = defaultdict(lambda: ColumnProfile)
        implemented_dict: dict[_TypeMap, type[ColumnProfile]] = {
            cls.BOOL: _BoolProfile,
            cls.NUMERIC: _NumericProfile,
            cls.STRING: _StringProfile,
            cls.DATE: _DateProfile,
            cls.GEOMETRY: _GeometryProfile,
        }
        return default | implemented_dict

    @classmethod
    def fetch_profile(cls, dtype: Any) -> type[ColumnProfile]:
        _type = cls.from_dtype(dtype)
        if _type is None:
            raise NotImplementedError(f"No profile for the type {dtype!s}.")
        return cls.fetch_prof_map()[_type]

    @classmethod
    def fetch_icon(cls, _type: _TypeMap | None) -> str:
        icon_map = {
            cls.NUMERIC: "numeric",
            cls.STRING: "string",
            cls.DATE: "date",
            cls.BOOL: "boolean",
            cls.GEOMETRY: "geometry",
        }
        icon_key = icon_map.get(_type) if _type is not None else None
        if icon_key is None:
            icon_key = "object"
        return SVG_ICONS_FOR_DATA_TYPES[icon_key]


class _ColumnProfileABC(ABC):
    @abstractmethod
    def calc_stats(self, data: Frame) -> None: ...


@dataclass
class ColumnProfile(_ColumnProfileABC):
    colname: str
    coltype: str
    statistics: MutableSequence[Stat] = field(default_factory=lambda: [])
    _type: ClassVar[_TypeMap]  # Defined by subclasses

    @property
    def sample_data(self) -> Sequence[Any]:
        return self._sample_data

    @sample_data.setter
    def sample_data(self, value: object) -> None:
        if isinstance(value, Sequence):
            self._sample_data = value
            return
        raise NotImplementedError  # pragma: no cover

    def spawn_profile(self, _subprofile: type[ColumnProfile]) -> ColumnProfile:
        inst = _subprofile(coltype=self.coltype, colname=self.colname, statistics=self.statistics)
        # instantiate non-initializing properties
        inst.sample_data = self.sample_data
        return inst

    def calc_stats(self, data: Frame) -> None:
        summarized = _as_physical(
            data.select(_col=self.colname).select(_nmissing=NMissing.expr, _nunique=NUnique.expr)
        ).to_dict()

        self.statistics.extend(
            [
                NMissing(summarized["_nmissing"].item()),
                NUnique(summarized["_nunique"].item()),
            ]
        )


class _DateProfile(ColumnProfile):
    _type: ClassVar[_TypeMap] = _TypeMap.DATE

    def calc_stats(self, data: Frame) -> None:
        res = data.rename({self.colname: "_col"}).select(_min=MinStat.expr, _max=MaxStat.expr)

        physical = _as_physical(res).to_dict()

        self.statistics.extend(
            [
                MinStat(physical["_min"].item()),
                MaxStat(physical["_max"].item()),
            ]
        )


class _BoolProfile(ColumnProfile):
    _type: ClassVar[_TypeMap] = _TypeMap.BOOL

    def calc_stats(self, data: Frame) -> None:
        group_by_contexts = (
            data.rename({self.colname: "_col"}).group_by("_col").agg(_freq=FreqStat.expr)
        )

        summarized_groupby = _as_physical(group_by_contexts).to_dict()

        # TODO: Need a real way to do this
        col_vals: list[Any] = summarized_groupby["_col"].to_list()
        freqs: list[int] = summarized_groupby["_freq"].to_list()

        freq_dict: dict[str, int] = {
            str(colval): freq for colval, freq in zip(col_vals, freqs, strict=True)
        }

        self.statistics.extend([FreqStat(freq_dict)])


class _StringProfile(ColumnProfile):
    _type: ClassVar[_TypeMap] = _TypeMap.STRING

    def calc_stats(self, data: Frame) -> None:
        # `_string_expr()` casts only Categorical and Enum columns, keeping missing values missing
        # (a plain cast turns them into "None" or "nan" on pandas with Narwhals < 2.27)
        str_data = data.select(_string_expr(data, self.colname).str.len_chars().alias(self.colname))
        if not str_data.collect_schema()[self.colname].is_numeric():
            # With Narwhals < 2.27, the lengths of an all-missing pandas `object` column are left
            # as `object` (the old cast made them "None", 4 characters each)
            str_data = str_data.with_columns(nw.col(self.colname).cast(nw.Float64))

        # TODO: We should get an FreqStat here; estimate cardinality first

        self.statistics.extend(_distribution_stats(str_data.rename({self.colname: "_col"})))


class _NumericProfile(ColumnProfile):
    _type: ClassVar[_TypeMap] = _TypeMap.NUMERIC

    def calc_stats(self, data: Frame) -> None:
        self.statistics.extend(_distribution_stats(data.rename({self.colname: "_col"})))


def _distribution_stats(col: Frame) -> list[Stat]:
    """The mean, SD, median, quantiles and range of the numbers of the column `_col`."""
    mean = MeanStat.expr
    if col.collect_schema()["_col"] == nw.Decimal:
        # PyArrow and Ibis round the mean of a Decimal column to the column's scale
        mean = nw.col("_col").cast(nw.Float64).mean()

    try:
        res = (
            col.select(
                _mean=mean,
                _median=MedianStat.expr,
                _std=StdStat.expr,
                _min=MinStat.expr,
                _max=MaxStat.expr,
                _p_05=P05Stat.expr,
                _q_1=Q1Stat.expr,
                _q_3=Q3Stat.expr,
                _p_95=P95Stat.expr,
            )
            # TODO: need a consistent way to indicate this
            .with_columns(_iqr=IQRStat.expr)
        )
    except NotImplementedError:
        # Narwhals before 2.21 has no quantiles for PySpark, so those statistics are left empty
        res = col.select(
            _mean=mean,
            _median=MedianStat.expr,
            _std=StdStat.expr,
            _min=MinStat.expr,
            _max=MaxStat.expr,
            **{
                name: nw.lit(None, dtype=nw.Float64())
                for name in ("_p_05", "_q_1", "_q_3", "_p_95", "_iqr")
            },
        )

    summarized = {name: ser.item() for name, ser in _as_physical(res).to_dict().items()}

    # pandas gives NumPy numbers of the column's own type (e.g., `float32`), and whole quantiles of a
    # nullable integer column as integers. `as_dataframe()` turns a statistic whose types differ
    # between columns into text, so these become plain numbers, as on the other backends.
    for name, val in summarized.items():
        if isinstance(val, Real):
            val = val.item() if hasattr(val, "item") else val
            summarized[name] = val if name in ("_min", "_max") else float(val)

    return [
        MeanStat(summarized["_mean"]),
        MedianStat(summarized["_median"]),
        StdStat(summarized["_std"]),
        MinStat(summarized["_min"]),
        MaxStat(summarized["_max"]),
        P05Stat(summarized["_p_05"]),
        Q1Stat(summarized["_q_1"]),
        Q3Stat(summarized["_q_3"]),
        P95Stat(summarized["_p_95"]),
        IQRStat(summarized["_iqr"]),
    ]


# The names of the geometry types, by shapely's type ID
_GEOMETRY_TYPE_NAMES = (
    "Point",
    "LineString",
    "LinearRing",
    "Polygon",
    "MultiPoint",
    "MultiLineString",
    "MultiPolygon",
    "GeometryCollection",
)

# The columns computed from each geometry by `_geometry_facts()` (with their types), and the names
# that the statistics' expressions have them by
_GEOMETRY_FACTS = {
    "pb_geo_type_": ("string", "_type"),
    "pb_geo_undecodable_": ("boolean", "_undecodable"),
    "pb_geo_empty_": ("boolean", "_empty"),
    "pb_geo_invalid_": ("boolean", "_invalid"),
    "pb_geo_n_points_": ("int64", "_col"),
    "pb_geo_x_min_": ("float64", "_x_min"),
    "pb_geo_y_min_": ("float64", "_y_min"),
    "pb_geo_x_max_": ("float64", "_x_max"),
    "pb_geo_y_max_": ("float64", "_y_max"),
}


def _geometry_facts(geometries: Any) -> dict[str, Any]:
    """
    The type, emptiness, validity, number of points and bounds of each geometry (of the
    `Geometries` of a column); a value that isn't a geometry is invalid, with no type, points or
    bounds.
    """
    from pointblank._geo import _shapely_or_none

    shapely = _shapely_or_none()
    values = geometries.values
    decoded = ~geometries.undecodable
    type_ids = shapely.get_type_id(values).tolist()
    n_points = shapely.get_num_coordinates(values).tolist()
    bounds = shapely.bounds(values)

    def floats(column: Any) -> list[float | None]:
        # (an empty geometry has NaN bounds)
        return [None if value != value else float(value) for value in column.tolist()]

    return {
        "pb_geo_type_": [
            _GEOMETRY_TYPE_NAMES[k] if 0 <= k < len(_GEOMETRY_TYPE_NAMES) else None
            for k in type_ids
        ],
        "pb_geo_undecodable_": geometries.undecodable,
        "pb_geo_empty_": shapely.is_empty(values),
        "pb_geo_invalid_": ~shapely.is_valid(values),
        "pb_geo_n_points_": [int(n) if ok else None for n, ok in zip(n_points, decoded)],
        "pb_geo_x_min_": floats(bounds[:, 0]),
        "pb_geo_y_min_": floats(bounds[:, 1]),
        "pb_geo_x_max_": floats(bounds[:, 2]),
        "pb_geo_y_max_": floats(bounds[:, 3]),
    }


class _GeometryProfile(ColumnProfile):
    """
    The profile of a geometry column: the count of each geometry type (as `freqs`), the number of
    empty and invalid geometries, the bounds and the CRS, and the statistics of the number of points
    of each geometry. Without shapely, only `n_missing`, `n_unique` and the CRS.
    """

    _type: ClassVar[_TypeMap] = _TypeMap.GEOMETRY

    @classmethod
    def from_column(cls, tbl: Frame, column: str, dtype: Any) -> _GeometryProfile | None:
        """
        The profile of a column of the table, or `None` if it isn't a geometry column. A column
        whose type is a geometry type is one, and so is a plain binary column if all of its values
        are WKB (which needs shapely to find out); a string column isn't, even if it holds WKT.
        """
        from pointblank import _geo

        kind = _geo._native_kind(tbl, column)
        if kind in (None, "text"):
            return None
        known = kind != _geo.WKB or column in _geo.geometry_dtype_names(tbl)
        shapely = _geo._shapely_or_none()
        if shapely is None and not known:
            return None

        data = tbl.select(column)
        statistics: list[Stat] = []
        if shapely is not None:
            try:
                facts = _geo.with_geo_values(
                    data,
                    column,
                    step="DataScan",
                    added={name: dtype for name, (dtype, _) in _GEOMETRY_FACTS.items()},
                    compute=_geometry_facts,
                )
            except _geo.StepEvaluationError:
                # (e.g., a GeoPolars column without GeoPolars, or a table of a lazy backend that
                # the values can't be joined back to)
                if not known:
                    return None
            else:
                facts = facts.select(
                    *[nw.col(name).alias(short) for name, (_, short) in _GEOMETRY_FACTS.items()]
                )
                counts = _as_physical(
                    facts.select(
                        _n_values=nw.col("_col").count(),
                        _undecodable=nw.col("_undecodable").cast(nw.Int64).sum(),
                        _n_empty=NEmptyStat.expr,
                        _n_invalid=NInvalidStat.expr,
                        _x_min=XMinStat.expr,
                        _y_min=YMinStat.expr,
                        _x_max=XMaxStat.expr,
                        _y_max=YMaxStat.expr,
                    )
                ).to_dict()
                # A plain binary column is a geometry column if it has values, all of them WKB
                if not known and (counts["_undecodable"].item() or not counts["_n_values"].item()):
                    return None
                statistics.append(FreqStat(_geometry_type_counts(facts)))
                statistics.extend(
                    [
                        # (a sum over no rows is missing in some backends, e.g., PySpark)
                        NEmptyStat(_zero_if_none(counts["_n_empty"].item())),
                        NInvalidStat(_zero_if_none(counts["_n_invalid"].item())),
                        # (the bounds of no geometries are NaN in some backends, e.g., pandas)
                        XMinStat(_none_if_nan(counts["_x_min"].item())),
                        YMinStat(_none_if_nan(counts["_y_min"].item())),
                        XMaxStat(_none_if_nan(counts["_x_max"].item())),
                        YMaxStat(_none_if_nan(counts["_y_max"].item())),
                    ]
                )
                if counts["_n_values"].item():
                    statistics.extend(_distribution_stats(facts.select("_col")))
        statistics.append(CRSStat(_geo.crs_label(_geo.column_crs(tbl, column))))

        profile = cls(
            colname=column,
            coltype=_geometry_coltype(tbl, column, dtype),
            statistics=[*_geometry_missing_and_unique(data, column, kind), *statistics],
        )
        profile.sample_data = _geometry_samples(data, column, kind, shapely)
        return profile


def _zero_if_none(value: Any) -> Any:
    return 0 if value is None else value


def _none_if_nan(value: Any) -> Any:
    return None if value is None or value != value else value


def _geometry_type_counts(facts: Frame) -> dict[str, int]:
    """The number of geometries of each type, in the order of `_GEOMETRY_TYPE_NAMES`."""
    counts = _as_physical(
        facts.filter(~nw.col("_type").is_null()).group_by("_type").agg(_freq=FreqStat.expr)
    ).to_dict()
    by_type = dict(zip(counts["_type"].to_list(), counts["_freq"].to_list(), strict=True))
    return {name: int(by_type[name]) for name in _GEOMETRY_TYPE_NAMES if name in by_type}


def _geometry_coltype(tbl: Frame, column: str, dtype: Any) -> str:
    """
    The `coltype` of a geometry column: its GeoPolars type (e.g., `PointXY`), or `geometry` (for a
    GeoPandas or binary column, whose type isn't a geometry type of its own).
    """
    from pointblank._geo import GEOARROW, _native_kind

    native = tbl.to_native()
    if _native_kind(tbl, column) == GEOARROW and hasattr(native, "collect_schema"):
        # (e.g., `PointXY(meta={"crs":"EPSG:4326"})`, without its metadata)
        name = str(native.collect_schema()[column]).split("(")[0]
        if _GEOMETRY_TYPE.fullmatch(name):
            return name
    return "geometry"


def _geometry_missing_and_unique(data: Frame, column: str, kind: str) -> list[Stat]:
    """
    The number of missing and distinct values of a geometry column. Those of a GeoPandas column
    (or a pandas column of shapely geometries) are counted in Python, since pandas counts the
    distinct values of a GeoPandas column without its missing values.
    """
    from pointblank._geo import GEOSERIES, _eager_values

    def counts(frame: Frame) -> list[Stat]:
        summarized = _as_physical(
            frame.select(_nmissing=NMissing.expr, _nunique=NUnique.expr)
        ).to_dict()
        return [NMissing(summarized["_nmissing"].item()), NUnique(summarized["_nunique"].item())]

    if kind != GEOSERIES:
        try:
            return counts(data.select(_col=nw.col(column)))
        except Exception:  # pragma: no cover
            # (e.g., a GeoPolars type, which Narwhals has as `Unknown`)
            pass
    # The values (a shapely geometry by its WKB) go into a column of the table's backend, so that
    # the counts have the same types as those of the other columns
    physical = _as_physical(data)
    keys = [getattr(value, "wkb", value) for value in _eager_values(physical, column, kind)]
    return counts(nw.from_dict({"_col": keys}, backend=cast(Any, physical.implementation)))


def _geometry_samples(data: Frame, column: str, kind: str, shapely: Any) -> list[str]:
    """The first five geometries of a column as WKT (abbreviated), or as they are without shapely."""
    from pointblank._geo import WKB, _eager_values, abbreviate_wkt, decode, geometries_as_text

    values = _eager_values(_as_physical(data.drop_nulls().head(5)), column, kind)
    if shapely is None:
        return [value.hex() if kind == WKB else abbreviate_wkt(str(value)) for value in values]
    geometries = decode(values, kind, shapely).values
    return [text for text in geometries_as_text(geometries, shapely) if text is not None]


class _DataProfile:  # TODO: feels redundant and weird
    def __init__(
        self,
        table_name: str | None,
        columns: list[str],
        implementation: nw.Implementation,
    ) -> None:
        self.table_name: str | None = table_name
        self.columns: list[str] = columns
        self.implementation = implementation
        self.column_profiles: list[ColumnProfile] = []
        # Column name -> dtype of the columns whose type cannot be profiled.
        self.skipped_columns: dict[str, str] = {}

    @property
    def eager_backend(self) -> nw.Implementation:
        """
        The backend for the tables made from the profile. A lazy-only backend (e.g., PySpark or
        DuckDB) can't make a table from Python values, so Polars, pandas or PyArrow is used then.
        """
        impl = self.implementation
        if impl.is_polars() or impl.is_pandas_like() or impl.is_pyarrow():
            return impl
        for name, backend in (
            ("polars", nw.Implementation.POLARS),
            ("pandas", nw.Implementation.PANDAS),
        ):
            if importlib.util.find_spec(name) is not None:
                return backend
        return nw.Implementation.PYARROW  # pragma: no cover

    def set_row_count(self, data: Frame) -> None:
        assert self.columns  # internal: cols should already be set
        if is_narwhals_lazyframe(data):
            self.row_count = data.select(nw.len()).collect().item()  # ty: ignore
        else:
            self.row_count = len(data)

    def as_dataframe(self, *, strict: bool = True) -> DataFrame:
        if not self.column_profiles:
            detail = ", ".join(f"{name} ({dtype})" for name, dtype in self.skipped_columns.items())
            msg = "No column could be summarized: none of them has a supported type."
            if detail:
                msg += f" Unsupported columns: {detail}."
            raise ValueError(msg)

        cols: list[dict[str, Any]] = []
        for prof in self.column_profiles:
            stat_vals = {}
            for stat in prof.statistics:
                stat_vals[stat.name] = stat.val

            stat_vals |= {"colname": prof.colname}
            stat_vals |= {"coltype": str(prof.coltype)}
            stat_vals |= {"sample_data": str(prof.sample_data)}  # TODO: not a good way to do this
            stat_vals |= {"icon": _TypeMap.fetch_icon(prof._type)}
            cols.append(stat_vals)

        # Stringify if type mismatch
        # Get all unique keys across all dictionaries
        all_keys = set().union(*(d.keys() for d in cols))

        for key in all_keys:
            # Get all values for this key across all dictionaries (a missing statistic, e.g., the
            # `std` of a single value, is left as a null rather than counted as another type)
            values = [d[key] for d in cols if d.get(key) is not None]

            # Check if all values are of the same type
            if len(values) > 1:
                first_type = type(values[0])

                # use `type` instead of instance check because some types are sub
                # classes of supers, ie. date is a subclass of datetime, so it's
                # technically an instance. This however would fail most dataframe
                # instantiations that require consistent types.
                all_same_type: bool = all(type(v) is first_type for v in values[1:])
                if not all_same_type:
                    if strict:  # pragma: no cover
                        msg = f"Some types in {key!s} stat are different. Turn off `strict` to bypass."  # pragma: no cover
                        raise TypeError(msg)  # pragma: no cover
                    for d in cols:  # pragma: no cover
                        if d.get(key) is not None:  # pragma: no cover
                            d[key] = str(d[key])  # pragma: no cover

        data: dict[str, Any] = transpose_dicts(cols)

        if self.eager_backend.is_pandas_like():
            import pandas as pd

            for key, values in data.items():
                # pandas makes integers beside a null `float64`, which rounds large ones, so those
                # are given as nullable integers
                ints = [int(v) for v in values if isinstance(v, Integral)]
                if len(ints) < len(values) and any(abs(v) > 2**53 for v in ints):
                    data[key] = pd.array(values, dtype="UInt64" if max(ints) >= 2**63 else "Int64")

        # the narwhals stub's `backend=` Literal omits SQLFRAME, so it's typed loosely here
        return nw.from_dict(data, backend=cast(Any, self.eager_backend))

    def __repr__(self) -> str:  # pragma: no cover
        return f"<_DataProfile(table_name={self.table_name}, row_count={self.row_count}, columns={self.columns})>"


def _as_physical(data: Frame) -> DataFrame:
    try:
        # TODO: might be a built in way to do this
        return data.collect()  # type: ignore[union-attr]
    except AttributeError:
        assert isinstance(data, DataFrame)  # help mypy
        return data
