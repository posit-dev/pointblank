from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from numbers import Integral
from typing import TYPE_CHECKING, Any, cast, ClassVar

import narwhals as nw
from narwhals.dataframe import DataFrame
from narwhals.dependencies import is_narwhals_lazyframe

from pointblank._constants import SVG_ICONS_FOR_DATA_TYPES
from pointblank._interrogation import _string_expr
from pointblank._utils import transpose_dicts
from pointblank.scan_profile_stats import (
    FreqStat,
    IQRStat,
    MaxStat,
    MeanStat,
    MedianStat,
    MinStat,
    NMissing,
    NUnique,
    P05Stat,
    P95Stat,
    Q1Stat,
    Q3Stat,
    Stat,
    StdStat,
)

if TYPE_CHECKING:
    from collections.abc import MutableSequence

    from narwhals.typing import Frame


class _TypeMap(Enum):
    # TODO: consolidate w/other stats?
    NUMERIC = "numeric"
    STRING = "string"
    DATE = "date"
    BOOL = "bool"

    @classmethod
    def from_dtype(cls, dtype: Any) -> _TypeMap | None:
        """
        The profile type for a Narwhals dtype, or `None` if it can't be profiled.

        The dtype can also be given as its string form (the `coltype` of a profile, e.g.,
        `Enum(categories=['a'])`), which is matched on its class name only. Matching on the dtype
        class, rather than on substrings of its name, keeps nested types such as `List(Int64)` and
        the category names of an `Enum` from picking the profile.
        """
        if isinstance(dtype, str):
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

        summarized = (
            str_data.rename({self.colname: "_col"})
            .select(
                _mean=MeanStat.expr,
                _median=MedianStat.expr,
                _std=StdStat.expr,
                _min=MinStat.expr,
                _max=MaxStat.expr,
                _p_05=P05Stat.expr,
                _q_1=Q1Stat.expr,
                _q_3=Q3Stat.expr,
                _p_95=P95Stat.expr,
            )
            .with_columns(
                _iqr=IQRStat.expr,
            )
        )

        physical = _as_physical(summarized).to_dict()
        self.statistics.extend(
            [
                MeanStat(physical["_mean"].item()),
                MedianStat(physical["_median"].item()),
                StdStat(physical["_std"].item()),
                MinStat(physical["_min"].item()),
                MaxStat(physical["_max"].item()),
                P05Stat(physical["_p_05"].item()),
                Q1Stat(physical["_q_1"].item()),
                Q3Stat(physical["_q_3"].item()),
                P95Stat(physical["_p_95"].item()),
                IQRStat(physical["_iqr"].item()),
            ]
        )


class _NumericProfile(ColumnProfile):
    _type: ClassVar[_TypeMap] = _TypeMap.NUMERIC

    def calc_stats(self, data: Frame) -> None:
        col = data.rename({self.colname: "_col"})
        try:
            res = (
                col.select(
                    _mean=MeanStat.expr,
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
                _mean=MeanStat.expr,
                _median=MedianStat.expr,
                _std=StdStat.expr,
                _min=MinStat.expr,
                _max=MaxStat.expr,
                **{
                    name: nw.lit(None, dtype=nw.Float64())
                    for name in ("_p_05", "_q_1", "_q_3", "_p_95", "_iqr")
                },
            )

        summarized = _as_physical(res).to_dict()
        self.statistics.extend(
            [
                MeanStat(summarized["_mean"].item()),
                MedianStat(summarized["_median"].item()),
                StdStat(summarized["_std"].item()),
                MinStat(summarized["_min"].item()),
                MaxStat(summarized["_max"].item()),
                P05Stat(summarized["_p_05"].item()),
                Q1Stat(summarized["_q_1"].item()),
                Q3Stat(summarized["_q_3"].item()),
                P95Stat(summarized["_p_95"].item()),
                IQRStat(summarized["_iqr"].item()),
            ]
        )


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
