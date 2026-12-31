import datetime
from _typeshed import Incomplete
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from great_tables import GT
from narwhals.typing import IntoDataFrame, IntoFrame
from pathlib import Path
from pointblank._baseline import Anomaly, Baseline
from pointblank._nested import ListColumn
from pointblank._typing import SegmentSpec, Tolerance
from pointblank._utils import _PBUnresolvedColumn
from pointblank.ablation import Ablation
from pointblank.column import Column, ColumnSelector, ColumnSelectorNarwhals, ReferenceColumn
from pointblank.geo import GeoPoint
from pointblank.missing import MissingSpec
from pointblank.multivalidate import MultiValidate
from pointblank.schema import Schema
from pointblank.steps import Steps
from pointblank.thresholds import Actions, FinalActions, Thresholds
from typing import Any, Callable, Literal, ParamSpec, TypeVar

__all__ = [
    "get_action_metadata",
    "get_validation_summary",
    "config",
    "load_dataset",
    "read_file",
    "write_file",
    "write_results",
    "read_results",
    "get_data_path",
    "preview",
    "missing_vals_tbl",
    "get_column_count",
    "get_row_count",
    "connect_to_table",
    "print_database_tables",
    "Validate",
]

P = ParamSpec("P")
R = TypeVar("R")

def _get_current_validation() -> Validate | None: ...

global_config: PointblankConfig

def _process_data(data: Any, lazy: bool = ...) -> Any: ...
def _check_data_was_read(data: Any, param: str = ...) -> None: ...
def _extract_as_csv(extract: Any) -> str: ...
def _validation_info_to_step(
    vi: _ValidationInfo,
    global_thresholds: Thresholds | None,
    global_actions: Actions | None,
    warnings_out: list[str],
    keep_objects: bool = ...,
    as_interrogated: bool = ...,
    global_brief: str | None = ...,
) -> tuple[str, dict[str, Any]] | None: ...
def _as_python_scalar(value: Any) -> Any: ...
def _render_code_value(value: Any, in_segments: bool = ...) -> str: ...
def _code_value_imports(value: Any, in_segments: bool = ...) -> set[str]: ...
def _render_schema_code(schema: Schema | None) -> str: ...
def _is_scorer_adapter(value: Any) -> bool: ...
def _handle_connection_errors(e: Exception, connection_string: str) -> Any: ...
def _step_counts_toward_passing(step: _ValidationInfo) -> bool: ...
def _check_duplicates_policy(
    duplicates: str | None, duplicates_order_by: str | list[str] | None, columns: list[str]
) -> list[str]: ...
def _row_result_steps(
    validation_info: list[_ValidationInfo], duplicates: str | None
) -> tuple[list[_ValidationInfo], list[tuple[int, str]]]: ...
def _has_kept_scores(validation: _ValidationInfo) -> bool: ...
def _step_row_results(
    validation: _ValidationInfo,
    data_nw: Any,
    index_name: str,
    duplicates: str | None,
    duplicates_order_by: list[str],
    extra: tuple[str, ...] = ...,
) -> Any: ...
def _normalize_reporting_language(lang: str | None) -> str: ...
def _parse_max_age(
    max_age: str | datetime.timedelta, param_name: str = ...
) -> datetime.timedelta: ...
def _timedelta_to_duration_str(td: datetime.timedelta) -> str: ...
def _parse_reference_time(reference_time: str) -> datetime.datetime: ...
def _validation_info_as_dict(validation_info: list[_ValidationInfo]) -> dict: ...
def _aggregate_dimension_units(validation_info: list[_ValidationInfo]) -> dict[str, list[int]]: ...
def _compute_dimension_scores(validation_info: list[_ValidationInfo]) -> dict[str, float]: ...
def _dimension_weights() -> dict[str, float] | None: ...
def _compute_health_score(
    validation_info: list[_ValidationInfo], dimension_weights: dict[str, float] | None = ...
) -> float: ...
def _dimension_pill(dimension: str, lang: str, score: float | None = ...) -> str: ...
def _get_report_text(key: str, lang: str) -> str: ...
def _health_score_color(score: float) -> str: ...
def _segment_label(segments: Any) -> str: ...
def _add_report_step_text(
    validation_info: list[_ValidationInfo],
    validation_info_dict: dict[str, Any],
    lang: str,
    locale: str,
    interrogation_performed: bool,
    escape_text: bool = ...,
) -> None: ...
def _region_literal(region: Any) -> Any: ...
def _geo_values_parts(
    assertion_type: str, value: dict[str, Any], lang: str = ...
) -> tuple[str, list[str]]: ...
def _generate_agg_docstring(name: str) -> str: ...
def get_action_metadata() -> dict | None: ...
def get_validation_summary() -> dict | None: ...
@dataclass
class PointblankConfig:
    report_incl_header: bool = ...
    report_incl_footer: bool = ...
    report_incl_footer_timings: bool = ...
    report_incl_footer_notes: bool = ...
    report_incl_dimensions: bool = ...
    report_incl_extracts: bool = ...
    preview_incl_header: bool = ...
    dimension_map: dict[str, str] | None = ...
    dimension_weights: dict[str, float] | None = ...
    dimension_thresholds: dict[str, float] | None = ...
    def __repr__(self) -> str: ...

def config(
    report_incl_header: bool = True,
    report_incl_footer: bool = True,
    report_incl_footer_timings: bool = True,
    report_incl_footer_notes: bool = True,
    report_incl_dimensions: bool = False,
    report_incl_extracts: bool = True,
    preview_incl_header: bool = True,
    dimension_map: dict[str, str] | None = None,
    dimension_weights: dict[str, float] | None = None,
    dimension_thresholds: dict[str, float] | None = None,
) -> PointblankConfig: ...
def load_dataset(
    dataset: Literal[
        "small_table",
        "game_revenue",
        "nycflights",
        "global_sales",
        "training_runs",
        "depots",
        "service_zones",
        "toronto_roads",
        "toronto_districts",
        "weather_stations",
        "pacific_tracks",
        "lisbon_parcels",
        "eu_shipments",
        "china_rail_stations",
        "china_rail_lines",
        "australia_roads",
        "german_wind_turbines",
    ] = "small_table",
    tbl_type: Literal["polars", "pandas", "duckdb", "geopandas"] = "polars",
) -> Any: ...
def read_file(filepath: str | Path) -> Validate: ...
def write_file(
    validation: Validate,
    filename: str,
    path: str | None = None,
    keep_tbl: bool = False,
    keep_extracts: bool = False,
    quiet: bool = False,
) -> None: ...
def write_results(
    validation: Validate,
    filename: str,
    path: str | Path | None = None,
    metadata: dict[str, Any] | None = None,
    run_id: str | None = None,
) -> None: ...
def read_results(filepath: str | Path) -> Validate: ...
def get_data_path(
    dataset: Literal[
        "small_table",
        "game_revenue",
        "nycflights",
        "global_sales",
        "training_runs",
        "depots",
        "service_zones",
        "toronto_roads",
        "toronto_districts",
        "weather_stations",
        "pacific_tracks",
        "lisbon_parcels",
        "eu_shipments",
        "china_rail_stations",
        "china_rail_lines",
        "australia_roads",
        "german_wind_turbines",
    ] = "small_table",
    file_type: Literal["csv", "parquet", "duckdb"] = "csv",
) -> str: ...
def preview(
    data: Any,
    columns_subset: str | list[str] | Column | None = None,
    n_head: int = 5,
    n_tail: int = 5,
    limit: int = 50,
    show_row_numbers: bool = True,
    max_col_width: int = 250,
    min_tbl_width: int = 500,
    incl_header: bool | None = None,
) -> GT: ...
def missing_vals_tbl(
    data: Any, missing: dict[str, MissingSpec] | None = None, as_heatmap: bool = False
) -> GT: ...
def get_column_count(data: Any) -> int: ...
def get_row_count(data: Any) -> int: ...
@dataclass
class _ValidationInfo:
    @classmethod
    def from_agg_validator(
        cls,
        assertion_type: str,
        columns: _PBUnresolvedColumn,
        value: float | Column | ReferenceColumn | Baseline | Anomaly,
        tol: Tolerance = 0,
        thresholds: float | bool | tuple | dict | Thresholds | None = None,
        brief: str | bool | None = False,
        actions: Actions | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> _ValidationInfo: ...
    i: int | None = ...
    i_o: int | None = ...
    step_id: str | None = ...
    sha1: str | None = ...
    assertion_type: str | None = ...
    column: Any | None = ...
    column_spec: Any | None = ...
    values: Any | list[Any] | tuple | None = ...
    inclusive: tuple[bool, bool] | None = ...
    na_pass: bool | None = ...
    missing: Any | None = ...
    pre: Callable | None = ...
    segments: Any | None = ...
    segments_spec: Any | None = ...
    thresholds: Thresholds | None = ...
    actions: Actions | None = ...
    label: str | None = ...
    brief: str | None = ...
    brief_spec: str | None = ...
    autobrief: str | None = ...
    dimension: str | None = ...
    active: bool | Callable | None = ...
    active_spec: bool | Callable | None = ...
    expr_source: str | None = ...
    eval_error: bool | None = ...
    all_passed: bool | None = ...
    n: int | None = ...
    n_passed: int | None = ...
    n_failed: int | None = ...
    f_passed: int | None = ...
    f_failed: float | None = ...
    warning: bool | None = ...
    error: bool | None = ...
    critical: bool | None = ...
    failure_text: str | None = ...
    tbl_checked: Any = ...
    row_index_map: Any = ...
    field_columns: dict[str, str] | None = ...
    extract: Any = ...
    val_info: dict[str, Any] | None = ...
    time_processed: str | None = ...
    proc_duration_s: float | None = ...
    notes: dict[str, dict[str, str]] | None = ...
    measure: int | float | None = ...
    measure_key: str | None = ...
    baseline: dict[str, Any] | None = ...
    trend: dict[str, Any] | None = ...
    def get_val_info(self) -> dict[str, Any] | None: ...
    def _restore_plan(self) -> None: ...
    def _add_note(self, key: str, markdown: str, text: str | None = None) -> None: ...
    def _get_notes(self, format: str = "dict") -> dict[str, dict[str, str]] | list[str] | None: ...
    def _get_note(self, key: str, format: str = "dict") -> dict[str, str] | str | None: ...
    def _has_notes(self) -> bool: ...

class _UnserializablePlaceholder:
    __slots__: Incomplete
    code: Incomplete
    yaml_value: Incomplete
    note: Incomplete
    def __init__(self, code: str, note: str, yaml_value: Any = None) -> None: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

def connect_to_table(connection_string: str) -> Any: ...
def print_database_tables(connection_string: str) -> list[str]: ...
@dataclass
class Validate:
    data: IntoDataFrame
    reference: IntoFrame | None = ...
    tbl_name: str | None = ...
    label: str | None = ...
    thresholds: int | float | bool | tuple | dict | Thresholds | None = ...
    actions: Actions | None = ...
    final_actions: FinalActions | None = ...
    brief: str | bool | None = ...
    lang: str | None = ...
    locale: str | None = ...
    owner: str | None = ...
    consumers: str | list[str] | None = ...
    version: str | None = ...
    history: str | Path | list[str | Path] | tuple[str | Path, ...] | MultiValidate | None = ...
    def _normalized_thresholds(self) -> Thresholds: ...
    def _normalized_brief(self) -> str | None: ...
    def _normalized_lang(self) -> str: ...
    def _normalized_locale(self) -> str: ...
    def _check_not_results_only(self, method: str) -> None: ...
    def _report_tbl_type(self) -> str | None: ...
    _data_source: str | None = ...
    _reference_source: str | None = ...
    _saved_tbl_type: str | None = ...
    _results_only: bool = ...
    _results_file: dict[str, Any] | None = ...
    _unmatched_not_applicable: bool = ...
    col_names: list[str] | None = ...
    col_types: list[str] | None = ...
    time_start: datetime.datetime | None = ...
    time_end: datetime.datetime | None = ...
    validation_info: list[_ValidationInfo] = ...
    def __post_init__(self) -> None: ...
    def _add_agg_validation(
        self,
        *,
        assertion_type: str,
        columns: str
        | Collection[str]
        | Column
        | ListColumn
        | ColumnSelector
        | ColumnSelectorNarwhals,
        value,
        tol: int = 0,
        thresholds=None,
        brief: bool = False,
        actions=None,
        active: bool = True,
        dimension: str | None = None,
    ): ...
    def set_tbl(
        self, tbl: Any, tbl_name: str | None = None, label: str | None = None
    ) -> Validate: ...
    def _repr_html_(self) -> str: ...
    def add_steps(
        self,
        *steps: Steps | Validate,
        active: bool | Callable | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        exclude: list[str | int] | None = None,
        columns_map: dict[str, str] | None = None,
    ) -> Validate: ...
    def col_vals_gt(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        value: float | int | Column,
        na_pass: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_lt(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        value: float | int | Column,
        na_pass: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_eq(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        value: float | int | Column,
        na_pass: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_ne(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        value: float | int | Column,
        na_pass: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_ge(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        value: float | int | Column,
        na_pass: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_le(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        value: float | int | Column,
        na_pass: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_between(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        left: float | int | Column,
        right: float | int | Column,
        inclusive: tuple[bool, bool] = (True, True),
        na_pass: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_outside(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        left: float | int | Column,
        right: float | int | Column,
        inclusive: tuple[bool, bool] = (True, True),
        na_pass: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_in_set(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        set: Collection[Any],
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_not_in_set(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        set: Collection[Any],
        na_pass: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_increasing(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        allow_stationary: bool = False,
        decreasing_tol: float | None = None,
        na_pass: bool = False,
        order_by: str | list[str] | None = None,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_decreasing(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        allow_stationary: bool = False,
        increasing_tol: float | None = None,
        na_pass: bool = False,
        order_by: str | list[str] | None = None,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_not_outlier(
        self,
        columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals,
        method: Literal["mad", "iqr", "zscore"] = "mad",
        k: float | None = None,
        window: int | None = None,
        order_by: str | list[str] | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_within_runs(
        self,
        columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals,
        runs: list[Any],
        keys: str | list[str],
        method: Literal["zscore", "mad", "iqr", "range"] = "zscore",
        k: float | None = None,
        spread: Literal["pooled", "key"] | None = None,
        atol: float = 0,
        rtol: float = 0,
        min_runs: int = 2,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_null(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_not_null(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_blank(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_not_blank(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_regex(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        pattern: str,
        na_pass: bool = False,
        inverse: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_within_spec(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        spec: str,
        na_pass: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_str_len(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        min_val: int | None = None,
        max_val: int | None = None,
        na_pass: bool = False,
        missing: MissingSpec | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_expr(
        self,
        expr: Any,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_sql(
        self,
        condition: str,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_exists(
        self,
        columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_pct_null(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        p: float | Baseline | Anomaly,
        tol: Tolerance = 0,
        thresholds: int | float | None | bool | tuple | dict | Thresholds = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_pct_missing(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        missing: MissingSpec,
        max_pct: float,
        reason: str | None = None,
        category: str | None = None,
        thresholds: int | float | None | bool | tuple | dict | Thresholds = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_missing_coded(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        missing: MissingSpec,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_missing_only_coded(
        self,
        columns: str | list[str] | Column | ListColumn | ColumnSelector | ColumnSelectorNarwhals,
        missing: MissingSpec,
        allowed: Collection[Any] | None = None,
        min_val: float | int | None = None,
        max_val: float | int | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def rows_distinct(
        self,
        columns_subset: str
        | list[str]
        | Column
        | ColumnSelector
        | ColumnSelectorNarwhals
        | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def rows_complete(
        self,
        columns_subset: str
        | list[str]
        | Column
        | ColumnSelector
        | ColumnSelectorNarwhals
        | None = None,
        blank_is_null: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_missing_consistent(
        self,
        columns: list[str],
        missing: MissingSpec,
        when_reason: str,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def prompt(
        self,
        prompt: str,
        model: str | list[str],
        columns_subset: str | list[str] | None = None,
        attachments: list | None = None,
        batch_size: int = 1000,
        max_concurrent: int = 3,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
        aggregate: str = "majority",
    ) -> Validate: ...
    def col_vals_scored(
        self,
        columns: str | list[str],
        scorer: Callable[..., Any],
        min_val: float | None = None,
        max_val: float | None = None,
        na_pass: bool = False,
        cache: bool | str | Path = True,
        keep_scores: bool = True,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def rows_near_distinct(
        self,
        columns: str | list[str],
        method: Literal["minhash", "exact"] = "minhash",
        threshold: float = 0.85,
        ngram: int = 5,
        num_perm: int = 128,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def rows_not_contaminated(
        self,
        columns: str | list[str],
        reference: Any,
        reference_columns: str | list[str] | None = None,
        method: Literal["ngram", "exact", "minhash"] = "ngram",
        ngram: int | None = None,
        threshold: float = 0.8,
        num_perm: int = 128,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_chat_format(
        self,
        columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals,
        roles: Sequence[str] = ("system", "user", "assistant"),
        alternate: bool = True,
        first_role: str | None = None,
        last_role: str | None = None,
        allow_empty: bool = False,
        role_key: str = "role",
        content_key: str = "content",
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_geo_valid(
        self,
        columns: str | list[str] | GeoPoint | Column | ColumnSelector | ColumnSelectorNarwhals,
        allow_empty: bool = False,
        allow_null_island: bool = False,
        allow_antimeridian_jump: bool = False,
        orientation: Literal["ccw", "cw"] | None = None,
        crs_area: bool = False,
        format: str | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_geo_type(
        self,
        columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals,
        types: str | list[str],
        dims: Literal["xy", "xyz", "xym", "xyzm"] | None = None,
        format: str | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_geo_in_region(
        self,
        columns: str | list[str] | GeoPoint | Column | ColumnSelector | ColumnSelectorNarwhals,
        region: Any,
        boundary: bool = True,
        format: str | None = None,
        na_pass: bool = False,
        ref_table: Any = None,
        ref_column: str | None = None,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_geo_crs_match(
        self,
        columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals,
        crs: Any,
        exact: bool = False,
        pre: Callable | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_geo_precision(
        self,
        columns: str | list[str] | GeoPoint | Column | ColumnSelector | ColumnSelectorNarwhals,
        min_decimals: int,
        format: str | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_geo_not_stacked(
        self,
        columns: str | list[str] | GeoPoint | Column | ColumnSelector | ColumnSelectorNarwhals,
        max_rows: int = 1,
        decimals: int | None = None,
        within: float | None = None,
        format: str | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_geo_speed(
        self,
        columns: str | list[str] | GeoPoint | Column | ColumnSelector | ColumnSelectorNarwhals,
        max_speed: float,
        order_by: str,
        by: str | list[str] | None = None,
        units: Literal["km/h", "m/s", "mph", "kn"] = "km/h",
        format: str | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_geo_not_overlapping(
        self,
        columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals,
        max_overlap: float = 0,
        format: str | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_geo_coverage(
        self,
        columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals,
        gap_width: float = 0,
        match_vertices: bool = True,
        format: str | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_geo_not_dangling(
        self,
        columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals,
        tolerance: float,
        format: str | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_geo_noded(
        self,
        columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals,
        at: str = "vertices",
        format: str | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_geo_not_isolated(
        self,
        columns: str | list[str] | GeoPoint | Column | ColumnSelector | ColumnSelectorNarwhals,
        max_distance: float,
        min_rows: int = 1,
        format: str | None = None,
        na_pass: bool = False,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_text_quality(
        self,
        columns: str | list[str],
        min_words: int | None = 50,
        max_words: int | None = 100000,
        min_mean_word_length: float | None = 3,
        max_mean_word_length: float | None = 10,
        max_symbol_ratio: float | None = 0.1,
        max_bullet_lines: float | None = 0.9,
        max_ellipsis_lines: float | None = 0.3,
        min_alpha_words: float | None = 0.8,
        min_stop_words: int | None = 2,
        max_repeated_lines: float | None = 0.3,
        stop_words: Sequence[str] | None = None,
        na_pass: bool = True,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_in_language(
        self,
        columns: str | list[str],
        expected: str | list[str] | None = None,
        expected_column: str | None = None,
        min_confidence: float = 0.5,
        backend: str | Callable[[str], Any] = "langid",
        model: str | None = None,
        na_pass: bool = False,
        cache: bool | str | Path = True,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_token_len(
        self,
        columns: str | list[str],
        tokenizer: str | Any,
        min_val: int | None = None,
        max_val: int | None = None,
        na_pass: bool = False,
        cache: bool | str | Path = True,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_no_pii(
        self,
        columns: str | list[str],
        entities: Sequence[str] | Mapping[str, str | None] = ("email", "phone", "credit_card"),
        na_pass: bool = True,
        pre: Callable | None = None,
        segments: SegmentSpec | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_schema_match(
        self,
        schema: Schema,
        complete: bool = True,
        in_order: bool = True,
        case_sensitive_colnames: bool = True,
        case_sensitive_dtypes: bool = True,
        full_match_dtypes: bool = True,
        pre: Callable | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def row_count_match(
        self,
        count: int | Baseline | Anomaly | Any,
        tol: Tolerance = 0,
        inverse: bool = False,
        pre: Callable | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def data_freshness(
        self,
        column: str,
        max_age: str | datetime.timedelta,
        reference_time: datetime.datetime | str | None = None,
        timezone: str | None = None,
        allow_tz_mismatch: bool = False,
        allow_future: bool | str | datetime.timedelta = False,
        pre: Callable | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_count_match(
        self,
        count: int | Baseline | Anomaly | Any,
        inverse: bool = False,
        pre: Callable | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def col_vals_in_table(
        self,
        columns: str | list[str],
        ref_table: Any,
        ref_column: str | list[str],
        na_pass: bool = False,
        pre: Callable | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def tbl_match(
        self,
        tbl_compare: Any,
        keys: str | list[str] | None = None,
        columns: str | list[str] | None = None,
        column_map: dict[str, str] | None = None,
        tolerance: Any = None,
        normalize: dict[str, Any] | None = None,
        null_equal: bool = True,
        schema: Literal["strict", "common"] = "strict",
        dup_keys: Literal["flag", "compare"] = "flag",
        order_by: str | list[str] | None = None,
        partitions: int | None = None,
        pre: Callable | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def tbl_reconcile(
        self,
        tbl_compare: Any,
        keys: str | list[str] | None = None,
        measures: str | list[str] | None = None,
        agg: str | dict[str, str | list[str]] = "sum",
        tolerance: Any = None,
        column_map: dict[str, str] | None = None,
        partitions: int | None = None,
        pre: Callable | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def conjointly(
        self,
        *exprs: Callable,
        pre: Callable | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def specially(
        self,
        expr: Callable,
        pre: Callable | None = None,
        thresholds: int | float | bool | tuple | dict | Thresholds | None = None,
        actions: Actions | None = None,
        brief: str | bool | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate: ...
    def interrogate(
        self,
        collect_extracts: bool = True,
        collect_tbl_checked: bool = True,
        get_first_n: int | None = None,
        sample_n: int | None = None,
        sample_frac: int | float | None = None,
        extract_limit: int = 500,
    ) -> Validate: ...
    def all_passed(self) -> bool: ...
    def assert_passing(self) -> None: ...
    def assert_below_threshold(
        self, level: str = "warning", i: int | None = None, message: str | None = None
    ) -> None: ...
    def above_threshold(self, level: str = "warning", i: int | None = None) -> bool: ...
    def n(self, i: int | list[int] | None = None, scalar: bool = False) -> dict[int, int] | int: ...
    def n_passed(
        self, i: int | list[int] | None = None, scalar: bool = False
    ) -> dict[int, int] | int: ...
    def n_failed(
        self, i: int | list[int] | None = None, scalar: bool = False
    ) -> dict[int, int] | int: ...
    def f_passed(
        self, i: int | list[int] | None = None, scalar: bool = False
    ) -> dict[int, float] | float: ...
    def f_failed(
        self, i: int | list[int] | None = None, scalar: bool = False
    ) -> dict[int, float] | float: ...
    def warning(
        self, i: int | list[int] | None = None, scalar: bool = False
    ) -> dict[int, bool] | bool: ...
    def error(
        self, i: int | list[int] | None = None, scalar: bool = False
    ) -> dict[int, bool] | bool: ...
    def critical(
        self, i: int | list[int] | None = None, scalar: bool = False
    ) -> dict[int, bool] | bool: ...
    def calibrate_prompt(self, i: int, labels: str | Any) -> dict[str, Any]: ...
    def _prompt_step(self, i: int) -> _ValidationInfo: ...
    def get_data_extracts(
        self, i: int | list[int] | None = None, frame: bool = False
    ) -> dict[int, Any] | Any: ...
    def _serialize_steps(self, warnings_out: list[str]) -> list[tuple[str, dict[str, Any]]]: ...
    def to_code(self) -> str: ...
    def to_yaml(self, path: str | Path | None = None) -> str: ...
    def to_json_schema(self, path: str | Path | None = None) -> dict[str, Any]: ...
    def to_data_card(
        self,
        format: str = "huggingface",
        path: str | Path | None = None,
        ablation: Ablation | None = None,
        title: str | None = None,
        description: str | None = None,
        license: str | None = None,
        language: str | list[str] | None = None,
        source: str | None = None,
        citation: str | None = None,
        column_descriptions: dict[str, str] | None = None,
        by: str | None = None,
        lang: str | None = None,
        locale: str | None = None,
    ) -> str: ...
    def _enrich_schema_types(self, schema_doc: dict[str, Any]) -> None: ...
    def _covered_columns(self) -> set[str]: ...
    def _auto_improvement_instruction(self) -> str: ...
    def suggest_improvements(
        self,
        model: str,
        api_key: str | None = None,
        verify_ssl: bool = True,
        max_reprompts: int = 1,
    ) -> Any: ...
    def from_prompt(
        self,
        prompt: str,
        model: str,
        api_key: str | None = None,
        verify_ssl: bool = True,
        max_reprompts: int = 1,
    ) -> Any: ...
    def get_dimension_scores(self, by: str | None = None) -> dict[Any, Any]: ...
    def _steps_by_segment(self, by: str) -> dict[Any, list[_ValidationInfo]]: ...
    def get_health_score(self, by: str | None = None) -> float | dict[Any, float]: ...
    def assert_dimension_scores(
        self,
        thresholds: dict[str, float] | None = None,
        message: str | None = None,
        by: str | None = None,
    ) -> None: ...
    def get_scorecard(self, title: str | None = ":default:", by: str | None = None) -> GT: ...
    def _dimension_scorecard(
        self, dimension_scores: dict[str, float], lang: str, df_lib: Any
    ) -> GT: ...
    def get_json_report(
        self, use_fields: list[str] | None = None, exclude_fields: list[str] | None = None
    ) -> str: ...
    def get_sundered_data(
        self,
        type: str = "pass",
        duplicates: str | None = None,
        duplicates_order_by: str | list[str] | None = None,
    ) -> Any: ...
    def get_row_flags(
        self,
        duplicates: str | None = "keep_first",
        duplicates_order_by: str | list[str] | None = None,
    ) -> Any: ...
    def get_notes(
        self, i: int, format: str = "dict"
    ) -> dict[str, dict[str, str]] | list[str] | None: ...
    def get_note(self, i: int, key: str, format: str = "dict") -> dict[str, str] | str | None: ...
    def get_tabular_report(
        self,
        title: str | None = ":default:",
        incl_header: bool | None = None,
        incl_footer: bool | None = None,
        incl_footer_timings: bool | None = None,
        incl_footer_notes: bool | None = None,
        incl_dimensions: bool | None = None,
        incl_extracts: bool | None = None,
    ) -> GT: ...
    def get_step_report(
        self,
        i: int,
        columns_subset: str | list[str] | Column | None = None,
        header: str = ":default:",
        limit: int | None = 10,
    ) -> GT: ...
    def get_dataframe_report(
        self, tbl_type: Literal["polars", "pandas", "duckdb"] = "polars"
    ) -> Any: ...
    def _add_validation(self, validation_info): ...
    def _evaluate_column_exprs(self, validation_info): ...
    def _evaluate_segments(self, validation_info): ...
    def _get_validation_dict(self, i: int | list[int] | None, attr: str) -> dict[int, Any]: ...
    def _execute_final_actions(self) -> None: ...
    def _get_highest_severity_level(self) -> str: ...

    # === GENERATED START ===
    def col_sum_eq(
        self,
        columns: _PBUnresolvedColumn,
        value: float | Column | ReferenceColumn | Baseline | Anomaly | None = None,
        tol: Tolerance = 0,
        thresholds: float | bool | tuple | dict | Thresholds | None = None,
        brief: str | bool = False,
        actions: Actions | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate:
        """Assert the values in a column sum to a value eq some `value`.

        Args:
            columns (_PBUnresolvedColumn): Column or collection of columns to validate.
            value (float | Column | ReferenceColumn | Baseline | Anomaly | None): Target value to
                validate against: a number, col("other") for the same aggregate of another column,
                ref("name") for the same aggregate of a reference-data column, baseline() for the
                aggregate in earlier runs (given with Validate(history=)), or anomaly() (for the
                `_eq` methods) to check that the aggregate is in the normal range of the earlier
                runs. If None and reference data is set on the Validate object, defaults to
                ref(column).
            tol (Tolerance, optional): Tolerance around the target. A value below 1 is relative
                (0.05 is 5% of the target), 1 or more is absolute, and a (lower, upper) tuple
                gives asymmetric bounds. Defaults to 0.
            thresholds (float | bool | tuple | dict | Thresholds | None, optional): Custom thresholds for
                the bounds. See examples for usage. Defaults to None.
            brief (str | bool, optional): Explanation of validation operation. Defaults to False.
            actions (Actions | None, optional): Actions to take after validation. Defaults to None.
            active (bool, optional): Whether to activate the validation. Defaults to True.
            dimension (str | None, optional): Data quality dimension for health scoring. If None,
                inferred automatically from the assertion type. Defaults to None.

        Returns:
            Validate: A `Validate` instance with the new validation method added.

        Examples:
        >>> import polars as pl
        >>>
        >>> data = pl.DataFrame({"a": [1, 2, 3, 4, 5]})
        >>> v = Validate(data).col_sum_eq("a", 15)
        >>> v.assert_passing()
        """
        ...

    def col_sum_gt(
        self,
        columns: _PBUnresolvedColumn,
        value: float | Column | ReferenceColumn | Baseline | Anomaly | None = None,
        tol: Tolerance = 0,
        thresholds: float | bool | tuple | dict | Thresholds | None = None,
        brief: str | bool = False,
        actions: Actions | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate:
        """Assert the values in a column sum to a value gt some `value`.

        Args:
            columns (_PBUnresolvedColumn): Column or collection of columns to validate.
            value (float | Column | ReferenceColumn | Baseline | Anomaly | None): Target value to
                validate against: a number, col("other") for the same aggregate of another column,
                ref("name") for the same aggregate of a reference-data column, baseline() for the
                aggregate in earlier runs (given with Validate(history=)), or anomaly() (for the
                `_eq` methods) to check that the aggregate is in the normal range of the earlier
                runs. If None and reference data is set on the Validate object, defaults to
                ref(column).
            tol (Tolerance, optional): Tolerance around the target. A value below 1 is relative
                (0.05 is 5% of the target), 1 or more is absolute, and a (lower, upper) tuple
                gives asymmetric bounds. Defaults to 0.
            thresholds (float | bool | tuple | dict | Thresholds | None, optional): Custom thresholds for
                the bounds. See examples for usage. Defaults to None.
            brief (str | bool, optional): Explanation of validation operation. Defaults to False.
            actions (Actions | None, optional): Actions to take after validation. Defaults to None.
            active (bool, optional): Whether to activate the validation. Defaults to True.
            dimension (str | None, optional): Data quality dimension for health scoring. If None,
                inferred automatically from the assertion type. Defaults to None.

        Returns:
            Validate: A `Validate` instance with the new validation method added.

        Examples:
        >>> import polars as pl
        >>>
        >>> data = pl.DataFrame({"a": [1, 2, 3, 4, 5]})
        >>> v = Validate(data).col_sum_gt("a", 10)
        >>> v.assert_passing()
        """
        ...

    def col_sum_ge(
        self,
        columns: _PBUnresolvedColumn,
        value: float | Column | ReferenceColumn | Baseline | Anomaly | None = None,
        tol: Tolerance = 0,
        thresholds: float | bool | tuple | dict | Thresholds | None = None,
        brief: str | bool = False,
        actions: Actions | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate:
        """Assert the values in a column sum to a value ge some `value`.

        Args:
            columns (_PBUnresolvedColumn): Column or collection of columns to validate.
            value (float | Column | ReferenceColumn | Baseline | Anomaly | None): Target value to
                validate against: a number, col("other") for the same aggregate of another column,
                ref("name") for the same aggregate of a reference-data column, baseline() for the
                aggregate in earlier runs (given with Validate(history=)), or anomaly() (for the
                `_eq` methods) to check that the aggregate is in the normal range of the earlier
                runs. If None and reference data is set on the Validate object, defaults to
                ref(column).
            tol (Tolerance, optional): Tolerance around the target. A value below 1 is relative
                (0.05 is 5% of the target), 1 or more is absolute, and a (lower, upper) tuple
                gives asymmetric bounds. Defaults to 0.
            thresholds (float | bool | tuple | dict | Thresholds | None, optional): Custom thresholds for
                the bounds. See examples for usage. Defaults to None.
            brief (str | bool, optional): Explanation of validation operation. Defaults to False.
            actions (Actions | None, optional): Actions to take after validation. Defaults to None.
            active (bool, optional): Whether to activate the validation. Defaults to True.
            dimension (str | None, optional): Data quality dimension for health scoring. If None,
                inferred automatically from the assertion type. Defaults to None.

        Returns:
            Validate: A `Validate` instance with the new validation method added.

        Examples:
        >>> import polars as pl
        >>>
        >>> data = pl.DataFrame({"a": [1, 2, 3, 4, 5]})
        >>> v = Validate(data).col_sum_ge("a", 15)
        >>> v.assert_passing()
        """
        ...

    def col_sum_lt(
        self,
        columns: _PBUnresolvedColumn,
        value: float | Column | ReferenceColumn | Baseline | Anomaly | None = None,
        tol: Tolerance = 0,
        thresholds: float | bool | tuple | dict | Thresholds | None = None,
        brief: str | bool = False,
        actions: Actions | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate:
        """Assert the values in a column sum to a value lt some `value`.

        Args:
            columns (_PBUnresolvedColumn): Column or collection of columns to validate.
            value (float | Column | ReferenceColumn | Baseline | Anomaly | None): Target value to
                validate against: a number, col("other") for the same aggregate of another column,
                ref("name") for the same aggregate of a reference-data column, baseline() for the
                aggregate in earlier runs (given with Validate(history=)), or anomaly() (for the
                `_eq` methods) to check that the aggregate is in the normal range of the earlier
                runs. If None and reference data is set on the Validate object, defaults to
                ref(column).
            tol (Tolerance, optional): Tolerance around the target. A value below 1 is relative
                (0.05 is 5% of the target), 1 or more is absolute, and a (lower, upper) tuple
                gives asymmetric bounds. Defaults to 0.
            thresholds (float | bool | tuple | dict | Thresholds | None, optional): Custom thresholds for
                the bounds. See examples for usage. Defaults to None.
            brief (str | bool, optional): Explanation of validation operation. Defaults to False.
            actions (Actions | None, optional): Actions to take after validation. Defaults to None.
            active (bool, optional): Whether to activate the validation. Defaults to True.
            dimension (str | None, optional): Data quality dimension for health scoring. If None,
                inferred automatically from the assertion type. Defaults to None.

        Returns:
            Validate: A `Validate` instance with the new validation method added.

        Examples:
        >>> import polars as pl
        >>>
        >>> data = pl.DataFrame({"a": [1, 2, 3, 4, 5]})
        >>> v = Validate(data).col_sum_lt("a", 20)
        >>> v.assert_passing()
        """
        ...

    def col_sum_le(
        self,
        columns: _PBUnresolvedColumn,
        value: float | Column | ReferenceColumn | Baseline | Anomaly | None = None,
        tol: Tolerance = 0,
        thresholds: float | bool | tuple | dict | Thresholds | None = None,
        brief: str | bool = False,
        actions: Actions | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate:
        """Assert the values in a column sum to a value le some `value`.

        Args:
            columns (_PBUnresolvedColumn): Column or collection of columns to validate.
            value (float | Column | ReferenceColumn | Baseline | Anomaly | None): Target value to
                validate against: a number, col("other") for the same aggregate of another column,
                ref("name") for the same aggregate of a reference-data column, baseline() for the
                aggregate in earlier runs (given with Validate(history=)), or anomaly() (for the
                `_eq` methods) to check that the aggregate is in the normal range of the earlier
                runs. If None and reference data is set on the Validate object, defaults to
                ref(column).
            tol (Tolerance, optional): Tolerance around the target. A value below 1 is relative
                (0.05 is 5% of the target), 1 or more is absolute, and a (lower, upper) tuple
                gives asymmetric bounds. Defaults to 0.
            thresholds (float | bool | tuple | dict | Thresholds | None, optional): Custom thresholds for
                the bounds. See examples for usage. Defaults to None.
            brief (str | bool, optional): Explanation of validation operation. Defaults to False.
            actions (Actions | None, optional): Actions to take after validation. Defaults to None.
            active (bool, optional): Whether to activate the validation. Defaults to True.
            dimension (str | None, optional): Data quality dimension for health scoring. If None,
                inferred automatically from the assertion type. Defaults to None.

        Returns:
            Validate: A `Validate` instance with the new validation method added.

        Examples:
        >>> import polars as pl
        >>>
        >>> data = pl.DataFrame({"a": [1, 2, 3, 4, 5]})
        >>> v = Validate(data).col_sum_le("a", 15)
        >>> v.assert_passing()
        """
        ...

    def col_avg_eq(
        self,
        columns: _PBUnresolvedColumn,
        value: float | Column | ReferenceColumn | Baseline | Anomaly | None = None,
        tol: Tolerance = 0,
        thresholds: float | bool | tuple | dict | Thresholds | None = None,
        brief: str | bool = False,
        actions: Actions | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate:
        """Assert the values in a column avg to a value eq some `value`.

        Args:
            columns (_PBUnresolvedColumn): Column or collection of columns to validate.
            value (float | Column | ReferenceColumn | Baseline | Anomaly | None): Target value to
                validate against: a number, col("other") for the same aggregate of another column,
                ref("name") for the same aggregate of a reference-data column, baseline() for the
                aggregate in earlier runs (given with Validate(history=)), or anomaly() (for the
                `_eq` methods) to check that the aggregate is in the normal range of the earlier
                runs. If None and reference data is set on the Validate object, defaults to
                ref(column).
            tol (Tolerance, optional): Tolerance around the target. A value below 1 is relative
                (0.05 is 5% of the target), 1 or more is absolute, and a (lower, upper) tuple
                gives asymmetric bounds. Defaults to 0.
            thresholds (float | bool | tuple | dict | Thresholds | None, optional): Custom thresholds for
                the bounds. See examples for usage. Defaults to None.
            brief (str | bool, optional): Explanation of validation operation. Defaults to False.
            actions (Actions | None, optional): Actions to take after validation. Defaults to None.
            active (bool, optional): Whether to activate the validation. Defaults to True.
            dimension (str | None, optional): Data quality dimension for health scoring. If None,
                inferred automatically from the assertion type. Defaults to None.

        Returns:
            Validate: A `Validate` instance with the new validation method added.

        Examples:
        >>> import polars as pl
        >>>
        >>> data = pl.DataFrame({"a": [1, 2, 3, 4, 5]})
        >>> v = Validate(data).col_avg_eq("a", 3)
        >>> v.assert_passing()
        """
        ...

    def col_avg_gt(
        self,
        columns: _PBUnresolvedColumn,
        value: float | Column | ReferenceColumn | Baseline | Anomaly | None = None,
        tol: Tolerance = 0,
        thresholds: float | bool | tuple | dict | Thresholds | None = None,
        brief: str | bool = False,
        actions: Actions | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate:
        """Assert the values in a column avg to a value gt some `value`.

        Args:
            columns (_PBUnresolvedColumn): Column or collection of columns to validate.
            value (float | Column | ReferenceColumn | Baseline | Anomaly | None): Target value to
                validate against: a number, col("other") for the same aggregate of another column,
                ref("name") for the same aggregate of a reference-data column, baseline() for the
                aggregate in earlier runs (given with Validate(history=)), or anomaly() (for the
                `_eq` methods) to check that the aggregate is in the normal range of the earlier
                runs. If None and reference data is set on the Validate object, defaults to
                ref(column).
            tol (Tolerance, optional): Tolerance around the target. A value below 1 is relative
                (0.05 is 5% of the target), 1 or more is absolute, and a (lower, upper) tuple
                gives asymmetric bounds. Defaults to 0.
            thresholds (float | bool | tuple | dict | Thresholds | None, optional): Custom thresholds for
                the bounds. See examples for usage. Defaults to None.
            brief (str | bool, optional): Explanation of validation operation. Defaults to False.
            actions (Actions | None, optional): Actions to take after validation. Defaults to None.
            active (bool, optional): Whether to activate the validation. Defaults to True.
            dimension (str | None, optional): Data quality dimension for health scoring. If None,
                inferred automatically from the assertion type. Defaults to None.

        Returns:
            Validate: A `Validate` instance with the new validation method added.

        Examples:
        >>> import polars as pl
        >>>
        >>> data = pl.DataFrame({"a": [1, 2, 3, 4, 5]})
        >>> v = Validate(data).col_avg_gt("a", 2)
        >>> v.assert_passing()
        """
        ...

    def col_avg_ge(
        self,
        columns: _PBUnresolvedColumn,
        value: float | Column | ReferenceColumn | Baseline | Anomaly | None = None,
        tol: Tolerance = 0,
        thresholds: float | bool | tuple | dict | Thresholds | None = None,
        brief: str | bool = False,
        actions: Actions | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate:
        """Assert the values in a column avg to a value ge some `value`.

        Args:
            columns (_PBUnresolvedColumn): Column or collection of columns to validate.
            value (float | Column | ReferenceColumn | Baseline | Anomaly | None): Target value to
                validate against: a number, col("other") for the same aggregate of another column,
                ref("name") for the same aggregate of a reference-data column, baseline() for the
                aggregate in earlier runs (given with Validate(history=)), or anomaly() (for the
                `_eq` methods) to check that the aggregate is in the normal range of the earlier
                runs. If None and reference data is set on the Validate object, defaults to
                ref(column).
            tol (Tolerance, optional): Tolerance around the target. A value below 1 is relative
                (0.05 is 5% of the target), 1 or more is absolute, and a (lower, upper) tuple
                gives asymmetric bounds. Defaults to 0.
            thresholds (float | bool | tuple | dict | Thresholds | None, optional): Custom thresholds for
                the bounds. See examples for usage. Defaults to None.
            brief (str | bool, optional): Explanation of validation operation. Defaults to False.
            actions (Actions | None, optional): Actions to take after validation. Defaults to None.
            active (bool, optional): Whether to activate the validation. Defaults to True.
            dimension (str | None, optional): Data quality dimension for health scoring. If None,
                inferred automatically from the assertion type. Defaults to None.

        Returns:
            Validate: A `Validate` instance with the new validation method added.

        Examples:
        >>> import polars as pl
        >>>
        >>> data = pl.DataFrame({"a": [1, 2, 3, 4, 5]})
        >>> v = Validate(data).col_avg_ge("a", 3)
        >>> v.assert_passing()
        """
        ...

    def col_avg_lt(
        self,
        columns: _PBUnresolvedColumn,
        value: float | Column | ReferenceColumn | Baseline | Anomaly | None = None,
        tol: Tolerance = 0,
        thresholds: float | bool | tuple | dict | Thresholds | None = None,
        brief: str | bool = False,
        actions: Actions | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate:
        """Assert the values in a column avg to a value lt some `value`.

        Args:
            columns (_PBUnresolvedColumn): Column or collection of columns to validate.
            value (float | Column | ReferenceColumn | Baseline | Anomaly | None): Target value to
                validate against: a number, col("other") for the same aggregate of another column,
                ref("name") for the same aggregate of a reference-data column, baseline() for the
                aggregate in earlier runs (given with Validate(history=)), or anomaly() (for the
                `_eq` methods) to check that the aggregate is in the normal range of the earlier
                runs. If None and reference data is set on the Validate object, defaults to
                ref(column).
            tol (Tolerance, optional): Tolerance around the target. A value below 1 is relative
                (0.05 is 5% of the target), 1 or more is absolute, and a (lower, upper) tuple
                gives asymmetric bounds. Defaults to 0.
            thresholds (float | bool | tuple | dict | Thresholds | None, optional): Custom thresholds for
                the bounds. See examples for usage. Defaults to None.
            brief (str | bool, optional): Explanation of validation operation. Defaults to False.
            actions (Actions | None, optional): Actions to take after validation. Defaults to None.
            active (bool, optional): Whether to activate the validation. Defaults to True.
            dimension (str | None, optional): Data quality dimension for health scoring. If None,
                inferred automatically from the assertion type. Defaults to None.

        Returns:
            Validate: A `Validate` instance with the new validation method added.

        Examples:
        >>> import polars as pl
        >>>
        >>> data = pl.DataFrame({"a": [1, 2, 3, 4, 5]})
        >>> v = Validate(data).col_avg_lt("a", 5)
        >>> v.assert_passing()
        """
        ...

    def col_avg_le(
        self,
        columns: _PBUnresolvedColumn,
        value: float | Column | ReferenceColumn | Baseline | Anomaly | None = None,
        tol: Tolerance = 0,
        thresholds: float | bool | tuple | dict | Thresholds | None = None,
        brief: str | bool = False,
        actions: Actions | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate:
        """Assert the values in a column avg to a value le some `value`.

        Args:
            columns (_PBUnresolvedColumn): Column or collection of columns to validate.
            value (float | Column | ReferenceColumn | Baseline | Anomaly | None): Target value to
                validate against: a number, col("other") for the same aggregate of another column,
                ref("name") for the same aggregate of a reference-data column, baseline() for the
                aggregate in earlier runs (given with Validate(history=)), or anomaly() (for the
                `_eq` methods) to check that the aggregate is in the normal range of the earlier
                runs. If None and reference data is set on the Validate object, defaults to
                ref(column).
            tol (Tolerance, optional): Tolerance around the target. A value below 1 is relative
                (0.05 is 5% of the target), 1 or more is absolute, and a (lower, upper) tuple
                gives asymmetric bounds. Defaults to 0.
            thresholds (float | bool | tuple | dict | Thresholds | None, optional): Custom thresholds for
                the bounds. See examples for usage. Defaults to None.
            brief (str | bool, optional): Explanation of validation operation. Defaults to False.
            actions (Actions | None, optional): Actions to take after validation. Defaults to None.
            active (bool, optional): Whether to activate the validation. Defaults to True.
            dimension (str | None, optional): Data quality dimension for health scoring. If None,
                inferred automatically from the assertion type. Defaults to None.

        Returns:
            Validate: A `Validate` instance with the new validation method added.

        Examples:
        >>> import polars as pl
        >>>
        >>> data = pl.DataFrame({"a": [1, 2, 3, 4, 5]})
        >>> v = Validate(data).col_avg_le("a", 3)
        >>> v.assert_passing()
        """
        ...

    def col_sd_eq(
        self,
        columns: _PBUnresolvedColumn,
        value: float | Column | ReferenceColumn | Baseline | Anomaly | None = None,
        tol: Tolerance = 0,
        thresholds: float | bool | tuple | dict | Thresholds | None = None,
        brief: str | bool = False,
        actions: Actions | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate:
        """Assert the values in a column sd to a value eq some `value`.

        Args:
            columns (_PBUnresolvedColumn): Column or collection of columns to validate.
            value (float | Column | ReferenceColumn | Baseline | Anomaly | None): Target value to
                validate against: a number, col("other") for the same aggregate of another column,
                ref("name") for the same aggregate of a reference-data column, baseline() for the
                aggregate in earlier runs (given with Validate(history=)), or anomaly() (for the
                `_eq` methods) to check that the aggregate is in the normal range of the earlier
                runs. If None and reference data is set on the Validate object, defaults to
                ref(column).
            tol (Tolerance, optional): Tolerance around the target. A value below 1 is relative
                (0.05 is 5% of the target), 1 or more is absolute, and a (lower, upper) tuple
                gives asymmetric bounds. Defaults to 0.
            thresholds (float | bool | tuple | dict | Thresholds | None, optional): Custom thresholds for
                the bounds. See examples for usage. Defaults to None.
            brief (str | bool, optional): Explanation of validation operation. Defaults to False.
            actions (Actions | None, optional): Actions to take after validation. Defaults to None.
            active (bool, optional): Whether to activate the validation. Defaults to True.
            dimension (str | None, optional): Data quality dimension for health scoring. If None,
                inferred automatically from the assertion type. Defaults to None.

        Returns:
            Validate: A `Validate` instance with the new validation method added.

        Examples:
        >>> import polars as pl
        >>>
        >>> data = pl.DataFrame({"a": [2, 4, 6, 8, 10]})
        >>> v = Validate(data).col_sd_eq("a", 3.1622776601683795)
        >>> v.assert_passing()
        """
        ...

    def col_sd_gt(
        self,
        columns: _PBUnresolvedColumn,
        value: float | Column | ReferenceColumn | Baseline | Anomaly | None = None,
        tol: Tolerance = 0,
        thresholds: float | bool | tuple | dict | Thresholds | None = None,
        brief: str | bool = False,
        actions: Actions | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate:
        """Assert the values in a column sd to a value gt some `value`.

        Args:
            columns (_PBUnresolvedColumn): Column or collection of columns to validate.
            value (float | Column | ReferenceColumn | Baseline | Anomaly | None): Target value to
                validate against: a number, col("other") for the same aggregate of another column,
                ref("name") for the same aggregate of a reference-data column, baseline() for the
                aggregate in earlier runs (given with Validate(history=)), or anomaly() (for the
                `_eq` methods) to check that the aggregate is in the normal range of the earlier
                runs. If None and reference data is set on the Validate object, defaults to
                ref(column).
            tol (Tolerance, optional): Tolerance around the target. A value below 1 is relative
                (0.05 is 5% of the target), 1 or more is absolute, and a (lower, upper) tuple
                gives asymmetric bounds. Defaults to 0.
            thresholds (float | bool | tuple | dict | Thresholds | None, optional): Custom thresholds for
                the bounds. See examples for usage. Defaults to None.
            brief (str | bool, optional): Explanation of validation operation. Defaults to False.
            actions (Actions | None, optional): Actions to take after validation. Defaults to None.
            active (bool, optional): Whether to activate the validation. Defaults to True.
            dimension (str | None, optional): Data quality dimension for health scoring. If None,
                inferred automatically from the assertion type. Defaults to None.

        Returns:
            Validate: A `Validate` instance with the new validation method added.

        Examples:
        >>> import polars as pl
        >>>
        >>> data = pl.DataFrame({"a": [1, 2, 3, 4, 5]})
        >>> v = Validate(data).col_sd_gt("a", 1)
        >>> v.assert_passing()
        """
        ...

    def col_sd_ge(
        self,
        columns: _PBUnresolvedColumn,
        value: float | Column | ReferenceColumn | Baseline | Anomaly | None = None,
        tol: Tolerance = 0,
        thresholds: float | bool | tuple | dict | Thresholds | None = None,
        brief: str | bool = False,
        actions: Actions | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate:
        """Assert the values in a column sd to a value ge some `value`.

        Args:
            columns (_PBUnresolvedColumn): Column or collection of columns to validate.
            value (float | Column | ReferenceColumn | Baseline | Anomaly | None): Target value to
                validate against: a number, col("other") for the same aggregate of another column,
                ref("name") for the same aggregate of a reference-data column, baseline() for the
                aggregate in earlier runs (given with Validate(history=)), or anomaly() (for the
                `_eq` methods) to check that the aggregate is in the normal range of the earlier
                runs. If None and reference data is set on the Validate object, defaults to
                ref(column).
            tol (Tolerance, optional): Tolerance around the target. A value below 1 is relative
                (0.05 is 5% of the target), 1 or more is absolute, and a (lower, upper) tuple
                gives asymmetric bounds. Defaults to 0.
            thresholds (float | bool | tuple | dict | Thresholds | None, optional): Custom thresholds for
                the bounds. See examples for usage. Defaults to None.
            brief (str | bool, optional): Explanation of validation operation. Defaults to False.
            actions (Actions | None, optional): Actions to take after validation. Defaults to None.
            active (bool, optional): Whether to activate the validation. Defaults to True.
            dimension (str | None, optional): Data quality dimension for health scoring. If None,
                inferred automatically from the assertion type. Defaults to None.

        Returns:
            Validate: A `Validate` instance with the new validation method added.

        Examples:
        >>> import polars as pl
        >>>
        >>> data = pl.DataFrame({"a": [2, 4, 4, 4, 6]})
        >>> v = Validate(data).col_sd_ge("a", 1.4142135623730951)
        >>> v.assert_passing()
        """
        ...

    def col_sd_lt(
        self,
        columns: _PBUnresolvedColumn,
        value: float | Column | ReferenceColumn | Baseline | Anomaly | None = None,
        tol: Tolerance = 0,
        thresholds: float | bool | tuple | dict | Thresholds | None = None,
        brief: str | bool = False,
        actions: Actions | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate:
        """Assert the values in a column sd to a value lt some `value`.

        Args:
            columns (_PBUnresolvedColumn): Column or collection of columns to validate.
            value (float | Column | ReferenceColumn | Baseline | Anomaly | None): Target value to
                validate against: a number, col("other") for the same aggregate of another column,
                ref("name") for the same aggregate of a reference-data column, baseline() for the
                aggregate in earlier runs (given with Validate(history=)), or anomaly() (for the
                `_eq` methods) to check that the aggregate is in the normal range of the earlier
                runs. If None and reference data is set on the Validate object, defaults to
                ref(column).
            tol (Tolerance, optional): Tolerance around the target. A value below 1 is relative
                (0.05 is 5% of the target), 1 or more is absolute, and a (lower, upper) tuple
                gives asymmetric bounds. Defaults to 0.
            thresholds (float | bool | tuple | dict | Thresholds | None, optional): Custom thresholds for
                the bounds. See examples for usage. Defaults to None.
            brief (str | bool, optional): Explanation of validation operation. Defaults to False.
            actions (Actions | None, optional): Actions to take after validation. Defaults to None.
            active (bool, optional): Whether to activate the validation. Defaults to True.
            dimension (str | None, optional): Data quality dimension for health scoring. If None,
                inferred automatically from the assertion type. Defaults to None.

        Returns:
            Validate: A `Validate` instance with the new validation method added.

        Examples:
        >>> import polars as pl
        >>>
        >>> data = pl.DataFrame({"a": [1, 2, 3, 4, 5]})
        >>> v = Validate(data).col_sd_lt("a", 2)
        >>> v.assert_passing()
        """
        ...

    def col_sd_le(
        self,
        columns: _PBUnresolvedColumn,
        value: float | Column | ReferenceColumn | Baseline | Anomaly | None = None,
        tol: Tolerance = 0,
        thresholds: float | bool | tuple | dict | Thresholds | None = None,
        brief: str | bool = False,
        actions: Actions | None = None,
        active: bool | Callable = True,
        dimension: str | None = None,
    ) -> Validate:
        """Assert the values in a column sd to a value le some `value`.

        Args:
            columns (_PBUnresolvedColumn): Column or collection of columns to validate.
            value (float | Column | ReferenceColumn | Baseline | Anomaly | None): Target value to
                validate against: a number, col("other") for the same aggregate of another column,
                ref("name") for the same aggregate of a reference-data column, baseline() for the
                aggregate in earlier runs (given with Validate(history=)), or anomaly() (for the
                `_eq` methods) to check that the aggregate is in the normal range of the earlier
                runs. If None and reference data is set on the Validate object, defaults to
                ref(column).
            tol (Tolerance, optional): Tolerance around the target. A value below 1 is relative
                (0.05 is 5% of the target), 1 or more is absolute, and a (lower, upper) tuple
                gives asymmetric bounds. Defaults to 0.
            thresholds (float | bool | tuple | dict | Thresholds | None, optional): Custom thresholds for
                the bounds. See examples for usage. Defaults to None.
            brief (str | bool, optional): Explanation of validation operation. Defaults to False.
            actions (Actions | None, optional): Actions to take after validation. Defaults to None.
            active (bool, optional): Whether to activate the validation. Defaults to True.
            dimension (str | None, optional): Data quality dimension for health scoring. If None,
                inferred automatically from the assertion type. Defaults to None.

        Returns:
            Validate: A `Validate` instance with the new validation method added.

        Examples:
        >>> import polars as pl
        >>>
        >>> data = pl.DataFrame({"a": [2, 4, 4, 4, 6]})
        >>> v = Validate(data).col_sd_le("a", 1.4142135623730951)
        >>> v.assert_passing()
        """
        ...

    # === GENERATED END ===

class _BaselineText:
    text: Incomplete
    is_range: Incomplete
    def __init__(self, text: str, is_range: bool = False) -> None: ...
    def __repr__(self) -> str: ...
    __str__ = __repr__

class _GeoNoteText:
    lang: Incomplete
    locale: Incomplete
    def __init__(self, lang: str, locale: str = "en") -> None: ...
    def __call__(self, key: str, **fields: Any) -> str: ...
    def count(self, n: int) -> str: ...
    def counts(self, items: list[tuple[str, int]]) -> str: ...
    def join(self, sentences: list[str]) -> str: ...
    def outcome(self, na_pass: bool | None) -> str: ...
    def missing_sentences(
        self, info: dict[str, Any], n_empty: int, n_undecodable: int, na_pass: bool | None
    ) -> list[str]: ...
