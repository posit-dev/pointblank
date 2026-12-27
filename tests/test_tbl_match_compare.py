"""
Tests for `Validate.tbl_match()` as backed by the table-comparison engine (`pointblank.compare`):
row-level test units, comparison settings, step reports, extracts, sundering, and serialization.
"""

from __future__ import annotations

import json
import warnings
from decimal import Decimal

import ibis
import narwhals as nw
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import pointblank as pb


SOURCE = pl.DataFrame({"id": [1, 2, 3, 4], "x": [1.0, 2.0, 3.0, 4.0], "s": ["a", "b", "c", "d"]})
# Target: id 2 changed, id 3 missing, id 5 extra
TARGET = pl.DataFrame({"id": [1, 2, 4, 5], "x": [1.0, 2.5, 4.0, 5.0], "s": ["a", "b", "d", "e"]})


def _step(validation: pb.Validate, i: int = 1):
    return validation.validation_info[i - 1]


# ----------------------------------------------------------------------------------------------
# Verdicts of the previous (single test unit) implementation
# ----------------------------------------------------------------------------------------------

_BASE = {"a": [1, 2, 3, 4], "b": ["w", "x", "y", "z"], "c": [4.0, 5.0, 6.0, 7.0]}

PARITY_CASES = {
    "identical": (_BASE, _BASE, True),
    "value_differs": (_BASE, {**_BASE, "c": [4.0, 5.5, 6.0, 7.0]}, False),
    "fewer_rows": (_BASE, {k: v[:2] for k, v in _BASE.items()}, False),
    "more_rows": ({k: v[:2] for k, v in _BASE.items()}, _BASE, False),
    "renamed_column": (_BASE, {"a": _BASE["a"], "b": _BASE["b"], "d": _BASE["c"]}, False),
    "column_order": (_BASE, {"a": _BASE["a"], "c": _BASE["c"], "b": _BASE["b"]}, False),
    "column_case": (_BASE, {"A": _BASE["a"], "b": _BASE["b"], "c": _BASE["c"]}, False),
    "extra_column": (_BASE, {**_BASE, "d": [0, 0, 0, 0]}, False),
    "int_vs_float": (_BASE, {**_BASE, "a": [1.0, 2.0, 3.0, 4.0]}, False),
    "nan_vs_null": ({"a": [1, 2], "c": [float("nan"), 1.0]}, {"a": [1, 2], "c": [None, 1.0]}, True),
    "nulls_equal": ({"a": [1, None], "b": [None, "x"]}, {"a": [1, None], "b": [None, "x"]}, True),
    "null_vs_value": ({"a": [1, None]}, {"a": [1, 2]}, False),
    "row_order": (_BASE, {k: list(reversed(v)) for k, v in _BASE.items()}, False),
}


@pytest.mark.parametrize("backend", ["polars", "pandas"])
@pytest.mark.parametrize("case", list(PARITY_CASES))
def test_default_verdict_matches_previous_implementation(case, backend):
    # `expected` is what the previous implementation (removed) gave for each case
    data_dict, compare_dict, expected = PARITY_CASES[case]
    data, comparison = pl.DataFrame(data_dict), pl.DataFrame(compare_dict)
    if backend == "pandas":
        data, comparison = data.to_pandas(), comparison.to_pandas()

    validation = pb.Validate(data=data).tbl_match(tbl_compare=comparison).interrogate()

    assert validation.all_passed() is expected


def test_empty_tables_have_a_single_test_unit():
    schema = {"a": pl.Int64, "b": pl.String}
    empty = pl.DataFrame({"a": [], "b": []}, schema=schema)

    v = pb.Validate(empty).tbl_match(empty.clone()).interrogate()
    assert (_step(v).n, _step(v).n_passed, _step(v).all_passed) == (1, 1, True)

    other = pl.DataFrame({"a": [], "c": []}, schema={"a": pl.Int64, "c": pl.String})
    v = pb.Validate(empty).tbl_match(other).interrogate()
    assert (_step(v).n, _step(v).n_failed, _step(v).all_passed) == (1, 1, False)

    # Two empty tables with no columns in common don't match, even under `schema="common"`
    unrelated = pl.DataFrame({"z": []}, schema={"z": pl.Float64})
    v = pb.Validate(empty).tbl_match(unrelated, schema="common").interrogate()
    assert (_step(v).n, _step(v).n_failed, _step(v).all_passed) == (1, 1, False)


@pytest.mark.parametrize("keys", [None, "*"])
def test_tables_without_common_columns_fail_under_common_schema(keys):
    data = pl.DataFrame({"sku": ["A", "B", "C"], "price": [1.0, 2.0, 3.0]})
    other = pl.DataFrame({"id": [1, 2, 3], "name": ["a", "b", "c"]})

    v = pb.Validate(data).tbl_match(other, keys=keys, schema="common").interrogate()

    assert (_step(v).n, _step(v).n_passed, _step(v).n_failed) == (3, 0, 3)
    assert v.all_passed() is False


def test_sundering_without_common_columns():
    data = pl.DataFrame({"sku": ["A", "B", "C"], "price": [1.0, 2.0, 3.0]})
    other = pl.DataFrame({"id": [1, 2, 3], "name": ["a", "b", "c"]})

    v = pb.Validate(data).tbl_match(other, schema="common").interrogate()

    assert len(v.get_sundered_data(type="pass")) == 0
    assert len(v.get_sundered_data(type="fail")) == 3


# ----------------------------------------------------------------------------------------------
# Row-level test units and comparison settings
# ----------------------------------------------------------------------------------------------


def test_keyed_test_units_and_fractional_thresholds():
    v = (
        pb.Validate(TARGET, thresholds=pb.Thresholds(warning=0.5, error=0.8))
        .tbl_match(SOURCE, keys="id")
        .interrogate()
    )
    step = _step(v)

    # ids 1..5: 1 and 4 match; 2 changed, 3 missing, 5 extra
    assert (step.n, step.n_passed, step.n_failed) == (5, 2, 3)
    assert step.f_failed == pytest.approx(0.6)
    assert step.warning is True
    assert step.error is False
    assert v.validation_info[0].val_info["comparison"].status_counts["changed"] == 1


def test_settings_are_passed_to_the_comparison():
    v = (
        pb.Validate(TARGET)
        .tbl_match(SOURCE, keys="id", tolerance={"x": 1}, columns=["x"])
        .interrogate()
    )
    # With the tolerance, id 2 (2.0 -> 2.5) matches; only missing + extra remain
    assert (_step(v).n_passed, _step(v).n_failed) == (3, 2)


@pytest.mark.parametrize("backend", ["pyarrow", "pandas_pyarrow"])
@pytest.mark.parametrize(
    "dtype", [pa.decimal128(10, 2), pa.decimal128(12, 2), pa.float64(), pa.int64()], ids=str
)
@pytest.mark.parametrize("tolerance", [0.5, {"rtol": 0.25}])
def test_tolerance_with_arrow_decimals(backend, dtype, tolerance):
    def make(values, dtype):
        values = pa.array([Decimal(v) for v in values], pa.decimal128(10, 2)).cast(dtype)
        tbl = pa.table({"id": [1, 2, 3], "x": values})
        return tbl.to_pandas(types_mapper=pd.ArrowDtype) if backend == "pandas_pyarrow" else tbl

    v = (
        pb.Validate(make(["1.25", "2.50", "8.00"], pa.decimal128(10, 2)))
        .tbl_match(make(["1", "2", "20"], dtype), keys="id", tolerance=tolerance, schema="common")
        .col_vals_not_null("x")
        .interrogate()
    )
    # Only id 3 (20 -> 8.00) is outside the tolerance, and the next step still runs
    assert _step(v, 1).eval_error is None
    assert (_step(v, 1).n_passed, _step(v, 1).n_failed) == (2, 1)
    assert _step(v, 2).n_passed == 3


@pytest.mark.parametrize("dtype", ["Float64", "Float32"])
@pytest.mark.parametrize("tolerance", [0.5, {"rtol": 0.25}])
def test_tolerance_with_arrow_decimals_and_nullable_pandas_floats(dtype, tolerance):
    decimals = pd.array(
        [Decimal("1.25"), Decimal("2.50"), Decimal("8.00")],
        dtype=pd.ArrowDtype(pa.decimal128(10, 2)),
    )
    a = pd.DataFrame({"id": [1, 2, 3], "x": decimals})
    b = pd.DataFrame({"id": [1, 2, 3], "x": pd.array([1, 2, 20], dtype=dtype)})
    for data, comparison in ((a, b), (b, a)):
        v = (
            pb.Validate(data)
            .tbl_match(comparison, keys="id", tolerance=tolerance, schema="common")
            .interrogate()
        )
        assert _step(v).eval_error is None
        assert (_step(v).n_passed, _step(v).n_failed) == (2, 1)


def test_column_map_and_common_schema():
    renamed = TARGET.rename({"s": "label"}).with_columns(extra=pl.lit(0))
    v = (
        pb.Validate(renamed)
        .tbl_match(SOURCE, keys="id", column_map={"s": "label"})
        .tbl_match(SOURCE, keys="id", column_map={"s": "label"}, schema="common")
        .interrogate()
    )
    # The extra column fails the strict schema check (all units fail) but not the "common" one
    assert _step(v, 1).n_passed == 0
    assert _step(v, 2).n_passed == 2


def test_multiset_mode():
    data = pl.DataFrame({"a": [2, 1, 1], "b": ["y", "x", "x"]})
    comparison = pl.DataFrame({"a": [1, 2, 1], "b": ["x", "y", "x"]})
    v = pb.Validate(data).tbl_match(comparison, keys="*").interrogate()
    assert v.all_passed()
    assert _step(v).n == 3

    v = pb.Validate(data).tbl_match(comparison.head(2), keys="*").interrogate()
    assert (_step(v).n_passed, _step(v).n_failed) == (2, 1)


def test_tolerance_not_allowed_in_multiset_mode():
    v = pb.Validate(TARGET).tbl_match(SOURCE, keys="*", tolerance=0.1).interrogate()
    assert _step(v).eval_error


def test_invalid_comparison_is_an_eval_error_with_note():
    v = pb.Validate(TARGET).tbl_match(SOURCE, keys="nope").interrogate()
    step = _step(v)
    assert step.eval_error
    assert "nope" in v.get_notes(i=1, format="text")[0]
    # The step report can't be produced, so it explains why instead
    assert v.get_step_report(i=1) == (
        "Step 1 couldn't be evaluated. Key column 'nope' isn't in the source table."
    )


@pytest.mark.parametrize(
    "global_thresholds, step_thresholds",
    [(None, None), (1, None), (None, 0.1), (pb.Thresholds(0.1, 0.2, 0.3), None)],
)
def test_invalid_comparison_with_thresholds_is_an_eval_error(global_thresholds, step_thresholds):
    # With thresholds set, an evaluation error used to make `interrogate()` raise as the thresholds
    # were checked against the step's missing counts (and the report couldn't be made either way)
    v = (
        pb.Validate(TARGET, thresholds=global_thresholds)
        .tbl_match(SOURCE, keys="nope", thresholds=step_thresholds)
        .col_vals_gt(columns="id", value=0)
        .interrogate()
    )
    step = _step(v)
    assert (step.eval_error, step.active) == (True, False)
    assert (step.warning, step.error, step.critical) == (None, None, None)
    assert _step(v, 2).all_passed
    assert not v.all_passed()
    assert "nope" in v.get_tabular_report().as_raw_html()


def test_invalid_setting_values_raise_early():
    with pytest.raises(ValueError, match="schema="):
        pb.Validate(TARGET).tbl_match(SOURCE, schema="loose")
    with pytest.raises(ValueError, match="dup_keys="):
        pb.Validate(TARGET).tbl_match(SOURCE, dup_keys="drop")


def test_callable_and_path_comparison_tables(tmp_path):
    path = tmp_path / "source.csv"
    SOURCE.write_csv(path)

    v = (
        pb.Validate(TARGET)
        .tbl_match(lambda: SOURCE, keys="id")
        .tbl_match(str(path), keys="id")
        .interrogate()
    )
    assert _step(v, 1).n_passed == _step(v, 2).n_passed == 2


def test_database_tables():
    con = ibis.duckdb.connect()
    src = con.create_table("src", SOURCE)
    tgt = con.create_table("tgt", TARGET)
    v = pb.Validate(tgt).tbl_match(src, keys="id").interrogate()
    assert (_step(v).n, _step(v).n_passed) == (5, 2)
    # Extracts are collected from the database comparison too
    assert len(v.get_data_extracts(i=1, frame=True)) == 3


# ----------------------------------------------------------------------------------------------
# Extracts and sundering
# ----------------------------------------------------------------------------------------------


def test_data_extract_contains_failing_rows_of_both_tables():
    v = pb.Validate(TARGET).tbl_match(SOURCE, keys="id").interrogate()
    extract = v.get_data_extracts(i=1, frame=True)

    assert extract.columns == ["id", "_status_", "x_source", "x_target", "s_source", "s_target"]
    rows = {r["id"]: r for r in extract.iter_rows(named=True)}
    assert rows[2]["_status_"] == "changed"
    assert (rows[2]["x_source"], rows[2]["x_target"]) == (2.0, 2.5)
    assert rows[3]["_status_"] == "missing"
    assert rows[5]["_status_"] == "extra"


def test_extract_limit_and_no_extracts():
    s = pl.DataFrame({"id": list(range(50)), "v": [0] * 50})
    t = pl.DataFrame({"id": list(range(50)), "v": [1] * 50})
    v = pb.Validate(t).tbl_match(s, keys="id").interrogate(extract_limit=7)
    assert len(v.get_data_extracts(i=1, frame=True)) == 7

    v = pb.Validate(t).tbl_match(s, keys="id").interrogate(collect_extracts=False)
    assert v.get_data_extracts(i=1, frame=True) is None


def test_extract_includes_null_and_duplicate_keys():
    s = pl.DataFrame({"id": [1, 2, 2, None], "v": [1, 2, 3, 4]})
    t = pl.DataFrame({"id": [1, 2, None], "v": [1, 2, 5]})
    v = pb.Validate(t).tbl_match(s, keys="id").interrogate()
    statuses = sorted(v.get_data_extracts(i=1, frame=True)["_status_"].to_list())
    assert statuses == ["dup_key", "extra", "missing"]


@pytest.mark.parametrize("to_pandas", [False, True])
def test_sundering_with_tbl_match(to_pandas):
    data = TARGET.to_pandas() if to_pandas else TARGET
    comparison = SOURCE.to_pandas() if to_pandas else SOURCE
    v = (
        pb.Validate(data)
        .tbl_match(comparison, keys="id")
        .col_vals_lt(columns="x", value=3.0)
        .interrogate()
    )
    passed = pl.DataFrame(v.get_sundered_data(type="pass"))
    failed = pl.DataFrame(v.get_sundered_data(type="fail"))

    # id 1 matches and x < 3; id 4 matches but fails x < 3; ids 2 (changed) and 5 (extra)
    # fail tbl_match; id 3 (missing) isn't a target row
    assert passed["id"].to_list() == [1]
    assert failed["id"].to_list() == [2, 4, 5]


def test_sundering_positional_with_order_by():
    data = pl.DataFrame({"k": [3, 1, 2], "v": ["c", "a", "X"]})
    comparison = pl.DataFrame({"k": [1, 2, 3], "v": ["a", "b", "c"]})
    v = pb.Validate(data).tbl_match(comparison, order_by="k").interrogate()

    assert (_step(v).n_passed, _step(v).n_failed) == (2, 1)
    # Original row order is kept; only the row aligned with k=2 differs
    assert v.get_sundered_data(type="pass")["k"].to_list() == [3, 1]
    assert v.get_sundered_data(type="fail")["k"].to_list() == [2]


def test_sundering_skips_steps_without_row_aligned_results():
    # Mixed backends: the comparison runs in Polars, so the step can't be aligned with the
    # pandas data and is left out of sundering (all rows pass the remaining steps)
    v = pb.Validate(TARGET.to_pandas()).tbl_match(SOURCE.lazy(), keys="id").interrogate()
    assert _step(v).tbl_checked is None
    assert len(v.get_sundered_data(type="pass")) == 4


# ----------------------------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------------------------


def test_step_report():
    v = pb.Validate(TARGET, tbl_name="orders").tbl_match(SOURCE, keys="id").interrogate()
    html = v.get_step_report(i=1).as_raw_html()

    for text in [
        "Report for Validation Step 1",
        "tbl_match(keys=&#x27;id&#x27;)",
        "orders",
        "Changed rows (1 row)",
        "Missing from target (1 row)",
        "Extra in target (1 row)",
        "(+0.5)",
    ]:
        assert text in html, text

    # Without the step header, the comparison report keeps its own title
    html = v.get_step_report(i=1, header=None).as_raw_html()
    assert "Table Comparison" in html
    assert "Report for Validation Step" not in html

    # A custom header template
    html = v.get_step_report(i=1, header="Custom: {title}").as_raw_html()
    assert "Custom:" in html


def test_step_report_names_the_comparison_table_like_compare(tmp_path):
    v = (
        pb.Validate(TARGET)
        .tbl_match(SOURCE, keys="id")
        .tbl_reconcile(SOURCE, measures="id", agg="count")
        .interrogate()
    )
    for i in (1, 2):
        comparison = _step(v, i).val_info["comparison"]
        assert (comparison.source_name, comparison.target_name) == ("source", "target")

    # A file path names the source, as in `compare()`
    path = tmp_path / "expected.csv"
    SOURCE.write_csv(path)
    v = pb.Validate(TARGET, tbl_name="orders").tbl_match(str(path), keys="id").interrogate()
    comparison = _step(v).val_info["comparison"]
    assert (comparison.source_name, comparison.target_name) == (str(path), "orders")


def test_step_report_dup_keys_compare():
    s = pl.DataFrame({"id": [1, 1], "v": [1, 2]})
    t = pl.DataFrame({"id": [1], "v": [1]})
    v = pb.Validate(t).tbl_match(s, keys="id", dup_keys="compare").interrogate()
    assert "pairs differ in" in v.get_step_report(i=1).as_raw_html()


def test_validation_report_values_badge():
    v = (
        pb.Validate(TARGET)
        .tbl_match(SOURCE)
        .tbl_match(SOURCE, keys="id", tolerance=0.1, schema="common")
        .tbl_match(SOURCE, keys="*")
        .interrogate()
    )
    html = v.get_tabular_report().as_raw_html()
    assert html.count("EXTERNAL TABLE") == 3
    # (the badge wraps after a `·` in a narrow cell, not within a setting)
    assert "key:&nbsp;id&nbsp;&middot; tol&nbsp;&middot; common&nbsp;schema" in html
    assert "multiset" in html

    # A comparison of whole tables has no column of its own
    assert ">None<" not in html


def test_json_report_includes_comparison_results():
    v = pb.Validate(TARGET).tbl_match(SOURCE, keys="id").interrogate()
    values = json.loads(v.get_json_report())[0]["values"]

    assert values["tbl_compare"] == "<polars table>"
    assert values["keys"] == "id"
    assert values["comparison"]["status_counts"] == {
        "match": 2,
        "changed": 1,
        "missing": 1,
        "extra": 1,
        "dup_key": 0,
    }
    assert set(values["comparison"]["samples"]) == {"changed", "missing", "extra"}

    # Row values stay out of the JSON when extracts aren't collected (e.g., for PII)
    v = pb.Validate(TARGET).tbl_match(SOURCE, keys="id").interrogate(collect_extracts=False)
    values = json.loads(v.get_json_report())[0]["values"]
    assert "samples" not in values["comparison"]
    assert values["comparison"]["n_failed"] == 3


# ----------------------------------------------------------------------------------------------
# Serialization: to_code(), to_yaml(), YAML interrogation, and Steps
# ----------------------------------------------------------------------------------------------


def test_to_code_and_to_yaml(tmp_path):
    path = str(tmp_path / "source.csv")
    SOURCE.write_csv(path)
    v = pb.Validate(TARGET).tbl_match(path, keys="id", tolerance={"x": {"atol": 0.1}})

    code = v.to_code()
    assert f'.tbl_match(tbl_compare="{path}", keys="id", tolerance=' in code

    yaml_str = v.to_yaml()
    assert "tbl_compare: " + path in yaml_str
    assert "atol: 0.1" in yaml_str

    # An in-memory comparison table becomes a placeholder (with a warning)
    with pytest.warns(UserWarning, match="placeholder"):
        code = pb.Validate(TARGET).tbl_match(SOURCE).to_code()
    assert "tbl_compare=your_comparison_table" in code


def test_yaml_round_trip(tmp_path):
    src_path, tgt_path = str(tmp_path / "source.csv"), str(tmp_path / "target.csv")
    SOURCE.write_csv(src_path)
    TARGET.write_csv(tgt_path)

    v = pb.Validate(TARGET).tbl_match(src_path, keys="id", normalize={"s": ["upper"]})
    yaml_str = v.to_yaml().replace("tbl: your_data", f"tbl: {tgt_path}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from_yaml = pb.yaml_interrogate(yaml_str)
    direct = v.interrogate()

    assert _step(from_yaml).values == _step(direct).values
    assert (_step(from_yaml).n, _step(from_yaml).n_passed) == (_step(direct).n, 2)


def test_steps_api():
    steps = pb.Steps().tbl_match(SOURCE, keys="id", schema="common")
    v = pb.Validate(TARGET).add_steps(steps).interrogate()
    assert _step(v).values["keys"] == "id"
    assert _step(v).values["schema"] == "common"
    assert (_step(v).n, _step(v).n_passed) == (5, 2)
    assert "schema" not in repr(pb.Steps().tbl_match(SOURCE))


def test_pandas_target_with_polars_comparison():
    v = pb.Validate(TARGET.to_pandas()).tbl_match(SOURCE, keys="id").interrogate()
    assert (_step(v).n, _step(v).n_passed) == (5, 2)
    extract = v.get_data_extracts(i=1, frame=True)
    assert isinstance(extract, (pl.DataFrame, pd.DataFrame))
    assert len(extract) == 3


# ----------------------------------------------------------------------------------------------
# Partitioned comparison (`partitions=`)
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["polars", "polars_lazy", "duckdb"])
def test_partitions_give_identical_results(backend):
    if backend == "duckdb":
        con = ibis.duckdb.connect()
        data, comparison = con.create_table("tgt", TARGET), con.create_table("src", SOURCE)
    elif backend == "polars_lazy":
        data, comparison = TARGET.lazy(), SOURCE.lazy()
    else:
        data, comparison = TARGET, SOURCE

    v = (
        pb.Validate(data)
        .tbl_match(comparison, keys="id")
        .tbl_match(comparison, keys="id", partitions=3)
        .interrogate()
    )
    single, parted = _step(v, 1), _step(v, 2)

    assert (parted.n, parted.n_passed, parted.n_failed) == (
        single.n,
        single.n_passed,
        single.n_failed,
    )
    assert parted.val_info["comparison"].partitions == 3
    assert len(v.get_data_extracts(i=2, frame=True)) == len(v.get_data_extracts(i=1, frame=True))
    assert "3&nbsp;partitions" in v.get_tabular_report().as_raw_html()
    assert "computed in 3 partitions" in v.get_step_report(i=2).as_raw_html()


def test_partitions_step_is_left_out_of_sundering():
    v = pb.Validate(TARGET).tbl_match(SOURCE, keys="id", partitions=2).interrogate()
    assert _step(v).tbl_checked is None
    assert len(v.get_sundered_data(type="pass")) == len(TARGET)


def test_partitions_serialization(tmp_path):
    src_path, tgt_path = str(tmp_path / "source.csv"), str(tmp_path / "target.csv")
    SOURCE.write_csv(src_path)
    TARGET.write_csv(tgt_path)

    v = pb.Validate(TARGET).tbl_match(src_path, keys="id", partitions=4)
    assert "partitions=4" in v.to_code()
    yaml_str = v.to_yaml()
    assert "partitions: 4" in yaml_str

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from_yaml = pb.yaml_interrogate(yaml_str.replace("tbl: your_data", f"tbl: {tgt_path}"))
    assert _step(from_yaml).val_info["comparison"].partitions == 4
    assert _step(from_yaml).n_passed == 2

    steps = pb.Steps().tbl_match(SOURCE, keys="id", partitions=2)
    assert _step(pb.Validate(TARGET).add_steps(steps).interrogate()).values["partitions"] == 2

    values = json.loads(
        pb.Validate(TARGET)
        .tbl_match(SOURCE, keys="id", partitions=2)
        .interrogate()
        .get_json_report()
    )[0]["values"]
    assert values["partitions"] == 2
    assert values["comparison"]["partitions"] == 2


def test_partitions_argument_errors():
    with pytest.raises(ValueError, match="positive integer"):
        pb.Validate(TARGET).tbl_match(SOURCE, keys="id", partitions=0)
    with pytest.raises(ValueError, match="requires `keys=`"):
        pb.Validate(TARGET).tbl_match(SOURCE, partitions=2)
    with pytest.raises(ValueError, match="requires `keys=`"):
        pb.Validate(TARGET).tbl_match(SOURCE, keys="*", partitions=2)

    # Unsupported backends are an evaluation error at interrogation (with a note)
    v = pb.Validate(TARGET.to_pandas()).tbl_match(SOURCE.to_pandas(), keys="id", partitions=2)
    v = v.interrogate()
    assert _step(v).eval_error
    assert "supported for Polars, DuckDB, and Ibis" in v.get_notes(i=1, format="text")[0]


@pytest.mark.parametrize(
    "n_diff, threshold, expected",
    [
        (1, 1, True),  # an absolute threshold of 1 reacts to any difference (as before)
        (1, 0.1, False),  # fractional thresholds now refer to the share of failing rows
        (9, 0.1, False),
        (10, 0.1, True),  # "at least 10% of rows"
    ],
)
def test_threshold_semantics_documented_in_migration_note(n_diff, threshold, expected):
    source = pl.DataFrame({"id": range(100), "v": 0})
    target = source.with_columns(v=pl.when(pl.col("id") < n_diff).then(1).otherwise(0))
    v = (
        pb.Validate(target, thresholds=pb.Thresholds(warning=threshold))
        .tbl_match(source, keys="id")
        .interrogate()
    )
    assert _step(v).warning is expected


def test_positional_tbl_match_on_unordered_tables_uses_returned_order():
    # Tables with no inherent row order (here, two tables in one DuckDB database) are compared
    # by position in the order their rows are returned, as `tbl_match()` always did
    con = ibis.duckdb.connect()
    a = con.create_table("a", pl.DataFrame({"x": [1, 2, 3], "y": ["p", "q", "r"]}))
    b = con.create_table("b", pl.DataFrame({"x": [1, 2, 3], "y": ["p", "Q", "r"]}))
    v = pb.Validate(a).tbl_match(b).tbl_match(con.create_table("c", a.to_polars())).interrogate()
    assert (_step(v, 1).n, _step(v, 1).n_failed, _step(v, 1).eval_error) == (3, 1, None)
    assert _step(v, 2).all_passed

    # The public `compare()` asks for keys (or `order_by=`) instead
    with pytest.raises(ValueError, match="no defined row order"):
        pb.compare(b, a)


@pytest.mark.parametrize("dtype_backend", ["numpy_nullable", "pyarrow"])
@pytest.mark.parametrize("values", [[1, 2, 3, 4], [True, False, True, False]])
def test_extract_of_null_and_duplicated_keys_on_nullable_pandas_dtypes(dtype_backend, values):
    def make(keys, values):
        df = pd.DataFrame({"id": keys, "value": values})
        return df.convert_dtypes(dtype_backend=dtype_backend)

    # `value` is only known on one side for the null keys, and on neither for the duplicated key
    validation = (
        pb.Validate(make(["a", "b", "b", None], values))
        .tbl_match(make(["a", None], values[:2]), keys="id")
        .interrogate()
    )

    step = validation.validation_info[0]
    assert (step.n, step.n_passed) == (5, 1)

    extract = nw.from_native(validation.get_data_extracts(i=1, frame=True))
    rows = {
        row["_status_"]: [
            None if pd.isna(row[c]) else row[c] for c in ("value_source", "value_target")
        ]
        for row in extract.rows(named=True)
    }
    assert rows == {
        "missing": [values[1], None],
        "extra": [None, values[3]],
        "dup_key": [None, None],
    }


def test_pandas_integers_of_different_widths_with_unmatched_rows():
    tbl = pd.DataFrame({"id": [1, 2], "n": pd.Series([10, 21], dtype="int32")})
    expected = pd.DataFrame({"id": [1, 2, 3], "n": [10, 20, 30]})
    validation = (
        pb.Validate(tbl)
        .tbl_match(expected, keys="id", schema="common")
        .tbl_reconcile(expected, keys="id", measures="n")
        .interrogate()
    )
    for step in validation.validation_info:
        assert not step.eval_error
        assert (step.n, step.n_passed) == (3, 1)
