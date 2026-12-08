import copy
import datetime
import decimal
import json
import math
import re
import warnings
from pathlib import Path

import polars as pl
import pytest

import pointblank as pb
from pointblank import Validate, load_dataset
from pointblank._results_file import (
    RESULTS_FORMAT,
    RESULTS_FORMAT_VERSION,
    StoredValue,
    _decode,
    _encode,
)
from tests.test_plan_serialization import _LOSSY_METHODS, _serialization_cases


@pytest.fixture
def small_table():
    return load_dataset(dataset="small_table")


@pytest.fixture
def ref_path(tmp_path, small_table):
    path = tmp_path / "ref.csv"
    small_table.head(10).write_csv(path)
    return path


def _round_trip(validation, tmp_path, name="run", **kwargs):
    pb.write_results(validation, name, path=tmp_path, **kwargs)
    return pb.read_results(tmp_path / f"{name}.json")


def _without_extracts(validation):
    # The results of a validation as a results file has them: no data extracts, and no samples of
    # the differing rows of a `tbl_match()` or `tbl_reconcile()` step
    validation = copy.deepcopy(validation)
    for step in validation.validation_info:
        step.extract = None
        if step.val_info is not None and "comparison" in step.val_info:
            step.val_info = {**step.val_info, "samples": False}
    return validation


def _no_addresses(text):
    return re.sub(r" at 0x[0-9a-fA-F]+", "", text)


def _plan(data, **kwargs):
    return (
        Validate(
            data=data,
            tbl_name="small_table",
            label="Nightly check",
            thresholds=(0.1, 0.25, 0.4),
            **kwargs,
        )
        .col_vals_gt(columns="d", value=1000)
        .col_vals_le(columns="c", value=pb.col("d"), na_pass=True)
        .col_vals_between(columns="c", left=1, right=5, inclusive=(True, False))
        .col_vals_in_set(columns="f", set=["low", "mid"])
        .col_vals_not_null(columns="c", segments="f")
        .col_vals_expr(expr=pl.col("a") > 2)
        .col_vals_gt(columns="a", value=0, pre=lambda df: df.filter(pl.col("a") > 1))
        .col_schema_match(schema=pb.Schema(columns=[("a", "Int64"), ("b",)]), complete=False)
        .rows_distinct(brief="Rows are distinct")
        .interrogate()
    )


# ─── Round trips ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("method", sorted(set(_serialization_cases(None)) - {"prompt"}))
def test_every_validation_method_round_trips(method, small_table, ref_path, tmp_path):
    # The `prompt()` step needs an LLM to be interrogated
    build = _serialization_cases(ref_path)[method]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        validation = build(
            Validate(data=small_table, tbl_name="small_table", thresholds=(0.1, 0.2, 0.3))
        ).interrogate()

    restored = _round_trip(validation, tmp_path)
    original = _without_extracts(validation)

    assert (
        restored.get_tabular_report().as_raw_html() == original.get_tabular_report().as_raw_html()
    )

    # Callables come back as their source code (not as their printed form, which `get_json_report()`
    # writes), so only the other fields of their steps can be compared
    expected = json.loads(_no_addresses(original.get_json_report()))
    actual = json.loads(restored.get_json_report())
    if method in _LOSSY_METHODS - {"col_vals_expr"}:
        for steps in (expected, actual):
            for step in steps:
                step.pop("values")
    assert actual == expected

    expected_df = original.get_dataframe_report()
    actual_df = restored.get_dataframe_report()
    assert actual_df.schema == expected_df.schema
    assert actual_df.drop("values").equals(expected_df.drop("values"))
    if method not in _LOSSY_METHODS:
        assert [_no_addresses(str(v)) for v in actual_df["values"]] == [
            _no_addresses(str(v)) for v in expected_df["values"]
        ]


@pytest.mark.parametrize("lang", ["en", "fr"])
def test_round_trip_keeps_reports_and_verdicts(lang, small_table, tmp_path):
    validation = _plan(
        small_table, lang=lang, owner="Data team", consumers=["Analysts"], version="2"
    )
    restored = _round_trip(validation, tmp_path)
    original = _without_extracts(validation)

    assert (
        restored.get_tabular_report().as_raw_html() == original.get_tabular_report().as_raw_html()
    )
    assert (
        restored.get_dataframe_report()
        .drop("values")
        .equals(original.get_dataframe_report().drop("values"))
    )

    # A `pre=` function is written with its source code (`get_json_report()` of the original has
    # the text of the `pre=` argument from the line that defines the step)
    expected = json.loads(original.get_json_report())
    actual = json.loads(restored.get_json_report())
    assert actual[8]["pre"] == "lambda df: df.filter(pl.col('a') > 1)"
    for step in (*expected, *actual):
        step.pop("pre")
    assert actual == expected

    assert restored.all_passed() == validation.all_passed()
    for method in (
        "n",
        "n_passed",
        "n_failed",
        "f_passed",
        "f_failed",
        "warning",
        "error",
        "critical",
    ):
        assert getattr(restored, method)() == getattr(validation, method)()
    for level in ("warning", "error", "critical"):
        assert restored.above_threshold(level=level) == validation.above_threshold(level=level)
    assert restored.get_health_score() == validation.get_health_score()
    assert restored.get_dimension_scores() == validation.get_dimension_scores()
    with pytest.raises(AssertionError):
        restored.assert_passing()

    for name in ("tbl_name", "label", "lang", "locale", "owner", "consumers", "version", "brief"):
        assert getattr(restored, name) == getattr(validation, name)
    assert restored.thresholds == validation.thresholds
    assert restored.time_start == validation.time_start
    assert restored.time_end == validation.time_end
    assert restored._report_tbl_type() == "polars"
    assert [s.sha1 for s in restored.validation_info] == [
        s.sha1 for s in validation.validation_info
    ]


def test_round_trip_keeps_the_table_type(tmp_path):
    import pandas as pd

    data = pd.DataFrame({"a": [1, 2, 3]})
    validation = Validate(data=data).col_vals_gt(columns="a", value=1).interrogate()

    restored = _round_trip(validation, tmp_path)

    assert restored._report_tbl_type() == "pandas"
    assert "Pandas" in restored.get_tabular_report().as_raw_html()


def test_values_are_restored_as_data(small_table, tmp_path):
    restored = _round_trip(_plan(small_table), tmp_path)
    steps = restored.validation_info

    # `col()` stays a column reference (not a string)
    assert isinstance(steps[1].values, pb.column.ColumnLiteral)
    assert str(steps[1].values) == "d"
    assert steps[2].values == (1, 5)
    assert steps[2].inclusive == (True, False)
    assert steps[3].values == ["low", "mid"]
    assert [s.segments for s in steps[4:7]] == [("f", "high"), ("f", "low"), ("f", "mid")]
    assert steps[0].thresholds == pb.Thresholds(warning=0.1, error=0.25, critical=0.4)

    schema = steps[-2].values["schema"]
    assert isinstance(schema, pb.Schema)
    assert schema.columns == [("a", "Int64"), ("b",)]
    assert steps[-2].values["complete"] is False
    assert steps[-1].brief == "Rows are distinct"


def test_callables_and_expressions_are_restored_as_text(small_table, tmp_path):
    restored = _round_trip(_plan(small_table), tmp_path)

    pre = restored.validation_info[8].pre
    assert isinstance(pre, StoredValue)
    assert pre.kind == "callable"
    assert str(pre) == "lambda df: df.filter(pl.col('a') > 1)"
    assert not callable(pre)
    assert json.loads(restored.get_json_report())[8]["pre"] == str(pre)

    expr = restored.validation_info[7].values
    assert isinstance(expr, StoredValue)
    assert expr.kind == "expr"
    assert expr.fields["columns"] == ["a"]
    assert str(expr) == str(pl.col("a") > 2)


def test_partial_keeps_its_arguments_as_fields(small_table, tmp_path):
    validation = (
        Validate(data=small_table).col_pct_null(columns="c", p=0.15, tol=0.05).interrogate()
    )

    bound_finder = _round_trip(validation, tmp_path).validation_info[0].values["bound_finder"]

    assert bound_finder.kind == "callable"
    assert bound_finder.keywords == {"tol": 0.05}
    assert str(bound_finder) == "functools.partial(<function _derive_bounds>, tol=0.05)"


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        3,
        2.5,
        "text",
        float("inf"),
        float("-inf"),
        decimal.Decimal("1.10"),
        datetime.datetime(2026, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc),
        datetime.datetime(2026, 1, 2, 3, 4, 5),
        datetime.date(2026, 1, 2),
        datetime.time(3, 4, 5),
        datetime.timedelta(days=2, seconds=5),
        Path("data/ref.csv"),
        (1, "a", (2, 3)),
        {1, 2, 3},
        {"a": [1, {"b": (2,)}]},
        {1: "a", 2: "b"},
        {"$type": "col", "name": "x"},
        pb.Thresholds(warning=1, error=0.5),
    ],
)
def test_encoding_round_trips(value):
    encoded = _encode(value)
    text = json.dumps(encoded, allow_nan=False)

    decoded = _decode(json.loads(text))

    assert decoded == value
    assert type(decoded) is type(value)


def test_encoding_of_nan_numpy_and_display_only_values():
    import numpy as np

    assert math.isnan(_decode(_encode(float("nan"))))
    assert _encode(np.int64(3)) == 3 and type(_encode(np.int64(3))) is int
    assert _encode(np.float64(0.5)) == 0.5
    assert _decode(_encode(np.datetime64("2024-01-02T03:04", "ns"))) == datetime.datetime(
        2024, 1, 2, 3, 4
    )
    assert _decode(_encode(np.timedelta64(90, "s").astype("m8[ns]"))) == datetime.timedelta(
        seconds=90
    )
    assert _decode(_encode(np.timedelta64(90, "s").astype("m8[ps]"))) == datetime.timedelta(
        seconds=90
    )
    assert _decode(_encode(np.datetime64("1970-01-02T03:04", "ps"))) == datetime.datetime(
        1970, 1, 2, 3, 4
    )

    restored = _decode(_encode(b"abc"))
    assert isinstance(restored, StoredValue) and str(restored) == "<3 bytes>"
    assert restored.size == 3

    table = _decode(_encode(pl.DataFrame({"a": [1]})))
    assert table.kind == "table" and str(table) == "<polars table>"

    missing = pb.MissingSpec(reasons={-99: "refused"})
    restored = _decode(_encode(missing))
    assert restored.kind == "object"
    assert restored.fields["reasons"] == {-99: "refused"}

    # A kind of value from a later version of the format is kept as it was written
    record = {"$type": "a_later_kind", "text": "something", "fields": {"x": 1}}
    restored = _decode(record)
    assert isinstance(restored, StoredValue) and str(restored) == "something"
    assert _encode(restored) == record
    assert restored == _decode(dict(record)) and hash(restored) == hash(_decode(dict(record)))


def test_missing_times_are_kept_as_none(tmp_path):
    import pandas as pd

    assert _encode(pd.NaT) is None
    assert _encode(pd.Timedelta("nat")) is None
    assert _encode([pd.NaT, datetime.date(2024, 1, 2)]) == [
        None,
        {"$type": "date", "value": "2024-01-02"},
    ]

    # A missing datetime written as "NaT" (by development versions) is read as `None`
    assert _decode({"$type": "datetime", "value": "NaT"}) is None

    validation = (
        Validate(data=pl.DataFrame({"a": [1]})).col_vals_gt(columns="a", value=pd.NaT).interrogate()
    )
    restored = _round_trip(validation, tmp_path, metadata={"cutoff": pd.NaT})
    assert restored.validation_info[0].values is None
    assert restored._results_file["metadata"] == {"cutoff": None}


def test_stored_values_can_be_copied_and_pickled():
    import pickle

    stored = _decode({"$type": "callable", "text": "lambda x: x", "fields": {"keywords": {"a": 1}}})

    assert copy.deepcopy(stored) == stored
    assert pickle.loads(pickle.dumps(stored)) == stored
    assert repr(stored) == "lambda x: x"


# ─── The file ───────────────────────────────────────────────────────────────────


def test_results_file_contents(small_table, tmp_path):
    validation = _plan(small_table)
    pb.write_results(validation, "nightly", path=tmp_path, metadata={"job": "nightly", "n": 3})

    record = json.loads((tmp_path / "nightly.json").read_text())

    assert record["format"] == RESULTS_FORMAT == "pointblank-results"
    assert record["format_version"] == RESULTS_FORMAT_VERSION == 1
    assert re.fullmatch(r"[0-9a-f]{32}", record["run_id"])
    assert record["pointblank_version"] == pb.__version__
    assert record["tbl_name"] == "small_table"
    assert record["tbl_type"] == "polars"
    assert record["label"] == "Nightly check"
    assert record["time_end"] == validation.time_end.isoformat()
    assert record["thresholds"] == {"warning": 0.1, "error": 0.25, "critical": 0.4}
    assert record["metadata"] == {"job": "nightly", "n": 3}
    assert len(record["steps"]) == len(validation.validation_info)

    step = record["steps"][1]
    assert step["step_key"] == validation.validation_info[1].sha1
    assert step["values"] == {"$type": "col", "name": "d"}
    assert record["steps"][2]["values"] == {"$type": "tuple", "items": [1, 5]}

    # No table or data extracts
    for step in record["steps"]:
        assert "extract" not in step and "tbl_checked" not in step and "val_info" not in step


def test_results_file_is_strict_json(tmp_path):
    validation = (
        Validate(data=pl.DataFrame({"a": [1.0, 2.0]}))
        .col_vals_lt(columns="a", value=float("inf"))
        .interrogate()
    )
    pb.write_results(validation, "run", path=tmp_path)

    def reject(constant):
        raise ValueError(constant)

    record = json.loads((tmp_path / "run.json").read_text(), parse_constant=reject)
    assert record["steps"][0]["values"] == {"$type": "float", "value": "inf"}
    assert pb.read_results(tmp_path / "run.json").validation_info[0].values == float("inf")


def test_tbl_match_comparison_is_kept_without_samples(small_table, ref_path, tmp_path):
    validation = Validate(data=small_table).tbl_match(tbl_compare=str(ref_path)).interrogate()

    pb.write_results(validation, "run", path=tmp_path)
    step = json.loads((tmp_path / "run.json").read_text())["steps"][0]

    comparison = validation.validation_info[0].val_info["comparison"].to_dict(samples=False)
    assert _decode(step["comparison"]) == comparison
    assert "samples" not in step["comparison"]
    assert step["values"] == {"tbl_compare": str(ref_path)}


def test_filename_and_path(small_table, tmp_path):
    validation = Validate(data=small_table).col_vals_gt(columns="d", value=0).interrogate()

    pb.write_results(validation, "a", path=tmp_path / "new" / "dir")
    pb.write_results(validation, str(tmp_path / "b.json"))

    assert (tmp_path / "new" / "dir" / "a.json").exists()
    assert (tmp_path / "b.json").exists()
    # A path without an extension gets `.json`
    assert pb.read_results(tmp_path / "b").all_passed()
    assert pb.read_results(str(tmp_path / "new" / "dir" / "a.json")).all_passed()


def test_metadata_and_run_id(small_table, tmp_path):
    validation = Validate(data=small_table).col_vals_gt(columns="d", value=0).interrogate()

    restored = _round_trip(validation, tmp_path, run_id="run-1", metadata={"job": "nightly"})
    assert restored._results_file["run_id"] == "run-1"
    assert restored._results_file["metadata"] == {"job": "nightly"}

    # Writing a validation read from a results file again keeps its run ID and metadata, unless
    # new ones are given
    pb.write_results(restored, "again", path=tmp_path)
    again = json.loads((tmp_path / "again.json").read_text())
    assert again["run_id"] == "run-1" and again["metadata"] == {"job": "nightly"}
    assert again == json.loads((tmp_path / "run.json").read_text())

    pb.write_results(restored, "new", path=tmp_path, run_id="run-2", metadata={"job": "manual"})
    new = json.loads((tmp_path / "new.json").read_text())
    assert new["run_id"] == "run-2" and new["metadata"] == {"job": "manual"}

    # Each new run gets its own ID
    pb.write_results(validation, "x", path=tmp_path)
    pb.write_results(validation, "y", path=tmp_path)
    ids = [json.loads((tmp_path / f"{n}.json").read_text())["run_id"] for n in "xy"]
    assert ids[0] != ids[1]


def test_files_are_written_in_one_step(small_table, tmp_path):
    import os

    from pointblank._results_file import _write_file

    validation = Validate(data=small_table).col_vals_gt(columns="d", value=0).interrogate()

    # An existing file is replaced, and no temporary file is left behind
    (tmp_path / "run.json").write_text("an older file")
    pb.write_results(validation, "run", path=tmp_path)
    assert pb.read_results(tmp_path / "run.json").all_passed()
    assert [path.name for path in tmp_path.iterdir()] == ["run.json"]

    # The file can be read by others, as any file the user writes
    umask = os.umask(0o022)
    try:
        pb.write_results(validation, "shared", path=tmp_path)
    finally:
        os.umask(umask)
    assert (tmp_path / "shared.json").stat().st_mode & 0o777 == 0o644

    # An exclusive write keeps an existing file
    assert not _write_file("new", tmp_path / "run.json", exclusive=True)
    assert pb.read_results(tmp_path / "run.json").all_passed()
    assert _write_file("new", tmp_path / "new.json", exclusive=True)
    assert (tmp_path / "new.json").read_text() == "new"
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "new.json",
        "run.json",
        "shared.json",
    ]


def test_exclusive_writes_dont_take_the_same_name(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from pointblank._results_file import _write_file

    def write(i):
        k = 1
        while not _write_file(str(i), tmp_path / f"run_{k}.json", exclusive=True):
            k += 1
        return k

    with ThreadPoolExecutor(max_workers=8) as pool:
        taken = list(pool.map(write, range(20)))

    assert sorted(taken) == list(range(1, 21))
    assert sorted(path.read_text() for path in tmp_path.iterdir()) == sorted(
        str(i) for i in range(20)
    )


def test_rewriting_a_read_validation_gives_the_same_file(small_table, tmp_path):
    validation = _plan(small_table)
    restored = _round_trip(validation, tmp_path)

    pb.write_results(restored, "again", path=tmp_path)

    assert (tmp_path / "again.json").read_text() == (tmp_path / "run.json").read_text()


def test_read_validation_can_be_saved_with_write_file(small_table, tmp_path):
    restored = _round_trip(_plan(small_table), tmp_path)

    pb.write_file(restored, "saved", path=tmp_path, quiet=True)
    reloaded = pb.read_file(tmp_path / "saved.pkl")

    assert (
        reloaded.get_tabular_report().as_raw_html() == restored.get_tabular_report().as_raw_html()
    )
    with pytest.raises(RuntimeError, match="results file"):
        reloaded.interrogate()


# ─── Errors ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "call",
    [
        lambda v: v.interrogate(),
        lambda v: v.get_data_extracts(),
        lambda v: v.get_sundered_data(),
        lambda v: v.get_row_flags(),
        lambda v: v.get_step_report(i=1),
        lambda v: v.to_code(),
        lambda v: v.to_yaml(),
        lambda v: v.add_steps(pb.Steps().col_vals_gt(columns="a", value=0)),
        lambda v: v.calibrate_prompt(i=1, labels=[True]),
    ],
)
def test_methods_that_need_the_data_raise(call, small_table, tmp_path):
    restored = _round_trip(_plan(small_table), tmp_path)

    with pytest.raises(RuntimeError, match="read from a results file"):
        call(restored)


def test_older_saved_validations_without_the_flag_still_work(small_table):
    validation = Validate(data=small_table).col_vals_gt(columns="d", value=0)
    del validation._results_only

    assert validation.interrogate().all_passed()


def test_write_results_errors(small_table, tmp_path):
    plan = Validate(data=small_table).col_vals_gt(columns="d", value=0)

    with pytest.raises(ValueError, match="interrogate"):
        pb.write_results(plan, "run", path=tmp_path)
    with pytest.raises(TypeError, match="Validate"):
        pb.write_results("not a validation", "run", path=tmp_path)

    validation = plan.interrogate()
    with pytest.raises(TypeError, match="metadata"):
        pb.write_results(validation, "run", path=tmp_path, metadata=["a"])
    with pytest.raises(TypeError, match="run_id"):
        pb.write_results(validation, "run", path=tmp_path, run_id=1)
    assert not (tmp_path / "run.json").exists()


def test_read_results_errors(small_table, tmp_path):
    with pytest.raises(FileNotFoundError):
        pb.read_results(tmp_path / "missing.json")

    (tmp_path / "bad.json").write_text("{not json")
    with pytest.raises(ValueError, match="isn't a JSON file"):
        pb.read_results(tmp_path / "bad.json")

    (tmp_path / "other.json").write_text(json.dumps({"a": 1}))
    with pytest.raises(ValueError, match="isn't a Pointblank results file"):
        pb.read_results(tmp_path / "other.json")

    validation = Validate(data=small_table).col_vals_gt(columns="d", value=0).interrogate()
    pb.write_results(validation, "newer", path=tmp_path)
    record = json.loads((tmp_path / "newer.json").read_text())
    record["format_version"] = RESULTS_FORMAT_VERSION + 1
    (tmp_path / "newer.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="version 2 of the results file format"):
        pb.read_results(tmp_path / "newer.json")

    # A results file with fields of the wrong kind
    record["format_version"] = RESULTS_FORMAT_VERSION
    for broken in ({**record, "steps": [1]}, {**record, "time_end": "yesterday"}):
        (tmp_path / "broken.json").write_text(json.dumps(broken))
        with pytest.raises(ValueError, match="can't be read as a results file"):
            pb.read_results(tmp_path / "broken.json")


# ─── MultiValidate ──────────────────────────────────────────────────────────────


def _runs(small_table):
    first = _plan(small_table)
    second = _plan(small_table.filter(pl.col("a") > 2))
    return first, second


def test_from_files_reads_results_files(small_table, tmp_path):
    first, second = _runs(small_table)
    pb.write_results(first, "first", path=tmp_path)
    pb.write_results(second, "second", path=tmp_path)

    expected = pb.MultiValidate(_without_extracts(first), _without_extracts(second))

    for files in (
        tmp_path,
        str(tmp_path / "*.json"),
        [tmp_path / "first.json", tmp_path / "second.json"],
    ):
        multi = pb.MultiValidate.from_files(files)
        assert len(multi) == 2
        for mode in ("long", "wide"):
            assert (
                multi.get_tabular_report(mode=mode).as_raw_html()
                == expected.get_tabular_report(mode=mode).as_raw_html()
            )
        # (the `values` of the `col_vals_expr()` step are its description)
        assert multi.get_dataframe().drop("values").equals(expected.get_dataframe().drop("values"))
        assert multi.get_dataframe(shape="wide").equals(expected.get_dataframe(shape="wide"))
        assert multi.all_passed() == expected.all_passed()
        assert multi.get_health_score() == expected.get_health_score()


def test_from_files_reads_results_files_and_pickles_together(small_table, tmp_path):
    # (`write_file()` can't save a `pre=` lambda)
    first = Validate(data=small_table).col_vals_gt(columns="d", value=1000).interrogate()
    second = Validate(data=small_table).col_vals_gt(columns="d", value=100).interrogate()
    pb.write_results(first, "first", path=tmp_path)
    pb.write_file(second, "second", path=tmp_path, quiet=True)

    multi = pb.MultiValidate.from_files(tmp_path)

    assert len(multi) == 2
    assert [getattr(run, "_results_only", False) for run in multi._runs] == [True, False]
    expected = pb.MultiValidate(_without_extracts(first), _without_extracts(second))
    assert (
        multi.get_tabular_report(mode="wide").as_raw_html()
        == expected.get_tabular_report(mode="wide").as_raw_html()
    )


def test_from_files_skips_files_that_arent_results_files(small_table, tmp_path):
    first, second = _runs(small_table)
    pb.write_results(first, "first", path=tmp_path)
    pb.write_results(second, "second", path=tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"a": 1}))
    # (a file that's still being written)
    text = (tmp_path / "first.json").read_text()
    (tmp_path / "partial.json").write_text(text[: len(text) // 2])

    for files in (tmp_path, str(tmp_path / "*.json")):
        with pytest.warns(UserWarning, match="Some files were skipped") as record:
            multi = pb.MultiValidate.from_files(files)
        assert len(multi) == 2
        message = str(record[0].message)
        assert f"{tmp_path / 'config.json'} (not a results file)" in message
        assert f"{tmp_path / 'partial.json'} (not a JSON file)" in message

    # A file given by name must be a results file
    for files in (tmp_path / "config.json", [tmp_path / "first.json", tmp_path / "config.json"]):
        with pytest.raises(ValueError, match="isn't a Pointblank results file"):
            pb.MultiValidate.from_files(files)

    # A file written in a later version of the format is never skipped
    record = json.loads(text)
    record["format_version"] = RESULTS_FORMAT_VERSION + 1
    (tmp_path / "newer.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="version 2 of the results file format"):
        pb.MultiValidate.from_files(tmp_path)


def test_from_files_reads_a_run_once(small_table, tmp_path):
    first, second = _runs(small_table)
    pb.write_results(first, "first", path=tmp_path)
    pb.write_results(second, "second", path=tmp_path)
    # A copy of a file, and a run that was read and written again
    (tmp_path / "first_copy.json").write_text((tmp_path / "first.json").read_text())
    pb.write_results(pb.read_results(tmp_path / "second.json"), "second_again", path=tmp_path)

    with pytest.warns(UserWarning, match="their runs were already read") as record:
        multi = pb.MultiValidate.from_files(tmp_path)

    assert len(multi) == 2
    assert [run._results_file["run_id"] for run in multi._runs] == [
        json.loads((tmp_path / f"{name}.json").read_text())["run_id"]
        for name in ("first", "second")
    ]
    message = str(record[0].message)
    assert f"{tmp_path / 'first_copy.json'} (the same run as {tmp_path / 'first.json'})" in message
    assert f"{tmp_path / 'second_again.json'} (the same run as {tmp_path / 'second.json'})" in (
        message
    )

    # Runs with their own run IDs are all kept
    pb.write_results(first, "first_rerun", path=tmp_path)
    with pytest.warns(UserWarning):
        assert len(pb.MultiValidate.from_files(tmp_path)) == 3


def test_from_files_keeps_the_step_keys_of_results_files(small_table, tmp_path):
    validation = _plan(small_table)
    pb.write_results(validation, "run", path=tmp_path)
    record = json.loads((tmp_path / "run.json").read_text())
    record["steps"][0]["step_key"] = "an-older-key"
    (tmp_path / "run.json").write_text(json.dumps(record))

    multi = pb.MultiValidate.from_files(tmp_path / "run.json")

    assert multi._runs[0].validation_info[0].sha1 == "an-older-key"


def test_measures_are_kept(small_table, tmp_path):
    validation = (
        Validate(data=small_table, tbl_name="small_table")
        .row_count_match(count=13)
        .col_sum_gt(columns="d", value=0)
        .col_pct_null(columns="c", p=0.1)
        .col_vals_gt(columns="d", value=0)
        .interrogate()
    )
    pb.write_results(validation, "run", path=tmp_path)

    steps = json.loads((tmp_path / "run.json").read_text())["steps"]
    original = validation.validation_info
    assert [step["measure"] for step in steps] == [step.measure for step in original]
    assert [step["measure_key"] for step in steps] == [step.measure_key for step in original]
    assert steps[0]["measure"] == 13 and steps[3]["measure"] is None
    assert steps[3]["measure_key"] is None

    restored = pb.read_results(tmp_path / "run.json").validation_info
    assert [(step.measure, step.measure_key) for step in restored] == [
        (step.measure, step.measure_key) for step in original
    ]


def test_files_without_measures_can_be_read(small_table, tmp_path):
    # A file written before measures were recorded has neither field, and its runs keep none
    # (the steps of a results file can't be computed again)
    validation = Validate(data=small_table).row_count_match(count=13).interrogate()
    pb.write_results(validation, "run", path=tmp_path)
    record = json.loads((tmp_path / "run.json").read_text())
    for step in record["steps"]:
        del step["measure"], step["measure_key"]
    (tmp_path / "run.json").write_text(json.dumps(record))

    step = pb.MultiValidate.from_files(tmp_path / "run.json")[0].validation_info[0]
    assert step.measure is None and step.measure_key is None
    assert step.sha1 == validation.validation_info[0].sha1


_HOSTILE = "<img src=x onerror=alert(1)>"


def _hostile_file(tmp_path, name, run_id):
    # A results file whose text has HTML that would run a script in a report
    validation = (
        Validate(data=pl.DataFrame({"a": [1, 0]}), tbl_name="t", label="L", thresholds=(1, 2, 3))
        .col_vals_gt(columns="a", value=0, brief="B")
        .col_vals_regex(columns="a", pattern="x")
        .interrogate()
    )
    pb.write_results(validation, name, path=tmp_path)
    path = tmp_path / f"{name}.json"
    record = json.loads(path.read_text())
    record["run_id"] = run_id
    for field in ("tbl_name", "label", "owner", "version"):
        record[field] = field + _HOSTILE
    record["consumers"] = ["consumer" + _HOSTILE]
    first, second = record["steps"]
    first["brief"] = "**Bold** brief [link](javascript:alert(1)) <b>kept</b>" + _HOSTILE
    first["column"] = "column" + _HOSTILE
    first["values"] = "values" + _HOSTILE
    first["notes"] = {
        "key" + _HOSTILE: {
            "markdown": "<strong>Note</strong> [link](javascript:alert(1)) <script>alert(1)</script>"
            + _HOSTILE,
            "text": "Note",
        }
    }
    second["values"] = {"pattern": "pattern" + _HOSTILE, "inverse": False}
    path.write_text(json.dumps(record))
    return path


def test_text_of_results_files_cant_run_scripts(tmp_path):
    _hostile_file(tmp_path, "r1", "run-1")
    _hostile_file(tmp_path, "r2", "run-2")
    multi = pb.MultiValidate.from_files(tmp_path)
    single = multi[0]

    reports = {
        "single": single.get_tabular_report().as_raw_html(),
        "scorecard": single.get_scorecard().as_raw_html(),
        "long": multi.get_tabular_report().as_raw_html(),
        "wide": multi.get_tabular_report(mode="wide").as_raw_html(),
        "summary": multi.get_tabular_report(mode="summary").as_raw_html(),
        "by table": multi.get_tabular_report(mode="summary", by="tbl_name").as_raw_html(),
    }
    for name, html in reports.items():
        assert "<img" not in html, name
        assert "<script" not in html, name
        assert "javascript:" not in html.replace("javascript:alert", ""), name
        assert 'href="javascript' not in html, name

    # The text is shown as text, and the Markdown and formatting of the briefs and notes are kept
    html = reports["single"]
    for field in ("tbl_name", "label", "owner", "version", "consumer", "column", "values"):
        assert field + "&lt;img src=x onerror=alert(1)&gt;" in html, field
    assert "pattern&lt;img src=x onerror=alert(1)&gt;" in html
    assert "<strong>Bold</strong> brief" in html and "<b>kept</b>" in html
    assert "<strong>Note</strong>" in html and "&lt;script&gt;" in html
    assert "(key&lt;img src=x onerror=alert(1)&gt;)" in html


def test_values_are_shown_as_text_in_reports():
    # Values that look like HTML tags were taken as HTML (and weren't shown)
    validation = (
        Validate(data=pl.DataFrame({"a": ["<NA>", "x"]}))
        .col_vals_in_set(columns="a", set=["<NA>", "x"])
        .col_vals_regex(columns="a", pattern="^<x>|x")
        .col_vals_eq(columns="a", value="a&b")
        .interrogate()
    )
    html = validation.get_tabular_report().as_raw_html()
    assert "&lt;NA&gt;" in html
    assert "^&lt;x&gt;|x" in html
    assert "a&amp;b" in html


def test_safe_html():
    from pointblank._utils_html import _safe_html

    # The HTML that formats text is kept as it was written
    kept = "<span style='color: red;'>a</span> <code>b</code> <strong>c</strong>&gt;"
    assert _safe_html(kept) == kept

    # Other tags are shown as text, and unsafe attributes are left out
    assert _safe_html("<script>alert(1)</script>") == "&lt;script&gt;alert(1)&lt;/script&gt;"
    assert _safe_html("<span onclick='x()'>a</span>") == "<span>a</span>"
    assert _safe_html('<a href="javascript:x()">a</a>') == "<a>a</a>"
    assert _safe_html('<a href="https://x.org">a</a>') == '<a href="https://x.org">a</a>'
    assert _safe_html("<span style='background: url(x)'>a</span>") == "<span>a</span>"
    assert _safe_html("a<!-- comment -->b") == "ab"

    # CSS can't load URLs (other than the fonts of Great Tables), and a `<style>` is always closed
    fonts = "@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono&display=swap');"
    assert _safe_html(f"<style>{fonts} p {{ color: red; }}</style>") == (
        f"<style>{fonts} p {{ color: red; }}</style>"
    )
    assert _safe_html("<style>p { background: url(x); }</style>") == "<style></style>"
    assert _safe_html("<style>p { color: red; }").endswith("</style>")

    # Markdown links (whose URLs aren't checked) aren't links anymore
    assert "](" not in _safe_html("[a](javascript:x())")
    assert "]:" not in _safe_html("[a]: javascript:x()")
