import datetime
import json
import warnings

import polars as pl
import pytest

import pointblank as pb
from pointblank._baseline import (
    Baseline,
    _baseline_arg,
    _baseline_stat,
    _history_runs,
    _measure_history,
)
from pointblank._constants_translations import (
    EXPECT_FAIL_TEXT,
    NOTES_TEXT,
    VALIDATION_REPORT_TEXT,
)
from pointblank.validate import (
    _baseline_history_html,
    _baseline_value_text,
    _create_baseline_note,
    _history_source,
)

UTC = datetime.timezone.utc


def _tbl(n_rows, amount=20.0, n_null=0):
    return pl.DataFrame(
        {
            "amount": [amount] * n_rows,
            "note": [None] * n_null + ["x"] * (n_rows - n_null),
        }
    )


def _run(n_rows, day, tbl_name="orders", amount=20.0, n_null=0, hour=2):
    # An earlier run of the validation, with every measure that a baseline can use, ended on a
    # given day of January 2026
    validation = (
        pb.Validate(data=_tbl(n_rows, amount, n_null), tbl_name=tbl_name)
        .row_count_match(count=100)
        .col_count_match(count=2)
        .col_pct_null(columns="note", p=0)
        .col_sum_eq(columns="amount", value=0)
        .col_avg_eq(columns="amount", value=0)
        .interrogate()
    )
    validation.time_end = datetime.datetime(2026, 1, day, hour, 0, tzinfo=UTC)
    return validation


@pytest.fixture
def history():
    return pb.MultiValidate(
        _run(98, day=1, amount=10.0, n_null=10),
        _run(104, day=2, amount=20.0, n_null=4),
        _run(101, day=3, amount=30.0, n_null=1),
    )


def _step(validation, i=1):
    return validation.validation_info[i - 1]


def _notes(step):
    return [note["text"] for note in (step.notes or {}).values()]


# ---------------------------------------------------------------------------------------------
# `baseline()`
# ---------------------------------------------------------------------------------------------


def test_baseline_defaults_and_repr():
    marker = pb.baseline()
    assert isinstance(marker, Baseline)
    assert (marker.stat, marker.window, marker.min_runs) == ("last", None, 1)
    assert repr(marker) == "baseline()"
    assert marker._to_code() == "pb.baseline()"

    marker = pb.baseline(stat="median", window=7, min_runs=3)
    assert repr(marker) == "baseline(stat='median', window=7, min_runs=3)"
    assert marker._to_code() == 'pb.baseline(stat="median", window=7, min_runs=3)'
    assert marker == pb.baseline(stat="median", window=7, min_runs=3)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"stat": "mode"}, "`stat=` must be one of"),
        ({"window": 0}, "`window=` must be a positive integer"),
        ({"window": 2.5}, "`window=` must be a positive integer"),
        ({"window": True}, "`window=` must be a positive integer"),
        ({"min_runs": 0}, "`min_runs=` must be a positive integer"),
        ({"min_runs": None}, "`min_runs=` must be a positive integer"),
        ({"window": 3, "min_runs": 4}, "can't be more than `window=`"),
    ],
)
def test_baseline_invalid_args(kwargs, match):
    with pytest.raises(ValueError, match=match):
        pb.baseline(**kwargs)


def test_baseline_arg():
    assert _baseline_arg("row_count_match") == "count"
    assert _baseline_arg("col_count_match") == "count"
    assert _baseline_arg("col_pct_null") == "p"
    assert _baseline_arg("col_sum_eq") == "value"
    assert _baseline_arg("col_sd_le") == "value"
    assert _baseline_arg("col_vals_gt") is None
    assert _baseline_arg(None) is None


def test_baseline_stat():
    values = [3, 1, 2, 10]
    assert _baseline_stat("last", values) == 10
    assert _baseline_stat("mean", values) == 4
    assert _baseline_stat("median", values) == 2.5
    assert _baseline_stat("min", values) == 1
    assert _baseline_stat("max", values) == 10


# ---------------------------------------------------------------------------------------------
# Resolving the baseline
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "marker, expected",
    [
        (pb.baseline(), 101),
        (pb.baseline(stat="mean"), (98 + 104 + 101) / 3),
        (pb.baseline(stat="median"), 101),
        (pb.baseline(stat="min"), 98),
        (pb.baseline(stat="max"), 104),
        (pb.baseline(stat="mean", window=2), (104 + 101) / 2),
        (pb.baseline(stat="min", window=2), 101),
    ],
)
def test_row_count_baseline_stats(history, marker, expected):
    validation = (
        pb.Validate(data=_tbl(100), tbl_name="orders", history=history)
        .row_count_match(count=marker, tol=0.1)
        .interrogate()
    )
    baseline = _step(validation).baseline
    assert baseline["value"] == pytest.approx(expected)
    assert baseline["stat"] == marker.stat
    assert baseline["window"] == marker.window


def test_baseline_records_runs_it_was_found_from(history):
    validation = (
        pb.Validate(data=_tbl(100), tbl_name="orders", history=history)
        .row_count_match(count=pb.baseline(stat="median", window=2))
        .row_count_match(count=pb.baseline())
        .interrogate()
    )
    median, last = _step(validation, 1).baseline, _step(validation, 2).baseline

    assert median["n_found"] == 2
    assert [run["measure"] for run in median["runs"]] == [104, 101]
    assert median["runs"][-1]["time_end"] == "2026-01-03T02:00:00+00:00"

    # With `stat="last"`, only the last run is kept, but all of the runs found are counted
    assert last["n_found"] == 3
    assert [run["measure"] for run in last["runs"]] == [101]


def test_row_count_baseline_with_tolerance(history):
    def check(n_rows, tol):
        return (
            pb.Validate(data=_tbl(n_rows), tbl_name="orders", history=history)
            .row_count_match(count=pb.baseline(), tol=tol)
            .interrogate()
        )

    assert check(101, tol=0).all_passed()
    assert not check(100, tol=0).all_passed()
    assert check(92, tol=0.1).all_passed()
    assert not check(82, tol=0.1).all_passed()
    assert check(106, tol=5).all_passed()
    assert not check(107, tol=5).all_passed()
    assert check(91, tol=(0.1, 0)).all_passed()
    assert not check(102, tol=(0.1, 0)).all_passed()

    step = _step(check(82, tol=0.1))
    assert step.val_info["count"] == 101
    assert (step.val_info["min_val"], step.val_info["max_val"]) == (91, 111)
    assert step.measure == 82


def test_row_count_baseline_inverse(history):
    validation = (
        pb.Validate(data=_tbl(101), tbl_name="orders", history=history)
        .row_count_match(count=pb.baseline(), inverse=True)
        .interrogate()
    )
    assert not validation.all_passed()


def test_row_count_baseline_rounds_a_stat_to_a_whole_count(history):
    validation = (
        pb.Validate(data=_tbl(101), tbl_name="orders", history=history)
        .row_count_match(count=pb.baseline(stat="mean"))
        .interrogate()
    )
    # The mean of 98, 104, and 101 is 101
    assert validation.all_passed()
    assert _step(validation).val_info["count"] == 101


def test_row_count_baseline_rejects_invalid_tol():
    with pytest.raises(ValueError):
        pb.Validate(data=_tbl(1)).row_count_match(count=pb.baseline(), tol=-1)


def test_col_count_baseline(history):
    validation = (
        pb.Validate(data=_tbl(10), tbl_name="orders", history=history)
        .col_count_match(count=pb.baseline())
        .interrogate()
    )
    assert validation.all_passed()
    assert _step(validation).baseline["value"] == 2

    validation = (
        pb.Validate(data=_tbl(10).with_columns(extra=1), tbl_name="orders", history=history)
        .col_count_match(count=pb.baseline())
        .interrogate()
    )
    assert not validation.all_passed()


def test_col_pct_null_baseline(history):
    # The fractions of nulls in the earlier runs were 10/98, 4/104, and 1/101
    validation = (
        pb.Validate(data=_tbl(100, n_null=1), tbl_name="orders", history=history)
        .col_pct_null(columns="note", p=pb.baseline(), tol=1)
        .col_pct_null(columns="note", p=pb.baseline(stat="max"), tol=1)
        .interrogate()
    )
    assert _step(validation, 1).baseline["value"] == pytest.approx(1 / 101)
    assert _step(validation, 1).all_passed
    assert _step(validation, 2).baseline["value"] == pytest.approx(10 / 98)
    assert not _step(validation, 2).all_passed


@pytest.mark.parametrize(
    "method, n_rows, passed",
    [
        ("col_sum_eq", 100, False),
        ("col_sum_ge", 152, True),
        ("col_sum_ge", 150, False),
        ("col_avg_eq", 100, False),
        ("col_avg_lt", 100, True),
        # The earlier runs had no step for the standard deviation, so there's no baseline yet
        ("col_sd_gt", 100, True),
    ],
)
def test_aggregate_baseline(history, method, n_rows, passed):
    # The last run had a sum of 3,030 (101 rows of 30) and an average of 30; this run has amounts
    # of 20
    validation = (
        pb.Validate(data=_tbl(n_rows, amount=20.0), tbl_name="orders", history=history)
        .col_sum_eq(columns="amount", value=pb.baseline())
        .interrogate()
    )
    assert _step(validation).baseline["value"] == 3030

    validation = (
        pb.Validate(data=_tbl(n_rows, amount=20.0), tbl_name="orders", history=history)
        .__getattribute__(method)(columns="amount", value=pb.baseline())
        .interrogate()
    )
    assert _step(validation).all_passed is passed


def test_aggregate_baseline_with_tolerance(history):
    validation = (
        pb.Validate(data=_tbl(101, amount=28.0), tbl_name="orders", history=history)
        .col_avg_eq(columns="amount", value=pb.baseline(), tol=0.1)
        .col_avg_eq(columns="amount", value=pb.baseline(), tol=0.05)
        .interrogate()
    )
    assert _step(validation, 1).all_passed
    assert not _step(validation, 2).all_passed
    assert _step(validation, 1).val_info["target"] == 30


def test_aggregate_baseline_with_col_selector(history):
    validation = (
        pb.Validate(data=_tbl(101, amount=30.0), tbl_name="orders", history=history)
        .col_avg_eq(columns=pb.col(pb.starts_with("amo")), value=pb.baseline())
        .interrogate()
    )
    assert validation.all_passed()
    assert _step(validation).baseline["value"] == 30


def test_baseline_shares_history_of_measure_across_comparisons(history):
    # The earlier runs had `col_sum_eq()` steps; a `col_sum_le()` step measures the same sum
    validation = (
        pb.Validate(data=_tbl(101, amount=30.0), tbl_name="orders", history=history)
        .col_sum_le(columns="amount", value=pb.baseline())
        .interrogate()
    )
    assert _step(validation).baseline["n_found"] == 3
    assert validation.all_passed()


# ---------------------------------------------------------------------------------------------
# No baseline yet
# ---------------------------------------------------------------------------------------------


def test_no_baseline_yet_passes_with_a_note():
    validation = (
        pb.Validate(data=_tbl(82), tbl_name="orders", history=pb.MultiValidate())
        .row_count_match(count=pb.baseline(), tol=0.1)
        .col_count_match(count=pb.baseline())
        .col_pct_null(columns="note", p=pb.baseline())
        .col_avg_eq(columns="amount", value=pb.baseline())
        .interrogate()
    )
    assert validation.all_passed()
    for step in validation.validation_info:
        assert step.baseline["value"] is None
        assert step.baseline["n_found"] == 0
        assert (step.n, step.n_passed, step.n_failed) == (1, 1, 0)
        assert step.measure is not None
        assert _notes(step) == [
            "No baseline yet: too few earlier runs to compare with (found: 0, needed: 1), so "
            "this step passed."
        ]
    assert [step.measure for step in validation.validation_info] == [82, 2, 0, 20]


def test_no_baseline_yet_with_min_runs(history):
    validation = (
        pb.Validate(data=_tbl(50), tbl_name="orders", history=history)
        .row_count_match(count=pb.baseline(min_runs=4))
        .row_count_match(count=pb.baseline(min_runs=3))
        .row_count_match(count=pb.baseline(window=2, min_runs=2))
        .interrogate()
    )
    first, second, third = validation.validation_info
    assert first.baseline["value"] is None and first.all_passed
    assert "(found: 3, needed: 4)" in _notes(first)[0]
    assert second.baseline["value"] == 101 and not second.all_passed
    assert third.baseline["value"] == 101 and not third.all_passed


def test_no_baseline_yet_for_other_tables_and_later_runs():
    later = _run(100, day=1)
    later.time_end = datetime.datetime.now(UTC) + datetime.timedelta(days=1)
    history = pb.MultiValidate(_run(100, day=1, tbl_name="customers"), later)

    validation = (
        pb.Validate(data=_tbl(50), tbl_name="orders", history=history)
        .row_count_match(count=pb.baseline())
        .interrogate()
    )
    assert _step(validation).baseline["value"] is None


def test_no_baseline_yet_for_runs_without_the_measure(history):
    # The earlier runs have no step for the row count with a `pre=`, and no step for a column
    # that's not in the table
    validation = (
        pb.Validate(data=_tbl(50), tbl_name="orders", history=history)
        .row_count_match(count=pb.baseline(), pre=lambda df: df.head(10))
        .interrogate()
    )
    assert _step(validation).baseline["value"] is None

    run = (
        pb.Validate(data=_tbl(10), tbl_name="orders")
        .col_sum_eq(columns="missing", value=0)
        .interrogate()
    )
    run.time_end = datetime.datetime(2026, 1, 4, tzinfo=UTC)
    validation = (
        pb.Validate(data=_tbl(10), tbl_name="orders", history=pb.MultiValidate(run))
        .col_sum_eq(columns="missing", value=pb.baseline())
        .interrogate()
    )
    assert _step(validation).baseline["value"] is None
    assert _step(validation).eval_error


def test_baseline_step_that_cant_be_evaluated():
    validation = (
        pb.Validate(data=_tbl(10), tbl_name="orders", history=pb.MultiValidate())
        .col_pct_null(columns="missing", p=pb.baseline())
        .interrogate()
    )
    step = _step(validation)
    assert step.eval_error
    assert step.measure is None
    assert not any("so this step passed" in text for text in _notes(step))


def test_baseline_with_an_inactive_step():
    validation = (
        pb.Validate(data=_tbl(10), tbl_name="orders", history=pb.MultiValidate())
        .row_count_match(count=pb.baseline(), active=False)
        .interrogate()
    )
    step = _step(validation)
    assert step.all_passed is None
    assert not any("so this step passed" in text for text in _notes(step))


def test_reinterrogating_resolves_the_baseline_again(history):
    validation = pb.Validate(data=_tbl(10), tbl_name="orders", history=history).row_count_match(
        count=pb.baseline()
    )
    validation.interrogate()
    assert _step(validation).baseline["value"] == 101

    validation.history = pb.MultiValidate()
    validation.interrogate()
    assert _step(validation).baseline["value"] is None


# ---------------------------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------------------------


def test_baseline_needs_tbl_name(history):
    validation = pb.Validate(data=_tbl(10), history=history).row_count_match(count=pb.baseline())
    with pytest.raises(ValueError, match="needs the validation to have a `tbl_name=`"):
        validation.interrogate()


def test_baseline_needs_history():
    validation = pb.Validate(data=_tbl(10), tbl_name="orders").row_count_match(count=pb.baseline())
    with pytest.raises(ValueError, match="given with `Validate\\(history=\\)`"):
        validation.interrogate()


def test_history_isnt_needed_without_a_baseline(tmp_path):
    validation = (
        pb.Validate(data=_tbl(10), history=tmp_path / "missing.json")
        .row_count_match(count=10)
        .interrogate()
    )
    assert validation.all_passed()


@pytest.mark.parametrize("history", [1, {"a": 1}, ["a", 1], pl.DataFrame({"a": [1]})])
def test_history_type_is_checked(history):
    with pytest.raises(TypeError, match="`history=` must be"):
        pb.Validate(data=_tbl(10), history=history)


def test_baseline_without_measure_key(history, monkeypatch):
    # A step whose measure can't be identified across runs has no measure key
    monkeypatch.setattr("pointblank.validate._measure_key", lambda step: None)
    validation = pb.Validate(data=_tbl(10), tbl_name="orders", history=history).row_count_match(
        count=pb.baseline()
    )
    with pytest.raises(ValueError, match="The `baseline\\(\\)` of step 1 can't be resolved"):
        validation.interrogate()


@pytest.mark.parametrize(
    "method, kwargs",
    [
        ("col_vals_gt", {"value": pb.baseline()}),
        ("col_vals_le", {"value": pb.baseline()}),
        ("col_vals_between", {"left": pb.baseline(), "right": 1}),
        ("col_vals_outside", {"left": 0, "right": pb.baseline()}),
    ],
)
def test_baseline_rejected_in_row_wise_comparisons(method, kwargs):
    with pytest.raises(TypeError, match="can't be a `baseline\\(\\)`"):
        getattr(pb.Validate(data=_tbl(10)), method)(columns="amount", **kwargs)


# ---------------------------------------------------------------------------------------------
# Reading the history from results files
# ---------------------------------------------------------------------------------------------


def _write_history(path, history):
    for k, run in enumerate(history, start=1):
        pb.write_results(run, filename=f"2026010{k}_orders", path=path)


def test_history_from_a_directory(tmp_path, history):
    _write_history(tmp_path, history)
    (tmp_path / "notes.txt").write_text("not a results file")

    validation = (
        pb.Validate(data=_tbl(101), tbl_name="orders", history=tmp_path)
        .row_count_match(count=pb.baseline(stat="median"))
        .interrogate()
    )
    baseline = _step(validation).baseline
    assert baseline["value"] == 101
    assert all(run["run_id"] for run in baseline["runs"])

    validation = (
        pb.Validate(data=_tbl(101), tbl_name="orders", history=str(tmp_path))
        .row_count_match(count=pb.baseline())
        .interrogate()
    )
    assert _step(validation).baseline["value"] == 101


def test_history_from_a_glob_and_a_list(tmp_path, history):
    _write_history(tmp_path, history)
    files = sorted(tmp_path.glob("*.json"))

    def resolve(history):
        validation = (
            pb.Validate(data=_tbl(101), tbl_name="orders", history=history)
            .row_count_match(count=pb.baseline(stat="max"))
            .interrogate()
        )
        return _step(validation).baseline

    assert resolve(str(tmp_path / "*.json"))["value"] == 104
    assert resolve(str(tmp_path / "2026010[13]_*.json"))["value"] == 101
    assert resolve([files[0], str(files[2])])["value"] == 101
    assert resolve((files[0],))["n_found"] == 1


def test_history_that_doesnt_exist_yet(tmp_path):
    for history in [tmp_path / "results", str(tmp_path / "results"), str(tmp_path / "*.json")]:
        validation = (
            pb.Validate(data=_tbl(10), tbl_name="orders", history=history)
            .row_count_match(count=pb.baseline())
            .interrogate()
        )
        assert _step(validation).baseline["value"] is None
        assert validation.all_passed()


def test_history_file_that_doesnt_exist(tmp_path):
    validation = pb.Validate(
        data=_tbl(10), tbl_name="orders", history=tmp_path / "run.json"
    ).row_count_match(count=pb.baseline())
    with pytest.raises(FileNotFoundError, match="run.json"):
        validation.interrogate()


def test_history_doesnt_read_pickles_or_other_files(tmp_path, history):
    pb.write_file(history[0], filename="run", path=tmp_path)
    with pytest.raises(ValueError, match="pickle"):
        _history_runs(tmp_path / "run.pkl")
    with pytest.raises(ValueError, match="pickle"):
        _history_runs(str(tmp_path / "*.pkl"))

    (tmp_path / "run.csv").write_text("a\n1\n")
    with pytest.raises(ValueError, match="isn't a results file"):
        _history_runs([tmp_path / "run.csv"])


def test_history_from_the_results_of_earlier_baseline_runs(tmp_path):
    # Each run keeps its results in the directory that the next one reads its history from
    results = tmp_path / "results"
    outcomes = []
    for k, n_rows in enumerate([100, 104, 99, 80]):
        validation = (
            pb.Validate(data=_tbl(n_rows), tbl_name="orders", history=results)
            .row_count_match(count=pb.baseline(stat="median", window=3), tol=0.1)
            .interrogate()
        )
        pb.write_results(validation, filename=f"run_{k}", path=results)
        step = _step(validation)
        outcomes.append((step.baseline["value"], step.all_passed))

    assert outcomes == [(None, True), (100, True), (102, True), (100, False)]


def test_measure_history_orders_runs_and_takes_first_step_per_measure():
    first = _run(100, day=2)
    second = _run(90, day=1)
    duplicate = (
        pb.Validate(data=_tbl(70), tbl_name="orders")
        .row_count_match(count=70)
        .row_count_match(count=71)
        .interrogate()
    )
    duplicate.time_end = datetime.datetime(2026, 1, 3, tzinfo=UTC)
    current = _run(10, day=4)
    measures = _measure_history(
        [first, second, duplicate, current],
        tbl_name="orders",
        before=datetime.datetime(2026, 1, 5, tzinfo=UTC),
        current=current,
    )
    key = _step(first).measure_key
    assert [entry["measure"] for entry in measures[key]] == [90, 100, 70]


# ---------------------------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------------------------


def test_values_text_in_validation_report(history):
    validation = (
        pb.Validate(data=_tbl(82, amount=20.0), tbl_name="orders", history=history)
        .row_count_match(count=pb.baseline(), tol=0.1)
        .col_avg_eq(columns="amount", value=pb.baseline(stat="mean"))
        .col_pct_null(columns="note", p=pb.baseline(stat="median"))
        .col_count_match(count=pb.baseline(min_runs=5))
        .interrogate()
    )
    html = validation.get_tabular_report().as_raw_html()
    assert "101 (baseline)" in html
    assert "20 (baseline)" in html
    assert "0.03846 (baseline)" in html
    assert "baseline(min_runs=5)" in html
    assert "Baseline: the value of the last run (2026-01-03 02:00 UTC)." in html
    assert "Baseline: the mean of the runs from 2026-01-01 to 2026-01-03 (n = 3)." in html
    assert "Baseline: the median of the runs from 2026-01-01 to 2026-01-03 (n = 3)." in html
    assert "(found: 3, needed: 5)" in html


def test_values_text_is_localized(history):
    big = pb.MultiValidate(_run(1032, day=1))
    validation = (
        pb.Validate(data=_tbl(1032), tbl_name="orders", history=big, lang="de")
        .row_count_match(count=pb.baseline())
        .interrogate()
    )
    html = validation.get_tabular_report().as_raw_html()
    assert "1.032 (Referenzwert)" in html
    assert "Referenzwert: der Wert des letzten Laufs (2026-01-01 02:00 UTC)." in html

    validation = (
        pb.Validate(data=_tbl(1032), tbl_name="orders", history=big, lang="fr", locale="en")
        .row_count_match(count=pb.baseline())
        .interrogate()
    )
    assert "1,032 (référence)" in validation.get_tabular_report().as_raw_html()


def test_baseline_note_variants():
    def entry(day, hour=2):
        return {
            "run_id": None,
            "time_end": f"2026-01-0{day}T0{hour}:00:00+00:00",
            "measure": day,
        }

    base = {"value": 1, "window": None, "min_runs": 1, "n_found": 2}
    _, text = _create_baseline_note({**base, "stat": "min", "runs": [entry(1), entry(2)]}, "en")
    assert text == "Baseline: the lowest value of the runs from 2026-01-01 to 2026-01-02 (n = 2)."
    _, text = _create_baseline_note({**base, "stat": "max", "runs": [entry(1), entry(2)]}, "en")
    assert text == "Baseline: the highest value of the runs from 2026-01-01 to 2026-01-02 (n = 2)."

    # Runs on the same day are told apart by their times
    runs = [entry(1, hour=2), entry(1, hour=5)]
    _, text = _create_baseline_note({**base, "stat": "mean", "runs": runs}, "en")
    assert "from 2026-01-01 02:00 UTC to 2026-01-01 05:00 UTC" in text

    # Runs in the same minute are told apart by their times to the second
    runs = [
        {"run_id": None, "time_end": "2026-01-01T02:00:05+00:00", "measure": 1},
        {"run_id": None, "time_end": "2026-01-01T02:00:40+00:00", "measure": 2},
    ]
    _, text = _create_baseline_note({**base, "stat": "mean", "runs": runs}, "en")
    assert "from 2026-01-01 02:00:05 UTC to 2026-01-01 02:00:40 UTC" in text
    html = _baseline_history_html(
        {**base, "stat": "mean", "runs": runs}, "row_count_match", "en", "en"
    )
    assert "2026-01-01 02:00:05 UTC: <strong>1</strong>" in html

    # A single run is described as the last run, whatever the stat
    _, text = _create_baseline_note({**base, "stat": "median", "runs": [entry(3)]}, "en")
    assert text == "Baseline: the value of the last run (2026-01-03 02:00 UTC)."

    markdown, _ = _create_baseline_note({**base, "value": None, "runs": []}, "xx")
    assert markdown.startswith("No baseline yet")


@pytest.mark.parametrize(
    "value, text",
    [
        (1032, "1,032"),
        (1032.0, "1,032"),
        (0.0384615, "0.03846"),
        (33.3333, "33.33"),
        (1234.5678, "1,234.57"),
        (2.5, "2.5"),
    ],
)
def test_baseline_value_text(value, text):
    assert _baseline_value_text(value, locale="en") == text


def test_step_reports(history):
    validation = (
        pb.Validate(data=_tbl(82, n_null=2), tbl_name="orders", history=history)
        .row_count_match(count=pb.baseline(stat="median"), tol=0.1)
        .col_count_match(count=pb.baseline())
        .col_pct_null(columns="note", p=pb.baseline())
        .col_sum_eq(columns="amount", value=pb.baseline())
        .row_count_match(count=pb.baseline(min_runs=5))
        .col_pct_null(columns="note", p=pb.baseline(min_runs=5))
        .col_sum_eq(columns="amount", value=pb.baseline(min_runs=5))
        .interrogate()
    )
    reports = [validation.get_step_report(i=i).as_raw_html() for i in range(1, 8)]

    assert "ROWS = 101" in reports[0]
    assert "±10" in reports[0]
    assert "Baseline: the median of the runs" in reports[0]
    assert "2026-01-01: <strong>98</strong>" in reports[0]
    assert "2026-01-03: <strong>101</strong>" in reports[0]
    assert "COLUMNS = 2" in reports[1]
    assert "0.9901%" in reports[2]
    assert "SUM(amount) = 3,030" in reports[3]
    assert "ROWS = baseline(min_runs=5)" in reports[4]
    assert "No baseline yet" in reports[4]
    assert "PCT_NULL(note) = baseline(min_runs=5)" in reports[5]
    assert "SUM(amount) = baseline(min_runs=5)" in reports[6]


def test_step_report_history_shows_last_ten_runs():
    history = pb.MultiValidate(*[_run(100 + day, day=day) for day in range(1, 10)])
    history.add(*[_run(200, day=day, hour=12) for day in range(1, 4)])
    validation = (
        pb.Validate(data=_tbl(100), tbl_name="orders", history=history)
        .row_count_match(count=pb.baseline(stat="mean"))
        .interrogate()
    )
    report = validation.get_step_report(i=1).as_raw_html()
    assert "&hellip;" in report
    assert report.count("<strong>") - report.count("<strong>&") >= 10


# ---------------------------------------------------------------------------------------------
# Results files
# ---------------------------------------------------------------------------------------------


def test_results_file_round_trip(tmp_path, history):
    validation = (
        pb.Validate(data=_tbl(82), tbl_name="orders", history=history)
        .row_count_match(count=pb.baseline(stat="median", window=2), tol=0.1)
        .col_count_match(count=pb.baseline(min_runs=5))
        .col_vals_gt(columns="amount", value=0)
        .interrogate()
    )
    pb.write_results(validation, filename="run", path=tmp_path)

    record = json.loads((tmp_path / "run.json").read_text())
    steps = record["steps"]
    assert steps[0]["values"]["count"] == {
        "$type": "baseline",
        "stat": "median",
        "window": 2,
        "min_runs": 1,
    }
    assert steps[0]["baseline"]["value"] == 102.5
    assert steps[0]["baseline"]["n_found"] == 2
    assert [run["measure"] for run in steps[0]["baseline"]["runs"]] == [104, 101]
    assert steps[1]["baseline"]["value"] is None
    assert steps[2]["baseline"] is None

    read_back = pb.read_results(tmp_path / "run.json")
    assert _step(read_back).values["count"] == pb.baseline(stat="median", window=2)
    assert _step(read_back).baseline == _step(validation).baseline
    html = read_back.get_tabular_report().as_raw_html()
    assert "102 (baseline)" in html
    assert "Baseline: the median of the runs from 2026-01-02 to 2026-01-03 (n = 2)." in html


# ---------------------------------------------------------------------------------------------
# Code, YAML, and step keys
# ---------------------------------------------------------------------------------------------


def test_to_code_and_to_yaml(tmp_path):
    validation = (
        pb.Validate(data=_tbl(10), tbl_name="small_table", history="results/")
        .row_count_match(count=pb.baseline(stat="median", window=7), tol=0.1)
        .col_count_match(count=pb.baseline())
        .col_pct_null(columns="c", p=pb.baseline(min_runs=2))
        .col_sum_ge(columns="a", value=pb.baseline())
    )

    code = validation.to_code()
    assert 'history="results/",' in code
    assert '.row_count_match(count=pb.baseline(stat="median", window=7), tol=0.1)' in code
    assert ".col_count_match(count=pb.baseline())" in code
    assert '.col_pct_null(columns="c", p=pb.baseline(min_runs=2))' in code
    assert '.col_sum_ge(columns="a", value=pb.baseline())' in code

    yaml_text = validation.to_yaml()
    assert "history: results/" in yaml_text
    assert 'count: pb.baseline(stat="median", window=7)' in yaml_text
    assert "p: pb.baseline(min_runs=2)" in yaml_text
    assert "value: pb.baseline()" in yaml_text

    python = pb.yaml_to_python(yaml_text)
    assert 'history="results/",' in python
    assert '.row_count_match(count=pb.baseline(stat="median", window=7), tol=0.1)' in python
    assert ".col_count_match(count=pb.baseline())" in python

    # The YAML runs as is (the history directory doesn't exist yet), and has the same steps
    run = pb.yaml_interrogate(yaml_text.replace("results/", str(tmp_path / "results")))
    assert run.all_passed()
    assert [step.values["count"] for step in run.validation_info[:2]] == [
        pb.baseline(stat="median", window=7),
        pb.baseline(),
    ]
    assert run.validation_info[2].values["p"] == pb.baseline(min_runs=2)
    assert run.validation_info[3].values["value"] == pb.baseline()


def test_to_code_with_a_list_of_paths():
    validation = pb.Validate(data=_tbl(10), tbl_name="orders", history=["a.json", "b.json"])
    assert 'history=["a.json", "b.json"],' in validation.to_code()
    assert "history:\n- a.json\n- b.json" in validation.to_yaml()


def test_to_code_and_to_yaml_with_a_multivalidate_history(history):
    validation = pb.Validate(data=_tbl(10), tbl_name="orders", history=history).row_count_match(
        count=pb.baseline()
    )
    with pytest.warns(UserWarning, match="`your_history` was emitted"):
        code = validation.to_code()
    assert "history=your_history," in code

    with pytest.warns(UserWarning, match="`history=` cannot be serialized to YAML"):
        yaml_text = validation.to_yaml()
    assert "history" not in yaml_text


def test_history_source():
    assert _history_source(None) is None
    assert _history_source("results") == "results"
    assert _history_source(["a.json"]) == ["a.json"]
    assert _history_source(pb.MultiValidate()) is None


def test_yaml_baseline_is_declarative(tmp_path, history):
    _write_history(tmp_path, history)
    yaml_text = f"""
tbl: small_table
tbl_name: orders
history: {tmp_path}
steps:
  - row_count_match:
      count: pb.baseline(stat="max")
      tol: 0.9
  - col_sum_eq:
      columns: a
      value:
        python: pb.baseline()
"""
    validation = pb.yaml_interrogate(yaml_text)
    assert _step(validation, 1).values["count"] == pb.baseline(stat="max")
    assert _step(validation, 1).baseline["value"] == 104
    assert _step(validation, 1).all_passed
    assert _step(validation, 2).values["value"] == pb.baseline()

    # A list of paths
    files = [str(path) for path in sorted(tmp_path.glob("*.json"))]
    yaml_text = "tbl: small_table\ntbl_name: orders\nhistory:\n" + "".join(
        f"  - {path}\n" for path in files[:1]
    )
    yaml_text += "steps:\n  - row_count_match:\n      count: pb.baseline()\n      tol: 0.9\n"
    validation = pb.yaml_interrogate(yaml_text)
    assert _step(validation).baseline["value"] == 98


def test_yaml_baseline_string_is_only_read_where_a_baseline_can_be():
    yaml_text = """
tbl: small_table
steps:
  - col_vals_eq:
      columns: f
      value: pb.baseline()
"""
    validation = pb.yaml_interrogate(yaml_text)
    assert _step(validation).values == "pb.baseline()"


def test_step_keys(history):
    def keys(count):
        validation = pb.Validate(data=_tbl(10), tbl_name="orders", history=history)
        validation.row_count_match(count=count).interrogate()
        return _step(validation).sha1, _step(validation).measure_key

    fixed_key, fixed_measure = keys(100)
    baseline_key, baseline_measure = keys(pb.baseline())
    median_key, _ = keys(pb.baseline(stat="median"))

    assert baseline_key == keys(pb.baseline())[0]
    assert len({fixed_key, baseline_key, median_key}) == 3
    assert fixed_measure == baseline_measure


def test_steps_collection(history):
    steps = (
        pb.Steps()
        .row_count_match(count=pb.baseline(), tol=0.1)
        .col_count_match(count=pb.baseline())
        .col_pct_null(columns="note", p=pb.baseline())
    )
    validation = (
        pb.Validate(data=_tbl(100, n_null=1), tbl_name="orders", history=history)
        .add_steps(steps)
        .interrogate()
    )
    assert [step.baseline["value"] for step in validation.validation_info] == [
        101,
        2,
        pytest.approx(1 / 101),
    ]


# ---------------------------------------------------------------------------------------------
# Translations
# ---------------------------------------------------------------------------------------------


def test_translations_are_complete():
    languages = set(NOTES_TEXT["step_set_inactive"])
    keys = [f"baseline_note_{stat}" for stat in ("last", "mean", "median", "min", "max", "none")]
    for key in keys:
        assert set(NOTES_TEXT[key]) == languages, key
    assert set(VALIDATION_REPORT_TEXT["baseline_label"]) == languages
    assert set(EXPECT_FAIL_TEXT["col_pct_null_expectation_text_baseline"]) == languages

    fields = {
        "baseline_note_last": ["{date}"],
        "baseline_note_none": ["{n}", "{min_runs}"],
        **{key: ["{first}", "{last}", "{n}"] for key in keys[1:5]},
    }
    for key, placeholders in fields.items():
        for lang, text in NOTES_TEXT[key].items():
            for placeholder in placeholders:
                assert placeholder in text, (key, lang, placeholder)
    for lang, text in EXPECT_FAIL_TEXT["col_pct_null_expectation_text_baseline"].items():
        assert "{column_text}" in text and "{baseline}" in text, lang


@pytest.mark.parametrize("lang", sorted(VALIDATION_REPORT_TEXT["baseline_label"]))
def test_report_in_every_language(history, lang):
    validation = (
        pb.Validate(data=_tbl(100), tbl_name="orders", history=history, lang=lang)
        .row_count_match(count=pb.baseline(stat="mean"))
        .col_pct_null(columns="note", p=pb.baseline(min_runs=9))
        .interrogate()
    )
    html = validation.get_tabular_report().as_raw_html()
    assert VALIDATION_REPORT_TEXT["baseline_label"][lang] in html
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        validation.get_step_report(i=1)
