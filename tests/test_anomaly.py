import datetime
import json
import statistics
import warnings

import polars as pl
import pytest

import pointblank as pb
from pointblank._baseline import Anomaly, _anomaly_range, _in_range, _measure_range
from pointblank._constants_translations import (
    EXPECT_FAIL_TEXT,
    NOTES_TEXT,
    VALIDATION_REPORT_TEXT,
)
from pointblank.validate import _anomaly_range_text, _create_baseline_note

UTC = datetime.timezone.utc

# The row counts of ten earlier runs (median 100.5, scaled MAD 2.9652, quartiles 99.25 and 102.75)
COUNTS = [98, 104, 101, 99, 103, 100, 97, 102, 105, 100]


def _tbl(n_rows, amount=20.0, n_null=0):
    return pl.DataFrame(
        {
            "amount": [amount] * n_rows,
            "note": [None] * n_null + ["x"] * (n_rows - n_null),
        }
    )


def _run(n_rows, day, tbl_name="orders", n_null=0):
    # An earlier run of the validation, with every measure that an anomaly check can use, ended
    # on a given day of January 2026
    validation = (
        pb.Validate(data=_tbl(n_rows, n_null=n_null), tbl_name=tbl_name)
        .row_count_match(count=100)
        .col_count_match(count=2)
        .col_pct_null(columns="note", p=0)
        .col_sum_eq(columns="amount", value=0)
        .interrogate()
    )
    validation.time_end = datetime.datetime(2026, 1, day, 2, 0, tzinfo=UTC)
    return validation


@pytest.fixture
def history():
    return pb.MultiValidate(
        *[_run(n, day=day, n_null=day % 3) for day, n in enumerate(COUNTS, start=1)]
    )


def _step(validation, i=1):
    return validation.validation_info[i - 1]


def _notes(step):
    return [note["text"] for note in (step.notes or {}).values()]


def _interrogate(history, n_rows=82, n_null=0, **steps):
    validation = pb.Validate(data=_tbl(n_rows, n_null=n_null), tbl_name="orders", history=history)
    for method, kwargs in steps.items():
        getattr(validation, method)(**kwargs)
    return validation.interrogate()


# ---------------------------------------------------------------------------------------------
# `anomaly()`
# ---------------------------------------------------------------------------------------------


def test_anomaly_defaults_and_repr():
    marker = pb.anomaly()
    assert isinstance(marker, Anomaly)
    assert (marker.window, marker.method, marker.k, marker.min_runs) == (30, "mad", None, 5)
    assert repr(marker) == "anomaly()"
    assert marker._to_code() == "pb.anomaly()"
    assert [pb.anomaly(method=m)._k for m in ("mad", "iqr", "zscore")] == [3, 1.5, 3]

    marker = pb.anomaly(window=None, method="iqr", k=2, min_runs=3)
    assert repr(marker) == "anomaly(window=None, method='iqr', k=2, min_runs=3)"
    assert marker._to_code() == 'pb.anomaly(window=None, method="iqr", k=2, min_runs=3)'
    assert marker == pb.anomaly(window=None, method="iqr", k=2.0, min_runs=3)


def test_anomaly_keeps_k_as_a_plain_number():
    np = pytest.importorskip("numpy")
    assert type(pb.anomaly(k=np.float64(2.5)).k) is float
    assert type(pb.anomaly(k=np.int64(2)).k) is int
    assert repr(pb.anomaly(k=np.float64(2.5))) == "anomaly(k=2.5)"


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"method": "median"}, "`method=` must be one of 'mad', 'iqr', 'zscore'"),
        ({"k": 0}, "`k=` must be a positive number"),
        ({"k": -1}, "`k=` must be a positive number"),
        ({"k": float("inf")}, "`k=` must be a positive number"),
        ({"k": True}, "`k=` must be a positive number"),
        ({"k": "3"}, "`k=` must be a positive number"),
        ({"window": 0}, "`window=`"),
        ({"min_runs": 0}, "`min_runs=`"),
        ({"min_runs": 2.5}, "`min_runs=`"),
        ({"window": 3}, r"`min_runs=` \(5\) can't be more than `window=` \(3\)"),
    ],
)
def test_anomaly_invalid_args(kwargs, match):
    with pytest.raises(ValueError, match=match):
        pb.anomaly(**kwargs)


# ---------------------------------------------------------------------------------------------
# The normal range
# ---------------------------------------------------------------------------------------------


def test_anomaly_range_methods():
    center, lower, upper = _anomaly_range("mad", 3, COUNTS)
    assert center == 100.5
    assert (lower, upper) == pytest.approx((100.5 - 3 * 1.4826 * 2, 100.5 + 3 * 1.4826 * 2))

    center, lower, upper = _anomaly_range("iqr", 1.5, COUNTS)
    assert center == 100.5
    assert (lower, upper) == pytest.approx((99.25 - 5.25, 102.75 + 5.25))

    mean, sd = statistics.mean(COUNTS), statistics.stdev(COUNTS)
    assert _anomaly_range("zscore", 2, COUNTS) == pytest.approx(
        (mean, mean - 2 * sd, mean + 2 * sd)
    )


@pytest.mark.parametrize("method", ["mad", "iqr", "zscore"])
def test_anomaly_range_of_a_single_value(method):
    assert _anomaly_range(method, 3, [7]) == (7, 7, 7)


def test_anomaly_range_is_robust_to_an_outlier():
    # One very unusual run barely moves a MAD range, but widens a z-score range a lot
    values = [100, 101, 99, 100, 102, 98, 100, 1000]
    _, mad_lower, mad_upper = _anomaly_range("mad", 3, values)
    _, z_lower, z_upper = _anomaly_range("zscore", 3, values)
    assert mad_upper - mad_lower < 15
    assert z_upper - z_lower > 1000


def test_measure_range_clips_to_possible_values():
    # Counts are whole numbers that aren't negative, rounded inward
    assert _measure_range("row_count_match", 2, -3.5, 7.5) == (0, 7)
    assert _measure_range("col_count_match", 5, 4.2, 5.8) == (5, 5)
    # A range without a whole count in it has the count nearest the center
    assert _measure_range("row_count_match", 5.4, 5.2, 5.6) == (5, 5)
    # A count that's a float only by rounding is kept
    assert _measure_range("row_count_match", 5, 4.9999999999, 6.0000000001) == (5, 6)
    # A fraction of nulls is in [0, 1]
    assert _measure_range("col_pct_null", 0.5, -0.2, 1.3) == (0, 1)
    # A standard deviation isn't negative, but other aggregates can be
    assert _measure_range("col_sd_eq", 1.0, -0.5, 2.5) == (0, 2.5)
    assert _measure_range("col_sum_eq", 1.0, -0.5, 2.5) == (-0.5, 2.5)
    assert _measure_range("col_avg_eq", 1.0, -0.5, 2.5) == (-0.5, 2.5)


def test_in_range():
    assert _in_range(5, 5, 6)
    assert _in_range(6, 5, 6)
    assert not _in_range(4, 5, 6)
    assert not _in_range(7, 5, 6)
    # A little slack for the rounding of floats
    assert _in_range(0.30000000000000004, 0.1, 0.3)
    assert not _in_range(0.3001, 0.1, 0.3)


# ---------------------------------------------------------------------------------------------
# Steps with an anomaly check
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "marker, lower, upper",
    [
        (pb.anomaly(), 92, 109),
        (pb.anomaly(method="iqr"), 94, 108),
        (pb.anomaly(method="zscore"), 94, 108),
        (pb.anomaly(k=1), 98, 103),
        (pb.anomaly(window=5), 92, 108),
    ],
)
def test_row_count_anomaly(history, marker, lower, upper):
    for n_rows, passed in [(lower, True), (upper, True), (lower - 1, False), (upper + 1, False)]:
        validation = _interrogate(history, n_rows=n_rows, row_count_match={"count": marker})
        step = _step(validation)
        assert (step.baseline["lower"], step.baseline["upper"]) == (lower, upper)
        assert step.all_passed is passed, n_rows
        assert (step.n, step.n_passed, step.n_failed) == (1, int(passed), 1 - int(passed))
        assert step.val_info["actual"] == n_rows
        assert step.val_info["min_val"] == lower and step.val_info["max_val"] == upper

    # The marker stays in the step's values (it isn't replaced by a value, as a baseline is)
    assert step.values["count"] == marker


def test_anomaly_records_its_range_and_runs(history):
    validation = _interrogate(history, row_count_match={"count": pb.anomaly(window=4, min_runs=4)})
    baseline = _step(validation).baseline
    assert baseline["method"] == "mad"
    assert baseline["k"] == 3
    assert (baseline["window"], baseline["min_runs"], baseline["n_found"]) == (4, 4, 4)
    assert (baseline["value"], baseline["lower"], baseline["upper"]) == (101, 90, 112)

    validation = _interrogate(history, row_count_match={"count": pb.anomaly(window=6)})
    baseline = _step(validation).baseline
    assert [run["measure"] for run in baseline["runs"]] == COUNTS[-6:]
    assert baseline["value"] == statistics.median(COUNTS[-6:])


def test_col_count_anomaly(history):
    validation = pb.Validate(data=_tbl(100), tbl_name="orders", history=history)
    validation.col_count_match(count=pb.anomaly()).interrogate()
    step = _step(validation)
    assert (step.baseline["lower"], step.baseline["upper"]) == (2, 2)
    assert step.all_passed

    validation = pb.Validate(data=_tbl(100).drop("note"), tbl_name="orders", history=history)
    validation.col_count_match(count=pb.anomaly()).interrogate()
    assert not _step(validation).all_passed
    assert _step(validation).val_info["actual"] == 1


def test_col_pct_null_anomaly(history):
    fractions = [(day % 3) / n for day, n in enumerate(COUNTS, start=1)]
    center, lower, upper = _anomaly_range("mad", 3, fractions)

    validation = _interrogate(
        history, n_rows=100, n_null=1, col_pct_null={"columns": "note", "p": pb.anomaly()}
    )
    step = _step(validation)
    assert step.baseline["value"] == pytest.approx(center)
    assert step.baseline["lower"] == 0
    assert step.baseline["upper"] == pytest.approx(upper)
    assert step.all_passed
    assert step.val_info["p"] == pytest.approx(center)
    assert step.val_info["min_null"] == 0 and step.val_info["max_null"] == int(upper * 100)

    validation = _interrogate(
        history, n_rows=100, n_null=20, col_pct_null={"columns": "note", "p": pb.anomaly()}
    )
    assert not _step(validation).all_passed


@pytest.mark.parametrize("n_rows, passed", [(100, True), (82, False), (125, False)])
def test_aggregate_anomaly(history, n_rows, passed):
    validation = _interrogate(
        history, n_rows=n_rows, col_sum_eq={"columns": "amount", "value": pb.anomaly()}
    )
    step = _step(validation)
    _, lower, upper = _anomaly_range("mad", 3, [20.0 * n for n in COUNTS])
    assert step.baseline["lower"] == pytest.approx(lower)
    assert step.baseline["upper"] == pytest.approx(upper)
    assert step.all_passed is passed
    assert step.val_info["actual"] == 20.0 * n_rows
    assert step.val_info["lower_bound"] == pytest.approx(lower)


def test_aggregate_anomaly_with_col_selector(history):
    validation = _interrogate(
        history, n_rows=100, col_sum_eq={"columns": pb.starts_with("amo"), "value": pb.anomaly()}
    )
    assert _step(validation).baseline["n_found"] == 10
    assert _step(validation).all_passed


def test_anomaly_shares_history_with_fixed_and_baseline_steps(history):
    # The earlier runs had `col_sum_eq(value=0)`, and their sums are the history of the anomaly
    # check of the sum
    validation = _interrogate(
        history,
        n_rows=100,
        col_sum_eq={"columns": "amount", "value": pb.anomaly(method="iqr")},
    )
    assert [run["measure"] for run in _step(validation).baseline["runs"]] == [
        20.0 * n for n in COUNTS
    ]


def test_no_normal_range_yet_passes_with_a_note(history):
    validation = (
        pb.Validate(data=_tbl(82), tbl_name="orders", history=history)
        .row_count_match(count=pb.anomaly(min_runs=11, window=None))
        .col_avg_eq(columns="amount", value=pb.anomaly())
        .interrogate()
    )
    for i, n_found, min_runs in [(1, 10, 11), (2, 0, 5)]:
        step = _step(validation, i)
        assert step.all_passed
        assert step.baseline["value"] is None
        assert step.baseline["n_found"] == n_found
        assert _notes(step) == [
            "No normal range yet: too few earlier runs to find one from "
            f"(found: {n_found}, needed: {min_runs}), so this step passed."
        ]
        assert list(step.notes) == ["anomaly"]
    # The step still measures the table, so a later run has its value
    assert _step(validation, 1).val_info["actual"] == 82
    assert _step(validation, 2).val_info["actual"] == 20.0


def test_no_normal_range_yet_with_an_empty_history(tmp_path):
    validation = (
        pb.Validate(data=_tbl(82), tbl_name="orders", history=tmp_path / "results")
        .row_count_match(count=pb.anomaly())
        .interrogate()
    )
    assert validation.all_passed()
    assert _step(validation).baseline["n_found"] == 0


def test_history_skips_other_files_and_reads_a_run_once(history, tmp_path):
    for day, run in enumerate(history, start=1):
        pb.write_results(run, f"run_{day:02}", path=tmp_path)
    (tmp_path / "config.json").write_text('{"a": 1}')
    text = (tmp_path / "run_01.json").read_text()
    (tmp_path / "partial.json").write_text(text[:100])
    (tmp_path / "run_01_copy.json").write_text(text)

    with pytest.warns(UserWarning) as record:
        validation = (
            pb.Validate(data=_tbl(82), tbl_name="orders", history=tmp_path)
            .row_count_match(count=pb.anomaly())
            .interrogate()
        )
    assert _step(validation).baseline["n_found"] == 10
    messages = [str(warning.message) for warning in record]
    assert any("config.json (not a results file)" in m for m in messages)
    assert any("partial.json (not a JSON file)" in m for m in messages)
    assert any("run_01_copy.json (the same run as" in m for m in messages)

    # A file given by name must be a results file
    with pytest.raises(ValueError, match="isn't a Pointblank results file"):
        pb.Validate(
            data=_tbl(82), tbl_name="orders", history=[tmp_path / "config.json"]
        ).row_count_match(count=pb.anomaly()).interrogate()


def test_anomaly_needs_tbl_name_and_history(history):
    with pytest.raises(ValueError, match=r"uses `anomaly\(\)` needs the validation to have a"):
        pb.Validate(data=_tbl(10), history=history).row_count_match(
            count=pb.anomaly()
        ).interrogate()
    with pytest.raises(ValueError, match=r"uses `anomaly\(\)` needs the earlier runs"):
        pb.Validate(data=_tbl(10), tbl_name="orders").row_count_match(
            count=pb.anomaly()
        ).interrogate()


@pytest.mark.parametrize(
    "method, kwargs, match",
    [
        ("col_sum_ge", {"columns": "amount"}, r"can't be the `value=` of col_sum_ge\(\)"),
        ("col_avg_le", {"columns": "amount"}, r"can't be the `value=` of col_avg_le\(\)"),
        ("col_sum_eq", {"columns": "amount", "tol": 0.1}, "`tol=` can't be used"),
        ("col_sum_eq", {"columns": "amount", "tol": (0, 1)}, "`tol=` can't be used"),
        ("col_pct_null", {"columns": "note", "tol": 0.1}, "`tol=` can't be used"),
        ("row_count_match", {"tol": 5}, "`tol=` can't be used"),
        ("row_count_match", {"inverse": True}, "`inverse=True` can't be used"),
        ("col_count_match", {"inverse": True}, "`inverse=True` can't be used"),
    ],
)
def test_anomaly_definition_errors(method, kwargs, match):
    arg = {"col_pct_null": "p", "row_count_match": "count", "col_count_match": "count"}.get(
        method, "value"
    )
    with pytest.raises(ValueError, match=match):
        getattr(pb.Validate(data=_tbl(10)), method)(**{arg: pb.anomaly()}, **kwargs)


def test_anomaly_allows_zero_tolerance():
    pb.Validate(data=_tbl(10)).col_sum_eq(columns="amount", value=pb.anomaly(), tol=(0, 0))
    pb.Validate(data=_tbl(10)).row_count_match(count=pb.anomaly(), tol=0)


@pytest.mark.parametrize(
    "method, kwargs",
    [
        ("col_vals_gt", {"columns": "amount", "value": pb.anomaly()}),
        ("col_vals_between", {"columns": "amount", "left": pb.anomaly(), "right": 5}),
    ],
)
def test_anomaly_rejected_in_row_wise_comparisons(method, kwargs):
    with pytest.raises(TypeError, match=r"can't be an `anomaly\(\)` in a row-wise comparison"):
        getattr(pb.Validate(data=_tbl(10)), method)(**kwargs)


# ---------------------------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------------------------


def test_values_text_and_notes_in_validation_report(history):
    validation = (
        pb.Validate(data=_tbl(82, n_null=1), tbl_name="orders", history=history)
        .row_count_match(count=pb.anomaly())
        .col_pct_null(columns="note", p=pb.anomaly(method="iqr", k=2))
        .col_sum_eq(columns="amount", value=pb.anomaly(method="zscore"))
        .row_count_match(count=pb.anomaly(window=None, min_runs=11))
        .interrogate()
    )
    html = validation.get_tabular_report().as_raw_html()
    assert "92 – 109 (normal range)" in html
    assert "anomaly(window=None, min_runs=11)" in html
    assert (
        "Normal range: the median ± 3 × the scaled MAD of the runs from 2026-01-01 to "
        "2026-01-10 (n = 10)."
    ) in html
    assert "Normal range: the quartiles ± 2 × the IQR of the runs" in html
    assert "Normal range: the mean ± 3 × the standard deviation of the runs" in html
    assert "No normal range yet" in html
    # There's no tolerance to show for a fraction of nulls with a normal range
    assert "tol" not in html.split("(normal range)")[1].split("</td>")[0]


def test_values_text_is_localized(history):
    validation = (
        pb.Validate(data=_tbl(82), tbl_name="orders", history=history, lang="de", locale="de")
        .col_sum_eq(columns="amount", value=pb.anomaly())
        .interrogate()
    )
    html = validation.get_tabular_report().as_raw_html()
    assert "(Normalbereich)" in html
    assert "1.832,09 – 2.187,91" in html
    assert "Normalbereich: der Median ± 3 × die skalierte MAD" in html


def test_anomaly_range_text():
    baseline = {"lower": 1832.088, "upper": 2187.912}
    assert _anomaly_range_text(baseline, locale="en") == "1,832.09 – 2,187.91"
    assert _anomaly_range_text(baseline, locale="de") == "1.832,09 – 2.187,91"
    baseline = {"lower": 0, "upper": 0.05125}
    assert _anomaly_range_text(baseline, locale="en", percent=True) == "0% – 5.125%"


def test_anomaly_note_variants():
    runs = [
        {"time_end": datetime.datetime(2026, 1, day, 2, tzinfo=UTC).isoformat(), "measure": 1}
        for day in (1, 2)
    ]
    base = {"value": 1, "lower": 0, "upper": 2, "window": 30, "min_runs": 1, "runs": runs}
    for method, k, text in [
        ("mad", 3, "the median ± 3 × the scaled MAD"),
        ("iqr", 1.5, "the quartiles ± 1.5 × the IQR"),
        ("zscore", 2.25, "the mean ± 2.25 × the standard deviation"),
    ]:
        note = _create_baseline_note({**base, "method": method, "k": k}, lang="en")[1]
        assert note == f"Normal range: {text} of the runs from 2026-01-01 to 2026-01-02 (n = 2)."

    none = {"value": None, "method": "mad", "k": 3, "min_runs": 5, "n_found": 2, "runs": runs}
    assert _create_baseline_note(none, lang="en")[1] == (
        "No normal range yet: too few earlier runs to find one from (found: 2, needed: 5), so "
        "this step passed."
    )


def test_autobriefs_and_failure_texts(history):
    validation = (
        pb.Validate(data=_tbl(82), tbl_name="orders", history=history, brief=True, thresholds=(1,))
        .row_count_match(count=pb.anomaly())
        .col_count_match(count=pb.anomaly())
        .col_pct_null(columns="note", p=pb.anomaly())
        .col_sum_eq(columns="amount", value=pb.anomaly())
        .row_count_match(count=pb.anomaly(min_runs=11, window=None))
        .interrogate()
    )
    steps = validation.validation_info
    assert steps[0].autobrief == (
        "Expect that the row count is in the normal range of earlier runs (92 – 109)."
    )
    assert steps[0].failure_text == (
        "The row count was outside the normal range of earlier runs (92 – 109)."
    )
    assert steps[1].autobrief == (
        "Expect that the column count is in the normal range of earlier runs (2 – 2)."
    )
    assert steps[2].autobrief.startswith(
        "Expect that the percentage of Null values in `note` is in the normal range of earlier "
        "runs (0% – "
    )
    assert steps[3].autobrief == (
        "Expect that SUM(`amount`) is in the normal range of earlier runs (1,832.09 – 2,187.91)."
    )
    assert steps[3].failure_text == (
        "SUM(`amount`) was outside the normal range of earlier runs (1,832.09 – 2,187.91)."
    )
    assert steps[4].autobrief == (
        "Expect that the row count is in the normal range of earlier runs "
        "(anomaly(window=None, min_runs=11))."
    )


def test_step_reports(history):
    validation = (
        pb.Validate(data=_tbl(82, n_null=2), tbl_name="orders", history=history)
        .row_count_match(count=pb.anomaly())
        .col_count_match(count=pb.anomaly(method="zscore"))
        .col_pct_null(columns="note", p=pb.anomaly())
        .col_sum_eq(columns="amount", value=pb.anomaly())
        .row_count_match(count=pb.anomaly(min_runs=11, window=None))
        .col_avg_eq(columns="amount", value=pb.anomaly(min_runs=11, window=None))
        .interrogate()
    )
    reports = [validation.get_step_report(i=i).as_raw_html() for i in range(1, 7)]

    assert "92 &le; ROWS &le; 109" in reports[0]
    assert "NORMAL RANGE" in reports[0] and "MEDIAN" in reports[0]
    assert "92 – 109" in reports[0]
    assert "-10" in reports[0]
    assert "Normal range: the median ± 3 × the scaled MAD" in reports[0]
    assert "2026-01-10: <strong>100</strong>" in reports[0]
    assert "2 &le; COLUMNS &le; 2" in reports[1]
    assert "MEAN" in reports[1]
    assert "PCT_NULL(note)" in reports[2] and "NULLS" in reports[2]
    assert "2.439%" in reports[2]
    assert "1,832.09 &le; SUM(amount) &le; 2,187.91" in reports[3]
    assert "-192.088" in reports[3]
    assert "ROWS IN anomaly(window=None, min_runs=11)" in reports[4]
    assert "No normal range yet" in reports[4]
    assert "AVG(amount) IN anomaly(window=None, min_runs=11)" in reports[5]


def test_step_report_in_range_has_no_difference(history):
    validation = _interrogate(history, n_rows=100, row_count_match={"count": pb.anomaly()})
    report = validation.get_step_report(i=1).as_raw_html()
    assert "The table satisfies the condition" in report


# ---------------------------------------------------------------------------------------------
# Results files, code, YAML, and step keys
# ---------------------------------------------------------------------------------------------


def test_results_file_round_trip(tmp_path, history):
    validation = (
        pb.Validate(data=_tbl(82), tbl_name="orders", history=history)
        .row_count_match(count=pb.anomaly(method="iqr", k=2, window=8))
        .col_count_match(count=pb.anomaly(min_runs=11, window=None))
        .interrogate()
    )
    pb.write_results(validation, filename="run", path=tmp_path)

    record = json.loads((tmp_path / "run.json").read_text())
    steps = record["steps"]
    assert steps[0]["values"]["count"] == {
        "$type": "anomaly",
        "window": 8,
        "method": "iqr",
        "k": 2,
        "min_runs": 5,
    }
    assert steps[0]["baseline"]["lower"] == _step(validation).baseline["lower"]
    assert steps[0]["baseline"]["method"] == "iqr"
    assert steps[1]["baseline"]["value"] is None

    read_back = pb.read_results(tmp_path / "run.json")
    assert _step(read_back).values["count"] == pb.anomaly(method="iqr", k=2, window=8)
    assert _step(read_back, 2).values["count"] == pb.anomaly(min_runs=11, window=None)
    assert _step(read_back).baseline == _step(validation).baseline
    html = read_back.get_tabular_report().as_raw_html()
    assert "(normal range)" in html
    assert "Normal range: the quartiles ± 2 × the IQR" in html

    # The results of a run with an anomaly check are the history of the next run
    later = (
        pb.Validate(data=_tbl(82), tbl_name="orders", history=tmp_path)
        .row_count_match(count=pb.anomaly(min_runs=1))
        .interrogate()
    )
    assert _step(later).baseline["runs"][-1]["measure"] == 82


def test_to_code_and_to_yaml(tmp_path):
    validation = (
        pb.Validate(data=_tbl(10), tbl_name="small_table", history="results/")
        .row_count_match(count=pb.anomaly(method="iqr", k=2))
        .col_count_match(count=pb.anomaly())
        .col_pct_null(columns="c", p=pb.anomaly(window=7, min_runs=2))
        .col_sum_eq(columns="a", value=pb.anomaly(window=None))
    )

    code = validation.to_code()
    assert '.row_count_match(count=pb.anomaly(method="iqr", k=2))' in code
    assert ".col_count_match(count=pb.anomaly())" in code
    assert '.col_pct_null(columns="c", p=pb.anomaly(window=7, min_runs=2))' in code
    assert '.col_sum_eq(columns="a", value=pb.anomaly(window=None))' in code

    yaml_text = validation.to_yaml()
    assert 'count: pb.anomaly(method="iqr", k=2)' in yaml_text
    assert "p: pb.anomaly(window=7, min_runs=2)" in yaml_text
    assert "value: pb.anomaly(window=None)" in yaml_text

    python = pb.yaml_to_python(yaml_text)
    assert '.row_count_match(count=pb.anomaly(method="iqr", k=2))' in python

    # The YAML runs as is (the history directory doesn't exist yet), and has the same steps
    run = pb.yaml_interrogate(yaml_text.replace("results/", str(tmp_path / "results")))
    assert run.all_passed()
    assert [step.values["count"] for step in run.validation_info[:2]] == [
        pb.anomaly(method="iqr", k=2),
        pb.anomaly(),
    ]
    assert run.validation_info[2].values["p"] == pb.anomaly(window=7, min_runs=2)
    assert run.validation_info[3].values["value"] == pb.anomaly(window=None)


def test_yaml_anomaly_is_declarative(tmp_path):
    for day, n_rows in enumerate(COUNTS, start=1):
        pb.write_results(_run(n_rows, day=day), filename=f"run_{day}", path=tmp_path)
    yaml_text = f"""
tbl: small_table
tbl_name: orders
history: {tmp_path}
steps:
  - row_count_match:
      count: pb.anomaly(k=1)
  - col_sum_eq:
      columns: a
      value:
        python: pb.anomaly(method="zscore")
"""
    validation = pb.yaml_interrogate(yaml_text)
    assert _step(validation, 1).values["count"] == pb.anomaly(k=1)
    assert _step(validation, 1).baseline["lower"] == 98
    # `small_table` has 13 rows
    assert not _step(validation, 1).all_passed
    assert _step(validation, 2).values["value"] == pb.anomaly(method="zscore")


def test_yaml_anomaly_string_is_only_read_where_an_anomaly_can_be():
    yaml_text = """
tbl: small_table
steps:
  - col_vals_eq:
      columns: f
      value: pb.anomaly()
"""
    validation = pb.yaml_interrogate(yaml_text)
    assert _step(validation).values == "pb.anomaly()"


def test_step_keys(history):
    def keys(count):
        validation = pb.Validate(data=_tbl(10), tbl_name="orders", history=history)
        validation.row_count_match(count=count).interrogate()
        return _step(validation).sha1, _step(validation).measure_key

    fixed_key, fixed_measure = keys(100)
    anomaly_key, anomaly_measure = keys(pb.anomaly())
    iqr_key, _ = keys(pb.anomaly(method="iqr"))
    baseline_key, _ = keys(pb.baseline())

    assert anomaly_key == keys(pb.anomaly())[0]
    assert len({fixed_key, anomaly_key, iqr_key, baseline_key}) == 4
    assert fixed_measure == anomaly_measure


def test_steps_collection(history):
    steps = (
        pb.Steps()
        .row_count_match(count=pb.anomaly())
        .col_count_match(count=pb.anomaly())
        .col_pct_null(columns="note", p=pb.anomaly())
    )
    validation = (
        pb.Validate(data=_tbl(100, n_null=1), tbl_name="orders", history=history)
        .add_steps(steps)
        .interrogate()
    )
    assert [(step.baseline["lower"], step.all_passed) for step in validation.validation_info] == [
        (92, True),
        (2, True),
        (0, True),
    ]


# ---------------------------------------------------------------------------------------------
# Translations
# ---------------------------------------------------------------------------------------------


EXPECT_FAIL_KEYS = [
    f"{kind}_anomaly_{type_}_text"
    for kind in ("row_count_match", "col_count_match", "col_pct_null", "agg")
    for type_ in ("expectation", "failure")
]


def test_translations_are_complete():
    languages = set(NOTES_TEXT["step_set_inactive"])
    note_keys = [f"anomaly_note_{method}" for method in ("mad", "iqr", "zscore", "none")]
    for key in note_keys:
        assert set(NOTES_TEXT[key]) == languages, key
    for key in EXPECT_FAIL_KEYS:
        assert set(EXPECT_FAIL_TEXT[key]) == languages, key
    assert set(VALIDATION_REPORT_TEXT["anomaly_label"]) == languages

    fields = {
        "anomaly_note_none": ["{n}", "{min_runs}"],
        **{key: ["{k}", "{first}", "{last}", "{n}"] for key in note_keys[:3]},
    }
    for key, placeholders in fields.items():
        for lang, text in NOTES_TEXT[key].items():
            for placeholder in placeholders:
                assert placeholder in text, (key, lang, placeholder)
            # The templates take no other fields
            text.format(k=1, first="a", last="b", n=1, min_runs=1)
    for key in EXPECT_FAIL_KEYS:
        needed = ["{range_text}"]
        if key.startswith("col_pct_null"):
            needed.append("{column_text}")
        if key.startswith("agg"):
            needed.append("{agg_text}")
        for lang, text in EXPECT_FAIL_TEXT[key].items():
            for placeholder in needed:
                assert placeholder in text, (key, lang, placeholder)
            text.format(range_text="r", column_text="c", agg_text="a")


@pytest.mark.parametrize("lang", sorted(VALIDATION_REPORT_TEXT["anomaly_label"]))
def test_report_in_every_language(history, lang):
    validation = (
        pb.Validate(data=_tbl(82), tbl_name="orders", history=history, lang=lang, brief=True)
        .row_count_match(count=pb.anomaly())
        .col_pct_null(columns="note", p=pb.anomaly(method="iqr"))
        .col_sum_eq(columns="amount", value=pb.anomaly(method="zscore"))
        .row_count_match(count=pb.anomaly(min_runs=11, window=None))
        .interrogate()
    )
    html = validation.get_tabular_report().as_raw_html()
    assert VALIDATION_REPORT_TEXT["anomaly_label"][lang] in html
    briefs = [step.autobrief for step in validation.validation_info]
    assert briefs[0] == EXPECT_FAIL_TEXT["row_count_match_anomaly_expectation_text"][lang].format(
        range_text="92 – 109"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(1, 5):
            validation.get_step_report(i=i)
