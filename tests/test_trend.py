import datetime
import json

import polars as pl
import pytest

import pointblank as pb
from pointblank._baseline import _trend_levels_reached
from pointblank._constants_translations import NOTES_TEXT
from pointblank.thresholds import Thresholds, Trend, _normalize_thresholds_creation
from pointblank.validate import (
    _create_local_threshold_note_text,
    _create_trend_note,
    _thresholds_as_dict,
)

UTC = datetime.timezone.utc

# The numbers of missing emails (of 500 rows) in a week of earlier runs: a median of 5 (1%), a mean
# of 36/7, a lowest of 4, and a highest of 7, with 4 in the last run
MISSING = [5, 4, 6, 5, 5, 7, 4]


def _tbl(n_missing, n_rows=500):
    return pl.DataFrame({"email": [None] * n_missing + ["a@example.com"] * (n_rows - n_missing)})


def _run(n_missing, day, tbl_name="orders", **step_kwargs):
    validation = (
        pb.Validate(data=_tbl(n_missing), tbl_name=tbl_name)
        .col_vals_not_null(columns="email", **step_kwargs)
        .interrogate()
    )
    validation.time_end = datetime.datetime(2026, 1, day, 2, 0, tzinfo=UTC)
    return validation


@pytest.fixture
def history():
    return pb.MultiValidate(*[_run(n, day=day) for day, n in enumerate(MISSING, start=1)])


def _interrogate(history, n_missing=20, thresholds=None, step_thresholds=None, tbl_name="orders"):
    return (
        pb.Validate(data=_tbl(n_missing), tbl_name=tbl_name, history=history, thresholds=thresholds)
        .col_vals_not_null(columns="email", thresholds=step_thresholds)
        .interrogate()
    )


def _step(validation, i=1):
    return validation.validation_info[i - 1]


# ---------------------------------------------------------------------------------------------
# `trend()` and `Thresholds(trend=)`
# ---------------------------------------------------------------------------------------------


def test_trend_defaults_and_repr():
    trend = pb.trend(warning=0.02)
    assert isinstance(trend, Trend)
    assert (trend.stat, trend.window, trend.min_runs) == ("median", 7, 3)
    assert repr(trend) == "trend(warning=0.02)"
    assert trend._to_code() == "pb.trend(warning=0.02)"

    trend = pb.trend(error=0.05, critical=0.1, stat="last", window=None, min_runs=1)
    assert repr(trend) == ("trend(error=0.05, critical=0.1, stat='last', window=None, min_runs=1)")
    assert trend._to_code() == (
        'pb.trend(error=0.05, critical=0.1, stat="last", window=None, min_runs=1)'
    )


def test_trend_keeps_plain_floats():
    import numpy as np

    trend = pb.trend(warning=np.float64(0.02))
    assert type(trend.warning) is float


@pytest.mark.parametrize("rise", [0, -0.1, 1.5, True, "0.02", float("nan")])
def test_trend_rejects_bad_rises(rise):
    with pytest.raises(ValueError, match="`warning=` must be a rise"):
        pb.trend(warning=rise)


def test_trend_rejects_bad_arguments():
    with pytest.raises(ValueError, match="needs a rise for at least one level"):
        pb.trend()
    with pytest.raises(ValueError, match="`stat=` must be one of"):
        pb.trend(warning=0.02, stat="mode")
    with pytest.raises(ValueError, match="`window=` must be a positive integer"):
        pb.trend(warning=0.02, window=0)
    with pytest.raises(ValueError, match="`min_runs=` must be a positive integer"):
        pb.trend(warning=0.02, min_runs=True)
    with pytest.raises(ValueError, match="can't be more than `window=`"):
        pb.trend(warning=0.02, window=3, min_runs=4)


def test_thresholds_trend():
    thresholds = pb.Thresholds(warning=0.05, trend=pb.trend(warning=0.02))
    assert thresholds._trend() == pb.trend(warning=0.02)
    assert repr(thresholds) == (
        "Thresholds(warning=0.05, error=None, critical=None, trend=trend(warning=0.02))"
    )
    # The repr of thresholds without a trend is as before
    assert repr(pb.Thresholds(warning=1)) == "Thresholds(warning=1, error=None, critical=None)"

    # A dict of the arguments of `trend()` is turned into a `Trend`
    assert pb.Thresholds(trend={"warning": 0.02, "stat": "mean"})._trend() == pb.trend(
        warning=0.02, stat="mean"
    )
    assert pb.Thresholds(warning=0.05, trend={"warning": 0.02}) == thresholds
    assert pb.Thresholds(warning=0.05) != thresholds

    with pytest.raises(ValueError, match="Invalid keys in the trend dictionary: rise"):
        pb.Thresholds(trend={"rise": 0.02})
    with pytest.raises(TypeError, match="must be made with `pb.trend\\(\\)`"):
        pb.Thresholds(trend=0.02)


def test_thresholds_dict_with_trend():
    thresholds = _normalize_thresholds_creation({"warning": 0.05, "trend": {"error": 0.1}})
    assert thresholds == pb.Thresholds(warning=0.05, trend=pb.trend(error=0.1))

    validation = pb.Validate(data=_tbl(0), thresholds={"warning": 0.05, "trend": {"warning": 0.02}})
    assert validation.thresholds == pb.Thresholds(warning=0.05, trend=pb.trend(warning=0.02))


def test_trend_levels_reached():
    trend = pb.trend(warning=0.02, error=0.05)
    assert _trend_levels_reached(trend, f_failed=0.04, usual=0.01) == ["warning"]
    assert _trend_levels_reached(trend, f_failed=0.07, usual=0.01) == ["warning", "error"]
    assert _trend_levels_reached(trend, f_failed=0.02, usual=0.01) == []
    # A rise of exactly the level's amount reaches it, despite the rounding of floats
    assert _trend_levels_reached(trend, f_failed=0.03, usual=0.01) == ["warning"]
    # A fall never reaches a level
    assert _trend_levels_reached(trend, f_failed=0.0, usual=0.5) == []


# ---------------------------------------------------------------------------------------------
# Interrogation
# ---------------------------------------------------------------------------------------------


def test_rise_reaches_level_below_fixed_threshold(history):
    validation = _interrogate(
        history,
        thresholds=pb.Thresholds(warning=0.05, error=0.10, trend=pb.trend(warning=0.02)),
    )
    step = _step(validation)

    # 4% failing is below the fixed warning threshold, but 3 points above the median (1%)
    assert step.f_failed == pytest.approx(0.04)
    assert step.warning is True
    assert step.error is False
    assert step.critical is None

    assert step.trend["value"] == pytest.approx(0.01)
    assert step.trend["stat"] == "median"
    assert step.trend["n_found"] == 7
    assert len(step.trend["runs"]) == 7
    assert step.trend["runs"][0]["time_end"].startswith("2026-01-01")
    assert step.trend["runs"][-1]["f_failed"] == pytest.approx(0.008)
    assert step.trend["reached"] == ["warning"]

    note = step.notes["trend"]["text"]
    assert note == (
        "Trend: the fraction of failing test units rose from 1% to 4%. Baseline: the median of "
        "the runs from 2026-01-01 to 2026-01-07 (n = 7)."
    )


def test_small_rise_reaches_no_level(history):
    validation = _interrogate(
        history, n_missing=8, thresholds=pb.Thresholds(trend=pb.trend(warning=0.02))
    )
    step = _step(validation)

    # 1.6% failing is 0.6 points above the median
    assert step.warning is False
    assert step.error is None
    assert step.trend["reached"] == []
    assert "trend" not in (step.notes or {})


def test_fixed_threshold_still_applies(history):
    validation = _interrogate(
        history, n_missing=40, thresholds=pb.Thresholds(warning=0.05, trend=pb.trend(error=0.1))
    )
    step = _step(validation)

    # 8% failing reaches the fixed warning threshold; the 7-point rise is less than the error rise
    assert step.warning is True
    assert step.error is False
    assert step.trend["reached"] == []


@pytest.mark.parametrize(
    "stat, usual",
    [("last", 0.008), ("mean", 36 / 7 / 500), ("min", 0.008), ("max", 0.014), ("median", 0.01)],
)
def test_trend_stats(history, stat, usual):
    validation = _interrogate(
        history, thresholds=pb.Thresholds(trend=pb.trend(warning=0.02, stat=stat))
    )
    step = _step(validation)
    assert step.trend["value"] == pytest.approx(usual)
    assert len(step.trend["runs"]) == (1 if stat == "last" else 7)


def test_trend_note_for_last_run(history):
    validation = _interrogate(
        history, thresholds=pb.Thresholds(trend=pb.trend(warning=0.02, stat="last"))
    )
    assert _step(validation).notes["trend"]["text"] == (
        "Trend: the fraction of failing test units rose from 0.8% to 4%. Baseline: the value of "
        "the last run (2026-01-07 02:00 UTC)."
    )


def test_trend_window(history):
    validation = _interrogate(
        history, thresholds=pb.Thresholds(trend=pb.trend(warning=0.02, stat="max", window=3))
    )
    step = _step(validation)
    # The last three runs had 5, 7, and 4 missing
    assert step.trend["value"] == pytest.approx(0.014)
    assert step.trend["n_found"] == 3

    validation = _interrogate(
        history, thresholds=pb.Thresholds(trend=pb.trend(warning=0.02, window=None))
    )
    assert _step(validation).trend["n_found"] == 7


def test_too_few_runs_uses_fixed_thresholds_only():
    history = pb.MultiValidate(_run(5, day=1), _run(4, day=2))
    validation = _interrogate(
        history, thresholds=pb.Thresholds(warning=0.05, trend=pb.trend(warning=0.02, error=0.03))
    )
    step = _step(validation)

    assert step.trend["value"] is None
    assert step.trend["n_found"] == 2
    assert step.warning is False
    # A level that has only a rise isn't set when there's no usual fraction to compare with
    assert step.error is None
    assert "trend" not in (step.notes or {})

    validation = _interrogate(
        history, thresholds=pb.Thresholds(trend=pb.trend(warning=0.02, min_runs=2))
    )
    assert _step(validation).warning is True


def test_empty_history_is_no_trend(tmp_path):
    validation = _interrogate(
        tmp_path / "results", thresholds=pb.Thresholds(trend=pb.trend(warning=0.02))
    )
    step = _step(validation)
    assert step.trend["value"] is None
    assert step.trend["n_found"] == 0
    assert step.warning is None


def test_step_thresholds_with_trend(history):
    validation = _interrogate(
        history,
        thresholds=pb.Thresholds(warning=0.5),
        step_thresholds=pb.Thresholds(trend=pb.trend(error=0.02)),
    )
    step = _step(validation)
    assert step.error is True
    assert step.warning is None
    assert "local_thresholds" in step.notes
    assert step.notes["local_thresholds"]["text"] == "Step-specific thresholds set: E: ↑0.02"


def test_trend_matches_steps_by_step_key(history):
    # The step key doesn't include the thresholds, so earlier runs with other thresholds count
    history = pb.MultiValidate(
        *[_run(n, day=day, thresholds=(0.9,)) for day, n in enumerate(MISSING, start=1)]
    )
    validation = _interrogate(history, thresholds=pb.Thresholds(trend=pb.trend(warning=0.02)))
    assert _step(validation).trend["n_found"] == 7

    # A step that checks something else has no history
    validation = (
        pb.Validate(
            data=_tbl(20).with_columns(other=pl.lit("x")),
            tbl_name="orders",
            history=history,
            thresholds=pb.Thresholds(trend=pb.trend(warning=0.02)),
        )
        .col_vals_not_null(columns="other")
        .interrogate()
    )
    assert _step(validation).trend["n_found"] == 0


def test_trend_uses_runs_of_the_same_table(history):
    validation = _interrogate(
        history, tbl_name="customers", thresholds=pb.Thresholds(trend=pb.trend(warning=0.02))
    )
    assert _step(validation).trend["n_found"] == 0


def test_trend_skips_runs_where_step_was_not_evaluated(history):
    broken = (
        pb.Validate(data=pl.DataFrame({"other": [1]}), tbl_name="orders")
        .col_vals_not_null(columns="email")
        .interrogate()
    )
    broken.time_end = datetime.datetime(2026, 1, 8, 2, 0, tzinfo=UTC)
    inactive = (
        pb.Validate(data=_tbl(100), tbl_name="orders")
        .col_vals_not_null(columns="email", active=False)
        .interrogate()
    )
    inactive.time_end = datetime.datetime(2026, 1, 9, 2, 0, tzinfo=UTC)
    validation = _interrogate(
        pb.MultiValidate(*history, broken, inactive),
        thresholds=pb.Thresholds(trend=pb.trend(warning=0.02, stat="last")),
    )
    step = _step(validation)
    assert step.trend["n_found"] == 7
    assert step.trend["value"] == pytest.approx(0.008)


def test_trend_with_baselines_reads_history_once(history, monkeypatch):
    import pointblank._baseline as baseline_module

    calls = []
    original = baseline_module._history_runs

    def counting(value):
        calls.append(value)
        return original(value)

    monkeypatch.setattr(baseline_module, "_history_runs", counting)
    validation = (
        pb.Validate(
            data=_tbl(20),
            tbl_name="orders",
            history=history,
            thresholds=pb.Thresholds(trend=pb.trend(warning=0.02)),
        )
        .col_vals_not_null(columns="email")
        .row_count_match(count=pb.baseline())
        .interrogate()
    )
    assert len(calls) == 1
    assert _step(validation).warning is True
    # The earlier runs have no row-count step, so neither step 2 nor its trend has a history
    assert _step(validation, 2).baseline["n_found"] == 0
    assert _step(validation, 2).trend["n_found"] == 0


def test_trend_needs_tbl_name_and_history(history):
    thresholds = pb.Thresholds(trend=pb.trend(warning=0.02))
    with pytest.raises(ValueError, match="a `trend\\(\\)` in its thresholds needs the validation"):
        pb.Validate(data=_tbl(1), history=history, thresholds=thresholds).col_vals_not_null(
            columns="email"
        ).interrogate()
    with pytest.raises(ValueError, match="needs the earlier runs of the validation"):
        pb.Validate(data=_tbl(1), tbl_name="orders", thresholds=thresholds).col_vals_not_null(
            columns="email"
        ).interrogate()


def test_trend_fires_actions(history):
    fired = []
    (
        pb.Validate(
            data=_tbl(20),
            tbl_name="orders",
            history=history,
            thresholds=pb.Thresholds(trend=pb.trend(warning=0.02)),
            actions=pb.Actions(warning=lambda: fired.append("warning")),
        )
        .col_vals_not_null(columns="email")
        .interrogate()
    )
    assert fired == ["warning"]


def test_trend_in_assert_below_threshold(history):
    validation = _interrogate(history, thresholds=pb.Thresholds(trend=pb.trend(warning=0.02)))
    with pytest.raises(AssertionError):
        validation.assert_below_threshold(level="warning")


def test_reinterrogation_clears_trend(history):
    validation = _interrogate(history, thresholds=pb.Thresholds(trend=pb.trend(warning=0.02)))
    validation.validation_info[0]._restore_plan()
    assert validation.validation_info[0].trend is None


# ---------------------------------------------------------------------------------------------
# Reports and notes
# ---------------------------------------------------------------------------------------------


def test_trend_note_translations():
    entry = NOTES_TEXT["trend_note"]
    assert set(entry) == set(NOTES_TEXT["baseline_note_last"])
    for text in entry.values():
        assert "{before}" in text and "{now}" in text

    trend = {
        "value": 0.01,
        "stat": "median",
        "runs": [
            {"time_end": "2026-01-01T02:00:00+00:00", "f_failed": 0.01},
            {"time_end": "2026-01-02T02:00:00+00:00", "f_failed": 0.01},
        ],
    }
    html, text = _create_trend_note(trend, f_failed=0.04, lang="fr")
    assert text.startswith("Tendance : la proportion d'unités de test en échec est passée de 1%")
    assert "Référence : la médiane des exécutions du 2026-01-01 au 2026-01-02 (n = 2)." in text
    assert "&#x27;" in html


def test_header_shows_rises(history):
    validation = _interrogate(
        history, thresholds=pb.Thresholds(warning=0.05, trend=pb.trend(warning=0.02, error=0.05))
    )
    html = validation.get_tabular_report().as_raw_html()
    assert ">0.05 &uarr;0.02<" in html
    assert ">&uarr;0.05<" in html


def test_local_threshold_note_text():
    thresholds = pb.Thresholds(warning=0.1, trend=pb.trend(warning=0.02, critical=0.25))
    assert _create_local_threshold_note_text(thresholds) == (
        "Step-specific thresholds set: W: 0.1 ↑0.02, C: ↑0.25"
    )


# ---------------------------------------------------------------------------------------------
# Results files, code, and YAML
# ---------------------------------------------------------------------------------------------


def test_results_file_keeps_trend(history, tmp_path):
    validation = _interrogate(
        history, thresholds=pb.Thresholds(warning=0.05, trend=pb.trend(warning=0.02, window=5))
    )
    pb.write_results(validation, filename="run", path=tmp_path)
    path = tmp_path / "run.json"
    record = json.loads(path.read_text())

    assert record["thresholds"]["trend"] == {"warning": 0.02, "window": 5}
    assert record["steps"][0]["thresholds"]["trend"] == {"warning": 0.02, "window": 5}
    assert record["steps"][0]["trend"]["reached"] == ["warning"]

    restored = pb.read_results(path)
    assert restored.thresholds == validation.thresholds
    step = _step(restored)
    assert step.thresholds == validation.thresholds
    assert step.trend["reached"] == ["warning"]
    assert step.warning is True
    assert "trend" in step.notes

    # The record of thresholds without a trend is as before
    plain = pb.Validate(data=_tbl(0), thresholds=(1,)).col_vals_not_null(columns="email")
    pb.write_results(plain.interrogate(), filename="plain", path=tmp_path)
    assert json.loads((tmp_path / "plain.json").read_text())["thresholds"] == {
        "warning": 1,
        "error": None,
        "critical": None,
    }


def test_results_files_as_history(history, tmp_path):
    for k, run in enumerate(history):
        pb.write_results(run, filename=f"run{k}", path=tmp_path)
    validation = _interrogate(tmp_path, thresholds=pb.Thresholds(trend=pb.trend(warning=0.02)))
    assert _step(validation).trend["n_found"] == 7
    assert _step(validation).warning is True


def test_thresholds_as_dict_and_code():
    thresholds = pb.Thresholds(warning=0.05, trend=pb.trend(warning=0.02, stat="mean"))
    assert _thresholds_as_dict(thresholds) == {
        "warning": 0.05,
        "trend": {"warning": 0.02, "stat": "mean"},
    }

    validation = pb.Validate(
        data=_tbl(0), tbl_name="orders", history="results/", thresholds=thresholds
    )
    validation.col_vals_not_null(
        columns="email", thresholds=pb.Thresholds(trend=pb.trend(error=0.1))
    )
    code = validation.to_code()
    assert (
        'thresholds=pb.Thresholds(warning=0.05, trend=pb.trend(warning=0.02, stat="mean"))' in code
    )
    assert "thresholds=pb.Thresholds(trend=pb.trend(error=0.1))" in code

    yaml_text = validation.to_yaml()
    assert "trend:\n    warning: 0.02\n    stat: mean" in yaml_text


def test_yaml_with_trend(history, tmp_path):
    for k, run in enumerate(history):
        pb.write_results(run, filename=f"run{k}", path=tmp_path)
    pl.DataFrame({"email": [None] * 20 + ["a@example.com"] * 480}).write_csv(
        tmp_path / "orders.csv"
    )
    yaml_text = f"""
tbl: {tmp_path / "orders.csv"}
tbl_name: orders
history: {tmp_path}
thresholds:
  warning: 0.05
  trend:
    warning: 0.02
steps:
  - col_vals_not_null:
      columns: email
      thresholds:
        trend: {{error: 0.02, stat: last}}
"""
    validation = pb.yaml_interrogate(yaml_text)
    assert validation.thresholds == pb.Thresholds(warning=0.05, trend=pb.trend(warning=0.02))
    step = _step(validation)
    assert step.thresholds == pb.Thresholds(trend=pb.trend(error=0.02, stat="last"))
    assert step.error is True

    code = pb.yaml_to_python(yaml_text)
    assert "thresholds=pb.Thresholds(warning=0.05, trend=pb.trend(warning=0.02))" in code
    assert 'thresholds=pb.Thresholds(trend=pb.trend(error=0.02, stat="last"))' in code


def test_yaml_trend_must_be_a_dict():
    from pointblank.yaml import YAMLValidationError, YAMLValidator

    config = {
        "tbl": "small_table",
        "steps": [{"rows_distinct": {}}],
        "thresholds": {"trend": 0.02},
    }
    with pytest.raises(YAMLValidationError, match="'trend' in 'thresholds' must be a dictionary"):
        YAMLValidator()._validate_schema(config)


def test_contract_keeps_trend():
    from pointblank.contract import _dict_to_thresholds, _thresholds_to_dict

    thresholds = pb.Thresholds(error=0.1, trend=pb.trend(warning=0.02))
    record = _thresholds_to_dict(thresholds)
    assert record == {"error": 0.1, "trend": {"warning": 0.02}}
    assert _dict_to_thresholds(record) == thresholds


def test_default_thresholds_unchanged():
    assert Thresholds() == pb.Thresholds(trend=None)
    assert _thresholds_as_dict(pb.Thresholds(warning=1)) == {"warning": 1}


def test_cli_level_is_set():
    from pointblank.cli import _level_is_set

    thresholds = pb.Thresholds(warning=0.05, trend=pb.trend(error=0.02))
    assert _level_is_set(thresholds, "warning")
    assert _level_is_set(thresholds, "error")
    assert not _level_is_set(thresholds, "critical")
    assert not _level_is_set(None, "warning")
