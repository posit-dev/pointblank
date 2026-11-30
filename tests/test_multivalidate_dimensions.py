import datetime
import re

import pandas as pd
import polars as pl
import pytest
from great_tables import GT

import pointblank as pb
from pointblank._constants import DIMENSION_COLORS, SEVERITY_LEVEL_COLORS
from pointblank.multivalidate import _score_change_html, _trend_svg


def _run(n_missing, n_negative, tbl_name="orders", label=None, lang=None, uniqueness=True):
    # A run with a completeness step (missing emails) and a validity step (negative amounts),
    # each with 100 test units, and a uniqueness step
    tbl = pl.DataFrame(
        {
            "id": range(100),
            "email": [None] * n_missing + ["a@example.com"] * (100 - n_missing),
            "amount": [-1.0] * n_negative + [20.0] * (100 - n_negative),
        }
    )
    validation = (
        pb.Validate(data=tbl, tbl_name=tbl_name, label=label, lang=lang)
        .col_vals_not_null(columns="email")
        .col_vals_gt(columns="amount", value=0)
    )
    if uniqueness:
        validation = validation.rows_distinct()
    return validation.interrogate()


def _set_times(runs):
    base = datetime.datetime(2026, 11, 23, 2, tzinfo=datetime.timezone.utc)
    for k, run in enumerate(runs):
        run.time_end = base + datetime.timedelta(days=k)
    return runs


@pytest.fixture
def week():
    # Five runs of `orders`; validity drops in the last one
    return _set_times([_run(1, 0), _run(2, 1), _run(1, 0), _run(2, 0), _run(1, 6)])


def _html(gt):
    return gt.as_raw_html()


def test_dimension_scores():
    runs = [
        _run(1, 0, label="first"),
        _run(3, 2, label="second"),
        _run(10, 0, tbl_name="customers", label="first", uniqueness=False),
    ]
    multi = pb.MultiValidate(*runs, order="given")

    # Over all runs, completeness passes 286 of 300 test units
    assert multi.get_dimension_scores() == {
        "completeness": 95.33,
        "validity": 99.33,
        "uniqueness": 100.0,
    }
    assert multi.get_dimension_scores(by="run") == {
        1: {"completeness": 99.0, "validity": 100.0, "uniqueness": 100.0},
        2: {"completeness": 97.0, "validity": 98.0, "uniqueness": 100.0},
        3: {"completeness": 90.0, "validity": 100.0},
    }
    assert multi.get_dimension_scores(by="tbl_name") == {
        "orders": {"completeness": 98.0, "validity": 99.0, "uniqueness": 100.0},
        "customers": {"completeness": 90.0, "validity": 100.0},
    }
    assert multi.get_dimension_scores(by="label")["first"] == {
        "completeness": 94.5,
        "validity": 100.0,
        "uniqueness": 100.0,
    }

    with pytest.raises(ValueError, match="`by=`"):
        multi.get_dimension_scores(by="column")


def test_dimension_scores_leave_out_runs_without_scores():
    empty = pb.Validate(data=pl.DataFrame({"a": [1]}), tbl_name="empty").interrogate()
    multi = pb.MultiValidate(_run(1, 0), empty, order="given")
    assert set(multi.get_dimension_scores(by="tbl_name")) == {"orders"}
    assert list(multi.get_dimension_scores(by="run")) == [1]
    assert pb.MultiValidate(empty).get_dimension_scores() == {}
    assert pb.MultiValidate().get_dimension_scores() == {}


def test_dimension_scores_with_a_custom_dimension_and_inactive_steps():
    tbl = pl.DataFrame({"a": [1, 2, -3, 4]})
    validation = (
        pb.Validate(data=tbl)
        .col_vals_gt(columns="a", value=0, dimension="business_rules")
        .col_vals_not_null(columns="a", active=False)
        .col_vals_gt(columns="b", value=0)
        .interrogate()
    )
    # The inactive step and the one that couldn't be evaluated have no score
    assert pb.MultiValidate(validation).get_dimension_scores() == {"business_rules": 75.0}


def test_dimensions_dataframe(week):
    multi = pb.MultiValidate(*week, order="given")
    df = multi.get_dataframe(shape="dimensions")

    assert df.columns == [
        "run",
        "tbl_name",
        "label",
        "time_end",
        "dimension",
        "n_passed",
        "n",
        "score",
    ]
    assert df.schema["run"] == pl.Int64
    assert df.schema["time_end"] == pl.Datetime("us", "UTC")
    assert df.schema["score"] == pl.Float64
    assert df.height == 15

    # The dimensions of each run are in the canonical order
    assert df["dimension"][:3].to_list() == ["completeness", "validity", "uniqueness"]
    assert df.filter(pl.col("dimension") == "validity")["score"].to_list() == [
        100.0,
        99.0,
        100.0,
        100.0,
        94.0,
    ]
    last = df.filter((pl.col("run") == 5) & (pl.col("dimension") == "validity"))
    assert last["n_passed"][0] == 94
    assert last["n"][0] == 100
    assert last["time_end"][0] == week[4].time_end

    # The scores match those of `get_dimension_scores(by="run")`
    by_run = multi.get_dimension_scores(by="run")
    for row in df.iter_rows(named=True):
        assert by_run[row["run"]][row["dimension"]] == row["score"]


def test_dimensions_dataframe_pandas_and_duckdb(week):
    multi = pb.MultiValidate(*week[:2], order="given")
    expected = multi.get_dataframe(shape="dimensions")

    frame = multi.get_dataframe(shape="dimensions", tbl_type="pandas")
    assert isinstance(frame, pd.DataFrame)
    assert list(frame.columns) == expected.columns
    assert str(frame["run"].dtype) == "int64"
    assert str(frame["score"].dtype) == "float64"
    assert str(frame["time_end"].dtype).startswith("datetime64")
    assert frame["score"].tolist() == expected["score"].to_list()

    tbl = multi.get_dataframe(shape="dimensions", tbl_type="duckdb")
    executed = tbl.to_pandas()
    assert list(executed.columns) == expected.columns
    assert executed["dimension"].tolist() == expected["dimension"].to_list()
    assert executed["score"].tolist() == expected["score"].to_list()


def test_dimensions_dataframe_with_a_custom_dimension_and_no_scores():
    tbl = pl.DataFrame({"a": [1, 2]})
    custom = (
        pb.Validate(data=tbl)
        .col_vals_gt(columns="a", value=0, dimension="business_rules")
        .col_vals_not_null(columns="a")
        .interrogate()
    )
    empty = pb.Validate(data=tbl).interrogate()
    df = pb.MultiValidate(custom, empty, order="given").get_dataframe(shape="dimensions")

    # Custom dimensions come after the canonical ones, and a run without scores has no rows
    assert df["dimension"].to_list() == ["completeness", "business_rules"]
    assert df["run"].to_list() == [1, 1]

    none = pb.MultiValidate(empty).get_dataframe(shape="dimensions", tbl_type="pandas")
    assert len(none) == 0
    assert list(none.columns)[-1] == "score"


def test_dataframe_shape_error_lists_dimensions(week):
    with pytest.raises(ValueError, match='"summary", or "dimensions"'):
        pb.MultiValidate(*week).get_dataframe(shape="scores")


def test_scorecard(week):
    multi = pb.MultiValidate(*week, order="given")
    gt = multi.get_scorecard()
    assert isinstance(gt, GT)
    html = _html(gt)

    assert "Dimension Scores &mdash; <code>orders</code>" in html
    # The health score of the latest run (296 of 300 test units passed)
    health = week[4].get_health_score()
    assert f">{health:g}%</span>" in html
    assert "2026-11-23 02:00:00 UTC &ndash; 2026-11-27 02:00:00 UTC" in html

    # A row for each dimension, in the canonical order
    for label in ("Completeness", "Validity", "Uniqueness"):
        assert f">{label}</span>" in html
    assert html.index(">Completeness<") < html.index(">Validity<") < html.index(">Uniqueness<")

    # The latest scores, their test units, and a trend of each
    assert ">94%</span>" in html
    assert "94 / 100" in html
    assert "100 / 100" in html
    assert html.count("<svg") == 3
    assert DIMENSION_COLORS["validity"] in html

    # Validity fell by 6 points from run 4 to run 5, and completeness rose by 1
    assert 'title="100% → 94% (4 → 5)"' in html
    assert 'title="98% → 99% (4 → 5)"' in html
    assert f"color: {SEVERITY_LEVEL_COLORS['critical']};" in html
    assert f"color: {SEVERITY_LEVEL_COLORS['green']};" in html
    assert "&#9660;</span>&nbsp;6<" in html
    assert "&#9650;</span>&nbsp;1<" in html
    # Uniqueness didn't change
    assert 'title="100% → 100% (4 → 5)"' in html


def test_scorecard_titles(week):
    multi = pb.MultiValidate(*week)
    assert "<code>orders</code>" in _html(multi.get_scorecard(title=":tbl_name:"))
    assert "Dimension Scores" not in _html(multi.get_scorecard(title=":tbl_name:"))
    assert "**" not in _html(multi.get_scorecard(title="**Weekly** check"))
    assert "<strong>Weekly</strong> check" in _html(multi.get_scorecard(title="**Weekly** check"))
    for title in (None, ":none:"):
        html = _html(multi.get_scorecard(title=title))
        assert "Dimension Scores" not in html
        # The health score is still in the header
        assert "Health Score" in html

    # Without a table name, the default title is just the scorecard's
    unnamed = pb.MultiValidate(
        pb.Validate(data=pl.DataFrame({"a": [1]})).col_vals_gt(columns="a", value=0).interrogate()
    )
    html = _html(unnamed.get_scorecard())
    assert "Dimension Scores" in html
    assert "<code>" not in html
    assert "Dimension Scores" in _html(unnamed.get_scorecard(title=":tbl_name:"))


def test_scorecard_of_several_tables(week):
    customers = _set_times([_run(5, 0, tbl_name="customers"), _run(9, 0, tbl_name="customers")])
    multi = pb.MultiValidate(*week, *customers, order="given")
    html = _html(multi.get_scorecard())

    # The title has no table name, and each table has a group of rows with its health score
    assert "Dimension Scores</" in html
    assert "<code>orders</code>" not in html
    orders_health = week[-1].get_health_score()
    customers_health = customers[-1].get_health_score()
    assert f"orders · Health Score: {orders_health:g}%" in html
    assert f"customers · Health Score: {customers_health:g}%" in html
    assert html.index("orders · Health") < html.index("customers · Health")
    assert html.count("<svg") == 6
    # The change of each table is from its own runs (6 and 7 are the runs of `customers`)
    assert 'title="95% → 91% (6 → 7)"' in html


def test_scorecard_when_the_latest_run_lacks_a_dimension():
    runs = _set_times([_run(1, 0), _run(2, 0), _run(3, 0, uniqueness=False)])
    html = _html(pb.MultiValidate(*runs, order="given").get_scorecard())

    # Uniqueness has its trend, but no score, test units, or change
    assert html.count("<svg") == 3
    assert html.count('<span style="color: #BBBBBB;">&mdash;</span>') == 2
    # Completeness and validity have a change, uniqueness doesn't
    assert len(re.findall(r"\(2 → 3\)", html)) == 2


def test_scorecard_change_skips_runs_without_the_dimension():
    runs = _set_times([_run(1, 0), _run(2, 0, uniqueness=False), _run(3, 0)])
    html = _html(pb.MultiValidate(*runs, order="given").get_scorecard())
    assert 'title="100% → 100% (1 → 3)"' in html
    assert 'title="98% → 97% (2 → 3)"' in html


def test_scorecard_of_a_single_run():
    html = _html(pb.MultiValidate(_run(1, 0)).get_scorecard())
    assert html.count("<svg") == 3
    assert "&#9650;" not in html
    assert "&#9660;" not in html
    assert " → " not in html


def test_scorecard_without_scores():
    empty = pb.Validate(data=pl.DataFrame({"a": [1]}), tbl_name="empty").interrogate()
    html = _html(pb.MultiValidate(empty).get_scorecard())
    assert "Dimension Scores" in html
    assert "<svg" not in html
    assert "no validation steps" in html.lower()

    with pytest.raises(ValueError, match="no validations"):
        pb.MultiValidate().get_scorecard()


def test_scorecard_languages(week):
    multi = pb.MultiValidate(*week)
    html = _html(multi.get_scorecard(lang="fr"))
    assert "Score de santé" in html
    assert ">Complétude</span>" in html
    assert "TENDANCE" in html.upper()

    # The language of the first run is the default
    french = pb.MultiValidate(_run(1, 0, lang="fr"), _run(2, 0, lang="fr"))
    assert "Score de santé" in _html(french.get_scorecard())

    with pytest.raises(ValueError):
        multi.get_scorecard(lang="xx")


def test_scorecard_right_to_left(week):
    customers = _set_times([_run(5, 0, tbl_name="customers"), _run(9, 0, tbl_name="customers")])
    multi = pb.MultiValidate(*week, *customers, order="given")
    gt = multi.get_scorecard(lang="ar")
    html = _html(gt)

    assert 'dir="rtl"' in html
    # The columns are in reverse order, and the trends go from right to left
    assert html.index("وحدات") < html.index("البُعد")
    assert 'transform="translate(96 0) scale(-1 1)"' in html
    # The labels of the groups are right-to-left text
    assert "⁧orders" in html


def test_scorecard_from_results_files(week, tmp_path):
    for k, run in enumerate(week):
        pb.write_results(run, filename=f"run{k}", path=tmp_path)
    multi = pb.MultiValidate.from_files(tmp_path)

    assert multi.get_dimension_scores(by="run") == pb.MultiValidate(*week).get_dimension_scores(
        by="run"
    )
    assert 'title="100% → 94% (4 → 5)"' in _html(multi.get_scorecard())


def test_trend_svg_color_and_scale():
    svg = _trend_svg(
        [("passed", 0.9), None, ("failed", 1.0)],
        first_shown=0,
        is_rtl=False,
        color="#123456",
        scale=(0.9, 1.0),
    )
    # Every point has the color, and the points are at the bottom and the top of the chart
    assert svg.count('fill="#123456"') == 2
    assert 'cy="26.0"' in svg
    assert 'cy="4.0"' in svg
    # The dashed lines are at the ends of the scale
    assert svg.count('stroke-dasharray="2 2"') == 2
    assert 'y1="26.0"' in svg and 'y1="4.0"' in svg


def test_score_change_html():
    assert _score_change_html(None) == ""
    up = _score_change_html((0, 98.5, 1, 99.25))
    assert "&#9650;</span>&nbsp;0.75<" in up
    assert 'title="98.5% → 99.25% (1 → 2)"' in up
    down = _score_change_html((2, 99.0, 5, 93.0))
    assert "&#9660;</span>&nbsp;6<" in down
    assert "(3 → 6)" in down
    same = _score_change_html((0, 100.0, 1, 100.0))
    assert ">=</span>" in same
    assert "#999999" in same
