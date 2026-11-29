import datetime
import re
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

import pointblank as pb
from pointblank._constants import REPORTING_LANGUAGES, SEVERITY_LEVEL_COLORS
from pointblank._constants_translations import VALIDATION_REPORT_TEXT
from pointblank.multivalidate import MultiValidateReport


def _run(a, tbl_name="readings", label=None, thresholds=None, lang=None, locale=None):
    return (
        pb.Validate(
            data=pl.DataFrame({"a": a}),
            tbl_name=tbl_name,
            label=label,
            thresholds=thresholds,
            lang=lang,
            locale=locale,
        )
        .col_vals_not_null(columns="a")
        .col_vals_gt(columns="a", value=0)
        .interrogate()
    )


def _set_time(validation, seconds):
    # Give a run a known end time (relative to a fixed moment)
    base = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    validation.time_end = base + datetime.timedelta(seconds=seconds)
    return validation


@pytest.fixture
def three_runs():
    # Passing, failing without a threshold level, and reaching the error level
    return [
        _run([1, 2, 3], label="Monday", thresholds=(1, 2, 3)),
        _run([4, -5, 6], label="Tuesday"),
        _run([7, None, -1], label="Wednesday", thresholds=(1, 2, 3)),
    ]


def test_runs_are_ordered_by_end_time():
    first = _set_time(_run([1]), 10)
    second = _set_time(_run([2]), 20)
    third = _set_time(_run([3]), 30)

    multi = pb.MultiValidate(third, first, second)
    assert list(multi) == [first, second, third]

    given = pb.MultiValidate(third, first, second, order="given")
    assert list(given) == [third, first, second]


def test_runs_ending_at_the_same_time_keep_their_order():
    runs = [_set_time(_run([k]), 10) for k in range(1, 4)]
    assert list(pb.MultiValidate(*runs)) == runs


def test_naive_end_times_are_taken_as_utc():
    aware = _set_time(_run([1]), 10)
    naive = _run([2])
    naive.time_end = datetime.datetime(2026, 1, 1, 0, 0, 5)

    multi = pb.MultiValidate(aware, naive)
    assert list(multi) == [naive, aware]
    assert "2026-01-01 00:00:05 UTC" in repr(multi)


def test_add_and_indexing():
    first = _set_time(_run([1]), 10)
    second = _set_time(_run([2]), 20)
    third = _set_time(_run([3]), 5)

    multi = pb.MultiValidate()
    assert len(multi) == 0
    assert multi.add(second, first) is multi
    multi.add(third)

    assert len(multi) == 3
    assert multi[0] is third
    assert multi[-1] is second
    assert multi[1:] == [first, second]

    given = pb.MultiValidate(second, order="given").add(third)
    assert list(given) == [second, third]


def test_pipeline_results_add_their_validations():
    pipeline = pb.Pipeline(
        source=pb.Contract(name="raw", steps=[pb.Step("col_vals_not_null", columns="a")]),
        target=pb.Contract(
            name="clean", direction="target", steps=[pb.Step("col_vals_gt", columns="b", value=0)]
        ),
    )
    result = pipeline.run(
        data=pl.DataFrame({"a": [1, 2]}), transform=lambda df: df.with_columns(b=df["a"])
    )
    other = _run([1])

    multi = pb.MultiValidate(result, other, order="given")
    assert list(multi) == [result.source_validation, result.target_validation, other]

    # A pipeline with only a source contract adds just its source validation
    source_only = pb.Pipeline(
        source=pb.Contract(name="raw", steps=[pb.Step("col_vals_not_null", columns="a")])
    ).run(data=pl.DataFrame({"a": [1, 2]}), transform=lambda df: df)
    assert list(pb.MultiValidate(source_only)) == [source_only.source_validation]


def test_invalid_inputs():
    with pytest.raises(TypeError, match="not a DataFrame object"):
        pb.MultiValidate(pl.DataFrame({"a": [1]}))

    not_interrogated = pb.Validate(data=pl.DataFrame({"a": [1]})).col_vals_gt(columns="a", value=0)
    with pytest.raises(ValueError, match="Only interrogated validations"):
        pb.MultiValidate(not_interrogated)

    with pytest.raises(ValueError, match="`order=`"):
        pb.MultiValidate(order="newest")


def test_repr(three_runs):
    text = repr(pb.MultiValidate(*three_runs, order="given"))
    lines = text.splitlines()

    assert lines[0] == "MultiValidate (3 validations)"
    assert lines[1].startswith("  1. readings, Monday  ")
    assert lines[1].endswith("2 steps  passed")
    assert lines[2].endswith("2 steps  failed")
    assert lines[3].endswith("2 steps  error")

    assert repr(pb.MultiValidate()) == "MultiValidate (0 validations)"

    one = _run([1], tbl_name=None)
    assert repr(pb.MultiValidate(one)).splitlines()[1].startswith("  1. (unnamed)  ")


def test_repr_html(three_runs):
    multi = pb.MultiValidate(*three_runs)
    assert multi._repr_html_() == multi.get_tabular_report().as_raw_html()

    # Without any runs, there's no report, so the notebook shows the text representation
    assert pb.MultiValidate()._repr_html_() == "<pre>MultiValidate (0 validations)</pre>"


def test_from_files(tmp_path):
    runs = {name: _run([1, -2], tbl_name=name) for name in ["b_table", "a_table", "c_table"]}
    for name, validation in runs.items():
        pb.write_file(validation, filename=name, path=tmp_path, quiet=True)
    (tmp_path / "notes.txt").write_text("not a validation")

    # A directory, a pattern, a list (with and without the extension), and a single file
    by_dir = pb.MultiValidate.from_files(tmp_path, order="given")
    assert [run.tbl_name for run in by_dir] == ["a_table", "b_table", "c_table"]

    by_pattern = pb.MultiValidate.from_files(str(tmp_path / "[ab]_*.pkl"), order="given")
    assert [run.tbl_name for run in by_pattern] == ["a_table", "b_table"]

    by_list = pb.MultiValidate.from_files(
        [tmp_path / "c_table.pkl", str(tmp_path / "a_table")], order="given"
    )
    assert [run.tbl_name for run in by_list] == ["c_table", "a_table"]

    single = pb.MultiValidate.from_files(str(tmp_path / "b_table.pkl"))
    assert [run.tbl_name for run in single] == ["b_table"]

    # By default, the runs are ordered by their end time (the order they were made in here)
    by_time = pb.MultiValidate.from_files(tmp_path)
    assert [run.tbl_name for run in by_time] == ["b_table", "a_table", "c_table"]

    # The tables weren't saved, but the reports and roll-ups only need the results
    assert all(run.data is None for run in by_time)
    assert not by_time.all_passed()
    assert "b_table" in by_time.get_tabular_report().as_raw_html()


def test_from_files_with_no_matches(tmp_path):
    with pytest.raises(FileNotFoundError, match="No validation files"):
        pb.MultiValidate.from_files(tmp_path)

    with pytest.raises(FileNotFoundError, match="No validation files"):
        pb.MultiValidate.from_files(str(tmp_path / "*.pkl"))


def test_report_sections_and_summary_lines(three_runs):
    report = pb.MultiValidate(*three_runs, order="given").get_tabular_report()
    assert isinstance(report, MultiValidateReport)

    html = report.as_raw_html()
    assert report._repr_html_() == html
    assert html.count("<details") == 3

    # The default title is in the language of the first run
    assert "Pointblank Validations" in html

    # Each report has its own ID
    assert 'id="pb_tbl_1"' in html and 'id="pb_tbl_2"' in html and 'id="pb_tbl_3"' in html
    assert 'id="pb_tbl"' not in html

    top, *sections = html.split("<details")

    # Status colors at the side of the sections: passed, failed below the thresholds, and the
    # error level
    green = SEVERITY_LEVEL_COLORS["green"]
    assert f"border-inline-start: 4px solid {green};" in sections[0]
    assert f"border-inline-start: 4px solid {green}66;" in sections[1]
    assert f"border-inline-start: 4px solid {SEVERITY_LEVEL_COLORS['error']};" in sections[2]
    assert f"background-color: {SEVERITY_LEVEL_COLORS['error']}; color: white" in sections[2]
    assert ">ERROR</span>" in sections[2]
    assert ">ERROR</span>" not in sections[0].split("</summary>")[0]

    # The column labels are in one row above the sections
    for caption in ["STEPS", "PASS", "FAIL", "Health Score"]:
        assert f">{caption}</span>" in top

    # The summary lines have the label, and the time, steps, passed, failed, health score, and
    # level, in columns
    summary = sections[2].split("</summary>")[0]
    assert "Wednesday" in summary
    assert _summary_cells(summary) == ["2026", "2", "0", "2", "50%", "ERROR"]
    assert _summary_cells(sections[0].split("</summary>")[0]) == ["2026", "2", "2", "0", "100%", ""]

    # A zero is grayed out, and a failing count is in bold
    assert re.search(r'color: #BBBBBB;">0</span>', summary)
    assert re.search(r'color: #333333; font-weight: 600;">2</span>', summary)

    # Every run's summary line has the same column widths
    widths = [re.findall(r"width: (\d+)px", section.split("</summary>")[0]) for section in sections]
    assert widths[0] == widths[1] == widths[2]

    # By default, the sections of runs with failing steps are open
    assert [section.startswith(" open") for section in sections] == [False, True, True]


def _summary_cells(summary):
    # The text of the cells at the end of a summary line (with just the year for the time)
    cells = re.findall(
        r'<div style="flex: none; box-sizing: border-box;[^"]*">(.*?)</div>', summary
    )
    text = [re.sub(r"<[^>]+>", "", cell) for cell in cells]
    return [text[0][:4], *text[1:]]


def test_report_overview(three_runs):
    multi = pb.MultiValidate(*three_runs, order="given")
    html = multi.get_tabular_report().as_raw_html()
    overview = html.split("<details")[0]

    # The number of runs and their health score (14 of the 18 test units passed)
    assert ">RUNS</div>" in overview and ">3</div>" in overview
    assert ">77.78%</span>" in overview

    # A block for each run, in its status color, linking to its section
    for k in range(1, 4):
        assert f'href="#pb-mv-run-{k}"' in overview
        assert f'id="pb-mv-run-{k}"' in html
    assert 'title="1. readings, Monday (PASS)"' in overview
    assert 'title="2. readings, Tuesday (FAIL)"' in overview
    assert 'title="3. readings, Wednesday (ERROR)"' in overview
    assert f'background-color: {SEVERITY_LEVEL_COLORS["error"]};"></a>' in overview

    # The times of the first and last runs, or one time if they ended at the same time
    _set_time(three_runs[0], 10)
    _set_time(three_runs[1], 20)
    _set_time(three_runs[2], 5)
    overview = multi.get_tabular_report().as_raw_html().split("<details")[0]
    assert "2026-01-01 00:00:05 UTC &ndash; 2026-01-01 00:00:20 UTC" in overview

    _set_time(three_runs[1], 10)
    _set_time(three_runs[2], 10)
    overview = multi.get_tabular_report().as_raw_html().split("<details")[0]
    assert "2026-01-01 00:00:10 UTC</span>" in overview
    assert "&ndash;" not in overview


def test_report_of_runs_without_steps():
    # Runs without steps have no health score, in the overview and in their summary lines
    empty = pb.Validate(data=pl.DataFrame({"a": [1]}), tbl_name="empty").interrogate()
    html = pb.MultiValidate(empty).get_tabular_report().as_raw_html()
    overview, section = html.split("<details")
    assert "&mdash;" in overview
    assert _summary_cells(section.split("</summary>")[0]) == ["2026", "0", "0", "0", "&mdash;", ""]


def test_report_expand(three_runs):
    multi = pb.MultiValidate(*three_runs, order="given")

    def opened(expand):
        html = multi.get_tabular_report(expand=expand).as_raw_html()
        return [section.startswith(" open") for section in html.split("<details")[1:]]

    assert opened("above_threshold") == [False, False, True]
    assert opened("all") == [True, True, True]
    assert opened("none") == [False, False, False]

    with pytest.raises(ValueError, match="`expand=`"):
        multi.get_tabular_report(expand="some")


def test_report_titles(three_runs):
    multi = pb.MultiValidate(*three_runs)

    no_title = multi.get_tabular_report(title=":none:").as_raw_html()
    assert "Pointblank Validations" not in no_title
    assert multi.get_tabular_report(title=None).as_raw_html() == no_title

    markdown = multi.get_tabular_report(title="Readings, **this week**")
    assert "<strong>this week</strong>" in markdown.as_raw_html()
    assert "<title>Readings, **this week**</title>" in markdown.as_raw_html(make_page=True)

    # With ":tbl_name:", there's no shared title, and each report has its table name as its title
    by_table = multi.get_tabular_report(title=":tbl_name:").as_raw_html()
    assert "Pointblank Validations" not in by_table
    assert by_table.count("<code>readings</code>") == 3
    assert "<title>Pointblank Validations</title>" in multi.get_tabular_report(
        title=":tbl_name:"
    ).as_raw_html(make_page=True)


def test_report_languages():
    runs = [_run([1], lang="de"), _run([-1], lang="fr", locale="de")]
    multi = pb.MultiValidate(*runs, order="given")

    # Each run's report is in its own language, and the title in that of the first run
    html = multi.get_tabular_report().as_raw_html()
    sections = html.split("<details")
    assert VALIDATION_REPORT_TEXT["pointblank_multi_validation_title_text"]["de"] in sections[0]
    assert VALIDATION_REPORT_TEXT["report_col_steps"]["de"] in sections[0]
    assert f">{VALIDATION_REPORT_TEXT['report_col_step']['de']}<" in sections[1]
    assert f">{VALIDATION_REPORT_TEXT['report_col_step']['fr']}<" in sections[2]

    # With `lang=`, every report is in that language, and the runs themselves aren't changed
    spanish = multi.get_tabular_report(lang="ES").as_raw_html()
    assert VALIDATION_REPORT_TEXT["pointblank_multi_validation_title_text"]["es"] in spanish
    assert spanish.count(f">{VALIDATION_REPORT_TEXT['report_col_step']['es']}<") == 2
    assert (runs[0].lang, runs[1].lang, runs[1].locale) == ("de", "fr", "de")

    # `locale=` alone keeps the languages of the runs
    multi.get_tabular_report(locale="en")
    assert runs[1].locale == "de"

    # A right-to-left language sets the direction of the title, the overview, the column
    # labels, and the sections
    arabic = multi.get_tabular_report(lang="ar").as_raw_html()
    assert arabic.count(' dir="rtl" ') == 5
    assert VALIDATION_REPORT_TEXT["report_col_runs"]["ar"] in arabic

    with pytest.raises(ValueError, match="reporting language"):
        multi.get_tabular_report(lang="xx")


@pytest.mark.parametrize("key", ["pointblank_multi_validation_title_text", "report_col_runs"])
def test_report_translations_are_complete(key):
    assert set(VALIDATION_REPORT_TEXT[key]) == set(REPORTING_LANGUAGES)


def test_report_table_badge_and_escaping():
    # A table type without a badge still shows the table name; names and labels are escaped
    validation = _run([1], tbl_name="<orders>", label="a & b")
    validation._report_tbl_type = lambda: None
    html = pb.MultiValidate(validation).get_tabular_report().as_raw_html()
    summary = html.split("<details")[1].split("</summary>")[0]
    assert "&lt;orders&gt;" in summary
    assert "a &amp; b" in summary

    # Without a table name or label, the line starts with the run number and the time
    unnamed = _run([1], tbl_name=None)
    summary = pb.MultiValidate(unnamed).get_tabular_report().as_raw_html().split("</summary>")[0]
    assert "UTC" in summary


def test_report_options_go_to_each_report(three_runs):
    multi = pb.MultiValidate(*three_runs)
    with_header = multi.get_tabular_report(expand="all").as_raw_html()
    without_header = multi.get_tabular_report(expand="all", incl_header=False).as_raw_html()

    assert with_header.count("gt_heading") > without_header.count("gt_heading")
    assert "Dimension Scores" not in with_header
    assert "Dimension Scores" in multi.get_tabular_report(incl_dimensions=True).as_raw_html()


def test_report_of_no_runs():
    with pytest.raises(ValueError, match="no validations"):
        pb.MultiValidate().get_tabular_report()


def test_write_html(tmp_path, three_runs):
    report = pb.MultiValidate(*three_runs).get_tabular_report()
    path = tmp_path / "report.html"
    report.write_html(path)

    text = path.read_text(encoding="utf-8")
    assert text.startswith("<!DOCTYPE html>")
    assert '<meta charset="utf-8">' in text
    assert report.as_raw_html() in text
    assert repr(report) == "MultiValidateReport('Pointblank Validations')"


def test_get_dataframe_polars(three_runs):
    multi = pb.MultiValidate(*three_runs, order="given")
    df = multi.get_dataframe()

    assert isinstance(df, pl.DataFrame)
    assert df.columns[:5] == ["run", "tbl_name", "label", "time_end", "step_key"]
    assert df.columns[5:] == three_runs[0].get_dataframe_report().columns
    assert df["step_key"].to_list() == [step.sha1 for step in three_runs[0].validation_info] * 3
    assert df["run"].to_list() == [1, 1, 2, 2, 3, 3]
    assert df["label"].to_list() == ["Monday"] * 2 + ["Tuesday"] * 2 + ["Wednesday"] * 2
    assert df["step_number"].to_list() == [1, 2] * 3
    assert df["failed_n"].to_list() == [0, 0, 0, 1, 1, 2]
    assert df.schema["time_end"] == pl.Datetime("us", "UTC")
    assert df["time_end"][0] == three_runs[0].time_end


def test_get_dataframe_pandas_and_duckdb(three_runs):
    multi = pb.MultiValidate(*three_runs, order="given")

    pandas_df = multi.get_dataframe(tbl_type="pandas")
    assert isinstance(pandas_df, pd.DataFrame)
    assert list(pandas_df.columns[:5]) == ["run", "tbl_name", "label", "time_end", "step_key"]
    assert pandas_df["run"].tolist() == [1, 1, 2, 2, 3, 3]
    assert pandas_df.index.tolist() == list(range(6))

    duckdb_df = multi.get_dataframe(tbl_type="duckdb").to_polars()
    assert duckdb_df.columns[:5] == ["run", "tbl_name", "label", "time_end", "step_key"]
    assert duckdb_df["run"].to_list() == [1, 1, 2, 2, 3, 3]
    assert duckdb_df["step_number"].to_list() == [1, 2] * 3

    one_run = pb.MultiValidate(three_runs[0]).get_dataframe(tbl_type="duckdb").to_polars()
    assert one_run.height == 2


def test_get_dataframe_errors(three_runs):
    with pytest.raises(ValueError, match="`tbl_type=`"):
        pb.MultiValidate(*three_runs).get_dataframe(tbl_type="arrow")

    with pytest.raises(ValueError, match="no validations"):
        pb.MultiValidate().get_dataframe()


def test_verdicts(three_runs):
    passing, failing, error_level = three_runs

    assert pb.MultiValidate(passing).all_passed()
    assert not pb.MultiValidate(passing, failing).all_passed()
    assert pb.MultiValidate().all_passed()

    multi = pb.MultiValidate(*three_runs)
    assert multi.above_threshold()
    assert multi.above_threshold(level="ERROR")
    assert not multi.above_threshold(level="critical")
    assert not pb.MultiValidate(passing, failing).above_threshold()

    with pytest.raises(ValueError, match="Invalid threshold level"):
        multi.above_threshold(level="severe")
    with pytest.raises(ValueError, match="Invalid threshold level"):
        pb.MultiValidate().above_threshold(level="severe")


def test_health_scores():
    runs = [
        _run([1, 2, 3, 4], tbl_name="orders", label="first"),
        _run([1, 2, 3, -4], tbl_name="orders", label="second"),
        _run([-1, 2], tbl_name="customers", label="first"),
    ]
    multi = pb.MultiValidate(*runs, order="given")

    # Of the 20 test units (two steps of each run), 18 passed
    assert multi.get_health_score() == 90.0
    assert multi.get_health_score(by="run") == {1: 100.0, 2: 87.5, 3: 75.0}
    assert multi.get_health_score(by="tbl_name") == {"orders": 93.75, "customers": 75.0}
    assert multi.get_health_score(by="label") == {"first": 91.67, "second": 87.5}

    with pytest.raises(ValueError, match="`by=`"):
        multi.get_health_score(by="column")

    # A run without steps has no score
    empty = pb.Validate(data=pl.DataFrame({"a": [1]}), tbl_name="empty").interrogate()
    scores = pb.MultiValidate(runs[0], empty).get_health_score(by="tbl_name")
    assert scores == {"orders": 100.0}


def test_assert_passing(three_runs):
    passing, failing, error_level = three_runs
    pb.MultiValidate(passing).assert_passing()

    with pytest.raises(AssertionError) as excinfo:
        pb.MultiValidate(*three_runs, order="given").assert_passing()

    assert str(excinfo.value) == (
        "The following assertions failed:\n"
        "Run 2 (readings, Tuesday):\n"
        "  - Step 2: Expect that values in `a` should be > `0`.\n"
        "Run 3 (readings, Wednesday):\n"
        "  - Step 1: Expect that all values in `a` should not be Null.\n"
        "  - Step 2: Expect that values in `a` should be > `0`."
    )

    failing_unnamed = _run([-1], tbl_name=None)
    with pytest.raises(AssertionError, match=r"\nRun 1:\n  - Step 2"):
        pb.MultiValidate(failing_unnamed).assert_passing()


def test_assert_below_threshold(three_runs):
    multi = pb.MultiValidate(*three_runs, order="given")
    multi.assert_below_threshold(level="critical")

    with pytest.raises(AssertionError) as excinfo:
        multi.assert_below_threshold(level="error")

    assert str(excinfo.value) == (
        "The following steps exceeded the error threshold level:\n"
        "Run 3 (readings, Wednesday):\n"
        "  - Step 2: Expect that values in `a` should be > `0`."
    )

    with pytest.raises(AssertionError, match="^Not good$"):
        multi.assert_below_threshold(message="Not good")

    with pytest.raises(ValueError, match="Invalid threshold level"):
        multi.assert_below_threshold(level="severe")


def test_exported():
    assert "MultiValidate" in pb.__all__
    assert pb.MultiValidate.__module__ == "pointblank.multivalidate"
    assert Path(pb.__file__).parent.joinpath("multivalidate.py").exists()
