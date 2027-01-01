import datetime
import re
from pathlib import Path

import pandas as pd
import polars as pl
import pytest
from great_tables import GT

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


def test_filter(tmp_path):
    runs = [
        _set_time(_run([1], tbl_name="orders", label="Monday"), 10),
        _set_time(_run([2], tbl_name="payments", label="Monday"), 20),
        _set_time(_run([3], tbl_name="orders", label="Tuesday"), 30),
        _set_time(_run([4], tbl_name=None), 40),
    ]
    multi = pb.MultiValidate(*runs)

    assert list(multi.filter(tbl_name="orders")) == [runs[0], runs[2]]
    assert list(multi.filter(tbl_name=["payments", "orders"])) == runs[:3]
    assert list(multi.filter(label="Monday")) == runs[:2]
    assert list(multi.filter(tbl_name="orders", label="Monday")) == [runs[0]]
    assert list(multi.filter(tbl_name="customers")) == []
    assert list(multi.filter()) == runs

    # A new object is returned, with the same `order=`
    given = pb.MultiValidate(runs[2], runs[0], order="given")
    filtered = given.filter(tbl_name="orders")
    assert filtered is not given and filtered.order == "given"
    assert list(filtered) == [runs[2], runs[0]]
    assert len(multi) == 4

    # Metadata is matched in the runs read from results files (live validations have none)
    for k, (validation, env) in enumerate(zip(runs[:3], ["dev", "prod", "prod"])):
        pb.write_results(validation, f"run_{k}", path=tmp_path, metadata={"env": env, "k": k})
    collected = pb.MultiValidate.from_files(tmp_path).add(runs[3])

    prod = collected.filter(metadata={"env": "prod"})
    assert [run.tbl_name for run in prod] == ["payments", "orders"]
    assert len(collected.filter(metadata={"env": "prod", "k": 2})) == 1
    assert len(collected.filter(metadata={"region": "eu"})) == 0
    assert len(collected.filter(metadata={})) == 4

    with pytest.raises(TypeError, match="`metadata=` must be a dictionary"):
        multi.filter(metadata=["env"])


def test_from_files_with_no_matches(tmp_path):
    with pytest.raises(FileNotFoundError, match="No validation files"):
        pb.MultiValidate.from_files(tmp_path)

    with pytest.raises(FileNotFoundError, match="No validation files"):
        pb.MultiValidate.from_files(str(tmp_path / "*.pkl"))


def test_report_sections_and_summary_lines(three_runs):
    for run in three_runs:
        _set_time(run, 0)  # in 2026

    report = pb.MultiValidate(*three_runs, order="given").get_tabular_report()
    assert isinstance(report, MultiValidateReport)

    html = report.as_raw_html()
    assert report._repr_html_() == html
    assert html.count("<details") == 3

    # The default title is in the language of the first run
    assert "Pointblank Validations" in html

    # Each report has its own ID (ending in the key of this report)
    key = re.search(r'id="pb_tbl_1_([0-9a-f]{8})"', html).group(1)
    for k in range(1, 4):
        assert f'id="pb_tbl_{k}_{key}"' in html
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
    key = re.search(r'id="pb-mv-run-1-([0-9a-f]{8})"', html).group(1)
    for k in range(1, 4):
        assert f'href="#pb-mv-run-{k}-{key}"' in overview
        assert f'id="pb-mv-run-{k}-{key}"' in html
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
    _set_time(empty, 0)  # in 2026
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


@pytest.mark.parametrize(
    "key",
    [
        "pointblank_multi_validation_title_text",
        "report_col_runs",
        "report_col_trend",
        "report_col_change",
        "report_col_table",
        "report_col_label",
        "report_col_time",
        "report_col_level",
        "multi_validation_runs_shown_text",
    ],
)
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


@pytest.mark.parametrize(
    ("lang", "html_tag"),
    [(None, '<html lang="en">'), ("fr", '<html lang="fr">'), ("ar", '<html lang="ar" dir="rtl">')],
)
def test_page_is_in_the_report_language(three_runs, lang, html_tag):
    page = pb.MultiValidate(*three_runs).get_tabular_report(lang=lang).as_raw_html(make_page=True)

    assert html_tag in page


def test_page_is_in_the_language_of_the_first_run():
    runs = [_run([1], lang="de"), _run([2], lang="fr")]
    page = pb.MultiValidate(*runs, order="given").get_tabular_report().as_raw_html(make_page=True)

    assert '<html lang="de">' in page


def test_two_reports_on_one_page_have_their_own_ids(three_runs):
    def ids(html):
        return set(re.findall(r'\bid="([^"]+)"', html))

    first = pb.MultiValidate(*three_runs).get_tabular_report().as_raw_html()
    second = pb.MultiValidate(*three_runs[:2]).get_tabular_report().as_raw_html()

    assert not ids(first) & ids(second)
    # ... so the strip of each report links to its own sections
    for html in (first, second):
        links = set(re.findall(r'href="#([^"]+)"', html))
        assert links and links <= ids(html)
        assert "PBMVKEY" not in html

    # A report has the same IDs each time it's made
    assert pb.MultiValidate(*three_runs).get_tabular_report().as_raw_html() == first


def test_page_in_language():
    from pointblank._utils_html import _page_in_language

    page = '<!DOCTYPE html>\n<html lang="en" style="color-scheme: light">\n<body lang="en">'

    assert _page_in_language(page, lang="fr") == (
        '<!DOCTYPE html>\n<html lang="fr" style="color-scheme: light">\n<body lang="en">'
    )
    assert _page_in_language(page, lang="he").startswith(
        '<!DOCTYPE html>\n<html lang="he" dir="rtl" style'
    )
    assert _page_in_language(page, lang="en") == page
    # A page that Great Tables gave the language of the table's locale
    assert _page_in_language(page.replace('lang="en"', 'lang="de-CH"', 1), lang="ar").startswith(
        '<!DOCTYPE html>\n<html lang="ar" dir="rtl" style'
    )


def test_get_dataframe_polars(three_runs):
    multi = pb.MultiValidate(*three_runs, order="given")
    df = multi.get_dataframe()

    assert isinstance(df, pl.DataFrame)
    assert df.columns[:5] == ["run", "tbl_name", "label", "time_end", "step_key"]
    # (the `segment` column, after `segmented`, has the segment of each step of a segmented run)
    report_columns = three_runs[0].get_dataframe_report().columns
    segmented = report_columns.index("segmented") + 1
    assert df.columns[5:-4] == [*report_columns[:segmented], "segment", *report_columns[segmented:]]
    assert df["segment"].to_list() == [None] * 6
    assert df.columns[-4:] == ["measure", "baseline", "baseline_lower", "baseline_upper"]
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

    with pytest.raises(ValueError, match="`shape=`"):
        pb.MultiValidate(*three_runs).get_dataframe(shape="tall")


def _wide(multi, **kwargs):
    return multi.get_tabular_report(mode="wide", **kwargs)


def _cells(report, col):
    # The cells of a column of the wide report
    return report._tbl_data[col].to_list()


def _cell_status(cell):
    # The status color of a result cell (`None` for an empty cell)
    match = re.search(r"border-inline-start: 4px solid (#[0-9A-F]+);", cell)
    return match.group(1) if match else None


def test_wide_report(three_runs):
    multi = pb.MultiValidate(*three_runs, order="given")
    report = _wide(multi)
    assert isinstance(report, GT)
    assert report._tbl_data.columns == [
        "type_upd",
        "columns_upd",
        "values_upd",
        "run_1",
        "run_2",
        "run_3",
        "trend",
        "change",
    ]

    # The rows are the steps, with a cell for each run in its status color, and the fraction
    # passed
    assert "col_vals_not_null()" in _cells(report, "type_upd")[0]
    assert "col_vals_gt()" in _cells(report, "type_upd")[1]
    green, error = SEVERITY_LEVEL_COLORS["green"], SEVERITY_LEVEL_COLORS["error"]
    gt_cells = [_cells(report, f"run_{k}")[1] for k in (1, 2, 3)]
    assert [_cell_status(cell) for cell in gt_cells] == [green, f"{green}66", error]
    assert [re.sub(r"<[^>]+>", "", cell) for cell in gt_cells] == ["1.00", "0.67", "0.33"]
    assert "Wednesday" in gt_cells[2] and "1 / 3" in gt_cells[2]

    # The trend has a point for each run, and the change is from the run before the last
    assert _cells(report, "trend")[1].count("<circle") == 3
    assert "&#9660;" in _cells(report, "change")[1] and "0.33" in _cells(report, "change")[1]

    html = report.as_raw_html()
    assert 'id="pb_wide_tbl"' in html
    assert "Pointblank Validations" in html
    for label in ["RUNS", "TREND", "CHANGE", "Monday", "Wednesday"]:
        assert label in html

    # The long report is still the default
    assert isinstance(multi.get_tabular_report(), MultiValidateReport)
    assert isinstance(multi.get_tabular_report(mode="long"), MultiValidateReport)
    with pytest.raises(ValueError, match="`mode=`"):
        multi.get_tabular_report(mode="tall")


def test_wide_report_matches_steps_by_key():
    # A step added at the start of the second run doesn't change the matching of the others
    tbl = pl.DataFrame({"a": [1, 2, 3]})
    first = pb.Validate(data=tbl).col_vals_gt(columns="a", value=0).interrogate()
    second = (
        pb.Validate(data=tbl)
        .col_vals_not_null(columns="a")
        .col_vals_gt(columns="a", value=0)
        .col_vals_gt(columns="a", value=0)
        .interrogate()
    )
    report = _wide(pb.MultiValidate(first, second, order="given"))

    # The `col_vals_gt()` step is in both runs; the same check made twice is matched by its order
    # in each run, and the new step has an empty cell for the first run
    assert [_cell_status(cell) is not None for cell in _cells(report, "run_1")] == [
        True,
        False,
        False,
    ]
    assert all(_cell_status(cell) is not None for cell in _cells(report, "run_2"))
    assert _cells(report, "run_1")[1] == ""
    assert "col_vals_not_null()" in _cells(report, "type_upd")[1]
    assert "=" in _cells(report, "change")[0] and _cells(report, "change")[1:] == ["", ""]


def test_wide_report_steps_without_keys():
    # A step without a key gets a row of its own in every run
    nw = pytest.importorskip("narwhals")

    def run():
        return (
            pb.Validate(data=pl.DataFrame({"a": [1, 2]}))
            .col_vals_expr(expr=nw.col("a").map_batches(lambda s: s * 2) > 0)
            .interrogate()
        )

    multi = pb.MultiValidate(run(), run(), order="given")
    assert [run.validation_info[0].sha1 for run in multi] == [None, None]
    report = _wide(multi)
    assert len(report._tbl_data) == 2
    assert _cells(report, "run_2")[0] == "" and _cells(report, "run_1")[1] == ""


def test_wide_report_groups_and_cells():
    small = (
        pb.Validate(data=pl.DataFrame({"a": [1, 2]}), tbl_name="small")
        .col_vals_gt(columns="a", value=0)
        .col_vals_gt(columns="a", value=5, active=False)
        .col_vals_gt(columns="zz", value=0)
        .interrogate()
    )
    other = (
        pb.Validate(data=pl.DataFrame({"b": [1]}), tbl_name="other")
        .col_vals_gt(columns="b", value=0)
        .interrogate()
    )
    report = _wide(pb.MultiValidate(small, other, small, order="given"))

    # The steps of each table are a group of rows, and the run columns are shared
    assert report._tbl_data["group"].to_list() == ["small"] * 3 + ["other"]
    html = report.as_raw_html()
    assert html.count('class="gt_group_heading"') == 2

    # An inactive step has a gray dash, a step that couldn't be evaluated has a red one, and a
    # run without the step has an empty cell
    inactive, eval_error = _cells(report, "run_1")[1:3]
    assert 'color: #BBBBBB;">&mdash;' in inactive
    assert "#B22222" in eval_error
    assert _cells(report, "run_2")[:3] == ["", "", ""]
    assert _cells(report, "trend")[1:3] == ["", ""]

    # With several tables, the title has no table name
    assert "<code>" not in _wide(pb.MultiValidate(small, other), title=":tbl_name:").as_raw_html()


def test_wide_report_max_runs():
    runs = [_set_time(_run([1, 2, -k % 3]), k) for k in range(25)]
    multi = pb.MultiValidate(*runs)

    report = _wide(multi)
    run_cols = [col for col in report._tbl_data.columns if col.startswith("run_")]
    assert run_cols == [f"run_{k}" for k in range(6, 26)]
    assert "Showing the last 20 of 25 runs. The trends include all runs." in report.as_raw_html()

    # The trend has every run (with a line where the runs in the table start)
    trend = _cells(report, "trend")[1]
    assert trend.count("<circle") == 25
    assert 'stroke-dasharray="1 2"' in trend

    everything = _wide(multi, max_runs=None)
    assert len(everything._tbl_data.columns) == 3 + 25 + 2
    assert "Showing the last" not in everything.as_raw_html()
    assert 'stroke-dasharray="1 2"' not in _cells(everything, "trend")[1]

    assert len(_wide(multi, max_runs=2)._tbl_data.columns) == 3 + 2 + 2
    assert "Showing the last" not in _wide(multi, incl_footer=False).as_raw_html()

    for bad in [0, -1, 2.5, True, "3"]:
        with pytest.raises(ValueError, match="`max_runs=`"):
            _wide(multi, max_runs=bad)

    # A step that's only in the runs left out has no row
    old = _set_time(pb.Validate(data=pl.DataFrame({"a": [1]})).rows_distinct().interrogate(), -1)
    multi.add(old)
    assert len(_wide(multi)._tbl_data) == 2
    assert len(_wide(multi, max_runs=None)._tbl_data) == 3


def test_wide_report_change():
    from pointblank.multivalidate import _change_html, _last_change

    formatted = {0.0: "0.00", 0.001: "0.00", 0.01: "0.01", 0.5: "0.50", 0.501: "0.50", 1.0: "1.00"}
    assert _last_change([None, ("passed", 1.0)]) is None
    assert _last_change([("passed", 1.0), ("inactive", None), None]) is None
    assert _last_change([("failed", 0.5), None, ("passed", 1.0), ("inactive", None)]) == (
        0,
        0.5,
        2,
        1.0,
    )

    up = _change_html((0, 0.5, 2, 1.0), formatted)
    assert "&#9650;" in up and "0.50" in up and SEVERITY_LEVEL_COLORS["green"] in up
    assert 'title="0.50 → 1.00 (1 → 3)"' in up
    down = _change_html((0, 1.0, 1, 0.5), formatted)
    assert "&#9660;" in down and SEVERITY_LEVEL_COLORS["critical"] in down
    assert ">=<" in _change_html((0, 0.5, 1, 0.5), formatted)
    assert "&lt;0.01" in _change_html((0, 0.5, 1, 0.501), formatted)
    assert _change_html(None, formatted) == ""


def test_wide_report_options(three_runs):
    multi = pb.MultiValidate(*three_runs)

    assert "gt_title" in _wide(multi).as_raw_html().split("</style>")[1]
    assert "gt_title" not in _wide(multi, incl_header=False).as_raw_html().split("</style>")[1]
    assert "Pointblank Validations" not in _wide(multi, title=":none:").as_raw_html()
    assert "<code>readings</code>" in _wide(multi, title=":tbl_name:").as_raw_html()
    assert "<strong>this week</strong>" in _wide(multi, title="**this week**").as_raw_html()

    # The language of the first run, or `lang=`; a right-to-left language reverses the columns
    german = _wide(pb.MultiValidate(_run([1], lang="de"), _run([1, 2])))
    assert VALIDATION_REPORT_TEXT["report_col_trend"]["de"] in german.as_raw_html()
    assert "1,00" in _cells(german, "run_1")[0]
    arabic = _wide(multi, lang="ar")
    assert [col.var for col in arabic._boxhead][:2] == ["change", "trend"]
    assert VALIDATION_REPORT_TEXT["report_col_runs"]["ar"] in arabic.as_raw_html()
    assert 'transform="translate(96 0) scale(-1 1)"' in _cells(arabic, "trend")[0]
    assert "0.33" in _cells(_wide(multi, locale="en"), "run_3")[1]

    with pytest.raises(ValueError, match="reporting language"):
        _wide(multi, lang="xx")


def test_wide_report_without_steps():
    report = _wide(pb.MultiValidate(pb.Validate(data=pl.DataFrame({"a": [1]})).interrogate()))
    assert len(report._tbl_data) == 1
    assert VALIDATION_REPORT_TEXT["no_validation_steps_text"]["en"] in report.as_raw_html()


def test_get_dataframe_wide():
    tbl = pl.DataFrame({"a": [1, -2, 3], "g": ["x", "y", "x"]})
    first = (
        pb.Validate(data=tbl, tbl_name="t")
        .col_vals_gt(columns="a", value=0)
        .rows_distinct(columns_subset=["a", "g"])
        .interrogate()
    )
    second = (
        pb.Validate(data=tbl, tbl_name="t")
        .col_vals_gt(columns="a", value=0, segments="g")
        .col_vals_gt(columns="a", value=0)
        .col_vals_gt(columns="zz", value=0)
        .interrogate()
    )
    multi = pb.MultiValidate(first, second, order="given")

    df = multi.get_dataframe(shape="wide")
    assert df.columns == [
        "tbl_name",
        "step_key",
        "step_description",
        "columns",
        "segment",
        "run_1",
        "run_2",
    ]
    assert df.schema["run_1"] == pl.Float64 and df.schema["step_key"] == pl.String
    assert df["step_key"][0] == first.validation_info[0].sha1
    assert (
        df["step_description"].to_list()
        == ["col_vals_gt", "rows_distinct", "col_vals_gt"] + ["col_vals_gt"] * 2
    )
    assert df["columns"].to_list() == ["a", "a, g", "a", "a", "zz"]
    assert df["segment"].to_list() == [None, None, "g / x", "g / y", None]
    assert df["run_1"].to_list() == [pytest.approx(2 / 3), 1.0, None, None, None]
    assert df["run_2"].to_list() == [pytest.approx(2 / 3), None, 1.0, 0.0, None]

    pandas_df = multi.get_dataframe(shape="wide", tbl_type="pandas")
    assert isinstance(pandas_df, pd.DataFrame)
    assert list(pandas_df.columns) == df.columns
    assert pandas_df["run_1"].isna().tolist() == [False, False, True, True, True]
    assert pandas_df["segment"].tolist()[2] == "g / x"

    duckdb_df = multi.get_dataframe(shape="wide", tbl_type="duckdb").to_polars()
    assert duckdb_df.equals(df)

    # Without steps, there are no rows
    empty = pb.MultiValidate(pb.Validate(data=tbl).interrogate())
    for tbl_type in ["polars", "pandas", "duckdb"]:
        result = empty.get_dataframe(shape="wide", tbl_type=tbl_type)
        assert list(result.columns)[-1] == "run_1"


def _summary(multi, **kwargs):
    return multi.get_tabular_report(mode="summary", **kwargs)


def _text(cell):
    return re.sub(r"<[^>]+>", "", cell)


def test_summary_report(three_runs):
    multi = pb.MultiValidate(*three_runs, order="given")
    report = _summary(multi)
    assert isinstance(report, GT)
    assert report._tbl_data.columns == [
        "status_color",
        "run",
        "tbl",
        "label",
        "time",
        "steps",
        "pass",
        "fail",
        "health",
        "level",
    ]

    # The runs that most need attention come first: the error level, then failing test units,
    # then passing
    assert [_text(cell) for cell in _cells(report, "run")] == ["3", "2", "1"]
    assert _cells(report, "label") == ["Wednesday", "Tuesday", "Monday"]
    assert _cells(report, "status_color") == [
        SEVERITY_LEVEL_COLORS["error"],
        SEVERITY_LEVEL_COLORS["green"] + "66",
        SEVERITY_LEVEL_COLORS["green"],
    ]
    assert [_text(cell) for cell in _cells(report, "fail")] == ["2", "1", "0"]
    assert [_text(cell) for cell in _cells(report, "level")] == ["ERROR", "", ""]
    assert _text(_cells(report, "health")[2]) == "100%"
    assert "readings" in _cells(report, "tbl")[0]
    assert "UTC" in _cells(report, "time")[0]

    html = report.as_raw_html()
    assert 'id="pb_summary_tbl"' in html
    for label in ["Pointblank Validations", "TABLE", "LABEL", "TIME", "HEALTH SCORE", "LEVEL"]:
        assert label in html

    # The tally of the statuses is below the title
    subtitle = html.split("</style>")[1].split("gt_subtitle")[1].split("</td>")[0]
    assert re.findall(r">(\d+)<", subtitle) == ["1", "1", "1"]
    assert "ERROR" in subtitle and "FAIL" in subtitle and "PASS" in subtitle

    with pytest.raises(ValueError, match="`by=`"):
        _summary(multi, by="label")


def test_summary_report_sort_is_stable():
    # Runs with the same status keep their order, and the critical level comes first
    runs = [
        _run([1], label="a"),
        _run([None], label="b", thresholds=(1, 1, 1)),
        _run([2], label="c"),
        _run([None], label="d", thresholds=(1, 2, 3)),
    ]
    report = _summary(pb.MultiValidate(*runs, order="given"))
    assert _cells(report, "label") == ["b", "d", "a", "c"]
    assert [_text(cell) for cell in _cells(report, "level")] == ["CRITICAL", "WARNING", "", ""]


def test_summary_report_by_table():
    runs = [
        _run([1, 2], tbl_name="orders", label="Mon"),
        _run([1, 2], tbl_name="payments", label="Mon"),
        _run([1, -2], tbl_name="orders", label="Tue", thresholds=(1, 2, 3)),
        _run([1, 2], tbl_name="payments", label="Tue"),
        _run([1, 2], tbl_name="orders", label="Wed", thresholds=(1, 2, 3)),
        _run([3], tbl_name="stock", label="Wed", thresholds=(1, 2, 3)),
        _run([None], tbl_name="stock", label="Thu", thresholds=(1, 2, 3)),
    ]
    report = _summary(pb.MultiValidate(*runs, order="given"), by="tbl_name")
    assert report._tbl_data.columns == [
        "status_color",
        "tbl",
        "label",
        "runs",
        "time",
        "steps",
        "pass",
        "fail",
        "health",
        "trend",
        "level",
    ]

    # A row for each table, with its latest run (the `orders` table passed again on Wednesday)
    tables = [_text(cell).removeprefix("Polars") for cell in _cells(report, "tbl")]
    assert tables == ["stock", "orders", "payments"]
    assert _cells(report, "label") == ["Thu", "Wed", "Tue"]
    assert [_text(cell) for cell in _cells(report, "runs")] == ["2", "3", "2"]
    assert [_text(cell) for cell in _cells(report, "level")] == ["WARNING", "", ""]

    # The trend has a point for each run of the table, in its status color
    orders_trend = _cells(report, "trend")[1]
    assert orders_trend.count("<circle") == 3
    assert SEVERITY_LEVEL_COLORS["warning"] in orders_trend
    assert "RUNS" in report.as_raw_html() and "TREND" in report.as_raw_html()


def test_summary_report_options(three_runs):
    multi = pb.MultiValidate(*three_runs)

    assert "gt_title" in _summary(multi).as_raw_html().split("</style>")[1]
    assert "gt_title" not in _summary(multi, incl_header=False).as_raw_html().split("</style>")[1]
    assert "Pointblank Validations" not in _summary(multi, title=":none:").as_raw_html()
    assert "<code>readings</code>" in _summary(multi, title=":tbl_name:").as_raw_html()
    assert "<strong>this week</strong>" in _summary(multi, title="**this week**").as_raw_html()

    # The language of the first run, or `lang=`; a right-to-left language reverses the columns
    german = _summary(pb.MultiValidate(_run([1], lang="de"), _run([1, 2])))
    assert VALIDATION_REPORT_TEXT["report_col_table"]["de"] in german.as_raw_html()
    arabic = _summary(multi, lang="ar", by="tbl_name")
    assert [col.var for col in arabic._boxhead][:2] == ["level", "trend"]
    assert VALIDATION_REPORT_TEXT["report_col_level"]["ar"] in arabic.as_raw_html()

    # A narrow column grows to fit a long translated label
    japanese = _summary(multi, lang="ja")
    widths = {col.var: col.column_width for col in japanese._boxhead}
    assert int(widths["steps"][:-2]) > 64

    with pytest.raises(ValueError, match="reporting language"):
        _summary(multi, lang="xx")


def test_summary_report_runs_without_steps_and_escaping():
    empty = pb.Validate(data=pl.DataFrame({"a": [1]}), tbl_name="<t>", label="a & b").interrogate()
    empty._report_tbl_type = lambda: None
    report = _summary(pb.MultiValidate(empty))
    assert "&mdash;" in _cells(report, "health")[0]
    assert [_text(cell) for cell in _cells(report, "steps")] == ["0"]
    assert "&lt;t&gt;" in _cells(report, "tbl")[0]
    assert _cells(report, "label") == ["a &amp; b"]

    # Without a health score, the trend has a gap
    trend = _summary(pb.MultiValidate(empty), by="tbl_name")
    assert "<circle" not in _cells(trend, "trend")[0]


def test_get_dataframe_summary(three_runs):
    multi = pb.MultiValidate(*three_runs, order="given")

    df = multi.get_dataframe(shape="summary")
    assert df.columns == [
        "run",
        "tbl_name",
        "label",
        "time_end",
        "status",
        "steps",
        "steps_passed",
        "steps_failed",
        "health_score",
    ]
    assert df.schema["run"] == pl.Int64 and df.schema["health_score"] == pl.Float64
    assert df.schema["time_end"] == pl.Datetime("us", "UTC")

    # The rows are in the order of the runs (not sorted as in the report)
    assert df["run"].to_list() == [1, 2, 3]
    assert df["status"].to_list() == ["passed", "failed", "error"]
    assert df["steps_failed"].to_list() == [0, 1, 2]
    assert df["health_score"][0] == 100.0
    assert df["health_score"][2] == pytest.approx(three_runs[2].get_health_score())

    by_table = pb.MultiValidate(*three_runs, _run([1], tbl_name="other")).get_dataframe(
        shape="summary", by="tbl_name"
    )
    assert by_table.columns[:3] == ["tbl_name", "runs", "latest_run"]
    assert by_table["tbl_name"].to_list() == ["readings", "other"]
    assert by_table["runs"].to_list() == [3, 1]
    assert by_table["latest_run"].to_list() == [3, 4]
    assert by_table["label"].to_list() == ["Wednesday", None]

    pandas_df = multi.get_dataframe(shape="summary", tbl_type="pandas")
    assert isinstance(pandas_df, pd.DataFrame)
    assert list(pandas_df.columns) == df.columns
    assert str(pandas_df["time_end"].dt.tz) == "UTC"
    assert pandas_df["steps"].dtype == "int64"

    duckdb_df = multi.get_dataframe(shape="summary", tbl_type="duckdb").to_polars()
    assert duckdb_df.columns == df.columns
    assert duckdb_df["status"].to_list() == df["status"].to_list()

    # A run without steps has no health score
    empty = pb.MultiValidate(pb.Validate(data=pl.DataFrame({"a": [1]})).interrogate())
    assert empty.get_dataframe(shape="summary")["health_score"].to_list() == [None]

    with pytest.raises(ValueError, match="`by=`"):
        multi.get_dataframe(shape="summary", by="run")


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


def _measure_runs(counts, tbl_name="orders"):
    # A run for each row count, each with the earlier runs as its history: anomaly and baseline
    # checks of the row count, a check of the fraction of Null values and of a sum, and a
    # row-wise check (which has no measure)
    runs = []
    for day, n in enumerate(counts, start=1):
        data = pl.DataFrame({"a": [2.0] * n, "b": [None] + [1] * (n - 1)})
        validation = (
            pb.Validate(
                data=data,
                tbl_name=tbl_name,
                label=f"Day {day}",
                history=pb.MultiValidate(*runs),
                thresholds=(1,),
            )
            .row_count_match(count=pb.anomaly(min_runs=3))
            .row_count_match(count=pb.baseline(), tol=0.05)
            .col_pct_null(columns="b", p=0.01, tol=0.5)
            .col_sum_eq(columns="a", value=pb.anomaly(min_runs=3))
            .col_vals_gt(columns="a", value=0)
            .interrogate()
        )
        validation.time_start = datetime.datetime(2026, 11, day, 1, tzinfo=datetime.timezone.utc)
        validation.time_end = datetime.datetime(2026, 11, day, 2, tzinfo=datetime.timezone.utc)
        runs.append(validation)
    return runs


MEASURE_COUNTS = [98, 104, 101, 99, 103, 100, 80]


def _cell_text(cell):
    return re.sub(r"<[^>]+>", "", cell)


def test_wide_report_by_measure():
    multi = pb.MultiValidate(*_measure_runs(MEASURE_COUNTS))
    report = _wide(multi, values="measure")

    # A row for each step that measures a value (not the row-wise check)
    types = [_cell_text(cell).split()[-1] for cell in _cells(report, "type_upd")]
    assert types == ["row_count_match()", "row_count_match()", "col_pct_null()", "col_sum_eq()"]

    # The cells are the measures, in the status colors
    counts = [_cell_text(_cells(report, f"run_{k}")[0]) for k in range(1, 8)]
    assert counts == [str(n) for n in MEASURE_COUNTS]
    assert [_cell_text(_cells(report, f"run_{k}")[2]) for k in (1, 7)] == ["1.02%", "1.25%"]
    assert _cell_text(_cells(report, "run_7")[3]) == "160"
    green, warning = SEVERITY_LEVEL_COLORS["green"], SEVERITY_LEVEL_COLORS["warning"]
    assert _cell_status(_cells(report, "run_6")[0]) == green
    assert _cell_status(_cells(report, "run_7")[0]) == warning

    # The tooltip has the measure, and the normal range or the baseline it was checked against
    anomaly_cell, baseline_cell = _cells(report, "run_7")[:2]
    assert "STEP 1: 80 (WARNING)" in anomaly_cell
    assert re.search(r"\d+ – \d+ \(normal range\)", anomaly_cell)
    assert "100 (baseline)" in baseline_cell
    # The first runs had no range or baseline yet
    assert "normal range" not in _cells(report, "run_1")[0]
    assert "(baseline)" not in _cells(report, "run_1")[1]

    # The trend shows the normal ranges as a band, and the baselines as a dashed line
    anomaly_trend, baseline_trend, pct_null_trend = _cells(report, "trend")[:3]
    assert anomaly_trend.count("<polygon") == 1 and 'stroke-dasharray="3 2"' not in anomaly_trend
    assert "<polygon" not in baseline_trend and 'stroke-dasharray="3 2"' in baseline_trend
    assert "<polygon" not in pct_null_trend and 'stroke-dasharray="3 2"' not in pct_null_trend
    assert anomaly_trend.count("<circle") == 7

    # The change is the size of the change in the measure, in gray
    change = _cells(report, "change")[0]
    assert "&#9660;" in change and "20" in _cell_text(change)
    assert "100 → 80 (6 → 7)" in change
    assert "#777777" in change


def test_wide_report_by_measure_options():
    runs = _measure_runs(MEASURE_COUNTS)
    multi = pb.MultiValidate(*runs)

    # The numbers are in the locale
    german = _wide(pb.MultiValidate(*_measure_runs([1000, 1200, 1100])), values="measure")
    assert _cell_text(_cells(german, "run_1")[0]) == "1,000"
    german = _wide(
        pb.MultiValidate(*_measure_runs([1000, 1200, 1100])), values="measure", lang="de"
    )
    assert _cell_text(_cells(german, "run_1")[0]) == "1.000"
    assert _cell_text(_cells(german, "run_1")[2]) == "0,1%"

    # A right-to-left language turns the chart around
    arabic = _wide(multi, values="measure", lang="ar")
    assert 'transform="translate(96 0) scale(-1 1)"' in _cells(arabic, "trend")[0]

    # `max_runs=` leaves out the earliest runs, as for the fractions
    assert _wide(multi, values="measure", max_runs=2)._tbl_data.columns[3:5] == ["run_6", "run_7"]

    with pytest.raises(ValueError, match="`values=`"):
        _wide(multi, values="fractions")
    with pytest.raises(ValueError, match="wide"):
        multi.get_tabular_report(mode="summary", values="measure")
    with pytest.raises(ValueError, match="wide"):
        multi.get_tabular_report(values="measure")


def test_wide_report_by_measure_from_results_files(tmp_path):
    runs = _measure_runs(MEASURE_COUNTS)
    for k, run in enumerate(runs):
        pb.write_results(run, filename=f"run_{k}", path=tmp_path)
    live = _wide(pb.MultiValidate(*runs), values="measure")
    read = _wide(pb.MultiValidate.from_files(tmp_path), values="measure")

    for col in ["run_1", "run_6", "run_7", "trend", "change"]:
        assert _cells(read, col) == _cells(live, col)


def test_wide_report_by_measure_without_measures(three_runs):
    report = _wide(pb.MultiValidate(*three_runs), values="measure")
    assert len(report._tbl_data) == 1
    assert VALIDATION_REPORT_TEXT["no_measure_steps_text"]["en"] in report.as_raw_html()


def test_wide_report_by_measure_unchanged_measure():
    # A measure that's the same in every run is a flat line across the middle of the chart
    report = _wide(pb.MultiValidate(*_measure_runs([100, 100, 100])), values="measure")
    trend = _cells(report, "trend")[0]
    assert len(set(re.findall(r'cy="([\d.]+)"', trend))) == 1
    assert 'cy="15.0"' in trend
    assert "=" in _cell_text(_cells(report, "change")[0])


def test_measure_text():
    from pointblank.multivalidate import _measure_text, _number_text

    marks = (",", ".")
    assert _number_text(1832.0866, short=False) == "1,832.09"
    assert _number_text(0.123456, short=False) == "0.1235"
    assert _number_text(12.5, short=False) == "12.5"
    assert _number_text(1000, short=False) == "1,000"
    assert _number_text(1832.0866, short=True) == "1,832"
    assert _number_text(18.3456, short=True) == "18.35"
    assert _number_text(123456, short=True) == "123K"
    assert _number_text(1_834_000, short=True) == "1.83M"
    assert _number_text(999_999, short=True) == "1M"
    assert _number_text(-2.5e9, short=True) == "-2.5B"
    assert _number_text(float("nan"), short=True) == "nan"

    assert _measure_text(0.0009785, "pct_null", marks) == "0.09785%"
    assert _measure_text(0.0009785, "pct_null", marks, short=True) == "0.1%"
    assert _measure_text(0.00001, "pct_null", marks, short=True) == "0.001%"
    assert _measure_text(0.5, "pct_null", marks, short=True) == "50%"
    assert _measure_text(1234.5, "sum", (".", ","), short=True) == "1.234"
    assert _measure_text(1234.5, "sum", (".", ",")) == "1.234,5"
    assert _measure_text(1234.5, "sum", (" ", ",")) == "1 234,5"


@pytest.mark.parametrize(
    "value, short, expected",
    [
        # A number that rounds up to 100,000 is made compact, as 100,000 is
        (99_999.5, True, "100K"),
        (99_999.99, True, "100K"),
        (99_999.4, True, "99,999"),
        (99_999.5, False, "99,999.5"),
        # A number too small for the decimals is in scientific notation, rather than `0`
        (1e-12, True, "1e-12"),
        (-1e-12, False, "-1e-12"),
        (1.5e-9, False, "1.5e-9"),
        (9.99996e-8, True, "1e-7"),
        (1e-6, True, "0.000001"),
        (0.0, True, "0"),
        # ... and so is a short number too large for the units
        (999.99999e12, True, "1e15"),
        (1e20, True, "1e20"),
        (999e12, True, "999T"),
        (1e20, False, "100,000,000,000,000,000,000"),
    ],
)
def test_number_text_at_the_edges(value, short, expected):
    from pointblank.multivalidate import _number_text

    assert _number_text(value, short=short) == expected


def test_measure_text_in_scientific_notation():
    from pointblank.multivalidate import _measure_text

    assert _measure_text(1.5e-9, "sum", (".", ","), short=True) == "1,5e-9"
    assert _measure_text(2.5e-11, "pct_null", (",", "."), short=True) == "2.5e-9%"


def test_get_dataframe_measures():
    runs = _measure_runs(MEASURE_COUNTS)
    multi = pb.MultiValidate(*runs)
    cols = ["measure", "baseline", "baseline_lower", "baseline_upper"]

    df = multi.get_dataframe()
    assert df.columns[-4:] == cols
    assert all(df.schema[col] == pl.Float64 for col in cols)

    last = df.filter(pl.col("run") == 7)
    assert last["measure"].to_list() == [80.0, 80.0, 0.0125, 160.0, None]
    step = runs[6].validation_info
    assert last["baseline"].to_list() == [
        step[0].baseline["value"],
        100.0,
        None,
        step[3].baseline["value"],
        None,
    ]
    assert last["baseline_lower"].to_list() == [
        step[0].baseline["lower"],
        None,
        None,
        step[3].baseline["lower"],
        None,
    ]
    assert last["baseline_upper"][0] == step[0].baseline["upper"]

    # The first run has the measures, but no baselines yet
    first = df.filter(pl.col("run") == 1)
    assert first["measure"].to_list() == [98.0, 98.0, 1 / 98, 196.0, None]
    assert first["baseline"].null_count() == 5

    # The same in pandas and DuckDB
    pandas_df = multi.get_dataframe(tbl_type="pandas")
    assert list(pandas_df.columns[-4:]) == cols
    assert all(str(pandas_df[col].dtype) == "float64" for col in cols)
    assert pandas_df[cols].fillna(-1).values.tolist() == [
        list(row) for row in df.select(cols).fill_null(-1).rows()
    ]

    duckdb_df = multi.get_dataframe(tbl_type="duckdb")
    assert all(str(duckdb_df.schema()[col]) == "float64" for col in cols)
    assert duckdb_df.to_polars().select(cols).equals(df.select(cols))

    # Runs without any measures have the columns too
    three = _run([1, 2, 3])
    assert pb.MultiValidate(three).get_dataframe(tbl_type="duckdb").to_polars()[
        "measure"
    ].to_list() == [None, None]


def test_wide_report_by_measure_follows_a_measure_whose_check_changed():
    # The row count was checked against a fixed count, and then for anomalies: the measure is the
    # same, so it's in one row (the fractions passed are of different checks, in two rows)
    runs = []
    for day, n in enumerate([98, 104, 101, 99, 103, 60], start=1):
        count = 100 if day <= 3 else pb.anomaly(min_runs=3)
        validation = (
            pb.Validate(
                data=pl.DataFrame({"a": [1] * n}), tbl_name="t", history=pb.MultiValidate(*runs)
            )
            .row_count_match(count=count)
            .interrogate()
        )
        _set_time(validation, day)
        runs.append(validation)
    multi = pb.MultiValidate(*runs)

    report = _wide(multi, values="measure")
    assert len(report._tbl_data) == 1
    counts = [_cell_text(_cells(report, f"run_{k}")[0]) for k in range(1, 7)]
    assert counts == ["98", "104", "101", "99", "103", "60"]

    assert len(_wide(multi)._tbl_data) == 2


def test_a_run_is_added_once():
    run = _set_time(_run([1, 2]), 10)
    other = _set_time(_run([1, 2]), 20)

    # The same `Validate` object
    with pytest.warns(UserWarning, match="1 run was skipped") as record:
        multi = pb.MultiValidate(run, run, other)
    assert list(multi) == [run, other]
    assert record[0].filename == __file__

    with pytest.warns(UserWarning, match="1 run was skipped"):
        assert len(multi.add(other)) == 2


def test_a_run_read_twice_is_added_once(tmp_path):
    # Runs with the same run ID (from the same results file, or a copy of it)
    pb.write_results(_run([1, 2]), filename="run", path=tmp_path)
    first = pb.read_results(tmp_path / "run.json")
    again = pb.read_results(tmp_path / "run.json")

    multi = pb.MultiValidate(first)
    with pytest.warns(UserWarning, match="2 runs were skipped"):
        multi.add(again, again)
    assert list(multi) == [first]

    # Runs that aren't from results files have no run ID, and are all kept
    assert len(pb.MultiValidate(_run([1]), _run([1]))) == 2


@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "duckdb"])
def test_get_dataframe_has_the_segments(tbl_type):
    data = pl.DataFrame({"a": [1, 2, 3, 0], "g": ["x", "x", "y", "y"]})
    validation = (
        pb.Validate(data=data)
        .col_vals_gt(columns="a", value=0, segments="g")
        .row_count_match(count=4)
        .interrogate()
    )
    df = pb.MultiValidate(validation).get_dataframe(tbl_type=tbl_type)
    if tbl_type == "duckdb":
        df = df.to_polars()
    columns = list(df.columns)
    assert columns.index("segment") == columns.index("segmented") + 1

    segments = list(df["segment"])
    assert segments[:2] == ["g / x", "g / y"]
    assert segments[2] is None or segments[2] != segments[2]
