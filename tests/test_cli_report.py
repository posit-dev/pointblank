from __future__ import annotations

import datetime

import polars as pl
import pytest
from click.testing import CliRunner

import pointblank as pb
from pointblank.cli import _report_failure, cli, console


def _validation(a, tbl_name, label, thresholds=(1, 2, 3), hour=0):
    validation = (
        pb.Validate(
            data=pl.DataFrame({"a": a}), tbl_name=tbl_name, label=label, thresholds=thresholds
        )
        .col_vals_not_null(columns="a")
        .col_vals_gt(columns="a", value=0)
        .interrogate()
    )
    validation.time_end = datetime.datetime(2026, 1, 1, hour, tzinfo=datetime.timezone.utc)
    return validation


@pytest.fixture
def results(tmp_path):
    # Two runs of `orders` (the second reaches the error level) and one of `stock` (passing)
    directory = tmp_path / "results"
    runs = [
        _validation([1, 2, 3], "orders", "Monday", hour=1),
        _validation([1, None, -1], "orders", "Tuesday", hour=2),
        _validation([5, 6], "stock", "Tuesday", hour=3),
    ]
    for k, validation in enumerate(runs, start=1):
        pb.write_results(validation, filename=f"run_{k}", path=directory)
    return directory


@pytest.fixture(autouse=True)
def wide_console(monkeypatch):
    # The tables fit without being squeezed
    monkeypatch.setattr(console, "_width", 200)


def _run(*args):
    return CliRunner().invoke(cli, ["report", *args])


def test_summary_in_the_terminal(results):
    result = _run(str(results))
    assert result.exit_code == 0, result.output

    assert "Pointblank Validations" in result.output
    assert "1 ERROR" in result.output and "2 PASS" in result.output
    for text in ["TABLE", "LABEL", "HEALTH SCORE", "orders", "stock", "Monday"]:
        assert text in result.output

    # The run that reached the error level is first
    lines = [line for line in result.output.splitlines() if "orders" in line or "stock" in line]
    assert "ERROR" in lines[0] and "Tuesday" in lines[0]
    assert len(lines) == 3


def test_summary_by_table(results):
    result = _run(str(results), "--by", "tbl_name")
    assert result.exit_code == 0, result.output
    assert "RUNS" in result.output and "TREND" in result.output

    # A row for each table, with its latest run
    lines = [line for line in result.output.splitlines() if "orders" in line or "stock" in line]
    assert len(lines) == 2
    assert "Tuesday" in lines[0] and "ERROR" in lines[0]


def test_wide_and_long_in_the_terminal(results):
    wide = _run(str(results / "*.json"), "--mode", "wide")
    assert wide.exit_code == 0, wide.output
    assert "col_vals_not_null" in wide.output and "col_vals_gt" in wide.output
    assert "0.33" in wide.output and "1.00" in wide.output

    # With fewer runs shown, a note says how many were left out
    few = _run(str(results), "--mode", "wide", "--max-runs", "1")
    assert "The 2 earliest runs are left out" in few.output

    long = _run(str(results), "--mode", "long")
    assert long.exit_code == 0, long.output
    assert "Pointblank Validations" in long.output
    # The failing steps of the run that had any
    assert "UNITS" in long.output and "1/0.33" in long.output and "2/0.67" in long.output


@pytest.mark.parametrize("width", [80, 60, 50])
def test_tables_fit_narrow_terminals(results, monkeypatch, width):
    monkeypatch.setattr(console, "_width", width)

    def lines(output):
        return [line.rstrip() for line in output.splitlines()]

    for args in [[], ["--by", "tbl_name"]]:
        result = _run(str(results), *args)
        assert result.exit_code == 0, result.output
        assert max(len(line) for line in lines(result.output)) <= width
        # The table names and levels are never squeezed out
        row = next(line for line in lines(result.output) if "orders" in line and "ERROR" in line)
        assert "●" in row and "2" in row

    # The time of each run is left out first, and the tally has the times of the first and last
    summary = _run(str(results)).output
    assert "TIME" not in summary
    assert "2026-01-01 01:00:00 UTC – 2026-01-01 03:00:00 UTC" in summary

    # In the wide report, only the latest runs that fit have columns
    wide = _run(str(results), "--mode", "wide").output
    table_lines = lines(wide.split("left out")[0])[:-1]
    assert max(len(line) for line in table_lines) <= width
    assert "col_vals_not_null" in wide and "1.00" in wide
    if width < 80:
        assert "The 2 earliest runs are left out (to fit the" in wide


def test_title_and_language(results):
    result = _run(str(results), "--title", "Nightly checks", "--lang", "fr")
    assert result.exit_code == 0, result.output
    assert "Nightly checks" in result.output and "LIBELLÉ" in result.output

    assert "Pointblank Validations" not in _run(str(results), "--title", ":none:").output
    assert "orders" in _run(str(results / "run_1.json"), "--title", ":tbl_name:").output

    bad = _run(str(results), "--lang", "xx")
    assert bad.exit_code == 1 and "reporting language" in bad.output


@pytest.mark.parametrize("mode", ["summary", "wide", "long"])
def test_output_html(results, tmp_path, mode):
    path = tmp_path / f"{mode}.html"
    result = _run(str(results), "-o", str(path), "--mode", mode, "--title", "**Nightly**")
    assert result.exit_code == 0, result.output
    assert "HTML report on 3 runs saved to" in result.output

    html = path.read_text(encoding="utf-8")
    assert html.lstrip().lower().startswith("<!doctype html>")
    assert "<strong>Nightly</strong>" in html
    assert "orders" in html


@pytest.mark.parametrize("mode", ["summary", "wide", "long"])
@pytest.mark.parametrize(
    ("lang", "html_tag"), [("fr", '<html lang="fr"'), ("ar", '<html lang="ar" dir="rtl"')]
)
def test_output_html_page_is_in_the_report_language(results, tmp_path, mode, lang, html_tag):
    path = tmp_path / f"{mode}.html"
    result = _run(str(results), "-o", str(path), "--mode", mode, "--lang", lang)
    assert result.exit_code == 0, result.output

    html = path.read_text(encoding="utf-8")
    assert html_tag in html
    assert 'lang="en"' not in html


@pytest.mark.parametrize(
    ("args", "exit_code"),
    [
        (["--fail-on", "critical"], 0),
        (["--fail-on", "error"], 1),
        (["--fail-on", "warning"], 1),
        (["--fail-on", "any"], 1),
        # By table, only the latest run of each table counts
        (["--fail-on", "error", "--by", "tbl_name"], 1),
    ],
)
def test_fail_on(results, args, exit_code):
    result = _run(str(results), *args)
    assert result.exit_code == exit_code, result.output
    if exit_code:
        assert "Exiting with error" in result.output


def test_fail_on_by_table_uses_the_latest_runs(tmp_path):
    # The `orders` table failed on Monday but passed on Tuesday
    for k, a in enumerate([[None, -1], [1, 2]], start=1):
        pb.write_results(
            _validation(a, "orders", f"run {k}", hour=k), filename=f"r{k}", path=tmp_path
        )

    assert _run(str(tmp_path), "--fail-on", "error").exit_code == 1
    assert _run(str(tmp_path), "--fail-on", "error", "--by", "tbl_name").exit_code == 0
    assert (
        _run(str(tmp_path), "--fail-on", "error", "--mode", "wide", "--by", "tbl_name").exit_code
        == 1
    )


def test_steps_of_all_kinds(tmp_path):
    # Steps on no column and on several columns, an inactive step, a step that couldn't be
    # evaluated, and a run without steps
    tbl = pl.DataFrame({"a": [1, 1], "b": [2, 2]})
    validation = (
        pb.Validate(data=tbl, tbl_name="t", thresholds=(1, 2, 3))
        .row_count_match(count=3)
        .rows_distinct(columns_subset=["a", "b"])
        .col_vals_gt(columns="a", value=0, active=False)
        .col_vals_gt(columns="zz", value=0)
        .interrogate()
    )
    pb.write_results(validation, filename="steps", path=tmp_path)
    pb.write_results(
        pb.Validate(data=tbl, tbl_name="u").interrogate(), filename="none", path=tmp_path
    )

    summary = _run(str(tmp_path), "--by", "tbl_name")
    assert summary.exit_code == 0, summary.output
    assert "ERROR" in summary.output and "·" in summary.output

    wide = _run(str(tmp_path), "--mode", "wide")
    assert "a, b" in wide.output and "row_count_match" in wide.output and "—" in wide.output

    long = _run(str(tmp_path), "--mode", "long")
    assert "rows_distinct" in long.output and "zz" in long.output
    assert "col_vals_gt" in long.output.split("zz")[0].splitlines()[-1]

    assert _run(str(tmp_path), "--fail-on", "error").exit_code == 1


def test_report_failure_reasons():
    no_thresholds = _validation([1, -1], "t", None, thresholds=None)
    assert _report_failure([no_thresholds], "error") is None
    assert _report_failure([no_thresholds], "any") == "validation failures"

    unevaluable = (
        pb.Validate(data=pl.DataFrame({"a": [1]})).col_vals_gt(columns="zz", value=0).interrogate()
    )
    assert _report_failure([unevaluable], "any") == "steps that couldn't be evaluated"
    assert _report_failure([_validation([1], "t", None)], "warning") is None

    critical = _validation([None, None, -1], "t", None)
    assert _report_failure([critical], "critical") == "critical validation failures"


def test_inputs(results, tmp_path):
    # Several arguments can be given, and the shell may have expanded a pattern already
    files = sorted(str(path) for path in results.glob("*.json"))
    result = _run(*files[:2])
    assert result.exit_code == 0, result.output
    assert "stock" not in result.output

    # Pickles aren't read
    pb.write_file(_validation([1], "t", None), filename="saved", path=str(tmp_path))
    pickle = _run(str(tmp_path / "saved.pkl"))
    assert pickle.exit_code == 1
    assert "write_results()" in pickle.output and "MultiValidate.from_files()" in pickle.output

    other = tmp_path / "notes.txt"
    other.write_text("hello")
    result = _run(str(other))
    assert result.exit_code == 1 and "isn't a results file" in result.output

    # A directory without results files, a pattern without matches, a missing file, and a file
    # that isn't a results file
    empty = tmp_path / "empty"
    empty.mkdir()
    assert "No results files" in _run(str(empty)).output
    assert "No files were found" in _run(str(tmp_path / "*.nope.json")).output
    assert "not found" in _run(str(tmp_path / "missing.json")).output

    not_results = tmp_path / "other.json"
    not_results.write_text('{"a": 1}')
    result = _run(str(not_results))
    assert result.exit_code == 1 and "isn't a Pointblank results file" in result.output


def test_files_that_are_skipped(results):
    # In a directory (or a pattern), a file that isn't a results file, one that's still being
    # written, and a copy of a file are skipped with a warning
    (results / "config.json").write_text('{"steps": []}')
    (results / "partial.json").write_text('{"format_version": 1, "va')
    (results / "copy.json").write_bytes((results / "run_1.json").read_bytes())

    for files in ([str(results)], [str(results / "*.json")]):
        result = _run(*files)
        assert result.exit_code == 0, result.output
        assert "config.json (not a results file)" in result.output
        assert "partial.json" in result.output
        # (`copy.json` is read first, so `run_1.json` is the copy that's skipped)
        assert "run_1.json (the same run as" in result.output
        assert "1 ERROR" in result.output and "2 PASS" in result.output

    # A file that's given by its path has to be a results file
    result = _run(str(results / "config.json"))
    assert result.exit_code == 1 and "isn't a Pointblank results file" in result.output

    # And a directory needs a file that can be read
    for path in results.glob("run_*.json"):
        path.unlink()
    (results / "copy.json").unlink()
    result = _run(str(results))
    assert result.exit_code == 1 and "None of the files are results files" in result.output


def test_fail_on_by_table_counts_every_unnamed_run(tmp_path):
    # Two runs without a table name (which may be of different tables): the first reached the
    # error level, and a later one passed
    pb.write_results(_validation([None, -1], None, "a", hour=1), filename="r1", path=tmp_path)
    pb.write_results(_validation([1, 2], None, "b", hour=2), filename="r2", path=tmp_path)
    pb.write_results(_validation([1, 2], "orders", "c", hour=3), filename="r3", path=tmp_path)

    result = _run(str(tmp_path), "--by", "tbl_name", "--fail-on", "error")
    assert result.exit_code == 1, result.output

    # The unnamed runs share a row, marked with a dash
    row = next(line for line in result.output.splitlines() if "—" in line)
    assert "2" in row and "orders" not in row

    (tmp_path / "r1.json").unlink()
    assert _run(str(tmp_path), "--by", "tbl_name", "--fail-on", "error").exit_code == 0


def test_no_files_shows_help():
    result = _run()
    assert result.exit_code == 1
    assert "pb report" in result.output and "--fail-on" in result.output


def test_report_is_listed_after_run():
    result = CliRunner().invoke(cli, ["--help"])
    commands = [line.split()[0] for line in result.output.splitlines() if line.startswith("  ")]
    assert commands.index("report") == commands.index("run") + 1


@pytest.fixture
def measure_results(tmp_path):
    # A week of runs of `orders`, with an anomaly check of the row count and a check of the
    # fraction of Null values (the last run has far fewer rows)
    directory = tmp_path / "measures"
    runs = []
    for day, n in enumerate([1000, 1040, 1010, 990, 1030, 1000, 800], start=1):
        data = pl.DataFrame({"a": [None] + [1] * (n - 1)})
        validation = (
            pb.Validate(
                data=data, tbl_name="orders", history=pb.MultiValidate(*runs), thresholds=(1,)
            )
            .row_count_match(count=pb.anomaly(min_runs=3))
            .col_pct_null(columns="a", p=0.001, tol=0.5)
            .col_vals_not_null(columns="a")
            .interrogate()
        )
        validation.time_start = datetime.datetime(2026, 11, day, 1, tzinfo=datetime.timezone.utc)
        validation.time_end = datetime.datetime(2026, 11, day, 2, tzinfo=datetime.timezone.utc)
        runs.append(validation)
        pb.write_results(validation, filename=f"day_{day}", path=directory)
    return directory


def test_values_measure(measure_results):
    # `--values measure` gives the wide report, with the measures of the steps that have one
    result = _run(str(measure_results), "--values", "measure")
    assert result.exit_code == 0, result.output
    assert "row_count_match" in result.output and "col_pct_null" in result.output
    assert "col_vals_not_null" not in result.output
    assert "1,040" in result.output and "800" in result.output and "0.12%" in result.output
    assert "TREND" in result.output

    # The sparkline is scaled to the measures
    row = next(line for line in result.output.splitlines() if "row_count_match" in line)
    assert "▁" in row and "█" in row

    # In the locale of the report
    german = _run(str(measure_results), "--values", "measure", "--lang", "de")
    assert "1.040" in german.output and "0,12%" in german.output

    assert "800" in _run(str(measure_results), "--values", "measure", "--mode", "wide").output

    # The fractions are still the default
    wide = _run(str(measure_results), "--mode", "wide")
    assert "col_vals_not_null" in wide.output and "1,040" not in wide.output


def test_values_measure_errors_and_html(measure_results, results, tmp_path):
    for mode in ("summary", "long"):
        result = _run(str(measure_results), "--values", "measure", "--mode", mode)
        assert result.exit_code == 1
        assert "only for the wide report" in result.output

    # Runs without any measures
    result = _run(str(results), "--values", "measure")
    assert result.exit_code == 0, result.output
    assert "NO STEPS THAT MEASURE A VALUE" in result.output

    path = tmp_path / "measures.html"
    result = _run(str(measure_results), "--values", "measure", "-o", str(path))
    assert result.exit_code == 0, result.output
    html = path.read_text(encoding="utf-8")
    assert "1,040" in html and "(normal range)" in html and "<polygon" in html
