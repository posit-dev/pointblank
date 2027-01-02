from __future__ import annotations

import datetime
import re
from pathlib import Path

import polars as pl
import pytest
from click.testing import CliRunner

from pointblank.cli import _print_unified_diff, cli, console
from pointblank.yaml import yaml_interrogate


@pytest.fixture(autouse=True)
def wide_console(monkeypatch):
    # The tables and panels fit without being squeezed
    monkeypatch.setattr(console, "_width", 200)


@pytest.fixture
def data_csv(tmp_path):
    # Column `a` has a null and `b` has a value that isn't > 5 (besides its nulls)
    path = tmp_path / "data.csv"
    pl.DataFrame(
        {"a": [1, 2, 2, None], "b": [10, None, None, 5], "s": ["x", "y", "y", "z"]}
    ).write_csv(path)
    return path


def _invoke(*args):
    return CliRunner().invoke(cli, [str(arg) for arg in args])


def _text(result):
    # Panel borders are dropped along with Rich's line wrapping
    return " ".join(result.output.replace("│", " ").split())


def test_preview_shows_the_types_of_nested_columns(tmp_path):
    path = tmp_path / "data.parquet"
    df = pl.DataFrame({"a": [[1, 2]], "b": [{"x": 1}], "c": [datetime.timedelta(hours=1)]})
    df.write_parquet(path)

    for args in (
        ["preview", path],
        ["pl", f"pl.read_parquet({str(path)!r})"],
        ["pl", f"pl.scan_parquet({str(path)!r})"],
    ):
        assert re.findall(r"<\w+>", _invoke(*args).output) == ["<list>", "<struct>", "<duration>"]


def test_missing_shows_the_column_types_of_a_database_table(tmp_path):
    ibis = pytest.importorskip("ibis")
    path = tmp_path / "data.ddb"
    con = ibis.duckdb.connect(path)
    con.raw_sql(
        "CREATE TABLE t AS SELECT 1::BIGINT AS a, 'x' AS b, [1, 2] AS c, now()::TIMESTAMP AS d"
    )
    con.disconnect()

    output = _invoke("missing", f"duckdb:///{path}::t").output

    types = dict(re.findall(r"^ +([abcd]) +(\S+)", output, flags=re.MULTILINE))
    assert types == {"a": "i64", "b": "str", "c": "array", "d": "datetime"}


@pytest.mark.parametrize(
    "command",
    [
        ["validate"],
        ["info"],
        ["preview"],
        ["scan"],
        ["missing"],
        ["validate", "--check", "col-exists", "--column", "a"],
    ],
)
def test_unreadable_data_source_is_an_error_where_it_is_loaded(command):
    result = _invoke(*command[:1], "not_a_table", *command[1:])

    assert result.exit_code == 1
    output = _text(result)
    assert "'not_a_table' isn't a data source Pointblank can read" in output
    assert "the name of a built-in dataset (see 'pb datasets')" in output

    # Before, the string was 'loaded' and the error came later (for `pb info`, one about the
    # type of the table)
    assert "Loaded data source" not in output
    assert "not a DataFrame or Ibis Table" not in output


def test_unreadable_run_data_is_an_error_where_it_is_loaded(tmp_path, data_csv):
    config = tmp_path / "config.yaml"
    config.write_text(f"tbl: {data_csv}\nsteps:\n  - rows_distinct\n")

    result = _invoke("run", config, "--data", "not_a_table")

    assert result.exit_code == 1
    output = _text(result)
    assert "'not_a_table' isn't a data source Pointblank can read" in output
    assert "Loaded data override" not in output


def test_preview_shows_the_rows_asked_for():
    options = ["--columns", "player_id", "--head", 40, "--tail", 20, "--limit", 60]
    result = _invoke("preview", "game_revenue", *options)

    # The row numbers
    rows = [int(n) for n in re.findall(r"^ +(\d+) ", result.output, flags=re.MULTILINE)]
    assert rows == [*range(1, 41), *range(1981, 2001)]
    assert "Showing first 40 and last 20 rows from 2,000 total rows." in _text(result)


def test_pl_shows_the_rows_asked_for():
    options = ["--preview-head", 60, "--preview-tail", 0]
    result = _invoke("pl", "pl.DataFrame({'a': range(100)})", *options)

    assert result.exit_code == 0, result.output
    rows = [int(n) for n in re.findall(r"^ +(\d+) ", result.output, flags=re.MULTILINE)]
    assert rows == [*range(1, 61)]


def test_validate_comparison_failures_include_nulls(data_csv):
    result = _invoke("validate", data_csv, "--check", "col-vals-gt", "--column", "a", "--value", 1)
    output = _text(result)

    # One of the two failing values is a null, so they're values 'not > 1.0' (not '<= 1.0')
    assert "Invalid Values 2 values not > 1.0" in output
    assert "2 values not > 1.0 found in column 'a'" in output
    assert "<=" not in output

    result = _invoke(
        "validate",
        data_csv,
        *["--check", "rows-distinct", "--check", "col-vals-le", "--column", "b", "--value", 5],
        "--show-extract",
    )
    output = _text(result)
    assert "3 values not <= 5.0 found in column 'b'" in output
    assert "Extract of failing rows (values in 'b' not <= 5.0):" in output
    assert "Showing all 3 rows with values not <= 5.0" in output


@pytest.mark.parametrize("several", [False, True])
def test_validate_counts_of_one_are_singular(data_csv, several):
    checks = ["--check", "col-vals-not-null", "--column", "a"]
    if several:
        checks = ["--check", "rows-complete", *checks]

    result = _invoke("validate", data_csv, *checks, "--show-extract")
    output = _text(result)

    assert "1 null value found in column 'a'" in output
    assert "Showing the 1 row with null values" in output
    assert "1 null values" not in output and "1 rows" not in output

    result = _invoke("validate", data_csv, "--check", "col-vals-ge", "--column", "b", "--value", 6)
    assert "3 values not >= 6.0" in _text(result)

    result = _invoke(
        "validate", data_csv, "--check", "col-vals-in-set", "--column", "s", "--set", "x,y"
    )
    assert "1 invalid value found in column 's'" in _text(result)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (
            ["--check", "rows-distinct", "--column", "a"],
            "1 --column option was given, but none of the checks uses one",
        ),
        (
            ["--check", "col-vals-gt", "--column", "a", "--value", 1, "--value", 5],
            "2 --value options were given, but only 1 of the checks uses one",
        ),
        (
            ["--check", "col-vals-in-set", "--column", "s", "--set", "x", "--set", "y"],
            "2 --set options were given, but only 1 of the checks uses one Give the allowed "
            "values of a set as one comma-separated --set",
        ),
        (
            [
                *["--check", "col-exists", "--check", "col-vals-not-null"],
                *["--column", "a", "--column", "b", "--column", "s"],
            ],
            "3 --column options were given, but only 2 of the checks use one",
        ),
    ],
)
def test_validate_options_left_over_are_errors(data_csv, options, message):
    # Before, an option that no check used was quietly left out (so `--set x --set y` checked
    # the values against the set {x})
    result = _invoke("validate", data_csv, *options)

    assert result.exit_code == 1
    assert f"Error: {message}" in _text(result)
    assert "validation completed" not in result.output


@pytest.mark.parametrize(
    ("column", "values", "expected"),
    [
        ("a", "1, 2", "1 invalid value found in column 'a'"),
        ("price", "1.5,2", "1 invalid value found in column 'price'"),
        ("code", "1,2", "Validation PASSED"),
        ("a", "1,x", "can't be compared with the value"),
    ],
)
def test_validate_set_of_numbers(tmp_path, column, values, expected):
    path = tmp_path / "data.parquet"
    pl.DataFrame({"a": [1, 2, 3], "price": [1.5, 2.0, 2.5], "code": ["1", "2", "1"]}).write_parquet(
        path
    )

    options = ["--check", "col-vals-in-set", "--column", column, "--set", values]
    assert expected in _text(_invoke("validate", path, *options))


def test_validate_missing_option_explains_the_matching_in_order(data_csv):
    result = _invoke(
        "validate",
        data_csv,
        *["--check", "col-vals-not-null", "--check", "col-vals-gt", "--column", "a"],
        *["--value", 0],
    )

    assert result.exit_code == 1
    output = _text(result)
    assert "Error: --column is required for col-vals-gt check" in output
    assert (
        "--column options go to the checks that use one in order, and 1 was given for 2 checks"
        in output
    )

    # With no --column at all, there's nothing to explain
    result = _invoke("validate", data_csv, "--check", "col-vals-not-null")
    assert result.exit_code == 1
    assert "go to the checks" not in _text(result)


@pytest.mark.parametrize("limit", [0, -1])
def test_limit_must_be_positive(tmp_path, data_csv, limit):
    # Before, `--limit -1` wrote all of the failing rows but the last one
    result = _invoke(
        "validate",
        data_csv,
        *["--check", "col-vals-gt", "--column", "a", "--value", 1],
        *["--write-extract", tmp_path / "extracts", "--limit", limit],
    )
    assert result.exit_code == 2
    assert "Invalid value for '--limit'" in result.output
    assert not (tmp_path / "extracts").exists()

    config = tmp_path / "config.yaml"
    config.write_text(f"tbl: {data_csv}\nsteps:\n  - rows_distinct\n")
    result = _invoke("run", config, "--write-extract", tmp_path / "extracts", "--limit", limit)
    assert result.exit_code == 2
    assert "Invalid value for '--limit'" in result.output


@pytest.mark.parametrize("pipe_format", ["parquet", "csv"])
def test_pl_pipes_a_lazyframe(data_csv, pipe_format):
    expression = f"pl.scan_csv({str(data_csv)!r}).filter(pl.col('a') == 2)"
    result = _invoke("pl", expression, "--pipe", "--pipe-format", pipe_format)

    assert result.exit_code == 0, result.output
    path = Path(result.stdout.strip())
    piped = pl.read_parquet(path) if pipe_format == "parquet" else pl.read_csv(path)
    path.unlink()
    assert piped["a"].to_list() == [2, 2]


def test_run_counts_a_validation_bound_to_two_names_once(tmp_path, data_csv):
    script = tmp_path / "validation.py"
    script.write_text(
        "import pointblank as pb\n"
        f"v = pb.Validate({str(data_csv)!r}).rows_distinct().interrogate()\n"
        "validation = v\n"
    )

    result = _invoke("run", script)
    assert result.exit_code == 0, result.output
    assert "Found 1 validation object(s)" in result.output
    assert "Validation 2" not in result.output

    # Before, --data refused to replace the data, since it found two validations
    result = _invoke("run", script, "--data", data_csv)
    assert result.exit_code == 0, result.output
    assert "Re-interrogating with new data" in result.output


def test_run_output_that_cannot_be_saved_is_an_error(tmp_path, data_csv):
    config = tmp_path / "config.yaml"
    config.write_text(f"tbl: {data_csv}\nsteps:\n  - rows_distinct\n")

    result = _invoke(
        "run",
        config,
        *["--output-html", tmp_path / "missing" / "report.html"],
        *["--output-json", tmp_path / "report.json"],
    )

    # Before, the HTML report was a warning and the run exited with 0
    assert result.exit_code == 1
    output = _text(result)
    assert "Error: Could not save HTML report" in output

    # The other output is still saved
    assert "JSON summary saved to" in output
    assert (tmp_path / "report.json").exists()


def test_scan_shows_large_numbers(tmp_path):
    path = tmp_path / "data.parquet"
    pl.DataFrame(
        {
            "people": [19_500_000, 23_250_000, 27_000_000],
            "revenue": [-3_000_000.0, 12_345.5, 323_456_789.0],
            "day": [20240101, 20240102, 20240103],
        }
    ).write_parquet(path)

    lines = [line.split() for line in _invoke("scan", path).output.splitlines()]
    rows = {line[0]: line[4:] for line in lines if line and line[0] in ("people", "revenue", "day")}

    # The mean, SD, min, median and max
    assert rows["people"][:5] == ["23250000", "3.8M", "19500000", "23250000", "27000000"]
    assert rows["revenue"][:5] == ["106.8M", "187.6M", "-3.0M", "12.3k", "323.5M"]
    assert rows["day"][:5] == ["20240102", "1", "20240101", "20240102", "20240103"]


def test_scan_output_that_cannot_be_saved_is_an_error(tmp_path, data_csv):
    result = _invoke("scan", data_csv, "--output-html", tmp_path / "missing" / "scan.html")

    assert result.exit_code == 1
    assert "Error: Could not save HTML report" in _text(result)


def test_scan_columns(tmp_path, data_csv):
    path = tmp_path / "scan.html"
    result = _invoke("scan", data_csv, "--columns", "s, a")
    output = _text(result)

    assert re.search(r"\bs str\b.*\ba i64\b", output)
    assert not re.search(r"\bb i64\b", output)

    _invoke("scan", data_csv, "--columns", "s, a", "--output-html", path)
    assert re.findall(r">(a|b|s)</div>", path.read_text(encoding="utf-8")) == ["s", "a"]

    result = _invoke("scan", data_csv, "--columns", "a,missing")
    assert result.exit_code == 1
    assert "missing" in _text(result)


@pytest.mark.parametrize("suffix", [".py", ".yaml"])
def test_make_template_keeps_a_file_that_exists(tmp_path, suffix):
    path = tmp_path / f"validation{suffix}"
    path.write_text("my validation\n")

    # Before, the file was replaced without a word
    result = _invoke("make-template", path)
    assert result.exit_code == 1
    assert "already exists (use --overwrite to replace it)" in _text(result)
    assert path.read_text() == "my validation\n"

    result = _invoke("make-template", path, "--overwrite")
    assert result.exit_code == 0, result.output
    assert "import pointblank as pb" in path.read_text() or "steps:" in path.read_text()


def test_make_template_folders(tmp_path):
    # Before, a folder that didn't exist gave a FileNotFoundError traceback
    path = tmp_path / "plans" / "orders" / "validation.yaml"
    result = _invoke("make-template", path)
    assert result.exit_code == 0, result.output
    assert path.exists()

    result = _invoke("make-template", tmp_path / "plans")
    assert result.exit_code == 1
    assert "is a directory" in _text(result)


@pytest.fixture
def template_data(tmp_path):
    # A table with every column the templates' examples use
    path = tmp_path / "template_data.csv"
    pl.DataFrame(
        {
            "column1": [1],
            "column2": [1],
            "important_column": [1],
            "amount": [1],
            "score": [50],
            "email": ["ana@example.com"],
            "id": [1],
            "status": ["active"],
            "revenue": [1],
            "rating": [3],
            "phone": ["555-0100"],
            "event_date": [datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        }
    ).write_csv(path)
    return path


def _many_failures(folder):
    # 600 failing rows, which is more than an interrogation extracts by default
    data = folder / "many.csv"
    pl.DataFrame({"a": range(600)}).write_csv(data)
    (folder / "plan.yaml").write_text(
        f"tbl: {data}\nsteps:\n- col_vals_lt:\n    columns: a\n    value: 0\n"
    )
    plan = f"pb.Validate({str(data)!r}).col_vals_lt('a', 0)"
    (folder / "plan.py").write_text(f"import pointblank as pb\nvalidation = {plan}\n")
    (folder / "done.py").write_text(f"import pointblank as pb\nvalidation = {plan}.interrogate()\n")
    check = ["--check", "col-vals-lt", "--column", "a", "--value", "0"]
    return {
        "one check": ["validate", data, *check],
        "two checks": ["validate", data, *check, "--check", "rows-complete"],
        "yaml": ["run", folder / "plan.yaml"],
        "yaml, other data": ["run", folder / "plan.yaml", "--data", data],
        "script": ["run", folder / "plan.py"],
        "script, other data": ["run", folder / "done.py", "--data", data],
        "interrogated in the script": ["run", folder / "done.py"],
    }


@pytest.mark.parametrize(
    "command",
    ["one check", "two checks", "yaml", "yaml, other data", "script", "script, other data"],
)
def test_limit_can_save_more_than_500_failing_rows(tmp_path, command):
    folder = tmp_path / "extracts"
    args = _many_failures(tmp_path)[command]

    # Before, no more than 500 rows were saved
    result = _invoke(*args, "--show-extract", "--write-extract", folder, "--limit", 1000)
    assert pl.read_csv(folder / "step_01_col_vals_lt.csv").height == 600
    assert "step_01_col_vals_lt.csv: 600 rows" in result.output
    assert re.search(r"Showing first 10 of 600 (failing )?rows", result.output)

    # Fewer rows can be saved than are shown
    result = _invoke(*args, "--show-extract", "--write-extract", folder, "--limit", 5)
    assert pl.read_csv(folder / "step_01_col_vals_lt.csv").height == 5
    assert "step_01_col_vals_lt.csv: 5 of 600 rows" in result.output
    assert re.search(r"Showing first 10 of 600 (failing )?rows", result.output)


def test_saved_rows_of_a_script_that_interrogates_are_counted_among_all(tmp_path):
    # The script chose how many rows are extracted, so no more than those can be saved
    args = _many_failures(tmp_path)["interrogated in the script"]
    result = _invoke(*args, "--write-extract", tmp_path / "extracts", "--limit", 1000)
    assert "step_01_col_vals_lt.csv: 500 of 600 rows" in result.output


def test_run_shows_more_than_10_failing_rows_of_a_pyarrow_table(tmp_path):
    script = tmp_path / "script.py"
    script.write_text(
        "import pointblank as pb\nimport pyarrow as pa\n"
        "validation = pb.Validate(pa.table({'a': range(30)})).col_vals_lt('a', 0).interrogate()\n"
    )
    # Before: "Could not extract failing rows: 'pyarrow.lib.Table' object has no attribute 'head'"
    result = _invoke("run", script, "--show-extract")
    assert "Showing first 10 of 30 failing rows" in result.output
    assert "Could not extract" not in result.output


def test_make_template_yaml_examples_run(tmp_path, template_data):
    path = tmp_path / "validation.yaml"
    _invoke("make-template", path)

    # Every example step (and the thresholds) uncommented
    text = path.read_text()
    text = re.sub(r"^  # (- |    )", r"  \1", text, flags=re.M)
    text = re.sub(r"^# (thresholds:|  warning|  error|  critical)", r"\1", text, flags=re.M)
    text = text.replace("tbl: small_table", f"tbl: {template_data}")
    path.write_text(text)

    # Before, the regex example wasn't valid YAML, `col_vals_unique` and `col_avg_between`
    # aren't validation methods, and `col_pct_null` has no `value=`
    validation = yaml_interrogate(path)
    steps = [step.assertion_type for step in validation.validation_info]
    assert "col_vals_regex" in steps and "col_avg_ge" in steps and "col_pct_null" in steps
    assert steps.count("rows_distinct") == 2
    assert all(not step.eval_error for step in validation.validation_info)
    assert validation.all_passed()


def test_make_template_python_examples_run(tmp_path, template_data):
    path = tmp_path / "validation.py"
    _invoke("make-template", path)

    # Every example rule uncommented, on a table with the columns they use
    text = re.sub(r"^    # \.", "    .", path.read_text(), flags=re.M)
    text = text.replace(
        'data = pb.load_dataset("small_table")  # Example with built-in dataset',
        f"data = {str(template_data)!r}",
    )
    assert "col_vals_unique" not in text and "pb.load_data(" not in text
    path.write_text(text)

    result = _invoke("run", path, "--fail-on", "any")
    assert result.exit_code == 0, result.output
    assert "All validations passed" in result.output


@pytest.mark.parametrize(
    "code",
    [
        # The text has a word that is also a Python keyword
        "pl.read_csv(path).filter(pl.col('s') != 'waiting for y').head(2)",
        "pl.read_csv(path).head(n = 2)",
        "(\n    pl.read_csv(path)\n    .head(2)\n)",
        "# A comment\npl.read_csv(path).head(2)",
        "df = pl.read_csv(path)\ndf.head(2)",
        "df = pl.read_csv(path).head(2)\nprint(df.height)",
        "df = pl.read_csv(path)\nresult = df.head(2)",
    ],
)
def test_pl_result_is_the_last_expression(data_csv, code):
    result = _invoke("pl", code.replace("path", repr(str(data_csv))))

    assert result.exit_code == 0, result.output
    assert "Showing all 2 rows." in _text(result)


def test_pl_result_that_is_not_a_table_is_an_error(data_csv):
    result = _invoke("pl", "1 + 1")
    assert result.exit_code == 1
    assert "Expression must return a Polars DataFrame or LazyFrame" in _text(result)

    result = _invoke("pl", "import math\nmath.pi")
    assert result.exit_code == 1


# Commands on files, columns, and values with the name NAME
NAMED_COMMANDS = """
info NAME.csv
preview NAME.csv
preview wide.csv
preview NAME.csv --output-html NAME.html
scan NAME.csv
scan NAME.csv --output-html NAME.html
missing NAME.csv
missing NAME.csv --output-html NAME.html
validate NAME.csv
validate NAME.csv --check col-exists --column NAME
validate NAME.csv --check col-exists --column no-NAME --show-extract
validate NAME.csv --check col-vals-not-null --column NAME --show-extract
validate NAME.csv --check col-vals-in-set --column s --set NAME,y --write-extract NAME
validate NAME.csv --check col-exists --check col-vals-ge --column NAME --column NAME --value 2
validate NAME.csv --check rows-distinct --check col-vals-ge --column NAME --value 2 --write-extract NAME
compare NAME.csv target.csv --key NAME --column-map s=NAME-2
compare NAME.csv target.csv --output-html NAME.html --output-json NAME.json
make-template NAME.py
make-template NAME.yaml
make-template NAME.a-NAME
run script.py --data NAME.csv --write-extract NAME --output-html NAME.html --output-json NAME.json
run error.py
run file.NAME
pl pl.DataFrame({'NAME':[1]}) --output-format info
pl pl.DataFrame({'NAME':[1]}) --output-format info --output-html NAME.html
pl pl.DataFrame({'NAME':[1]}) --output-format preview --output-html NAME.html
pl pl.DataFrame({'NAME':[1]}) --output-format scan --output-html NAME.html
pl pl.DataFrame({'NAME':[1]}) --output-format missing --output-html NAME.html
pl pl.DataFrame().select('NAME')
pl df=pl.DataFrame()\\ndf.select('NAME')
""".strip().splitlines()


def _invoke_with_name(command, name, folder):
    data = pl.DataFrame({name: [1, 2, None], "s": [name, "y", "z"]})
    (folder / f"{name}.csv").parent.mkdir(parents=True)
    data.write_csv(folder / f"{name}.csv")
    data.with_columns(pl.Series("s", [name, "w", "z"])).rename({"s": f"{name}-2"}).write_csv(
        folder / "target.csv"
    )
    pl.DataFrame({f"{name}{i}": [i] for i in range(20)}).write_csv(folder / "wide.csv")
    (folder / "script.py").write_text(
        "import pointblank as pb\n\n"
        f"validation = pb.Validate({name + '.csv'!r}).col_vals_gt({name!r}, 0)"
        f".col_vals_in_set('s', [{name!r}]).interrogate()\n",
        encoding="utf-8",
    )
    (folder / "error.py").write_text(f"raise ValueError({name!r})\n", encoding="utf-8")
    (folder / f"file.{name}").parent.mkdir(exist_ok=True)
    (folder / f"file.{name}").touch()

    args = [arg.replace("NAME", name).replace("\\n", "\n") for arg in command.split()]
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.chdir(folder)
        return _invoke(*args)


# Rich would read the brackets as a style, which it drops, or as a closing tag, which is an error
@pytest.mark.parametrize("name", ["x[kg]", "x[/min]"])
@pytest.mark.parametrize("command", NAMED_COMMANDS)
def test_text_in_brackets_is_not_markup(tmp_path, command, name):
    def _output(result):
        # (`pb scan` also writes the time that it took)
        return re.sub(r" in [\d.]+s\n", "\n", result.output).translate(parentheses)

    # The output is the same as for a name in parentheses
    parentheses = str.maketrans("[]", "()")
    result = _invoke_with_name(command, name, tmp_path / "a")
    expected = _invoke_with_name(command, name.translate(parentheses), tmp_path / "b")
    assert _output(result) == _output(expected)
    assert result.exit_code == expected.exit_code


@pytest.fixture
def nested_parquet(tmp_path):
    # Columns that the CSV writer of Polars can't take
    path = tmp_path / "nested.parquet"
    pl.DataFrame(
        {
            "x": [1, 2, 3],
            "tags": [["a", "b"], None, []],
            "point": [{"lat": 1.5, "name": "é, f"}] + [{"lat": 2.5, "name": None}] * 2,
            "took": [datetime.timedelta(seconds=90), None, None],
        }
    ).write_parquet(path)
    return path


@pytest.mark.parametrize("extra", [[], ["--check", "rows-complete"]])
def test_failing_rows_with_nested_columns_are_saved(tmp_path, nested_parquet, extra):
    # Before, these weren't saved: "CSV format does not support nested data"
    result = _invoke(
        "validate",
        nested_parquet,
        *["--check", "col-vals-gt", "--column", "x", "--value", 1, *extra],
        *["--write-extract", tmp_path / "extracts"],
    )
    assert "step_01_col_vals_gt.csv" in result.output
    assert (tmp_path / "extracts" / "step_01_col_vals_gt.csv").read_text(encoding="utf-8") == (
        '_row_num_,x,tags,point,took\n1,1,"[""a"", ""b""]","{""lat"": 1.5, ""name"": ""é, f""}",0:01:30\n'
    )


@pytest.mark.parametrize("convert", ["", ".to_pandas()", ".to_arrow()"])
def test_run_saves_failing_rows_with_nested_columns(tmp_path, nested_parquet, convert):
    script = tmp_path / "script.py"
    script.write_text(
        "import pointblank as pb\nimport polars as pl\n"
        f"tbl = pl.read_parquet({str(nested_parquet)!r}){convert}\n"
        "validation = pb.Validate(tbl).col_vals_gt('x', 5).interrogate()\n"
    )
    # Before, no rows of a PyArrow table could be saved, with nested columns or without
    result = _invoke("run", script, "--write-extract", tmp_path / "extracts", "--limit", 2)
    assert "step_01_col_vals_gt.csv: 2 " in result.output
    saved = pl.read_csv(tmp_path / "extracts" / "step_01_col_vals_gt.csv")
    assert saved["x"].to_list() == [1, 2]
    assert saved["tags"].to_list() == ['["a", "b"]', None]
    assert saved["point"].to_list() == [
        '{"lat": 1.5, "name": "é, f"}',
        '{"lat": 2.5, "name": null}',
    ]


def test_plan_diff_with_text_in_brackets(capsys):
    lines = ["--- a[x]", "+++ b[x]", "@@ [x] @@", " c[x]", "-c[x]", "+c[/x]"]
    _print_unified_diff("\n".join(lines))
    assert capsys.readouterr().out.splitlines() == lines


def test_pl_errors_have_no_markup_when_piped():
    # They're written to stderr without Rich
    for code in ("1 + 1", "import math"):
        result = _invoke("pl", code, "--pipe")
        assert result.exit_code == 1
        assert "Error: " in result.output
        assert "[red]" not in result.output
        assert "[dim]" not in result.output
