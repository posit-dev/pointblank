from __future__ import annotations

import json

import polars as pl
import pytest
from click.testing import CliRunner

import pointblank as pb
from pointblank.cli import cli, console


EMAIL_PATTERN = r"^[^@\s]+@[^@\s]+\.\w+$"


@pytest.fixture(autouse=True)
def wide_console(monkeypatch):
    # The tables fit without being squeezed
    monkeypatch.setattr(console, "_width", 200)


@pytest.fixture
def standards(tmp_path):
    directory = tmp_path / "standards"
    pb.Standard(
        name="email-fields",
        version="1.0.0",
        owner="data-governance",
        steps=[
            pb.Step("col_vals_not_null", columns=pb.matches("email")),
            pb.Step("col_vals_regex", columns=pb.matches("email"), pattern=EMAIL_PATTERN),
        ],
        thresholds=pb.Thresholds(warning=1, error=0.2),
    ).to_yaml(directory / "email-fields.yaml")
    pb.Standard(
        name="dimension-keys",
        steps=[pb.Step("rows_distinct")],
        applies_to=pb.tbl_starts_with("dim_"),
    ).to_yaml(directory / "dims" / "dimension-keys.yaml")
    return directory


@pytest.fixture
def landing(tmp_path):
    directory = tmp_path / "landing"
    directory.mkdir()
    pl.DataFrame({"email": ["ana@example.com", "bo@example.org"]}).write_csv(
        directory / "customers.csv"
    )
    pl.DataFrame({"customer_email": ["ana@example.com", None, "bo@example"]}).write_parquet(
        directory / "orders.parquet"
    )
    pl.DataFrame({"sku": ["A-1", "A-1"]}).write_csv(directory / "dim_products.csv")
    return directory


def _run(*args):
    return CliRunner().invoke(cli, ["standard", *[str(arg) for arg in args]])


def test_standard_is_listed_in_the_help():
    result = CliRunner().invoke(cli, ["--help"])
    assert "standard" in result.output

    result = _run("--help")
    assert result.exit_code == 0
    for command in ("apply", "tables", "list"):
        assert command in result.output


def test_apply_a_standard(standards, landing):
    result = _run("apply", standards / "email-fields.yaml", "--source", landing)
    assert result.exit_code == 0, result.output

    output = result.output
    assert "FAIL" in output and "Standard: email-fields v1.0.0" in output
    assert "Tables: 3" in output and "Pass: 1" in output and "Fail: 1" in output
    assert "Not applicable: 1" in output
    for text in ["TABLE", "HEALTH SCORE", "customers", "orders", "dim_products", "ERROR", "N/A"]:
        assert text in output

    # The table that needs attention is first, and the one that isn't applicable is last
    lines = [line for line in output.splitlines() if line.strip().startswith(("●", "○"))]
    assert "orders" in lines[0]
    assert "dim_products" in lines[-1] and "N/A" in lines[-1]


def test_apply_a_directory_of_standards(standards, landing, tmp_path):
    reports = tmp_path / "reports"
    results = tmp_path / "results"
    result = _run("apply", standards, "-s", landing, "-o", reports, "--write-results", results)
    assert result.exit_code == 0, result.output
    assert "Standard: email-fields v1.0.0" in result.output
    assert "Standard: dimension-keys" in result.output

    # A report and a directory of results files for each standard
    assert sorted(path.name for path in reports.iterdir()) == [
        "dimension-keys.html",
        "email-fields.html",
    ]
    assert "Standard: email-fields v1.0.0" in (reports / "email-fields.html").read_text()
    assert len(list((results / "email-fields").glob("*.json"))) == 3
    files = list((results / "dimension-keys").glob("*.json"))
    assert len(files) == 1
    assert json.loads(files[0].read_text(encoding="utf-8"))
    assert pb.read_results(files[0]).tbl_name == "dim_products"

    # The results files can be reported on
    report = CliRunner().invoke(cli, ["report", str(results / "email-fields")])
    assert report.exit_code == 0, report.output
    assert "orders" in report.output


def test_apply_continues_after_a_results_write_fails(standards, landing, tmp_path, monkeypatch):
    from pointblank import _results_file

    write = _results_file._write_file

    def write_except_dimensions(text, path, **kwargs):
        if path.parent.name == "dimension-keys":
            raise OSError("out of space")
        return write(text, path, **kwargs)

    monkeypatch.setattr(_results_file, "_write_file", write_except_dimensions)
    results = tmp_path / "results"
    result = _run("apply", standards, "-s", landing, "--write-results", results)
    assert "out of space" in result.output
    assert len(list((results / "email-fields").glob("*.json"))) == 3
    assert result.exit_code == 1


def test_apply_with_a_single_html_file(standards, landing, tmp_path):
    path = tmp_path / "out" / "email.html"
    result = _run("apply", standards / "email-fields.yaml", "-s", landing, "-o", path)
    assert result.exit_code == 0, result.output
    assert "pb-mv-run-1" in path.read_text(encoding="utf-8")


def test_apply_to_several_files(standards, landing):
    result = _run(
        "apply",
        standards / "email-fields.yaml",
        "-s",
        landing / "customers.csv",
        "-s",
        landing / "orders.parquet",
    )
    assert result.exit_code == 0, result.output
    assert "Tables: 2" in result.output
    assert "dim_products" not in result.output


def test_apply_to_a_database(standards, tmp_path):
    ibis = pytest.importorskip("ibis")
    database = tmp_path / "warehouse.ddb"
    con = ibis.duckdb.connect(database)
    con.create_table("customers", pl.DataFrame({"email": ["ana@example.com"]}))
    con.create_table("dim_regions", pl.DataFrame({"id": [1, 2]}))
    con.disconnect()

    result = _run("apply", standards, "--source", f"duckdb://{database}", "--fail-on", "any")
    assert result.exit_code == 0, result.output
    assert result.output.count("PASS") >= 2


def test_fail_on(standards, landing):
    standard = standards / "email-fields.yaml"
    result = _run("apply", standard, "-s", landing, "--fail-on", "critical")
    assert result.exit_code == 0, result.output

    result = _run("apply", standard, "-s", landing, "--fail-on", "error")
    assert result.exit_code == 1
    assert "Exiting with error due to error or critical validation failures" in result.output
    assert "email-fields" in result.output

    # A table that couldn't be read fails at any level
    (landing / "broken.parquet").write_text("not a parquet file")
    result = _run("apply", standard, "-s", landing, "--fail-on", "critical")
    assert result.exit_code == 1
    assert "Couldn't be read: 1" in result.output
    assert "broken" in result.output
    assert "1 table that couldn't be read" in result.output


def test_apply_in_another_language(standards, landing):
    result = _run("apply", standards / "email-fields.yaml", "-s", landing, "--lang", "fr")
    assert result.exit_code == 0, result.output
    assert "ÉCHEC" in result.output and "Non applicable" in result.output


def test_apply_without_arguments(standards):
    # The command's usage is shown (with an error exit code, as with the other commands)
    result = _run("apply")
    assert result.exit_code == 1
    assert "pb standard apply" in result.output

    result = _run("apply", standards)
    assert result.exit_code == 1
    assert "--source" in result.output


def test_apply_errors(standards, landing, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    result = _run("apply", empty, "-s", landing)
    assert result.exit_code == 1
    assert "has no standards" in result.output

    result = _run("apply", standards, "-s", tmp_path / "nowhere")
    assert result.exit_code == 1
    assert "Error" in result.output

    result = _run("apply", standards, "-s", "duckdb:///warehouse.ddb::orders")
    assert result.exit_code == 1
    assert "::table" in result.output


def test_apply_python_code(tmp_path, landing):
    path = tmp_path / "code.yaml"
    path.write_text(
        "standard:\n  name: code\n  steps:\n    - col_vals_not_null:\n"
        "        columns:\n          python: \"[c for c in ['email']]\"\n",
        encoding="utf-8",
    )
    result = _run("apply", path, "-s", landing / "customers.csv")
    assert result.exit_code == 1
    assert "--allow-python" in result.output

    result = _run("apply", path, "-s", landing / "customers.csv", "--allow-python")
    assert result.exit_code == 0, result.output
    assert "PASS" in result.output


def test_apply_with_no_tables(tmp_path):
    path = tmp_path / "standard.yaml"
    pb.Standard(
        name="dims", steps=[pb.Step("rows_distinct")], applies_to=pb.tbl_starts_with("dim_")
    ).to_yaml(path)
    landing = tmp_path / "landing"
    landing.mkdir()
    pl.DataFrame({"a": [1]}).write_csv(landing / "orders.csv")

    result = _run("apply", path, "-s", landing)
    assert result.exit_code == 0, result.output
    assert "Warning: No table of the source was selected" in result.output
    assert "applies to none of the tables" in result.output


def test_tables(standards, landing):
    result = _run("tables", standards, "--source", landing)
    assert result.exit_code == 0, result.output
    lines = [line.strip() for line in result.output.splitlines() if line.strip()]
    assert lines == [
        "Standard: email-fields v1.0.0  3 tables",
        "customers",
        "dim_products",
        "orders",
        "Standard: dimension-keys  1 table",
        "dim_products",
    ]

    result = _run("tables")
    assert result.exit_code == 1
    assert "pb standard tables" in result.output


def test_list(standards):
    result = _run("list", standards)
    assert result.exit_code == 0, result.output
    assert "2 standards" in result.output
    for text in [
        "email-fields",
        "1.0.0",
        "data-governance",
        "every table",
        "tbl_starts_with('dim_')",
        "dims/dimension-keys.yaml",
    ]:
        assert text in result.output

    result = _run("list", standards / "email-fields.yaml")
    assert result.exit_code == 0, result.output
    assert "1 standard" in result.output and "email-fields.yaml" in result.output

    result = _run("list")
    assert result.exit_code == 1
    assert "pb standard list" in result.output


def test_list_names_a_file_that_cant_be_read(standards):
    (standards / "bad.yaml").write_text("name: bad\nsteps: [not_a_method]\n")
    result = _run("list", standards)
    assert result.exit_code == 1
    assert "bad.yaml" in result.output


def test_no_report_without_validated_tables(tmp_path):
    path = tmp_path / "standard.yaml"
    pb.Standard(name="keys", steps=[pb.Step("rows_distinct")]).to_yaml(path)
    landing = tmp_path / "landing"
    landing.mkdir()
    (landing / "broken.parquet").write_text("not a parquet file")

    report = tmp_path / "report.html"
    result = _run("apply", path, "-s", landing, "-o", report)
    assert result.exit_code == 0, result.output
    assert "No HTML report was saved" in result.output
    assert not report.exists()
