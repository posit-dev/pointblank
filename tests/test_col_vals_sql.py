from __future__ import annotations

import os
import re
import subprocess
import sys
from datetime import date

import pytest

import pointblank as pb
from pointblank._constants_translations import EXPECT_FAIL_TEXT
from pointblank._interrogation import (
    StepEvaluationError,
    _check_sql_delimiters,
    _sql_on_one_line,
    col_vals_sql,
)
from pointblank._utils import _get_sql_condition_columns

pl = pytest.importorskip("polars")


PEOPLE = {
    "name": ["Ann", "Bo", "Cy", "Di"],
    "age": [10, 20, None, 30],
    "start_date": [date(2024, 1, 1), date(2024, 3, 1), date(2024, 5, 1), date(2024, 7, 1)],
    "end_date": [date(2024, 2, 1), date(2024, 2, 1), date(2024, 6, 1), date(2024, 8, 1)],
}


def _polars():
    return pl.DataFrame(PEOPLE)


def _polars_lazy():
    return pl.LazyFrame(PEOPLE)


def _pyarrow():
    pytest.importorskip("pyarrow")
    return pl.DataFrame(PEOPLE).to_arrow()


def _ibis_memtable():
    ibis = pytest.importorskip("ibis")
    return ibis.memtable(pl.DataFrame(PEOPLE).to_arrow())


def _ibis_duckdb():
    ibis = pytest.importorskip("ibis")
    pytest.importorskip("duckdb")
    con = ibis.duckdb.connect()
    return con.create_table("people", pl.DataFrame(PEOPLE).to_arrow())


def _ibis_sqlite(tmp_path_factory=None):
    ibis = pytest.importorskip("ibis")
    con = ibis.sqlite.connect()
    return con.create_table("people", pl.DataFrame(PEOPLE).to_arrow())


TABLES = {
    "polars": _polars,
    "polars-lazy": _polars_lazy,
    "pyarrow": _pyarrow,
    "ibis-memtable": _ibis_memtable,
    "ibis-duckdb": _ibis_duckdb,
    "ibis-sqlite": _ibis_sqlite,
}


@pytest.fixture(params=list(TABLES), ids=list(TABLES))
def people(request):
    return TABLES[request.param]()


def _step(tbl, condition, **kwargs):
    validation = pb.Validate(data=tbl).col_vals_sql(condition, **kwargs).interrogate()
    return validation, validation.validation_info[0]


def _note_text(step) -> str:
    return " ".join(note["text"] for note in (step.notes or {}).values())


# ---------------------------------------------------------------------------
# Evaluation on each backend
# ---------------------------------------------------------------------------


def test_condition_on_each_backend(people):
    validation, step = _step(people, "age >= 18 OR age IS NULL")

    assert not step.eval_error
    assert (step.n, step.n_passed, step.n_failed) == (4, 3, 1)


def test_null_results_fail_by_default(people):
    _, step = _step(people, "age >= 18")

    assert (step.n_passed, step.n_failed) == (2, 2)


def test_na_pass_lets_null_results_pass(people):
    _, step = _step(people, "age >= 18", na_pass=True)

    assert (step.n_passed, step.n_failed) == (3, 1)


def test_condition_on_several_columns(people):
    _, step = _step(people, "end_date >= start_date AND name <> 'Cy'")

    # Bo's dates are in the wrong order, and Cy is excluded by name
    assert (step.n_passed, step.n_failed) == (2, 2)


def test_quotes_and_comments_in_the_condition(people):
    # Parentheses and semicolons inside a string or a comment aren't counted
    _, step = _step(people, "name <> ')' AND name <> ';(' -- a note (with a parenthesis")

    assert not step.eval_error
    assert step.n_passed == 4


@pytest.mark.parametrize("table", ["polars", "pyarrow"])
def test_extract_has_the_failing_rows(table):
    tbl = TABLES[table]()
    validation, _ = _step(tbl, "age >= 18 OR age IS NULL")

    extract = validation.get_data_extracts(i=1, frame=True)

    assert type(extract).__module__.split(".")[0] == type(tbl).__module__.split(".")[0]
    extract = pl.from_arrow(extract) if table == "pyarrow" else extract
    assert extract["_row_num_"].to_list() == [1]
    assert extract["name"].to_list() == ["Ann"]


def test_lazyframe_result_is_lazy():
    results = col_vals_sql(_polars_lazy(), "age > 1")

    assert isinstance(results, pl.LazyFrame)
    assert results.collect()["pb_is_good_"].to_list() == [True, True, False, True]


def test_pyarrow_result_stays_pyarrow():
    pa = pytest.importorskip("pyarrow")

    results = col_vals_sql(_pyarrow(), "age > 15", na_pass=True)

    assert isinstance(results, pa.Table)
    assert results.column("pb_is_good_").to_pylist() == [False, True, True, True]


def test_sqlite_integer_result_is_boolean():
    results = col_vals_sql(_ibis_sqlite(), "age > 15")

    assert results.schema()["pb_is_good_"].is_boolean()
    assert results.to_pyarrow().column("pb_is_good_").to_pylist() == [False, True, False, True]


@pytest.mark.parametrize("table", ["ibis-duckdb", "ibis-sqlite"])
def test_null_result_in_the_first_row(table):
    # SQLite takes the type of a query's column from its first row, which has no type if it's NULL
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect() if table == "ibis-duckdb" else ibis.sqlite.connect()
    tbl = con.create_table("ages", pl.DataFrame({"age": [None, 20, 10, 30]}).to_arrow())

    _, step = _step(tbl, "age > 15")
    assert step.eval_error is None, _note_text(step)
    assert (step.n, step.n_passed, step.n_failed) == (4, 2, 2)

    _, step = _step(tbl, "age > 15", na_pass=True)
    assert (step.n_passed, step.n_failed) == (3, 1)

    # (and a result that isn't boolean is named by its type)
    _, step = _step(tbl, "age + 0.5")
    assert step.eval_error is True
    assert "must evaluate to boolean values" in _note_text(step)
    if table == "ibis-sqlite":
        assert "Float64" in _note_text(step)

    # (a result that's NULL in every row fails in every row)
    _, step = _step(tbl, "age > NULL")
    assert (step.n_passed, step.n_failed) == (0, 4)


@pytest.mark.parametrize("table", ["polars", "pyarrow"])
@pytest.mark.parametrize("condition", ["TRUE", "1 = 1", "COUNT(*) > 0"])
def test_condition_without_columns(table, condition):
    # A constant (or an aggregate) is the result of every row, on pyarrow as on Polars
    _, step = _step(TABLES[table](), condition)

    assert step.eval_error is None, _note_text(step)
    assert (step.n, step.n_passed) == (4, 4)


def test_pre_and_segments():
    validation = (
        pb.Validate(data=_polars())
        .col_vals_sql("age_plus >= 18", pre=lambda df: df.with_columns(age_plus=pl.col("age") + 5))
        .col_vals_sql("age >= 18 OR age IS NULL", segments=("name", ["Ann", "Bo"]))
        .interrogate()
    )

    pre_step, ann_step, bo_step = validation.validation_info

    # 10 + 5 and a null age fail
    assert (pre_step.n_passed, pre_step.n_failed) == (2, 2)
    assert (ann_step.n, ann_step.n_failed) == (1, 1)
    assert (bo_step.n, bo_step.n_failed) == (1, 0)


def test_pre_on_an_ibis_table():
    tbl = _ibis_duckdb()
    validation = (
        pb.Validate(data=tbl)
        .col_vals_sql("age >= 18", pre=lambda t: t.filter(t.age.notnull()))
        .interrogate()
    )

    step = validation.validation_info[0]

    assert (step.n, step.n_passed, step.n_failed) == (3, 2, 1)


def test_thresholds_and_actions():
    validation = (
        pb.Validate(data=_polars())
        .col_vals_sql("age >= 18", thresholds=pb.Thresholds(warning=1, error=2))
        .interrogate()
    )

    step = validation.validation_info[0]

    assert step.warning is True
    assert step.error is True
    assert step.critical is None or step.critical is False


# ---------------------------------------------------------------------------
# Strict parsing and evaluation errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "condition, message",
    [
        ("age > 1 garbage", ""),
        ("age > 18 AN name IS NOT NULL", ""),
        ("age > 1; age < 5", "';'"),
        ("age > 1); DROP TABLE people; --", "')'"),
        ("age > 1) OR (1 = 1", "')'"),
        ("(age > 1", "'('"),
        ("age > (SELECT AVG(age) FROM people)", ""),
    ],
)
def test_condition_must_be_a_single_expression(people, condition, message):
    validation, step = _step(people, condition)

    assert step.eval_error is True
    assert step.active is False
    assert message in _note_text(step)


def test_ibis_rejects_a_subquery_and_a_query():
    tbl = _ibis_duckdb()

    _, step = _step(tbl, "age IN (SELECT age FROM people)")
    assert step.eval_error is True
    assert "without a query or a subquery" in _note_text(step)

    _, step = _step(tbl, "SELECT 1")
    assert step.eval_error is True


@pytest.mark.parametrize("table", ["ibis-memtable", "ibis-duckdb", "ibis-sqlite"])
def test_ibis_aggregate_must_be_in_a_window(table):
    # (SQLite would otherwise give a single row for the whole query)
    _, step = _step(TABLES[table](), "age > AVG(age)")
    assert step.eval_error is True
    assert "AVG(age) OVER ()" in _note_text(step)

    _, step = _step(TABLES[table](), "age > AVG(age) OVER ()")
    assert (step.n, step.n_passed) == (4, 1)


def test_polars_aggregate_is_over_the_whole_table():
    _, step = _step(_polars(), "age > AVG(age)")

    assert (step.n, step.n_passed) == (4, 1)


def test_ibis_condition_cant_add_to_the_query():
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    tbl = con.create_table("people", pl.DataFrame(PEOPLE).to_arrow())

    _, step = _step(tbl, "age > 1); DROP TABLE people; --")

    assert step.eval_error is True
    assert "people" in con.list_tables()


def test_missing_column(people):
    _, step = _step(people, "height > 100")

    assert step.eval_error is True
    assert "couldn't be evaluated" in _note_text(step)


@pytest.mark.parametrize("table", [name for name in TABLES if name != "ibis-sqlite"])
def test_non_boolean_result(table):
    # (SQLite gives integers for boolean results, so an integer result is read as a boolean)
    _, step = _step(TABLES[table](), "age + 1")

    assert step.eval_error is True


def test_pandas_is_an_evaluation_error():
    pd = pytest.importorskip("pandas")

    _, step = _step(pd.DataFrame({"age": [10, 20]}), "age > 15")

    assert step.eval_error is True
    assert "pandas DataFrame" in _note_text(step)
    assert "col_vals_expr()" in _note_text(step)


def test_other_steps_still_run_after_an_evaluation_error():
    validation = (
        pb.Validate(data=_polars())
        .col_vals_sql("age > 1 garbage")
        .col_vals_sql("age > 1", na_pass=True)
        .interrogate()
    )

    assert validation.validation_info[0].eval_error is True
    assert validation.validation_info[1].all_passed is True


@pytest.mark.parametrize("table", ["polars", "polars-lazy", "ibis-duckdb"])
def test_error_that_depends_on_the_data(table):
    # A lazy table evaluates the condition only when the results are counted, which is where its
    # error used to be raised (out of `interrogate()`, so that no other step ran)
    validation = (
        pb.Validate(data=TABLES[table]())
        .col_vals_sql("CAST(name AS INTEGER) > 1")
        .col_vals_sql("age > 1", na_pass=True)
        .interrogate()
    )

    step = validation.validation_info[0]
    assert step.eval_error is True
    assert step.active is False
    assert "The SQL condition couldn't be evaluated" in _note_text(step)
    assert validation.validation_info[1].all_passed is True


@pytest.mark.parametrize("table", ["polars-lazy", "ibis-duckdb"])
def test_error_that_depends_on_the_data_in_a_lazy_step(table):
    # The same for a step's expression, a `pb.where()` filter, and a `pre=` function
    tbl = TABLES[table]()
    if table == "polars-lazy":
        expr = pl.col("name").cast(pl.Int64) > 1
        pre = lambda df: df.with_columns(age=pl.col("name").cast(pl.Int64))  # noqa: E731
    else:
        expr = tbl.name.cast("int64") > 1
        pre = lambda t: t.mutate(age=t.name.cast("int64"))  # noqa: E731
    validation = (
        pb.Validate(data=tbl)
        .col_vals_expr(expr=expr)
        .col_vals_gt(columns="age", value=0, pre=pb.where("CAST(name AS INTEGER) > 1"))
        .col_vals_gt(columns="age", value=0, pre=pre)
        .col_vals_not_null(columns="name")
        .interrogate()
    )

    notes = [_note_text(step) for step in validation.validation_info]
    assert [step.eval_error for step in validation.validation_info] == [True, True, True, None]
    assert "The expr= expression couldn't be evaluated" in notes[0]
    assert (
        "The pre= filter couldn't be applied: the SQL condition couldn't be evaluated" in notes[1]
    )
    assert "couldn't be" in notes[2] and "pre= function" in notes[2]
    assert validation.validation_info[3].all_passed is True


@pytest.mark.parametrize(
    "condition, error",
    [
        (None, TypeError),
        (1, TypeError),
        (["a > 1"], TypeError),
        ("", ValueError),
        ("  ", ValueError),
    ],
)
def test_condition_argument_is_checked(condition, error):
    with pytest.raises(error):
        pb.Validate(data=_polars()).col_vals_sql(condition)


def test_na_pass_argument_is_checked():
    with pytest.raises(ValueError):
        pb.Validate(data=_polars()).col_vals_sql("age > 1", na_pass="yes")


@pytest.mark.parametrize(
    "condition",
    [
        "a > 1",
        "name = 'x)'",
        "name = 'it''s ('",
        'name = "x("',
        "`a(b` > 1",
        "a > 1 -- (",
        "a > 1 /* ) */",
        "(a > 1) AND (b < 2)",
    ],
)
def test_sql_delimiters_accepted(condition):
    _check_sql_delimiters(condition)


@pytest.mark.parametrize(
    "condition, backslash_escapes",
    [
        ("a > 1)", False),
        ("(a > 1", False),
        ("a > 1; b > 2", False),
        ("a > 1) OR (b > 2", False),
        (r"name = 'it\'s' OR a > 1)", True),
    ],
)
def test_sql_delimiters_rejected(condition, backslash_escapes):
    with pytest.raises(StepEvaluationError):
        _check_sql_delimiters(condition, backslash_escapes=backslash_escapes)


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------


def test_report_shows_the_condition_and_its_columns():
    validation = (
        pb.Validate(data=_polars())
        .col_vals_sql("age < 18 AND name <> 'x'", brief=True)
        .interrogate()
    )

    html = validation.get_tabular_report().as_raw_html()

    # The condition is escaped, with the whole of it in a tooltip
    assert (
        '<span title="age &lt; 18 AND name &lt;&gt; &#x27;x&#x27;">'
        "age &lt; 18 AND name &lt;&gt; &#x27;x&#x27;</span>"
    ) in html
    assert "age, name" in html
    assert "COLUMN EXPR" not in html
    assert "Expect that each row meets the SQL condition" in html


def test_report_before_interrogation():
    html = (
        pb.Validate(data=_polars())
        .col_vals_sql("end_date >= start_date")
        .get_tabular_report()
        .as_raw_html()
    )

    assert "end_date, start_date" in html
    assert "end_date &gt;= start_date" in html


def test_autobrief_text():
    validation = pb.Validate(data=_polars()).col_vals_sql("age >= 18", brief=True).interrogate()

    assert validation.validation_info[0].autobrief == (
        "Expect that each row meets the SQL condition `age >= 18`."
    )


def test_autobrief_with_backticks_and_newlines():
    validation = (
        pb.Validate(data=_polars(), brief=True).col_vals_sql("`age`\n  >= 18").interrogate()
    )

    autobrief = validation.validation_info[0].autobrief

    assert "`` `age` >= 18 ``" in autobrief


@pytest.mark.parametrize(
    "condition, expected",
    [
        (
            "age >= 18 -- adults\nAND name IS NOT NULL",
            "age >= 18 /* adults */ AND name IS NOT NULL",
        ),
        ("age >= 18 --\nOR age IS NULL", "age >= 18 OR age IS NULL"),
        ("age -- one\n-- two\n>= 18", "age /* one */ /* two */ >= 18"),
        ("age >= 18 -- at the end", "age >= 18 /* at the end */"),
        ("age >= 18 -- a */ in it\nOR 1 = 1", "age >= 18 /* a * / in it */ OR 1 = 1"),
        ("name = 'a -- b'\nOR name = 'it''s -- c'", "name = 'a -- b' OR name = 'it''s -- c'"),
        ('"x--y" > 1 OR `a--b` > 1', '"x--y" > 1 OR `a--b` > 1'),
        ("age >= 18 /* -- kept */\nAND age < 65", "age >= 18 /* -- kept */ AND age < 65"),
        ("age\n  >=\t18", "age >= 18"),
    ],
)
def test_sql_on_one_line(condition, expected):
    assert _sql_on_one_line(condition) == expected


def test_reports_show_a_condition_with_comments_on_one_line():
    """Before, the rest of a condition after a `--` comment looked like part of the comment."""
    condition = "age >= 18 -- adults\nOR age IS NULL"
    validation = (
        pb.Validate(data=_polars(), brief=True)
        .col_vals_sql(condition)
        .col_vals_not_null(columns="name", pre=pb.where("age > 0 -- known ages\nOR name = 'x'"))
        .interrogate()
    )

    shown = "age &gt;= 18 /* adults */ OR age IS NULL"
    assert validation.validation_info[0].autobrief.endswith(
        "`age >= 18 /* adults */ OR age IS NULL`."
    )
    # The tooltip has the condition as it was written
    assert f'<span title="age &gt;= 18 -- adults\nOR age IS NULL">{shown}</span>' in (
        validation.get_tabular_report().as_raw_html()
    )
    assert shown in validation.get_step_report(i=1).as_raw_html()

    note = validation.validation_info[1].notes["pre_applied"]
    assert "(rows where age > 0 /* known ages */ OR name = 'x')" in note["text"]
    assert "<code>age &gt; 0 /* known ages */ OR name = &#x27;x&#x27;</code>" in note["markdown"]


def test_autobrief_in_another_language():
    validation = (
        pb.Validate(data=_polars(), lang="fr").col_vals_sql("age >= 18", brief=True).interrogate()
    )

    assert validation.validation_info[0].autobrief.startswith("On s'attend")


def test_translations_cover_every_language():
    languages = set(EXPECT_FAIL_TEXT["col_vals_expr_expectation_text"])

    for key in ("col_vals_sql_expectation_text", "col_vals_sql_failure_text"):
        assert set(EXPECT_FAIL_TEXT[key]) == languages
        assert all("{condition_text}" in text for text in EXPECT_FAIL_TEXT[key].values())


def test_step_report():
    validation = (
        pb.Validate(data=_polars())
        .col_vals_sql("age >= 18 OR age IS NULL")
        .col_vals_sql("name IS NOT NULL")
        .interrogate()
    )

    failing = validation.get_step_report(i=1).as_raw_html()
    passing = validation.get_step_report(i=2).as_raw_html()

    assert "age &gt;= 18 OR age IS NULL" in failing
    assert "name IS NOT NULL" in passing


@pytest.mark.parametrize(
    "condition, expected",
    [
        ("age >= 18 OR age IS NULL", ["age"]),
        ("end_date >= start_date AND end_date IS NOT NULL", ["end_date", "start_date"]),
        ("1 = 1", []),
        (None, []),
    ],
)
def test_sql_condition_columns(condition, expected):
    assert _get_sql_condition_columns(condition) == expected


def test_sql_condition_columns_with_backticks():
    # Polars can't read Spark's backtick quoting, so sqlglot is used
    pytest.importorskip("sqlglot")

    assert _get_sql_condition_columns("`my col` > 1") == ["my col"]


# ---------------------------------------------------------------------------
# Serialization: code, YAML, steps, contracts, and results files
# ---------------------------------------------------------------------------


def test_to_code_and_to_yaml():
    validation = (
        pb.Validate(data=_polars(), tbl_name="people")
        .col_vals_sql("age >= 18 OR age IS NULL")
        .col_vals_sql("name <> 'x'", na_pass=True, thresholds=1)
    )

    code = validation.to_code()
    yaml_text = validation.to_yaml()

    assert '.col_vals_sql(condition="age >= 18 OR age IS NULL")' in code
    assert "na_pass=True" in code
    assert "condition: age >= 18 OR age IS NULL" in yaml_text
    assert "condition: name <> 'x'" in yaml_text
    assert "placeholder" not in code


def test_yaml_runs_without_allow_python():
    yaml_text = """
    tbl: small_table
    steps:
      - col_vals_sql:
          condition: "c >= 3 OR c IS NULL"
      - col_vals_sql:
          condition: d > 1000
          na_pass: true
    """

    validation = pb.yaml_interrogate(yaml_text)

    assert [step.assertion_type for step in validation.validation_info] == ["col_vals_sql"] * 2
    assert all(not step.eval_error for step in validation.validation_info)
    assert validation.validation_info[1].na_pass is True


def test_yaml_condition_is_never_python():
    # A condition that looks like Python is passed to the step as a string (and fails as SQL)
    yaml_text = """
    tbl: small_table
    steps:
      - col_vals_sql:
          condition: __import__('os').getcwd() != ''
    """

    validation = pb.yaml_interrogate(yaml_text)

    step = validation.validation_info[0]
    assert step.values == "__import__('os').getcwd() != ''"
    assert step.eval_error is True


def test_yaml_round_trip():
    validation = (
        pb.Validate(data=pb.load_dataset("small_table"), tbl_name="small_table")
        .col_vals_sql("c >= 3 OR c IS NULL")
        .col_vals_sql("d > 1000", na_pass=True, brief="Large d")
    )

    reloaded = pb.yaml_interrogate(validation.to_yaml())

    assert [step.values for step in reloaded.validation_info] == [
        "c >= 3 OR c IS NULL",
        "d > 1000",
    ]
    assert reloaded.validation_info[1].na_pass is True


def test_yaml_to_python():
    yaml_text = """
    tbl: small_table
    steps:
      - col_vals_sql:
          condition: "c >= 3"
          na_pass: true
    """

    code = pb.yaml_to_python(yaml_text)

    assert '.col_vals_sql(condition="c >= 3", na_pass=True)' in code


def test_steps_and_step():
    steps = pb.Steps().col_vals_sql("age >= 18", na_pass=True)
    step_list = [pb.Step("col_vals_sql", condition="end_date >= start_date")]

    validation = (
        pb.Validate(data=_polars())
        .add_steps(steps)
        .add_steps(pb.Steps(steps=step_list))
        .interrogate()
    )

    first, second = validation.validation_info
    assert (first.values, first.na_pass, first.n_failed) == ("age >= 18", True, 1)
    assert (second.values, second.n_failed) == ("end_date >= start_date", 1)


def test_contract_round_trip(tmp_path):
    contract = pb.Contract(
        name="people",
        steps=[pb.Step("col_vals_sql", condition="age >= 18 OR age IS NULL")],
    )

    path = tmp_path / "contract.yaml"
    contract.to_yaml(path)
    reloaded = pb.Contract.from_yaml(path)

    assert reloaded == contract
    validation = reloaded.validate(_polars())
    assert validation.validation_info[0].n_failed == 1


def test_standard_round_trip(tmp_path):
    standard = pb.Standard(
        name="memberships",
        version="1.0.0",
        steps=[pb.Step("col_vals_sql", condition="end_date >= start_date", na_pass=True)],
    )

    path = tmp_path / "standard.yaml"
    standard.to_yaml(path)
    reloaded = pb.Standard.from_yaml(path)

    assert reloaded == standard
    result = reloaded.apply({"people": _polars()})
    step = result["people"].validation_info[0]
    assert (step.assertion_type, step.n_failed) == ("col_vals_sql", 1)


def test_results_file_round_trip(tmp_path):
    validation = (
        pb.Validate(data=_polars(), tbl_name="people")
        .col_vals_sql("age >= 18 OR age IS NULL")
        .interrogate()
    )

    pb.write_results(validation, filename="run", path=tmp_path)
    read_back = pb.read_results(tmp_path / "run.json")

    step = read_back.validation_info[0]
    assert step.values == "age >= 18 OR age IS NULL"
    assert step.n_failed == 1
    assert "age &gt;= 18 OR age IS NULL" in read_back.get_tabular_report().as_raw_html()


def test_step_key_depends_on_the_condition():
    def run(condition):
        validation = pb.Validate(data=_polars()).col_vals_sql(condition).interrogate()
        return validation.validation_info[0].sha1

    assert run("age > 1") == run("age > 1")
    assert run("age > 1") != run("age > 2")
    assert run("age > 1") is not None


def test_mcp_supports_the_step():
    from pointblank.mcp._utils import SUPPORTED_VALIDATION_TYPES, get_supported_validations

    validation = pb.Validate(data=_polars())

    assert "col_vals_sql" in SUPPORTED_VALIDATION_TYPES
    assert get_supported_validations(validation)["col_vals_sql"] == validation.col_vals_sql


# ---------------------------------------------------------------------------
# PySpark
# ---------------------------------------------------------------------------


def _spark_available() -> bool:
    if os.environ.get("SKIP_PYSPARK_TESTS", "").lower() in ("true", "1", "yes"):
        return False
    try:
        import pyspark  # noqa: F401
    except ImportError:
        return False
    check = subprocess.run(
        [
            sys.executable,
            "-c",
            "from pyspark.sql import SparkSession; "
            "s = SparkSession.builder.appName('check').master('local[1]')"
            ".config('spark.ui.enabled','false').getOrCreate(); s.stop()",
        ],
        capture_output=True,
        timeout=60,
    )
    return check.returncode == 0


@pytest.fixture(scope="module")
def spark_people():
    if not _spark_available():
        pytest.skip("PySpark not available")

    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.appName("PointblankSQLTests")
        .master("local[1]")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    return spark.createDataFrame(
        [(row["name"], row["age"]) for row in pl.DataFrame(PEOPLE).iter_rows(named=True)],
        schema="name string, age int",
    )


def test_pyspark_condition(spark_people):
    _, step = _step(spark_people, "age >= 18 OR age IS NULL")
    assert (step.n_passed, step.n_failed) == (3, 1)

    _, step = _step(spark_people, "age >= 18", na_pass=True)
    assert (step.n_passed, step.n_failed) == (3, 1)

    _, step = _step(spark_people, r"name <> 'it\'s (' AND `age` > 15")
    assert (step.n_passed, step.n_failed) == (2, 2)

    _, step = _step(spark_people, "age > AVG(age) OVER ()")
    assert (step.n_passed, step.n_failed) == (1, 3)


@pytest.mark.parametrize(
    "condition",
    [
        "age > 1 garbage",
        "age > 1; age < 5",
        "age > 1) OR (1 = 1",
        "age > (SELECT 1)",
        "age > AVG(age)",
        "height > 1",
    ],
)
def test_pyspark_errors(spark_people, condition):
    _, step = _step(spark_people, condition)

    assert step.eval_error is True


def test_pyspark_extract(spark_people):
    validation, _ = _step(spark_people, "age >= 18 OR age IS NULL")

    extract = validation.get_data_extracts(i=1, frame=True)

    # Extracts from PySpark are collected to a local DataFrame
    assert list(extract["name"]) == ["Ann"]


def test_docstring_example_counts():
    tbl = pl.DataFrame(
        {
            "name": ["Ann", "Bo", "Cy", "Di", "Ed"],
            "age": [34, 17, None, 52, 26],
            "start_date": [
                date(2024, 1, 5),
                date(2024, 3, 1),
                date(2024, 6, 2),
                date(2024, 8, 9),
                date(2024, 9, 30),
            ],
            "end_date": [
                date(2024, 12, 31),
                date(2024, 2, 1),
                date(2025, 6, 1),
                date(2025, 8, 8),
                date(2025, 9, 29),
            ],
        }
    )

    validation = (
        pb.Validate(data=tbl)
        .col_vals_sql("age >= 18 OR age IS NULL")
        .col_vals_sql("end_date >= start_date")
        .col_vals_sql("age >= 18", na_pass=True)
        .interrogate()
    )

    assert [step.n_failed for step in validation.validation_info] == [1, 1, 1]
    assert re.search(r"Bo", str(validation.get_data_extracts(i=2)))
