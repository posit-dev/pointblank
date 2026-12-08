from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys

import pytest

import pointblank as pb
from pointblank._constants_translations import NOTES_TEXT
from pointblank._interrogation import StepEvaluationError
from pointblank.preprocessing import _is_row_preserving, _SqlFilter

pl = pytest.importorskip("polars")


ORDERS = {
    "order_id": [1, 2, 3, 4, 5],
    "amount": [25.0, -5.0, -10.0, 40.0, -1.0],
    "status": ["paid", "paid", "open", "paid", None],
}


def _polars():
    return pl.DataFrame(ORDERS)


def _polars_lazy():
    return pl.LazyFrame(ORDERS)


def _pyarrow():
    pytest.importorskip("pyarrow")
    return pl.DataFrame(ORDERS).to_arrow()


def _ibis_memtable():
    ibis = pytest.importorskip("ibis")
    return ibis.memtable(pl.DataFrame(ORDERS).to_arrow())


def _ibis_duckdb():
    ibis = pytest.importorskip("ibis")
    pytest.importorskip("duckdb")
    con = ibis.duckdb.connect()
    return con.create_table("orders", pl.DataFrame(ORDERS).to_arrow())


def _ibis_sqlite():
    ibis = pytest.importorskip("ibis")
    con = ibis.sqlite.connect()
    return con.create_table("orders", pl.DataFrame(ORDERS).to_arrow())


TABLES = {
    "polars": _polars,
    "polars-lazy": _polars_lazy,
    "pyarrow": _pyarrow,
    "ibis-memtable": _ibis_memtable,
    "ibis-duckdb": _ibis_duckdb,
    "ibis-sqlite": _ibis_sqlite,
}


@pytest.fixture(params=list(TABLES), ids=list(TABLES))
def orders(request):
    return TABLES[request.param]()


def _step(tbl, condition, **kwargs):
    validation = (
        pb.Validate(data=tbl)
        .col_vals_gt(columns="amount", value=0, pre=pb.where(condition), **kwargs)
        .interrogate()
    )
    return validation, validation.validation_info[0]


def _note_text(step) -> str:
    return " ".join(note["text"] for note in (step.notes or {}).values())


def _n_rows(tbl) -> int:
    return pb.get_row_count(tbl)


# ---------------------------------------------------------------------------
# The filter
# ---------------------------------------------------------------------------


def test_filter_on_each_backend(orders):
    _, step = _step(orders, "status = 'paid'")

    assert step.eval_error is None
    assert (step.n, step.n_passed, step.n_failed) == (3, 2, 1)


def test_null_condition_drops_the_row(orders):
    # The order with a null status is neither kept nor an error
    _, step = _step(orders, "status <> 'open'")

    assert (step.n, step.n_failed) == (3, 1)


def test_condition_on_several_columns(orders):
    _, step = _step(orders, "status = 'paid' AND order_id > 1")

    assert (step.n, step.n_failed) == (2, 1)


def test_filter_called_on_a_table():
    keep_paid = pb.where("status = 'paid'")

    assert keep_paid(_polars())["order_id"].to_list() == [1, 2, 4]
    assert isinstance(keep_paid(_polars_lazy()), pl.LazyFrame)


def test_pyarrow_result_keeps_its_types():
    tbl = _pyarrow()

    result = pb.where("status = 'paid'")(tbl)

    assert type(result) is type(tbl)
    assert result.schema.equals(tbl.schema)
    assert result.num_rows == 3


def test_sqlite_integer_condition():
    # SQLite has no boolean type, so its conditions give 0 and 1
    assert _n_rows(pb.where("amount > 0")(_ibis_sqlite())) == 2


def test_sqlite_null_condition_in_the_first_row():
    # (SQLite takes the type of a query's column from its first row, which has no type if it's
    # NULL, so the filter was an evaluation error)
    ibis = pytest.importorskip("ibis")
    tbl = ibis.sqlite.connect().create_table("orders", pl.DataFrame(ORDERS).reverse().to_arrow())

    assert _n_rows(pb.where("status <> 'open'")(tbl)) == 3
    _, step = _step(tbl, "status <> 'open'")
    assert step.eval_error is None, _note_text(step)
    assert (step.n, step.n_passed) == (3, 2)


def test_empty_result():
    # As for any `pre=` that leaves no rows, the step can't be evaluated, and the note says why
    _, step = _step(_polars(), "status = 'shipped'")

    assert step.eval_error is True
    assert step.n == 0
    assert "[5 rows, 3 columns] → [0 rows, 3 columns]" in _note_text(step)


def test_filter_with_col_vals_sql():
    validation = (
        pb.Validate(data=_polars())
        .col_vals_sql("amount > 0", pre=pb.where("status = 'paid'"))
        .interrogate()
    )

    step = validation.validation_info[0]
    assert (step.n, step.n_failed) == (3, 1)


def test_filter_with_a_column_selector():
    validation = (
        pb.Validate(data=_polars())
        .col_vals_not_null(columns=pb.starts_with("st"), pre=pb.where("amount > 0"))
        .interrogate()
    )

    step = validation.validation_info[0]
    assert (step.column, step.n, step.n_failed) == ("status", 2, 0)


def test_segments_come_from_the_filtered_rows():
    validation = (
        pb.Validate(data=_polars())
        .col_vals_gt(columns="amount", value=0, pre=pb.where("amount < 30"), segments="status")
        .interrogate()
    )

    # The order with `amount` 40 isn't in the segments; the null status is a segment of its own
    segments = {step.segments: (step.n, step.n_failed) for step in validation.validation_info}
    assert segments[("status", "paid")] == (2, 1)
    assert segments[("status", "open")] == (1, 1)


def test_filter_is_row_preserving():
    assert _is_row_preserving(pb.where("a > 1"))


@pytest.mark.parametrize("table", ["polars", "ibis-duckdb"])
def test_row_flags_and_sundered_data(table):
    validation = (
        pb.Validate(data=TABLES[table]())
        .col_vals_gt(columns="amount", value=0, pre=pb.where("status = 'paid'"))
        .interrogate()
    )

    flags = validation.get_row_flags()
    if table == "ibis-duckdb":
        flags = pl.from_pandas(flags.execute())
    flags = flags.sort("order_id")

    # Orders 3 and 5 have negative amounts, but they aren't paid orders so they weren't checked
    assert flags["pb_failed_1_"].to_list() == [False, True, False, False, False]
    assert flags["pb_row_score_"].is_null().to_list() == [False, False, True, False, True]

    failed = validation.get_sundered_data(type="fail")
    if table == "ibis-duckdb":
        failed = pl.from_pandas(failed.execute())
    assert failed["order_id"].to_list() == [2]


def test_table_with_the_filter_column_name():
    tbl = _polars().with_columns(pb_where_=pl.lit(1))

    _, step = _step(tbl, "status = 'paid'")

    assert step.eval_error is True
    assert "pb_where_" in _note_text(step)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "condition, message",
    [
        ("status = 'paid' garbage", "couldn't be evaluated"),
        ("status = 'paid'; DROP TABLE orders", "has a ';'"),
        ("status = 'paid') OR (1 = 1", "without a matching"),
        ("height > 1", "couldn't be evaluated"),
        ("amount + 1", "boolean values"),
    ],
)
def test_condition_errors(orders, condition, message):
    if condition == "amount + 1" and "sqlite" in str(type(orders)).lower():
        pytest.skip("SQLite reads any number as a condition")

    validation, step = _step(orders, condition)

    assert step.eval_error is True
    assert step.active is False
    assert step.n is None
    note = _note_text(step)
    assert note.startswith("The pre= filter couldn't be applied: ")
    if not (message == "couldn't be evaluated" and "ibis" in type(orders).__module__):
        assert message in note


@pytest.mark.parametrize("table", ["ibis-memtable", "ibis-duckdb", "ibis-sqlite"])
def test_ibis_rejects_subqueries_and_aggregates(table):
    _, step = _step(TABLES[table](), "amount > (SELECT 1)")
    assert "without a query or a subquery" in _note_text(step)

    _, step = _step(TABLES[table](), "amount > AVG(amount)")
    assert "only be used here in a window" in _note_text(step)

    _, step = _step(TABLES[table](), "amount > AVG(amount) OVER ()")
    assert step.eval_error is None


def test_sqlite_condition_cant_add_to_the_query():
    _, step = _step(_ibis_sqlite(), "1 = 1)) UNION SELECT * FROM orders --")

    assert step.eval_error is True


def test_pandas_is_an_evaluation_error():
    pd = pytest.importorskip("pandas")

    _, step = _step(pd.DataFrame(ORDERS), "status = 'paid'")

    assert step.eval_error is True
    assert "pandas DataFrame" in _note_text(step)


def test_other_steps_still_run():
    validation = (
        pb.Validate(data=_polars())
        .col_vals_gt(columns="amount", value=0, pre=pb.where("height > 1"))
        .col_vals_not_null(columns="order_id")
        .interrogate()
    )

    first, second = validation.validation_info
    assert first.eval_error is True
    assert (second.eval_error, second.n_passed) == (None, 5)


def test_failing_pre_function_has_a_note():
    validation = (
        pb.Validate(data=_polars())
        .col_vals_gt(columns="amount", value=0, pre=lambda df: df.filter(pl.col("height") > 1))
        .interrogate()
    )

    step = validation.validation_info[0]
    assert step.eval_error is True
    assert step.notes is not None
    assert step.notes["eval_error"]["text"].startswith("The pre= function couldn't be applied (")
    assert "height" in step.notes["eval_error"]["text"]


def test_filter_errors_outside_a_validation():
    with pytest.raises(StepEvaluationError, match="has a ';'"):
        pb.where("amount > 0; DROP TABLE orders")(_polars())


@pytest.mark.parametrize(
    "condition, error",
    [
        (1, TypeError),
        (None, TypeError),
        (pl.col("a") > 1, TypeError),
        ("", ValueError),
        ("  ", ValueError),
    ],
)
def test_condition_argument_is_checked(condition, error):
    with pytest.raises(error):
        pb.where(condition)


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------


def test_note_gives_the_condition():
    _, step = _step(_polars(), "status = 'paid'")

    note = step.notes["pre_applied"]
    assert note["text"] == (
        "Precondition applied (rows where status = 'paid'): table dimensions "
        "[5 rows, 3 columns] → [3 rows, 3 columns]."
    )
    assert "<code>status = &#x27;paid&#x27;</code>" in note["markdown"]


def test_note_when_no_rows_are_left_out():
    _, step = _step(_polars(), "order_id > 0")

    # The note for a filter always gives the table dimensions
    assert "(rows where order_id > 0): table dimensions" in _note_text(step)
    assert "<strong>" not in step.notes["pre_applied"]["markdown"]


def test_note_escapes_the_condition():
    _, step = _step(_polars(), "status <> '<b>'")

    assert "&lt;b&gt;" in step.notes["pre_applied"]["markdown"]
    assert "<b>" not in step.notes["pre_applied"]["markdown"]


def test_note_in_another_language():
    validation = (
        pb.Validate(data=_polars(), locale="fr")
        .col_vals_gt(columns="amount", value=0, pre=pb.where("status = 'paid'"))
        .interrogate()
    )

    markdown = validation.validation_info[0].notes["pre_applied"]["markdown"]
    assert markdown.startswith("Précondition appliquée (lignes où <code>")


def test_translations_cover_every_language():
    entry = NOTES_TEXT["precondition_rows_where"]

    assert set(entry) == set(NOTES_TEXT["precondition_applied"])
    assert all("{condition}" in text for text in entry.values())


def test_report_shows_the_note():
    validation, _ = _step(_polars(), "status = 'paid'")

    html = validation.get_tabular_report().as_raw_html()

    assert "rows where <code>status = 'paid'</code>" in html


def test_json_report():
    validation, _ = _step(_polars(), "status = 'paid'")

    report = json.loads(validation.get_json_report())

    assert report[0]["pre"] == """pb.where("status = 'paid'")"""


# ---------------------------------------------------------------------------
# The object
# ---------------------------------------------------------------------------


def test_repr_equality_and_hash():
    keep_paid = pb.where("status = 'paid'")

    assert repr(keep_paid) == """pb.where("status = 'paid'")"""
    assert keep_paid == pb.where("status = 'paid'")
    assert keep_paid != pb.where("status = 'open'")
    assert hash(keep_paid) == hash(pb.where("status = 'paid'"))
    assert len({keep_paid, pb.where("status = 'paid'")}) == 1


def test_repr_is_code_for_any_condition():
    condition = "name = 'it''s' AND note = \"a\\b\" AND city = 'Zürich'"

    keep = pb.where(condition)

    assert eval(repr(keep), {"pb": pb}) == keep
    assert "Zürich" in repr(keep)


def test_pickle():
    keep_paid = pb.where("status = 'paid'")

    restored = pickle.loads(pickle.dumps(keep_paid))

    assert restored == keep_paid
    assert restored(_polars()).height == 3


# ---------------------------------------------------------------------------
# Everywhere else a `pre=` goes
# ---------------------------------------------------------------------------


def _orders_validation():
    return (
        pb.Validate(data=pb.load_dataset("small_table"), tbl_name="small_table")
        .col_vals_gt(columns="d", value=1000, pre=pb.where("f = 'high'"))
        .col_vals_not_null(columns="c", pre=pb.where("a > 2 -- big ones"))
    )


def test_to_code_and_to_yaml():
    validation = _orders_validation()

    code = validation.to_code()
    yaml_text = validation.to_yaml()

    assert """pre=pb.where("f = 'high'")""" in code
    assert """pre=pb.where("a > 2 -- big ones")""" in code
    assert """pre: pb.where("f = 'high'")""" in yaml_text
    assert "placeholder" not in code
    assert "dropped" not in code


def test_to_code_runs():
    code = _orders_validation().to_code()
    code = code.replace("your_data", 'pb.load_dataset("small_table")')

    namespace: dict = {}
    exec(code, namespace)

    steps = namespace["validation"].validation_info
    assert [step.pre for step in steps] == [pb.where("f = 'high'"), pb.where("a > 2 -- big ones")]


def test_yaml_runs_without_allow_python():
    yaml_text = """
    tbl: small_table
    steps:
      - col_vals_gt:
          columns: d
          value: 1000
          pre: pb.where("f = 'high'")
    """

    validation = pb.yaml_interrogate(yaml_text)

    step = validation.validation_info[0]
    assert step.pre == pb.where("f = 'high'")
    assert (step.n, step.eval_error) == (6, None)


def test_yaml_round_trip():
    validation = _orders_validation()

    reloaded = pb.yaml_interrogate(validation.to_yaml())

    assert [step.pre for step in reloaded.validation_info] == [
        pb.where("f = 'high'"),
        pb.where("a > 2 -- big ones"),
    ]
    assert [step.n for step in reloaded.validation_info] == [6, 9]


def test_yaml_condition_isnt_python():
    # The filter's argument must be a string literal, so nothing else is run
    yaml_text = """
    tbl: small_table
    steps:
      - col_vals_gt:
          columns: d
          value: 1000
          pre: pb.where(__import__("os").getcwd())
    """

    with pytest.raises(pb.yaml.YAMLValidationError, match="allow_python"):
        pb.yaml_interrogate(yaml_text)


def test_yaml_to_python():
    yaml_text = """
    tbl: small_table
    steps:
      - col_vals_gt:
          columns: d
          value: 1000
          pre: pb.where("f = 'high'")
    """

    code = pb.yaml_to_python(yaml_text)

    assert """pre=pb.where("f = 'high'")""" in code


def test_steps():
    steps = pb.Steps().col_vals_gt(columns="amount", value=0, pre=pb.where("status = 'paid'"))

    validation = pb.Validate(data=_polars()).add_steps(steps).interrogate()

    step = validation.validation_info[0]
    assert (step.n, step.n_failed) == (3, 1)


def test_contract():
    contract = pb.Contract(
        name="orders",
        steps=[pb.Step("col_vals_gt", columns="amount", value=0, pre=pb.where("status = 'paid'"))],
    )

    validation = contract.validate(_polars())

    step = validation.validation_info[-1]
    assert (step.n, step.n_failed) == (3, 1)


def test_standard_round_trip(tmp_path):
    standard = pb.Standard(
        name="orders",
        version="1.0.0",
        steps=[pb.Step("col_vals_gt", columns="amount", value=0, pre=pb.where("status = 'paid'"))],
    )

    path = tmp_path / "standard.yaml"
    standard.to_yaml(path)
    reloaded = pb.Standard.from_yaml(path)

    assert reloaded == standard
    step = reloaded.apply({"orders": _polars()})["orders"].validation_info[0]
    assert (step.n, step.n_failed) == (3, 1)


def test_results_file_round_trip(tmp_path):
    validation, _ = _step(_polars(), "status = 'paid'")

    pb.write_results(validation, filename="run", path=tmp_path)
    stored = json.loads((tmp_path / "run.json").read_text())
    read_back = pb.read_results(tmp_path / "run.json")

    assert stored["steps"][0]["pre"] == {"$type": "sql_filter", "condition": "status = 'paid'"}
    step = read_back.validation_info[0]
    assert isinstance(step.pre, _SqlFilter)
    assert step.pre == pb.where("status = 'paid'")
    assert (step.n, step.n_failed) == (3, 1)


def test_step_key_depends_on_the_condition():
    def run(condition):
        return _step(_polars(), condition)[1].sha1

    assert run("status = 'paid'") == run("status = 'paid'")
    assert run("status = 'paid'") != run("status = 'open'")
    assert run("status = 'paid'") is not None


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
def spark_orders():
    if not _spark_available():
        pytest.skip("PySpark not available")

    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.appName("PointblankWhereTests")
        .master("local[1]")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    return spark.createDataFrame(
        [tuple(row.values()) for row in pl.DataFrame(ORDERS).iter_rows(named=True)],
        schema="order_id int, amount double, status string",
    )


def test_pyspark_filter(spark_orders):
    validation, step = _step(spark_orders, "status = 'paid'")

    assert (step.n, step.n_failed) == (3, 1)

    flags = validation.get_row_flags().toPandas().sort_values("order_id")
    assert flags["pb_failed_1_"].to_list() == [False, True, False, False, False]

    _, step = _step(spark_orders, r"status <> 'it\'s' AND `amount` > -6")
    assert (step.n, step.n_failed) == (3, 1)


@pytest.mark.parametrize(
    "condition",
    ["status = 'paid' garbage", "amount > 1; amount < 5", "amount > (SELECT 1)", "height > 1"],
)
def test_pyspark_errors(spark_orders, condition):
    _, step = _step(spark_orders, condition)

    assert step.eval_error is True
    assert _note_text(step).startswith("The pre= filter couldn't be applied: ")
