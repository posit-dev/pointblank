from __future__ import annotations

import base64
import datetime
import json
import os
import re
import subprocess
import sys

import pytest

import pointblank as pb
from pointblank._utils import _nested_columns_as_text

pl = pytest.importorskip("polars")
nw = pytest.importorskip("narwhals")


# A table with a struct column (one struct with a null field, one null struct) and a list column
# (one empty list, one null list); the last row repeats the first row's nested values
ORDERS = {
    "id": [1, 2, 3, 4],
    "group": ["a", "b", "a", "b"],
    "address": [
        {"country": "CA", "zip": "K1A"},
        {"country": "US", "zip": None},
        None,
        {"country": "CA", "zip": "K1A"},
    ],
    "tags": [["gift", "sale"], [], None, ["gift", "sale"]],
}

SPARK_SCHEMA = (
    "id long, group string, address struct<country:string,zip:string>, tags array<string>"
)


def _polars():
    return pl.DataFrame(ORDERS)


def _polars_lazy():
    return pl.LazyFrame(ORDERS)


def _pyarrow():
    pytest.importorskip("pyarrow")
    return _polars().to_arrow()


def _pandas_arrow():
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    return _polars().to_pandas(use_pyarrow_extension_array=True)


def _ibis_duckdb():
    ibis = pytest.importorskip("ibis")
    pytest.importorskip("duckdb")
    con = ibis.duckdb.connect()
    return con.create_table("orders", _polars().to_arrow())


TABLES = {
    "polars": _polars,
    "polars-lazy": _polars_lazy,
    "pyarrow": _pyarrow,
    "pandas-arrow": _pandas_arrow,
    "ibis-duckdb": _ibis_duckdb,
}


@pytest.fixture(params=list(TABLES), ids=list(TABLES))
def orders(request):
    return TABLES[request.param]()


def _to_polars(tbl) -> pl.DataFrame:
    if hasattr(tbl, "toPandas"):
        tbl = tbl.toPandas()
    # (Polars 2 LazyFrames have an `execute()` method too, so Ibis tables are found by module)
    if type(tbl).__module__.startswith("ibis"):
        tbl = tbl.execute()
    return (
        pl.from_pandas(tbl)
        if hasattr(tbl, "iloc")
        else pl.DataFrame(nw.from_native(tbl).lazy().collect().to_native())
    )


def _cells(html: str) -> list[str]:
    return [re.sub(r"<[^>]+>", "", cell) for cell in re.findall(r"<td[^>]*>(.*?)</td>", html, re.S)]


def _csv_downloads(html: str) -> list[str]:
    return [
        base64.b64decode(encoded).decode("utf-8")
        for encoded in re.findall(r'data:text/csv;base64,([^"]+)"', html)
    ]


def _failing_validation(tbl):
    # The step is on a top-level column, so the failing rows have the nested values
    return pb.Validate(data=tbl).col_vals_gt(columns="id", value=1).interrogate()


# ---------------------------------------------------------------------------
# Reports on tables with nested columns
# ---------------------------------------------------------------------------


def test_preview_shows_nested_values_as_json(orders):
    cells = _cells(pb.preview(orders).as_raw_html())

    assert "{&quot;country&quot;: &quot;CA&quot;, &quot;zip&quot;: &quot;K1A&quot;}" in cells
    assert "{&quot;country&quot;: &quot;US&quot;, &quot;zip&quot;: null}" in cells
    assert "[&quot;gift&quot;, &quot;sale&quot;]" in cells
    assert "[]" in cells


def test_preview_of_a_nested_column_subset(orders):
    html = pb.preview(orders, columns_subset=["address"]).as_raw_html()

    assert "&quot;zip&quot;: null" in html


def test_step_report(orders):
    validation = _failing_validation(orders)

    html = validation.get_step_report(i=1).as_raw_html()

    # The failing row (`id` 1) is shown with its nested values
    assert "{&quot;country&quot;: &quot;CA&quot;, &quot;zip&quot;: &quot;K1A&quot;}" in _cells(html)


def test_csv_download_writes_nested_values_as_json(orders):
    validation = _failing_validation(orders)

    (csv_text,) = _csv_downloads(validation.get_tabular_report().as_raw_html())

    rows = pl.read_csv(csv_text.encode("utf-8"))
    assert rows["id"].to_list() == [1]
    assert json.loads(rows["address"][0]) == {"country": "CA", "zip": "K1A"}
    assert json.loads(rows["tags"][0]) == ["gift", "sale"]


def test_row_flags_and_sundered_data(orders):
    validation = (
        pb.Validate(data=orders)
        .col_vals_gt(columns="id", value=1)
        .col_vals_lt(
            columns="id",
            value=4,
            pre=pb.row_preserving(lambda dfn: dfn.filter(nw.col("id") > 1)),
        )
        .col_vals_gt(columns="id", value=2, segments="group")
        .interrogate()
    )

    flags = _to_polars(validation.get_row_flags()).sort("id")
    assert flags["pb_failed_1_"].to_list() == [True, False, False, False]
    assert flags["pb_failed_2_"].to_list() == [False, False, False, True]
    # The segmented step is steps 3 (group "a") and 4 (group "b")
    assert flags["pb_failed_3_"].to_list() == [True, False, False, False]
    assert flags["pb_failed_4_"].to_list() == [False, True, False, False]
    assert flags["address"].to_list() == ORDERS["address"]
    assert flags["tags"].to_list() == ORDERS["tags"]

    failed = _to_polars(validation.get_sundered_data(type="fail")).sort("id")
    passed = _to_polars(validation.get_sundered_data(type="pass")).sort("id")
    assert failed["id"].to_list() == [1, 2, 4]
    assert failed["address"].to_list() == [ORDERS["address"][i] for i in (0, 1, 3)]
    assert passed["id"].to_list() == [3]


def test_row_flags_and_sundered_data_with_pyarrow_null_column():
    pa = pytest.importorskip("pyarrow")
    tbl = pa.table({"id": [1, None, 3], "x": pa.nulls(3)})

    validation = pb.Validate(data=tbl).col_vals_not_null(columns="id").interrogate()

    assert validation.get_sundered_data(type="pass").equals(tbl.take([0, 2]))
    assert validation.get_sundered_data(type="fail").equals(tbl.take([1]))

    flags = validation.get_row_flags()
    assert flags.select(["id", "x"]).equals(tbl)
    assert flags["pb_failed_1_"].to_pylist() == [False, True, False]


@pytest.mark.parametrize(
    "columns_subset, n_failed, flagged",
    [
        (["address", "tags"], 2, [False, False, False, True]),
        (["address"], 2, [False, False, False, True]),
        (["group", "tags"], 0, [False, False, False, False]),
        (None, 0, [False, False, False, False]),
    ],
)
def test_rows_distinct_compares_nested_values(orders, columns_subset, n_failed, flagged):
    validation = pb.Validate(data=orders).rows_distinct(columns_subset=columns_subset).interrogate()

    step = validation.validation_info[0]
    assert (step.eval_error, step.n, step.n_failed) == (None, 4, n_failed)
    assert _to_polars(validation.get_row_flags()).sort("id")["pb_failed_1_"].to_list() == flagged
    validation.get_step_report(i=1).as_raw_html()
    validation.get_tabular_report().as_raw_html()


@pytest.mark.parametrize("backend", ["polars", "polars-lazy", "pandas", "pyarrow"])
def test_rows_distinct_extract_with_duration_column(backend):
    hour, day = datetime.timedelta(hours=1), datetime.timedelta(days=1)
    values = [hour, day, None, hour, day, None, 2 * day]
    if backend in ("pandas", "pyarrow"):
        module = pytest.importorskip(backend)
        make_tbl = module.DataFrame if backend == "pandas" else module.table
    else:
        make_tbl = pl.DataFrame if backend == "polars" else pl.LazyFrame

    validation = pb.Validate(data=make_tbl({"x": values})).rows_distinct().interrogate()

    step = validation.validation_info[0]
    assert (step.n_passed, step.n_failed) == (1, 6)
    assert "extract_error" not in (step.notes or {})
    extract = nw.from_native(validation.get_data_extracts(i=1, frame=True))
    assert extract["_row_num_"].to_list() == [1, 4, 2, 5, 3, 6]
    validation.get_step_report(i=1)


def test_rows_distinct_extract_puts_duplicates_together(orders):
    validation = pb.Validate(data=orders).rows_distinct(columns_subset=["address"]).interrogate()

    extract = _to_polars(validation.get_data_extracts(i=1, frame=True))

    assert extract["_row_num_"].to_list() == [1, 4]
    assert "__pb_text_address__" not in extract.columns


def test_other_reports(orders):
    validation = _failing_validation(orders)

    json.loads(validation.get_json_report())
    pb.missing_vals_tbl(orders).as_raw_html()
    pb.col_summary_tbl(orders).as_raw_html()


# ---------------------------------------------------------------------------
# Nested values as text
# ---------------------------------------------------------------------------


def test_nested_columns_as_text():
    frame = nw.from_native(pl.DataFrame(ORDERS))

    text = _nested_columns_as_text(frame).to_native()

    assert text["id"].to_list() == ORDERS["id"]
    assert text["address"].to_list() == [
        '{"country": "CA", "zip": "K1A"}',
        '{"country": "US", "zip": null}',
        None,
        '{"country": "CA", "zip": "K1A"}',
    ]
    assert text["tags"].to_list() == ['["gift", "sale"]', "[]", None, '["gift", "sale"]']


def test_nested_columns_as_text_keeps_other_tables():
    frame = nw.from_native(pl.DataFrame({"a": [1, 2], "b": ["x", None]}))

    assert _nested_columns_as_text(frame) is frame


def test_nested_columns_as_text_for_pandas_objects():
    pd = pytest.importorskip("pandas")
    np = pytest.importorskip("numpy")

    # PySpark tables have these values once they're converted to pandas
    native = pd.DataFrame(
        {
            "s": [{"a": np.int64(1), "b": "é"}, None],
            "l": [np.array([1.5, 2.0]), np.array([])],
            "t": ["text", None],
        },
        index=[5, 9],
    )

    text = _nested_columns_as_text(nw.from_native(native)).to_native()

    # (a missing string is `None` before pandas 3 and `NaN` with its `str` dtype)
    assert text["s"].iloc[0] == '{"a": 1, "b": "é"}' and pd.isna(text["s"].iloc[1])
    assert text["l"].to_list() == ["[1.5, 2.0]", "[]"]
    assert text["t"].iloc[0] == "text" and pd.isna(text["t"].iloc[1])
    assert list(text.index) == [5, 9]


def test_nested_values_with_dates():
    import datetime

    frame = nw.from_native(pl.DataFrame({"s": [{"when": datetime.date(2026, 1, 2)}]}))

    assert _nested_columns_as_text(frame).to_native()["s"].to_list() == ['{"when": "2026-01-02"}']


# ---------------------------------------------------------------------------
# Field paths
# ---------------------------------------------------------------------------


def _steps(validation):
    return [(step.n, step.n_failed, step.eval_error) for step in validation.validation_info]


def _note_text(step) -> str:
    return " ".join(note["text"] for note in (step.notes or {}).values())


def _field_validation(tbl):
    return (
        pb.Validate(data=tbl)
        .col_vals_in_set(columns="address.country", set=["CA"])
        .col_vals_not_null(columns="address.zip")
        .col_vals_regex(columns="address.zip", pattern="^K", na_pass=True)
        .col_vals_eq(columns="address.country", value=pb.col("address.country"), na_pass=True)
        .rows_distinct(columns_subset=["address.country"])
        .rows_complete(columns_subset=["address.zip", "group"])
        .col_exists(columns="address.country")
        .col_exists(columns="address.street")
        .interrogate()
    )


def test_field_paths(orders):
    validation = _field_validation(orders)

    assert _steps(validation) == [
        (4, 2, None),
        (4, 2, None),
        (4, 0, None),
        (4, 0, None),
        (4, 2, None),
        (4, 2, None),
        (1, 0, None),
        (1, 1, None),
    ]
    # The steps keep the paths
    assert [step.column for step in validation.validation_info][:2] == [
        "address.country",
        "address.zip",
    ]


def test_extract_has_the_field_by_its_path(orders):
    validation = _field_validation(orders)

    extract = _to_polars(validation.get_data_extracts(i=1, frame=True)).sort("_row_num_")

    assert extract.columns == ["_row_num_", "id", "group", "address", "tags", "address.country"]
    assert extract["address.country"].to_list() == ["US", None]

    distinct = _to_polars(validation.get_data_extracts(i=5, frame=True))
    assert distinct.columns == ["_row_num_", "address.country"]
    assert distinct["_row_num_"].to_list() == [1, 4]


def test_reports_show_the_path(orders):
    validation = _field_validation(orders)

    html = validation.get_step_report(i=1).as_raw_html()
    assert "address.country" in html
    assert "pb_field_" not in html
    assert "pb_field_" not in validation.get_tabular_report().as_raw_html()
    assert "pb_field_" not in validation.get_json_report()
    for i in (5, 6, 7, 8):
        validation.get_step_report(i=i)


def test_row_flags_and_sundering_with_fields(orders):
    validation = (
        pb.Validate(data=orders)
        .col_vals_not_null(columns="address.zip")
        .col_vals_in_set(columns="address.country", set=["CA"], segments="group")
        .rows_distinct(columns_subset=["address.country"])
        .interrogate()
    )

    flags = _to_polars(validation.get_row_flags(duplicates="keep_first")).sort("id")

    assert flags["pb_failed_1_"].to_list() == [False, True, True, False]
    # Group "a" is rows 1 and 3, group "b" rows 2 and 4
    assert flags["pb_failed_2_"].to_list() == [False, False, True, False]
    assert flags["pb_failed_3_"].to_list() == [False, True, False, False]
    # The second "CA" is the duplicate
    assert flags["pb_failed_4_"].to_list() == [False, False, False, True]
    assert not any(c.startswith("pb_field_") for c in flags.columns)

    passed = _to_polars(validation.get_sundered_data(type="pass", duplicates="keep_first"))
    assert passed["id"].to_list() == [1]


def test_missing_field_note(orders):
    validation = (
        pb.Validate(data=orders)
        .col_vals_not_null(columns="address.street")
        .col_vals_gt(columns="id.value", value=0)
        .col_vals_gt(columns="id", value=pb.col("address.number"))
        .interrogate()
    )

    missing, not_struct, comparison = validation.validation_info
    assert missing.eval_error and not missing.active
    assert missing.notes["eval_error"]["text"] == (
        "`address` has no field `street`; its fields are `country`, `zip`."
    )
    assert "<code" in missing.notes["eval_error"]["markdown"]
    assert (
        not_struct.notes["eval_error"]["text"] == "`id` isn't a struct, so it has no field `value`."
    )
    assert "`address` has no field `number`" in comparison.notes["eval_error"]["text"]
    assert validation.get_step_report(i=1).startswith("Step 1 couldn't be evaluated.")


def test_missing_field_note_in_another_language():
    validation = (
        pb.Validate(data=_polars(), locale="fr")
        .col_vals_not_null(columns="address.street")
        .interrogate()
    )

    markdown = validation.validation_info[0].notes["eval_error"]["markdown"]
    assert "n'a pas de champ" in markdown
    assert "street" in markdown


def test_field_note_translations_cover_every_language():
    from pointblank._constants_translations import NOTES_TEXT

    languages = set(NOTES_TEXT["precondition_rows_where"])
    for key, names in [
        ("field_not_found", ("{parent}", "{field}", "{fields}")),
        ("field_parent_not_struct", ("{parent}", "{field}")),
        ("field_parent_object", ("{parent}",)),
    ]:
        assert set(NOTES_TEXT[key]) == languages
        assert all(all(name in text for name in names) for text in NOTES_TEXT[key].values())


def test_type_note_gives_the_path():
    validation = (
        pb.Validate(data=_polars()).col_vals_gt(columns="address.zip", value=0).interrogate()
    )

    step = validation.validation_info[0]
    assert step.eval_error
    assert "address.zip" in _note_text(step)
    assert "pb_field_" not in _note_text(step)


def test_column_with_the_name_of_the_path_is_used():
    tbl = pl.DataFrame(ORDERS).with_columns(pl.Series("address.country", ["x", "x", "x", "x"]))

    validation = (
        pb.Validate(data=tbl).col_vals_in_set(columns="address.country", set=["x"]).interrogate()
    )

    assert _steps(validation) == [(4, 0, None)]


def test_deeper_paths_and_dotted_column_names():
    tbl = pl.DataFrame(
        {
            "order": [
                {"customer": {"id": 1, "name": "a"}},
                {"customer": {"id": None, "name": "b"}},
            ],
            "a.b": [{"c": 1}, {"c": -1}],
        }
    )

    validation = (
        pb.Validate(data=tbl)
        .col_vals_not_null(columns="order.customer.id")
        .col_vals_gt(columns="a.b.c", value=0)
        .col_vals_not_null(columns="order.customer.age")
        .interrogate()
    )

    assert _steps(validation)[:2] == [(2, 1, None), (2, 1, None)]
    assert validation.validation_info[2].notes["eval_error"]["text"] == (
        "`order.customer` has no field `age`; its fields are `id`, `name`."
    )
    extract = validation.get_data_extracts(i=2, frame=True)
    assert extract["a.b.c"].to_list() == [-1]


def test_pandas_object_columns_have_a_note():
    pd = pytest.importorskip("pandas")

    validation = (
        pb.Validate(data=pd.DataFrame(ORDERS))
        .col_vals_not_null(columns="address.zip")
        .interrogate()
    )

    assert "pandas `object` column" in _note_text(validation.validation_info[0])


@pytest.mark.parametrize("table", ["polars", "pyarrow", "pandas-arrow", "ibis-duckdb"])
def test_comparisons_and_aggregates_on_fields(table):
    data = {"id": [1, 2, 3], "m": [{"lo": 1, "hi": 5}, {"lo": 4, "hi": 3}, {"lo": 0, "hi": None}]}
    polars_tbl = pl.DataFrame(data)
    tbl = {
        "polars": lambda: polars_tbl,
        "pyarrow": polars_tbl.to_arrow,
        "pandas-arrow": lambda: polars_tbl.to_pandas(use_pyarrow_extension_array=True),
        "ibis-duckdb": lambda: _ibis_table(polars_tbl),
    }[table]()

    validation = (
        pb.Validate(data=tbl, reference=polars_tbl)
        .col_vals_between(columns="id", left=pb.col("m.lo"), right=pb.col("m.hi"))
        .col_vals_lt(columns="m.lo", value=pb.col("m.hi"), na_pass=True)
        .col_sum_eq(columns="m.lo", value=5)
        .col_avg_gt(columns="m.hi", value=pb.col("m.lo"))
        .col_sum_eq(columns="m.lo")
        .interrogate()
    )

    assert _steps(validation) == [
        (3, 2, None),
        (3, 1, None),
        (1, 0, None),
        (1, 0, None),
        (1, 0, None),
    ]
    assert validation.validation_info[3].val_info["actual"] == 4.0
    extract = _to_polars(validation.get_data_extracts(i=1, frame=True))
    assert extract.columns == ["_row_num_", "id", "m", "m.lo", "m.hi"]


def _ibis_table(polars_tbl):
    ibis = pytest.importorskip("ibis")
    pytest.importorskip("duckdb")
    return ibis.duckdb.connect().create_table("t", polars_tbl.to_arrow())


def test_field_with_a_pre_function():
    validation = (
        pb.Validate(data=_polars())
        .col_vals_in_set(
            columns="address.country",
            set=["CA"],
            pre=pb.row_preserving(lambda dfn: dfn.filter(nw.col("id") > 1)),
        )
        .col_vals_not_null(columns="address.zip", pre=pb.where("id < 4"))
        .interrogate()
    )

    assert _steps(validation) == [(3, 2, None), (3, 2, None)]
    flags = validation.get_row_flags().sort("id")
    assert flags["pb_failed_1_"].to_list() == [False, True, True, False]


def test_interrogating_again():
    validation = _field_validation(_polars())

    validation.interrogate()

    assert _steps(validation)[0] == (4, 2, None)
    assert validation.validation_info[0].field_columns == {"address.country": "pb_field_1_"}


def test_to_code_and_yaml_round_trips():
    validation = _field_validation(_polars())

    code = validation.to_code()
    assert 'columns="address.country"' in code
    assert 'value=pb.col("address.country")' in code

    namespace: dict = {"orders": _polars()}
    exec(code.replace("your_data", "orders"), namespace)
    assert _steps(namespace["validation"].interrogate()) == _steps(validation)

    reloaded = pb.yaml_interrogate(validation.to_yaml(), set_tbl=_polars())
    assert _steps(reloaded) == _steps(validation)


def test_yaml_runs_without_allow_python():
    yaml_text = """
    tbl: small_table
    steps:
      - col_vals_in_set:
          columns: address.country
          set: [CA]
      - col_vals_eq:
          columns: address.country
          value: pb.col("address.country")
          na_pass: true
    """

    validation = pb.yaml_interrogate(yaml_text, set_tbl=_polars())

    first, second = validation.validation_info
    assert (first.column, first.n, first.n_failed) == ("address.country", 4, 2)
    assert (second.n, second.n_failed, second.eval_error) == (4, 0, None)


def test_step_keys_use_the_path():
    def key(column):
        validation = pb.Validate(data=_polars()).col_vals_not_null(columns=column).interrogate()
        return validation.validation_info[0].sha1

    assert key("address.zip") == key("address.zip")
    assert key("address.zip") != key("address.country")


def test_results_file_round_trip(tmp_path):
    validation = _field_validation(_polars())

    pb.write_results(validation, filename="run", path=tmp_path)
    read_back = pb.read_results(tmp_path / "run.json")

    assert [step.column for step in read_back.validation_info] == [
        step.column for step in validation.validation_info
    ]
    assert _steps(read_back) == _steps(validation)


def test_standard_step_on_a_missing_field():
    standard = pb.Standard(
        name="addresses",
        steps=[pb.Step("col_vals_not_null", columns="address.street")],
    )

    step = standard.validate(_polars()).validation_info[0]

    # As for a missing column, the step can't be evaluated, and the note says why
    assert step.eval_error
    assert "has no field `street`" in _note_text(step)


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
def spark():
    if not _spark_available():
        pytest.skip("PySpark not available")

    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.appName("PointblankNestedDataTests")
        .master("local[1]")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )


@pytest.fixture
def spark_orders(spark):
    rows = [
        (
            row["id"],
            row["group"],
            None if row["address"] is None else (row["address"]["country"], row["address"]["zip"]),
            row["tags"],
        )
        for row in pl.DataFrame(ORDERS).iter_rows(named=True)
    ]
    return spark.createDataFrame(rows, schema=SPARK_SCHEMA)


def test_pyspark_reports(spark_orders):
    validation = _failing_validation(spark_orders)

    assert "&quot;zip&quot;: null" in pb.preview(spark_orders).as_raw_html()
    assert "&quot;zip&quot;: &quot;K1A&quot;" in validation.get_step_report(i=1).as_raw_html()

    (csv_text,) = _csv_downloads(validation.get_tabular_report().as_raw_html())
    rows = pl.read_csv(csv_text.encode("utf-8"))
    assert json.loads(rows["address"][0]) == {"country": "CA", "zip": "K1A"}

    flags = _to_polars(validation.get_row_flags()).sort("id")
    assert flags["pb_failed_1_"].to_list() == [True, False, False, False]


def test_pyspark_rows_distinct(spark_orders):
    validation = (
        pb.Validate(data=spark_orders)
        .rows_distinct(columns_subset=["address", "tags"])
        .interrogate()
    )

    step = validation.validation_info[0]
    assert (step.n, step.n_failed) == (4, 2)
    flags = _to_polars(validation.get_row_flags()).sort("id")
    assert flags["pb_failed_1_"].to_list() == [False, False, False, True]


def test_pyspark_field_paths(spark_orders):
    validation = _field_validation(spark_orders)

    assert _steps(validation) == _steps(_field_validation(_polars()))
    extract = _to_polars(validation.get_data_extracts(i=1, frame=True))
    assert "address.country" in extract.columns
    flags = _to_polars(validation.get_row_flags()).sort("id")
    assert flags["pb_failed_2_"].to_list() == [False, True, True, False]


# ---------------------------------------------------------------------------
# The lengths and elements of lists
# ---------------------------------------------------------------------------


# A list of strings and a list of structs, each with an empty list and a null list
CARTS = {
    "id": [1, 2, 3, 4, 5],
    "tags": [["a", "b"], [], None, ["a", "z"], ["b"]],
    "items": [
        [{"price": 1.0, "qty": 1}],
        [{"price": -1.0, "qty": 2}, {"price": 2.0, "qty": 1}],
        [],
        None,
        [{"price": 3.0, "qty": None}],
    ],
}

SPARK_CARTS_SCHEMA = "id long, tags array<string>, items array<struct<price: double, qty: long>>"


def _carts():
    return pl.DataFrame(CARTS)


CARTS_TABLES = {
    "polars": _carts,
    "polars-lazy": lambda: _carts().lazy(),
    "pyarrow": lambda: _carts().to_arrow(),
    "pandas-arrow": lambda: _carts().to_pandas(use_pyarrow_extension_array=True),
    "ibis-duckdb": lambda: _ibis_table(_carts()),
}


@pytest.fixture(params=list(CARTS_TABLES), ids=list(CARTS_TABLES))
def carts(request):
    if request.param in ("pyarrow", "pandas-arrow"):
        pytest.importorskip("pyarrow")
        pytest.importorskip("pandas")
    return CARTS_TABLES[request.param]()


def _list_validation(tbl):
    return (
        pb.Validate(data=tbl, tbl_name="carts")
        .col_vals_in_set(columns=pb.elements("tags"), set=["a", "b"])
        .col_vals_in_set(columns=pb.elements("tags", how="any"), set=["a"])
        .col_vals_gt(columns=pb.elements("items.price"), value=0, na_pass=True)
        .col_vals_between(columns=pb.list_len("items"), left=1, right=1)
        .col_vals_not_null(columns=pb.list_len("tags"))
        .col_avg_ge(columns=pb.list_len("tags"), value=1)
        .interrogate()
    )


# One test unit per row: with "all", an empty list passes and a null list fails (unless
# `na_pass=True`); with "any", both fail
LIST_STEPS = [
    (5, 2, None),
    (5, 3, None),
    (5, 1, None),
    (5, 3, None),
    (5, 1, None),
    (1, 0, None),
]


def test_lengths_and_elements_of_lists(carts):
    validation = _list_validation(carts)

    assert _steps(validation) == LIST_STEPS
    assert [step.column for step in validation.validation_info][:2] == [
        pb.elements("tags"),
        pb.elements("tags", how="any"),
    ]


def test_failing_rows_of_list_steps(carts):
    validation = _list_validation(carts)

    flags = _to_polars(validation.get_row_flags()).sort("id")

    assert flags["pb_failed_1_"].to_list() == [False, False, True, True, False]
    assert flags["pb_failed_2_"].to_list() == [False, True, True, False, True]
    assert flags["pb_failed_3_"].to_list() == [False, True, False, False, False]
    assert flags["pb_failed_4_"].to_list() == [False, True, True, True, False]
    assert flags["pb_failed_5_"].to_list() == [False, False, True, False, False]
    assert not any(c.startswith(("pb_field_", "pb_element_")) for c in flags.columns)

    passed = _to_polars(validation.get_sundered_data(type="pass")).sort("id")
    assert passed["id"].to_list() == [1]
    assert passed.columns == ["id", "tags", "items"]


def test_na_pass_for_null_lists():
    def failed(**kwargs):
        validation = (
            pb.Validate(data=_carts())
            .col_vals_gt(columns=pb.elements("items.price"), value=0, **kwargs)
            .col_vals_not_null(columns=pb.elements("items.qty"))
            .interrogate()
        )
        return _steps(validation)

    assert failed() == [(5, 2, None), (5, 2, None)]
    assert failed(na_pass=True)[0] == (5, 1, None)


def test_extracts_of_list_steps():
    validation = _list_validation(_carts())

    elements_extract = validation.get_data_extracts(i=1, frame=True)
    assert elements_extract.columns == ["_row_num_", "id", "tags", "items"]
    assert elements_extract["_row_num_"].to_list() == [3, 4]

    length_extract = validation.get_data_extracts(i=4, frame=True)
    assert length_extract.columns == ["_row_num_", "id", "tags", "items", "list_len(items)"]
    assert length_extract["list_len(items)"].to_list() == [2, 0, None]


def test_reports_of_list_steps():
    validation = _list_validation(_carts())

    tabular = validation.get_tabular_report().as_raw_html()
    assert "elements(tags)" in tabular
    assert "elements(tags, any)" in tabular
    assert "list_len(items)" in tabular
    for i in range(1, 7):
        html = validation.get_step_report(i=i).as_raw_html()
        assert "pb_field_" not in html and "pb_element_" not in html
    assert "pb_field_" not in tabular and "pb_element_" not in tabular

    report = json.loads(validation.get_json_report())
    assert [step["column"] for step in report][:2] == ["elements(tags)", "elements(tags, any)"]


def test_step_reports_of_element_fields_highlight_the_list_column():
    # The step report of `pb.elements("items.price")` gives the position of `items`, and
    # highlights it (in the extract of a failing step and in the preview of a passing one)
    tbl = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "items": [[{"price": 2.0}], [{"price": -1.0}, {"price": 3.0}], [{"price": 5.0}]],
        }
    )
    validation = (
        pb.Validate(data=tbl)
        .col_vals_gt(columns=pb.elements("items.price"), value=0)
        .col_vals_lt(columns=pb.elements("items.price"), value=10)
        .interrogate()
    )

    failing = validation.get_step_report(i=1).as_raw_html()
    assert "TEST UNIT FAILURES IN COLUMN <strong>2</strong>" in failing
    assert failing.count("#FFC1C159") == 1

    passing = validation.get_step_report(i=2).as_raw_html()
    assert "IN COLUMN <strong>2</strong>" in passing
    assert "#4CA64C33" in passing


def test_lists_in_fields_of_structs():
    tbl = pl.DataFrame({"order": [{"lines": [1, 2]}, {"lines": [0]}, {"lines": None}]})

    validation = (
        pb.Validate(data=tbl)
        .col_vals_gt(columns=pb.elements("order.lines"), value=0)
        .col_vals_le(columns=pb.list_len("order.lines"), value=1, na_pass=True)
        .interrogate()
    )

    assert _steps(validation) == [(3, 2, None), (3, 1, None)]


def test_a_list_column_with_a_dot_in_its_name():
    tbl = pl.DataFrame({"tags.all": [["a"], ["b", "c"]]})

    validation = pb.Validate(data=tbl).col_vals_eq(columns=pb.list_len("tags.all"), value=1)

    assert _steps(validation.interrogate()) == [(2, 1, None)]


@pytest.mark.parametrize("table", ["polars", "pyarrow"])
def test_fixed_size_lists(table):
    tbl = pl.DataFrame(
        {"id": [1, 2], "a": [[1, 2], [3, -4]]},
        schema={"id": pl.Int64, "a": pl.Array(pl.Int64, 2)},
    )
    if table == "pyarrow":
        pytest.importorskip("pyarrow")
        tbl = tbl.to_arrow()

    validation = (
        pb.Validate(data=tbl)
        .col_vals_gt(columns=pb.elements("a"), value=0)
        .col_vals_eq(columns=pb.list_len("a"), value=2)
        .interrogate()
    )

    assert _steps(validation) == [(2, 1, None), (2, 0, None)]


def test_list_steps_with_segments_and_pre():
    validation = (
        pb.Validate(data=_carts())
        .col_vals_in_set(columns=pb.elements("tags"), set=["a", "b"], segments="id")
        .col_vals_gt(
            columns=pb.list_len("tags"),
            value=pb.col("id"),
            pre=pb.row_preserving(lambda dfn: dfn.filter(nw.col("id") < 3)),
        )
        .interrogate()
    )

    assert _steps(validation)[:5] == [(1, 0, None)] * 2 + [(1, 1, None)] * 2 + [(1, 0, None)]
    # (the length of the second row's list, 0, isn't greater than its `id`, 2)
    assert _steps(validation)[5] == (2, 1, None)


def test_interrogating_list_steps_again():
    validation = _list_validation(_carts())

    validation.interrogate()

    assert _steps(validation) == LIST_STEPS
    assert validation.validation_info[0].column == pb.elements("tags")


def test_list_column_errors():
    validation = (
        pb.Validate(data=_carts())
        .col_vals_gt(columns=pb.elements("nope"), value=0)
        .col_vals_gt(columns=pb.list_len("id"), value=0)
        .col_vals_gt(columns=pb.elements("items.cost"), value=0)
        .col_vals_gt(columns=pb.list_len("items.price"), value=0)
        .interrogate()
    )

    missing, not_list, no_field, length_of_field = validation.validation_info
    assert all(step.eval_error for step in validation.validation_info)
    assert "does not match any columns" in _note_text(missing)
    assert _note_text(not_list) == "`id` isn't a list column."
    assert "has no field `cost`; its fields are `price`, `qty`." in _note_text(no_field)
    assert _note_text(length_of_field) == "`items.price` isn't a list column."


def test_elements_that_are_lists_are_an_evaluation_error():
    # The elements of a list of lists are lists, which a comparison can't check
    tbl = pl.DataFrame({"id": [1, 2], "matrix": [[[1, 2], [3]], [[]]]})
    validation = (
        pb.Validate(data=tbl)
        .col_vals_gt(columns=pb.elements("matrix"), value=0)
        .col_vals_gt(columns=pb.list_len("matrix"), value=0)
        .interrogate()
    )

    elements_step, length_step = validation.validation_info
    assert elements_step.eval_error
    assert _note_text(elements_step) == (
        "Column 'elements(matrix)' is a list, which col_vals_gt() can't check."
    )
    assert not length_step.eval_error
    assert length_step.n_passed == 2


def test_list_column_errors_in_another_language():
    validation = (
        pb.Validate(data=_carts(), locale="fr")
        .col_vals_gt(columns=pb.list_len("id"), value=0)
        .interrogate()
    )

    markdown = validation.validation_info[0].notes["eval_error"]["markdown"]
    assert "<code" in markdown and "id" in markdown
    assert "isn't a list column" not in markdown


def test_pandas_object_lists_have_a_note():
    pd = pytest.importorskip("pandas")

    validation = (
        pb.Validate(data=pd.DataFrame(CARTS))
        .col_vals_gt(columns=pb.list_len("tags"), value=0)
        .interrogate()
    )

    assert "pandas `object` column" in _note_text(validation.validation_info[0])


def test_list_note_translations_cover_every_language():
    from pointblank._constants_translations import NOTES_TEXT

    languages = set(NOTES_TEXT["precondition_rows_where"])
    for key in ("column_not_list", "list_column_object"):
        assert set(NOTES_TEXT[key]) == languages
        assert all("{column}" in text for text in NOTES_TEXT[key].values())


@pytest.mark.parametrize(
    "make_step, message",
    [
        (lambda v: v.col_exists(columns=pb.list_len("tags")), "use the name of the list column"),
        (lambda v: v.col_exists(columns=pb.elements("tags")), "doesn't check each value"),
        (lambda v: v.col_vals_increasing(columns=pb.elements("tags")), "doesn't check each"),
        (lambda v: v.col_sum_gt(columns=pb.elements("tags"), value=1), "doesn't check each"),
        (lambda v: v.col_vals_chat_format(columns=pb.list_len("tags")), "can't be used"),
        (
            lambda v: v.col_vals_in_table(
                columns=pb.list_len("tags"), ref_table=_carts(), ref_column="id"
            ),
            "takes the names of columns",
        ),
        (lambda v: v.rows_distinct(columns_subset=pb.list_len("tags")), "`columns_subset=` takes"),
        (
            lambda v: v.rows_distinct(columns_subset=["id", pb.elements("tags")]),
            "`columns_subset=` takes",
        ),
        (
            lambda v: v.col_vals_lt(columns=pb.list_len("tags"), value=pb.list_len("items")),
            "can go only in `columns=`",
        ),
    ],
)
def test_list_helpers_where_they_cant_be_used(make_step, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        make_step(pb.Validate(data=_carts()))


def test_list_helper_arguments():
    with pytest.raises(ValueError, match='must be "all" or "any"'):
        pb.elements("tags", how="some")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="needs the name of a list column"):
        pb.list_len(1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="needs the name of a list column"):
        pb.elements("")


def test_list_helpers_as_values():
    import copy
    import pickle

    helpers = [pb.list_len("items"), pb.elements("tags"), pb.elements("items.price", how="any")]

    assert [repr(h) for h in helpers] == [
        'pb.list_len("items")',
        'pb.elements("tags")',
        'pb.elements("items.price", how="any")',
    ]
    assert [str(h) for h in helpers] == [
        "list_len(items)",
        "elements(tags)",
        "elements(items.price, any)",
    ]
    for helper in helpers:
        assert pickle.loads(pickle.dumps(helper)) == helper
        assert copy.deepcopy(helper) == helper
    assert pb.elements("tags") == pb.elements("tags", how="all")
    assert pb.elements("tags") != pb.elements("tags", how="any")
    assert pb.list_len("tags") != pb.elements("tags")
    assert len(set(helpers + [pb.list_len("items")])) == 3


def test_list_steps_to_code_and_yaml():
    validation = _list_validation(_carts())

    code = validation.to_code()
    assert 'columns=pb.elements("tags", how="any")' in code
    assert 'columns=pb.list_len("tags")' in code
    namespace: dict = {"carts": _carts()}
    exec(code.replace("your_data", "carts"), namespace)
    assert _steps(namespace["validation"].interrogate()) == LIST_STEPS

    yaml_text = validation.to_yaml()
    assert 'pb.elements("items.price")' in yaml_text
    # (the YAML runs without `allow_python=`)
    assert _steps(pb.yaml_interrogate(yaml_text, set_tbl=_carts())) == LIST_STEPS

    python = pb.yaml_to_python(yaml_text)
    assert 'columns=pb.elements("tags", how="any")' in python


def test_yaml_with_list_helpers():
    yaml_text = """
    tbl: small_table
    steps:
      - col_vals_in_set:
          columns: pb.elements("tags")
          set: [a, b]
      - col_vals_between:
          columns: pb.list_len("items")
          left: 1
          right: 1
    """

    validation = pb.yaml_interrogate(yaml_text, set_tbl=_carts())

    assert _steps(validation) == [(5, 2, None), (5, 3, None)]
    assert validation.validation_info[1].column == pb.list_len("items")


def test_step_keys_of_list_steps():
    def key(column):
        validation = pb.Validate(data=_carts()).col_vals_not_null(columns=column).interrogate()
        return validation.validation_info[0].sha1

    assert key(pb.elements("tags")) == key(pb.elements("tags"))
    assert key(pb.elements("tags")) != key(pb.elements("tags", how="any"))
    assert key(pb.elements("tags")) != key(pb.list_len("tags"))
    assert key(pb.list_len("tags")) != key("tags")


def test_results_file_with_list_steps(tmp_path):
    validation = _list_validation(_carts())

    pb.write_results(validation, filename="run", path=tmp_path)
    read_back = pb.read_results(tmp_path / "run.json")

    assert [step.column for step in read_back.validation_info] == [
        step.column for step in validation.validation_info
    ]
    assert _steps(read_back) == LIST_STEPS
    assert "elements(tags, any)" in read_back.get_tabular_report().as_raw_html()


def test_list_helpers_in_steps_and_standards(tmp_path):
    steps = [
        pb.Step("col_vals_le", columns=pb.list_len("tags"), value=1),
        pb.Step("col_vals_in_set", columns=pb.elements("tags", how="any"), set=["a"]),
    ]
    standard = pb.Standard(name="carts", steps=steps)

    added = pb.Validate(data=_carts()).add_steps(pb.Steps(steps=steps)).interrogate()
    assert _steps(added) == [(5, 3, None), (5, 3, None)]

    # The helpers are written as `python:` blocks that are read back without `allow_python=`
    path = tmp_path / "carts.yaml"
    standard.to_yaml(path)
    assert 'python: pb.elements("tags", how="any")' in path.read_text()
    read_back = pb.Standard.from_yaml(path)
    assert read_back == standard
    assert _steps(read_back.validate(_carts())) == _steps(added)


def test_pyspark_lengths_and_elements(spark):
    tbl = spark.createDataFrame(_carts().rows(), schema=SPARK_CARTS_SCHEMA)

    validation = _list_validation(tbl)

    assert _steps(validation) == LIST_STEPS
    flags = _to_polars(validation.get_row_flags()).sort("id")
    assert flags["pb_failed_1_"].to_list() == [False, False, True, True, False]
    extract = _to_polars(validation.get_data_extracts(i=4, frame=True))
    assert "list_len(items)" in extract.columns
