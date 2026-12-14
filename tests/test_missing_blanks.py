import pandas as pd
import polars as pl
import pytest

import pointblank as pb
from pointblank._step_keys import _step_key
from pointblank.missing import _missing_spec_to_code, _missing_spec_to_yaml
from pointblank.steps import Steps
from tests.test_col_vals_blank import _spark_available


# ---------------------------------------------------------------------------
# The spec
# ---------------------------------------------------------------------------


def test_blanks_are_missing_only_when_asked():
    spec = pb.MissingSpec(reasons={"-99": "refused"})
    blank_spec = pb.MissingSpec(reasons={"-99": "refused"}, blank_is_missing=True)

    assert not spec.blank_is_missing and spec.blank_reason == "blank"
    assert [spec.is_missing(v) for v in ["", "  ", "x", "-99", None]] == [
        False,
        False,
        False,
        True,
        True,
    ]
    assert [blank_spec.is_missing(v) for v in ["", "  ", "\t\n", "\u3000", "x", " x ", None]] == [
        True,
        True,
        True,
        True,
        False,
        False,
        True,
    ]
    # Zero-width characters aren't whitespace, and a value that isn't a string is never blank
    assert not blank_spec.is_missing("\u200b")
    assert not blank_spec.is_missing(0)


def test_reason_for_blank_strings():
    spec = pb.MissingSpec(
        reasons={"-99": "refused", "": "empty_code"},
        blank_is_missing=True,
        blank_reason="left_blank",
    )

    assert spec.reason_for("   ") == "left_blank"
    assert spec.reason_for("\u00a0") == "left_blank"
    # A blank string that's a sentinel value has the sentinel's reason
    assert spec.reason_for("") == "empty_code"
    assert spec.reason_for("-99") == "refused"
    assert spec.reason_for(None) == "unknown"
    assert spec.reason_for("x") is None
    assert spec.reasons_list() == ["refused", "empty_code", "unknown", "left_blank"]
    # Blank strings aren't sentinel values
    assert spec.sentinel_values() == ["-99", ""]
    assert spec.values_for_reason("left_blank") == []


def test_a_spec_of_only_blanks_is_valid():
    spec = pb.MissingSpec(reasons={}, null_is_missing=False, blank_is_missing=True)

    assert spec.is_missing(" ")
    assert not spec.is_missing(None)
    assert spec.reasons_list() == ["blank"]

    with pytest.raises(ValueError, match="blank_is_missing=True"):
        pb.MissingSpec(reasons={}, null_is_missing=False)


def test_blank_reason_in_categories():
    spec = pb.MissingSpec(
        reasons={"-99": "refused"},
        blank_is_missing=True,
        categories={"nonresponse": ["refused", "blank"]},
    )
    assert spec.categories == {"nonresponse": ["refused", "blank"]}

    # Without `blank_is_missing=True`, the blank reason isn't one of the spec's reasons
    with pytest.raises(ValueError, match="unknown reason"):
        pb.MissingSpec(reasons={"-99": "refused"}, categories={"nonresponse": ["blank"]})


def test_spec_arguments_are_checked():
    with pytest.raises(TypeError, match="blank_is_missing"):
        pb.MissingSpec(reasons={"-99": "refused"}, blank_is_missing="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="blank_reason"):
        pb.MissingSpec(reasons={"-99": "refused"}, blank_is_missing=True, blank_reason=1)  # type: ignore[arg-type]


def test_description_can_still_be_given_by_position():
    spec = pb.MissingSpec({"-99": "refused"}, None, True, "unknown", "Survey codes")

    assert spec.description == "Survey codes"
    assert not spec.blank_is_missing


# ---------------------------------------------------------------------------
# The checks, on every backend
# ---------------------------------------------------------------------------

SPEC = pb.MissingSpec(
    reasons={"-99": "refused", "": "empty_code"},
    blank_is_missing=True,
    categories={"soft": ["blank", "refused"]},
)

COLUMNS = {
    "id": [1, 2, 3, 4, 5, 6, 7],
    "s": ["a", "", " ", "-99", None, "b", "\t"],
    "t": ["a", " ", "x", "-99", None, "", "\u3000"],
    "n": [1, 2, 3, -99, None, 5, 6],
}


def _ibis_table(backend):
    ibis = pytest.importorskip("ibis")
    pa = pytest.importorskip("pyarrow")
    if backend == "duckdb":
        pytest.importorskip("duckdb")
    con = getattr(ibis, backend).connect()
    con.create_table("t", pa.table(COLUMNS))
    return con.table("t")


def _pyarrow_table():
    pa = pytest.importorskip("pyarrow")
    return pa.table(COLUMNS)


def _pandas_table(dtype):
    return pd.DataFrame(
        {
            "id": COLUMNS["id"],
            "s": pd.Series(COLUMNS["s"], dtype=dtype),
            "t": pd.Series(COLUMNS["t"], dtype=dtype),
            "n": pd.Series(COLUMNS["n"], dtype="Int64"),
        }
    )


TABLES = {
    "polars": lambda: pl.DataFrame(COLUMNS),
    "polars-lazy": lambda: pl.LazyFrame(COLUMNS),
    "polars-categorical": lambda: pl.DataFrame(COLUMNS).with_columns(
        pl.col("s").cast(pl.Categorical)
    ),
    "pandas-object": lambda: _pandas_table(object),
    "pandas-string": lambda: _pandas_table("string"),
    "pyarrow": _pyarrow_table,
    "ibis-duckdb": lambda: _ibis_table("duckdb"),
    "ibis-sqlite": lambda: _ibis_table("sqlite"),
}


@pytest.fixture(scope="module")
def spark():
    if not _spark_available():
        pytest.skip("PySpark not available")

    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.appName("PointblankMissingBlankTests")
        .master("local[1]")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )


@pytest.fixture(params=[*TABLES, "pyspark"])
def table(request):
    if request.param == "pyspark":
        session = request.getfixturevalue("spark")
        rows = list(zip(*COLUMNS.values()))
        return session.createDataFrame(rows, "id long, s string, t string, n long")
    return TABLES[request.param]()


def _counts(validation):
    return [(s.n, s.n_passed, s.n_failed, s.eval_error) for s in validation.validation_info]


def test_checks_with_blanks_as_missing(table):
    validation = (
        pb.Validate(data=table)
        .col_pct_missing(columns="s", missing=SPEC, max_pct=0.5)
        .col_pct_missing(columns="s", missing=SPEC, reason="blank", max_pct=0.5)
        .col_pct_missing(columns="s", missing=SPEC, category="soft", max_pct=0.5)
        .col_missing_only_coded(columns="s", missing=SPEC, allowed=["a", "b"])
        .col_missing_consistent(columns=["s", "t"], missing=SPEC, when_reason="blank")
        .col_vals_in_set(columns="s", set=["a", "b"], missing=SPEC)
        .col_vals_in_set(columns="s", set=["a", "b"], missing=pb.MissingSpec(reasons={"-99": "r"}))
        .col_missing_coded(columns="s", missing=SPEC)
        .rows_complete(columns_subset=["s", "n"])
        .rows_complete(columns_subset=["s", "n"], blank_is_null=True)
        .interrogate()
    )

    pct = [s.val_info["n_missing"] for s in validation.validation_info[:3]]
    # All 5 missing values: `""` (a code), `" "` and `"\t"` (blank), `"-99"`, and the null; for
    # the reason "blank" only the two blank strings that aren't codes; and for the category
    # "soft" those and `"-99"`
    assert pct == [5, 2, 3]
    assert _counts(validation)[3:] == [
        (7, 7, 0, None),
        # Blank for the reason "blank" in `s`: rows 3 and 7; in `t`: rows 2 and 7
        (7, 5, 2, None),
        (7, 7, 0, None),
        # Without blanks as missing, `""`, `" "`, and `"\t"` fail the set (the null is missing)
        (7, 4, 3, None),
        # A blank string isn't a null, so it's coded
        (7, 6, 1, None),
        (7, 6, 1, None),
        (7, 3, 4, None),
    ]


def test_non_string_columns_have_no_blanks():
    tbl = pl.DataFrame(COLUMNS)
    numeric_spec = pb.MissingSpec(reasons={-99: "refused"}, blank_is_missing=True)

    validation = (
        pb.Validate(data=tbl)
        .col_vals_gt(columns="n", value=0, missing=numeric_spec)
        .col_pct_missing(columns="n", missing=numeric_spec, reason="blank", max_pct=0.0)
        .col_missing_only_coded(columns="n", missing=numeric_spec, min_val=0)
        .rows_complete(columns_subset=["id", "n"], blank_is_null=True)
        .interrogate()
    )

    assert _counts(validation) == [
        (7, 7, 0, None),
        (1, 1, 0, None),
        (7, 7, 0, None),
        (7, 6, 1, None),
    ]


def test_missing_vals_tbl_counts_blanks():
    tbl = pl.DataFrame(COLUMNS)
    numeric_spec = pb.MissingSpec(reasons={-99: "refused"}, blank_is_missing=True)

    report = pb.missing_vals_tbl(tbl, missing={"s": SPEC, "t": SPEC, "n": numeric_spec})
    data = report._tbl_data

    assert data.columns == ["columns", "complete", "refused", "empty_code", "blank", "null"]
    assert data.row(0) == ("s", "2 (29%)", "1 (14%)", "1 (14%)", "2 (29%)", "1 (14%)")
    assert data.row(1) == ("t", "2 (29%)", "1 (14%)", "1 (14%)", "2 (29%)", "1 (14%)")
    # A numeric column has no blank values, so the reason doesn't apply there
    assert data.row(2) == ("n", "5 (71%)", "1 (14%)", "—", "—", "1 (14%)")

    # Only numeric columns: no column for the blank reason
    report = pb.missing_vals_tbl(tbl, missing={"n": numeric_spec})
    assert report._tbl_data.columns == ["columns", "complete", "refused", "null"]


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def test_reports():
    validation = (
        pb.Validate(data=pl.DataFrame(COLUMNS))
        .col_pct_missing(columns="s", missing=SPEC, max_pct=0.5)
        .rows_complete(blank_is_null=True)
        .rows_complete()
        .interrogate()
    )

    note = validation.get_note(i=1, key="missing_spec")
    assert note["text"].endswith("null->unknown, blank->blank")

    html = validation.get_tabular_report().as_raw_html()
    assert html.count("blank&nbsp;=&nbsp;null") == 1


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def test_spec_code_and_yaml():
    assert _missing_spec_to_code(pb.MissingSpec(reasons={-99: "r"})) == (
        "pb.MissingSpec(reasons={-99: 'r'})"
    )
    spec = pb.MissingSpec(reasons={-99: "r"}, blank_is_missing=True, blank_reason="empty")
    assert _missing_spec_to_code(spec) == (
        "pb.MissingSpec(reasons={-99: 'r'}, blank_is_missing=True, blank_reason='empty')"
    )
    assert _missing_spec_to_yaml(spec) == {
        "reasons": {-99: "r"},
        "blank_is_missing": True,
        "blank_reason": "empty",
    }


def test_to_code_and_to_yaml_round_trip():
    tbl = pl.DataFrame(COLUMNS)
    validation = (
        pb.Validate(data=tbl, tbl_name="t")
        .col_pct_missing(columns="s", missing=SPEC, reason="blank", max_pct=0.5)
        .rows_complete(columns_subset=["s", "n"], blank_is_null=True)
        .rows_complete()
    )

    code = validation.to_code()
    assert "blank_is_missing=True" in code
    assert '.rows_complete(columns_subset=["s", "n"], blank_is_null=True)' in code
    assert ".rows_complete()" in code

    yaml_str = validation.to_yaml()
    assert "blank_is_missing: true" in yaml_str
    assert "blank_is_null: true" in yaml_str

    python = pb.yaml_to_python(yaml_str)
    assert "blank_is_missing=True" in python
    assert "blank_is_null=True" in python


def test_yaml_specs(tmp_path):
    path = tmp_path / "t.csv"
    pl.DataFrame({"s": ["a", " ", "-99", "\t", "b"], "t": ["a", "b", " ", "c", "d"]}).write_csv(
        path
    )
    yaml_str = f"""
tbl: {path}
df_library: polars
missing_specs:
  codes:
    reasons:
      "-99": refused
    blank_is_missing: true
    blank_reason: left_blank
steps:
  - col_pct_missing:
      columns: s
      missing: codes
      reason: left_blank
      max_pct: 0.5
  - col_vals_in_set:
      columns: s
      set: [a, b]
      missing:
        reasons: {{"-99": refused}}
        blank_is_missing: true
  - rows_complete:
      blank_is_null: true
"""

    validation = pb.yaml_interrogate(yaml_str)

    assert validation.validation_info[0].val_info["n_missing"] == 2
    assert _counts(validation)[1:] == [(5, 5, 0, None), (5, 2, 3, None)]
    assert validation.validation_info[0].values["spec"].blank_reason == "left_blank"


def test_results_file_round_trip(tmp_path):
    validation = (
        pb.Validate(data=pl.DataFrame(COLUMNS), tbl_name="t")
        .col_pct_missing(columns="s", missing=SPEC, max_pct=0.5)
        .rows_complete(blank_is_null=True)
        .interrogate()
    )

    pb.write_results(validation, "run", path=tmp_path)
    restored = pb.read_results(tmp_path / "run.json")

    # The restored spec is a stand-in with the same fields
    spec = restored.validation_info[0].values["spec"]
    assert (spec.blank_is_missing, spec.blank_reason) == (True, "blank")
    assert spec.reasons == SPEC.reasons and spec.categories == SPEC.categories
    assert restored.validation_info[1].values == {"blank_is_null": True}
    assert "blank&nbsp;=&nbsp;null" in restored.get_tabular_report().as_raw_html()


def test_step_keys():
    tbl = pl.DataFrame(COLUMNS)
    validation = (
        pb.Validate(data=tbl)
        .rows_complete()
        .rows_complete(blank_is_null=True)
        .col_pct_missing(columns="s", missing=pb.MissingSpec(reasons={"-99": "r"}), max_pct=0.5)
        .col_pct_missing(
            columns="s",
            missing=pb.MissingSpec(reasons={"-99": "r"}, blank_is_missing=True),
            max_pct=0.5,
        )
    )
    steps = validation.validation_info

    # The setting is kept only when it's on, so the steps without it are as they were
    assert steps[0].values is None
    assert _step_key(steps[0]) != _step_key(steps[1])
    assert _step_key(steps[2]) != _step_key(steps[3])


def test_steps_rows_complete():
    steps = Steps().rows_complete(blank_is_null=True).rows_complete()

    assert steps._steps[0].kwargs["blank_is_null"] is True
    assert "1. rows_complete(blank_is_null=True)\n  2. rows_complete()" in repr(steps)

    validation = pb.Validate(data=pl.DataFrame(COLUMNS)).add_steps(steps).interrogate()
    assert [s.n_failed for s in validation.validation_info] == [5, 1]


def test_blank_is_null_must_be_boolean():
    with pytest.raises(ValueError):
        pb.Validate(data=pl.DataFrame(COLUMNS)).rows_complete(blank_is_null="yes")  # type: ignore[arg-type]
