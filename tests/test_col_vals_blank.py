import os
import subprocess
import sys

import narwhals.stable.v2 as nw
import pandas as pd
import polars as pl
import pytest

import pointblank as pb
from pointblank.contract import Contract, Step
from pointblank.steps import Steps


# Each value and whether it's blank: whitespace is Unicode `White_Space` (what Python's
# `str.isspace()` is true for, but for the information separators U+001C to U+001F)
VALUES = [
    ("", True),
    (" ", True),
    ("  \t", True),
    ("\n\r\v\f", True),
    ("\u00a0", True),  # no-break space
    ("\u3000", True),  # ideographic space
    ("\u0085", True),  # next line (NEL)
    ("\u2028", True),  # line separator
    ("\u2029", True),  # paragraph separator
    ("\u1680", True),  # Ogham space mark
    ("\u2000\u200a", True),  # en quad, hair space
    ("\u202f\u205f", True),  # narrow no-break space, medium mathematical space
    ("\u200b", False),  # zero-width space
    ("\ufeff", False),  # byte-order mark
    ("\x1c", False),  # file separator
    ("x", False),
    (" x ", False),
    ("x\n", False),
    ("\n x", False),
    ("-", False),
    (None, None),
]

STRINGS = [value for value, _ in VALUES]
IDS = list(range(1, len(VALUES) + 1))
BLANK_IDS = [i for i, (_, blank) in zip(IDS, VALUES) if blank]
NOT_BLANK_IDS = [i for i, (_, blank) in zip(IDS, VALUES) if blank is False]
NULL_IDS = [i for i, (value, _) in zip(IDS, VALUES) if value is None]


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
        SparkSession.builder.appName("PointblankBlankTests")
        .master("local[1]")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )


def _pyarrow_table(ids, strings):
    pa = pytest.importorskip("pyarrow")
    return pa.table({"id": ids, "s": strings})


def _ibis_table(backend, ids, strings):
    ibis = pytest.importorskip("ibis")
    if backend == "duckdb":
        pytest.importorskip("duckdb")
    con = getattr(ibis, backend).connect()
    con.create_table("t", _pyarrow_table(ids, strings))
    return con.table("t")


def _pandas_arrow(ids, strings):
    pa = pytest.importorskip("pyarrow")
    return pd.DataFrame({"id": ids, "s": pd.Series(strings, dtype=pd.ArrowDtype(pa.string()))})


TABLES = {
    "polars": lambda ids, strings: pl.DataFrame({"id": ids, "s": strings}),
    "polars-lazy": lambda ids, strings: pl.LazyFrame({"id": ids, "s": strings}),
    "polars-categorical": lambda ids, strings: pl.DataFrame(
        {"id": ids, "s": pl.Series(strings, dtype=pl.Categorical)}
    ),
    "pandas-object": lambda ids, strings: pd.DataFrame(
        {"id": ids, "s": pd.Series(strings, dtype=object)}
    ),
    "pandas-string": lambda ids, strings: pd.DataFrame(
        {"id": ids, "s": pd.Series(strings, dtype="string")}
    ),
    "pandas-arrow": _pandas_arrow,
    "pandas-category": lambda ids, strings: pd.DataFrame(
        {"id": ids, "s": pd.Series(strings, dtype="category")}
    ),
    "pyarrow": _pyarrow_table,
    "ibis-duckdb": lambda ids, strings: _ibis_table("duckdb", ids, strings),
    "ibis-sqlite": lambda ids, strings: _ibis_table("sqlite", ids, strings),
}


@pytest.fixture(params=[*TABLES, "pyspark"])
def make_table(request):
    if request.param == "pyspark":
        session = request.getfixturevalue("spark")
        return lambda ids, strings: session.createDataFrame(
            list(zip(ids, strings)), "id long, s string"
        )
    return TABLES[request.param]


def _extract_ids(validation, i=1):
    extract = validation.get_data_extracts(i=i, frame=True)
    frame = nw.from_native(extract)
    if isinstance(frame, nw.LazyFrame):
        frame = frame.collect()
    return sorted(frame.get_column("id").to_list())


def _counts(validation):
    return [(s.n, s.n_passed, s.n_failed, s.eval_error) for s in validation.validation_info]


# ---------------------------------------------------------------------------
# Blank values on every backend
# ---------------------------------------------------------------------------


def test_not_blank_on_every_backend(make_table):
    validation = (
        pb.Validate(data=make_table(IDS, STRINGS))
        .col_vals_not_blank(columns="s")
        .col_vals_not_blank(columns="s", na_pass=True)
        .interrogate()
    )

    n = len(VALUES)
    assert _counts(validation) == [
        (n, len(NOT_BLANK_IDS), len(BLANK_IDS) + len(NULL_IDS), None),
        (n, len(NOT_BLANK_IDS) + len(NULL_IDS), len(BLANK_IDS), None),
    ]
    # The extract is the failing rows: the blank values and (without `na_pass=True`) the null
    assert _extract_ids(validation, i=1) == sorted(BLANK_IDS + NULL_IDS)
    assert _extract_ids(validation, i=2) == BLANK_IDS


def test_blank_on_every_backend(make_table):
    validation = (
        pb.Validate(data=make_table(IDS, STRINGS))
        .col_vals_blank(columns="s")
        .col_vals_blank(columns="s", na_pass=True)
        .interrogate()
    )

    n = len(VALUES)
    assert _counts(validation) == [
        (n, len(BLANK_IDS), len(NOT_BLANK_IDS) + len(NULL_IDS), None),
        (n, len(BLANK_IDS) + len(NULL_IDS), len(NOT_BLANK_IDS), None),
    ]
    # A null isn't a blank string, so it fails unless `na_pass=True`
    assert _extract_ids(validation, i=1) == sorted(NOT_BLANK_IDS + NULL_IDS)
    assert _extract_ids(validation, i=2) == NOT_BLANK_IDS


def test_no_nulls_and_all_nulls():
    tbl = pl.DataFrame(
        {"id": [1, 2], "s": ["a", " "], "n": pl.Series([None, None], dtype=pl.String)}
    )

    validation = (
        pb.Validate(data=tbl)
        .col_vals_not_blank(columns="n")
        .col_vals_not_blank(columns="n", na_pass=True)
        .col_vals_blank(columns="n", na_pass=True)
        .col_vals_not_blank(columns=["s", "n"], na_pass=True)
        .interrogate()
    )

    assert [s.n_failed for s in validation.validation_info] == [2, 0, 0, 1, 0]
    assert [s.column for s in validation.validation_info][-2:] == ["s", "n"]


# ---------------------------------------------------------------------------
# Columns that can and can't be checked
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["polars", "pandas-object", "ibis-duckdb"])
def test_non_string_column_is_an_evaluation_error(backend):
    tbl = TABLES[backend]([1, 2], ["a", " "])

    validation = (
        pb.Validate(data=tbl)
        .col_vals_not_blank(columns="id")
        .col_vals_blank(columns="id")
        .col_vals_not_blank(columns="s")
        .interrogate()
    )

    step, blank_step, ok = validation.validation_info
    assert step.eval_error and blank_step.eval_error
    assert step.n is None or step.n_failed in (None, 0)
    assert ok.eval_error is None and ok.n_failed == 1


def test_missing_column_raises():
    tbl = pl.DataFrame({"s": ["a"]})

    validation = pb.Validate(data=tbl).col_vals_not_blank(columns="nope").interrogate()

    assert validation.validation_info[0].eval_error


def test_polars_enum_and_large_string_columns():
    pa = pytest.importorskip("pyarrow")
    strings = ["a", " ", "", None]

    validation = (
        pb.Validate(data=pl.DataFrame({"s": pl.Series(strings, dtype=pl.Enum(["a", " ", ""]))}))
        .col_vals_not_blank(columns="s")
        .interrogate()
    )
    assert _counts(validation) == [(4, 1, 3, None)]

    validation = (
        pb.Validate(data=pa.table({"s": pa.array(strings, type=pa.large_string())}))
        .col_vals_not_blank(columns="s")
        .interrogate()
    )
    assert _counts(validation) == [(4, 1, 3, None)]


# ---------------------------------------------------------------------------
# `pre=`, segments, thresholds
# ---------------------------------------------------------------------------


@pytest.fixture
def tickets():
    return pl.DataFrame(
        {
            "status": ["open", "open", "closed", "closed", "open"],
            "close_reason": ["", "   ", "fixed", "", "duplicate"],
        }
    )


def test_pre_and_segments(tickets):
    validation = (
        pb.Validate(data=tickets)
        .col_vals_blank(
            columns="close_reason", pre=lambda df: df.filter(pl.col("status") == "open")
        )
        .col_vals_not_blank(columns="close_reason", segments="status")
        .interrogate()
    )

    assert _counts(validation) == [
        (3, 2, 1, None),
        (2, 1, 1, None),  # closed
        (3, 1, 2, None),  # open
    ]
    assert [s.segments for s in validation.validation_info][1:] == [
        ("status", "closed"),
        ("status", "open"),
    ]


def test_thresholds_and_dimension(tickets):
    validation = (
        pb.Validate(data=tickets, thresholds=(0.1, 0.5))
        .col_vals_not_blank(columns="close_reason")
        .col_vals_blank(columns="close_reason", dimension="validity")
        .interrogate()
    )

    first, second = validation.validation_info
    # 3 of 5 are blank, and 2 of 5 aren't
    assert (first.warning, first.error) == (True, True)
    assert (second.warning, second.error) == (True, False)
    assert first.dimension == "completeness"
    assert second.dimension == "validity"


def test_na_pass_must_be_boolean():
    with pytest.raises(ValueError):
        pb.Validate(data=pl.DataFrame({"s": ["a"]})).col_vals_not_blank(
            columns="s",
            na_pass="yes",  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# Field paths and list elements
# ---------------------------------------------------------------------------


def test_field_paths_and_elements():
    tbl = pl.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "address": [{"city": "Oslo"}, {"city": " "}, {"city": None}, None],
            "tags": [["a", "b"], ["a", ""], [], None],
        }
    )

    validation = (
        pb.Validate(data=tbl)
        .col_vals_not_blank(columns="address.city")
        .col_vals_not_blank(columns="address.city", na_pass=True)
        .col_vals_not_blank(columns=pb.elements("tags"))
        .col_vals_not_blank(columns=pb.elements("tags", how="any"), na_pass=True)
        .col_vals_blank(columns=pb.elements("tags", how="any"))
        .interrogate()
    )

    assert _counts(validation) == [
        (4, 1, 3, None),
        (4, 3, 1, None),
        # With "all", an empty list passes and a null list fails; with "any", both fail
        (4, 2, 2, None),
        (4, 3, 1, None),
        (4, 1, 3, None),
    ]
    assert validation.validation_info[0].column == "address.city"
    assert _extract_ids(validation, i=1) == [2, 3, 4]


# ---------------------------------------------------------------------------
# Reports and briefs
# ---------------------------------------------------------------------------


def test_reports_render(tickets):
    validation = (
        pb.Validate(data=tickets)
        .col_vals_not_blank(columns="close_reason")
        .col_vals_blank(columns="close_reason", na_pass=True)
        .interrogate()
    )

    html = validation.get_tabular_report().as_raw_html()
    assert "col_vals_not_blank()" in html
    assert "col_vals_blank()" in html

    assert "is not blank" in validation.get_step_report(i=1).as_raw_html()
    assert "is blank" in validation.get_step_report(i=2).as_raw_html()


def test_autobriefs():
    tbl = pl.DataFrame({"name": ["a"]})

    validation = (
        pb.Validate(data=tbl, brief=True)
        .col_vals_not_blank(columns="name")
        .col_vals_blank(columns="name")
        .interrogate()
    )
    assert [s.autobrief for s in validation.validation_info] == [
        "Expect that all values in `name` should not be blank.",
        "Expect that all values in `name` should be blank.",
    ]

    validation = (
        pb.Validate(data=tbl, lang="fr", brief=True)
        .col_vals_not_blank(columns="name")
        .interrogate()
    )
    assert "`name`" in validation.validation_info[0].autobrief
    assert validation.validation_info[0].autobrief != (
        "Expect that all values in `name` should not be blank."
    )


def test_every_language_has_the_blank_texts():
    from pointblank._constants_translations import EXPECT_FAIL_TEXT, STEP_REPORT_TEXT

    languages = set(EXPECT_FAIL_TEXT["not_null_expectation_text"])
    for key in [
        "blank_expectation_text",
        "blank_failure_text",
        "not_blank_expectation_text",
        "not_blank_failure_text",
    ]:
        assert set(EXPECT_FAIL_TEXT[key]) == languages
    for key in ["column_is_blank", "column_is_not_blank"]:
        assert set(STEP_REPORT_TEXT[key]) == set(STEP_REPORT_TEXT["column_is_null"])


# ---------------------------------------------------------------------------
# YAML, serialization, steps, and contracts
# ---------------------------------------------------------------------------


def test_yaml(tickets, tmp_path):
    path = tmp_path / "tickets.csv"
    tickets.write_csv(path)
    yaml_str = f"""
tbl: {path}
df_library: polars
steps:
  - col_vals_not_blank:
      columns: [status, close_reason]
  - col_vals_blank:
      columns: close_reason
      na_pass: true
"""

    validation = pb.yaml_interrogate(yaml_str)

    # The CSV reader reads the empty strings as nulls
    assert _counts(validation) == [(5, 5, 0, None), (5, 2, 3, None), (5, 3, 2, None)]
    assert validation.validation_info[2].na_pass is True


def test_to_code_and_to_yaml(tickets):
    validation = (
        pb.Validate(data=tickets, tbl_name="tickets")
        .col_vals_not_blank(columns=["status", "close_reason"])
        .col_vals_blank(columns="close_reason", na_pass=True)
    )

    code = validation.to_code()
    assert '.col_vals_not_blank(columns=["status", "close_reason"])' in code
    assert '.col_vals_blank(columns="close_reason", na_pass=True)' in code

    yaml_str = validation.to_yaml()
    assert "col_vals_not_blank:" in yaml_str
    assert "na_pass: true" in yaml_str

    python = pb.yaml_to_python(yaml_str)
    assert "col_vals_blank(" in python
    assert "na_pass=True" in python


def test_steps_and_contracts(tickets, tmp_path):
    steps = (
        Steps()
        .col_vals_not_blank(columns="close_reason")
        .col_vals_blank(columns="close_reason", na_pass=True)
    )
    validation = pb.Validate(data=tickets).add_steps(steps).interrogate()
    assert [s.n_failed for s in validation.validation_info] == [3, 2]

    contract = Contract(
        name="tickets",
        steps=[Step("col_vals_not_blank", columns="close_reason", na_pass=True)],
    )
    path = tmp_path / "contract.yaml"
    path.write_text(contract.to_yaml())
    restored = Contract.from_yaml(path)
    assert restored.steps[0].method == "col_vals_not_blank"
    assert restored.validate(tickets).validation_info[0].n_failed == 3


def test_to_json_schema():
    tbl = pl.DataFrame({"name": ["a"], "nickname": ["b"]})

    schema = (
        pb.Validate(data=tbl)
        .col_vals_not_blank(columns="name")
        .col_vals_not_blank(columns="nickname", na_pass=True)
        .to_json_schema()
    )

    assert schema["properties"]["name"]["pattern"] == "\\S"
    assert schema["properties"]["nickname"]["pattern"] == "\\S"
    assert "name" in schema["required"]
    assert "nickname" not in schema["required"]


def test_mcp_code_generation(tickets):
    from pointblank.mcp._utils import generate_python_code_for_validator

    validation = (
        pb.Validate(data=tickets)
        .col_vals_not_blank(columns="close_reason")
        .col_vals_blank(columns="close_reason", na_pass=True)
        .interrogate()
    )

    code = generate_python_code_for_validator(validation, "v1")
    assert ".col_vals_not_blank(columns='close_reason')" in code or (
        '.col_vals_not_blank(columns="close_reason")' in code
    )
    assert "na_pass=True" in code
