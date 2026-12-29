"""Tests for how the native CDISC conformance rule engine treats blank and missing values."""

from __future__ import annotations

from functools import partial

import narwhals as nw
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import pointblank as pb
from pointblank.metadata._conformance import ControlledTerminology, NativeConformanceEngine
from pointblank.metadata._conformance.operations import apply_operations
from pointblank.metadata._types import MetadataImport, VariableMetadata


def _pandas(data, make):
    return pd.DataFrame({k: make(v) if k != "VISITNUM" else v for k, v in data.items()})


def _pyarrow(data, make):
    return pa.table({k: make(v) if k != "VISITNUM" else v for k, v in data.items()})


def _polars(data, dtype):
    if dtype is pl.Enum:
        dtype = pl.Enum(sorted({v for k in data if k != "VISITNUM" for v in data[k] if v}) + [""])
    return pl.DataFrame(
        {k: pl.Series(v, dtype=dtype if k != "VISITNUM" else None) for k, v in data.items()}
    )


def _nan_object(values):
    return pd.Series([np.nan if v is None else v for v in values], dtype=object)


def _string_view_dictionary(values):
    levels = sorted({v for v in values if v is not None})
    indices = pa.array([None if v is None else levels.index(v) for v in values], pa.int32())
    return pa.DictionaryArray.from_arrays(indices, pa.array(levels, pa.string_view()))


# Each makes a table of text columns (and a numeric `VISITNUM`, if there is one)
TABLES = {
    "polars": partial(_polars, dtype=pl.String),
    "polars-categorical": partial(_polars, dtype=pl.Categorical),
    "polars-enum": partial(_polars, dtype=pl.Enum),
    "pandas": partial(_pandas, make=pd.Series),
    "pandas-string": partial(_pandas, make=partial(pd.array, dtype="string")),
    "pandas-object-nan": partial(_pandas, make=_nan_object),
    "pandas-categorical": partial(_pandas, make=pd.Categorical),
    "pandas-arrow-dictionary": partial(
        _pandas,
        make=partial(pd.array, dtype=pd.ArrowDtype(pa.dictionary(pa.int32(), pa.string()))),
    ),
    "pandas-string-view": partial(
        _pandas, make=partial(pd.array, dtype=pd.ArrowDtype(pa.string_view()))
    ),
    "pandas-arrow-dictionary-view": partial(
        _pandas, make=lambda v: pd.arrays.ArrowExtensionArray(_string_view_dictionary(v))
    ),
    "pyarrow": partial(_pyarrow, make=partial(pa.array, type=pa.string())),
    "pyarrow-string-view": partial(_pyarrow, make=partial(pa.array, type=pa.string_view())),
    "pyarrow-dictionary": partial(
        _pyarrow, make=lambda v: pa.array(v, pa.string()).dictionary_encode()
    ),
    "pyarrow-dictionary-large": partial(
        _pyarrow, make=lambda v: pa.array(v, pa.large_string()).dictionary_encode()
    ),
    "pyarrow-dictionary-view": partial(_pyarrow, make=_string_view_dictionary),
}

each_table = pytest.mark.parametrize("make_table", TABLES.values(), ids=TABLES.keys())


@pytest.fixture(scope="module")
def engine():
    return NativeConformanceEngine("sdtmig", "3.4")


def _n_issues(engine, **datasets):
    result = engine.run(datasets)
    assert not [r for r in result.rule_results if r.status == "ERROR"]
    return {r.rule_id: r.n_issues for r in result.rule_results}


@each_table
def test_blank_and_null_values_are_both_missing(engine, make_table):
    n_issues = _n_issues(
        engine,
        DM=make_table(
            {
                "STUDYID": ["S1", "", None, "S1", "S1"],
                "DOMAIN": ["DM"] * 5,
                "USUBJID": ["S1-1", "S1-2", "S1-3", "", None],
                "SEX": ["M", "", None, "F", "BAD"],
            }
        ),
    )

    assert n_issues["SDTM-002"] == 2  # STUDYID is missing
    assert n_issues["SDTM-004"] == 2  # USUBJID is missing
    assert n_issues["SDTM-005"] == 0  # STUDYID is inconsistent
    assert n_issues["SDTM-007"] == 1  # SEX is not in the codelist (missing values are allowed)


@each_table
def test_row_findings_have_no_missing_value_text(engine, make_table):
    result = engine.run(
        {
            "VS": make_table(
                {
                    "STUDYID": ["", None, "S1"],
                    "DOMAIN": ["VS"] * 3,
                    "USUBJID": ["", None, "S1-3"],
                    "VISIT": [None, "", "Week 1"],
                    "VISITNUM": [None, None, 1.0],
                }
            )
        }
    )
    findings = {
        r.rule_id: [
            (f.row, f.usubjid, f.checked_column, f.checked_value, f.context) for f in r.row_findings
        ]
        for r in result.rule_results
    }

    assert findings["SDTM-002"] == [
        (0, None, "STUDYID", "", {"DOMAIN": "VS"}),
        (1, None, "STUDYID", "", {"DOMAIN": "VS"}),
    ]
    assert findings["SDTM-004"] == [
        (0, None, "USUBJID", "", {"DOMAIN": "VS"}),
        (1, None, "USUBJID", "", {"DOMAIN": "VS"}),
    ]


@each_table
def test_whitespace_is_not_missing(engine, make_table):
    dm = make_table({"STUDYID": [" ", ""], "DOMAIN": ["DM", "DM"], "USUBJID": ["1", " "]})
    n_issues = _n_issues(engine, DM=dm)

    assert n_issues["SDTM-002"] == 1
    assert n_issues["SDTM-004"] == 0


@each_table
def test_missing_values_pass_value_operations(make_table):
    # These are given a table straight, so missing values here are nulls
    df = nw.from_native(
        make_table({"USUBJID": ["1", "2", "3", "4"], "X": ["M", None, None, "BAD"]}),
        eager_only=True,
    )
    define_meta = MetadataImport(
        source_format="define_xml",
        variables=[VariableMetadata(name="X", allowed_values=["M"], required=True)],
    )
    operators = [
        "codelist_check",
        "consistency_check",
        "iso8601_check",
        "define_codelist_check",
        "define_required_check",
    ]
    operations = [{"operator": o, "params": {"column": "X", "codelist": "SEX"}} for o in operators]
    df = apply_operations(df, operations, ControlledTerminology.load_default(), {}, define_meta)

    assert df["_pb_X_valid"].to_list() == [True, True, True, False]
    assert df["_pb_X_consistent"].to_list() == [True, True, True, False]
    assert df["_pb_X_iso8601"].to_list() == [False, True, True, False]
    assert df["_pb_X_define_valid"].to_list() == [True, True, True, False]
    assert df["_pb_X_mandatory_ok"].to_list() == [True, False, False, True]


@each_table
def test_missing_values_are_equal_in_unique_per_subject(make_table):
    data = {
        "USUBJID": ["1", "1", None, None, "2"],
        "VISIT": [None, None, "a", "a", None],
        "VISITNUM": [None, None, 1.0, 1.0, None],
    }
    df = nw.from_native(make_table(data), eager_only=True)
    operations = [
        {"operator": "unique_per_subject", "params": {"column": c}} for c in ("VISIT", "VISITNUM")
    ]
    df = apply_operations(df, operations, ControlledTerminology.load_default(), {})

    assert df["_pb_VISIT_unique"].to_list() == [False, False, False, False, True]
    assert df["_pb_VISITNUM_unique"].to_list() == [False, False, False, False, True]


@pytest.mark.parametrize(
    "tbl",
    [
        pd.DataFrame({"USUBJID": [None, "2"], "SUBJID": pd.Categorical([1, None])}),
        pd.DataFrame({"USUBJID": [None, "2"], "SUBJID": pd.Categorical([1, ""])}),
        pa.table({"USUBJID": [None, "2"], "SUBJID": pa.array([1, None]).dictionary_encode()}),
        pl.DataFrame({"USUBJID": [None, "2"], "SUBJID": [1, None]}),
    ],
    ids=["pandas-categorical", "pandas-mixed-categorical", "pyarrow-dictionary", "polars"],
)
def test_numbers_are_not_converted(engine, tbl):
    result = {r.rule_id: r for r in engine.run({"DM": tbl}).rule_results}

    assert [f.context for f in result["SDTM-004"].row_findings] == [{"SUBJID": "1"}]


@each_table
def test_empty_tables(engine, make_table):
    dm = make_table({"STUDYID": [], "DOMAIN": [], "USUBJID": [], "SEX": []})

    assert _n_issues(engine, DM=dm)["SDTM-004"] == 0


@pytest.mark.parametrize(
    "tbl",
    [
        pd.DataFrame({"USUBJID": pd.Categorical([], categories=["1", ""])}),
        pd.DataFrame(),
        pl.DataFrame(),
        pa.table({}),
    ],
    ids=["pandas-categories-only", "pandas-no-columns", "polars-no-columns", "pyarrow-no-columns"],
)
def test_tables_with_no_values(engine, tbl):
    assert _n_issues(engine, DM=tbl)["SDTM-004"] == 0


def test_pandas_index_and_input_are_kept(engine):
    dm = pd.DataFrame(
        {"USUBJID": ["1", "", "3"], "STUDYID": pd.Categorical(["", "S", "S"])}, index=[5, 5, 1]
    )
    before = dm.copy()
    result = {r.rule_id: r for r in engine.run({"DM": dm}).rule_results}

    assert [(f.row, f.usubjid) for f in result["SDTM-002"].row_findings] == [(0, "1")]
    assert [(f.row, f.usubjid) for f in result["SDTM-004"].row_findings] == [(1, None)]
    pd.testing.assert_frame_equal(dm, before)


def test_blank_values_in_xpt_file(engine, tmp_path):
    pyreadstat = pytest.importorskip("pyreadstat")

    dm, _ = pyreadstat.read_xport(pb.load_metadata_example("dm.xpt"))
    assert _n_issues(engine, DM=dm)["SDTM-004"] == 0

    dm.loc[1, "USUBJID"] = None
    dm.loc[2, "SEX"] = None
    pyreadstat.write_xport(dm, str(tmp_path / "dm.xpt"), table_name="DM")
    dm, _ = pyreadstat.read_xport(str(tmp_path / "dm.xpt"))
    assert (dm.loc[1, "USUBJID"], dm.loc[2, "SEX"]) == ("", "")

    result = {r.rule_id: r for r in engine.run({"DM": dm}).rule_results}
    assert [(f.row, f.usubjid) for f in result["SDTM-004"].row_findings] == [(1, None)]
    assert result["SDTM-007"].n_issues == 0
