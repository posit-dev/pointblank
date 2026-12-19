import math

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import pointblank as pb


def _make_float_tbl(tbl_type: str, data: dict):
    if tbl_type == "polars":
        return pl.DataFrame(data)
    if tbl_type == "polars_lazy":
        return pl.LazyFrame(data)
    if tbl_type == "pandas":
        return pd.DataFrame(data)
    if tbl_type == "pyarrow":
        return pa.table({k: pa.array(v, type=pa.float64()) for k, v in data.items()})
    if tbl_type == "duckdb":
        import ibis

        return ibis.duckdb.connect().create_table("tbl", pl.DataFrame(data).to_arrow())
    raise ValueError(tbl_type)


@pytest.fixture
def spec():
    return pb.MissingSpec(reasons={-99: "not_asked", -98: "refused"})


def _info(v):
    return v.validation_info[0]


class TestColMissingOnlyCoded:
    def test_flags_undocumented_code(self, spec):
        # -95 is undocumented; reals in [0,120]; -99/-98 documented
        tbl = pl.DataFrame({"age": [34, -98, 41, -95, 29, -99, 55]})
        v = (
            pb.Validate(data=tbl)
            .col_missing_only_coded(columns="age", missing=spec, min_val=0, max_val=120)
            .interrogate()
        )
        info = _info(v)
        assert info.n == 7
        assert info.n_failed == 1  # only -95

    def test_all_documented_or_real_passes(self, spec):
        tbl = pl.DataFrame({"age": [34, -98, 41, -99, 29]})
        v = (
            pb.Validate(data=tbl)
            .col_missing_only_coded(columns="age", missing=spec, min_val=0, max_val=120)
            .interrogate()
        )
        assert _info(v).n_failed == 0

    def test_allowed_set(self, spec):
        tbl = pl.DataFrame({"grade": [1, 2, -99, 3, -95, -98]})
        v = (
            pb.Validate(data=tbl)
            .col_missing_only_coded(columns="grade", missing=spec, allowed=[1, 2, 3])
            .interrogate()
        )
        # -95 is undocumented -> 1 failure
        assert _info(v).n_failed == 1

    def test_null_documented_when_null_is_missing(self):
        spec = pb.MissingSpec(reasons={-99: "not_asked"}, null_is_missing=True)
        tbl = pl.DataFrame({"age": [34, None, -99, 200]})
        v = (
            pb.Validate(data=tbl)
            .col_missing_only_coded(columns="age", missing=spec, min_val=0, max_val=120)
            .interrogate()
        )
        # null passes (documented as unknown), -99 passes, 200 out of range -> fail
        assert _info(v).n_failed == 1

    def test_null_fails_when_not_missing(self):
        spec = pb.MissingSpec(reasons={-99: "not_asked"}, null_is_missing=False)
        tbl = pl.DataFrame({"age": [34, None, -99, 41]})
        v = (
            pb.Validate(data=tbl)
            .col_missing_only_coded(columns="age", missing=spec, min_val=0, max_val=120)
            .interrogate()
        )
        # null is neither documented nor a real value -> fail
        assert _info(v).n_failed == 1

    def test_requires_a_real_value_constraint(self, spec):
        tbl = pl.DataFrame({"age": [1, 2, 3]})
        with pytest.raises(ValueError, match="at least one of"):
            pb.Validate(data=tbl).col_missing_only_coded(columns="age", missing=spec)

    def test_missing_must_be_spec(self):
        tbl = pl.DataFrame({"age": [1, 2, 3]})
        with pytest.raises(TypeError):
            pb.Validate(data=tbl).col_missing_only_coded(
                columns="age", missing={-99: "x"}, min_val=0, max_val=10
            )

    def test_pandas_backend(self, spec):
        tbl = pd.DataFrame({"age": [34, -98, -95, 200]})
        v = (
            pb.Validate(data=tbl)
            .col_missing_only_coded(columns="age", missing=spec, min_val=0, max_val=120)
            .interrogate()
        )
        # -95 undocumented, 200 out of range -> 2 failures
        assert _info(v).n_failed == 2

    def test_report_and_step_report(self, spec):
        tbl = pl.DataFrame({"age": [34, -98, -95, 41]})
        v = (
            pb.Validate(data=tbl)
            .col_missing_only_coded(columns="age", missing=spec, min_val=0, max_val=120, brief=True)
            .interrogate()
        )
        assert v.get_tabular_report() is not None
        assert v.get_step_report(i=1) is not None

    @pytest.mark.parametrize("lang", ["en", "fr", "de", "ja", "ar", "zh-Hans"])
    def test_brief_langs(self, spec, lang):
        tbl = pl.DataFrame({"age": [34, -95]})
        v = (
            pb.Validate(data=tbl, lang=lang)
            .col_missing_only_coded(columns="age", missing=spec, min_val=0, max_val=120, brief=True)
            .interrogate()
        )
        assert _info(v).autobrief

    def test_float_column_int_sentinels_and_allowed(self, spec):
        # Polars >= 2.0 no longer coerces between integers and floats in `is_in()`
        tbl = pl.DataFrame({"code": [1.0, -98.0, 2.0, -95.0, 3.0, -99.0]})
        v = (
            pb.Validate(data=tbl)
            .col_missing_only_coded(columns="code", missing=spec, allowed=[1, 2, 3])
            .interrogate()
        )
        info = _info(v)
        assert info.n == 6
        assert info.n_failed == 1  # only -95

    @pytest.mark.parametrize("tbl_type", ["polars", "polars_lazy", "pandas", "pyarrow", "duckdb"])
    @pytest.mark.parametrize("null_is_missing", [False, True])
    @pytest.mark.parametrize(
        "bounds, expected_false, expected_true",
        [
            ({"min_val": 0}, (3, 3), (5, 1)),
            ({"max_val": 120}, (3, 3), (5, 1)),
            ({"min_val": 0, "max_val": 120}, (2, 4), (4, 2)),
        ],
        ids=["min_only", "max_only", "min_and_max"],
    )
    def test_nan_in_range_check_cross_backend(
        self, tbl_type, null_is_missing, bounds, expected_false, expected_true
    ):
        spec = pb.MissingSpec(reasons={-99.0: "not_asked"}, null_is_missing=null_is_missing)
        tbl = _make_float_tbl(tbl_type, {"age": [34.0, -99.0, math.nan, None, -5.0, 200.0]})
        v = (
            pb.Validate(data=tbl)
            .col_missing_only_coded(columns="age", missing=spec, **bounds)
            .interrogate()
        )
        expected = expected_true if null_is_missing else expected_false
        assert (v.n_passed(i=1, scalar=True), v.n_failed(i=1, scalar=True)) == expected

    @pytest.mark.parametrize("dtype", [pl.Int64, pl.Decimal(10, 2)], ids=["int64", "decimal"])
    def test_non_float_range_check_with_null_not_missing(self, dtype):
        spec = pb.MissingSpec(reasons={-99: "not_asked"}, null_is_missing=False)
        tbl = pl.DataFrame({"age": [34, -99, None, -5]}, schema={"age": dtype})
        v = (
            pb.Validate(data=tbl)
            .col_missing_only_coded(columns="age", missing=spec, min_val=0)
            .interrogate()
        )
        assert (v.n_passed(i=1, scalar=True), v.n_failed(i=1, scalar=True)) == (2, 2)
