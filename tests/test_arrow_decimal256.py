"""PyArrow decimal256 at the Polars import boundary (issue #948)."""

from decimal import Decimal

import polars as pl
import pyarrow as pa
import pytest

import pointblank as pb


def _table(dtype, *values):
    amounts = pa.array([Decimal(v) if v is not None else None for v in values], type=dtype)
    return pa.table({"id": range(len(values)), "amount": amounts})


def test_decimal256_preview_and_step_report():
    tbl = _table(pa.decimal256(10, 2), "1.25", "2.50")

    assert "1.25" in pb.preview(tbl).as_raw_html()
    check = pb.Validate(tbl).col_vals_gt("amount", 2).interrogate()
    assert check.n_failed() == {1: 1}
    assert "1.25" in check.get_step_report(i=1).as_raw_html()
    assert tbl.schema.field("amount").type == pa.decimal256(10, 2)


def test_decimal256_compare_numeric():
    dtype = pa.decimal256(10, 2)
    left = _table(dtype, "1.25", "2.50", None)
    right = _table(dtype, "1.00", "2.00", None)

    assert pb.compare(left, right, keys="id", tolerance=0.25).n_changed == 1
    assert pb.Validate(left).tbl_match(left).interrogate().all_passed()


def test_decimal256_compare_wide_values():
    dtype = pa.decimal256(50, 2)
    large = "1234567890123456789012345678901234567890"
    left = _table(dtype, "1.00", large + ".01", None)
    right = _table(dtype, "1.00", large + ".02", None)

    assert large + ".01" in pb.preview(left).as_raw_html()
    assert pb.compare(left, right, keys="id").n_changed == 1

    # A large value in just one table mustn't turn into a schema difference.
    small = _table(dtype, "1.00", "2.00", None)
    result = pb.compare(left, small, keys="id")
    assert not result.schema_diff.dtype_changed
    assert result.status_counts["match"] == 2


@pytest.mark.parametrize("scale, value", [(-2, "1200"), (40, "1E-40")])
def test_decimal256_scale_outside_polars_range(scale, value):
    tbl = _table(pa.decimal256(50, scale), value)
    assert str(tbl["amount"][0]) in pb.preview(tbl).as_raw_html()
    assert pb.compare(tbl, tbl, keys="id").status_counts["match"] == 1


def test_decimal256_reference_table_for_polars():
    ref = _table(pa.decimal256(10, 2), "1.25", "2.50")
    data = pl.DataFrame({"amount": [Decimal("1.25"), Decimal("1.50")]})
    check = pb.Validate(data).col_vals_in_table("amount", ref_table=ref, ref_column="amount")
    assert check.interrogate().n_passed() == {1: 1}


def test_decimal256_wide_values_in_one_table_with_renamed_columns():
    large = "1234567890123456789012345678901234567890"
    left = _table(pa.decimal256(50, 2), "1.00", large + ".01")
    right = _table(pa.decimal128(38, 2), "1.00", "2.00").rename_columns(["id", "total"])

    result = pb.compare(left, right, keys="id", column_map={"amount": "total"})
    assert not result.schema_diff.dtype_changed
    assert result.status_counts == {**result.status_counts, "match": 1, "changed": 1}

    # (a column that fits stays a decimal, so a numeric tolerance still applies to it)
    result = pb.compare(
        _table(pa.decimal256(10, 2), "1.00", "2.00"),
        _table(pa.decimal128(10, 2), "1.20", "2.00"),
        keys="id",
        tolerance=0.25,
    )
    assert result.n_changed == 0
