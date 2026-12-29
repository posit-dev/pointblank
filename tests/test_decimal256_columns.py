from decimal import Decimal

import pyarrow as pa

import pointblank as pb


def _table(precision: int = 10):
    return pa.table(
        {
            "id": [1, 2],
            "x": pa.array([Decimal("1.1"), Decimal("2.2")], type=pa.decimal256(precision, 1)),
        }
    )


def test_preview_and_step_report_on_decimal256():
    tbl = _table()

    html = pb.preview(tbl).as_raw_html()
    assert "1.1" in html

    validation = pb.Validate(tbl).col_vals_gt("x", 10).interrogate()
    assert validation.n_failed(i=1, scalar=True) == 2
    report = validation.get_step_report(i=1).as_raw_html()
    assert "1.1" in report


def test_compare_and_tbl_match_on_decimal256():
    tbl = _table()
    other = _table()

    assert pb.compare(tbl, other, keys="id").status_counts["match"] == 2
    assert pb.Validate(tbl).tbl_match(other).interrogate().all_passed()


def test_decimal256_checks_still_run():
    tbl = _table()

    validation = pb.Validate(tbl).col_vals_gt("x", 1).interrogate()
    assert validation.n_passed(i=1, scalar=True) == 2


def test_wide_decimal256_preview():
    tbl = _table(precision=40)

    html = pb.preview(tbl).as_raw_html()
    assert "1.1" in html


def test_decimal256_with_a_scale_past_38_digits():
    # (an empty table casts to any `decimal128`, but Polars can't read a scale past 38 digits)
    tbl = pa.table({"x": pa.array([], type=pa.decimal256(76, 50))})
    assert pb.preview(tbl).as_raw_html()

    tbl = pa.table({"x": pa.array([Decimal("1.5")], type=pa.decimal256(76, 50))})
    validation = pb.Validate(tbl).col_vals_gt("x", 1).interrogate()
    assert validation.all_passed()
    assert validation.get_step_report(i=1).as_raw_html()
