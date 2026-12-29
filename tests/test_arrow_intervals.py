import pyarrow as pa

import pointblank as pb


def _table():
    return pa.table(
        {
            "id": [1, 2],
            "took": pa.array([(0, 1, 0), (0, 2, 0)], type=pa.month_day_nano_interval()),
        }
    )


def test_preview_arrow_interval_column():
    html = pb.preview(_table()).as_raw_html()
    assert "1 day" in html
    assert "2 days" in html


def test_missing_vals_tbl_arrow_interval_column():
    html = pb.missing_vals_tbl(_table()).as_raw_html()
    assert "took" in html


def test_compare_and_tbl_match_arrow_interval_column():
    tbl = _table()
    assert pb.compare(tbl, tbl, keys="id").status_counts["match"] == 2
    assert pb.Validate(tbl).tbl_match(tbl).interrogate().all_passed()


def test_step_report_arrow_interval_column():
    validation = pb.Validate(_table()).col_vals_gt("id", 5).interrogate()
    html = validation.get_step_report(i=1).as_raw_html()
    assert "1 day" in html
