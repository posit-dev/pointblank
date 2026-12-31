import pyarrow as pa
import pytest

import pointblank as pb
from pointblank._utils import _month_day_nano_text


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


@pytest.mark.parametrize(
    "value, text",
    [
        ((0, 0, 0), "00:00:00"),
        ((1, 2, 0), "1 month 2 days"),
        ((-1, -2, -3_600_000_000_000), "-1 month -2 days -01:00:00"),
        # (the fraction of a second is kept apart from the hours, minutes, and seconds)
        ((2, 0, 1_500_000_000), "2 months 00:00:01.5"),
        ((0, 0, 90_061_000_000_000), "25:01:01"),
        ((0, 0, 61_000_000_001), "00:01:01.000000001"),
    ],
)
def test_month_day_nano_text(value, text):
    # (as DuckDB writes an interval, but with nanoseconds too)
    assert _month_day_nano_text(pa.MonthDayNano(value)) == text


def test_month_day_nano_text_missing_value():
    assert _month_day_nano_text(None) is None
