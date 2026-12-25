import ibis
import pytest

import pointblank as pb


@pytest.fixture
def tbl():
    con = ibis.duckdb.connect()
    con.raw_sql(
        "create table t as select 1 as id, timestamp '2026-01-03' - timestamp '2026-01-01' as took"
    )
    return con.table("t")


def test_preview_interval_column(tbl):
    assert "2 days" in pb.preview(tbl).as_raw_html()


def test_step_report_interval_column(tbl):
    validation = pb.Validate(tbl).col_vals_gt("id", 5).interrogate()

    assert "2 days" in validation.get_step_report(i=1).as_raw_html()
