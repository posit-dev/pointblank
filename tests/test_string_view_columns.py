import pandas as pd
import pyarrow as pa
import pytest

import pointblank as pb

VALUES = ["ab", "cd", "a", None]


def _arrow_table(dictionary: bool = False):
    array = pa.array(VALUES, type=pa.string_view())
    if dictionary:
        array = array.dictionary_encode()
    return pa.table({"x": array})


def _pandas_table():
    return pd.DataFrame({"x": pd.Series(VALUES, dtype=pd.ArrowDtype(pa.string_view()))})


@pytest.mark.parametrize("dictionary", [False, True])
def test_string_steps_on_pyarrow_string_view(dictionary):
    tbl = _arrow_table(dictionary)

    regex = pb.Validate(tbl).col_vals_regex("x", r"^a").interrogate()
    assert regex.n_passed(i=1, scalar=True) == 2
    assert regex.validation_info[0].eval_error is None

    in_set = pb.Validate(tbl).col_vals_in_set("x", ["a", "ab"]).interrogate()
    assert in_set.n_passed(i=1, scalar=True) == 2

    blank = pb.Validate(tbl).col_vals_blank("x").interrogate()
    assert blank.n_passed(i=1, scalar=True) == 0

    later = pb.Validate(tbl).col_vals_regex("x", r"^a").col_exists("x").interrogate()
    assert later.n_passed() == {1: 2, 2: 1}


def test_string_steps_on_pandas_string_view():
    tbl = _pandas_table()

    regex = pb.Validate(tbl).col_vals_regex("x", r"^a").interrogate()
    assert regex.n_passed(i=1, scalar=True) == 2

    in_set = pb.Validate(tbl).col_vals_in_set("x", ["a"]).interrogate()
    assert in_set.n_passed(i=1, scalar=True) == 1


def test_compare_and_tbl_match_on_string_view():
    source = pa.table({"id": [1, 2, 3], "x": pa.array(["ab", "cd", "a"], type=pa.string_view())})
    target = pa.table({"id": [1, 2, 3], "x": pa.array(["ab", "cd", "a"], type=pa.string())})

    assert pb.compare(source, source, keys="id").status_counts["match"] == 3
    assert pb.compare(source, target, keys="id").status_counts["match"] == 3
    assert pb.Validate(source).tbl_match(source).interrogate().all_passed()


def test_in_table_and_summary_on_string_view():
    tbl = _arrow_table()

    validation = (
        pb.Validate(tbl).col_vals_in_table("x", ref_table=tbl, ref_column="x").interrogate()
    )
    assert validation.n_passed(i=1, scalar=True) == 3

    html = pb.col_summary_tbl(tbl).as_raw_html()
    assert "x" in html

    pandas_html = pb.col_summary_tbl(_pandas_table()).as_raw_html()
    assert "x" in pandas_html
