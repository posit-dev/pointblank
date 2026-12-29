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


@pytest.mark.parametrize("dictionary", [False, True])
def test_segments_by_a_string_view_column(dictionary):
    tbl = _arrow_table(dictionary).append_column("n", pa.array([1, 2, 3, 4]))

    validation = pb.Validate(tbl).col_vals_gt("n", 1, segments="x").interrogate()

    assert [step.segments for step in validation.validation_info] == [
        ("x", "a"),
        ("x", "ab"),
        ("x", "cd"),
        ("x", None),
    ]
    assert validation.n_passed() == {1: 1, 2: 0, 3: 1, 4: 1}
    assert not any(step.eval_error for step in validation.validation_info)


def test_preview_and_missing_values_of_a_dictionary_of_string_views():
    # Polars (1.33) crashes on reading a dictionary of short string views cast from strings
    values = pa.array(["ab", "cd"]).cast(pa.string_view())
    array = pa.DictionaryArray.from_arrays(pa.array([0, 1, 0, None], pa.int32()), values)
    tbl = pa.table({"x": array})

    assert "cd" in pb.preview(tbl).as_raw_html()
    assert "x" in pb.missing_vals_tbl(tbl).as_raw_html()


def test_string_views_are_read_as_strings_with_their_metadata():
    from pointblank._utils import _arrow_string_views_as_strings

    ordered = pa.DictionaryArray.from_arrays(
        pa.array([1, 0, None], pa.int8()), pa.array(["a", "b"], pa.string_view()), ordered=True
    )
    field = pa.field("x", pa.string_view(), metadata={"unit": "none"})
    schema = pa.schema([field, pa.field("y", ordered.type)], metadata={"source": "test"})
    tbl = pa.table([pa.array(["ab", None, "c"], pa.string_view()), ordered], schema=schema)

    out = _arrow_string_views_as_strings(tbl)

    assert out.schema.field("x").type == pa.string()
    assert out.schema.field("x").metadata == {b"unit": b"none"}
    assert out.schema.field("y").type == pa.dictionary(pa.int8(), pa.string(), ordered=True)
    assert out.schema.metadata == {b"source": b"test"}
    assert out.to_pylist() == tbl.to_pylist()

    # The columns of a pandas table are replaced by position, since their names can repeat
    frame = pd.DataFrame([["ab", 1, "c"], [None, 2, "d"]], columns=["x", "n", "x"]).astype(
        {"x": pd.ArrowDtype(pa.string_view())}
    )
    out = _arrow_string_views_as_strings(frame)
    assert list(out.columns) == ["x", "n", "x"]
    assert [str(dtype) for dtype in out.dtypes] == ["string[pyarrow]", "int64", "string[pyarrow]"]
    assert out.iloc[:, 2].tolist() == ["c", "d"]
    assert out.iloc[:, 0].isna().tolist() == [False, True]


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
