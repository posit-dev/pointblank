import pandas as pd
import pyarrow as pa
import pytest

import pointblank as pb

VALUES = [b"ab", b"cd", b"a", None]


def _arrow_table(kind: str):
    if kind == "binary_view":
        array = pa.array(VALUES, type=pa.binary_view())
    elif kind == "fixed":
        array = pa.array([b"ab", b"cd", b"aa", None], type=pa.binary(2))
    elif kind == "dictionary":
        array = pa.array(VALUES, type=pa.binary_view()).dictionary_encode()
    else:
        raise ValueError(kind)
    return pa.table({"x": array})


@pytest.mark.parametrize("kind", ["binary_view", "fixed", "dictionary"])
def test_string_and_set_steps_on_binary_view(kind):
    tbl = _arrow_table(kind)

    regex = pb.Validate(tbl).col_vals_regex("x", "a").interrogate()
    assert regex.validation_info[0].eval_error is None
    assert regex.n_passed(i=1, scalar=True) >= 1

    blank = pb.Validate(tbl).col_vals_blank("x").interrogate()
    assert blank.validation_info[0].eval_error is None

    in_set = pb.Validate(tbl).col_vals_in_set("x", ["a"]).interrogate()
    assert in_set.validation_info[0].eval_error is None


def test_pandas_binary_view_matches_binary():
    view = pd.DataFrame({"x": pd.Series([b"ab", b"a"], dtype=pd.ArrowDtype(pa.binary_view()))})
    plain = pd.DataFrame({"x": pd.Series([b"ab", b"a"], dtype=pd.ArrowDtype(pa.binary()))})

    view_result = pb.Validate(view).col_vals_eq("x", b"a").interrogate()
    plain_result = pb.Validate(plain).col_vals_eq("x", b"a").interrogate()
    assert view_result.n_passed(i=1, scalar=True) == plain_result.n_passed(i=1, scalar=True)


@pytest.mark.parametrize("kind", ["binary_view", "fixed", "dictionary"])
def test_schema_match_sees_the_binary_types_as_they_are(kind):
    # (the other steps read these columns as `binary`, but the schema step checks the table's
    # own column types, so a schema taken from the table still matches it)
    tbl = _arrow_table(kind)

    validation = (
        pb.Validate(tbl).col_vals_regex("x", "a").col_schema_match(pb.Schema(tbl=tbl)).interrogate()
    )
    assert validation.validation_info[0].eval_error is None
    assert validation.validation_info[1].eval_error is None
    assert validation.validation_info[1].all_passed


def test_view_cast_can_keep_the_binary_types():
    from pointblank._utils import _arrow_string_views_as_strings

    tbl = pa.table(
        {
            "s": pa.array(["a"], type=pa.string_view()),
            "b": pa.array([b"ab"], type=pa.binary(2)),
        }
    )

    assert _arrow_string_views_as_strings(tbl).schema.types == [pa.string(), pa.binary()]
    assert _arrow_string_views_as_strings(tbl, binary=False).schema.types == [
        pa.string(),
        pa.binary(2),
    ]
