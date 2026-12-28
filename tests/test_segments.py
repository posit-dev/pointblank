from datetime import datetime
from decimal import Decimal

from hypothesis import given, strategies as st
import pytest

from pointblank.validate import (
    Validate,
    load_dataset,
)
from pointblank.segments import (
    Segment,
    seg_group,
)

import pandas as pd
import polars as pl


def test_segment_class_fails_not_list():
    with pytest.raises(TypeError, match="Segments must be lists"):
        Segment((1, 2, 3))


def test_segment_class_fails_not_nested_lists():
    with pytest.raises(TypeError, match="Sub-segments must be lists."):
        Segment([1, 2, 3])


def test_segment_class_fails_mixed_types():
    with pytest.raises(TypeError, match="All segment values must have the same type"):
        Segment([[1, 2, 3], ["a", "b"]])


def test_segment_class():
    seg1 = Segment([[1, 2, 3]])
    seg2 = Segment([[1, 2, 3], [4, 5]])
    assert seg1.segments == [[1, 2, 3]]
    assert seg2.segments == [[1, 2, 3], [4, 5]]


def test_seg_group():
    seg1 = seg_group([1, 2, 3])
    seg2 = seg_group([[1, 2, 3], [4, 5]])
    assert seg1 == Segment([[1, 2, 3]])
    assert seg2 == Segment([[1, 2, 3], [4, 5]])


def test_seg_group_invalid_input():
    with pytest.raises(ValueError, match="Must input a list of values for a segment"):
        seg_group("not a list")


# TODO: expand to all tbl_types
@pytest.mark.parametrize("tbl_type", ["pandas", "polars"])
def test_segments_str(tbl_type):
    validation = (
        Validate(data=load_dataset(dataset="small_table", tbl_type=tbl_type))
        .col_vals_gt(
            columns="d",
            value=100,
            segments="f",
        )
        .interrogate()
    )
    assert validation.n_passed(i=1, scalar=True) == 6
    assert validation.n_passed(i=2, scalar=True) == 5
    assert validation.n_passed(i=3, scalar=True) == 2


# TODO: expand to all tbl_types
@pytest.mark.parametrize("tbl_type", ["pandas", "polars"])
def test_segments_tuple_with_single_value(tbl_type):
    validation = (
        Validate(data=load_dataset(dataset="small_table", tbl_type=tbl_type))
        .col_vals_gt(
            columns="d",
            value=100,
            segments=("f", "low"),
        )
        .interrogate()
    )
    assert validation.n_passed(i=1, scalar=True) == 5


# TODO: expand to all tbl_types
@pytest.mark.parametrize("tbl_type", ["pandas", "polars"])
def test_segments_tuple_with_multiple_values(tbl_type):
    validation = (
        Validate(data=load_dataset(dataset="small_table", tbl_type=tbl_type))
        .col_vals_gt(
            columns="d",
            value=100,
            segments=("f", ["low", "high"]),
        )
        .interrogate()
    )
    assert validation.n_passed(i=1, scalar=True) == 5
    assert validation.n_passed(i=2, scalar=True) == 6


# TODO: expand to all tbl_types
@pytest.mark.parametrize("tbl_type", ["pandas", "polars"])
def test_segments_with_multiple_criteria(tbl_type):
    validation = (
        Validate(data=load_dataset(dataset="small_table", tbl_type=tbl_type))
        .col_vals_gt(
            columns="d",
            value=100,
            segments=["f", ("a", [1, 2])],
        )
        .interrogate()
    )
    assert validation.n_passed(i=1, scalar=True) == 6
    assert validation.n_passed(i=2, scalar=True) == 5
    assert validation.n_passed(i=3, scalar=True) == 2
    assert validation.n_passed(i=4, scalar=True) == 1
    assert validation.n_passed(i=5, scalar=True) == 3


# TODO: expand to all tbl_types
@pytest.mark.parametrize("tbl_type", ["pandas", "polars"])
def test_segments_with_multiple_criteria_2(tbl_type):
    validation = (
        Validate(data=load_dataset(dataset="small_table", tbl_type=tbl_type))
        .col_vals_gt(
            columns="d",
            value=100,
            segments=[("a", [1, 2]), ("f", ("low", "high"))],
        )
        .interrogate()
    )
    assert validation.n_passed(i=1, scalar=True) == 1
    assert validation.n_passed(i=2, scalar=True) == 3
    assert validation.n_passed(i=3, scalar=True) == 5
    assert validation.n_passed(i=4, scalar=True) == 6


# TODO: use a dataframe agnostic way to handle datetime segments
@pytest.mark.parametrize("tbl_type", ["polars"])
def test_segments_with_dates(tbl_type):
    from datetime import date

    validation = (
        Validate(data=load_dataset(dataset="small_table", tbl_type=tbl_type))
        .col_vals_gt(
            columns="d",
            value=100,
            segments=("date", (date(2016, 1, 4), date(2016, 1, 5))),
        )
        .interrogate()
    )
    assert validation.n_passed(i=1, scalar=True) == 2
    assert validation.n_passed(i=2, scalar=True) == 1


# TODO: need to expand with different lambda functions depending on tbl_type
@pytest.mark.parametrize("tbl_type", ["polars"])
def test_segments_with_preprocessing(tbl_type):
    validation = (
        Validate(data=load_dataset(dataset="small_table", tbl_type=tbl_type))
        .col_vals_gt(
            columns="d",
            value=100,
            pre=lambda df: df.with_columns(
                d_category=pl.when(pl.col("d") > 150).then(pl.lit("high")).otherwise(pl.lit("low"))
            ),
            segments="d_category",
        )
        .interrogate()
    )
    assert validation.n_passed(i=1, scalar=True) == 12
    assert validation.n_passed(i=2, scalar=True) == 1


# TODO: expand to all tbl_types
@pytest.mark.parametrize("tbl_type", ["pandas", "polars"])
def test_segments_with_null_values(tbl_type):
    validation = (
        Validate(data=load_dataset(dataset="small_table", tbl_type=tbl_type))
        .col_vals_gt(
            columns="d",
            value=100,
            segments=("c", None),
        )
        .interrogate()
    )
    assert validation.n_passed(i=1, scalar=True) == 2


# TODO: expand to all tbl_types
@pytest.mark.parametrize("tbl_type", ["pandas", "polars"])
def test_segments_with_seg_group(tbl_type):
    validation = (
        Validate(data=load_dataset(dataset="small_table", tbl_type=tbl_type))
        .col_vals_gt(
            columns="d",
            value=100,
            segments=("f", seg_group(["low", "high"])),
        )
        .interrogate()
    )
    assert validation.n_passed(i=1, scalar=True) == 11


# TODO: expand to all tbl_types
@pytest.mark.parametrize("tbl_type", ["pandas", "polars"])
def test_segments_with_multiple_seg_groups(tbl_type):
    validation = (
        Validate(data=load_dataset(dataset="small_table", tbl_type=tbl_type))
        .col_vals_gt(
            columns="d",
            value=100,
            segments=("a", seg_group([[1, 2, 3], [4], [7, 8]])),
        )
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 7
    assert validation.n_passed(i=2, scalar=True) == 3
    assert validation.n_passed(i=3, scalar=True) == 2


def test_segments_str_lazyframe():
    df = pl.DataFrame({"x": [1.0, -1.0, 2.0], "region": ["US", "US", "EU"]})
    validation_lazy = Validate(data=df.lazy()).col_vals_gt("x", 0, segments="region").interrogate()
    validation_eager = Validate(data=df).col_vals_gt("x", 0, segments="region").interrogate()

    # Both should produce the same number of expanded steps
    assert len(validation_lazy.validation_info) == len(validation_eager.validation_info)

    # EU: 1 row, 1 passes; US: 2 rows, 1 passes
    assert validation_lazy.n_passed(i=1, scalar=True) == validation_eager.n_passed(i=1, scalar=True)
    assert validation_lazy.n_passed(i=2, scalar=True) == validation_eager.n_passed(i=2, scalar=True)


@pytest.mark.parametrize("lazy", [False, True])
def test_seg_group_float_column_int_values(lazy):
    # Polars >= 2.0 no longer coerces between integers and floats in `is_in()`
    df = pl.DataFrame({"x": [1, -1, 2, 3], "g": [1.0, 2.0, 3.0, 4.0]})
    validation = (
        Validate(data=df.lazy() if lazy else df)
        .col_vals_gt("x", 0, segments=("g", seg_group([[1, 2], [3, 4]])))
        .interrogate()
    )

    assert validation.n_passed(i=1, scalar=True) == 1
    assert validation.n_failed(i=1, scalar=True) == 1
    assert validation.n_passed(i=2, scalar=True) == 2


@pytest.mark.parametrize(
    "nullable, segments, expected",
    [
        (False, ("net", seg_group([1.1, 2.2])), [1, 2]),
        (True, ("net", seg_group([1.1, 2.2])), [1, 2]),
        (False, ("net", 1.1), [1]),
        (False, ("net", seg_group([3, 4])), [3]),
        (False, ("rate", seg_group([1.1, 2.2])), [1, 2]),
        (False, ("day", seg_group([datetime(2024, 1, 1), datetime(2024, 1, 2)])), [1, 2]),
    ],
    ids=["floats", "floats-nullable", "single", "integers", "float-column", "datetime-column"],
)
def test_seg_group_pandas_decimal_column(nullable, segments, expected):
    # `Decimal("1.1")` isn't equal to the float 1.1, but the group is compared as written
    tbl = pd.DataFrame(
        {
            "x": [1, 2, 3, 4],
            "net": [Decimal("1.1"), Decimal("2.2"), Decimal("3"), pd.NA if nullable else None],
            "rate": [1.1, 2.2, 3.0, None],
            "day": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", None]),
        }
    )
    if nullable:
        tbl = tbl.convert_dtypes()
    assert tbl["net"].dtype == object

    # Every selected row fails, so the extract holds the rows of the segment
    validation = Validate(tbl).col_vals_lt("x", 0, segments=segments).interrogate()

    step = validation.validation_info[0]
    assert step.eval_error is None
    assert (step.n, step.n_failed) == (len(expected), len(expected))
    assert validation.get_data_extracts(i=1, frame=True)["x"].tolist() == expected


@pytest.mark.parametrize("nullable", [False, True])
@pytest.mark.parametrize(
    "net",
    [
        [1.1, 2.0, Decimal("3"), None],
        [Decimal("1.1"), 2.0, 3, None],
        [1.1, Decimal("2.0"), "3", None],
    ],
    ids=["floats", "integer", "string"],
)
def test_seg_group_pandas_mixed_float_and_decimal_column(nullable, net):
    # A float of the group is found both as a float and as a `Decimal` in a column holding both
    # (and other values)
    tbl = pd.DataFrame({"x": [-1, 1, 2, 3], "net": net})
    if nullable:
        tbl = tbl.convert_dtypes()

    validation = (
        Validate(tbl).col_vals_gt("x", 0, segments=("net", seg_group([1.1, 2.0]))).interrogate()
    )

    step = validation.validation_info[0]
    assert step.eval_error is None
    assert (step.n, step.n_failed) == (2, 1)
    assert validation.all_passed() is False


@pytest.mark.parametrize("tbl_type", ["pandas", "polars", "duckdb"])
def test_segments_str_with_null_values(tbl_type):
    # Column `c` has missing values; deriving segments from it should give every backend the same
    # sorted set of segments with a single `None` segment at the end
    validation = (
        Validate(data=load_dataset(dataset="small_table", tbl_type=tbl_type))
        .col_vals_gt(
            columns="d",
            value=100,
            segments="c",
        )
        .interrogate()
    )

    assert [v.segments[1] for v in validation.validation_info] == [2, 3, 4, 7, 8, 9, None]
    assert not any(v.eval_error for v in validation.validation_info)
    assert validation.n(i=1, scalar=True) == 1
    assert validation.n(i=2, scalar=True) == 3
    assert validation.n(i=7, scalar=True) == 2
    assert validation.n_passed(i=7, scalar=True) == 2


@pytest.mark.parametrize(
    "dtype", [None, "string", pytest.param("string[pyarrow]", id="string-pyarrow")]
)
def test_segments_str_with_null_values_pandas_string_columns(dtype):
    # Pandas represents a missing string as `nan` or `pd.NA` depending on the dtype; both must be
    # treated as a `None` segment rather than making the step an evaluation error
    df = pd.DataFrame({"x": [1, -1, 2, 3], "region": ["US", "US", None, "EU"]})
    if dtype is not None:
        df = df.astype({"region": dtype})

    validation = Validate(data=df).col_vals_gt("x", 0, segments="region").interrogate()

    assert [v.segments for v in validation.validation_info] == [
        ("region", "EU"),
        ("region", "US"),
        ("region", None),
    ]
    assert not any(v.eval_error for v in validation.validation_info)
    assert validation.n_passed(i=1, scalar=True) == 1
    assert validation.n_passed(i=2, scalar=True) == 1
    assert validation.n_passed(i=3, scalar=True) == 1
    assert validation.n_failed(i=2, scalar=True) == 1


def _empty_segment_tbl(tbl_type):
    df = pl.DataFrame({"x": pl.Series([], dtype=pl.Int64), "s": pl.Series([], dtype=pl.String)})
    if tbl_type == "polars":
        return df
    if tbl_type == "polars-lazy":
        return df.lazy()
    if tbl_type == "pandas":
        return df.to_pandas()
    import ibis

    return ibis.memtable(df.to_arrow())


@pytest.mark.parametrize("tbl_type", ["polars", "polars-lazy", "pandas", "duckdb"])
def test_segments_str_on_empty_table_keeps_step(tbl_type):
    # A table with no rows has no segment values; the segmented step is kept (with no test units,
    # like any step on an empty table) rather than vanishing from the report
    validation = (
        Validate(data=_empty_segment_tbl(tbl_type), thresholds=(1, 2))
        .col_vals_gt("x", 0, segments="s")
        .col_vals_gt("x", 0)
        .interrogate()
    )

    assert len(validation.validation_info) == 2
    assert [v.i for v in validation.validation_info] == [1, 2]

    step = validation.validation_info[0]
    assert step.n == 0
    assert step.eval_error is True
    assert step.segments is None
    assert step.segments_spec == "s"
    assert "no_segments" in step.notes
    assert "No segments were found" in step.notes["no_segments"]["text"]

    # The step after it is unaffected
    assert validation.validation_info[1].n == 0
    assert "no_segments" not in (validation.validation_info[1].notes or {})

    validation.get_tabular_report()


def test_segments_on_table_emptied_by_pre_keeps_step():
    tbl = pl.DataFrame({"x": [1, 2, 3], "s": ["a", "b", "a"]})

    validation = (
        Validate(data=tbl)
        .col_vals_gt("x", 0, pre=lambda df: df.filter(pl.col("x") > 10), segments="s")
        .col_vals_gt("x", 0, segments="s")
        .interrogate()
    )

    assert len(validation.validation_info) == 3
    assert validation.validation_info[0].n == 0
    assert "no_segments" in validation.validation_info[0].notes
    assert [v.segments for v in validation.validation_info[1:]] == [("s", "a"), ("s", "b")]
    assert validation.n_passed(i=2, scalar=True) == 2
    assert validation.n_passed(i=3, scalar=True) == 1


@pytest.mark.parametrize("segments", [("s", []), [("s", [])]])
def test_segments_with_no_values_on_nonempty_table_is_eval_error(segments):
    # With an empty list of segment values there is nothing to check; the step must not fall back
    # to checking every row of the table
    tbl = pl.DataFrame({"x": [1, -2, 3], "s": ["a", "b", "a"]})

    validation = (
        Validate(data=tbl)
        .col_vals_gt("x", 0, segments=segments)
        .col_vals_gt("x", 0, segments="s")
        .interrogate()
    )

    assert len(validation.validation_info) == 3
    step = validation.validation_info[0]
    assert step.eval_error is True
    assert step.n is None
    assert step.n_failed is None
    assert step.segments is None
    assert "no_segments" in step.notes

    assert [v.segments for v in validation.validation_info[1:]] == [("s", "a"), ("s", "b")]
    assert validation.n_failed(i=3, scalar=True) == 1


def test_segments_with_no_segments_found_serializes_segments():
    validation = (
        Validate(data=_empty_segment_tbl("polars"))
        .col_vals_gt("x", 0, segments="s")
        .col_vals_gt("x", 0, segments=("s", []))
        .interrogate()
    )

    code = validation.to_code()
    assert 'segments="s"' in code
    assert 'segments=("s", [])' in code
    assert code.count(".col_vals_gt(") == 2


def test_segments_no_segments_note_is_localized():
    validation = (
        Validate(data=_empty_segment_tbl("polars"), locale="fr")
        .col_vals_gt("x", 0, segments="s")
        .interrogate()
    )

    note_text = validation.validation_info[0].notes["no_segments"]["text"]
    assert note_text.startswith("Aucun segment n'a été trouvé")


def _datetime_segment_tbl(backend: str, time_zone: str | None = None):
    import datetime

    df = pl.DataFrame(
        {
            "x": [1, 2, 3],
            "t": [
                datetime.datetime(2024, 1, 1),
                datetime.datetime(2024, 1, 2),
                datetime.datetime(2024, 1, 2),
            ],
        }
    )
    if time_zone is not None:
        df = df.with_columns(pl.col("t").dt.replace_time_zone(time_zone))
    if backend == "pandas":
        return df.to_pandas()
    if backend == "pyarrow":
        return df.to_arrow()
    return df


@pytest.mark.parametrize("backend", ["polars", "pandas", "pyarrow"])
@pytest.mark.parametrize("time_zone", [None, "UTC", "America/New_York"])
@pytest.mark.parametrize("kind", ["date", "datetime", "timestamp"])
def test_segments_date_or_datetime_value_on_datetime_column(backend, time_zone, kind):
    import datetime

    value = {
        "date": datetime.date(2024, 1, 2),
        "datetime": datetime.datetime(2024, 1, 2),
        "timestamp": pd.Timestamp("2024-01-02"),
    }[kind]
    validation = (
        Validate(data=_datetime_segment_tbl(backend, time_zone))
        .col_vals_gt("x", 0, segments=("t", value))
        .interrogate()
    )

    # A value without a time zone is taken to be in the column's time zone
    step = validation.validation_info[0]
    assert step.eval_error is None
    assert step.n == 2


@pytest.mark.parametrize("backend", ["polars", "pandas", "pyarrow"])
def test_segments_aware_value_on_naive_column_is_eval_error_with_note(backend):
    import datetime

    value = datetime.datetime(2024, 1, 2, tzinfo=datetime.timezone.utc)
    validation = (
        Validate(data=_datetime_segment_tbl(backend))
        .col_vals_gt("x", 0, segments=("t", value))
        .col_vals_gt("x", 0)
        .interrogate()
    )

    step = validation.validation_info[0]
    assert step.eval_error is True
    assert "has no time zone" in step.notes["eval_error"]["text"]
    assert validation.validation_info[1].all_passed is True


@pytest.mark.parametrize("backend", ["polars", "pandas", "pyarrow"])
def test_segments_utc_value_on_zoned_column(backend):
    import datetime

    value = datetime.datetime(2024, 1, 2, 5, tzinfo=datetime.timezone.utc)
    validation = (
        Validate(data=_datetime_segment_tbl(backend, "America/New_York"))
        .col_vals_gt("x", 0, segments=("t", value))
        .interrogate()
    )

    # 05:00 UTC is midnight in New York
    assert validation.validation_info[0].n == 2


def test_segments_date_value_on_pandas_datetime_column():
    import datetime

    tbl = pl.DataFrame({"x": [1, 2, 3], "d": [datetime.date(2024, 1, 1)] * 2 + [None]}).to_pandas()
    validation = (
        Validate(data=tbl)
        .col_vals_gt("x", 0, segments=("d", datetime.date(2024, 1, 1)))
        .interrogate()
    )

    assert validation.validation_info[0].n == 2


@pytest.mark.parametrize("backend", ["polars", "polars-lazy", "pyarrow", "duckdb"])
def test_segments_nan_is_a_segment_of_its_own(backend):
    df = pl.DataFrame({"x": [1, 2, 3, 4, 5], "f": [2.0, 1.0, float("nan"), None, 1.0]})
    if backend == "polars-lazy":
        tbl = df.lazy()
    elif backend == "pyarrow":
        tbl = df.to_arrow()
    elif backend == "duckdb":
        ibis = pytest.importorskip("ibis")
        tbl = ibis.duckdb.connect().create_table("t", df.to_arrow())
    else:
        tbl = df
    validation = Validate(data=tbl).col_vals_gt("x", 0, segments="f").interrogate()

    segments = [step.segments[1] for step in validation.validation_info]
    assert segments[:2] == [1.0, 2.0]
    assert segments[2] != segments[2]
    assert segments[3] is None
    assert [step.n for step in validation.validation_info] == [2, 1, 1, 1]
    assert all(step.eval_error is None for step in validation.validation_info)


@pytest.mark.parametrize("backend", ["polars", "pandas", "pyarrow"])
@pytest.mark.parametrize("segments", ["zz", ("zz", "a"), ["g", ("zz", "a")]])
def test_segments_missing_column_is_eval_error_with_note(backend, segments):
    df = pl.DataFrame({"x": [1, 2, 3], "g": ["a", "b", "a"]})
    tbl = {"polars": df, "pandas": df.to_pandas(), "pyarrow": df.to_arrow()}[backend]
    validation = (
        Validate(data=tbl).col_vals_gt("x", 0, segments=segments).col_vals_gt("x", 0).interrogate()
    )

    failed = [step for step in validation.validation_info if step.eval_error]
    assert len(failed) == 1
    assert failed[0].notes["eval_error"]["text"] == "The segments= column 'zz' isn't in the table."
    assert validation.validation_info[-1].all_passed is True


@pytest.mark.parametrize("backend", ["polars", "pyarrow"])
def test_segments_value_of_wrong_type_is_eval_error_with_note(backend):
    df = pl.DataFrame({"x": [1, 2, 3], "n": [1, 2, 1]})
    tbl = df if backend == "polars" else df.to_arrow()
    validation = Validate(data=tbl).col_vals_gt("x", 0, segments=("n", "a")).interrogate()

    step = validation.validation_info[0]
    assert step.eval_error is True
    assert step.notes["eval_error"]["text"].startswith("The segments= filter couldn't be applied")


@pytest.mark.parametrize("returned", [None, 5])
def test_segments_with_pre_not_giving_a_table_has_note(returned):
    df = pl.DataFrame({"x": [1, 2, 3], "g": ["a", "b", "a"]})
    validation = (
        Validate(data=df).col_vals_gt("x", 0, pre=lambda t: returned, segments="g").interrogate()
    )

    step = validation.validation_info[0]
    assert step.eval_error is True
    assert step.notes["eval_error"]["text"].startswith("The pre= function couldn't be applied")


@pytest.mark.parametrize("segments", [5, ("g",), (1, "a"), ["g", 5], {"g": "a"}])
def test_segments_invalid_value_is_rejected(segments):
    df = pl.DataFrame({"x": [1, 2, 3], "g": ["a", "b", "a"]})

    with pytest.raises(ValueError, match="`segments=` must be a column name"):
        Validate(data=df).col_vals_gt("x", 0, segments=segments)
    with pytest.raises(ValueError, match="`segments=` must be a column name"):
        Validate(data=df).rows_distinct(segments=segments)


def test_segments_step_report_shows_segment():
    df = pl.DataFrame({"x": [1, -2, 3, 4], "g": ["a", "b", "a", "c"]})
    validation = (
        Validate(data=df)
        .col_vals_gt("x", 0, segments="g")
        .col_vals_gt("x", 0, segments=("g", seg_group([["a", "b"]])))
        .rows_distinct(segments="g")
        .col_vals_gt("x", 0)
        .interrogate()
    )

    assert "</span></strong><code>g / a</code>" in validation.get_step_report(i=1).as_raw_html()
    assert "<code>g / ['a', 'b']</code>" in validation.get_step_report(i=4).as_raw_html()
    assert "<code>g / a</code>" in validation.get_step_report(i=5).as_raw_html()
    assert "SEGMENT" not in validation.get_step_report(i=8).as_raw_html()
    assert "SEGMENT" not in validation.get_step_report(i=1, header=None).as_raw_html()
