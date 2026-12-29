import datetime
import functools
import importlib.util
import os
import subprocess
import sys
import textwrap
from decimal import Decimal

import narwhals as nw
import polars as pl
import pytest

import pointblank as pb
from pointblank._step_keys import (
    MEASURE_KEY_VERSION,
    STEP_KEY_VERSION,
    _callable_text,
    _is_current_measure_key,
    _is_current_step_key,
    _key_text,
    _measure_key,
    _step_key,
)

TBL = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "g": ["x", "y", "x"]})


def _keys(validation):
    return [step.sha1 for step in validation.interrogate().validation_info]


def _key(**kwargs):
    # The key of a `col_vals_gt()` step on `a` (with any other arguments)
    args = {"columns": "a", "value": 0, **kwargs}
    return _keys(pb.Validate(data=TBL).col_vals_gt(**args))[0]


def keep_rows(df):
    # A `pre=` function
    return df


def test_keys_are_versioned_hashes():
    key = _key()
    digest, _, version = key.rpartition("-")
    assert len(digest) == 40 and int(digest, 16) >= 0
    assert version == str(STEP_KEY_VERSION)
    assert _is_current_step_key(key)
    assert not _is_current_step_key(f"{digest}-{STEP_KEY_VERSION + 1}")
    assert not _is_current_step_key(None)


def test_keys_dont_change():
    # These keys must stay the same: a change to how keys are computed (or to how `to_code()`
    # renders values) needs a new `STEP_KEY_VERSION`, so that saved results keep matching
    validation = (
        pb.Validate(data=TBL)
        .col_vals_gt(columns="a", value=0)
        .col_vals_between(columns="b", left=1, right=10, inclusive=(True, False))
        .col_vals_in_set(columns="g", set=["y", "x"])
        .col_vals_lt(columns="a", value=10, na_pass=True)
        .rows_distinct()
        .col_vals_gt(columns="a", value=pb.col("b"))
    )
    assert _keys(validation) == [
        "36bcfc01f83f389f9c398cf9d474e39137890e1e-1",
        "0a1f62c31c150797fab064c619d267ea2d88dbb3-1",
        "5d859d04c0fe4606ef39ba1d79b921c0bee7fbf6-1",
        "9d9e7e7c9056879c3d32301b2d68f138a1baad84-1",
        "e842037dfa3cf3488c2d9603082238928e6920dc-1",
        "840d31e80482838c99fa23cef535203c60ece76d-1",
    ]

    spec = pb.MissingSpec({Decimal("9"): "r", float("inf"): "s", datetime.date(1900, 1, 1): "t"})
    validation = pb.Validate(data=TBL).col_missing_coded(columns="a", missing=spec)
    assert _keys(validation) == ["db1250eeb65580a13c5ba7f66b8ef0e9f31f6c20-1"]


def test_what_changes_a_key():
    base = _key()

    # What the step checks
    assert _key(columns="b") != base
    assert _key(value=1) != base
    assert _key(na_pass=True) != base
    assert _key(pre=keep_rows) != base
    assert _keys(pb.Validate(data=TBL).col_vals_ge(columns="a", value=0))[0] != base

    # How its results are judged and reported
    assert _key(thresholds=(1, 2, 3)) == base
    assert _key(brief="Values of `a` are positive") == base
    assert _key(actions=pb.Actions(warning="Warning!")) == base
    assert _key(active=True) == base
    assert (
        _keys(
            pb.Validate(data=TBL, label="Another label", thresholds=0.5).col_vals_gt(
                columns="a", value=0
            )
        )[0]
        == base
    )

    # The step number doesn't matter
    validation = (
        pb.Validate(data=TBL).col_vals_not_null(columns="b").col_vals_gt(columns="a", value=0)
    )
    assert _keys(validation)[1] == base


def test_the_order_of_a_set_doesnt_matter():
    def key(values):
        return _keys(pb.Validate(data=TBL).col_vals_in_set(columns="g", set=values))[0]

    assert key(["x", "y"]) == key(["y", "x"]) == key({"y", "x"})
    assert key(["x"]) != key(["x", "y"])


def test_the_order_of_columns_keys_and_dictionaries_doesnt_matter():
    def distinct(columns):
        return _keys(pb.Validate(data=TBL).rows_distinct(columns_subset=columns))[0]

    assert distinct(["a", "b"]) == distinct(["b", "a"])
    assert distinct(["a"]) != distinct(["a", "b"])

    ref = TBL.clone()

    def match(**kwargs):
        return _keys(pb.Validate(data=TBL).tbl_match(tbl_compare=ref, **kwargs))[0]

    assert match(keys=["a", "g"]) == match(keys=["g", "a"])
    assert match(tolerance={"a": 0.1, "b": 0.2}) == match(tolerance={"b": 0.2, "a": 0.1})
    assert match(tolerance={"a": 0.1, "b": 0.2}) != match(tolerance={"a": 0.2, "b": 0.1})

    # The order of `order_by=` does matter
    def increasing(order_by):
        return _keys(pb.Validate(data=TBL).col_vals_increasing(columns="a", order_by=order_by))[0]

    assert increasing(["b", "g"]) != increasing(["g", "b"])


def test_expanded_steps_have_their_own_keys():
    # A column selector and `segments=` make a step for each column and segment
    selected = _keys(pb.Validate(data=TBL).col_vals_gt(columns=pb.matches("^[ab]$"), value=0))
    assert selected == [_key(), _key(columns="b")]

    segmented = _keys(pb.Validate(data=TBL).col_vals_gt(columns="a", value=0, segments="g"))
    assert len(set(segmented)) == 2
    assert segmented == _keys(
        pb.Validate(data=TBL).col_vals_gt(columns="a", value=0, segments=[("g", "x"), ("g", "y")])
    )

    # Interrogating again gives the same keys
    validation = pb.Validate(data=TBL).col_vals_gt(columns="a", value=0, segments="g")
    assert _keys(validation) == _keys(validation) == segmented


def test_steps_with_functions():
    # The source of a lambda or function is the same however it's laid out or commented
    one_line = _key(pre=lambda df: df.filter(pl.col("a") > 1))
    laid_out = _key(
        pre=lambda df: (
            # Keep the rows above 1
            df.filter(pl.col("a") > 1)
        )
    )
    assert one_line == laid_out
    assert one_line != _key(pre=lambda df: df.filter(pl.col("a") > 2))

    assert _callable_text(keep_rows) == "def keep_rows(df):\n    return df"
    assert _callable_text(pb.row_preserving(keep_rows)) == (
        "row_preserving(def keep_rows(df):\n    return df)"
    )
    assert _key(pre=pb.row_preserving(keep_rows)) != _key(pre=keep_rows)

    # A partial, a built-in function, and a callable object
    partial = functools.partial(pl.DataFrame.head, n=2)
    assert _callable_text(partial).startswith("partial(") and _callable_text(partial).endswith(
        ", n=2)"
    )
    assert _callable_text(len) == "builtins.len"
    assert _callable_text(pb.Thresholds) == "pointblank.thresholds.Thresholds"

    class Keep:
        def __call__(self, df):
            return df

    assert _callable_text(Keep()) == f"{__name__}.{Keep.__qualname__}"


@pytest.mark.skipif(sys.version_info < (3, 11), reason="Needs the positions of instructions")
def test_lambdas_on_the_same_line():
    first, second = lambda df: df.head(1), lambda df: df.tail(1)  # noqa: E731
    assert _callable_text(first) == "lambda df: df.head(1)"
    assert _callable_text(second) == "lambda df: df.tail(1)"

    def outer(df):
        return df

    nested = lambda df: (lambda x: x)(df)  # noqa: E731
    assert _callable_text(nested) == "lambda df: (lambda x: x)(df)"
    assert _callable_text(outer) == "def outer(df):\n    return df"


def test_functions_without_source():
    # Without the source, the bytecode is used: the same in every session, but not between
    # different functions
    namespace = {}
    exec("f = lambda df: df.head(1)\ng = lambda df: df.tail(1)", namespace)
    assert _callable_text(namespace["f"]).startswith("bytecode:")
    assert _callable_text(namespace["f"]) != _callable_text(namespace["g"])

    namespace_again = {}
    exec("f = lambda df: df.head(1)", namespace_again)
    assert _callable_text(namespace["f"]) == _callable_text(namespace_again["f"])


def test_steps_with_expressions():
    def key(expr):
        return _keys(pb.Validate(data=TBL).col_vals_expr(expr=expr))[0]

    assert key(pl.col("a") > 0) == key(pl.col("a") > 0)
    assert key(pl.col("a") > 0) != key(pl.col("a") > 1)
    assert _key_text(pl.col("a") > 0) == f"expr:{pl.col('a') > 0}"

    # Where its printed form leaves something out, a Polars expression is taken in full
    long = list(range(1000))
    changed = [*long[:500], -1, *long[501:]]
    assert str(pl.col("a") == pl.lit(long)) == str(pl.col("a") == pl.lit(changed))
    assert key(pl.col("a") == pl.lit(long)) != key(pl.col("a") == pl.lit(changed))
    in_long = pl.col("a").is_in(pl.Series(long).implode())
    assert key(in_long) != key(pl.col("a").is_in(pl.Series(changed).implode()))

    def double(s):
        return s * 2

    def triple(s):
        return s * 3

    # Polars serializes a Python function with `cloudpickle`; without it, the step has no key
    doubled = key(pl.col("a").map_batches(double) > 0)
    if importlib.util.find_spec("cloudpickle") is None:
        assert doubled is None
    else:
        assert doubled is not None
        assert doubled == key(pl.col("a").map_batches(double) > 0)
        assert doubled != key(pl.col("a").map_batches(triple) > 0)

    # A Narwhals expression is taken by its printed form, and has no key where that leaves
    # something out (rather than a key shared with other steps): a function's text has its memory
    # address, and before version 2.10 an expression's text has only its metadata
    if str(nw.col("a")).startswith("Narwhals Expr"):
        assert key(nw.col("a") > 0) is None
    else:
        assert key(nw.col("a") > 0) == key(nw.col("a") > 0)
        assert key(nw.col("a") > 0) != key(nw.col("a") > 1)
    assert key(nw.col("a").map_batches(double) > 0) is None

    # A table (or another object whose text would depend on the data) is taken by its type
    assert _key_text(TBL) == "<polars.dataframe.frame.DataFrame>"


def test_keys_from_yaml_and_code(tmp_path):
    validation = (
        pb.Validate(data=TBL, tbl_name="tbl", thresholds=(1, 2))
        .col_vals_gt(columns="a", value=0)
        .col_vals_between(columns="b", left=1, right=10, inclusive=(True, False))
        .col_vals_in_set(columns="g", set=["x", "y"])
        .rows_distinct(columns_subset=["a", "b"])
        .col_vals_lt(columns=pb.starts_with("a"), value=pb.col("b"), segments="g")
    )
    keys = _keys(validation)

    # The plan written as code or as YAML has the same keys
    code = validation.to_code().replace("your_data", "TBL")
    namespace = {"TBL": TBL}
    exec(code, namespace)
    assert _keys(namespace["validation"]) == keys

    from_yaml = pb.yaml_interrogate(validation.to_yaml(), set_tbl=TBL)
    assert [step.sha1 for step in from_yaml.validation_info] == keys

    # A `pre=` function written in YAML has the same key as one written in Python
    with_pre = _key(pre=lambda df: df.filter(pl.col("a") > 1))
    yaml_text = textwrap.dedent(
        """
        tbl: tbl
        steps:
          - col_vals_gt:
              columns: a
              value: 0
              pre: |
                lambda df: df.filter(
                    pl.col("a") > 1
                )
        """
    )
    from_yaml = pb.yaml_interrogate(yaml_text, set_tbl=TBL, allow_python=True)
    assert from_yaml.validation_info[0].sha1 == with_pre


def test_keys_are_the_same_in_every_session(tmp_path):
    script = tmp_path / "plan.py"
    script.write_text(
        textwrap.dedent(
            """
            import polars as pl
            import pointblank as pb

            validation = (
                pb.Validate(data=pl.DataFrame({"a": [1, 2, 3], "g": ["x", "y", "x"]}))
                .col_vals_in_set(columns="g", set={"x", "y", "z", "w"})
                .col_vals_gt(columns="a", value=0, pre=lambda df: df.filter(pl.col("a") > 1))
                .col_vals_expr(expr=pl.col("a") > 0)
                .interrogate()
            )
            print(" ".join(step.sha1 for step in validation.validation_info))
            """
        )
    )

    def run(seed):
        # A different hash seed changes the order of the values of a set
        env = {**os.environ, "PYTHONHASHSEED": str(seed)}
        result = subprocess.run(
            [sys.executable, str(script)], capture_output=True, text=True, env=env, check=True
        )
        return result.stdout.split()

    keys = run(1)
    assert len(keys) == 3
    assert run(2) == run(3) == keys

    # The same plan here has the same keys
    here = (
        pb.Validate(data=pl.DataFrame({"a": [1, 2, 3], "g": ["x", "y", "x"]}))
        .col_vals_in_set(columns="g", set={"x", "y", "z", "w"})
        .col_vals_gt(columns="a", value=0, pre=lambda df: df.filter(pl.col("a") > 1))
        .col_vals_expr(expr=pl.col("a") > 0)
    )
    assert _keys(here) == keys


def test_keys_are_saved_and_updated(tmp_path):
    validation = pb.Validate(data=TBL).col_vals_gt(columns="a", value=0).interrogate()
    pb.write_file(validation, filename="run", path=tmp_path, quiet=True)
    assert pb.read_file(tmp_path / "run.pkl").validation_info[0].sha1 == _key()

    # A run without keys (saved by an earlier version) or with keys of another version gets keys
    # when it's added to a `MultiValidate` object
    old = pb.read_file(tmp_path / "run.pkl")
    old.validation_info[0].sha1 = None
    older = pb.read_file(tmp_path / "run.pkl")
    older.validation_info[0].sha1 = "0" * 40 + "-0"
    multi = pb.MultiValidate(old, older)
    assert [run.validation_info[0].sha1 for run in multi] == [_key(), _key()]


def test_uninterrogated_steps_have_no_key():
    validation = pb.Validate(data=TBL).col_vals_gt(columns="a", value=0)
    assert validation.validation_info[0].sha1 is None
    assert _step_key(validation.validation_info[0]) == _key()


def test_get_dataframe_has_step_keys():
    first = pb.Validate(data=TBL).col_vals_gt(columns="a", value=0).interrogate()
    second = (
        pb.Validate(data=TBL)
        .col_vals_not_null(columns="a")
        .col_vals_gt(columns="a", value=0)
        .interrogate()
    )
    multi = pb.MultiValidate(first, second, order="given")
    expected = [_key(), second.validation_info[0].sha1, _key()]

    df = multi.get_dataframe()
    assert df.columns[:6] == ["run", "tbl_name", "label", "time_end", "step_key", "active"]
    assert df["step_key"].to_list() == expected

    pandas_df = multi.get_dataframe(tbl_type="pandas")
    assert list(pandas_df.columns[:5]) == ["run", "tbl_name", "label", "time_end", "step_key"]
    assert pandas_df["step_key"].tolist() == expected

    duckdb_df = multi.get_dataframe(tbl_type="duckdb").to_polars()
    assert duckdb_df["step_key"].to_list() == expected

    # A run without steps has none to key
    empty = pb.Validate(data=TBL).interrogate()
    duckdb_empty = pb.MultiValidate(empty).get_dataframe(tbl_type="duckdb").to_polars()
    assert duckdb_empty.height == 0 and "step_key" in duckdb_empty.columns


NULLS_TBL = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, None]})


def _measures(validation):
    steps = validation.interrogate().validation_info
    return [step.measure for step in steps], [step.measure_key for step in steps]


def test_steps_record_their_measures():
    measures, keys = _measures(
        pb.Validate(data=NULLS_TBL)
        .row_count_match(count=3)
        .col_count_match(count=2)
        .col_pct_null(columns="b", p=0.3)
        .col_sum_gt(columns="a", value=0)
        .col_avg_eq(columns="a", value=2)
        .col_sd_lt(columns="a", value=5)
        .row_count_match(count=3, pre=lambda df: df.head(2))
        .col_vals_gt(columns="a", value=0)
    )
    assert measures == [3, 2, pytest.approx(1 / 3), 6.0, 2.0, 1.0, 2, None]
    assert isinstance(measures[0], int) and isinstance(measures[1], int)

    # Only the steps that measure something have a measure key
    assert all(_is_current_measure_key(key) for key in keys[:7]) and keys[7] is None
    assert len(set(keys[:7])) == 7


def test_measures_that_cant_be_found():
    # A step that couldn't be evaluated keeps its measure key, but has no measure
    validation = pb.Validate(data=NULLS_TBL).col_sum_gt(columns="z", value=0).interrogate()
    step = validation.validation_info[0]
    assert step.eval_error and step.measure is None and step.measure_key is not None

    # The mean and SD of a column of nulls aren't numbers, and an empty table has no fraction of
    # nulls
    nulls = pl.DataFrame({"n": pl.Series([None, None], dtype=pl.Float64)})
    measures, _ = _measures(
        pb.Validate(data=nulls)
        .col_avg_eq(columns="n", value=0)
        .col_sd_eq(columns="n", value=0)
        .col_sum_eq(columns="n", value=0)
    )
    assert measures == [None, None, 0.0]

    empty = pl.DataFrame({"n": pl.Series([], dtype=pl.Float64)})
    measures, _ = _measures(pb.Validate(data=empty).col_pct_null(columns="n", p=0))
    assert measures == [None]


def test_measure_keys_dont_change():
    # As with step keys, a change to how measure keys are computed needs a new
    # `MEASURE_KEY_VERSION`
    _, keys = _measures(
        pb.Validate(data=NULLS_TBL)
        .row_count_match(count=3)
        .col_count_match(count=3)
        .col_pct_null(columns="b", p=0.3)
        .col_sum_gt(columns="a", value=0)
    )
    assert keys == [
        "83a202a16f8a34c97105b4e5d4f6e02596e80155-1",
        "110da8de0d51a0403b4345706e5f0932267fff8d-1",
        "2462830f135280b47541d20be6e7ae9f70768243-1",
        "11170665c08f5c8a0397a29674e5fc511c048322-1",
    ]
    assert all(key.endswith(f"-{MEASURE_KEY_VERSION}") for key in keys)
    assert not _is_current_measure_key(f"{'0' * 40}-{MEASURE_KEY_VERSION + 1}")
    assert not _is_current_measure_key(None)


def test_what_changes_a_measure_key():
    def key(method, **kwargs):
        validation = getattr(pb.Validate(data=NULLS_TBL), method)(**kwargs)
        return _measures(validation)[1][0]

    # The check around the measure doesn't matter
    base = key("col_sum_eq", columns="a", value=6)
    assert key("col_sum_ge", columns="a", value=5, tol=0.1) == base
    assert key("col_sum_lt", columns="a", value=100, thresholds=(1, 2)) == base
    assert key("row_count_match", count=3) == key("row_count_match", count=4, tol=0.1)
    assert key("col_pct_null", columns="b", p=0.3) == key("col_pct_null", columns="b", p=0, tol=1)

    # The measure, the column, and `pre=` do
    assert key("col_avg_eq", columns="a", value=6) != base
    assert key("col_sum_eq", columns="b", value=6) != base
    assert key("row_count_match", count=3) != key(
        "row_count_match", count=3, pre=lambda df: df.head(2)
    )

    # Expanded steps each have the key of their column
    _, keys = _measures(pb.Validate(data=NULLS_TBL).col_pct_null(columns=pb.everything(), p=0))
    assert keys == [
        key("col_pct_null", columns="a", p=0),
        key("col_pct_null", columns="b", p=0),
    ]

    # Steps that measure nothing have no key
    uninterrogated = pb.Validate(data=NULLS_TBL).col_vals_gt(columns="a", value=0)
    assert _measure_key(uninterrogated.validation_info[0]) is None


def test_measures_are_filled_in_for_older_runs(tmp_path):
    validation = pb.Validate(data=NULLS_TBL).row_count_match(count=3).interrogate()
    pb.write_file(validation, filename="run", path=tmp_path, quiet=True)
    key = validation.validation_info[0].measure_key

    # A run saved by an earlier version had no measures or measure keys
    old = pb.read_file(tmp_path / "run.pkl")
    old.validation_info[0].measure = None
    old.validation_info[0].measure_key = None
    older = pb.read_file(tmp_path / "run.pkl")
    older.validation_info[0].measure_key = "0" * 40 + "-0"
    multi = pb.MultiValidate(old, older)
    assert [
        (run.validation_info[0].measure, run.validation_info[0].measure_key) for run in multi
    ] == [
        (3, key),
        (3, key),
    ]
