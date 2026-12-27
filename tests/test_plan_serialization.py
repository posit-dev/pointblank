import json
import warnings

import pytest

import pointblank as pb
from pointblank import Validate, load_dataset, yaml_interrogate


def _step_signatures(validation):
    """A comparable summary of a plan's steps (independent of interrogation results)."""

    def _norm(value):
        if isinstance(value, pb.Schema):
            return ("Schema", tuple(value.columns))
        return value

    return [
        (
            s.assertion_type,
            _norm(s.column),
            _norm(s.values),
            None if s.inclusive is None else tuple(s.inclusive),
            s.na_pass,
        )
        for s in validation.validation_info
    ]


def _exec_code(code, data):
    """Execute generated `to_code()` output (with `your_data` bound to `data`)."""
    namespace = {}
    exec(code.replace("your_data", "data"), {"pb": pb, "data": data}, namespace)
    return namespace["validation"]


@pytest.fixture
def small_table():
    return load_dataset(dataset="small_table")


# ─── to_code() ───────────────────────────────────────────────────────────────────


def test_to_code_returns_parseable_python(small_table):
    import ast

    validation = Validate(data=small_table).col_vals_gt(columns="d", value=100)
    code = validation.to_code()

    assert "import pointblank as pb" in code
    assert "pb.Validate(" in code
    assert "data=your_data" in code
    assert '.col_vals_gt(columns="d", value=100)' in code
    # The generated code should parse without error
    ast.parse(code)


def test_to_code_roundtrips_diverse_methods(small_table):
    validation = (
        Validate(data=small_table, tbl_name="small_table", label="My Plan")
        .col_vals_gt(columns="d", value=100)
        .col_vals_lt(columns="c", value=10)
        .col_vals_between(columns="c", left=1, right=10, inclusive=(False, True))
        .col_vals_in_set(columns="f", set=["low", "mid", "high"])
        .col_vals_regex(columns="b", pattern="[0-9]-[a-z]{3}")
        .col_vals_null(columns="c")
        .col_vals_not_null(columns="a")
        .col_exists(columns="a")
        .rows_distinct()
        .rows_complete()
        .row_count_match(count=13)
        .col_count_match(count=8)
    )

    rebuilt = _exec_code(validation.to_code(), small_table)
    assert _step_signatures(validation) == _step_signatures(rebuilt)


def test_to_code_roundtrips_schema_match(small_table):
    schema = pb.Schema(columns=[("a", "Int64"), ("b", "String")])
    validation = Validate(data=small_table).col_schema_match(schema=schema, complete=False)

    rebuilt = _exec_code(validation.to_code(), small_table)
    original_schema = validation.validation_info[0].values["schema"]
    rebuilt_schema = rebuilt.validation_info[0].values["schema"]
    assert original_schema.columns == rebuilt_schema.columns
    assert rebuilt.validation_info[0].values["complete"] is False


def test_to_code_coalesces_adjacent_column_steps(small_table):
    validation = (
        Validate(data=small_table).col_vals_not_null(columns="a").col_vals_not_null(columns="b")
    )
    code = validation.to_code()
    assert '.col_vals_not_null(columns=["a", "b"])' in code


def test_to_code_renders_top_level_arguments(small_table):
    validation = Validate(
        data=small_table,
        tbl_name="my_table",
        label="A Label",
        thresholds=pb.Thresholds(warning=0.1, error=0.25, critical=0.35),
        owner="data-team",
        version="1.2.0",
    ).col_vals_gt(columns="d", value=0)

    code = validation.to_code()
    assert 'tbl_name="my_table"' in code
    assert 'label="A Label"' in code
    assert "thresholds=pb.Thresholds(warning=0.1, error=0.25, critical=0.35)" in code
    assert 'owner="data-team"' in code
    assert 'version="1.2.0"' in code


def test_to_code_omits_default_language(small_table):
    validation = Validate(data=small_table).col_vals_gt(columns="d", value=0)
    code = validation.to_code()
    assert "lang=" not in code
    assert "locale=" not in code


def test_to_code_step_level_thresholds_not_duplicated_when_matching_global(small_table):
    thresholds = pb.Thresholds(warning=0.1)
    validation = Validate(data=small_table, thresholds=thresholds).col_vals_gt(columns="d", value=0)
    code = validation.to_code()
    # Threshold appears once (top-level), not repeated on the step.
    assert code.count("pb.Thresholds(") == 1


def test_to_code_step_level_thresholds_rendered_when_differing(small_table):
    validation = Validate(data=small_table).col_vals_gt(
        columns="d", value=0, thresholds=pb.Thresholds(warning=0.5)
    )
    code = validation.to_code()
    assert "thresholds=pb.Thresholds(warning=0.5)" in code


@pytest.mark.parametrize("interrogated", [False, True])
def test_steps_without_the_global_thresholds_and_brief_roundtrip(small_table, interrogated):
    validation = (
        Validate(data=small_table, thresholds=(1, 0.5), brief="Step {step}")
        .col_vals_gt(columns="d", value=9000)
        .col_vals_gt(columns="d", value=9000, thresholds=pb.Thresholds(), brief=False)
        .col_vals_gt(columns="d", value=9000, thresholds=2, brief="Another")
    )
    if interrogated:
        validation.interrogate()

    code = validation.to_code()
    assert "value=9000, thresholds=pb.Thresholds(), brief=False)" in code

    yaml_config = validation.to_yaml()
    python_code = pb.yaml_to_python(yaml_config)
    assert "thresholds=pb.Thresholds()" in python_code and "brief=False" in python_code

    rebuilt = [
        _exec_code(code, small_table),
        yaml_interrogate(yaml_config, set_tbl=small_table),
        Validate(data=small_table, thresholds=(1, 0.5), brief="Step {step}").add_steps(validation),
        # Without the global values, there's nothing for the step to leave out
        Validate(data=small_table).add_steps(validation),
    ]

    def outcome(validation):
        steps = validation.interrogate().validation_info
        return [(s.warning, s.error, s.critical, s.brief) for s in steps]

    expected = [
        (True, True, None, "Step 1"),
        (None, None, None, None),
        (True, None, None, "Another"),
    ]
    assert outcome(validation) == expected
    assert [outcome(v) for v in rebuilt[:3]] == [expected] * 3
    assert outcome(rebuilt[3])[1:] == expected[1:]


def test_final_actions_are_reported_as_lost(small_table):
    final_actions = pb.FinalActions(lambda: None)
    validation = Validate(data=small_table, final_actions=final_actions).col_exists(columns="a")

    with pytest.warns(UserWarning, match="`final_actions=` cannot be serialized to code"):
        validation.to_code()
    with pytest.warns(UserWarning, match="`final_actions=` cannot be serialized to YAML"):
        validation.to_yaml()


def test_to_code_na_pass_rendered_only_when_true(small_table):
    validation = (
        Validate(data=small_table)
        .col_vals_gt(columns="d", value=0, na_pass=True)
        .col_vals_lt(columns="c", value=100)
    )
    code = validation.to_code()
    assert code.count("na_pass=True") == 1


def test_to_code_warns_on_unserializable_pre(small_table):
    validation = Validate(data=small_table).col_vals_gt(columns="d", value=0, pre=lambda df: df)
    with pytest.warns(UserWarning, match="could not be fully serialized"):
        code = validation.to_code()
    # Placeholder keeps the code valid.
    import ast

    ast.parse(code)


def test_to_code_warns_on_specially(small_table):
    validation = Validate(data=small_table).specially(expr=lambda df: df.shape[0] > 0)
    with pytest.warns(UserWarning, match="could not be fully serialized"):
        code = validation.to_code()
    import ast

    ast.parse(code)


# ─── to_yaml() ───────────────────────────────────────────────────────────────────


def test_to_code_col_vals_in_table_uses_ref_table_placeholder():
    # The reference table can't be serialized, so it becomes a placeholder (with a warning); the
    # step itself, with its columns and options, is kept
    import polars as pl

    tbl = pl.DataFrame({"a": [1, 2, 3], "b": ["p", "q", "r"]})
    ref = pl.DataFrame({"x": [1, 2], "y": ["p", "q"]})
    validation = (
        Validate(data=tbl)
        .col_vals_in_table(columns="a", ref_table=ref, ref_column="x", na_pass=True)
        .col_vals_in_table(columns=["a", "b"], ref_table=ref, ref_column=["x", "y"])
    )

    with pytest.warns(UserWarning, match="reference table that cannot be serialized"):
        code = validation.to_code()

    assert (
        '.col_vals_in_table(columns="a", ref_table=your_reference_table, ref_column="x", '
        "na_pass=True)" in code
    )

    # With the placeholder bound to a table, the generated code gives the same plan
    namespace = {}
    exec(
        code.replace("your_data", "data"),
        {"pb": pb, "data": tbl, "your_reference_table": ref},
        namespace,
    )
    rebuilt = namespace["validation"].interrogate()
    original = validation.interrogate()
    assert rebuilt.n_failed(scalar=False) == original.n_failed(scalar=False) == {1: 1, 2: 1}

    with pytest.warns(UserWarning, match="reference table that cannot be serialized"):
        yaml_text = validation.to_yaml()
    assert "ref_table: your_reference_table" in yaml_text


def test_col_vals_in_table_ref_path_roundtrips(tmp_path):
    # A path (or connection string) is kept as-is, so the plan round-trips without a placeholder
    import polars as pl

    ref_path = tmp_path / "ref.csv"
    pl.DataFrame({"x": [1, 2]}).write_csv(ref_path)
    tbl = pl.DataFrame({"a": [1, 2, 3]})
    validation = Validate(data=tbl).col_vals_in_table(
        columns="a", ref_table=str(ref_path), ref_column="x"
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        code = validation.to_code()
        yaml_text = validation.to_yaml()

    assert f"ref_table={str(ref_path)!r}" in code or f'ref_table="{ref_path}"' in code
    assert _exec_code(code, tbl).interrogate().n_failed(i=1, scalar=True) == 1

    # With `set_tbl=`, the placeholder `tbl: your_data` is never loaded
    assert "tbl: your_data" in yaml_text
    rebuilt = yaml_interrogate(yaml_text, set_tbl=tbl)
    assert rebuilt.n_failed(i=1, scalar=True) == 1


def _ref_plan(reference):
    # `pb.ref()` steps need the reference data to be set on the rebuilt plan as well
    import polars as pl

    tbl = pl.DataFrame({"a": [1, 2, 3]})
    validation = (
        Validate(data=tbl, reference=reference)
        .col_avg_le(columns="a", value=pb.ref("a"))
        .col_sum_eq(columns="a", value=pb.ref("a"))
    )
    return tbl, validation


@pytest.mark.parametrize("as_path", [False, True])
def test_reference_path_roundtrips(tmp_path, as_path):
    import polars as pl

    ref_path = tmp_path / "ref.csv"
    pl.DataFrame({"a": [1, 2, 4]}).write_csv(ref_path)
    tbl, validation = _ref_plan(ref_path if as_path else str(ref_path))
    expected = validation.interrogate().n_failed(scalar=False)
    assert expected == {1: 0, 2: 1}

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        code = validation.to_code()
        yaml_text = validation.to_yaml()

    assert f"reference={json.dumps(str(ref_path))}," in code
    assert _exec_code(code, tbl).interrogate().n_failed(scalar=False) == expected

    assert f"reference: {ref_path}" in yaml_text
    rebuilt = yaml_interrogate(yaml_text, set_tbl=tbl)
    assert rebuilt.n_failed(scalar=False) == expected


def test_reference_in_memory_uses_placeholder():
    import polars as pl

    ref = pl.DataFrame({"a": [1, 2, 4]})
    tbl, validation = _ref_plan(ref)
    expected = validation.interrogate().n_failed(scalar=False)

    with pytest.warns(UserWarning, match="`reference=` table is an in-memory table"):
        code = validation.to_code()
    assert "reference=your_reference_data," in code

    # With the placeholder bound to the reference table, the generated code gives the same plan
    namespace = {}
    exec(
        code.replace("your_data", "data"),
        {"pb": pb, "data": tbl, "your_reference_data": ref},
        namespace,
    )
    assert namespace["validation"].interrogate().n_failed(scalar=False) == expected

    with pytest.warns(UserWarning, match="`reference=` table is an in-memory table"):
        yaml_text = validation.to_yaml()
    assert "reference: your_reference_data" in yaml_text


_PASSWORD_URL = "postgresql://user:secret@localhost:5432/db::ref"


def test_reference_with_a_password_uses_placeholder(tmp_path):
    import polars as pl

    ref_path = tmp_path / "ref.csv"
    pl.DataFrame({"a": [1, 2, 4]}).write_csv(ref_path)
    _, validation = _ref_plan(str(ref_path))
    # (the reference is read when the plan is made, so its source is set afterward)
    validation._reference_source = _PASSWORD_URL

    with pytest.warns(UserWarning, match="`reference=` connection string has a password"):
        code = validation.to_code()
    assert "reference=your_reference_data," in code and "secret" not in code
    with pytest.warns(UserWarning, match="`reference=` connection string has a password"):
        yaml_text = validation.to_yaml()
    assert "reference: your_reference_data" in yaml_text and "secret" not in yaml_text

    # (one without a password is written as-is)
    validation._reference_source = "postgresql://localhost:5432/db::ref"
    assert 'reference="postgresql://localhost:5432/db::ref",' in validation.to_code()


@pytest.mark.parametrize(
    "add_step, placeholder",
    [
        (lambda v: v.tbl_match(tbl_compare=_PASSWORD_URL), "your_comparison_table"),
        (
            lambda v: v.col_vals_in_table(columns="a", ref_table=_PASSWORD_URL, ref_column="a"),
            "your_reference_table",
        ),
        (
            lambda v: v.col_vals_within_runs(
                columns="a", runs=[_PASSWORD_URL, "runs.csv"], keys="a"
            ),
            "your_reference_run_1",
        ),
    ],
)
def test_step_table_with_a_password_uses_placeholder(add_step, placeholder):
    import polars as pl

    validation = add_step(Validate(data=pl.DataFrame({"a": [1, 2]})))
    with pytest.warns(UserWarning, match="could not be fully serialized"):
        code = validation.to_code()
    assert placeholder in code and "secret" not in code
    with pytest.warns(UserWarning, match="could not be fully serialized"):
        yaml_text = validation.to_yaml()
    assert placeholder in yaml_text and "secret" not in yaml_text


def test_no_reference_is_not_serialized(small_table):
    validation = Validate(data=small_table).col_vals_gt(columns="d", value=0)
    assert "reference" not in validation.to_code()
    assert "reference" not in validation.to_yaml()


def test_to_yaml_roundtrips_via_yaml_interrogate(small_table):
    validation = (
        Validate(data=small_table, tbl_name="small_table", label="My Plan")
        .col_vals_gt(columns="d", value=100)
        .col_vals_between(columns="c", left=1, right=10, inclusive=(False, True))
        .col_vals_in_set(columns="f", set=["low", "mid", "high"])
        .col_vals_not_null(columns="a")
        .rows_distinct()
        .row_count_match(count=13)
    )

    yaml_str = validation.to_yaml()
    rebuilt = yaml_interrogate(yaml_str)
    assert _step_signatures(validation) == _step_signatures(rebuilt)


def test_to_yaml_sets_tbl_from_tbl_name(small_table):
    validation = Validate(data=small_table, tbl_name="small_table").col_vals_gt(
        columns="d", value=0
    )
    yaml_str = validation.to_yaml()
    assert "tbl: small_table" in yaml_str


def test_to_yaml_uses_placeholder_when_no_tbl_name(small_table):
    validation = Validate(data=small_table).col_vals_gt(columns="d", value=0)
    yaml_str = validation.to_yaml()
    assert "tbl: your_data" in yaml_str


def test_to_yaml_writes_to_path(small_table, tmp_path):
    validation = Validate(data=small_table, tbl_name="small_table").col_vals_gt(
        columns="d", value=0
    )
    out = tmp_path / "plan.yaml"
    returned = validation.to_yaml(path=out)
    assert out.exists()
    assert out.read_text(encoding="utf-8") == returned


def test_to_yaml_roundtrips_schema_match(small_table):
    schema = pb.Schema(columns=[("a", "Int64"), ("b", "String")])
    validation = Validate(data=small_table, tbl_name="small_table").col_schema_match(schema=schema)
    yaml_str = validation.to_yaml()
    rebuilt = yaml_interrogate(yaml_str)
    assert rebuilt.validation_info[0].values["schema"].columns == schema.columns


def test_to_yaml_warns_on_unserializable(small_table):
    validation = Validate(data=small_table).col_vals_gt(columns="d", value=0, pre=lambda df: df)
    with pytest.warns(UserWarning, match="could not be fully serialized"):
        validation.to_yaml()


def _where_validation(small_table):
    return (
        Validate(data=small_table, tbl_name="small_table")
        .col_vals_gt(columns="d", value=1000, pre=pb.where("f = 'high'"))
        .col_vals_sql("c > 2", pre=pb.where("a > 2"))
    )


def test_to_code_roundtrips_where_filter(small_table, recwarn):
    validation = _where_validation(small_table)

    code = validation.to_code()

    assert not [w for w in recwarn if "serialized" in str(w.message)]
    assert """pre=pb.where("f = 'high'")""" in code
    rebuilt = _exec_code(code, small_table)
    assert [step.pre for step in rebuilt.validation_info] == [
        pb.where("f = 'high'"),
        pb.where("a > 2"),
    ]


def test_to_yaml_roundtrips_where_filter(small_table, recwarn):
    validation = _where_validation(small_table)

    yaml_str = validation.to_yaml()

    assert not [w for w in recwarn if "serialized" in str(w.message)]
    rebuilt = yaml_interrogate(yaml_str)
    assert _step_signatures(validation) == _step_signatures(rebuilt)
    assert [step.pre for step in rebuilt.validation_info] == [
        pb.where("f = 'high'"),
        pb.where("a > 2"),
    ]
    assert rebuilt.to_yaml() == yaml_str


def test_to_code_roundtrips_column_to_column_comparison(small_table):
    validation = Validate(data=small_table).col_vals_gt(columns="a", value=pb.col("d"))
    code = validation.to_code()
    assert 'value=pb.col("d")' in code
    rebuilt = _exec_code(code, small_table)
    from pointblank.column import Column

    assert isinstance(rebuilt.validation_info[0].values, Column)


def test_to_yaml_roundtrips_column_to_column_comparison(small_table):
    # A column comparison value must round-trip, not degrade to a bare string literal
    validation = Validate(data=small_table, tbl_name="small_table").col_vals_gt(
        columns="a", value=pb.col("d")
    )
    yaml_str = validation.to_yaml()
    assert "python: pb.col('d')" in yaml_str
    rebuilt = yaml_interrogate(yaml_str)
    from pointblank.column import Column

    assert isinstance(rebuilt.validation_info[0].values, Column)


def test_aggregate_method_columns_render_cleanly(small_table):
    # Aggregate methods store `column` as a list; it should serialize as a clean column name
    validation = Validate(data=small_table, tbl_name="small_table").col_sum_eq(
        columns="d", value=100
    )
    code = validation.to_code()
    assert '.col_sum_eq(columns="d", value=100)' in code

    rebuilt = _exec_code(code, small_table)
    assert rebuilt.validation_info[0].assertion_type == "col_sum_eq"

    yaml_rebuilt = yaml_interrogate(validation.to_yaml())
    assert yaml_rebuilt.validation_info[0].assertion_type == "col_sum_eq"


def test_data_freshness_roundtrips(small_table):
    validation = Validate(data=small_table, tbl_name="small_table").data_freshness(
        column="date_time", max_age="1 day"
    )
    code = validation.to_code()
    assert '.data_freshness(column="date_time", max_age="1 day")' in code

    rebuilt = _exec_code(code, small_table)
    assert rebuilt.validation_info[0].assertion_type == "data_freshness"

    yaml_rebuilt = yaml_interrogate(validation.to_yaml())
    assert yaml_rebuilt.validation_info[0].assertion_type == "data_freshness"


def test_empty_plan_serializes(small_table):
    validation = Validate(data=small_table)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        code = validation.to_code()
        yaml_str = validation.to_yaml()
    assert "pb.Validate(" in code
    assert "steps: []" in yaml_str


# ─── Serialization parity across every validation method ────────────────────────
#
# Each validation method needs a case here: it must serialize with `to_code()` and `to_yaml()`
# (not be skipped), and the serialized plan must rebuild into the same steps. Methods whose
# arguments can't be serialized (callables, LLM prompts) are checked for a buildable plan only.

_MISSING = pb.MissingSpec(reasons={8: "refused", -99: "not_asked"}, categories={"x": ["refused"]})


def _run_files(ref_path):
    """Two reference runs of `small_table` for `col_vals_within_runs()` (one row for each `b`)."""
    import polars as pl

    from pointblank import load_dataset

    paths = []
    for i, shift in enumerate([0, 100]):
        path = ref_path.parent / f"run_{i}.csv"
        load_dataset("small_table").unique("b", keep="first", maintain_order=True).with_columns(
            d=pl.col("d") + shift
        ).select("b", "d").write_csv(path)
        paths.append(str(path))
    return paths


def _serialization_cases(ref_path):
    import polars as pl

    return {
        "col_vals_gt": lambda v: v.col_vals_gt(columns="d", value=1000, na_pass=True),
        "col_vals_lt": lambda v: v.col_vals_lt(columns="c", value=pb.col("a"), missing=_MISSING),
        "col_vals_eq": lambda v: v.col_vals_eq(columns="a", value=3),
        "col_vals_ne": lambda v: v.col_vals_ne(columns="a", value=3, segments="f"),
        "col_vals_ge": lambda v: v.col_vals_ge(
            columns="a", value=3, segments=("f", ["low", "mid"])
        ),
        "col_vals_le": lambda v: v.col_vals_le(columns="a", value=3, segments=["f", ("e", True)]),
        "col_vals_between": lambda v: v.col_vals_between(
            columns="c", left=1, right=8, inclusive=(False, True)
        ),
        "col_vals_outside": lambda v: v.col_vals_outside(columns="c", left=2, right=4),
        "col_vals_in_set": lambda v: v.col_vals_in_set(columns="f", set=["low", "mid"]),
        "col_vals_not_in_set": lambda v: v.col_vals_not_in_set(columns="f", set=["low"]),
        "col_vals_null": lambda v: v.col_vals_null(columns="c"),
        "col_vals_not_null": lambda v: v.col_vals_not_null(columns=["a", "c"]),
        "col_vals_blank": lambda v: v.col_vals_blank(columns="f", segments="f"),
        "col_vals_not_blank": lambda v: v.col_vals_not_blank(columns=["b", "f"], na_pass=True),
        "col_vals_regex": lambda v: v.col_vals_regex(columns="b", pattern="^[0-5]", inverse=True),
        "col_vals_within_spec": lambda v: v.col_vals_within_spec(columns="b", spec="isbn"),
        "col_vals_str_len": lambda v: v.col_vals_str_len(columns="b", min_val=9, max_val=9),
        "col_vals_increasing": lambda v: v.col_vals_increasing(
            columns="date_time", allow_stationary=True
        ),
        "col_vals_decreasing": lambda v: v.col_vals_decreasing(columns="a"),
        "col_vals_not_outlier": lambda v: v.col_vals_not_outlier(
            columns="d", method="iqr", k=2, window=3
        ),
        "col_vals_within_runs": lambda v: v.col_vals_within_runs(
            columns="d", runs=_run_files(ref_path), keys="b", method="range", atol=50, min_runs=2
        ),
        "col_vals_in_table": lambda v: v.col_vals_in_table(
            columns="a", ref_table=str(ref_path), ref_column="a"
        ),
        "col_exists": lambda v: v.col_exists(columns=["a", "z"]),
        "col_pct_null": lambda v: v.col_pct_null(columns="c", p=0.15, tol=(0.05, 0.1)),
        "col_pct_missing": lambda v: v.col_pct_missing(
            columns="c", missing=_MISSING, max_pct=0.3, category="x"
        ),
        "col_missing_coded": lambda v: v.col_missing_coded(columns="c", missing=_MISSING),
        "col_missing_only_coded": lambda v: v.col_missing_only_coded(
            columns="c", missing=_MISSING, min_val=0, max_val=7
        ),
        "col_missing_consistent": lambda v: v.col_missing_consistent(
            columns=["a", "c"], missing=_MISSING, when_reason="refused"
        ),
        "rows_distinct": lambda v: v.rows_distinct(columns_subset=["f"]),
        "rows_complete": lambda v: v.rows_complete(),
        "rows_near_distinct": lambda v: v.rows_near_distinct(
            columns=["b", "f"], threshold=0.5, ngram=2
        ),
        "rows_not_contaminated": lambda v: v.rows_not_contaminated(
            columns="b", reference=str(ref_path), method="exact"
        ),
        "col_vals_chat_format": lambda v: v.col_vals_chat_format(
            columns="b", roles=["user", "assistant"], last_role="assistant", na_pass=True
        ),
        "col_vals_geo_valid": lambda v: v.col_vals_geo_valid(
            columns=pb.geo.point(lon="a", lat="c"), allow_null_island=True, na_pass=True
        ),
        "col_vals_geo_in_region": lambda v: v.col_vals_geo_in_region(
            columns=pb.geo.point(lon="a", lat="c"), region=(0, 0, 5, 10), boundary=False
        ),
        "col_vals_geo_type": lambda v: v.col_vals_geo_type(
            columns="b", types=["Point", "MultiPoint"], format="wkt", na_pass=True
        ),
        "col_geo_crs_match": lambda v: v.col_geo_crs_match(columns="b", crs=4326, exact=True),
        "col_vals_geo_precision": lambda v: v.col_vals_geo_precision(
            columns=pb.geo.point(lon="a", lat="c"), min_decimals=2, na_pass=True
        ),
        "col_vals_geo_not_stacked": lambda v: v.col_vals_geo_not_stacked(
            columns="b", max_rows=2, decimals=3, format="wkt"
        ),
        "col_vals_geo_speed": lambda v: v.col_vals_geo_speed(
            columns=pb.geo.point(lon="a", lat="c"),
            max_speed=50,
            order_by="date_time",
            by="f",
            units="mph",
        ),
        "col_vals_geo_not_overlapping": lambda v: v.col_vals_geo_not_overlapping(
            columns="b", max_overlap=0.5, format="wkt"
        ),
        "col_vals_geo_coverage": lambda v: v.col_vals_geo_coverage(
            columns="b", gap_width=0.5, match_vertices=False, format="wkt"
        ),
        "col_vals_geo_not_dangling": lambda v: v.col_vals_geo_not_dangling(
            columns="b", tolerance=0.5, format="wkt"
        ),
        "col_vals_geo_noded": lambda v: v.col_vals_geo_noded(columns="b", at="ends", format="wkt"),
        "col_vals_geo_not_isolated": lambda v: v.col_vals_geo_not_isolated(
            columns=pb.geo.point(lon="a", lat="c"), max_distance=0.5, min_rows=2
        ),
        "col_count_match": lambda v: v.col_count_match(count=7, inverse=True),
        "row_count_match": lambda v: v.row_count_match(count=10, tol=3),
        "col_schema_match": lambda v: v.col_schema_match(
            schema=pb.Schema(columns=[("a", "Int64"), ("z",)]), complete=False
        ),
        "data_freshness": lambda v: v.data_freshness(
            column="date_time", max_age="2 days", reference_time="2016-01-31 00:00:00"
        ),
        "tbl_match": lambda v: v.tbl_match(tbl_compare=str(ref_path)),
        "tbl_reconcile": lambda v: v.tbl_reconcile(
            tbl_compare=str(ref_path), keys="f", measures="a"
        ),
        "col_sum_gt": lambda v: v.col_sum_gt(columns="a", value=50),
        "col_avg_le": lambda v: v.col_avg_le(columns="a", value=4, tol=0.5),
        "col_sd_eq": lambda v: v.col_sd_eq(columns="a", value=2, tol=1),
        "col_vals_expr": lambda v: v.col_vals_expr(expr=pl.col("a") > 1),
        "col_vals_sql": lambda v: v.col_vals_sql(
            condition="c >= 3 OR f = 'it''s'", na_pass=True, segments="f"
        ),
        "conjointly": lambda v: v.conjointly(lambda df: pl.col("a") > 1),
        "specially": lambda v: v.specially(expr=lambda df: [True]),
        "prompt": lambda v: v.prompt(
            prompt="Values look plausible", model="anthropic:claude-sonnet-5", batch_size=10
        ),
        "col_vals_scored": lambda v: v.col_vals_scored(
            columns="b", scorer=lambda batch: [len(row["b"]) for row in batch], min_val=3
        ),
        "col_vals_text_quality": lambda v: v.col_vals_text_quality(
            columns="b", min_words=1, max_mean_word_length=None, dimension="quality"
        ),
        "col_vals_in_language": lambda v: v.col_vals_in_language(
            columns="b", expected="en", backend=lambda text: {"en": 0.9}
        ),
        "col_vals_token_len": lambda v: v.col_vals_token_len(
            columns="b", tokenizer="whitespace", min_val=1, brief="{auto} ({step})"
        ),
        "col_vals_no_pii": lambda v: v.col_vals_no_pii(columns=["b", "f"], entities=["email"]),
    }


# Methods whose plans can't be fully serialized (callables, or LLM calls at interrogation), so
# only the rebuilt plan's structure is compared (a `col_vals_scored()` step with an adapter of
# `pb.scorers` round-trips in full; that's tested in `test_scorers.py`, with a fake model)
_LOSSY_METHODS = {
    "col_vals_expr", "conjointly", "specially", "prompt", "col_vals_scored", "col_vals_in_language",
}  # fmt: skip

# Public `Validate` methods that don't add validation steps
_NON_STEP_METHODS = {
    "above_threshold", "add_steps", "all_passed", "assert_below_threshold",
    "assert_dimension_scores", "calibrate_prompt", "assert_passing", "critical", "error", "f_failed", "f_passed",
    "from_prompt", "get_data_extracts", "get_dataframe_report", "get_dimension_scores",
    "get_health_score", "get_json_report", "get_note", "get_notes", "get_row_flags",
    "get_scorecard", "get_step_report", "get_sundered_data", "get_tabular_report", "interrogate", "n",
    "n_failed", "n_passed", "set_tbl", "suggest_improvements", "to_code", "to_data_card", "to_json_schema",
    "to_yaml", "warning",
}  # fmt: skip


@pytest.fixture
def ref_path(tmp_path, small_table):
    path = tmp_path / "ref.csv"
    small_table.head(10).write_csv(path)
    return path


def _results(validation):
    return [
        (s.assertion_type, s.n, s.n_passed, s.n_failed, s.eval_error)
        for s in validation.validation_info
    ]


def test_every_validation_method_has_a_serialization_case(tmp_path):
    import inspect

    from pointblank._agg import is_valid_agg

    public = {
        name
        for name, _ in inspect.getmembers(Validate, inspect.isfunction)
        if not name.startswith("_")
    }
    step_methods = public - _NON_STEP_METHODS
    cases = set(_serialization_cases(tmp_path / "ref.csv"))

    # Aggregate methods are covered by one case per aggregate kind
    uncovered = {m for m in step_methods - cases if not is_valid_agg(m)}
    assert not uncovered, f"Add serialization cases for: {sorted(uncovered)}"


@pytest.mark.parametrize("method", sorted(_serialization_cases(None)))
@pytest.mark.parametrize("interrogated", [False, True])
def test_every_validation_method_serializes(method, interrogated, small_table, ref_path):
    build = _serialization_cases(ref_path)[method]
    lossy = method in _LOSSY_METHODS

    validation = build(Validate(data=small_table, tbl_name="small_table"))
    if interrogated and not lossy:
        validation = validation.interrogate()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        code = validation.to_code()
        yaml_str = validation.to_yaml()
    messages = [str(w.message) for w in caught]
    assert not any("not supported by plan serialization" in m for m in messages), messages
    if not lossy:
        assert not messages, messages

    if method in ("col_vals_scored", "col_vals_in_language"):
        # A function scorer (or language backend) is written as the placeholder `your_scorer`, to be replaced by hand
        assert any("your_scorer" in m for m in messages), messages
        code = code.replace("your_scorer", "lambda batch: [1] * len(batch)")
        yaml_str = yaml_str.replace("your_scorer", "'lambda batch: [1] * len(batch)'")

    rebuilt_code = _exec_code(code, small_table)

    # `set_tbl=` is used, so the YAML's `tbl` is never loaded
    yaml_str = yaml_str.replace("tbl: small_table\n", "tbl: not_a_loadable_table\n", 1)
    if lossy:
        from pointblank.yaml import YAMLValidator

        # The placeholders written for callables (e.g., `lambda df: df`) are Python code
        validator = YAMLValidator()
        rebuilt_yaml = validator.build_validation(
            validator.load_config(yaml_str), tbl=small_table, allow_python=True
        )
        expected = [s.assertion_type for s in validation.validation_info]
        assert [s.assertion_type for s in rebuilt_code.validation_info] == expected
        assert [s.assertion_type for s in rebuilt_yaml.validation_info] == expected
        return

    rebuilt_yaml = yaml_interrogate(yaml_str, set_tbl=small_table)
    expected = _results(validation if interrogated else validation.interrogate())
    assert not any(eval_error for *_, eval_error in expected)
    assert _results(rebuilt_code.interrogate()) == expected
    assert _results(rebuilt_yaml) == expected


def test_to_yaml_after_interrogation_writes_original_segments(small_table):
    # Interrogation expands a segmented step into one step per segment; serializing writes the
    # original `segments=` value once, not the expanded (column, value) pairs
    validation = (
        Validate(data=small_table, tbl_name="small_table")
        .col_vals_gt(columns="a", value=2, segments="f")
        .col_vals_gt(columns="a", value=2, segments=("f", "low"))
        .interrogate()
    )
    assert len(validation.validation_info) == 4

    code = validation.to_code()
    assert '.col_vals_gt(columns="a", value=2, segments="f")' in code
    assert '.col_vals_gt(columns="a", value=2, segments=("f", "low"))' in code

    yaml_str = validation.to_yaml()
    assert "segments: f\n" in yaml_str
    assert "segments:\n    - - f\n      - low\n" in yaml_str

    rebuilt = yaml_interrogate(yaml_str)
    assert [s.segments for s in rebuilt.validation_info] == [
        s.segments for s in validation.validation_info
    ]
    assert _results(rebuilt) == _results(validation)


def _active_plan(data):
    import polars as pl

    return (
        Validate(data=data, tbl_name="tbl")
        .col_vals_gt(columns="x", value=0)
        .col_vals_gt(columns="z", value=0)
        .col_vals_gt(columns="x", value=1, active=False)
        .col_vals_gt(columns="x", value=2, active=pb.has_columns("y"))
        .col_vals_gt(columns="x", value=3, active=lambda tbl: 1 / 0)
        .col_vals_gt(columns="x", value=4, pre=lambda tbl: tbl.not_a_method())
        .col_vals_expr(expr=pl.col("q") > 0)
    )


def _serialize_quietly(validation):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return validation.to_code(), validation.to_yaml()


@pytest.mark.parametrize("backend", ["polars", "pandas"])
def test_serializing_after_interrogation_keeps_original_active(backend):
    # Interrogation sets `active` to the value resolved against the table (`False` for a step that
    # can't be evaluated or whose callable is falsy or raises); serializing writes the `active=`
    # values as given, so the exported plan doesn't depend on the data it was last run on
    import pandas as pd
    import polars as pl

    data = pl.DataFrame({"x": [1, 2]}) if backend == "polars" else pd.DataFrame({"x": [1, 2]})
    validation = _active_plan(data)
    before = _serialize_quietly(validation)

    validation.interrogate()
    assert [s.active for s in validation.validation_info] == [True] + [False] * 6
    assert _serialize_quietly(validation) == before

    # A second interrogation doesn't change the serialized plan either
    validation.interrogate()
    assert _serialize_quietly(validation) == before

    code, yaml_str = before
    # The callable `active=` values are written with the `True` placeholder
    assert code.count("active=False") == 1
    assert code.count("active=True") == 2
    assert yaml_str.count("active: false") == 1
    assert yaml_str.count("active: true") == 2


@pytest.mark.parametrize("backend", ["polars", "pandas"])
def test_serializing_after_interrogating_empty_table_keeps_steps_active(backend):
    # Every row-based step on a table with no rows can't be evaluated, and running the exported
    # plan on a table with rows should still evaluate the step
    import pandas as pd
    import polars as pl

    if backend == "polars":
        empty = pl.DataFrame({"x": pl.Series([], dtype=pl.Int64)})
        good = pl.DataFrame({"x": [1, 2]})
    else:
        empty = pd.DataFrame({"x": pd.Series([], dtype="int64")})
        good = pd.DataFrame({"x": [1, 2]})

    validation = Validate(data=empty, tbl_name="tbl").col_vals_gt(columns="x", value=0)
    before = (validation.to_code(), validation.to_yaml())

    validation.interrogate()
    assert validation.validation_info[0].eval_error
    assert validation.validation_info[0].active is False

    code, yaml_str = validation.to_code(), validation.to_yaml()
    assert (code, yaml_str) == before
    assert "active" not in code
    assert "active" not in yaml_str

    for rebuilt in [
        _exec_code(code, good).interrogate(),
        yaml_interrogate(yaml_str, set_tbl=good),
    ]:
        step = rebuilt.validation_info[0]
        assert step.active is True
        assert not step.eval_error
        assert step.n_passed == 2


def test_to_yaml_callable_active_placeholder_loads(small_table):
    # The placeholder for a callable `active=` is the boolean `true`, not the string 'true' (which
    # `yaml_interrogate()` would try to evaluate as Python code)
    validation = Validate(data=small_table, tbl_name="small_table").col_vals_gt(
        columns="a", value=0, active=lambda tbl: False
    )
    with pytest.warns(UserWarning, match="callable `active=` condition"):
        yaml_str = validation.to_yaml()
    assert "active: true\n" in yaml_str

    rebuilt = yaml_interrogate(yaml_str)
    assert rebuilt.validation_info[0].active is True
    assert rebuilt.validation_info[0].n_passed == 13


def test_add_steps_from_interrogated_validation_keeps_original_active():
    import polars as pl

    data = pl.DataFrame({"x": [1, 2]})
    source = _active_plan(data)
    source.interrogate()

    expected = [s.active_spec for s in source.validation_info]
    assert expected[:3] == [True, True, False]
    assert all(callable(active) for active in expected[3:5])
    assert expected[5:] == [True, True]

    validation = Validate(data=data).add_steps(source)
    assert [s.active for s in validation.validation_info] == expected

    validation.interrogate()
    assert [s.active for s in validation.validation_info] == [True] + [False] * 6
    assert validation.validation_info[0].n_passed == 2


@pytest.mark.parametrize("method", sorted(_serialization_cases(None)))
@pytest.mark.parametrize("interrogated", [False, True])
def test_add_steps_copies_every_validation_method(method, interrogated, small_table, ref_path):
    # A step copied from a `Validate` object with `add_steps()` gets the arguments it was defined
    # with, so the copy has the same plan and the same results
    if interrogated and method == "prompt":
        pytest.skip("`prompt()` steps call a model at interrogation")

    build = _serialization_cases(ref_path)[method]
    source = build(Validate(data=small_table, tbl_name="small_table"))
    plan = _serialize_quietly(source)
    if interrogated:
        source.interrogate()

    validation = Validate(data=small_table, tbl_name="small_table").add_steps(source)
    assert _serialize_quietly(validation) == plan
    if method == "prompt":
        return

    expected = _results(source if interrogated else build(Validate(data=small_table)).interrogate())
    assert _results(validation.interrogate()) == expected


def test_add_steps_copies_expanded_steps_as_defined():
    # Interrogation expands a step with a column selector or `segments=` into one step per column
    # or segment; `add_steps()` copies the step as defined, so it's expanded for the new table
    import polars as pl

    source = (
        Validate(data=pl.DataFrame({"a1": [1, 2], "a2": [3, 4], "s": ["p", "q"]}), thresholds=1)
        .col_vals_gt(columns=pb.starts_with("a"), value=0)
        .col_vals_gt(columns="a1", value=0, segments="s")
        .col_vals_not_null(columns="a2")
        .col_vals_not_null(columns=pb.starts_with("zz"))
        .interrogate()
    )
    assert len(source.validation_info) == 6

    data = pl.DataFrame({"a1": [1, 2, 3], "a2": [4, 5, 6], "a3": [7, 8, 9], "s": ["p", "q", "r"]})
    validation = Validate(data=data, thresholds=(0.5, 0.8)).add_steps(source)
    steps = validation.validation_info
    assert [s.column for s in steps] == [
        source.validation_info[0].column_spec,
        "a1",
        "a2",
        source.validation_info[-1].column_spec,
    ]
    assert steps[1].segments == "s"

    # Thresholds equal to the source's global thresholds give way to those of the new validation
    assert all(s.thresholds == validation.thresholds for s in steps)

    validation.interrogate()
    assert [(s.column, s.segments) for s in validation.validation_info] == [
        ("a1", None),
        ("a2", None),
        ("a3", None),
        ("a1", ("s", "p")),
        ("a1", ("s", "q")),
        ("a1", ("s", "r")),
        ("a2", None),
        (str(pb.starts_with("zz")), None),
    ]
    assert validation.validation_info[-1].eval_error

    # Positions in `exclude=` count the steps as defined, not as expanded
    validation = Validate(data=data).add_steps(source, exclude=[2, 4], columns_map={"a2": "a3"})
    assert [(s.assertion_type, s.column) for s in validation.validation_info] == [
        ("col_vals_gt", source.validation_info[0].column_spec),
        ("col_vals_not_null", "a3"),
    ]


@pytest.mark.parametrize(
    "selector, code",
    [
        (pb.starts_with("a"), 'pb.starts_with("a")'),
        (pb.ends_with("_ID", case_sensitive=True), 'pb.ends_with("_ID", case_sensitive=True)'),
        (pb.contains("é😀"), 'pb.contains("é😀")'),
        (pb.matches(r"^[ab]\d$"), r'pb.matches("^[ab]\\d$")'),
        (pb.everything(), "pb.everything()"),
        (pb.first_n(2), "pb.first_n(2)"),
        (pb.last_n(1, offset=1), "pb.last_n(1, offset=1)"),
        (pb.col(pb.starts_with("b")), 'pb.starts_with("b")'),
        (
            pb.col(pb.everything() - (pb.first_n(1) | pb.contains("é"))),
            'pb.everything() - (pb.first_n(1) | pb.contains("é"))',
        ),
        (
            pb.col(~(pb.starts_with("a") & pb.ends_with("1")) & ~pb.last_n(1)),
            '~(pb.starts_with("a") & pb.ends_with("1")) & ~pb.last_n(1)',
        ),
    ],
)
def test_column_selectors_roundtrip(selector, code, recwarn):
    import polars as pl

    data = pl.DataFrame({"a1": [1, 2], "b1": [3, 3], "b_ID": [5, None], "é😀": [7, 8]})

    def build():
        return (
            Validate(data=data)
            .col_vals_gt(columns=selector, value=1)
            .col_sum_gt(columns=selector, value=6)
            .rows_distinct(columns_subset=selector)
        )

    from_code = build().to_code()
    assert f"columns={code}," in from_code
    assert f"columns_subset={code})" in from_code
    from_yaml = yaml_interrogate(build().to_yaml(), set_tbl=data)

    expected = _results(build().interrogate())
    assert _results(_exec_code(from_code, data).interrogate()) == expected
    assert _results(from_yaml) == expected
    assert not recwarn.list


def test_column_selector_matching_no_columns_is_serialized_after_interrogation(small_table):
    validation = Validate(data=small_table).col_vals_not_null(columns=pb.starts_with("zz"))
    validation.interrogate()

    # The step has the text of the selector as its column, which isn't the name of a column
    assert 'columns=pb.starts_with("zz")' in validation.to_code()
    assert 'python: pb.starts_with("zz")' in validation.to_yaml()


def test_narwhals_selector_is_still_a_placeholder(small_table):
    import narwhals.selectors as ncs

    validation = Validate(data=small_table).col_vals_not_null(columns=ncs.numeric())
    with pytest.warns(UserWarning, match="column selector"):
        validation.to_code()


@pytest.mark.parametrize("wrap", [False, True])
def test_selector_combined_with_a_narwhals_selector_is_a_placeholder(small_table, wrap):
    import narwhals.selectors as ncs

    selector = pb.starts_with("d") & ncs.numeric()
    validation = Validate(data=small_table).col_vals_not_null(
        columns=pb.col(selector) if wrap else selector
    )
    with pytest.warns(UserWarning, match="column selector"):
        validation.to_code()
    with pytest.warns(UserWarning, match="column selector"):
        validation.to_yaml()


def test_add_steps_keeps_unserializable_arguments():
    # The arguments that `to_code()` replaces with placeholders (callables, tables, actions) are
    # copied as they are
    import polars as pl

    data = pl.DataFrame({"a": [1, 2, 3]})
    ref = pl.DataFrame({"x": [1, 2]})
    actions = pb.Actions(warning="warned")

    def pre(tbl):
        return tbl.with_columns(b=pl.col("a") * 2)

    source = (
        Validate(data=data)
        .col_vals_gt(columns="b", value=3, pre=pre, thresholds=1, actions=actions)
        .col_vals_in_table(columns="a", ref_table=ref, ref_column="x")
        .tbl_match(tbl_compare=data)
    )

    validation = Validate(data=data).add_steps(source)
    first, in_table, match = validation.validation_info
    assert first.pre is pre
    assert first.actions is actions
    assert in_table.values["ref_table"] is ref
    assert match.values["tbl_compare"] is data

    validation.interrogate()
    assert [s.n_failed for s in validation.validation_info] == [1, 1, 0]


def test_serializing_after_interrogation_keeps_brief_templates(small_table):
    # Interrogation fills in the template elements of `brief`; serializing and `add_steps()` use
    # the brief as given, so a copied step gets its own step number and column
    def build(validation):
        return (
            validation.col_vals_gt(columns="a", value=0, brief="Step {step}: {col} > {value}")
            .col_vals_lt(columns=["a", "c"], value=10, brief="{col} is small")
            .col_vals_not_null(columns="b", brief=True)
            .col_vals_not_null(columns="d")
        )

    source = build(Validate(data=small_table, tbl_name="small_table"))
    before = (source.to_code(), source.to_yaml())

    source.interrogate()
    assert source.validation_info[0].brief == "Step 1: a > 0"
    assert source.validation_info[2].brief == "c is small"
    assert (source.to_code(), source.to_yaml()) == before

    code, yaml_str = before
    assert 'brief="Step {step}: {col} > {value}"' in code
    assert 'brief="{col} is small"' in code
    assert "brief=True" in code
    assert code.count("brief=") == 3

    validation = (
        Validate(data=small_table).col_vals_not_null(columns="a").add_steps(source).interrogate()
    )
    assert [s.brief for s in validation.validation_info] == [
        None,
        "Step 2: a > 0",
        "a is small",
        "c is small",
        "{auto}",
        None,
    ]


def test_yaml_segments_pairs_and_columns(small_table):
    # In a `segments:` list, a string is a column and a two-item list is a (column, value) pair
    yaml_str = """
tbl: small_table
steps:
- col_vals_gt:
    columns: a
    value: 2
    segments: [f, [e, true], [f, [low, mid]]]
"""
    validation = yaml_interrogate(yaml_str)
    assert [s.segments for s in validation.validation_info] == [
        ("f", "high"),
        ("f", "low"),
        ("f", "mid"),
        ("e", True),
        ("f", "low"),
        ("f", "mid"),
    ]
    assert not any(s.eval_error for s in validation.validation_info)

    bad = yaml_str.replace("[f, [e, true], [f, [low, mid]]]", "[f, [e, true, false]]")
    with pytest.raises(Exception, match="Invalid 'segments' item"):
        yaml_interrogate(bad)


def test_yaml_interrogate_set_tbl_does_not_load_config_tbl(small_table):
    yaml_str = """
tbl: this_is_not_a_dataset
steps:
- col_vals_not_null:
    columns: a
"""
    validation = yaml_interrogate(yaml_str, set_tbl=small_table)
    assert validation.all_passed()


@pytest.mark.parametrize("value", ["pb.col('a')", 'pb.col("a")', "pb.ref('a')"])
def test_yaml_column_reference_value_without_python_block(small_table, value):
    from pointblank.column import Column

    yaml_str = f"""
tbl: small_table
steps:
- col_vals_gt:
    columns: d
    value: {value}
"""
    if value.startswith("pb.ref"):
        from pointblank.yaml import YAMLValidationError, YAMLValidator

        # The value is parsed as a reference column, which a row-wise comparison rejects
        validator = YAMLValidator()
        with pytest.raises(
            YAMLValidationError,
            match=r"Step 1 of `steps:` \(col_vals_gt\).*can't be a reference column \(`ref\('a'\)`\)",
        ):
            validator.build_validation(validator.load_config(yaml_str))
        return

    validation = yaml_interrogate(yaml_str)
    assert isinstance(validation.validation_info[0].values, Column)
    assert validation.all_passed()
    assert f"value={value}" in pb.yaml_to_python(yaml_str)


def test_to_code_conjointly_renders_positional_expressions(small_table):
    validation = Validate(data=small_table).conjointly(lambda df: df["a"] > 0)
    with pytest.warns(UserWarning, match="could not be fully serialized"):
        code = validation.to_code()
    assert ".conjointly(lambda df: df)" in code
    assert _exec_code(code, small_table).validation_info[0].assertion_type == "conjointly"


def test_to_code_renders_seg_group(small_table):
    validation = Validate(data=small_table).col_vals_gt(
        columns="a", value=2, segments=("f", pb.seg_group([["low", "mid"], ["high"]]))
    )
    code = validation.to_code()
    assert 'segments=("f", pb.seg_group([["low", "mid"], ["high"]]))' in code

    yaml_str = validation.to_yaml().replace("tbl: your_data", "tbl: small_table")
    rebuilt = yaml_interrogate(yaml_str)
    assert _results(rebuilt) == _results(validation.interrogate())


@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "duckdb"])
def test_date_segments_roundtrip(tbl_type):
    import datetime

    import pandas as pd

    jan_4, jan_9 = datetime.date(2016, 1, 4), datetime.date(2016, 1, 9)
    data = load_dataset(dataset="small_table", tbl_type=tbl_type)
    validation = (
        Validate(data=data)
        .col_vals_gt(columns="d", value=1000, segments=("date", jan_4))
        .col_vals_gt(columns="d", value=1000, segments=["e", ("date", [jan_4, jan_9])])
        .col_vals_gt(columns="d", value=1000, segments=("date", pb.seg_group([[jan_4], [jan_9]])))
        .col_vals_gt(
            columns="d", value=1000, segments=("date_time", pd.Timestamp("2016-01-04 11:00"))
        )
    )

    # Segment values are compared with the column as they are, so a date stays a date
    code = validation.to_code()
    assert code.startswith("import datetime\n")
    assert 'segments=("date", datetime.date(2016, 1, 4))' in code
    rebuilt_code = _exec_code(code, data)
    rebuilt_yaml = yaml_interrogate(validation.to_yaml(), set_tbl=data)

    expected = _results(validation.interrogate())
    assert not any(s.eval_error for s in validation.validation_info)
    assert _results(rebuilt_code.interrogate()) == expected
    assert _results(rebuilt_yaml) == expected


@pytest.mark.parametrize("zone_type", ["pytz", "dateutil"])
@pytest.mark.parametrize("tbl_type", ["polars", "pandas"])
def test_zoned_segments_roundtrip(zone_type, tbl_type):
    import datetime

    import polars as pl

    if zone_type == "pytz":
        new_york = pytest.importorskip("pytz").timezone("America/New_York")
        jan_4 = new_york.localize(datetime.datetime(2016, 1, 4, 11, 0))
    else:
        new_york = pytest.importorskip("dateutil.tz").gettz("America/New_York")
        jan_4 = datetime.datetime(2016, 1, 4, 11, 0, tzinfo=new_york)

    data = load_dataset(dataset="small_table", tbl_type="polars").with_columns(
        pl.col("date_time").dt.replace_time_zone("America/New_York")
    )
    data = data.to_pandas() if tbl_type == "pandas" else data
    validation = Validate(data=data).col_vals_gt(
        columns="d", value=1000, segments=("date_time", jan_4)
    )

    # A pytz or dateutil zone has no `repr()` that runs as code, so it's written at its UTC offset
    code = validation.to_code()
    assert "datetime.timezone(datetime.timedelta(days=-1, seconds=68400))" in code
    rebuilt_code = _exec_code(code, data)
    rebuilt_yaml = yaml_interrogate(validation.to_yaml(), set_tbl=data)

    expected = _results(validation.interrogate())
    assert not any(s.eval_error for s in validation.validation_info)
    assert _results(rebuilt_code.interrogate()) == expected
    assert _results(rebuilt_yaml) == expected


# ─── Decimal, time, and timezone-aware values ────────────────────────────────────


@pytest.fixture
def typed_table():
    import datetime
    from decimal import Decimal
    from zoneinfo import ZoneInfo

    import polars as pl

    utc, new_york = datetime.timezone.utc, ZoneInfo("America/New_York")
    return pl.DataFrame(
        {
            "x": [1.5, 2.5, 3.5],
            "d": pl.Series(
                [Decimal("1.5"), Decimal("2.5"), Decimal("3.5")], dtype=pl.Decimal(10, 2)
            ),
            "t": [datetime.time(8, 0), datetime.time(9, 0), datetime.time(10, 0)],
            "ts": [datetime.datetime(2024, 1, 1, h, tzinfo=utc) for h in (8, 9, 10)],
            "ny": [datetime.datetime(2024, 1, 1, h, tzinfo=new_york) for h in (8, 9, 10)],
        }
    )


def _typed_value_plan(data):
    import datetime
    from decimal import Decimal
    from zoneinfo import ZoneInfo

    utc = datetime.timezone.utc
    plus_five = datetime.timezone(datetime.timedelta(hours=5))
    return (
        Validate(data=data)
        .col_vals_gt(columns="x", value=Decimal("2.2"))
        .col_vals_le(columns="d", value=Decimal("3.0"))
        .col_vals_between(columns="x", left=Decimal("1"), right=Decimal("3"))
        .col_vals_outside(columns="d", left=Decimal("5"), right=Decimal("6"))
        .col_sum_gt(columns="x", value=Decimal("5.5"))
        .col_vals_eq(columns="t", value=datetime.time(9, 0))
        .col_vals_ne(columns="t", value=datetime.time(9, 0))
        .col_vals_gt(columns="t", value=datetime.time(8, 30, 15, 250))
        .col_vals_between(columns="t", left=datetime.time(8, 30), right=datetime.time(9, 30))
        .col_vals_ge(columns="ts", value=datetime.datetime(2024, 1, 1, 9, tzinfo=utc))
        .col_vals_eq(columns="ts", value=datetime.datetime(2024, 1, 1, 14, tzinfo=plus_five))
        .col_vals_lt(
            columns="ny",
            value=datetime.datetime(2024, 1, 1, 9, 30, tzinfo=ZoneInfo("America/New_York")),
        )
    )


def test_to_code_roundtrips_decimal_time_and_timezone_values(typed_table):
    code = _typed_value_plan(typed_table).to_code()

    # The values are written as Python expressions, with the imports they need
    assert code.startswith(
        "import datetime\nfrom decimal import Decimal\nfrom zoneinfo import ZoneInfo\n\n"
        "import pointblank as pb\n"
    )
    assert 'value=Decimal("2.2")' in code
    assert "value=datetime.time(8, 30, 15, 250)" in code
    assert 'value="2024-01-01T14:00:00+05:00"' in code
    assert 'value=datetime.datetime(2024, 1, 1, 9, 30, tzinfo=ZoneInfo("America/New_York"))' in code

    namespace = {"your_data": typed_table}
    exec(code, namespace)
    expected = _results(_typed_value_plan(typed_table).interrogate())
    assert _results(namespace["validation"].interrogate()) == expected
    assert [step[2] for step in expected] == [2, 2, 2, 3, 1, 1, 2, 2, 1, 2, 1, 2]


def test_to_yaml_roundtrips_decimal_time_and_timezone_values(typed_table):
    yaml_str = _typed_value_plan(typed_table).to_yaml()

    assert 'python: Decimal("2.2")' in yaml_str
    assert "python: datetime.time(9, 0)" in yaml_str
    assert "value: '2024-01-01T14:00:00+05:00'" in yaml_str

    # The values load without `allow_python=True` and give the same results
    rebuilt = yaml_interrogate(yaml_str, set_tbl=typed_table)
    assert _results(rebuilt) == _results(_typed_value_plan(typed_table).interrogate())

    # `yaml_to_python()` adds the imports that the values need
    python_code = pb.yaml_to_python(yaml_str)
    assert python_code.startswith(
        "```python\nimport datetime\nfrom decimal import Decimal\nfrom zoneinfo import ZoneInfo\n\n"
        "import pointblank as pb\n"
    )
    assert 'value=Decimal("2.2")' in python_code


def test_to_code_imports_nothing_extra_for_plain_values(small_table):
    code = Validate(data=small_table).col_vals_gt(columns="d", value=100).to_code()
    assert code.startswith("import pointblank as pb\n\nvalidation = (")
    assert "```python\nimport pointblank as pb\n\n(" in pb.yaml_to_python(
        Validate(data=small_table, tbl_name="small_table")
        .col_vals_gt(columns="d", value=100)
        .to_yaml()
    )


# ─── Non-finite floats and NumPy scalars ─────────────────────────────────────────


def _nonfinite_value_plan(data):
    import numpy as np

    return (
        Validate(data=data)
        .col_vals_lt(columns="x", value=float("inf"))
        .col_vals_gt(columns="x", value=float("-inf"))
        .col_vals_lt(columns="x", value=np.float64(2.0))
        .col_vals_between(columns="x", left=np.int64(0), right=np.float64(np.inf))
        .col_vals_in_set(columns="x", set=[1.5, float("nan")])
    )


def test_to_code_writes_nonfinite_floats_and_numpy_scalars(typed_table):
    code = _nonfinite_value_plan(typed_table).to_code()

    # `inf` and `nan` aren't Python names, and `np` isn't imported by the code
    assert 'value=float("inf")' in code
    assert 'value=float("-inf")' in code
    assert "value=2.0" in code
    assert 'left=0, right=float("inf")' in code
    assert 'set=[1.5, float("nan")]' in code
    assert "np." not in code

    namespace = {"your_data": typed_table}
    exec(code, namespace)
    expected = _results(_nonfinite_value_plan(typed_table).interrogate())
    assert _results(namespace["validation"].interrogate()) == expected


def test_to_code_keeps_text_outside_the_basic_plane():
    # An emoji written as a JSON escape (a surrogate pair) isn't the same text in Python code
    import polars as pl

    data = pl.DataFrame({"mood 😀": ["😀", "é", "🎉"]})

    def build(data):
        return (
            Validate(data=data, tbl_name="moods 😀", label="Moods 😀", owner="Team 🎉")
            .col_vals_in_set(columns="mood 😀", set=["😀", "é"], brief="Known moods 😀")
            .col_vals_eq(columns="mood 😀", value=pb.col("mood 😀"))
            .rows_distinct(columns_subset=["mood 😀"])
            .col_schema_match(schema=pb.Schema(columns=[("mood 😀", "String")]))
        )

    code = build(data).to_code()
    assert 'set=["😀", "é"]' in code

    rebuilt = _exec_code(code, data)
    assert (rebuilt.tbl_name, rebuilt.label, rebuilt.owner) == ("moods 😀", "Moods 😀", "Team 🎉")
    assert _step_signatures(rebuilt) == _step_signatures(build(data))
    assert rebuilt.validation_info[0].brief == "Known moods 😀"

    rebuilt.interrogate()
    assert [step.n_failed for step in rebuilt.validation_info] == [1, 0, 0, 0]


def test_to_yaml_writes_nonfinite_floats_and_numpy_scalars(typed_table):
    import yaml

    yaml_str = _nonfinite_value_plan(typed_table).to_yaml()

    # NumPy scalars are written as plain YAML numbers, not as `!!python/object` tags or strings
    assert "!!python" not in yaml_str
    steps = yaml.safe_load(yaml_str)["steps"]
    assert steps[2]["col_vals_lt"]["value"] == 2.0
    assert steps[3]["col_vals_between"]["left"] == 0

    rebuilt = yaml_interrogate(yaml_str, set_tbl=typed_table)
    assert _results(rebuilt) == _results(_nonfinite_value_plan(typed_table).interrogate())


def test_yaml_to_python_writes_nonfinite_floats(typed_table):
    python_code = pb.yaml_to_python(_nonfinite_value_plan(typed_table).to_yaml())

    assert 'value=float("inf")' in python_code
    assert 'left=0, right=float("inf")' in python_code
    assert 'set=[1.5, float("nan")]' in python_code
    compile(python_code.strip("`\n").removeprefix("python\n"), "<yaml_to_python>", "exec")


def test_to_code_and_to_yaml_write_nanosecond_numpy_datetimes():
    import datetime

    import numpy as np
    import polars as pl

    data = pl.DataFrame({"ts": [datetime.datetime(2024, 1, 1, h) for h in (8, 9, 10)]})
    validation = Validate(data=data).col_vals_gt(
        columns="ts", value=np.datetime64("2024-01-01T08:30", "ns")
    )
    expected = _results(validation.interrogate())

    code = validation.to_code()
    assert 'value="2024-01-01T08:30:00"' in code
    namespace = {"your_data": data}
    exec(code, namespace)
    assert _results(namespace["validation"].interrogate()) == expected

    assert _results(yaml_interrogate(validation.to_yaml(), set_tbl=data)) == expected


@pytest.mark.parametrize("tolerance_in_dict", [False, True])
def test_to_code_tbl_match_timedelta_tolerance_imports_datetime(tolerance_in_dict):
    import datetime

    import polars as pl

    data = pl.DataFrame({"k": [1, 2], "ts": [datetime.datetime(2024, 1, d) for d in (1, 2)]})
    compare = data.with_columns(pl.col("ts") + pl.duration(seconds=1))
    tolerance = datetime.timedelta(seconds=2)
    if tolerance_in_dict:
        tolerance = {"ts": tolerance}
    validation = Validate(data=data).tbl_match(compare, keys="k", tolerance=tolerance)

    with pytest.warns(UserWarning, match="could not be fully serialized"):
        code = validation.to_code()
    assert code.startswith("import datetime\n\nimport pointblank as pb\n")

    namespace = {"your_data": data, "your_comparison_table": compare}
    exec(code, namespace)
    rebuilt = namespace["validation"].interrogate()
    assert _results(rebuilt) == _results(validation.interrogate())
    # (a table-wide duration applies to the datetime column too)
    assert rebuilt.all_passed()


def _reloaded_results(yaml_str, data):
    """The results from `yaml_interrogate()` and from running the code of `yaml_to_python()`."""
    code = pb.yaml_to_python(yaml_str).strip("`\n").removeprefix("python\n")
    code = code.replace('pb.load_dataset("your_data", tbl_type="polars")', "your_data")
    code = code.replace("\n(\n", "\nvalidation = (\n", 1)
    namespace = {"your_data": data}
    exec(code, namespace)
    return [
        _results(yaml_interrogate(yaml_str, set_tbl=data)),
        _results(namespace["validation"]),
    ]


@pytest.mark.parametrize("tbl_type", ["polars", "pandas", "pyarrow"])
@pytest.mark.parametrize(
    "duration, written",
    [
        ({"seconds": 30}, "30s"),
        ({"days": 30}, "2592000s"),
        ({"hours": 30, "seconds": 1.5}, "108001.5s"),
        ({"microseconds": 5}, "0.000005s"),
        # The float that a duration string is read as can't hold the microsecond here
        (
            {"seconds": 2**33, "microseconds": 1},
            {"python": "datetime.timedelta(days=99420, seconds=46592, microseconds=1)"},
        ),
    ],
)
def test_to_yaml_writes_exact_timedelta_tolerances(tmp_path, tbl_type, duration, written):
    import datetime

    import polars as pl
    import yaml

    atol = datetime.timedelta(**duration)
    start = datetime.datetime(2024, 1, 1)
    data = pl.DataFrame({"k": [1, 2], "ts": [start, start]})
    # One row is right at the tolerance, and the other is a microsecond over it
    shifted = [start + atol, start + atol + datetime.timedelta(microseconds=1)]
    path = str(tmp_path / "compare.parquet")
    data.with_columns(ts=pl.Series(shifted)).write_parquet(path)
    data = {"polars": data, "pandas": data.to_pandas(), "pyarrow": data.to_arrow()}[tbl_type]
    expected = [("tbl_match", 2, 1, 1, None)]

    for nest in (lambda x: x, lambda x: {"ts": x}, lambda x: {"ts": {"atol": x}}):
        validation = Validate(data=data).tbl_match(path, keys="k", tolerance=nest(atol))
        yaml_str = validation.to_yaml()
        assert _results(validation.interrogate()) == expected
        assert _reloaded_results(yaml_str, data) == [expected, expected]
        step = yaml.safe_load(yaml_str)["steps"][0]["tbl_match"]
        assert step["tolerance"] == nest(written)


def test_to_yaml_writes_largest_timedelta_tolerance(tmp_path):
    import datetime

    import polars as pl

    data = pl.DataFrame({"k": [1], "ts": [datetime.datetime(2024, 1, 1)]})
    path = str(tmp_path / "compare.parquet")
    data.write_parquet(path)
    validation = Validate(data=data).tbl_match(path, keys="k", tolerance=datetime.timedelta.max)

    expected = [("tbl_match", 1, 1, 0, None)]
    assert _results(validation.interrogate()) == expected
    assert _reloaded_results(validation.to_yaml(), data) == [expected, expected]


@pytest.mark.parametrize("library", ["pandas", "numpy"])
def test_to_yaml_does_not_shorten_nanosecond_tolerances(tmp_path, library):
    import datetime

    import numpy as np
    import pandas as pd
    import polars as pl

    # A duration string can't hold nanoseconds, so the reloaded step has an error. With 1500 of them
    # written as a microsecond, it would run with a different tolerance instead.
    tolerance = {"pandas": pd.Timedelta(1500, unit="ns"), "numpy": np.timedelta64(1500, "ns")}
    start = datetime.datetime(2024, 1, 1)
    data = pl.DataFrame({"k": [1], "ts": [start]})
    path = str(tmp_path / "compare.parquet")
    data.with_columns(ts=pl.Series([start + datetime.timedelta(microseconds=1)])).write_parquet(
        path
    )
    data = data.to_pandas()
    validation = Validate(data=data).tbl_match(path, keys="k", tolerance=tolerance[library])
    error = [("tbl_match", 1, None, None, True)]
    assert _reloaded_results(validation.to_yaml(), data) == [error, error]
