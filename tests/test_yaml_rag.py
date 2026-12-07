import datetime

import polars as pl
import pytest

import pointblank as pb
from pointblank.yaml import YAMLValidationError, YAMLValidator
from tests.test_rag import _CHUNKS, _QUERIES

_CORPUS_ARGS = {
    "chunk_id": "chunk_id",
    "metadata": ["source", "acl"],
    "min_tokens": 8,
    "updated_at": "updated_at",
    "max_age": "365 days",
}


@pytest.fixture
def files(tmp_path):
    chunks = tmp_path / "chunks.parquet"
    queries = tmp_path / "queries.parquet"
    _CHUNKS.write_parquet(chunks)
    _QUERIES.write_parquet(queries)
    return {"chunks": chunks.as_posix(), "queries": queries.as_posix()}


def _summary(validation):
    return [
        (step.assertion_type, step.n_failed, step.brief, step.eval_error)
        for step in validation.validation_info
    ]


@pytest.mark.parametrize("reference_time", ["2026-11-01", "'2026-11-01T00:00:00'"])
def test_corpus_checks_matches_python(files, reference_time):
    validation = pb.yaml_interrogate(
        f"""
        tbl: {files["chunks"]}
        steps:
          - rag.corpus_checks:
              text: text
              chunk_id: chunk_id
              metadata: [source, acl]
              min_tokens: 8
              updated_at: updated_at
              max_age: 365 days
              reference_time: {reference_time}
        """
    )

    # (an unquoted date is read by YAML as a date, and a quoted one as an ISO 8601 string)
    reference = (
        datetime.date(2026, 11, 1)
        if reference_time == "2026-11-01"
        else datetime.datetime(2026, 11, 1)
    )
    expected = (
        pb.Validate(data=_CHUNKS)
        .add_steps(pb.rag.corpus_checks("text", reference_time=reference, **_CORPUS_ARGS))
        .interrogate()
    )

    assert _summary(validation) == _summary(expected)
    assert [step.n_failed for step in validation.validation_info] == [2, 2, 1, 2, 3, 2, 1]


def test_corpus_checks_mixed_with_steps(files):
    validation = pb.yaml_interrogate(
        f"""
        tbl: {files["chunks"]}
        steps:
          - col_exists:
              columns: text
          - rag.corpus_checks:
              text: text
              near_duplicates: false
          - rows_complete
        """
    )

    assert [(step.i, step.assertion_type) for step in validation.validation_info] == [
        (1, "col_exists"),
        (2, "col_vals_regex"),
        (3, "rows_complete"),
    ]


def test_corpus_checks_cutoff_relative_to_run(files):
    # With no `reference_time:`, the cutoff is the time the config is run less `max_age:`
    before = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
    validation = pb.yaml_interrogate(
        f"""
        tbl: {files["chunks"]}
        steps:
          - rag.corpus_checks:
              text: text
              updated_at: updated_at
              max_age: 2 days
        """
    )
    after = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)

    cutoff = validation.validation_info[-1].values
    assert before - datetime.timedelta(days=2) <= cutoff <= after - datetime.timedelta(days=2)


def test_corpus_checks_shared_settings(files):
    validation = pb.yaml_interrogate(
        f"""
        tbl: {files["chunks"]}
        steps:
          - rag.corpus_checks:
              text: text
              metadata: acl
              pre: pb.where("chunk_id <> 'd-1'")
              segments: source
              thresholds:
                warning: 1
              actions:
                warning: "Check {{step}} failed"
              active: pb.has_columns("text")
        """
    )

    steps = validation.validation_info
    assert [step.assertion_type for step in steps[:2]] == ["col_vals_regex", "col_vals_regex"]
    # (the segments are those of the table after `pre=`, which leaves out the chunk of 'x')
    assert {step.segments for step in steps} == {
        ("source", "help/account"),
        ("source", "help/billing"),
        ("source", None),
    }
    assert all(step.pre is not None for step in steps)
    assert all(step.thresholds.warning == 1 for step in steps)
    assert all(step.actions.warning == ["Check {step} failed"] for step in steps)
    assert all(step.active is True and not step.eval_error for step in steps)

    # (the `pre=` filter leaves out the chunk without text, so only the whitespace one fails)
    by_segment = {step.segments: step.n_failed for step in steps[:3]}
    assert by_segment[("source", "help/account")] == 1

    inactive = pb.yaml_interrogate(
        f"""
        tbl: {files["chunks"]}
        steps:
          - rag.corpus_checks:
              text: text
              active: false
        """
    )
    assert [step.active for step in inactive.validation_info] == [False, False]


def test_eval_checks_corpus_as_path(files):
    validation = pb.yaml_interrogate(
        f"""
        tbl: {files["queries"]}
        steps:
          - rag.eval_checks:
              query: query
              gold_doc_id: doc_id
              corpus: {files["chunks"]}
              corpus_id: chunk_id
        """
    )

    expected = (
        pb.Validate(data=_QUERIES)
        .add_steps(
            pb.rag.eval_checks("query", gold_doc_id="doc_id", corpus=_CHUNKS, corpus_id="chunk_id")
        )
        .interrogate()
    )
    assert _summary(validation) == _summary(expected)
    assert [step.n_failed for step in validation.validation_info] == [1, 2, 1, 2]

    # The path is passed on as the reference table, to be loaded at interrogation
    assert validation.validation_info[-1].values["ref_table"] == files["chunks"]


def test_eval_checks_corpus_as_dataset(tmp_path):
    queries = tmp_path / "queries.csv"
    pl.DataFrame({"query": ["a question", "another one"], "f": ["high", "top"]}).write_csv(queries)

    validation = pb.yaml_interrogate(
        f"""
        tbl: {queries.as_posix()}
        steps:
          - rag.eval_checks:
              query: query
              gold_doc_id: f
              corpus: small_table
              near_duplicates: false
        """
    )

    assert [step.n_failed for step in validation.validation_info] == [0, 0, 1]
    assert isinstance(validation.validation_info[-1].values["ref_table"], pl.DataFrame)


def test_eval_checks_corpus_as_python(files):
    config = f"""
        tbl: {files["queries"]}
        steps:
          - rag.eval_checks:
              query: query
              gold_doc_id: doc_id
              corpus:
                python: |
                  pl.read_parquet("{files["chunks"]}").rename({{"chunk_id": "doc_id"}})
        """

    with pytest.raises(YAMLValidationError, match="allow_python"):
        pb.yaml_interrogate(config)

    validation = pb.yaml_interrogate(config, allow_python=True)
    assert [step.n_failed for step in validation.validation_info] == [1, 2, 1, 2]


def test_eval_checks_scorer(files):
    # A scorer written as `{<adapter>: {...}}`, as for `col_vals_scored`
    validation = pb.yaml_interrogate(
        f"""
        tbl: {files["queries"]}
        steps:
          - rag.eval_checks:
              query: query
              passage: passage
              scorer:
                text_stat:
                  stat: word_count
                  column: passage
              min_relevance: 2
        """
    )

    step = validation.validation_info[-1]
    assert step.assertion_type == "col_vals_scored"
    assert step.n_failed == 2
    assert not step.eval_error

    # And as a `python:` block
    validation = pb.yaml_interrogate(
        f"""
        tbl: {files["queries"]}
        steps:
          - rag.eval_checks:
              query: query
              near_duplicates: false
              passage: passage
              scorer:
                python: |
                  pb.scorers.from_function(
                      lambda rows: [float(len(row["passage"])) for row in rows], name="chars"
                  )
              min_relevance: 10
        """,
        allow_python=True,
    )
    assert [step.n_failed for step in validation.validation_info] == [1, 2]


@pytest.mark.parametrize(
    "step, message",
    [
        (
            "rag.corpus_checks:\n      txt: text",
            r"Unknown argument\(s\) \['txt'\] for the `rag.corpus_checks` step bundle",
        ),
        ("rag.corpus_checks:\n      chunk_id: chunk_id", "needs `text:`"),
        ("rag.corpus_checks", "needs `text:`"),
        ("rag.eval_checks:", "needs `query:`"),
        ("rag.corpus_checks: text", "Parameters for 'rag.corpus_checks' must be a dictionary"),
        (
            "rag.eval_checks:\n      query: query\n      corpus: x.csv",
            r"The steps of `rag.eval_checks` \(entry 2 of `steps:`\) couldn't be made: The "
            r"check of the gold documents \(`corpus=`\) needs `gold_doc_id=`",
        ),
        (
            "rag.corpus_checks:\n      text: text\n      updated_at: updated_at",
            r"\(entry 2 of `steps:`\) couldn't be made: .* needs `max_age=`",
        ),
        (
            "rag.eval_checks:\n      query: query\n      passage: passage\n"
            "      scorer: {gpt: {model: x}}\n      min_relevance: 1",
            "must be written as `{<adapter>: {...}}`",
        ),
        ("rag.corpus_check:\n      text: text", "rag.corpus_checks', 'rag.eval_checks'"),
    ],
)
def test_bundle_errors(files, step, message):
    config = f"""
tbl: {files["chunks"]}
steps:
  - rows_complete
  - {step}
"""
    with pytest.raises(YAMLValidationError, match=message):
        pb.yaml_interrogate(config)


def test_validate_yaml_accepts_bundles():
    pb.validate_yaml(
        """
        tbl: small_table
        steps:
          - rag.corpus_checks:
              text: b
          - rag.eval_checks:
              query: b
        """
    )


def test_parse_bundle_step():
    validator = YAMLValidator()

    method, parameters = validator._parse_validation_step(
        {
            "rag.eval_checks": {
                "query": "q",
                "passage": "p",
                "scorer": {"text_stat": {"stat": "word_count", "column": "p"}},
                "min_relevance": 1,
                "actions": {"warning": "x"},
            }
        }
    )
    assert method == "rag.eval_checks"
    assert isinstance(parameters["scorer"], pb.scorers.Scorer)
    assert isinstance(parameters["actions"], pb.Actions)

    method, parameters = validator._parse_validation_step(
        {"rag.corpus_checks": {"text": "t", "segments": ["a", ["b", "x"]]}}
    )
    assert parameters["segments"] == ["a", ("b", "x")]
