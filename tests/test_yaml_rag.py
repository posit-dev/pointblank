import datetime
import sys
import types

import polars as pl
import pytest
import yaml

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

# The data of the RAG guide (`10-rag-checks.qmd`)
_GUIDE_CHUNKS = pl.DataFrame(
    {
        "chunk_id": ["acct-1", "acct-2", "bill-1", "bill-2", "bill-2", "ship-1", "hol-1"],
        "text": [
            "To reset your password, open Settings, choose Security, and select Reset password.",
            "Two-step verification can be turned on from the Security page of your Settings.",
            "Invoices can be downloaded as PDF files from the Billing page of your account.",
            "Invoices can be downloaded as PDF files from the Billing page of your account!",
            "Refunds are paid to the card used for the order within five working days.",
            " ",
            "Our offices are closed on public holidays.",
        ],
        "source": ["help/account"] * 2 + ["help/billing"] * 3 + ["help/shipping", None],
        "acl": ["all", "all", "finance", "finance", "finance", "all", None],
        "updated_at": [datetime.date(2026, 9, 14)] * 6 + [datetime.date(2022, 12, 1)],
    }
)

_GUIDE_QUESTIONS = pl.DataFrame(
    {
        "question": [
            "How do I reset my password?",
            "Where can I download an invoice?",
            "how do I reset my password",
            "When are refunds paid?",
        ],
        "chunk_id": ["acct-1", "bill-1", "acct-1", "bill-9"],
    }
)


@pytest.fixture
def files(tmp_path):
    chunks = tmp_path / "chunks.parquet"
    queries = tmp_path / "queries.parquet"
    _CHUNKS.write_parquet(chunks)
    _QUERIES.write_parquet(queries)
    return {"chunks": chunks.as_posix(), "queries": queries.as_posix()}


def _summary(validation):
    return [
        (step.assertion_type, step.segments, step.n_failed, step.brief, step.eval_error)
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
        (2, "col_vals_not_blank"),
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


def test_corpus_checks_actions_that_cannot_run(files):
    # A number isn't run as an action, so it's an error (as for a single step)
    with pytest.raises(YAMLValidationError, match="The 'actions' of the `rag.corpus_checks`"):
        pb.yaml_interrogate(
            f"""
            tbl: {files["chunks"]}
            steps:
              - rag.corpus_checks:
                  text: text
                  actions:
                    warning: 5
            """
        )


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
    assert [step.assertion_type for step in steps[:2]] == [
        "col_vals_not_blank",
        "col_vals_not_blank",
    ]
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
        (
            "rag.eval_checks:\n      query: query\n      passage: passage",
            r"needs `passage=`, `scorer=`, and `min_relevance=`",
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


def test_guide_examples(tmp_path):
    chunks = tmp_path / "chunks.parquet"
    questions = tmp_path / "questions.parquet"
    _GUIDE_CHUNKS.write_parquet(chunks)
    _GUIDE_QUESTIONS.write_parquet(questions)

    corpus = pb.yaml_interrogate(
        f"""
        tbl: {chunks.as_posix()}
        tbl_name: chunks
        steps:
          - rag.corpus_checks:
              text: text
              chunk_id: chunk_id
              metadata: [source, acl]
              min_tokens: 5
              updated_at: updated_at
              max_age: 104 weeks
              reference_time: 2026-11-01
        """
    )
    expected = (
        pb.Validate(data=_GUIDE_CHUNKS, tbl_name="chunks")
        .add_steps(
            pb.rag.corpus_checks(
                "text",
                chunk_id="chunk_id",
                metadata=["source", "acl"],
                min_tokens=5,
                updated_at="updated_at",
                max_age="104 weeks",
                reference_time=datetime.date(2026, 11, 1),
            )
        )
        .interrogate()
    )
    assert _summary(corpus) == _summary(expected)
    assert [step.n_failed for step in corpus.validation_info] == [1, 2, 1, 1, 1, 2, 1]

    evaluation = pb.yaml_interrogate(
        f"""
        tbl: {questions.as_posix()}
        tbl_name: questions
        steps:
          - rag.eval_checks:
              query: question
              gold_doc_id: chunk_id
              corpus: {chunks.as_posix()}
        """
    )
    expected = (
        pb.Validate(data=_GUIDE_QUESTIONS, tbl_name="questions")
        .add_steps(pb.rag.eval_checks("question", gold_doc_id="chunk_id", corpus=_GUIDE_CHUNKS))
        .interrogate()
    )
    assert _summary(evaluation) == _summary(expected)
    assert [step.n_failed for step in evaluation.validation_info] == [0, 2, 0, 1]


def test_eval_checks_reranker(files, monkeypatch):
    # A stand-in for the model of a reranker, whose score is how much longer the passage is
    class CrossEncoder:
        def __init__(self, name):
            self.name = name

        def predict(self, pairs):
            return [float(len(passage) - len(query)) for query, passage in pairs]

    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = CrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)

    validation = pb.yaml_interrogate(
        f"""
        tbl: {files["queries"]}
        steps:
          - rag.eval_checks:
              query: query
              near_duplicates: false
              passage: passage
              scorer:
                reranker:
                  provider: sentence-transformers
              min_relevance: 0
        """
    )

    step = validation.validation_info[-1]
    assert step.assertion_type == "col_vals_scored"
    assert (step.n_passed, step.n_failed) == (2, 2)
    written = yaml.safe_load(validation.to_yaml())["steps"][-1]["col_vals_scored"]
    assert written["scorer"] == {"reranker": {"provider": "sentence-transformers"}}


@pytest.mark.parametrize(
    "table, step",
    [
        (
            "chunks",
            """
          - rag.corpus_checks:
              text: text
              chunk_id: chunk_id
              metadata: [source, acl]
              min_tokens: 8
              updated_at: updated_at
              max_age: 365 days
              reference_time: 2026-11-01
              segments: source
              thresholds:
                warning: 1
            """,
        ),
        (
            "queries",
            """
          - rag.eval_checks:
              query: query
              gold_doc_id: doc_id
              corpus: {chunks}
              corpus_id: chunk_id
              passage: passage
              scorer:
                text_stat:
                  stat: word_count
                  column: passage
              min_relevance: 2
            """,
        ),
    ],
)
def test_to_yaml_writes_the_steps_of_a_bundle(files, table, step):
    config = f"tbl: {files[table]}\nsteps:{step.format(chunks=files['chunks'])}"
    validation = pb.yaml_interrogate(config)

    # The YAML has the steps that the bundle made, which give the same validation
    written = validation.to_yaml()
    assert "rag." not in written
    again = pb.yaml_interrogate(written, set_tbl=files[table])

    assert _summary(again) == _summary(validation)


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


def _run_code(code):
    # Run the code from `yaml_to_python()` and get the validation it makes
    lines = code.removeprefix("```python\n").removesuffix("\n```").splitlines()
    lines[lines.index("(")] = "validation = ("
    namespace = {}
    exec("\n".join(lines), namespace)
    return namespace["validation"]


def test_yaml_to_python_corpus_checks(files):
    config = f"""
        tbl: {files["chunks"]}
        steps:
          - col_exists:
              columns: text
          - rag.corpus_checks:
              text: text
              chunk_id: chunk_id
              metadata: [source, acl]
              min_tokens: 8
              updated_at: updated_at
              max_age: 365 days
              reference_time: 2026-11-01
              pre: pb.where("chunk_id <> 'd-1'")
              segments: [[source, help/billing]]
              thresholds:
                warning: 1
              actions:
                warning: "Step {{step}} failed"
              active: pb.has_columns("text")
        """
    code = pb.yaml_to_python(config)

    assert code == (
        "```python\n"
        "import datetime\n"
        "\n"
        "import pointblank as pb\n"
        "\n"
        "(\n"
        f'    pb.Validate(data="{files["chunks"]}")\n'
        '    .col_exists(columns="text")\n'
        "    .add_steps(\n"
        "        pb.rag.corpus_checks(\n"
        '            "text",\n'
        '            chunk_id="chunk_id",\n'
        '            metadata=["source", "acl"],\n'
        "            min_tokens=8,\n"
        '            updated_at="updated_at",\n'
        '            max_age="365 days",\n'
        "            reference_time=datetime.date(2026, 11, 1),\n"
        "            pre=pb.where(\"chunk_id <> 'd-1'\"),\n"
        '            segments=[("source", "help/billing")],\n'
        "            thresholds=pb.Thresholds(warning=1),\n"
        '            actions=pb.Actions(warning="Step {step} failed"),\n'
        '            active=pb.has_columns("text"),\n'
        "        )\n"
        "    )\n"
        "    .interrogate()\n"
        ")\n"
        "```"
    )
    assert _summary(_run_code(code)) == _summary(pb.yaml_interrogate(config))


def test_yaml_to_python_eval_checks(files):
    config = f"""
        tbl: {files["queries"]}
        steps:
          - rag.eval_checks:
              query: query
              gold_doc_id: doc_id
              corpus: {files["chunks"]}
              corpus_id: chunk_id
              passage: passage
              scorer:
                text_stat:
                  stat: word_count
                  column: passage
              min_relevance: 2
              near_duplicates: 0.9
        """
    code = pb.yaml_to_python(config)

    assert f'            corpus="{files["chunks"]}",\n' in code
    assert '            scorer=pb.scorers.text_stat(stat="word_count", column="passage"),\n' in code
    assert "            near_duplicates=0.9,\n" in code
    assert _summary(_run_code(code)) == _summary(pb.yaml_interrogate(config))


def test_yaml_to_python_corpus_as_dataset():
    code = pb.yaml_to_python(
        """
        tbl: small_table
        df_library: pandas
        steps:
          - rag.eval_checks:
              query: b
              gold_doc_id: f
              corpus: small_table
        """
    )

    assert '            corpus=pb.load_dataset("small_table", tbl_type="pandas"),\n' in code
    # (two of the values of `b` are near duplicates)
    assert [step.n_failed for step in _run_code(code).validation_info] == [0, 2, 0, 0]


def test_yaml_to_python_keeps_python_code():
    # Python code is written into the code as it is, without being run (or allowed)
    code = pb.yaml_to_python(
        """
        tbl: small_table
        steps:
          - rag.eval_checks:
              query: b
              gold_doc_id: f
              corpus:
                python: pl.read_parquet("corpus.parquet")
              passage: b
              scorer:
                python: my_scorer
              min_relevance: 0.5
              actions:
                critical:
                  python: |
                    lambda: print("failed")
                highest_only: false
        """
    )

    assert "import polars as pl\n" in code
    assert '            corpus=pl.read_parquet("corpus.parquet"),\n' in code
    assert "            scorer=my_scorer,\n" in code
    assert (
        '            actions=pb.Actions(critical=lambda: print("failed"), highest_only=False),\n'
        in code
    )


def test_run_command_with_bundles(files, tmp_path):
    from click.testing import CliRunner

    from pointblank.cli import run

    config = tmp_path / "rag.yaml"
    config.write_text(
        f"tbl: {files['queries']}\n"
        "steps:\n"
        "  - rag.eval_checks:\n"
        "      query: query\n"
        "      gold_doc_id: doc_id\n"
        f"      corpus: {files['chunks']}\n"
        "      corpus_id: chunk_id\n"
    )

    result = CliRunner().invoke(run, [str(config)])
    assert result.exit_code == 0, result.output
    assert "col_va" in result.output

    # One of the gold documents isn't in the corpus
    result = CliRunner().invoke(run, [str(config), "--fail-on", "any"])
    assert result.exit_code == 1, result.output


def test_contract_with_a_bundle():
    with pytest.raises(ValueError, match="index 1 is the `rag.eval_checks` step bundle"):
        pb.Contract.from_dict(
            {
                "name": "questions",
                "steps": [{"rows_complete": None}, {"rag.eval_checks": {"query": "q"}}],
            }
        )
