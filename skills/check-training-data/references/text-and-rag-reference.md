# Text and RAG checks reference

The text checks are validation methods (on `Validate` and `pb.Steps`)
that add ordinary steps: `col_vals_scored()` or `col_vals_regex()`
steps, listed under those names in the report, each with a brief that
says what it checks. They take `columns=` (a column or a list, with a
set of steps for each) and also `pre=`, `segments=`, `thresholds=`,
`actions=`, `brief=`, `active=`, and `dimension=`, applied to each step
they add. By default, each step's brief is generated; a string `brief=`
can include it as `"{auto}"`, and `brief=False` leaves it out. They work
in YAML like any other method (plain settings only, so no function
backends or tokenizers).

The `pb.rag` functions return a `pb.Steps` bundle, added to a
validation with `add_steps()`. They take `pre=`, `segments=`,
`thresholds=`, `actions=`, and `active=`. In YAML, each is a step entry
(`rag.corpus_checks:`, `rag.eval_checks:`); see "RAG checks in YAML"
below.

## col_vals_text_quality

```python
.col_vals_text_quality(
    columns,
    min_words=50, max_words=100_000,
    min_mean_word_length=3, max_mean_word_length=10,
    max_symbol_ratio=0.1,
    max_bullet_lines=0.9,
    max_ellipsis_lines=0.3,
    min_alpha_words=0.8,
    min_stop_words=2,
    max_repeated_lines=0.3,
    stop_words=None,
    na_pass=True,
)
```

The quality filters of the Gopher models (Rae et al., 2021), as eight
`col_vals_scored()` steps with `text_stat()` scorers:

| Step | Statistic          | Passes when                                   |
|------|--------------------|-----------------------------------------------|
| 1    | `word_count`       | between `min_words` and `max_words`           |
| 2    | `mean_word_length` | between the two bounds (characters)           |
| 3    | `symbol_ratio`     | `#` and ellipses per word <= `max_symbol_ratio` |
| 4    | `bullet_lines`     | share of lines starting with a bullet <= bound |
| 5    | `ellipsis_lines`   | share of lines ending with an ellipsis <= bound |
| 6    | `alpha_words`      | share of words with a letter >= bound         |
| 7    | `stop_words`       | distinct stop words >= `min_stop_words`       |
| 8    | `repeated_lines`   | share of lines repeating an earlier line <= bound |

Set a bound to `None` to drop its check (a two-bound check is dropped
when both are `None`). Missing values pass (`na_pass=True`), as do
texts without the words or lines a check needs (step 1 catches
those). The default stop words are `the be to of and that have with`;
set `stop_words=` for other languages.

## col_vals_no_pii

```python
.col_vals_no_pii(columns, entities=("email", "phone", "credit_card"), na_pass=True)
```

One `col_vals_regex(inverse=True)` step per column and entity. The
patterns use only portable regex features, so they run in databases
and PySpark.

| Entity        | Finds                                              |
|---------------|----------------------------------------------------|
| `email`       | Email addresses                                    |
| `phone`       | North American phone numbers (`(555) 123-4567`, `+1 555.123.4567`) |
| `credit_card` | Visa, Mastercard, Amex, Discover numbers (no checksum) |
| `ip_address`  | IPv4 addresses                                     |
| `us_ssn`      | US Social Security numbers (`123-45-6789`)         |
| `iban`        | IBANs                                              |

`entities=` can also be a dict of your own patterns by name. The
patterns find likely matches; for names and addresses, use a named
entity model through `col_vals_scored()`.

## col_vals_in_language

```python
.col_vals_in_language(
    columns,
    expected=None,            # "en" or ["en", "fr"]
    expected_column=None,     # or a column with each row's language
    min_confidence=0.5,
    backend="langid",         # "langid", "fasttext", or a function
    model=None,               # fastText model path (e.g., "lid.176.bin")
    na_pass=False,
    cache=True,
)
```

One `col_vals_scored()` step per column, with the
`pb.scorers.langid()` scorer. The
`"langid"` backend needs the `langid` package and `"fasttext"` needs
`fasttext`. A function backend takes a text and returns
`{language: probability}` or `[(language, probability), ...]`. `"en"`
matches `"en_US"`.

## col_vals_token_len

```python
.col_vals_token_len(columns, tokenizer, min_val=None, max_val=None,
                    na_pass=False, cache=True)
```

One `col_vals_scored()` step per column, with the
`pb.scorers.token_count()` scorer. For a length in characters, use
`col_vals_str_len()`.

| Tokenizer                    | Needs          |
|------------------------------|----------------|
| `"gpt2"`, `"bert-base-uncased"`, ... (Hugging Face name) | `transformers` |
| `"tiktoken:cl100k_base"`, `"tiktoken:gpt-4o"` | `tiktoken`   |
| `"whitespace"`               | nothing (counts words) |
| An object with `encode()`    | its library    |
| A function returning tokens or a count | nothing |

## rows_near_distinct

```python
.rows_near_distinct(columns, method="minhash", threshold=0.85, ngram=5, num_perm=128)
```

Texts are normalized (lower case, no punctuation, single spaces).
`method="exact"` groups texts that are then the same; `"minhash"`
groups texts whose word n-gram Jaccard similarity is at least
`threshold=`. Several columns are joined by newlines. Every row of a
group fails; `get_row_flags()` leaves one copy unflagged.

## rows_not_contaminated

```python
.rows_not_contaminated(
    columns,
    reference,                 # table, path, list of tables, dict of tables, or list of texts
    reference_columns=None,    # default: the same names as columns=
    method="ngram",            # "ngram", "exact", or "minhash"
    ngram=None,                # 13 for "ngram", 5 for "minhash"
    threshold=0.8,             # "minhash" only
    num_perm=128,
)
```

- `"ngram"`: a row fails if it shares any `ngram`-word n-gram with a
  reference text. A reference text shorter than `ngram` words matches a
  row that contains it whole.
- `"exact"`: the normalized texts are the same.
- `"minhash"`: Jaccard similarity of n-grams >= `threshold`.

Missing values pass. The first matching reference text is in a
`pb_match_` column of the extracts, and the note counts overlaps per
reference (name them with a dict). The reference is held in memory.

## col_vals_chat_format

```python
.col_vals_chat_format(
    columns,
    roles=("system", "user", "assistant"),
    alternate=True,       # no role follows itself (after a first system message)
    first_role=None,      # e.g., "user"
    last_role=None,       # e.g., "assistant"
    allow_empty=False,
    role_key="role",
    content_key="content",
    na_pass=False,
)
```

Values are lists of messages (Polars list of structs, pandas list of
dicts) or JSON text, either a list or an object with `"messages"`. A
system message may only be first.

## pb.rag.corpus_checks

```python
pb.rag.corpus_checks(
    text,
    chunk_id=None,
    metadata=None,             # column or list, e.g. ["source", "acl"]
    min_tokens=None, max_tokens=None, tokenizer="whitespace",
    near_duplicates=True,      # or a threshold
    updated_at=None, max_age=None,   # "365 days", "2 weeks", or timedelta
    reference_time=None,       # default: when the steps are made (UTC)
)
```

| Step               | With                         | Method                 |
|--------------------|------------------------------|------------------------|
| Chunk has text     | always                       | `col_vals_not_blank`   |
| Ids are unique     | `chunk_id=`                  | `rows_distinct`        |
| Metadata present   | `metadata=` (one step each)  | `col_vals_not_null`    |
| Token length       | `min_tokens=` or `max_tokens=` | `col_vals_token_len`   |
| No near duplicates | `near_duplicates=True`       | `rows_near_distinct`   |
| Fresh enough       | `updated_at=` and `max_age=` | `col_vals_ge`          |

The freshness cutoff is fixed when the steps are made, so pass
`reference_time=` for reproducible results.

## pb.rag.eval_checks

```python
pb.rag.eval_checks(
    query,
    gold_doc_id=None,
    corpus=None, corpus_id=None,     # corpus_id defaults to gold_doc_id's name
    passage=None, scorer=None, min_relevance=None,
    near_duplicates=True,
)
```

| Step                      | With                                  | Method              |
|---------------------------|---------------------------------------|---------------------|
| Query has text            | always                                | `col_vals_not_blank` |
| No near-duplicate queries | `near_duplicates=True`                | `rows_near_distinct` |
| Has a gold document       | `gold_doc_id=`                        | `col_vals_not_null` |
| Gold document in corpus   | `corpus=`                             | `col_vals_in_table` |
| Passage is relevant       | `passage=`, `scorer=`, `min_relevance=` | `col_vals_scored` |

A relevance scorer gets the query and the passage, e.g.
`pb.scorers.reranker(provider="cohere")`.

## RAG checks in YAML

A `rag.corpus_checks:` or `rag.eval_checks:` entry of `steps:` takes the
function's arguments by name and expands in place into the same steps
(the first argument is `text:` or `query:`):

```yaml
tbl: questions.csv
steps:
  - rag.eval_checks:
      query: question
      gold_doc_id: chunk_id
      corpus: chunks.parquet      # a file, a connection string, a dataset
                                  # name, or a python: block
      passage: passage
      scorer:                     # as for col_vals_scored
        reranker:
          provider: sentence-transformers
      min_relevance: 0.2
  - col_vals_in_set:              # ordinary steps can follow
      columns: lang
      set: [en, fr]
```

- Without `reference_time:`, the freshness cutoff of `rag.corpus_checks`
  is the time of each run less `max_age:`. Give `reference_time:` (a
  date, a timestamp, or a quoted ISO string) for a fixed cutoff.
- Unknown arguments and the function's own argument errors (e.g.,
  `corpus:` without `gold_doc_id:`) raise `YAMLValidationError`.
- `yaml_to_python()` writes `.add_steps(pb.rag.<bundle>(...))`;
  `to_yaml()` writes the expanded steps (freshness as `col_vals_ge` with
  the cutoff as a fixed value).
- Bundles work in Hydra check collections and with `pb run`, and
  `hydra_steps()` expands them. They're an error in contracts and
  pipelines, which list their steps one by one.
