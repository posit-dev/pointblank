# Data Cards

Validation of a dataset of questions to a support team:

*\[Rich HTML output --- view on the documentation site\]*

`<br>`{=html}
`<p style="text-transform: uppercase;">`{=html}The data card for the dataset (the README of a Hugging Face dataset):`</p>`{=html}

```
---
pretty_name: support_questions
license: cc-by-4.0
language:
- en
- de
size_categories:
- n<1K
---

# Dataset Card for support_questions

Questions that customers asked the support team, labeled by topic.

## Dataset Details

- **Curated by:** Support Analytics
- **Language(s):** en, de
- **License:** cc-by-4.0
- **Version:** 2026.12

## Uses

The data is used by: Help Center Search, Support Assistant.

## Dataset Structure

The data has 10 rows and 4 columns.

| Column | Type | Missing | Description |
|---|---|---|---|
| `question_id` | Int64 | 0 |  |
| `lang` | String | 0 | The language of the question. |
| `question` | String | 2 (20.0%) |  |
| `topic` | String | 0 | The topic that the support team gave the question. |

## Data Quality

The data was validated with Pointblank 0.1.dev1+g6ef9ed235 on 2026-12-26: 1 of 4 checks passed for every row (or other test unit).

The health score (the share of the test units that passed, from 0 to 100) is **80.0**.

| Dimension | Score |
|---|---|
| Completeness | 80.0 |
| Validity | 100.0 |
| Uniqueness | 60.0 |

### Scores by `lang`

The scores of the checks of each value of `lang` (the steps segmented by it).

| `lang` | Health | Completeness |
|---|---|---|
| de | 75.0 | 75.0 |
| en | 83.3 | 83.3 |

### Validation Steps

| Step | Check | Columns | Passed | Status |
|---|---|---|---|---|
| 1 | Expect that all values in `question` should not be Null, for the rows where `lang` is `de`. | question | 3 of 4 (75.0%) | failed |
| 2 | Expect that all values in `question` should not be Null, for the rows where `lang` is `en`. | question | 5 of 6 (83.3%) | failed |
| 3 | Expect that values in `topic` should be in the set of `account`, `billing`, `team`, and 1 more. | topic | 10 of 10 (100.0%) | passed |
| 4 | Expect entirely distinct rows across `question`. | question | 6 of 10 (60.0%) | failed |

## Dataset Creation

### Source Data

The support inbox, from January to November 2026, with personal details removed.

## Bias, Risks, and Limitations

The validation found problems in 3 of 4 checks (see *Data Quality*): 1 test unit failed step 1, 1 failed step 2, and 4 failed step 4.

## Citation

[More Information Needed]

## Dataset Card Contact

Support Analytics

*This card was made with [Pointblank](https://posit-dev.github.io/pointblank/) 0.1.dev1+g6ef9ed235.*
```

```python
import pointblank as pb
import polars as pl

questions = pl.DataFrame(
    {
        "question_id": list(range(1, 11)),
        "lang": ["en", "en", "en", "en", "en", "en", "de", "de", "de", "de"],
        "question": [
            "How do I reset my password?",
            "Can I pay by bank transfer?",
            "Where can I download my invoices?",
            None,
            "How do I add a team member?",
            "How do I add a team member?",
            "Wie setze ich mein Passwort zurück?",
            "Kann ich per Überweisung bezahlen?",
            None,
            "Wie lange werden meine Daten gespeichert?",
        ],
        "topic": [
            "account", "billing", "billing", "account", "team",
            "team", "account", "billing", "privacy", "privacy",
        ],
    }
)

topics = ["account", "billing", "team", "privacy"]

validation = (
    pb.Validate(
        data=questions,
        tbl_name="support_questions",
        label="Support questions",
        owner="Support Analytics",                              # the card's contact
        consumers=["Help Center Search", "Support Assistant"],  # and uses
        version="2026.12",
    )
    .col_vals_not_null(columns="question", segments="lang")  # STEPS 1-2: for each language
    .col_vals_in_set(columns="topic", set=topics)            # STEP 3: known topics
    .rows_distinct(columns_subset="question")                # STEP 4: no repeats
    .interrogate()
)
```

```python
card = validation.to_data_card(
    description="Questions that customers asked the support team, labeled by topic.",
    license="cc-by-4.0",
    language=["en", "de"],
    source="The support inbox, from January to November 2026, with personal details removed.",
    column_descriptions={
        "lang": "The language of the question.",
        "topic": "The topic that the support team gave the question.",
    },
    by="lang",
)

print(card)
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
