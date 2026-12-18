# Coded Missing Values

Validation of survey answers that code their missing values:

*\[Rich HTML output --- view on the documentation site\]*

`<br>`{=html}
`<p style="text-transform: uppercase;">`{=html}Report for *Step 2*, where the ages are real or coded:`</p>`{=html}

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb
import polars as pl

survey = pl.DataFrame(
    {
        "respondent": list(range(1, 11)),
        "age": [34, -98, 41, None, 29, -99, 55, -95, 38, 132],
        "income": [52000, -99, 61000, -98, -98, 48000, -98, -97, 75000, 39000],
    }
)

# The codes that stand for a missing value, each with its reason
codes = pb.MissingSpec(
    reasons={-99: "not_asked", -98: "refused", -97: "dont_know"},
    categories={"nonresponse": ["refused", "dont_know"]},
)

validation = (
    pb.Validate(data=survey, tbl_name="survey", label="Survey answers")
    .col_missing_coded(columns="age", missing=codes)                # STEP 1: a null with no reason
    .col_missing_only_coded(                                        # STEP 2: code -95, age 132
        columns="age", missing=codes, min_val=0, max_val=120
    )
    .col_vals_ge(columns="income", value=0, missing=codes)          # STEP 3: the codes are skipped
    .col_pct_missing(columns="income", missing=codes, max_pct=0.5)  # STEP 4: 50%, at the limit
    .col_pct_missing(                                               # STEP 5: 40% didn't answer
        columns="income", missing=codes, category="nonresponse", max_pct=0.25
    )
    .interrogate()
)
```

```python
validation.get_step_report(i=2)
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
