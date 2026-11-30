# Quality Dimensions & Scoring

Beyond knowing *which* validation steps passed or failed, it's often useful to understand data quality along broad, well-understood **dimensions** (completeness, validity, uniqueness, and so on) and to roll everything up into a single **health score** that a governance stakeholder can track over time.

Pointblank does this automatically. Every validation step is tagged with a data quality dimension (inferred from what the step checks), and after interrogation you can obtain per-dimension scores and an overall health score. Nothing about how checks *run* changes; this is a labeling and aggregation layer over results you already have.

## The Six Dimensions

Each validation step belongs to one of six data quality dimensions:

| Dimension | What it measures | Example methods |
|----|----|----|
| **Completeness** | Presence of required values | [col_vals_not_null()](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null), [col_pct_null()](../../reference/Validate.col_pct_null.md#pointblank.Validate.col_pct_null), [rows_complete()](../../reference/Validate.rows_complete.md#pointblank.Validate.rows_complete) |
| **Validity** | Values conform to rules, ranges, formats, or schema | [col_vals_gt()](../../reference/Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt), [col_vals_regex()](../../reference/Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex), [col_vals_in_set()](../../reference/Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set), [col_schema_match()](../../reference/Validate.col_schema_match.md#pointblank.Validate.col_schema_match) |
| **Uniqueness** | Absence of duplicate rows | [rows_distinct()](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct) |
| **Consistency** | Internal agreement across columns, rows, or tables | [conjointly()](../../reference/Validate.conjointly.md#pointblank.Validate.conjointly), [col_missing_consistent()](../../reference/Validate.col_missing_consistent.md#pointblank.Validate.col_missing_consistent), [col_vals_in_table()](../../reference/Validate.col_vals_in_table.md#pointblank.Validate.col_vals_in_table), [tbl_match()](../../reference/Validate.tbl_match.md#pointblank.Validate.tbl_match) |
| **Timeliness** | Data recency / freshness | [data_freshness()](../../reference/Validate.data_freshness.md#pointblank.Validate.data_freshness) |
| **Volume** | Expected row and column counts | [row_count_match()](../../reference/Validate.row_count_match.md#pointblank.Validate.row_count_match), [col_count_match()](../../reference/Validate.col_count_match.md#pointblank.Validate.col_count_match) |

The dimension for each step is inferred from its assertion type, so existing validations gain dimensions with no changes on your part.

## Dimensions in the Validation Report

The dimension display in the validation report is **opt-in**: pass `incl_dimensions=True` to [`get_tabular_report()`](../../reference/Validate.get_tabular_report.md#pointblank.Validate.get_tabular_report) (or set it globally with `pb.config(report_incl_dimensions=True)`). Consider a validation of some sales data that touches several dimensions:

``` python
import pointblank as pb
import polars as pl

sales = pl.DataFrame({
    "order_id": [1, 2, 3, 4, 5, 6, 7, 8, 8, 10],   # one duplicate (8)
    "amount":   [120.0, -5.0, 47.5, 0.0, 30.0, 155.0, 175.0, 95.0, 205.0, None],
    "email":    ["a@ex.com", "invalid", "c@ex.com", "d@ex.com", "nope",
                 "f@ex.com", "g@ex.com", "h@ex.com", "i@ex.com", "j@ex.com"],
    "status":   ["paid", "paid", "refund", "paid", "pending",
                 "paid", "paid", "refund", "paid", "paid"],
})

validation = (
    pb.Validate(data=sales, tbl_name="sales", label="Sales data quality")
    .col_vals_not_null(columns="amount")                                # Completeness
    .col_vals_gt(columns="amount", value=0)                             # Validity
    .col_vals_regex(columns="email", pattern=r"^[^@]+@[^@]+\.[^@]+$")   # Validity
    .col_vals_in_set(columns="status", set=["paid", "refund", "pending"])  # Validity
    .rows_distinct(columns_subset=["order_id"])                         # Uniqueness
    .row_count_match(count=10)                                          # Volume
    .interrogate()
)

validation.get_tabular_report(incl_dimensions=True)
```

[TABLE]

Two things in the report now relate to dimensions:

- **A dimension badge on each step number.** Each step's number carries a small, color-coded two-letter badge in its top-left corner (`CM` completeness, `VA` validity, `UQ` uniqueness, `CS` consistency, `TM` timeliness, `VO` volume). Hover over a badge to see the full dimension name. The badge is compact by design, so it doesn't widen the report.
- **A health-score summary in the footer.** Below the table you'll find the overall **Health Score** followed by a per-dimension breakdown, with each dimension's color reinforcing the badges above.

The scores themselves (below) are always available programmatically, whether or not the display is enabled.

## Overriding a Step's Dimension

Automatic inference covers the common cases, but you can set a dimension explicitly with the `dimension=` parameter on any validation method. This is useful for multi-faceted checks. For example, treating a particular range check as a *consistency* rule rather than plain validity:

``` python
validation_override = (
    pb.Validate(data=sales, tbl_name="sales")
    .col_vals_gt(columns="amount", value=0, dimension="consistency")
    .interrogate()
)

validation_override.get_dimension_scores()
```

    {'consistency': 70.0}

You can also remap dimensions globally (for every step of a given type) with `config()`:

``` python
pb.config(dimension_map={"col_vals_gt": "consistency"})

# Now `col_vals_gt` steps are categorized as "consistency" everywhere
remapped = (
    pb.Validate(data=sales)
    .col_vals_gt(columns="amount", value=0)
    .interrogate()
)
print(remapped.validation_info[0].dimension)

pb.config()  # reset back to defaults
```

    consistency

    PointblankConfig(report_incl_header=True, report_incl_footer=True, report_incl_footer_timings=True, report_incl_footer_notes=True, report_incl_dimensions=False, preview_incl_header=True, dimension_map=None, dimension_weights=None, dimension_thresholds=None)

An explicit `dimension=` on a step always takes precedence over the global map.

## Health Scores

After interrogation, two methods surface the scores:

``` python
validation.get_dimension_scores()
```

    {'completeness': 90.0, 'validity': 83.33, 'uniqueness': 80.0, 'volume': 100.0}

``` python
validation.get_health_score()
```

    84.31

Scores are **test-unit weighted**: a dimension's score is the total number of passing test units divided by the total number of test units across its steps, expressed as a percentage. The overall health score is the same calculation across every step. Because it's weighted by test units (not by step count), the score reflects data volume. A failing check over a large table pulls the score down more than one over a small table.

> **Note**
>
> Only steps that produced a pass/fail result contribute to scoring. Steps that haven't been interrogated, inactive steps (`active=False`), and steps that could not be evaluated (for example, a check that references a nonexistent column) are all excluded, so a broken check doesn't distort the score.

### Weighting Dimensions

Some organizations consider certain dimensions more critical than others. Provide per-dimension weights with `config(dimension_weights=...)` to scale each dimension's contribution to the overall score (a dimension not listed keeps a weight of `1.0`):

``` python
pb.config(dimension_weights={"completeness": 3.0})

validation_weighted = (
    pb.Validate(data=sales)
    .col_vals_not_null(columns="amount")   # Completeness, weighted 3x
    .col_vals_gt(columns="amount", value=0)  # Validity
    .interrogate()
)
print(validation_weighted.get_health_score())

pb.config()  # reset back to defaults
```

    85.0

    PointblankConfig(report_incl_header=True, report_incl_footer=True, report_incl_footer_timings=True, report_incl_footer_notes=True, report_incl_dimensions=False, preview_incl_header=True, dimension_map=None, dimension_weights=None, dimension_thresholds=None)

## The Scorecard

For a compact, standalone summary (well suited to dashboards or an executive overview) use [`get_scorecard()`](../../reference/Validate.get_scorecard.md#pointblank.Validate.get_scorecard). It shows the overall health score prominently along with a per-dimension breakdown (a color-coded bar, the score, and passing/total test units):

``` python
validation.get_scorecard()
```

| Dimension Scores -- `sales` |        |         |
|----------------------------|--------|---------|
| Health Score: 84%          |        |         |
| DIMENSION                  | SCORE  | UNITS   |
| Completeness               | 90%    | 9 / 10  |
| Validity                   | 83.33% | 25 / 30 |
| Uniqueness                 | 80%    | 8 / 10  |
| Volume                     | 100%   | 1 / 1   |

The scorecard is a [Great Tables](https://github.com/posit-dev/great-tables) object, so you can display it directly, export it to HTML with `.as_raw_html()`, or save it to an image file with `.gtsave()`.

## Enforcing Minimum Scores

In automated pipelines and CI you often want to *fail the run* when a dimension slips below an acceptable level. Call [`assert_dimension_scores()`](../../reference/Validate.assert_dimension_scores.md#pointblank.Validate.assert_dimension_scores) with per-dimension minimums; it raises an `AssertionError` if any dimension is below its minimum (here, uniqueness is `80%`):

``` python
try:
    validation.assert_dimension_scores(thresholds={"uniqueness": 95})
except AssertionError as e:
    print(e)
```

    Dimension health score(s) below the required minimum: uniqueness (80% < 95%)

Dimensions present in the thresholds but absent from the validation are ignored, and a call where every dimension meets its minimum simply returns without raising. You can also set the minimums globally with `config(dimension_thresholds=...)`, and then call the method without arguments:

``` python
pb.config(dimension_thresholds={"completeness": 95})

try:
    validation.assert_dimension_scores()
except AssertionError as e:
    print(e)

pb.config()  # reset back to defaults
```

    Dimension health score(s) below the required minimum: completeness (90% < 95%)

    PointblankConfig(report_incl_header=True, report_incl_footer=True, report_incl_footer_timings=True, report_incl_footer_notes=True, report_incl_dimensions=False, preview_incl_header=True, dimension_map=None, dimension_weights=None, dimension_thresholds=None)

## Scores by Segment

A single score for a table can hide a part of it that's much worse than the rest: one region, one source, or one language of a corpus. When steps are [segmented](../validation-plan/segmentation.md) by a column, `by=` gives the scores of each of its values. Here, the checks are segmented by the status of the order:

``` python
by_status = (
    pb.Validate(data=sales, tbl_name="sales")
    .col_vals_not_null(columns="amount", segments="status")
    .col_vals_gt(columns="amount", value=0, segments="status")
    .col_vals_regex(columns="email", pattern=r"^[^@]+@[^@]+\.[^@]+$", segments="status")
    .interrogate()
)

by_status.get_dimension_scores(by="status")
```

    {'paid': {'completeness': 85.71, 'validity': 71.43},
     'pending': {'completeness': 100.0, 'validity': 50.0},
     'refund': {'completeness': 100.0, 'validity': 100.0}}

``` python
by_status.get_health_score(by="status")
```

    {'paid': 76.19, 'pending': 66.67, 'refund': 100.0}

The scores of each segment come from the steps segmented by that column only, since a step that isn't segmented checks the whole table. The scorecard has a row for each segment, with its health score and a pill for the score of each dimension:

``` python
by_status.get_scorecard(by="status")
```

| Dimension Scores -- `sales` |  |  |  |
|----|----|----|----|
| Health Score: 80% |  |  |  |
| status | HEALTH SCORE | DIMENSION | UNITS |
| paid | 76% | Completeness 86%Validity 71% | 16 / 21 |
| pending | 67% | Completeness 100%Validity 50% | 2 / 3 |
| refund | 100% | Completeness 100%Validity 100% | 6 / 6 |

And [assert_dimension_scores()](../../reference/Validate.assert_dimension_scores.md#pointblank.Validate.assert_dimension_scores) checks the minimums in every segment, so that a pipeline fails when any segment falls short (here, the paid and the pending orders):

``` python
try:
    by_status.assert_dimension_scores(thresholds={"validity": 75}, by="status")
except AssertionError as e:
    print(e)
```

    Dimension health score(s) below the required minimum: validity in status='paid' (71.43% < 75%), validity in status='pending' (50% < 75%)

## Scores over Time

A score means the most next to its earlier values: 97% validity is fine for a table that's always there, and a problem for one that's usually at 99.9%. With the runs of a validation in a [`MultiValidate`](../../reference/MultiValidate.md#pointblank.MultiValidate) object (see [Multiple Validations](multiple-validations.md)), the scores of every run can be compared. Here are five nightly runs of the checks on `sales`, where refunds started to be recorded as negative amounts on the last night:

``` python
def sales_on(night, n_missing, n_negative):
    nightly = pl.DataFrame({
        "order_id": range(1000),
        "amount": (
            [None] * n_missing + [-5.0] * n_negative + [50.0] * (1000 - n_missing - n_negative)
        ),
        "email": ["a@ex.com"] * 1000,
    })
    return (
        pb.Validate(data=nightly, tbl_name="sales", label=f"Night {night}")
        .col_vals_not_null(columns="amount")
        .col_vals_gt(columns="amount", value=0)
        .col_vals_regex(columns="email", pattern=r"^[^@]+@[^@]+\.[^@]+$")
        .rows_distinct(columns_subset=["order_id"])
        .interrogate()
    )

nights = pb.MultiValidate(
    sales_on(1, 4, 1), sales_on(2, 6, 0), sales_on(3, 3, 2), sales_on(4, 5, 1), sales_on(5, 4, 46)
)
```

The scorecard of a [MultiValidate](../../reference/MultiValidate.md#pointblank.MultiValidate) object has the scores of the latest run, a trend of each dimension over the runs, and the change from the run before:

``` python
nights.get_scorecard()
```

| Dimension Scores -- `sales` |  |  |  |  |
|----|----|----|----|----|
| Health Score: 98.65%2026-11-23 02:00:00 UTC - 2026-11-27 02:00:00 UTC |  |  |  |  |
| DIMENSION | SCORE | TREND | CHANGE | UNITS |
| Completeness | 99.6% | ![](data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iOTYiIGhlaWdodD0iMzAiIHZpZXdib3g9IjAgMCA5NiAzMCIgc3R5bGU9ImRpc3BsYXk6IGJsb2NrOyBtYXJnaW46IDAgYXV0bzsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48bGluZSB4MT0iNCIgeTE9IjI2LjAiIHgyPSI5MiIgeTI9IjI2LjAiIHN0cm9rZT0iI0U2RTZFNiIgc3Ryb2tlLXdpZHRoPSIxIiBzdHJva2UtZGFzaGFycmF5PSIyIDIiPjwvbGluZT48bGluZSB4MT0iNCIgeTE9IjQuMCIgeDI9IjkyIiB5Mj0iNC4wIiBzdHJva2U9IiNFNkU2RTYiIHN0cm9rZS13aWR0aD0iMSIgc3Ryb2tlLWRhc2hhcnJheT0iMiAyIj48L2xpbmU+PHBvbHlsaW5lIHBvaW50cz0iNC4wLDQuOSAyNi4wLDUuMyA0OC4wLDQuNyA3MC4wLDUuMSA5Mi4wLDQuOSIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjQjBCMEIwIiBzdHJva2Utd2lkdGg9IjEuMiIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI+PC9wb2x5bGluZT48Y2lyY2xlIGN4PSI0LjAiIGN5PSI0LjkiIHI9IjIuNCIgZmlsbD0iIzNDNkU5QSIgc3Ryb2tlPSIjM0M2RTlBIiBzdHJva2Utd2lkdGg9IjAuNiI+PC9jaXJjbGU+PGNpcmNsZSBjeD0iMjYuMCIgY3k9IjUuMyIgcj0iMi40IiBmaWxsPSIjM0M2RTlBIiBzdHJva2U9IiMzQzZFOUEiIHN0cm9rZS13aWR0aD0iMC42Ij48L2NpcmNsZT48Y2lyY2xlIGN4PSI0OC4wIiBjeT0iNC43IiByPSIyLjQiIGZpbGw9IiMzQzZFOUEiIHN0cm9rZT0iIzNDNkU5QSIgc3Ryb2tlLXdpZHRoPSIwLjYiPjwvY2lyY2xlPjxjaXJjbGUgY3g9IjcwLjAiIGN5PSI1LjEiIHI9IjIuNCIgZmlsbD0iIzNDNkU5QSIgc3Ryb2tlPSIjM0M2RTlBIiBzdHJva2Utd2lkdGg9IjAuNiI+PC9jaXJjbGU+PGNpcmNsZSBjeD0iOTIuMCIgY3k9IjQuOSIgcj0iMi40IiBmaWxsPSIjM0M2RTlBIiBzdHJva2U9IiMzQzZFOUEiIHN0cm9rZS13aWR0aD0iMC42Ij48L2NpcmNsZT48L3N2Zz4=) | ▲ 0.1 | 996 / 1000 |
| Validity | 97.5% | ![](data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iOTYiIGhlaWdodD0iMzAiIHZpZXdib3g9IjAgMCA5NiAzMCIgc3R5bGU9ImRpc3BsYXk6IGJsb2NrOyBtYXJnaW46IDAgYXV0bzsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48bGluZSB4MT0iNCIgeTE9IjI2LjAiIHgyPSI5MiIgeTI9IjI2LjAiIHN0cm9rZT0iI0U2RTZFNiIgc3Ryb2tlLXdpZHRoPSIxIiBzdHJva2UtZGFzaGFycmF5PSIyIDIiPjwvbGluZT48bGluZSB4MT0iNCIgeTE9IjQuMCIgeDI9IjkyIiB5Mj0iNC4wIiBzdHJva2U9IiNFNkU2RTYiIHN0cm9rZS13aWR0aD0iMSIgc3Ryb2tlLWRhc2hhcnJheT0iMiAyIj48L2xpbmU+PHBvbHlsaW5lIHBvaW50cz0iNC4wLDQuNSAyNi4wLDQuNyA0OC4wLDQuNSA3MC4wLDQuNyA5Mi4wLDkuNSIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjQjBCMEIwIiBzdHJva2Utd2lkdGg9IjEuMiIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI+PC9wb2x5bGluZT48Y2lyY2xlIGN4PSI0LjAiIGN5PSI0LjUiIHI9IjIuNCIgZmlsbD0iIzRFOUE2QiIgc3Ryb2tlPSIjNEU5QTZCIiBzdHJva2Utd2lkdGg9IjAuNiI+PC9jaXJjbGU+PGNpcmNsZSBjeD0iMjYuMCIgY3k9IjQuNyIgcj0iMi40IiBmaWxsPSIjNEU5QTZCIiBzdHJva2U9IiM0RTlBNkIiIHN0cm9rZS13aWR0aD0iMC42Ij48L2NpcmNsZT48Y2lyY2xlIGN4PSI0OC4wIiBjeT0iNC41IiByPSIyLjQiIGZpbGw9IiM0RTlBNkIiIHN0cm9rZT0iIzRFOUE2QiIgc3Ryb2tlLXdpZHRoPSIwLjYiPjwvY2lyY2xlPjxjaXJjbGUgY3g9IjcwLjAiIGN5PSI0LjciIHI9IjIuNCIgZmlsbD0iIzRFOUE2QiIgc3Ryb2tlPSIjNEU5QTZCIiBzdHJva2Utd2lkdGg9IjAuNiI+PC9jaXJjbGU+PGNpcmNsZSBjeD0iOTIuMCIgY3k9IjkuNSIgcj0iMi40IiBmaWxsPSIjNEU5QTZCIiBzdHJva2U9IiM0RTlBNkIiIHN0cm9rZS13aWR0aD0iMC42Ij48L2NpcmNsZT48L3N2Zz4=) | ▼ 2.2 | 1950 / 2000 |
| Uniqueness | 100% | ![](data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iOTYiIGhlaWdodD0iMzAiIHZpZXdib3g9IjAgMCA5NiAzMCIgc3R5bGU9ImRpc3BsYXk6IGJsb2NrOyBtYXJnaW46IDAgYXV0bzsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48bGluZSB4MT0iNCIgeTE9IjI2LjAiIHgyPSI5MiIgeTI9IjI2LjAiIHN0cm9rZT0iI0U2RTZFNiIgc3Ryb2tlLXdpZHRoPSIxIiBzdHJva2UtZGFzaGFycmF5PSIyIDIiPjwvbGluZT48bGluZSB4MT0iNCIgeTE9IjQuMCIgeDI9IjkyIiB5Mj0iNC4wIiBzdHJva2U9IiNFNkU2RTYiIHN0cm9rZS13aWR0aD0iMSIgc3Ryb2tlLWRhc2hhcnJheT0iMiAyIj48L2xpbmU+PHBvbHlsaW5lIHBvaW50cz0iNC4wLDQuMCAyNi4wLDQuMCA0OC4wLDQuMCA3MC4wLDQuMCA5Mi4wLDQuMCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjQjBCMEIwIiBzdHJva2Utd2lkdGg9IjEuMiIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI+PC9wb2x5bGluZT48Y2lyY2xlIGN4PSI0LjAiIGN5PSI0LjAiIHI9IjIuNCIgZmlsbD0iIzhFNkZCNSIgc3Ryb2tlPSIjOEU2RkI1IiBzdHJva2Utd2lkdGg9IjAuNiI+PC9jaXJjbGU+PGNpcmNsZSBjeD0iMjYuMCIgY3k9IjQuMCIgcj0iMi40IiBmaWxsPSIjOEU2RkI1IiBzdHJva2U9IiM4RTZGQjUiIHN0cm9rZS13aWR0aD0iMC42Ij48L2NpcmNsZT48Y2lyY2xlIGN4PSI0OC4wIiBjeT0iNC4wIiByPSIyLjQiIGZpbGw9IiM4RTZGQjUiIHN0cm9rZT0iIzhFNkZCNSIgc3Ryb2tlLXdpZHRoPSIwLjYiPjwvY2lyY2xlPjxjaXJjbGUgY3g9IjcwLjAiIGN5PSI0LjAiIHI9IjIuNCIgZmlsbD0iIzhFNkZCNSIgc3Ryb2tlPSIjOEU2RkI1IiBzdHJva2Utd2lkdGg9IjAuNiI+PC9jaXJjbGU+PGNpcmNsZSBjeD0iOTIuMCIgY3k9IjQuMCIgcj0iMi40IiBmaWxsPSIjOEU2RkI1IiBzdHJva2U9IiM4RTZGQjUiIHN0cm9rZS13aWR0aD0iMC42Ij48L2NpcmNsZT48L3N2Zz4=) | = | 1000 / 1000 |

Validity fell by more than two points on the last night, while completeness and uniqueness held steady. Each trend is drawn from 100% down to 90% (or lower, for a score below that), so a drop of a point or two is easy to see. With runs of several tables, the scorecard has a group of rows for each one.

The scores of each run are also available as a dictionary, with [`get_dimension_scores(by="run")`](../../reference/MultiValidate.get_dimension_scores.md#pointblank.MultiValidate.get_dimension_scores) (or by table or label), and as a DataFrame with a row for each dimension of each run (here, of the last two runs):

``` python
(
    nights.get_dataframe(shape="dimensions")
    .filter(pl.col("run") >= 4)
    .select("run", "label", "dimension", "n_passed", "n", "score")
)
```

shape: (6, 6)

| run | label     | dimension      | n_passed | n    | score |
|-----|-----------|----------------|----------|------|-------|
| i64 | str       | str            | i64      | i64  | f64   |
| 4   | "Night 4" | "completeness" | 995      | 1000 | 99.5  |
| 4   | "Night 4" | "validity"     | 1994     | 2000 | 99.7  |
| 4   | "Night 4" | "uniqueness"   | 1000     | 1000 | 100.0 |
| 5   | "Night 5" | "completeness" | 996      | 1000 | 99.6  |
| 5   | "Night 5" | "validity"     | 1950     | 2000 | 97.5  |
| 5   | "Night 5" | "uniqueness"   | 1000     | 1000 | 100.0 |

The runs can be collected from the results files of separate jobs with [`MultiValidate.from_files()`](../../reference/MultiValidate.from_files.md#pointblank.MultiValidate.from_files), since those files keep the dimension of each step. So a directory of results files is all the history needed to follow the scores of a table.

## Accessing Scores Programmatically

The scores are also included in the summary available to [`FinalActions`](../../reference/FinalActions.md#pointblank.FinalActions) via [`get_validation_summary()`](../../reference/get_validation_summary.md#pointblank.get_validation_summary), under the `dimension_scores` and `overall_health_score` keys. This makes it easy to log or trend the health score over time:

``` python
def log_health():
    summary = pb.get_validation_summary()
    print(f"Overall health score: {summary['overall_health_score']}")
    print(f"By dimension: {summary['dimension_scores']}")

(
    pb.Validate(data=sales, final_actions=pb.FinalActions(log_health))
    .col_vals_not_null(columns="amount")
    .col_vals_gt(columns="amount", value=0)
    .interrogate()
)
```

    Overall health score: 80.0
    By dimension: {'completeness': 90.0, 'validity': 70.0}

[TABLE]

## Localized Dimensions

Like the rest of the validation report, dimension labels and the health-score summary are localized. When you set a reporting language (e.g., `Validate(..., lang="fr")`), the dimension names in badge tooltips, the footer summary, and the scorecard are translated automatically. The two-letter badge codes stay language-neutral (matching the report's other short codes such as `TBL`, `EVAL`, and `W`/`E`/`C`), with the full localized name available on hover.
