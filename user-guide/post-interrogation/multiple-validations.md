# Multiple Validations

A single validation checks a single table at a single moment. Data work rarely stops there: the jobs of an ETL process each validate their own table, and a nightly job validates the same table again and again. The questions then change from "did this validation pass?" to "which tables need attention today?", "has this step been getting worse?", and "can the pipeline go on?".

The [`MultiValidate`](../../reference/MultiValidate.md#pointblank.MultiValidate) class answers those questions. It holds a set of interrogated validations (each one is a *run*) and reports on all of them at once. It never interrogates anything itself, so it only needs the results, not the tables.

## Collecting Validations

Let's say that two tables, `orders` and `payments`, are validated every day. Here are three days of runs, made with a function for each table:

``` python
import pointblank as pb
import polars as pl


def check_orders(day, amounts):
    return (
        pb.Validate(
            data=pl.DataFrame({"amount": amounts}),
            tbl_name="orders",
            label=day,
            thresholds=(1, 2, 3),
        )
        .col_vals_not_null(columns="amount")
        .col_vals_gt(columns="amount", value=0)
        .interrogate()
    )


def check_payments(day, fees):
    return (
        pb.Validate(
            data=pl.DataFrame({"fee": fees}),
            tbl_name="payments",
            label=day,
            thresholds=(1, 2, 3),
        )
        .col_vals_not_null(columns="fee")
        .col_vals_between(columns="fee", left=0, right=10)
        .interrogate()
    )


runs = [
    check_orders("Monday", [12, 30, 8, 21]),
    check_payments("Monday", [1.5, 2.0, 2.5]),
    check_orders("Tuesday", [15, 22, 9, 17]),
    check_payments("Tuesday", [2.0, 12.0, 2.5]),
    check_orders("Wednesday", [14, None, -3, -8]),
    check_payments("Wednesday", [2.0, 1.5, 2.5]),
]

multi = pb.MultiValidate(*runs)
len(multi)
```

    6

The runs are ordered by the time their interrogation ended (use `order="given"` to keep the order they were given in), and more can be added later with [`add()`](../../reference/MultiValidate.add.md#pointblank.MultiValidate.add). A [`PipelineResult`](../../reference/PipelineResult.md#pointblank.PipelineResult) can be given as well, and it adds the validations of its source and target tables.

## Three Kinds of Reports

The [`get_tabular_report()`](../../reference/MultiValidate.get_tabular_report.md#pointblank.MultiValidate.get_tabular_report) method reports on all the runs, in one of three ways. Each shows the same results from another angle.

### The Long Report

The long report (the default, and what displaying `multi` shows) puts every run's validation report on one page:

``` python
multi.get_tabular_report()
```

Pointblank Validations

RUNS

6

Health Score

88.1%

2026-12-04 20:46:03 UTC - 2026-12-04 20:46:04 UTC

[](#pb-mv-run-1 "1. orders, Monday (PASS)")[](#pb-mv-run-2 "2. payments, Monday (PASS)")[](#pb-mv-run-3 "3. orders, Tuesday (PASS)")[](#pb-mv-run-4 "4. payments, Tuesday (WARNING)")[](#pb-mv-run-5 "5. orders, Wednesday (CRITICAL)")[](#pb-mv-run-6 "6. payments, Wednesday (PASS)")

STEPS

PASS

FAIL

Health Score

![](data:image/svg+xml;base64,PHN2ZyBjbGFzcz0icGItbXYtY2hldnJvbiIgd2lkdGg9IjEwIiBoZWlnaHQ9IjEwIiB2aWV3Ym94PSIwIDAgMTAgMTAiIHN0eWxlPSJmbGV4OiBub25lOyBkaXNwbGF5OiBibG9jazsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBkPSJNMy41IDEuNSBMNyA1IEwzLjUgOC41IiBmaWxsPSJub25lIiBzdHJva2U9IiM4ODg4ODgiIHN0cm9rZS13aWR0aD0iMS42IiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiIC8+PC9zdmc+)1PolarsordersMonday

2026-12-04 20:46:03 UTC

2

2

0

100%

[TABLE]

![](data:image/svg+xml;base64,PHN2ZyBjbGFzcz0icGItbXYtY2hldnJvbiIgd2lkdGg9IjEwIiBoZWlnaHQ9IjEwIiB2aWV3Ym94PSIwIDAgMTAgMTAiIHN0eWxlPSJmbGV4OiBub25lOyBkaXNwbGF5OiBibG9jazsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBkPSJNMy41IDEuNSBMNyA1IEwzLjUgOC41IiBmaWxsPSJub25lIiBzdHJva2U9IiM4ODg4ODgiIHN0cm9rZS13aWR0aD0iMS42IiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiIC8+PC9zdmc+)2PolarspaymentsMonday

2026-12-04 20:46:03 UTC

2

2

0

100%

[TABLE]

![](data:image/svg+xml;base64,PHN2ZyBjbGFzcz0icGItbXYtY2hldnJvbiIgd2lkdGg9IjEwIiBoZWlnaHQ9IjEwIiB2aWV3Ym94PSIwIDAgMTAgMTAiIHN0eWxlPSJmbGV4OiBub25lOyBkaXNwbGF5OiBibG9jazsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBkPSJNMy41IDEuNSBMNyA1IEwzLjUgOC41IiBmaWxsPSJub25lIiBzdHJva2U9IiM4ODg4ODgiIHN0cm9rZS13aWR0aD0iMS42IiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiIC8+PC9zdmc+)3PolarsordersTuesday

2026-12-04 20:46:04 UTC

2

2

0

100%

[TABLE]

![](data:image/svg+xml;base64,PHN2ZyBjbGFzcz0icGItbXYtY2hldnJvbiIgd2lkdGg9IjEwIiBoZWlnaHQ9IjEwIiB2aWV3Ym94PSIwIDAgMTAgMTAiIHN0eWxlPSJmbGV4OiBub25lOyBkaXNwbGF5OiBibG9jazsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBkPSJNMy41IDEuNSBMNyA1IEwzLjUgOC41IiBmaWxsPSJub25lIiBzdHJva2U9IiM4ODg4ODgiIHN0cm9rZS13aWR0aD0iMS42IiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiIC8+PC9zdmc+)4PolarspaymentsTuesday

2026-12-04 20:46:04 UTC

2

1

1

83.33%

WARNING

[TABLE]

![](data:image/svg+xml;base64,PHN2ZyBjbGFzcz0icGItbXYtY2hldnJvbiIgd2lkdGg9IjEwIiBoZWlnaHQ9IjEwIiB2aWV3Ym94PSIwIDAgMTAgMTAiIHN0eWxlPSJmbGV4OiBub25lOyBkaXNwbGF5OiBibG9jazsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBkPSJNMy41IDEuNSBMNyA1IEwzLjUgOC41IiBmaWxsPSJub25lIiBzdHJva2U9IiM4ODg4ODgiIHN0cm9rZS13aWR0aD0iMS42IiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiIC8+PC9zdmc+)5PolarsordersWednesday

2026-12-04 20:46:04 UTC

2

0

2

50%

CRITICAL

[TABLE]

![](data:image/svg+xml;base64,PHN2ZyBjbGFzcz0icGItbXYtY2hldnJvbiIgd2lkdGg9IjEwIiBoZWlnaHQ9IjEwIiB2aWV3Ym94PSIwIDAgMTAgMTAiIHN0eWxlPSJmbGV4OiBub25lOyBkaXNwbGF5OiBibG9jazsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBkPSJNMy41IDEuNSBMNyA1IEwzLjUgOC41IiBmaWxsPSJub25lIiBzdHJva2U9IiM4ODg4ODgiIHN0cm9rZS13aWR0aD0iMS42IiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiIC8+PC9zdmc+)6PolarspaymentsWednesday

2026-12-04 20:46:04 UTC

2

2

0

100%

[TABLE]

The overview at the top gives the number of runs, the health score of all of them, and a strip with a block for each run in its status color (clicking one goes to its run). Each run is in a section that can be opened or closed, and the line at the top of each section summarizes the run: its table, the time it ended, the number of steps that passed and failed, its health score, and the highest threshold level it reached. The sections of runs with failing steps start open, so the runs to look at are the ones already showing (`expand=` changes that).

### The Wide Report

The wide report has a row for each validation step and a column for each run, so that a step can be followed from run to run:

``` python
multi.get_tabular_report(mode="wide")
```

[TABLE]

Each cell has the step's fraction of passing test units in that run, in the step's status color. Since the runs are of two tables, the steps of each table are a group of rows (a run of `orders` has no cells in the `payments` rows). The trend column at the end charts each step over all the runs, and the change column gives its change between its last two results. Steps are matched across the runs by a key made from what they check, so a step stays in its row even when steps are added or removed from the validation between runs.

With `values="measure"`, the wide report shows what the steps measured (like the row count of a `row_count_match()` step) rather than their fractions passed, for the steps that measure a value. That view is covered in [Comparing with Earlier Runs](comparing-with-earlier-runs.md#following-the-measures-over-time), since it goes with checks that compare a measure with its history.

### The Summary Report

The summary report has a row for each run, with the runs that most need attention first (those that reached the critical level, then the error level, then the warning level, then those with failing test units, and last those that passed):

``` python
multi.get_tabular_report(mode="summary")
```

| Pointblank Validations |  |  |  |  |  |  |  |  |  |
|----|----|----|----|----|----|----|----|----|----|
| 1CRITICAL1WARNING4PASS2026-12-04 20:46:03 UTC - 2026-12-04 20:46:04 UTC |  |  |  |  |  |  |  |  |  |
|  |  | TABLE | LABEL | TIME | STEPS | PASS | FAIL | HEALTH SCORE | LEVEL |
| \#FF3300 | 5 | Polarsorders | Wednesday | 2026-12-04 20:46:04 UTC | 2 | 0 | 2 | 50% | CRITICAL |
| \#AAAAAA | 4 | Polarspayments | Tuesday | 2026-12-04 20:46:04 UTC | 2 | 1 | 1 | 83.33% | WARNING |
| \#4CA64C | 1 | Polarsorders | Monday | 2026-12-04 20:46:03 UTC | 2 | 2 | 0 | 100% |  |
| \#4CA64C | 2 | Polarspayments | Monday | 2026-12-04 20:46:03 UTC | 2 | 2 | 0 | 100% |  |
| \#4CA64C | 3 | Polarsorders | Tuesday | 2026-12-04 20:46:04 UTC | 2 | 2 | 0 | 100% |  |
| \#4CA64C | 6 | Polarspayments | Wednesday | 2026-12-04 20:46:04 UTC | 2 | 2 | 0 | 100% |  |

Wednesday's run of `orders` is at the top, since it reached the error level. Below the title, a tally gives the number of runs with each status.

With `by="tbl_name"`, there's a row for each table instead, with the values of its latest run, the number of runs, and a trend of the health scores of all of its runs:

``` python
multi.get_tabular_report(mode="summary", by="tbl_name")
```

| Pointblank Validations |  |  |  |  |  |  |  |  |  |  |
|----|----|----|----|----|----|----|----|----|----|----|
| 1CRITICAL1PASS2026-12-04 20:46:03 UTC - 2026-12-04 20:46:04 UTC |  |  |  |  |  |  |  |  |  |  |
|  | TABLE | LABEL | RUNS | TIME | STEPS | PASS | FAIL | HEALTH SCORE | TREND | LEVEL |
| \#FF3300 | Polarsorders | Wednesday | 3 | 2026-12-04 20:46:04 UTC | 2 | 0 | 2 | 50% | ![](data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iOTYiIGhlaWdodD0iMzAiIHZpZXdib3g9IjAgMCA5NiAzMCIgc3R5bGU9ImRpc3BsYXk6IGJsb2NrOyBtYXJnaW46IDAgYXV0bzsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48bGluZSB4MT0iNCIgeTE9IjI2LjAiIHgyPSI5MiIgeTI9IjI2LjAiIHN0cm9rZT0iI0U2RTZFNiIgc3Ryb2tlLXdpZHRoPSIxIiBzdHJva2UtZGFzaGFycmF5PSIyIDIiPjwvbGluZT48bGluZSB4MT0iNCIgeTE9IjQuMCIgeDI9IjkyIiB5Mj0iNC4wIiBzdHJva2U9IiNFNkU2RTYiIHN0cm9rZS13aWR0aD0iMSIgc3Ryb2tlLWRhc2hhcnJheT0iMiAyIj48L2xpbmU+PHBvbHlsaW5lIHBvaW50cz0iNC4wLDQuMCA0OC4wLDQuMCA5Mi4wLDE1LjAiIGZpbGw9Im5vbmUiIHN0cm9rZT0iI0IwQjBCMCIgc3Ryb2tlLXdpZHRoPSIxLjIiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjwvcG9seWxpbmU+PGNpcmNsZSBjeD0iNC4wIiBjeT0iNC4wIiByPSIyLjQiIGZpbGw9IiM0Q0E2NEMiIHN0cm9rZT0iIzRDQTY0QyIgc3Ryb2tlLXdpZHRoPSIwLjYiPjwvY2lyY2xlPjxjaXJjbGUgY3g9IjQ4LjAiIGN5PSI0LjAiIHI9IjIuNCIgZmlsbD0iIzRDQTY0QyIgc3Ryb2tlPSIjNENBNjRDIiBzdHJva2Utd2lkdGg9IjAuNiI+PC9jaXJjbGU+PGNpcmNsZSBjeD0iOTIuMCIgY3k9IjE1LjAiIHI9IjIuNCIgZmlsbD0iI0ZGMzMwMCIgc3Ryb2tlPSIjRkYzMzAwIiBzdHJva2Utd2lkdGg9IjAuNiI+PC9jaXJjbGU+PC9zdmc+) | CRITICAL |
| \#4CA64C | Polarspayments | Wednesday | 3 | 2026-12-04 20:46:04 UTC | 2 | 2 | 0 | 100% | ![](data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iOTYiIGhlaWdodD0iMzAiIHZpZXdib3g9IjAgMCA5NiAzMCIgc3R5bGU9ImRpc3BsYXk6IGJsb2NrOyBtYXJnaW46IDAgYXV0bzsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48bGluZSB4MT0iNCIgeTE9IjI2LjAiIHgyPSI5MiIgeTI9IjI2LjAiIHN0cm9rZT0iI0U2RTZFNiIgc3Ryb2tlLXdpZHRoPSIxIiBzdHJva2UtZGFzaGFycmF5PSIyIDIiPjwvbGluZT48bGluZSB4MT0iNCIgeTE9IjQuMCIgeDI9IjkyIiB5Mj0iNC4wIiBzdHJva2U9IiNFNkU2RTYiIHN0cm9rZS13aWR0aD0iMSIgc3Ryb2tlLWRhc2hhcnJheT0iMiAyIj48L2xpbmU+PHBvbHlsaW5lIHBvaW50cz0iNC4wLDQuMCA0OC4wLDcuNyA5Mi4wLDQuMCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjQjBCMEIwIiBzdHJva2Utd2lkdGg9IjEuMiIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI+PC9wb2x5bGluZT48Y2lyY2xlIGN4PSI0LjAiIGN5PSI0LjAiIHI9IjIuNCIgZmlsbD0iIzRDQTY0QyIgc3Ryb2tlPSIjNENBNjRDIiBzdHJva2Utd2lkdGg9IjAuNiI+PC9jaXJjbGU+PGNpcmNsZSBjeD0iNDguMCIgY3k9IjcuNyIgcj0iMi40IiBmaWxsPSIjQUFBQUFBIiBzdHJva2U9IiNBQUFBQUEiIHN0cm9rZS13aWR0aD0iMC42Ij48L2NpcmNsZT48Y2lyY2xlIGN4PSI5Mi4wIiBjeT0iNC4wIiByPSIyLjQiIGZpbGw9IiM0Q0E2NEMiIHN0cm9rZT0iIzRDQTY0QyIgc3Ryb2tlLXdpZHRoPSIwLjYiPjwvY2lyY2xlPjwvc3ZnPg==) |  |

This is the view for a status board. One look shows that `orders` is failing now, and its trend shows that this is new. The `payments` table passed its latest run, even though it had a bad day on Tuesday.

## A Verdict for the Whole Set

A pipeline often needs a yes-or-no answer about all of its runs. The roll-up methods give one:

``` python
multi.all_passed(), multi.above_threshold(level="error")
```

    (False, True)

Not every step of every run passed, and at least one run reached the error level. The [`get_health_score()`](../../reference/MultiValidate.get_health_score.md#pointblank.MultiValidate.get_health_score) method gives the share of passing test units over all the runs, or for each run, table, or label with `by=`:

``` python
multi.get_health_score(by="tbl_name")
```

    {'orders': 83.33, 'payments': 94.44}

The scores of the data quality dimensions (completeness, validity, and so on) are in [`get_dimension_scores()`](../../reference/MultiValidate.get_dimension_scores.md#pointblank.MultiValidate.get_dimension_scores), with the same `by=`, and [`get_scorecard()`](../../reference/MultiValidate.get_scorecard.md#pointblank.MultiValidate.get_scorecard) shows how they changed from run to run (see [Quality Dimensions & Scoring](quality-dimensions-and-scoring.md#scores-over-time)).

To stop a pipeline, use [`assert_below_threshold()`](../../reference/MultiValidate.assert_below_threshold.md#pointblank.MultiValidate.assert_below_threshold) (or [`assert_passing()`](../../reference/MultiValidate.assert_passing.md#pointblank.MultiValidate.assert_passing), for the strictest check). It raises an `AssertionError` that names every run and step that reached the level:

``` python
multi.assert_below_threshold(level="error")
```

## The Results as DataFrames

The [`get_dataframe()`](../../reference/MultiValidate.get_dataframe.md#pointblank.MultiValidate.get_dataframe) method gives the results as a DataFrame, for a dashboard, a log, or an analysis of your own. By default, it has a row for each step of each run:

``` python
results = multi.get_dataframe()

results.select("run", "tbl_name", "label", "step_number", "units", "failed_n", "pass_pct")
```

shape: (12, 7)

| run | tbl_name   | label       | step_number | units | failed_n | pass_pct |
|-----|------------|-------------|-------------|-------|----------|----------|
| i64 | str        | str         | i64         | i64   | i64      | f64      |
| 1   | "orders"   | "Monday"    | 1           | 4     | 0        | 1.0      |
| 1   | "orders"   | "Monday"    | 2           | 4     | 0        | 1.0      |
| 2   | "payments" | "Monday"    | 1           | 3     | 0        | 1.0      |
| 2   | "payments" | "Monday"    | 2           | 3     | 0        | 1.0      |
| 3   | "orders"   | "Tuesday"   | 1           | 4     | 0        | 1.0      |
| …   | …          | …           | …           | …     | …        | …        |
| 4   | "payments" | "Tuesday"   | 2           | 3     | 1        | 0.666667 |
| 5   | "orders"   | "Wednesday" | 1           | 4     | 1        | 0.75     |
| 5   | "orders"   | "Wednesday" | 2           | 4     | 3        | 0.25     |
| 6   | "payments" | "Wednesday" | 1           | 3     | 0        | 1.0      |
| 6   | "payments" | "Wednesday" | 2           | 3     | 0        | 1.0      |

Each row also has a `step_key`, the key that matches a step across the runs, so grouping by it follows a step over time. For the steps that measure a value, the `measure` column has the value (and the [baseline](../../reference/baseline.md#pointblank.baseline) columns have what it was checked against, for a step with a [baseline()](../../reference/baseline.md#pointblank.baseline) or an [anomaly()](../../reference/anomaly.md#pointblank.anomaly)). With `shape="wide"` and `shape="summary"`, the DataFrame has the values of the wide and summary reports instead (and with `shape="dimensions"`, the score of each data quality dimension in each run):

``` python
multi.get_dataframe(shape="summary", by="tbl_name")
```

shape: (2, 10)

| tbl_name | runs | latest_run | label | time_end | status | steps | steps_passed | steps_failed | health_score |
|----|----|----|----|----|----|----|----|----|----|
| str | i64 | i64 | str | datetime\[μs, UTC\] | str | i64 | i64 | i64 | f64 |
| "orders" | 3 | 5 | "Wednesday" | 2026-12-04 20:46:04.011769 UTC | "critical" | 2 | 0 | 2 | 50.0 |
| "payments" | 3 | 6 | "Wednesday" | 2026-12-04 20:46:04.016281 UTC | "passed" | 2 | 2 | 0 | 100.0 |

All four shapes can be Polars, Pandas, or DuckDB tables (through `tbl_type=`).

## Results from Separate Jobs

In practice, the runs are made by separate jobs, maybe on separate machines, and reported on later. Each job writes its results to a file with [`write_results()`](../../reference/write_results.md#pointblank.write_results), which keeps the results (and none of the data) as plain JSON:

``` python
import tempfile
from pathlib import Path

results_dir = Path(tempfile.mkdtemp()) / "results"

for k, validation in enumerate(runs, start=1):
    pb.write_results(validation, filename=f"{k:02d}_{validation.tbl_name}", path=results_dir)
```

A later step collects the files with [`from_files()`](../../reference/MultiValidate.from_files.md#pointblank.MultiValidate.from_files), from a directory, a glob pattern, or a list of paths:

``` python
collected = pb.MultiValidate.from_files(results_dir)

collected.get_tabular_report(mode="summary", by="tbl_name", title="Daily checks")
```

| Daily checks |  |  |  |  |  |  |  |  |  |  |
|----|----|----|----|----|----|----|----|----|----|----|
| 1CRITICAL1PASS2026-12-04 20:46:03 UTC - 2026-12-04 20:46:04 UTC |  |  |  |  |  |  |  |  |  |  |
|  | TABLE | LABEL | RUNS | TIME | STEPS | PASS | FAIL | HEALTH SCORE | TREND | LEVEL |
| \#FF3300 | Polarsorders | Wednesday | 3 | 2026-12-04 20:46:04 UTC | 2 | 0 | 2 | 50% | ![](data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iOTYiIGhlaWdodD0iMzAiIHZpZXdib3g9IjAgMCA5NiAzMCIgc3R5bGU9ImRpc3BsYXk6IGJsb2NrOyBtYXJnaW46IDAgYXV0bzsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48bGluZSB4MT0iNCIgeTE9IjI2LjAiIHgyPSI5MiIgeTI9IjI2LjAiIHN0cm9rZT0iI0U2RTZFNiIgc3Ryb2tlLXdpZHRoPSIxIiBzdHJva2UtZGFzaGFycmF5PSIyIDIiPjwvbGluZT48bGluZSB4MT0iNCIgeTE9IjQuMCIgeDI9IjkyIiB5Mj0iNC4wIiBzdHJva2U9IiNFNkU2RTYiIHN0cm9rZS13aWR0aD0iMSIgc3Ryb2tlLWRhc2hhcnJheT0iMiAyIj48L2xpbmU+PHBvbHlsaW5lIHBvaW50cz0iNC4wLDQuMCA0OC4wLDQuMCA5Mi4wLDE1LjAiIGZpbGw9Im5vbmUiIHN0cm9rZT0iI0IwQjBCMCIgc3Ryb2tlLXdpZHRoPSIxLjIiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjwvcG9seWxpbmU+PGNpcmNsZSBjeD0iNC4wIiBjeT0iNC4wIiByPSIyLjQiIGZpbGw9IiM0Q0E2NEMiIHN0cm9rZT0iIzRDQTY0QyIgc3Ryb2tlLXdpZHRoPSIwLjYiPjwvY2lyY2xlPjxjaXJjbGUgY3g9IjQ4LjAiIGN5PSI0LjAiIHI9IjIuNCIgZmlsbD0iIzRDQTY0QyIgc3Ryb2tlPSIjNENBNjRDIiBzdHJva2Utd2lkdGg9IjAuNiI+PC9jaXJjbGU+PGNpcmNsZSBjeD0iOTIuMCIgY3k9IjE1LjAiIHI9IjIuNCIgZmlsbD0iI0ZGMzMwMCIgc3Ryb2tlPSIjRkYzMzAwIiBzdHJva2Utd2lkdGg9IjAuNiI+PC9jaXJjbGU+PC9zdmc+) | CRITICAL |
| \#4CA64C | Polarspayments | Wednesday | 3 | 2026-12-04 20:46:04 UTC | 2 | 2 | 0 | 100% | ![](data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iOTYiIGhlaWdodD0iMzAiIHZpZXdib3g9IjAgMCA5NiAzMCIgc3R5bGU9ImRpc3BsYXk6IGJsb2NrOyBtYXJnaW46IDAgYXV0bzsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48bGluZSB4MT0iNCIgeTE9IjI2LjAiIHgyPSI5MiIgeTI9IjI2LjAiIHN0cm9rZT0iI0U2RTZFNiIgc3Ryb2tlLXdpZHRoPSIxIiBzdHJva2UtZGFzaGFycmF5PSIyIDIiPjwvbGluZT48bGluZSB4MT0iNCIgeTE9IjQuMCIgeDI9IjkyIiB5Mj0iNC4wIiBzdHJva2U9IiNFNkU2RTYiIHN0cm9rZS13aWR0aD0iMSIgc3Ryb2tlLWRhc2hhcnJheT0iMiAyIj48L2xpbmU+PHBvbHlsaW5lIHBvaW50cz0iNC4wLDQuMCA0OC4wLDcuNyA5Mi4wLDQuMCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjQjBCMEIwIiBzdHJva2Utd2lkdGg9IjEuMiIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI+PC9wb2x5bGluZT48Y2lyY2xlIGN4PSI0LjAiIGN5PSI0LjAiIHI9IjIuNCIgZmlsbD0iIzRDQTY0QyIgc3Ryb2tlPSIjNENBNjRDIiBzdHJva2Utd2lkdGg9IjAuNiI+PC9jaXJjbGU+PGNpcmNsZSBjeD0iNDguMCIgY3k9IjcuNyIgcj0iMi40IiBmaWxsPSIjQUFBQUFBIiBzdHJva2U9IiNBQUFBQUEiIHN0cm9rZS13aWR0aD0iMC42Ij48L2NpcmNsZT48Y2lyY2xlIGN4PSI5Mi4wIiBjeT0iNC4wIiByPSIyLjQiIGZpbGw9IiM0Q0E2NEMiIHN0cm9rZT0iIzRDQTY0QyIgc3Ryb2tlLXdpZHRoPSIwLjYiPjwvY2lyY2xlPjwvc3ZnPg==) |  |

The collected runs report just like the original ones. From the terminal, the `pb report` command does the same with no Python code at all (see [Reporting on Many Runs](../the-pointblank-cli/cli-reporting-on-many-runs.md)), which makes it a good last step for a scheduled job or a CI workflow.

A directory of results files often holds more runs than one report needs. [`filter()`](../../reference/MultiValidate.filter.md#pointblank.MultiValidate.filter) keeps the runs with a table name, a label, or metadata (given with `write_results(metadata=)`), and gives a new [MultiValidate](../../reference/MultiValidate.md#pointblank.MultiValidate) object with them:

``` python
collected.filter(tbl_name="orders").get_tabular_report(mode="wide", title="Orders")
```

[TABLE]

With `metadata={"env": "prod"}`, for instance, only the runs written with that metadata are kept, so that the runs of a test environment stay out of a report on production.

> **Note**
>
> [from_files()](../../reference/MultiValidate.from_files.md#pointblank.MultiValidate.from_files) also reads the `.pkl` files of [`write_file()`](../../reference/write_file.md#pointblank.write_file). Those are Python pickles, and reading one can run code that's in it, so only read pickles you trust. Results files are safe to read from any source, and they're the better choice for keeping the history of a validation.

A directory of results files is also the history of a validation, which a later run can compare its measures with: with `Validate(history=)` and [`baseline()`](../../reference/baseline.md#pointblank.baseline), a row count or a column's sum can be checked against its value in earlier runs rather than a fixed value, and with [`anomaly()`](../../reference/anomaly.md#pointblank.anomaly) it can be checked to be in the normal range of those runs (see [Comparing with Earlier Runs](comparing-with-earlier-runs.md)).

## Wrapping Up

A [MultiValidate](../../reference/MultiValidate.md#pointblank.MultiValidate) object turns many separate validations into one view: the long report for everything that happened, the wide report for how each step changed, and the summary report for which runs and tables need attention. The roll-up methods give a verdict for a pipeline, and [get_dataframe()](../../reference/MultiValidate.get_dataframe.md#pointblank.MultiValidate.get_dataframe) gives the results for anything else. With results files, the jobs that validate the data and the step that reports on them can be as far apart as needed.
