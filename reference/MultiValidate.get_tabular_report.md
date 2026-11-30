# MultiValidate.get_tabular_report()

Get a report on all runs: each run's report on one page, a table of steps by runs, or a table of runs.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/multivalidate.py#L563-L1003)

``` python
MultiValidate.get_tabular_report(
    self,
    mode: Literal["long"] = "long",
    title: str | None = ":default:",
    lang: str | None = None,
    locale: str | None = None,
    expand: Literal["failing", "above_threshold", "all", "none"] = "failing",
    incl_header: bool | None = None,
    incl_footer: bool | None = None,
    incl_footer_timings: bool | None = None,
    incl_footer_notes: bool | None = None,
    incl_dimensions: bool | None = None,
    max_runs: int | None = 20,
    by: Literal["tbl_name"] | None = None,
    values: Literal["fraction", "measure"] = "fraction",
) -> MultiValidateReport
MultiValidate.get_tabular_report(
    self,
    mode: Literal["wide", "summary"],
    title: str | None = ":default:",
    lang: str | None = None,
    locale: str | None = None,
    expand: Literal["failing", "above_threshold", "all", "none"] = "failing",
    incl_header: bool | None = None,
    incl_footer: bool | None = None,
    incl_footer_timings: bool | None = None,
    incl_footer_notes: bool | None = None,
    incl_dimensions: bool | None = None,
    max_runs: int | None = 20,
    by: Literal["tbl_name"] | None = None,
    values: Literal["fraction", "measure"] = "fraction",
) -> GT
```

The `get_tabular_report()` method reports on all runs at once, in one of three ways:

- `mode="long"` (the default) makes a page with the validation report of each run (from [`Validate.get_tabular_report()`](../reference/Validate.get_tabular_report.md#pointblank.Validate.get_tabular_report)), one after another under a shared title. This shows everything that happened in each run.
- `mode="wide"` makes a single table with a row for each validation step and a column for each run, so that the results of a step can be followed from run to run. This shows how each step changed across the runs.
- `mode="summary"` makes a single table with a row for each run (or, with `by="tbl_name"`, for each table), with the runs that most need attention first. This shows which runs to look at.

## The long report

Each run's report is in a section that can be opened or closed, so that a page with many runs stays easy to read.

Below the title, an overview gives the number of runs, the health score of all of them (see [`Validate.get_health_score()`](../reference/Validate.get_health_score.md#pointblank.Validate.get_health_score)), the times of the first and last runs, and a strip with a block for each run in its status color. The status color is like that of a step in the single report: green when every step passed, light green when some test units failed but no threshold level was reached, and the color of the highest threshold level reached otherwise. Clicking a block goes to the run's section.

The line at the top of each section summarizes the run, so the runs that need attention can be found without opening every section. Its values are in columns that line up across the runs, under one row of column labels:

- the status color, as a bar at the side of the section
- the run number, the table type and name, and the label of the validation
- the time the interrogation ended
- the number of steps, and the number of those that passed and failed (zeros are grayed out, so that the counts that matter stand out)
- the health score of the run, with a bar
- the highest threshold level reached, if any

## The wide report

The rows of the wide report are the validation steps, and its columns are the runs (each labeled by the time its interrogation ended, in UTC, and by its table name or label when those differ between the runs). A step is matched across the runs by its step key (see [`get_dataframe()`](../reference/MultiValidate.get_dataframe.md#pointblank.MultiValidate.get_dataframe)), so it stays in its row even when steps are added or removed between runs and its step number changes. The rows are in the order the steps first appear in, and each is labeled as in the single report: the step's method (with its brief), columns, and values.

Each cell has the step's fraction of passing test units in that run, on the step's status color: green when every test unit passed, light green when some failed but no threshold level was reached, and the color of the highest threshold level reached otherwise. An em dash is for a step that was inactive in the run (on red, for one that couldn't be evaluated), and an empty cell for a step that the run didn't have. Hovering over a cell shows the run, the step number, and the numbers of test units.

When the runs are of different tables, the steps are in a group for each table (by `tbl_name=` of [Validate](../reference/Validate.md#pointblank.Validate)), so that steps of different tables never share a row. At the end of each row, two more columns sum up the step's history:

- **trend**: a small chart of the fraction passed over all the runs, with a point for each run in the step's status color (and a gap for a run without a result)
- **change**: the change in the fraction passed between the step's last two results, as an arrow and the size of the change (green for up, red for down, and `=` for no change)

With many runs, only the most recent ones get a column (`max_runs=`, 20 by default), and a note below the table says how many were left out. The trend still covers all runs.

## The measures over time

With `values="measure"`, the wide report shows what each step measured in each run, rather than its fraction of passing test units. Only the steps that measure a value of the table have rows: those of [`row_count_match()`](../reference/Validate.row_count_match.md#pointblank.Validate.row_count_match), [`col_count_match()`](../reference/Validate.col_count_match.md#pointblank.Validate.col_count_match), [`col_pct_null()`](../reference/Validate.col_pct_null.md#pointblank.Validate.col_pct_null), and the aggregate methods (like [`col_sum_eq()`](../reference/Validate.col_sum_eq.md#pointblank.Validate.col_sum_eq)). Each cell has the row count, the column count, the percentage of Null values, or the sum, mean, or standard deviation of the column, on the step's status color as before. The tooltip of a cell gives the measure in full and what it was checked against, for a step with a baseline or an anomaly check (see `Validate(history=)`).

The trend is a chart of the measure, scaled to its values (rather than from 0 to 1). For a step with [`anomaly()`](../reference/anomaly.md#pointblank.anomaly), the normal range of each run is a shaded band, so the runs that fell outside of it stand out; for a step with [`baseline()`](../reference/baseline.md#pointblank.baseline), the baseline of each run is a dashed line. The change column has the change in the measure between its last two results (in gray, since a measure going up or down isn't good or bad in itself).

## The summary report

The summary report has a row for each run, with the values of the summary line of the long report: the status color (as a bar at the side of the row), the run number, the table type and name, the label, the time the interrogation ended, the numbers of steps and of those that passed and failed, the health score, and the highest threshold level reached. The rows are sorted by status, so that the runs that most need attention come first: those that reached the critical level, then the error level, then the warning level, then those with failing test units, and last those where every step passed (runs with the same status stay in their order). Below the title, a tally gives the number of runs with each status, and the times of the first and last runs.

With `by="tbl_name"`, there's a row for each table (by `tbl_name=` of [Validate](../reference/Validate.md#pointblank.Validate)) instead, with the values of the table's latest run (the last in the order of the [MultiValidate](../reference/MultiValidate.md#pointblank.MultiValidate) object), the number of runs of the table, and a trend of the health scores of all of them. This is a status board for a set of tables that are checked over and over: one look shows which tables are failing now, and whether that's new.

## Parameters

`mode: Literal["long", "wide", "summary"] = "long"`  
The kind of report: `"long"` (the default) for each run's report on one page, `"wide"` for a table of steps by runs, or `"summary"` for a table of runs.

`title: str | None = ":default:"`  
The title at the top of the report. The default, `":default:"`, gives a title in the language of the report ("Pointblank Validations" in English). Use `":none:"` (or `None`) for no title, `":tbl_name:"` for the name of the table (in the long report, this gives each run's report the name of its table as its title instead of a shared title; in the wide and summary reports, it's the name of the runs' table, if they all have the same one), or any other text (which can have Markdown).

`lang: str | None = None`  
The language of the report, as a two-letter code (e.g., `"fr"`, or one of the codes accepted by `Validate(lang=)`). By default, each run's report in the long report is in the language set for its validation, and the rest of the report (the shared title, and all of the wide and summary reports) is in that of the first run.

`locale: str | None = None`  
The locale for formatting the numbers in the report. By default, it's that of each run's validation (the first run's, for the wide report), or the value of `lang=` if that's given.

`expand: Literal["failing", "above_threshold", "all", "none"] = "failing"`  
For the long report, which sections start open: those of runs with any failing step (`"failing"`, the default), those of runs that reached a threshold level (`"above_threshold"`), `"all"`, or `"none"`.

`incl_header: bool | None = None`  
For the long report, options for each run's report, as in [Validate.get_tabular_report()](../reference/Validate.get_tabular_report.md#pointblank.Validate.get_tabular_report). By default, they come from the global configuration (see `config()`). The summary line of each run has its health score either way. The wide report uses `incl_header=` (for its title) and `incl_footer=` (for its note on the runs left out), and the summary report uses `incl_header=` (for its title and tally).

`incl_footer: bool | None = None`  
For the long report, options for each run's report, as in [Validate.get_tabular_report()](../reference/Validate.get_tabular_report.md#pointblank.Validate.get_tabular_report). By default, they come from the global configuration (see `config()`). The summary line of each run has its health score either way. The wide report uses `incl_header=` (for its title) and `incl_footer=` (for its note on the runs left out), and the summary report uses `incl_header=` (for its title and tally).

`incl_footer_timings: bool | None = None`  
For the long report, options for each run's report, as in [Validate.get_tabular_report()](../reference/Validate.get_tabular_report.md#pointblank.Validate.get_tabular_report). By default, they come from the global configuration (see `config()`). The summary line of each run has its health score either way. The wide report uses `incl_header=` (for its title) and `incl_footer=` (for its note on the runs left out), and the summary report uses `incl_header=` (for its title and tally).

`incl_footer_notes: bool | None = None`  
For the long report, options for each run's report, as in [Validate.get_tabular_report()](../reference/Validate.get_tabular_report.md#pointblank.Validate.get_tabular_report). By default, they come from the global configuration (see `config()`). The summary line of each run has its health score either way. The wide report uses `incl_header=` (for its title) and `incl_footer=` (for its note on the runs left out), and the summary report uses `incl_header=` (for its title and tally).

`incl_dimensions: bool | None = None`  
For the long report, options for each run's report, as in [Validate.get_tabular_report()](../reference/Validate.get_tabular_report.md#pointblank.Validate.get_tabular_report). By default, they come from the global configuration (see `config()`). The summary line of each run has its health score either way. The wide report uses `incl_header=` (for its title) and `incl_footer=` (for its note on the runs left out), and the summary report uses `incl_header=` (for its title and tally).

`max_runs: int | None = 20`  
For the wide report, the largest number of runs to show (the most recent ones, the last in the order of the [MultiValidate](../reference/MultiValidate.md#pointblank.MultiValidate) object). The default is `20`, and `None` shows all runs.

`by: Literal["tbl_name"] | None = None`  
For the summary report, `None` (the default) for a row for each run, or `"tbl_name"` for a row for each table, with the values of its latest run.

`values: Literal["fraction", "measure"] = "fraction"`  
For the wide report, what the cells show: `"fraction"` (the default) for the fraction of passing test units, or `"measure"` for the value the step measured (e.g., the row count), for the steps that measure one (see *The measures over time*, above).

## Returns

`MultiValidateReport | GT`  
For the long report, a [MultiValidateReport](../reference/MultiValidateReport.md#pointblank.MultiValidateReport) object, which displays the reports in a notebook (or a Quarto document). Its [as_raw_html()](../reference/MultiValidateReport.as_raw_html.md#pointblank.MultiValidateReport.as_raw_html) method gives the HTML text (with `make_page=True`, as a complete HTML page), and `write_html(path)` writes the page to a file. For the wide and summary reports, a GT table (from the Great Tables package), which can be styled further or saved like any other.

## Raises

`ValueError`  
If there are no runs, if `mode=`, `expand=`, `lang=`, `max_runs=`, `by=`, or `values=` isn't valid, or if `values="measure"` is used with a report other than the wide one.

## Examples

Let's run the same validation on a table on three days. The third day's table has a problem in column `a`.

``` python
import pointblank as pb
import polars as pl

def check(tbl, label):
    return (
        pb.Validate(data=tbl, tbl_name="readings", label=label, thresholds=(1, 2, 3))
        .col_vals_not_null(columns="a")
        .col_vals_gt(columns="a", value=0)
        .interrogate()
    )

multi = pb.MultiValidate(
    check(pl.DataFrame({"a": [1, 2, 3]}), label="Monday"),
    check(pl.DataFrame({"a": [4, 5, 6]}), label="Tuesday"),
    check(pl.DataFrame({"a": [7, None, -1]}), label="Wednesday"),
)

multi.get_tabular_report(title="Readings, **this week**")
```

Readings, **this week**

RUNS

3

Health Score

83.33%

2026-11-30 18:02:45 UTC

[](#pb-mv-run-1 "1. readings, Monday (PASS)")[](#pb-mv-run-2 "2. readings, Tuesday (PASS)")[](#pb-mv-run-3 "3. readings, Wednesday (ERROR)")

STEPS

PASS

FAIL

Health Score

![](data:image/svg+xml;base64,PHN2ZyBjbGFzcz0icGItbXYtY2hldnJvbiIgd2lkdGg9IjEwIiBoZWlnaHQ9IjEwIiB2aWV3Ym94PSIwIDAgMTAgMTAiIHN0eWxlPSJmbGV4OiBub25lOyBkaXNwbGF5OiBibG9jazsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBkPSJNMy41IDEuNSBMNyA1IEwzLjUgOC41IiBmaWxsPSJub25lIiBzdHJva2U9IiM4ODg4ODgiIHN0cm9rZS13aWR0aD0iMS42IiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiIC8+PC9zdmc+)1PolarsreadingsMonday

2026-11-30 18:02:45 UTC

2

2

0

100%

[TABLE]

![](data:image/svg+xml;base64,PHN2ZyBjbGFzcz0icGItbXYtY2hldnJvbiIgd2lkdGg9IjEwIiBoZWlnaHQ9IjEwIiB2aWV3Ym94PSIwIDAgMTAgMTAiIHN0eWxlPSJmbGV4OiBub25lOyBkaXNwbGF5OiBibG9jazsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBkPSJNMy41IDEuNSBMNyA1IEwzLjUgOC41IiBmaWxsPSJub25lIiBzdHJva2U9IiM4ODg4ODgiIHN0cm9rZS13aWR0aD0iMS42IiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiIC8+PC9zdmc+)2PolarsreadingsTuesday

2026-11-30 18:02:45 UTC

2

2

0

100%

[TABLE]

![](data:image/svg+xml;base64,PHN2ZyBjbGFzcz0icGItbXYtY2hldnJvbiIgd2lkdGg9IjEwIiBoZWlnaHQ9IjEwIiB2aWV3Ym94PSIwIDAgMTAgMTAiIHN0eWxlPSJmbGV4OiBub25lOyBkaXNwbGF5OiBibG9jazsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBkPSJNMy41IDEuNSBMNyA1IEwzLjUgOC41IiBmaWxsPSJub25lIiBzdHJva2U9IiM4ODg4ODgiIHN0cm9rZS13aWR0aD0iMS42IiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiIC8+PC9zdmc+)3PolarsreadingsWednesday

2026-11-30 18:02:45 UTC

2

0

2

50%

ERROR

[TABLE]

Only Wednesday's section starts open, since it's the only run with failing steps. Its summary line shows that it reached the error level, so it's the run to look at. To save the page and share it, use [write_html()](../reference/MultiValidateReport.write_html.md#pointblank.MultiValidateReport.write_html):

``` python
multi.get_tabular_report().write_html("readings.html")
```

The reports can also be in another language than the one the validations were made with, through `lang=` (here, in Spanish with `lang="es"`):

``` python
multi.get_tabular_report(lang="es", expand="none")
```

Validaciones de Pointblank

EJECUCIONES

3

Puntuación de salud

83.33%

2026-11-30 18:02:45 UTC

[](#pb-mv-run-1 "1. readings, Monday (PASA)")[](#pb-mv-run-2 "2. readings, Tuesday (PASA)")[](#pb-mv-run-3 "3. readings, Wednesday (ERROR)")

PASOS

PASA

FALLO

Puntuación de salud

![](data:image/svg+xml;base64,PHN2ZyBjbGFzcz0icGItbXYtY2hldnJvbiIgd2lkdGg9IjEwIiBoZWlnaHQ9IjEwIiB2aWV3Ym94PSIwIDAgMTAgMTAiIHN0eWxlPSJmbGV4OiBub25lOyBkaXNwbGF5OiBibG9jazsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBkPSJNMy41IDEuNSBMNyA1IEwzLjUgOC41IiBmaWxsPSJub25lIiBzdHJva2U9IiM4ODg4ODgiIHN0cm9rZS13aWR0aD0iMS42IiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiIC8+PC9zdmc+)1PolarsreadingsMonday

2026-11-30 18:02:45 UTC

2

2

0

100%

[TABLE]

![](data:image/svg+xml;base64,PHN2ZyBjbGFzcz0icGItbXYtY2hldnJvbiIgd2lkdGg9IjEwIiBoZWlnaHQ9IjEwIiB2aWV3Ym94PSIwIDAgMTAgMTAiIHN0eWxlPSJmbGV4OiBub25lOyBkaXNwbGF5OiBibG9jazsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBkPSJNMy41IDEuNSBMNyA1IEwzLjUgOC41IiBmaWxsPSJub25lIiBzdHJva2U9IiM4ODg4ODgiIHN0cm9rZS13aWR0aD0iMS42IiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiIC8+PC9zdmc+)2PolarsreadingsTuesday

2026-11-30 18:02:45 UTC

2

2

0

100%

[TABLE]

![](data:image/svg+xml;base64,PHN2ZyBjbGFzcz0icGItbXYtY2hldnJvbiIgd2lkdGg9IjEwIiBoZWlnaHQ9IjEwIiB2aWV3Ym94PSIwIDAgMTAgMTAiIHN0eWxlPSJmbGV4OiBub25lOyBkaXNwbGF5OiBibG9jazsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBkPSJNMy41IDEuNSBMNyA1IEwzLjUgOC41IiBmaWxsPSJub25lIiBzdHJva2U9IiM4ODg4ODgiIHN0cm9rZS13aWR0aD0iMS42IiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiIC8+PC9zdmc+)3PolarsreadingsWednesday

2026-11-30 18:02:45 UTC

2

0

2

50%

ERROR

[TABLE]

With `expand="none"`, every section starts closed and the page is just the summary lines: a compact view of the whole set of runs.

To follow each step across the days, use the wide report:

``` python
multi.get_tabular_report(mode="wide")
```

[TABLE]

Both steps passed on Monday and Tuesday. On Wednesday, the null value made the `col_vals_not_null()` step reach the warning level, and the `col_vals_gt()` step passed for only a third of the values (the null value and `-1` failed), reaching the error level. The change column shows the drop of each step from Tuesday.

To see which runs need attention, use the summary report:

``` python
multi.get_tabular_report(mode="summary")
```

| Pointblank Validations |  |  |  |  |  |  |  |  |  |
|----|----|----|----|----|----|----|----|----|----|
| 1ERROR2PASS2026-11-30 18:02:45 UTC |  |  |  |  |  |  |  |  |  |
|  |  | TABLE | LABEL | TIME | STEPS | PASS | FAIL | HEALTH SCORE | LEVEL |
| \#EBBC14 | 3 | Polarsreadings | Wednesday | 2026-11-30 18:02:45 UTC | 2 | 0 | 2 | 50% | ERROR |
| \#4CA64C | 1 | Polarsreadings | Monday | 2026-11-30 18:02:45 UTC | 2 | 2 | 0 | 100% |  |
| \#4CA64C | 2 | Polarsreadings | Tuesday | 2026-11-30 18:02:45 UTC | 2 | 2 | 0 | 100% |  |

Wednesday's run is at the top, since it's the only one that reached a threshold level. With runs of several tables, `by="tbl_name"` gives a row for each table instead. Here, a run of a second table is added:

``` python
sensors = (
    pb.Validate(data=pl.DataFrame({"id": [1, 2]}), tbl_name="sensors", label="Wednesday")
    .col_vals_not_null(columns="id")
    .interrogate()
)

multi.add(sensors).get_tabular_report(mode="summary", by="tbl_name")
```

| Pointblank Validations |  |  |  |  |  |  |  |  |  |  |
|----|----|----|----|----|----|----|----|----|----|----|
| 1ERROR1PASS2026-11-30 18:02:45 UTC - 2026-11-30 18:02:46 UTC |  |  |  |  |  |  |  |  |  |  |
|  | TABLE | LABEL | RUNS | TIME | STEPS | PASS | FAIL | HEALTH SCORE | TREND | LEVEL |
| \#EBBC14 | Polarsreadings | Wednesday | 3 | 2026-11-30 18:02:45 UTC | 2 | 0 | 2 | 50% | ![](data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iOTYiIGhlaWdodD0iMzAiIHZpZXdib3g9IjAgMCA5NiAzMCIgc3R5bGU9ImRpc3BsYXk6IGJsb2NrOyBtYXJnaW46IDAgYXV0bzsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48bGluZSB4MT0iNCIgeTE9IjI2LjAiIHgyPSI5MiIgeTI9IjI2LjAiIHN0cm9rZT0iI0U2RTZFNiIgc3Ryb2tlLXdpZHRoPSIxIiBzdHJva2UtZGFzaGFycmF5PSIyIDIiPjwvbGluZT48bGluZSB4MT0iNCIgeTE9IjQuMCIgeDI9IjkyIiB5Mj0iNC4wIiBzdHJva2U9IiNFNkU2RTYiIHN0cm9rZS13aWR0aD0iMSIgc3Ryb2tlLWRhc2hhcnJheT0iMiAyIj48L2xpbmU+PHBvbHlsaW5lIHBvaW50cz0iNC4wLDQuMCA0OC4wLDQuMCA5Mi4wLDE1LjAiIGZpbGw9Im5vbmUiIHN0cm9rZT0iI0IwQjBCMCIgc3Ryb2tlLXdpZHRoPSIxLjIiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjwvcG9seWxpbmU+PGNpcmNsZSBjeD0iNC4wIiBjeT0iNC4wIiByPSIyLjQiIGZpbGw9IiM0Q0E2NEMiIHN0cm9rZT0iIzRDQTY0QyIgc3Ryb2tlLXdpZHRoPSIwLjYiPjwvY2lyY2xlPjxjaXJjbGUgY3g9IjQ4LjAiIGN5PSI0LjAiIHI9IjIuNCIgZmlsbD0iIzRDQTY0QyIgc3Ryb2tlPSIjNENBNjRDIiBzdHJva2Utd2lkdGg9IjAuNiI+PC9jaXJjbGU+PGNpcmNsZSBjeD0iOTIuMCIgY3k9IjE1LjAiIHI9IjIuNCIgZmlsbD0iI0VCQkMxNCIgc3Ryb2tlPSIjRUJCQzE0IiBzdHJva2Utd2lkdGg9IjAuNiI+PC9jaXJjbGU+PC9zdmc+) | ERROR |
| \#4CA64C | Polarssensors | Wednesday | 1 | 2026-11-30 18:02:46 UTC | 1 | 1 | 0 | 100% | ![](data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iOTYiIGhlaWdodD0iMzAiIHZpZXdib3g9IjAgMCA5NiAzMCIgc3R5bGU9ImRpc3BsYXk6IGJsb2NrOyBtYXJnaW46IDAgYXV0bzsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48bGluZSB4MT0iNCIgeTE9IjI2LjAiIHgyPSI5MiIgeTI9IjI2LjAiIHN0cm9rZT0iI0U2RTZFNiIgc3Ryb2tlLXdpZHRoPSIxIiBzdHJva2UtZGFzaGFycmF5PSIyIDIiPjwvbGluZT48bGluZSB4MT0iNCIgeTE9IjQuMCIgeDI9IjkyIiB5Mj0iNC4wIiBzdHJva2U9IiNFNkU2RTYiIHN0cm9rZS13aWR0aD0iMSIgc3Ryb2tlLWRhc2hhcnJheT0iMiAyIj48L2xpbmU+PGNpcmNsZSBjeD0iNDguMCIgY3k9IjQuMCIgcj0iMi40IiBmaWxsPSIjNENBNjRDIiBzdHJva2U9IiM0Q0E2NEMiIHN0cm9rZS13aWR0aD0iMC42Ij48L2NpcmNsZT48L3N2Zz4=) |  |

The `readings` row has the values of Wednesday's run, with the number of runs (`3`) and a trend of their health scores, and the `sensors` row has those of its only run.
