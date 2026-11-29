# MultiValidate.get_tabular_report()

Get the validation reports of all runs, on one page.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/multivalidate.py#L389-L641)

``` python
MultiValidate.get_tabular_report(
    title=":default:",
    lang=None,
    locale=None,
    expand="failing",
    incl_header=None,
    incl_footer=None,
    incl_footer_timings=None,
    incl_footer_notes=None,
    incl_dimensions=None,
)
```

The `get_tabular_report()` method makes a page with the validation report of each run (from [`Validate.get_tabular_report()`](../reference/Validate.get_tabular_report.md#pointblank.Validate.get_tabular_report)), one after another under a shared title. Each report is in a section that can be opened or closed, so that a page with many runs stays easy to read.

Below the title, an overview gives the number of runs, the health score of all of them (see [`Validate.get_health_score()`](../reference/Validate.get_health_score.md#pointblank.Validate.get_health_score)), the times of the first and last runs, and a strip with a block for each run in its status color. The status color is like that of a step in the single report: green when every step passed, light green when some test units failed but no threshold level was reached, and the color of the highest threshold level reached otherwise. Clicking a block goes to the run's section.

The line at the top of each section summarizes the run, so the runs that need attention can be found without opening every section. Its values are in columns that line up across the runs, under one row of column labels:

- the status color, as a bar at the side of the section
- the run number, the table type and name, and the label of the validation
- the time the interrogation ended
- the number of steps, and the number of those that passed and failed (zeros are grayed out, so that the counts that matter stand out)
- the health score of the run, with a bar
- the highest threshold level reached, if any

## Parameters

`title: str | None = ":default:"`  
The title at the top of the page. The default, `":default:"`, gives a title in the language of the report ("Pointblank Validations" in English). Use `":none:"` (or `None`) for no title, `":tbl_name:"` to have no shared title but give each run's report the name of its table as its title, or any other text (which can have Markdown).

`lang: str | None = None`  
The language of the reports, as a two-letter code (e.g., `"fr"`, or one of the codes accepted by `Validate(lang=)`). By default, each run's report is in the language set for its validation, and the shared title is in that of the first run.

`locale: str | None = None`  
The locale for formatting the numbers in the reports. By default, it's that of each run's validation, or the value of `lang=` if that's given.

`expand: Literal["failing", "above_threshold", "all", "none"] = "failing"`  
Which sections start open: those of runs with any failing step (`"failing"`, the default), those of runs that reached a threshold level (`"above_threshold"`), `"all"`, or `"none"`.

`incl_header: bool | None = None`  
Options for each run's report, as in [Validate.get_tabular_report()](../reference/Validate.get_tabular_report.md#pointblank.Validate.get_tabular_report). By default, they come from the global configuration (see `config()`). The summary line of each run has its health score either way.

`incl_footer: bool | None = None`  
Options for each run's report, as in [Validate.get_tabular_report()](../reference/Validate.get_tabular_report.md#pointblank.Validate.get_tabular_report). By default, they come from the global configuration (see `config()`). The summary line of each run has its health score either way.

`incl_footer_timings: bool | None = None`  
Options for each run's report, as in [Validate.get_tabular_report()](../reference/Validate.get_tabular_report.md#pointblank.Validate.get_tabular_report). By default, they come from the global configuration (see `config()`). The summary line of each run has its health score either way.

`incl_footer_notes: bool | None = None`  
Options for each run's report, as in [Validate.get_tabular_report()](../reference/Validate.get_tabular_report.md#pointblank.Validate.get_tabular_report). By default, they come from the global configuration (see `config()`). The summary line of each run has its health score either way.

`incl_dimensions: bool | None = None`  
Options for each run's report, as in [Validate.get_tabular_report()](../reference/Validate.get_tabular_report.md#pointblank.Validate.get_tabular_report). By default, they come from the global configuration (see `config()`). The summary line of each run has its health score either way.

## Returns

`MultiValidateReport`  
An object that displays the reports in a notebook (or a Quarto document). Its [as_raw_html()](../reference/MultiValidateReport.as_raw_html.md#pointblank.MultiValidateReport.as_raw_html) method gives the HTML text (with `make_page=True`, as a complete HTML page), and `write_html(path)` writes the page to a file.

## Raises

`ValueError`  
If there are no runs, or if `expand=` or `lang=` isn't valid.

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

2026-11-29 00:38:57 UTC

[](#pb-mv-run-1 "1. readings, Monday (PASS)")[](#pb-mv-run-2 "2. readings, Tuesday (PASS)")[](#pb-mv-run-3 "3. readings, Wednesday (ERROR)")

STEPS

PASS

FAIL

Health Score

![](data:image/svg+xml;base64,PHN2ZyBjbGFzcz0icGItbXYtY2hldnJvbiIgd2lkdGg9IjEwIiBoZWlnaHQ9IjEwIiB2aWV3Ym94PSIwIDAgMTAgMTAiIHN0eWxlPSJmbGV4OiBub25lOyBkaXNwbGF5OiBibG9jazsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBkPSJNMy41IDEuNSBMNyA1IEwzLjUgOC41IiBmaWxsPSJub25lIiBzdHJva2U9IiM4ODg4ODgiIHN0cm9rZS13aWR0aD0iMS42IiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiIC8+PC9zdmc+)1PolarsreadingsMonday

2026-11-29 00:38:57 UTC

2

2

0

100%

[TABLE]

![](data:image/svg+xml;base64,PHN2ZyBjbGFzcz0icGItbXYtY2hldnJvbiIgd2lkdGg9IjEwIiBoZWlnaHQ9IjEwIiB2aWV3Ym94PSIwIDAgMTAgMTAiIHN0eWxlPSJmbGV4OiBub25lOyBkaXNwbGF5OiBibG9jazsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBkPSJNMy41IDEuNSBMNyA1IEwzLjUgOC41IiBmaWxsPSJub25lIiBzdHJva2U9IiM4ODg4ODgiIHN0cm9rZS13aWR0aD0iMS42IiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiIC8+PC9zdmc+)2PolarsreadingsTuesday

2026-11-29 00:38:57 UTC

2

2

0

100%

[TABLE]

![](data:image/svg+xml;base64,PHN2ZyBjbGFzcz0icGItbXYtY2hldnJvbiIgd2lkdGg9IjEwIiBoZWlnaHQ9IjEwIiB2aWV3Ym94PSIwIDAgMTAgMTAiIHN0eWxlPSJmbGV4OiBub25lOyBkaXNwbGF5OiBibG9jazsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBkPSJNMy41IDEuNSBMNyA1IEwzLjUgOC41IiBmaWxsPSJub25lIiBzdHJva2U9IiM4ODg4ODgiIHN0cm9rZS13aWR0aD0iMS42IiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiIC8+PC9zdmc+)3PolarsreadingsWednesday

2026-11-29 00:38:57 UTC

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

2026-11-29 00:38:57 UTC

[](#pb-mv-run-1 "1. readings, Monday (PASA)")[](#pb-mv-run-2 "2. readings, Tuesday (PASA)")[](#pb-mv-run-3 "3. readings, Wednesday (ERROR)")

PASOS

PASA

FALLO

Puntuación de salud

![](data:image/svg+xml;base64,PHN2ZyBjbGFzcz0icGItbXYtY2hldnJvbiIgd2lkdGg9IjEwIiBoZWlnaHQ9IjEwIiB2aWV3Ym94PSIwIDAgMTAgMTAiIHN0eWxlPSJmbGV4OiBub25lOyBkaXNwbGF5OiBibG9jazsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBkPSJNMy41IDEuNSBMNyA1IEwzLjUgOC41IiBmaWxsPSJub25lIiBzdHJva2U9IiM4ODg4ODgiIHN0cm9rZS13aWR0aD0iMS42IiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiIC8+PC9zdmc+)1PolarsreadingsMonday

2026-11-29 00:38:57 UTC

2

2

0

100%

[TABLE]

![](data:image/svg+xml;base64,PHN2ZyBjbGFzcz0icGItbXYtY2hldnJvbiIgd2lkdGg9IjEwIiBoZWlnaHQ9IjEwIiB2aWV3Ym94PSIwIDAgMTAgMTAiIHN0eWxlPSJmbGV4OiBub25lOyBkaXNwbGF5OiBibG9jazsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBkPSJNMy41IDEuNSBMNyA1IEwzLjUgOC41IiBmaWxsPSJub25lIiBzdHJva2U9IiM4ODg4ODgiIHN0cm9rZS13aWR0aD0iMS42IiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiIC8+PC9zdmc+)2PolarsreadingsTuesday

2026-11-29 00:38:57 UTC

2

2

0

100%

[TABLE]

![](data:image/svg+xml;base64,PHN2ZyBjbGFzcz0icGItbXYtY2hldnJvbiIgd2lkdGg9IjEwIiBoZWlnaHQ9IjEwIiB2aWV3Ym94PSIwIDAgMTAgMTAiIHN0eWxlPSJmbGV4OiBub25lOyBkaXNwbGF5OiBibG9jazsiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBkPSJNMy41IDEuNSBMNyA1IEwzLjUgOC41IiBmaWxsPSJub25lIiBzdHJva2U9IiM4ODg4ODgiIHN0cm9rZS13aWR0aD0iMS42IiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiIC8+PC9zdmc+)3PolarsreadingsWednesday

2026-11-29 00:38:57 UTC

2

0

2

50%

ERROR

[TABLE]

With `expand="none"`, every section starts closed and the page is just the summary lines: a compact view of the whole set of runs.
