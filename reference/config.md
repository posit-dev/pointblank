# config()

Configuration settings for the Pointblank library.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L590-L702)

```python
config(
    report_incl_header=True,
    report_incl_footer=True,
    report_incl_footer_timings=True,
    report_incl_footer_notes=True,
    report_incl_dimensions=False,
    report_incl_extracts=True,
    preview_incl_header=True,
    dimension_map=None,
    dimension_weights=None,
    dimension_thresholds=None,
)
```

## Parameters

::: {.definition-list}

* `report_incl_header: bool = True`
  - This controls whether the header should be present in the validation table report. The
    header contains the table name, label information, and might contain global failure
    threshold levels (if set).
* `report_incl_footer: bool = True`
  - Should the footer of the validation table report be displayed? The footer contains the
    starting and ending times of the interrogation and any notes added to validation steps.
* `report_incl_footer_timings: bool = True`
  - Controls whether the validation timing information (start time, duration, and end time)
    should be displayed in the footer. Only applies when `report_incl_footer=True`.
* `report_incl_footer_notes: bool = True`
  - Controls whether the notes from validation steps should be displayed in the footer. Only
    applies when `report_incl_footer=True`.
* `report_incl_dimensions: bool = False`
  - Controls whether the data quality dimension display is included in the validation report by
    default. When `True`, each step's report shows a color-coded dimension badge on the step
    number and a health-score summary block in the footer. This is `False` by default (opt-in);
    it can also be toggled per-report via `get_tabular_report(incl_dimensions=...)`.
* `report_incl_extracts: bool = True`
  - Controls whether the `EXT` column, with its buttons for downloading each step's extract of
    failing rows as a CSV file, is included in the validation report. The buttons only work
    in an interactive HTML page, so set this to `False` for reports rendered to a static
    format such as PDF. It can also be toggled per-report via
    `get_tabular_report(incl_extracts=...)`.
* `preview_incl_header: bool = True`
  - Whether the header should be present in any preview table (generated via the
    [`preview()`](preview.md#pointblank.preview) function).
* `dimension_map: dict[str, str] | None = None`
  - An optional mapping of `assertion_type` (e.g., `"col_vals_gt"`) to a data quality dimension
    name (e.g., `"validity"`). This is merged on top of the built-in inference map, letting you
    remap how validation steps are categorized for health scoring. Only affects steps where the
    dimension is not set explicitly via a validation method's `dimension=` parameter.
* `dimension_weights: dict[str, float] | None = None`
  - An optional mapping of dimension name to a relative weight (a number, `0` or more, where
    `0` leaves the dimension out) used when computing the overall health score. A weight scales that dimension's *test-unit*
    contribution to the overall score, so a dimension's influence is its weight multiplied by
    its number of test units (a heavily-weighted dimension with few test units still
    contributes modestly). Dimensions not present in the mapping default to a weight of `1.0`;
    when omitted entirely, the overall score is a pure test-unit-weighted pass rate.
* `dimension_thresholds: dict[str, float] | None = None`
  - An optional mapping of dimension name to a minimum acceptable health score (`0`-`100`).
    This is used as the default by
    [`assert_dimension_scores()`](Validate.assert_dimension_scores.md#pointblank.Validate.assert_dimension_scores), which raises
    an `AssertionError` when any dimension's score falls below its minimum (e.g., to fail a CI
    run when the completeness score drops below `95`).

:::

## Returns

::: {.definition-list}

* `PointblankConfig`
  - A `PointblankConfig` object with the specified configuration settings.

:::

## Examples

The settings made with [config()](config.md#pointblank.config) apply to every report made after it. Here, the timings in the
footer of the validation report are left out (as they are in many pages of the User Guide):

```{.python .cell-code}
import pointblank as pb

pb.config(report_incl_footer_timings=False)

(
    pb.Validate(data=pb.load_dataset("small_table"), tbl_name="small_table")
    .col_vals_gt(columns="d", value=100)
    .col_vals_not_null(columns="c")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Each call to [config()](config.md#pointblank.config) sets every option, so any option that isn't given goes back to its
default. To change two options, give both in the same call:

```{.python .cell-code}
pb.config(report_incl_footer_timings=False, report_incl_extracts=False)
```

```
PointblankConfig(report_incl_header=True, report_incl_footer=True, report_incl_footer_timings=False, report_incl_footer_notes=True, report_incl_dimensions=False, report_incl_extracts=False, preview_incl_header=True, dimension_map=None, dimension_weights=None, dimension_thresholds=None)
```

Calling [config()](config.md#pointblank.config) with no arguments returns every option to its default. The report options
can also be set for a single report, with the `incl_*=` parameters of
[`get_tabular_report()`](Validate.get_tabular_report.md#pointblank.Validate.get_tabular_report) (e.g., `incl_footer=`).
