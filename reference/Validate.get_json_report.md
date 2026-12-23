# Validate.get\_json\_report()

Get a report of the validation results as a JSON-formatted string.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L31002-L31224)

```python
Validate.get_json_report(
    use_fields=None,
    exclude_fields=None,
)
```

The [get\_json\_report()](Validate.get_json_report.md#pointblank.Validate.get_json_report) method provides a machine-readable report of validation results in
JSON format. This is particularly useful for programmatic processing, storing validation
results, or integrating with other systems. The report includes detailed information about
each validation step, such as assertion type, columns validated, threshold values, test
results, and more.

By default, all available validation information fields are included in the report. However,
you can customize the fields to include or exclude using the `use_fields=` and
`exclude_fields=` parameters.

## Parameters

::: {.definition-list}

* `use_fields: list[str] | None = None`
  - An optional list of specific fields to include in the report. If provided, only these
    fields will be included in the JSON output. If `None` (the default), all standard
    validation report fields are included. Have a look at the *Available Report Fields*
    section below for a list of fields that can be included in the report.
* `exclude_fields: list[str] | None = None`
  - An optional list of fields to exclude from the report. If provided, these fields will
    be omitted from the JSON output. If `None` (the default), no fields are excluded.
    This parameter cannot be used together with `use_fields=`. The *Available Report Fields*
    provides a listing of fields that can be excluded from the report.

:::

## Returns

::: {.definition-list}

* `str`
  - A JSON-formatted string representing the validation report, with each validation step
    as an object in the report array.

:::

## Available Report Fields

The JSON report can include any of the standard validation report fields, including:

* `i`: the step number (1-indexed)
* `i_o`: the original step index from the validation plan (pre-expansion)
* `assertion_type`: the type of validation assertion (e.g., `"col_vals_gt"`, etc.)
* `column`: the column being validated (or columns used in certain validations)
* [values](MetadataPackage.md#pointblank.MetadataPackage.values): the comparison values or parameters used in the validation
* `inclusive`: whether the comparison is inclusive (for range-based validations)
* `na_pass`: whether `NA`/`Null` values are considered passing (for certain validations)
* `pre`: preprocessing function applied before validation
* `segments`: data segments to which the validation was applied
* `thresholds`: threshold level statement that was used for the validation step
* `label`: custom label for the validation step
* `brief`: a brief description of the validation step
* `dimension`: the data quality dimension of the step (e.g., `"validity"`)
* `active`: whether the validation step is active
* `eval_error`: whether the step couldn't be evaluated (e.g., its column isn't in the
  table); such a step is also not `active`, so this tells it apart from a step that was
  turned off (is `null` before interrogation)
* `all_passed`: whether all test units passed in the step
* `n`: total number of test units
* `n_passed`, `n_failed`: number of test units that passed and failed
* [f\_passed](Validate.f_passed.md#pointblank.Validate.f_passed), [f\_failed](Validate.f_failed.md#pointblank.Validate.f_failed): Fraction of test units that passed and failed
* [warning](Validate.warning.md#pointblank.Validate.warning), [error](Validate.error.md#pointblank.Validate.error), [critical](Validate.critical.md#pointblank.Validate.critical): whether the namesake threshold level was exceeded (is
  `null` if threshold not set)
* `time_processed`: when the validation step was processed (ISO 8601 format)
* `proc_duration_s`: the processing duration in seconds
* `notes`: the notes of the step (the footnotes of the validation report), as an object
  of their plain text by key (e.g., `"geo_measure"`), or `null` if it has none

The `brief` is given with its `"{auto}"` part (as with `brief=True`) written out as the
automatically generated brief, as it's shown in the validation report.

## Examples

Let's create a validation plan with a few validation steps and generate a JSON report of the
results:

```{.python .cell-code}
import pointblank as pb
import polars as pl

# Create a sample DataFrame
tbl = pl.DataFrame({
    "a": [5, 7, 8, 9],
    "b": [3, 4, 2, 1]
})

# Create and execute a validation plan
validation = (
    pb.Validate(data=tbl)
    .col_vals_gt(columns="a", value=6)
    .col_vals_lt(columns="b", value=4)
    .interrogate()
)

# Get the full JSON report
json_report = validation.get_json_report()

print(json_report)
```

```
[
    {
        "i": 1,
        "i_o": 1,
        "assertion_type": "col_vals_gt",
        "column": "a",
        "values": 6,
        "inclusive": null,
        "na_pass": false,
        "pre": null,
        "segments": null,
        "thresholds": "Thresholds(warning=None, error=None, critical=None)",
        "label": null,
        "brief": null,
        "dimension": "validity",
        "active": true,
        "eval_error": false,
        "all_passed": false,
        "n": 4,
        "n_passed": 3,
        "n_failed": 1,
        "f_passed": 0.75,
        "f_failed": 0.25,
        "warning": null,
        "error": null,
        "critical": null,
        "time_processed": "2026-12-23T22:14:58.362+00:00",
        "proc_duration_s": 0.006456,
        "notes": null
    },
    {
        "i": 2,
        "i_o": 2,
        "assertion_type": "col_vals_lt",
        "column": "b",
        "values": 4,
        "inclusive": null,
        "na_pass": false,
        "pre": null,
        "segments": null,
        "thresholds": "Thresholds(warning=None, error=None, critical=None)",
        "label": null,
        "brief": null,
        "dimension": "validity",
        "active": true,
        "eval_error": false,
        "all_passed": false,
        "n": 4,
        "n_passed": 3,
        "n_failed": 1,
        "f_passed": 0.75,
        "f_failed": 0.25,
        "warning": null,
        "error": null,
        "critical": null,
        "time_processed": "2026-12-23T22:14:58.365+00:00",
        "proc_duration_s": 0.002522,
        "notes": null
    }
]
```

The report is a JSON array with one object per validation step. Each object holds the
step's settings (such as the column, the comparison value and any thresholds) along with
its results (the test unit counts and fractions, and whether each threshold was reached).

You can also customize which fields to include:

```{.python .cell-code}
json_report = validation.get_json_report(
    use_fields=["i", "assertion_type", "column", "n_passed", "n_failed"]
)

print(json_report)
```

```
[
    {
        "i": 1,
        "assertion_type": "col_vals_gt",
        "column": "a",
        "n_passed": 3,
        "n_failed": 1
    },
    {
        "i": 2,
        "assertion_type": "col_vals_lt",
        "column": "b",
        "n_passed": 3,
        "n_failed": 1
    }
]
```

Now each step object has just the five requested fields. Or we can choose which fields to
exclude:

```{.python .cell-code}
json_report = validation.get_json_report(
    exclude_fields=[
        "i_o", "thresholds", "pre", "segments", "values",
        "na_pass", "inclusive", "label", "brief", "active",
        "time_processed", "proc_duration_s"
    ]
)

print(json_report)
```

```
[
    {
        "i": 1,
        "assertion_type": "col_vals_gt",
        "column": "a",
        "dimension": "validity",
        "eval_error": false,
        "all_passed": false,
        "n": 4,
        "n_passed": 3,
        "n_failed": 1,
        "f_passed": 0.75,
        "f_failed": 0.25,
        "warning": null,
        "error": null,
        "critical": null,
        "notes": null
    },
    {
        "i": 2,
        "assertion_type": "col_vals_lt",
        "column": "b",
        "dimension": "validity",
        "eval_error": false,
        "all_passed": false,
        "n": 4,
        "n_passed": 3,
        "n_failed": 1,
        "f_passed": 0.75,
        "f_failed": 0.25,
        "warning": null,
        "error": null,
        "critical": null,
        "notes": null
    }
]
```

The JSON output can be further processed or analyzed programmatically:

```{.python .cell-code}
import json

# Parse the JSON report
report_data = json.loads(validation.get_json_report())

# Extract and analyze validation results
failing_steps = [step for step in report_data if step["n_failed"] > 0]
print(f"Number of failing validation steps: {len(failing_steps)}")
```

```
Number of failing validation steps: 2
```

Both steps have one failing test unit: the `5` in column `a` isn't greater than `6`, and
the `4` in column `b` isn't less than `4`. Because the report is plain JSON, it can be
sent to a monitoring service or stored with each run, and read back without Pointblank.

## See Also

::: {.definition-list}

* [get\_tabular\_report()](Validate.get_tabular_report.md#pointblank.Validate.get_tabular_report)
  - Get a formatted HTML report as a GT table.
* [get\_data\_extracts()](Validate.get_data_extracts.md#pointblank.Validate.get_data_extracts)
  - Get the rows that failed validation.

:::
