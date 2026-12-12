# Validate.get\_tabular\_report()

Validation report as a GT table.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L27814-L28687)

```python
Validate.get_tabular_report(
    title=":default:",
    incl_header=None,
    incl_footer=None,
    incl_footer_timings=None,
    incl_footer_notes=None,
    incl_dimensions=None,
    incl_extracts=None,
)
```

The `get_tabular_report()` method returns a GT table object that represents the validation
report. This validation table provides a summary of the validation results, including the
validation steps, the number of test units, the number of failing test units, and the
fraction of failing test units. The table also includes status indicators for the 'warning',
'error', and 'critical' levels.

You could simply display the validation table without the use of the `get_tabular_report()`
method. However, the method provides a way to customize the title of the report and to
control which header and footer elements are shown.

Because the returned object is a GT table, it can be further customized with Great Tables
methods such as `cols_hide()`, `cols_label()`, `cols_width()`, and `tab_style()`. These
methods need the table's internal column names rather than the labels shown in the report:
`"status_color"` (status indicator), `"i"` (step number), `"type_upd"` (STEP),
`"columns_upd"` (COLUMNS), `"values_upd"` (VALUES), `"tbl"` (TBL), `"eval"` (EVAL),
`"test_units"` (UNITS), `"pass"` (PASS), `"fail"` (FAIL), `"w_upd"` (W), `"e_upd"` (E),
`"c_upd"` (C), and `"extract_upd"` (EXT). For programmatic access to the validation results
themselves, use [`get_dataframe_report()`](Validate.get_dataframe_report.md#pointblank.Validate.get_dataframe_report) or
[`get_json_report()`](Validate.get_json_report.md#pointblank.Validate.get_json_report) instead.

## Parameters

::: {.definition-list}

* `title: str | None = ":default:"`
  - Options for customizing the title of the report. The default is the `":default:"` value
    which produces a generic title. Another option is `":tbl_name:"`, and that presents the
    name of the table as the title for the report. If no title is wanted, then `":none:"`
    can be used. Aside from keyword options, text can be provided for the title. This will
    be interpreted as Markdown text and transformed internally to HTML.
* `incl_header: bool | None = None`
  - Controls whether the header section should be displayed. If `None`, uses the global
    configuration setting. The header contains the table name, label, and threshold
    information.
* `incl_footer: bool | None = None`
  - Controls whether the footer section should be displayed. If `None`, uses the global
    configuration setting. The footer can contain validation timing information and notes.
* `incl_footer_timings: bool | None = None`
  - Controls whether validation timing information (start time, duration, end time) should
    be displayed in the footer. If `None`, uses the global configuration setting. Only
    applies when `incl_footer=True`.
* `incl_footer_notes: bool | None = None`
  - Controls whether notes from validation steps should be displayed in the footer. If
    `None`, uses the global configuration setting. Only applies when `incl_footer=True`.
* `incl_dimensions: bool | None = None`
  - Controls whether the data quality dimension display is shown: a color-coded dimension
    badge on each step number and a health-score summary block in the footer. If `None`,
    uses the global configuration setting (which defaults to `False`, i.e., opt-in). Set to
    `True` to include it for this report.
* `incl_extracts: bool | None = None`
  - Controls whether the `EXT` column is shown. This column has a button for each step with
    failing rows to download them as a CSV file, which only works in an interactive HTML
    page. Set to `False` for reports rendered to a static format such as PDF. If `None`,
    uses the global configuration setting (which defaults to `True`).

:::

## Returns

::: {.definition-list}

* `GT`
  - A GT table object that represents the validation report.

:::

## Examples

Let's create a [Validate](Validate.md#pointblank.Validate) object with a few validation steps and then interrogate the data
table to see how it performs against the validation plan. We can then generate a tabular
report to get a summary of the results.

```{.python .cell-code}
import pointblank as pb
import polars as pl

# Create a Polars DataFrame
tbl_pl = pl.DataFrame({"x": [1, 2, 3, 4], "y": [4, 5, 6, 7]})

# Validate data using Polars DataFrame
validation = (
    pb.Validate(data=tbl_pl, tbl_name="tbl_xy", thresholds=(2, 3, 4))
    .col_vals_gt(columns="x", value=1)
    .col_vals_lt(columns="x", value=3)
    .col_vals_le(columns="y", value=7)
    .interrogate()
)

# Look at the validation table
validation
```

*\[Rich HTML output --- view on the documentation site\]*

The validation table is displayed with a default title ('Validation Report'). We can use the
`get_tabular_report()` method to customize the title of the report. For example, we can set
the title to the name of the table by using the `title=":tbl_name:"` option. This will use
the string provided in the `tbl_name=` argument of the [Validate](Validate.md#pointblank.Validate) object.

```{.python .cell-code}
validation.get_tabular_report(title=":tbl_name:")
```

*\[Rich HTML output --- view on the documentation site\]*

The title of the report is now set to the name of the table, which is 'tbl\_xy'. This can be
useful if you have multiple tables and want to keep track of which table the validation
report is for.

Alternatively, you can provide your own title for the report.

```{.python .cell-code}
validation.get_tabular_report(title="Report for Table XY")
```

*\[Rich HTML output --- view on the documentation site\]*

The title of the report is now set to 'Report for Table XY'. This can be useful if you want
to provide a more descriptive title for the report.
