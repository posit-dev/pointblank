# DataScan.get\_tabular\_report()

Get a tabular report of the scan.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/datascan.py#L392-L747)

```python
DataScan.get_tabular_report(
    *,
    show_sample_data=False,
)
```

The report presents the profile of each column as one row of a table: the column's name
and type, the number and fraction of missing and distinct values, and its statistics. It's
the quickest way to get an overview of a table you haven't seen before, and it's what
[`col_summary_tbl()`](col_summary_tbl.md#pointblank.col_summary_tbl) returns.

Each row starts with an icon for the column's type. The `NA` and `Unique` columns give the
number of missing values and the number of distinct values, each with its fraction of the
rows below it. Statistics that don't apply to any column are left out, and those that don't
apply to a particular column are shown as an em dash (`--`). Statistics for string columns
describe the lengths of the strings (as the note below the table says). For date, datetime
and time columns, `Min` and `Max` give the earliest and latest values, with the date and
the time on lines of their own; the time is shown to the second, and hovering over a value
shows it in full. Boolean columns show the percentages of `True` and `False` values in
place of the number of distinct values. For geometry columns, the statistics describe the
number of points of each geometry, and a line of badges under the column's name gives the
count of each geometry type, the numbers of empty and invalid geometries (if there are
any), the bounds (hovering over them shows them in full) and the CRS. Columns of
unsupported types are listed with an *unsupported type* badge and no statistics.

## Parameters

::: {.definition-list}

* `show_sample_data: bool = False`
  - Should a column with the first five non-missing values of each column be added? This
    is off by default, since the values can be long, and the table may hold sensitive data.

:::

## Returns

::: {.definition-list}

* `GT`
  - A Great Tables object.

:::

## Examples

Let's scan the `game_revenue` dataset and look at the report.

```{.python .cell-code}
import pointblank as pb

game_revenue = pb.load_dataset(dataset="game_revenue", tbl_type="polars")

scan = pb.DataScan(game_revenue, tbl_name="game_revenue")

scan.get_tabular_report()
```

*\[Rich HTML output --- view on the documentation site\]*

The header shows the table type and its dimensions. In the rows, `item_revenue` has a
long right tail (its 95th percentile is far below its maximum), and the string columns
`player_id` and `session_id` have fixed lengths. To see what the values look like, add
the sample data:

```{.python .cell-code}
scan.get_tabular_report(show_sample_data=True)
```

*\[Rich HTML output --- view on the documentation site\]*

The samples make it clear that `player_id` and `session_id` are codes, and they show the
format of each column's values. The report is a Great Tables object, so it can be saved
to a standalone HTML file with its `write_raw_html()` method.
