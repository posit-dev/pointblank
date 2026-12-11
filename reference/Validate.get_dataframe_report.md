# Validate.get\_dataframe\_report()

Get a report of the validation results as a DataFrame.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L29065-L29431)

```python
Validate.get_dataframe_report(tbl_type="polars")
```

The [get\_dataframe\_report()](Validate.get_dataframe_report.md#pointblank.Validate.get_dataframe_report) method returns a compact, row-wise summary of validation step
results as a DataFrame. Each row corresponds to a single validation step. This is useful for
logging, exporting (e.g., writing to CSV or Parquet), and programmatic analysis of
validation outcomes.

The output format depends on `tbl_type=`: Polars DataFrame (default), Pandas DataFrame, or
DuckDB via an Ibis memtable.

## Parameters

::: {.definition-list}

* `tbl_type: Literal["polars", "pandas", "duckdb"] = "polars"`
  - The output backend. One of `"polars"` (default), `"pandas"`, or `"duckdb"`.

:::

## Returns

::: {.definition-list}

* `polars.DataFrame | pandas.DataFrame | ibis.expr.types.relations.Table`
  - A tabular summary of validation results. When `tbl_type="duckdb"`, the return value is
    an Ibis memtable (a `Table` expression).

:::

## Raises

::: {.definition-list}

* `ValueError`
  - If `tbl_type=` is not one of `"polars"`, `"pandas"`, or `"duckdb"`.
* `ImportError`
  - If the required library for the chosen `tbl_type=` is not installed.

:::

## Output Columns

The returned DataFrame contains the following columns:

* `active`: Whether the validation step was active (`True`/`False`).
* `step_number`: The 1-indexed step number.
* `step_description`: The assertion type (e.g., `"col_vals_gt"`).
* `columns`: The column name validated. For a step on several columns (e.g., a composite
  key), the names are joined with `", "`.
* [values](MetadataPackage.md#pointblank.MetadataPackage.values): The comparison value used in the validation. For regex validations, just the
  pattern string is included. With `tbl_type="duckdb"`, each value is stored as JSON text
  in a string column (e.g., `"[a-z]"` for a pattern, `[1, 2]` for a set), which can be
  decoded with `json.loads()` or cast with `.cast("json")`.
* `step_evaluated`: Whether the step was evaluated without error (`False` if it couldn't
  be evaluated, e.g., because its column doesn't exist).
* `units`: Total number of test units.
* `all_units_passed`: Whether every test unit passed.
* `pass_n`: Number of passing test units.
* `pass_pct`: Fraction of test units that passed (`0.0`-`1.0`).
* `failed_n`: Number of failing test units.
* `failed_pct`: Fraction of test units that failed (`0.0`-`1.0`).
* [warning](Validate.warning.md#pointblank.Validate.warning), [error](Validate.error.md#pointblank.Validate.error), [critical](Validate.critical.md#pointblank.Validate.critical): Whether the respective threshold was exceeded.
* `brief`: A coalesced description of the step (from manual brief or auto-generated brief).
* `preprocessed`: Whether a preprocessing function was applied.
* `segmented`: Whether the step used segmented validation.

For inactive steps (`active=False`), the result columns (`step_evaluated` through
[critical](Validate.critical.md#pointblank.Validate.critical)) are set to `None`/`null`; for steps that couldn't be evaluated,
`step_evaluated` is `False` and the other result columns are `None`/`null`.

## Examples

Create a validation, interrogate, and get the results as a Polars DataFrame:

```{.python .cell-code}
import pointblank as pb

validation = (
    pb.Validate(
        data=pb.load_dataset("small_table", tbl_type="polars"),
        label="My validation",
    )
    .col_vals_gt(columns="d", value=100)
    .col_vals_regex(columns="b", pattern=r"[0-9]-[a-z]{3}-[0-9]{3}")
    .interrogate()
)

validation.get_dataframe_report()
```

*\[Rich HTML output --- view on the documentation site\]*

Get the results as a Pandas DataFrame instead:

```{.python .cell-code}
validation.get_dataframe_report(tbl_type="pandas")
```

*\[Rich HTML output --- view on the documentation site\]*

Both have one row per validation step and the same columns, whatever the type of the
validated table. As a DataFrame, the results can be filtered (to find the steps that
failed), appended to a table of earlier runs to track quality over time, or written to a
database alongside the data.
