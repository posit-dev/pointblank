Pointblank checks your tables for the problems that matter (missing values, out-of-range numbers,
malformed text, duplicate rows) and **reports what it finds** in tables that analysts, engineers,
and stakeholders can all read.

[Get started](user-guide/getting-started/quickstart.md)
[See the demos](examples/)
[Browse the reference](reference/index.md)

## A validation, one part at a time

A validation is a table, a plan of checks, and a report. Step through this one to see what each
part adds, with the new lines of code highlighted.

Data

Start with a table: Polars, Pandas, a DuckDB or Spark table, a database table, or a CSV or Parquet
file. [`pb.preview()`](reference/preview.md#pointblank.preview) shows its first and last rows and its column types.

```{.python .cell-code}
import pointblank as pb

small_table = pb.load_dataset("small_table")

pb.preview(small_table)
```

*\[Rich HTML output --- view on the documentation site\]*

Plan

Say what good data looks like, one check per step. There are checks for values, text patterns,
sets, missing values, duplicates, row counts, schemas, and more. Before the checks are run, the
report shows the plan.

```{.python .cell-code}
(
    pb.Validate(
        data=small_table,
        tbl_name="small_table",
        label="Checks on the sales data",
    )
    .col_vals_gt(columns="d", value=1000)
    .col_vals_not_null(columns="c")
    .col_vals_regex(columns="b", pattern=r"^\d-[a-z]{3}-\d{3}$")
    .col_vals_in_set(columns="f", set=["low", "mid", "high"])
    .rows_distinct()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Thresholds

Decide how much failure is too much. Thresholds set the share of failing rows that counts as a
warning, an error, or a critical problem, and actions can run when one is reached.

```{.python .cell-code}
(
    pb.Validate(
        data=small_table,
        tbl_name="small_table",
        label="Checks on the sales data",
        thresholds=pb.Thresholds(warning=0.05, error=0.10, critical=0.15),
    )
    .col_vals_gt(columns="d", value=1000)
    .col_vals_not_null(columns="c")
    .col_vals_regex(columns="b", pattern=r"^\d-[a-z]{3}-\d{3}$")
    .col_vals_in_set(columns="f", set=["low", "mid", "high"])
    .rows_distinct()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Report

Run the checks with [`interrogate()`](reference/Validate.interrogate.md#pointblank.Validate.interrogate). The report shows every step: how
many rows passed and failed, which thresholds were reached, and a CSV of the failing rows. With
`brief=True`, each step also says in plain words what it checks.

```{.python .cell-code}
(
    pb.Validate(
        data=small_table,
        tbl_name="small_table",
        label="Checks on the sales data",
        brief=True,
        thresholds=pb.Thresholds(warning=0.05, error=0.10, critical=0.15),
    )
    .col_vals_gt(columns="d", value=1000)
    .col_vals_not_null(columns="c")
    .col_vals_regex(columns="b", pattern=r"^\d-[a-z]{3}-\d{3}$")
    .col_vals_in_set(columns="f", set=["low", "mid", "high"])
    .rows_distinct()
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

[Validation reports →](user-guide/post-interrogation/validation-reports.md)
[Thresholds →](user-guide/validation-plan/thresholds.md)
[Validation methods →](user-guide/validation-plan/validation-methods.md)

## See exactly what failed

A failing step is a starting point, not a dead end. Open any step in a report of its own, pull out
the rows that failed, or split the table into its passing and failing rows.

A step's own report

The rows where `c` is missing, with the failing values highlighted.

```{.python .cell-code}
validation.get_step_report(i=2)
```

*\[Rich HTML output --- view on the documentation site\]*

The failing rows

The rows where `d` isn't over 1,000, as a table of their own.

```{.python .cell-code}
pb.preview(validation.get_data_extracts(i=1, frame=True))
```

*\[Rich HTML output --- view on the documentation site\]*

Split the table

Every row that failed any step, ready for a quarantine table.

```{.python .cell-code}
pb.preview(validation.get_sundered_data(type="fail"))
```

*\[Rich HTML output --- view on the documentation site\]*

[Step reports →](user-guide/post-interrogation/step-reports.md)
[Data extracts →](user-guide/post-interrogation/extracts.md)
[Sundering data →](user-guide/post-interrogation/sundering.md)

## Runs where your data lives

Pointblank works through [Narwhals](https://narwhals-dev.github.io/narwhals/) and
[Ibis](https://ibis-project.org), so the same plan runs unchanged on DataFrames and in databases,
and the checks happen where the data is.

Polars
Pandas
PyArrow
DuckDB
PySpark
Snowflake
BigQuery
Databricks
PostgreSQL
MySQL
SQL Server
SQLite
CSV and Parquet

[Installation →](user-guide/getting-started/installation.md)

## And when you need more

Validation is the core, and everything else builds on it.

`<i class="bi bi-file-earmark-check">`{=html}`</i>`{=html}

#### Contracts and pipelines

Reusable data contracts, checked where data comes in and where it goes out. Import JSON Schema and
Frictionless.

[Data contracts →](user-guide/contracts-and-pipelines/contracts.md)

`<i class="bi bi-terminal">`{=html}`</i>`{=html}

#### YAML and the CLI

Keep plans in YAML for review, and run them with `pb` in CI, with exit codes and extracts.

[YAML workflows →](user-guide/yaml/yaml-validation-workflows.md)

`<i class="bi bi-stars">`{=html}`</i>`{=html}

#### Plans drafted by AI

Get a first plan from a model that looked at your table, then revise it in plain English.

[Drafting plans →](user-guide/advanced-validation/draft-validation.md)

`<i class="bi bi-layout-split">`{=html}`</i>`{=html}

#### Comparing tables

Find the rows and values that differ between two tables, even across backends and large files.

[Comparing tables →](user-guide/table-comparison/comparing-tables.md)

`<i class="bi bi-cpu">`{=html}`</i>`{=html}

#### Data for machine learning

Check training splits, synthetic data, and text, then measure which failing rows hurt a model.

[Data ablation →](user-guide/post-interrogation/data-ablation.md)

`<i class="bi bi-search">`{=html}`</i>`{=html}

#### Look before you validate

Previews, column summaries, and missing-value maps to see what a table holds.

[Data inspection →](user-guide/data-inspection/preview.md)

`<i class="bi bi-magic">`{=html}`</i>`{=html}

#### Test data

Generate realistic data from a schema, in 100+ locales, as a pytest fixture.

[Generating test data →](user-guide/test-data-generation/generating-test-data.md)

`<i class="bi bi-heart-pulse">`{=html}`</i>`{=html}

#### Clinical and metadata standards

CDISC SDTM and ADaM, Define-XML, and metadata from SPSS, SAS, and Stata files.

[Metadata import →](user-guide/metadata-import/metadata-import.md)

`<i class="bi bi-plug">`{=html}`</i>`{=html}

#### Agents and observability

An MCP server and Agent Skills for AI assistants, and OpenTelemetry traces and metrics.

[MCP quick start →](user-guide/integrations/mcp-quick-start.md)

## Get started

Install Pointblank from PyPI:

```bash
pip install pointblank
```

Then make your first validation in the
[Quickstart](user-guide/getting-started/quickstart.md), or look through the
[Demos](examples/) for ideas. Reports come in
[40 languages](user-guide/post-interrogation/validation-reports.md#reports-in-other-languages).

[`<i class="bi bi-rocket-takeoff">`{=html}`</i>`{=html} Quickstart](user-guide/getting-started/quickstart.md)
[`<i class="bi bi-book">`{=html}`</i>`{=html} User Guide](user-guide/getting-started/index.md)
[`<i class="bi bi-collection-play">`{=html}`</i>`{=html} Demos](examples/)
[`<i class="bi bi-code-square">`{=html}`</i>`{=html} API Reference](reference/index.md)
