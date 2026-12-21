<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/hero.light.svg" width="100%" alt="The Pointblank wordmark rising over a grid of points, while a red scan line sweeps across it and turns the points that pass green and leaves the failing ones red. Below it: 'Data validation for Python, with reports everyone can read', then 76 validation methods, 11 data backends, 40 report languages and 100 countries of test data, then pip install pointblank.">
  </picture>
</p>

<p align="center">
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/v/pointblank?logo=python&logoColor=white&color=orange" alt="PyPI"></a>
<a href="https://anaconda.org/conda-forge/pointblank"><img src="https://img.shields.io/conda/vn/conda-forge/pointblank.svg" alt="Conda"></a>
<a href="https://pypi.org/project/pointblank/"><img src="https://img.shields.io/pypi/pyversions/pointblank.svg" alt="Python versions"></a>
<a href="https://pypistats.org/packages/pointblank"><img src="https://img.shields.io/pypi/dm/pointblank" alt="Downloads"></a>
<a href="https://github.com/posit-dev/pointblank/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"></a>
<a href="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml"><img src="https://github.com/posit-dev/pointblank/actions/workflows/ci-tests.yaml/badge.svg?branch=main" alt="CI"></a>
<a href="https://codecov.io/gh/posit-dev/pointblank"><img src="https://img.shields.io/codecov/c/github/posit-dev/pointblank/main.svg" alt="Coverage"></a>
<a href="https://discord.com/invite/YH7CybCNCQ"><img src="https://img.shields.io/discord/1345877328982446110?color=%237289da&label=Discord" alt="Discord"></a>
</p>

<p align="center">
  <a href="https://posit-dev.github.io/pointblank/"><strong>Documentation</strong></a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/">User Guide</a> ·
  <a href="https://posit-dev.github.io/pointblank/reference/">API Reference</a> ·
  <a href="https://posit-dev.github.io/pointblank/examples/">Demos</a> ·
  <a href="https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/">CLI</a> ·
  <a href="https://rich-iannone.github.io/pointblank-the-complete-guide/">The Book</a>
</p>

<p align="center">
  <sub>
  <a href="translations/README.fr.md">Français</a> ·
  <a href="translations/README.de.md">Deutsch</a> ·
  <a href="translations/README.it.md">Italiano</a> ·
  <a href="translations/README.es.md">Español</a> ·
  <a href="translations/README.pt-BR.md">Português</a> ·
  <a href="translations/README.nl.md">Nederlands</a> ·
  <a href="translations/README.zh-CN.md">简体中文</a> ·
  <a href="translations/README.ja.md">日本語</a> ·
  <a href="translations/README.ko.md">한국어</a> ·
  <a href="translations/README.hi.md">हिन्दी</a> ·
  <a href="translations/README.ar.md">العربية</a>
  </sub>
</p>

**Pointblank** is a data validation library for Python. You write down what your data should look like as a plan of validation steps, Pointblank checks every value against it, and the results come back as **a report that everyone can read**: the people who wrote the checks, the people who own the data, and the people who only need to know whether it's fit to use.

The same plan runs on Polars and Pandas, on PySpark, and on tables in DuckDB, PostgreSQL, Snowflake, BigQuery and other databases, where the checks run in the database itself. From there it goes as far as you need: thresholds and alerts, YAML and a command line for pipelines, table comparison, data contracts, test data for 100 countries, checks for training data, and plans drafted by an LLM.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/interrogate.light.svg" width="100%" alt="A validation of small_table in three panels. On the left, the plan: pb.Validate(small_table, thresholds=(1, 3, 5)) with seven steps and .interrogate(). In the middle, the table's 13 rows, where each step lights up its column and marks the failing values in red, and a dashed outline marks the two rows that aren't distinct. On the right, the report fills in a row per step: col_vals_le on c fails 8 of 13 and is critical, col_vals_ge on a fails 4 and is an error, col_vals_not_null and rows_distinct fail 2 each and are warnings, and the other three pass.">
  </picture>
</p>

> [!TIP]
> **📖 [Pointblank: The Complete Guide](https://rich-iannone.github.io/pointblank-the-complete-guide/)** is a free book on data validation with Pointblank, now being written. It covers everything from first steps to advanced validation patterns and AI-assisted workflows.

<details>
<summary>📊 Book chapter progress</summary>
<br>

<!-- BOOK_PROGRESS_BEGIN -->
Overall: **49%** complete &mdash; 23 of 37 chapters have content

**Foundations**<br>
Intro: `███████████████` 100%<br>
Getting Started: `█████████████░░` 88%<br>
Inspecting Data: `███████████████` 100%<br>
Validation Workflow: `███████████████` 100%<br>
Analysis Loop: `██████████░░░░░` 65%<br>

**Building Validation Plans**<br>
Column Validations: `███████████████` 100%<br>
Aggregate Validations: `███████████░░░░` 71%<br>
Row Validations: `███████████░░░░` 72%<br>
Table Validations: `███████████████` 100%<br>
Missing Data: `███████████████` 100%<br>
Segmented Validation: `███████████░░░░` 75%<br>
Advanced Validation: `████████████░░░` 78%<br>

**Responding to Results**<br>
Thresholds & Actions: `███████████████` 100%<br>
Reports & Extracts: `████████████░░░` 81%<br>
Quality Scoring: `███████████░░░░` 75%<br>
Notifications & Observability: `███████████░░░░` 73%<br>

**AI-Assisted Validation**<br>
Semantic Validation: `████████████░░░` 80%<br>
AI Authoring: `███████████░░░░` 76%<br>

**Data Sources, Interfaces & Automation**<br>
Data Sources: `████████████░░░` 81%<br>
YAML Workflows: `█████████████░░` 83%<br>
Command Line: `█████████░░░░░░` 62%<br>
MCP Server: `█████░░░░░░░░░░` 34%<br>

**Data Contracts & Pipelines**<br>
Data Contracts: `███░░░░░░░░░░░░` 22%<br>
Pipelines: `░░░░░░░░░░░░░░░` 1%<br>

**Test Data Generation**<br>
Test Data Generation: `░░░░░░░░░░░░░░░` 1%<br>

**Clinical & Regulated Data**<br>
Clinical & CDISC: `░░░░░░░░░░░░░░░` 0%<br>
CDISC Conformance: `░░░░░░░░░░░░░░░` 0%<br>

**Industry Playbooks**<br>
Financial: `░░░░░░░░░░░░░░░` 0%<br>
Ecommerce: `░░░░░░░░░░░░░░░` 0%<br>
Data Engineering: `░░░░░░░░░░░░░░░` 0%<br>
Healthcare: `░░░░░░░░░░░░░░░` 0%<br>
Real-World Evidence: `░░░░░░░░░░░░░░░` 0%<br>
ML Monitoring: `░░░░░░░░░░░░░░░` 0%<br>
IoT Sensors: `░░░░░░░░░░░░░░░` 0%<br>
Insurance: `░░░░░░░░░░░░░░░` 0%<br>
Public Sector: `░░░░░░░░░░░░░░░` 0%<br>
Marketing: `░░░░░░░░░░░░░░░` 0%<br>

<!-- BOOK_PROGRESS_END -->

</details>

## Installation

```bash
pip install pointblank
```

or, from conda-forge:

```bash
conda install conda-forge::pointblank
```

Pointblank needs Python 3.10 or later, and a DataFrame library to work with. Extras add one, or the backend for a database:

```bash
pip install "pointblank[pl]"         # with Polars
pip install "pointblank[pd]"         # with Pandas
pip install "pointblank[duckdb]"     # DuckDB (and likewise postgres, mysql, sqlite, mssql,
                                     # snowflake, bigquery, databricks and pyspark)
```

Other extras turn on features: `generate` (plans drafted by an LLM), `mcp` (the MCP server), `otel` (OpenTelemetry), `geo` (geospatial checks), `cdisc` (clinical data standards) and `hydra` (composed YAML configs). The [installation guide](https://posit-dev.github.io/pointblank/user-guide/getting-started/installation.html) has the full list.

## Quick Start

This is the validation in the figure above. Each step checks one thing about the table, and the thresholds say how many failing values make a 'warning', an 'error' and a 'critical':

```python
import pointblank as pb

small_table = pb.load_dataset("small_table")

validation = (
    pb.Validate(small_table, thresholds=(1, 3, 5))
    .col_vals_gt("d", 100)
    .col_vals_le("c", 5)
    .col_vals_regex("b", r"^\d-[a-z]{3}-\d{3}$")
    .col_vals_ge("a", 3)
    .col_vals_not_null("c")
    .col_vals_in_set("f", ["low", "mid", "high"])
    .rows_distinct()
    .interrogate()
)

validation
```

In a notebook, `validation` shows the report (elsewhere, `validation.get_tabular_report().show("browser")` opens it in a browser):

<p align="center">
  <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/report.png" width="100%" alt="Pointblank's validation report for the Quick Start. A row for each of the seven steps shows the step's method and column, the values it checks against, its 13 test units and the number and share that pass and fail, filled circles for the warning, error and critical thresholds it exceeded, and a CSV button to download its failing rows. A colored strip on the left of each row gives its status: green for the three that pass, red for the critical col_vals_le step, yellow for the col_vals_ge error, and gray for the two warnings.">
</p>

Every result in the report can be had in code, too:

```python
validation.get_step_report(i=2)                  # step 2's failing rows, in context
validation.get_data_extracts(i=2, frame=True)    # the same rows, as a DataFrame
validation.get_sundered_data(type="pass")        # the rows that pass every step
validation.all_passed()                          # False
```

[Get started with Pointblank →](https://posit-dev.github.io/pointblank/user-guide/getting-started/quickstart.html)

## A method for every kind of check

Pointblank has 76 validation methods, from comparisons and patterns to aggregates, freshness, outliers, geometries and the quality of text for training a model. Each one can check many columns at once, run separately for each group of rows, or check a transformed copy of the table.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/catalog.light.svg" width="100%" alt="All 76 validation methods in nine colored groups: Comparisons (8, such as col_vals_gt and col_vals_between), Sets and patterns (6, such as col_vals_in_set and col_vals_regex), Missing values (9), Trends and outliers (4), Rows and tables (9, such as rows_distinct, col_schema_match and tbl_match), Custom and AI (5, such as col_vals_expr, col_vals_sql and prompt), Aggregates (15, the col_sum, col_avg and col_sd families), Text and ML (8, such as col_vals_text_quality and col_vals_no_pii), and Geospatial (12).">
  </picture>
</p>

Here's a plan for a table of in-game purchases. Its thresholds are shares of failing values (1%, 5% and 10%), and an action reports any step that sets off a warning:

```python
import polars as pl
import pointblank as pb

game_revenue = pb.load_dataset("game_revenue")

validation = (
    pb.Validate(
        game_revenue,
        tbl_name="game_revenue",
        thresholds=(0.01, 0.05, 0.10),
        actions=pb.Actions(warning="Step {step} ({type}): {n_failed} of {n} test units failed."),
    )
    .col_vals_not_null(pb.ends_with("_id"))                    # a step for each matching column
    .col_vals_regex("player_id", r"^[A-Z]{12}\d{3}$")
    .col_vals_gt("item_revenue", 0, segments="item_type")      # a step for each type of item
    .col_vals_expr(pl.col("time") >= pl.col("session_start"))  # any Polars expression
    .col_vals_not_outlier("session_duration", method="iqr")
    .rows_distinct(["player_id", "session_id", "time"])
    .col_sum_gt("item_revenue", 5_000)
    .interrogate()
)
```

```text
Step 8 (rows_distinct): 22 of 2000 test units failed.
```

An action can be any function, and `FinalActions` runs one when the whole validation is done: `pb.send_slack_notification()` posts the results to Slack, and `pb.emit_otel()` sends them to Grafana, Datadog and other monitoring tools through OpenTelemetry.

[Validation methods →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html) · [Thresholds →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/thresholds.html) · [Actions →](https://posit-dev.github.io/pointblank/user-guide/validation-plan/actions.html)

## Any table, and every kind of result

A plan doesn't depend on where the data is. Pass `Validate()` a DataFrame, a file or a glob of files, or a table in a database, and the checks run where the data lives, through [Narwhals](https://github.com/narwhals-dev/narwhals) and [Ibis](https://github.com/ibis-project/ibis). Then take the results in whatever form the next step needs.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/backends.light.svg" width="100%" alt="Thirteen kinds of data flowing into a single pb.Validate(data) plan: Polars, Pandas and PySpark DataFrames, CSV and Parquet files, and DuckDB, PostgreSQL, MySQL, SQLite, SQL Server, Snowflake, BigQuery and Databricks tables. Out of it flow nine kinds of result: the validation report, a report for each step, the failing rows, the data split into passing and failing rows, scores by quality dimension, results as JSON, a data card, alerts on Slack or OpenTelemetry, and a pass or fail for CI.">
  </picture>
</p>

```python
pb.Validate("sales.csv")                         # a CSV or Parquet file, or a glob of them
pb.Validate("duckdb:///warehouse.ddb::orders")   # a table in a database
pb.Validate(spark.table("orders"))               # a PySpark DataFrame
```

Reports come in 40 languages (`lang="fr"`, `lang="ja"`, ...), and a validation can score the table on quality dimensions like completeness and validity, compare its results with earlier runs, or describe the dataset in a data card.

[Validation reports →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/validation-reports.html) · [Step reports →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/step-reports.html) · [Quality scores →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/quality-dimensions-and-scoring.html)

## Find what changed between two tables

`pb.compare()` lines up the rows of two tables by a key and finds the rows that are missing, extra or changed, down to the values that differ. It's the check to run after refactoring a pipeline, migrating a table, or receiving a new extract.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.dark.svg">
    <img src="https://raw.githubusercontent.com/posit-dev/pointblank/main/assets/readme/compare.light.svg" width="100%" alt="pb.compare(source, target, keys='order_id') on two tables of orders. The rows are lined up by order_id: orders 1001, 1004 and 1005 match, the amount of order 1002 changed from 40.50 to 45.50, order 1003 is missing from the target, and order 1006 is extra. A verdict card reads DIFFERENT, 3 of 6 rows fail, with counts of 3 matching, 1 changed, 1 missing and 1 extra, and '1 of the 12 compared values differs'.">
  </picture>
</p>

```python
source = pl.DataFrame(
    {
        "order_id": [1001, 1002, 1003, 1004, 1005],
        "customer": ["Ana", "Ben", "Cho", "Dev", "Eli"],
        "amount": [25.00, 40.50, 12.75, 99.99, 5.00],
        "status": ["shipped", "shipped", "pending", "shipped", "cancelled"],
    }
)
target = pl.DataFrame(
    {
        "order_id": [1001, 1002, 1004, 1005, 1006],
        "customer": ["Ana", "Ben", "Dev", "Eli", "Fay"],
        "amount": [25.00, 45.50, 99.99, 5.00, 18.25],
        "status": ["shipped", "shipped", "shipped", "cancelled", "pending"],
    }
)

comparison = pb.compare(source, target, keys="order_id")
comparison.status_counts
```

```text
{'match': 3, 'changed': 1, 'missing': 1, 'extra': 1, 'dup_key': 0}
```

Comparisons handle tolerances, renamed columns and tables too large for memory. The same comparison is a validation step (`tbl_match()`, and `tbl_reconcile()` for totals that should agree), and `pb compare` runs it in a shell.

[Comparing tables →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-tables.html) · [Large files →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/comparing-large-files.html)

## YAML and the command line

A plan can live in a YAML file next to the code it guards. This is the Quick Start again:

```yaml
tbl: small_table
thresholds:
  warning: 1
  error: 3
  critical: 5
steps:
  - col_vals_gt:
      columns: d
      value: 100
  - col_vals_le:
      columns: c
      value: 5
  - col_vals_regex:
      columns: b
      pattern: '^\d-[a-z]{3}-\d{3}$'
  - col_vals_ge:
      columns: a
      value: 3
  - col_vals_not_null:
      columns: c
  - col_vals_in_set:
      columns: f
      set: [low, mid, high]
  - rows_distinct
```

`pb.yaml_interrogate("validation.yaml")` runs it from Python, and the `pb` command runs it from a shell or a CI job, where the exit code fails the build:

```bash
pb run validation.yaml --fail-on critical
```

<div align="center">
<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-complete-workflow.gif" width="100%" alt="A terminal session with the pb command: previewing a table, scanning it, reporting its missing values and running validations on it.">
</div>

The `pb` command also previews tables (`pb preview`), profiles them (`pb scan`), maps their missing values (`pb missing`), runs one-off checks (`pb validate data.csv --check rows-distinct`), compares tables (`pb compare`) and reports on many runs (`pb report`). Shared checks can be composed from parts with [Hydra](https://posit-dev.github.io/pointblank/user-guide/yaml/hydra-composition.html).

<details>
<summary>More terminal recordings</summary>

<br>

**Getting started with the CLI**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-getting-started.gif" width="100%" alt="Getting started with the pb command.">

**Exploring data**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-data-exploration.gif" width="100%" alt="Exploring data with pb preview, pb scan and pb missing.">

**Validating data**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-essential-validations.gif" width="100%" alt="Running validations with pb validate.">

**Using Polars**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-using-polars.gif" width="100%" alt="Running Polars expressions with pb pl.">

**CI/CD workflows**

<img src="https://posit-dev.github.io/pointblank/assets/termshow/cli-cicd-workflows.gif" width="100%" alt="Using exit codes from pb in a CI job.">

</details>

[YAML workflows →](https://posit-dev.github.io/pointblank/user-guide/yaml/yaml-validation-workflows.html) · [The `pb` CLI →](https://posit-dev.github.io/pointblank/user-guide/the-pointblank-cli/)

## Validation with an LLM

Not sure where to start with a table? `DraftValidation` sends an LLM a summary of the table (rather than the table itself) and gets back a plan you can run as it is, or adjust:

```python
pb.DraftValidation(game_revenue, model="anthropic:claude-opus-5")
```

`EditValidation` (and `pb edit` in a shell) revises an existing plan from an instruction in plain English, and the `prompt()` validation method checks each row against a rule that's hard to write as code: "the review's rating matches its text", say. With the [MCP server](https://posit-dev.github.io/pointblank/user-guide/integrations/mcp-quick-start.html), an AI assistant in VS Code or Positron can validate data for you.

[Drafting plans →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/draft-validation.html) · [The validation editor →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/ai-validation-editor.html)

## Data for training models

A model learns from everything in its training data: the boilerplate, the duplicates, and any rows of the test set that leaked in. Pointblank's checks for training data are ordinary validation steps, with the same reports, thresholds and actions as any other:

```python
corpus = pl.read_parquet("web_corpus.parquet")   # a document per row

validation = (
    pb.Validate(corpus, tbl_name="web_corpus")
    .col_vals_text_quality("text")   # the quality filters of the Gopher models
    .rows_near_distinct("text")      # documents that are nearly the same
    .col_vals_no_pii("text")         # email addresses, phone and card numbers
    .interrogate()
)

# The documents that pass, with one copy of each group of near duplicates
clean = validation.get_sundered_data(type="pass", duplicates="keep_first")
```

`check_splits()` looks for rows of a test set that are also in the training set, and for labels and distributions that differ between splits. `Ablation` finds out whether a step's failing rows actually hurt the model, by training it without them, and a data card (`to_data_card()`) describes the dataset with the validation as its evidence.

[Text checks →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/text-checks.html) · [RAG checks →](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/rag-checks.html) · [Checking splits →](https://posit-dev.github.io/pointblank/user-guide/table-comparison/checking-splits.html) · [Data ablation →](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/data-ablation.html)

## Realistic test data

`generate_dataset()` makes synthetic data from a schema, for pipelines without production data and for tests that need data of their own. Its 54 presets give names, addresses, emails, phone numbers and more that agree within a row, for any of 100 countries or a mix of them:

```python
schema = pb.Schema(
    name=pb.string_field(preset="name"),
    email=pb.string_field(preset="email"),
    city=pb.string_field(preset="city"),
    plan=pb.string_field(allowed=["free", "pro", "team"]),
)

pb.generate_dataset(schema, n=6, seed=1, country=["DE", "JP", "BR", "KE"])
```

```text
shape: (6, 4)
┌─────────────────┬──────────────────────────┬────────────┬──────┐
│ name            ┆ email                    ┆ city       ┆ plan │
│ ---             ┆ ---                      ┆ ---        ┆ ---  │
│ str             ┆ str                      ┆ str        ┆ str  │
╞═════════════════╪══════════════════════════╪════════════╪══════╡
│ Hiroko Iwata    ┆ hiwata@softbank.ne.jp    ┆ Kitakyushu ┆ free │
│ Yuko Miki       ┆ y_miki@docomo.ne.jp      ┆ Tokyo      ┆ free │
│ Nzioki Githui   ┆ nzioki991@icloud.com     ┆ Nanyuki    ┆ free │
│ Bastian Neuhaus ┆ b_neuhaus@yahoo.de       ┆ Cologne    ┆ free │
│ Patrícia Mendes ┆ patricia192@yahoo.com.br ┆ Campinas   ┆ pro  │
│ Nicole Schmidt  ┆ n_schmidt@arcor.de       ┆ Duisburg   ┆ team │
└─────────────────┴──────────────────────────┴────────────┴──────┘
```

A pytest fixture gives each test its own reproducible data, and `check_synthetic()` measures how closely synthetic data stands in for a real table.

[Generating test data →](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/generating-test-data.html) · [The pytest fixture →](https://posit-dev.github.io/pointblank/user-guide/test-data-generation/pytest-fixture.html)

## Contracts and pipelines

A data contract puts a table's schema and rules in one portable object, which can be written to YAML, kept in version control and enforced wherever the table crosses a boundary:

```python
contract = pb.Contract(
    name="orders",
    schema=pb.Schema(order_id="Int64", customer="String", amount="Float64", status="String"),
    steps=[
        pb.Step("col_vals_gt", columns="amount", value=0),
        pb.Step("col_vals_in_set", columns="status", set=["pending", "shipped", "cancelled"]),
        pb.Step("rows_distinct", columns_subset="order_id"),
    ],
)

contract.validate(target)
```

Contracts can be imported from JSON Schema, Frictionless, dbt and ODCS. A `Pipeline` enforces one contract on the input of a transformation and another on its output, and a `Standard` applies the same rules to every table in a directory or a database.

[Data contracts →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/contracts.html) · [Pipelines →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/pipelines.html) · [Data standards →](https://posit-dev.github.io/pointblank/user-guide/contracts-and-pipelines/data-standards.html)

## And more

| | |
| --- | --- |
| **Data inspection** | `preview()`, `col_summary_tbl()` and `missing_vals_tbl()` show a table before you validate it, and `DataScan` profiles it and spots drift between versions ([guide](https://posit-dev.github.io/pointblank/user-guide/data-inspection/col-summary-tbl.html)) |
| **Segments** | Run a step separately for each region, month or other group of rows ([guide](https://posit-dev.github.io/pointblank/user-guide/validation-plan/segmentation.html)) |
| **Coded missing values** | Treat codes like `-99` or `"refused"` as missing, by reason, with `MissingSpec` ([guide](https://posit-dev.github.io/pointblank/user-guide/validation-plan/validation-methods.html#structured-missingness-with-missing)) |
| **Nested data** | Check the fields of struct columns and the lengths and elements of lists ([guide](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/nested-data.html)) |
| **Geospatial data** | Check that coordinates and geometries are valid, inside a region, and in the expected CRS ([guide](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/geospatial-data.html)) |
| **History and trends** | Compare each run with earlier ones, and flag measures that drift from their usual values ([guide](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/comparing-with-earlier-runs.html)) |
| **Many validations** | Report on a set of validations together, or on the results files of scheduled jobs with `pb report` ([guide](https://posit-dev.github.io/pointblank/user-guide/post-interrogation/multiple-validations.html)) |
| **Reusable plans** | Share steps between plans, and write a plan out as Python or YAML ([guide](https://posit-dev.github.io/pointblank/user-guide/advanced-validation/composable-steps.html)) |
| **Metadata import** | Turn SPSS, Stata, SAS, Frictionless and Define-XML metadata into validations ([guide](https://posit-dev.github.io/pointblank/user-guide/metadata-import/metadata-import.html)) |
| **Clinical data** | Check SDTM and ADaM datasets against the CDISC standards, and run submission conformance rules ([guide](https://posit-dev.github.io/pointblank/user-guide/metadata-import/cdisc-validation.html)) |
| **Monitoring** | Send results to Grafana, Datadog and other tools through OpenTelemetry ([guide](https://posit-dev.github.io/pointblank/user-guide/integrations/otel-integration.html)) |
| **ccflow** | Run a validation as a model in a [ccflow](https://github.com/Point72/ccflow) workflow ([guide](https://posit-dev.github.io/pointblank/user-guide/integrations/ccflow-integration.html)) |

The [User Guide](https://posit-dev.github.io/pointblank/user-guide/) covers all of this, the [Demos](https://posit-dev.github.io/pointblank/examples/) show it at work, and the [API Reference](https://posit-dev.github.io/pointblank/reference/) documents every function.

## Join the community

We'd love to hear from you:

- [GitHub Issues](https://github.com/posit-dev/pointblank/issues) for bug reports and feature requests
- [Discord](https://discord.com/invite/YH7CybCNCQ) for discussions and help

There are many ways to contribute. Some take a few minutes (fixing a typo, improving the documentation, filing an issue for a feature or a problem) and others take more time (answering questions, or submitting a PR with code changes). Anything you can do is very much appreciated! The [contributing guidelines](https://github.com/posit-dev/pointblank/blob/main/.github/CONTRIBUTING.md) explain how to get started.

## Pointblank for R

There's also a version of Pointblank for R, which has been around since 2017 and is widely used in the R community. It's at [rstudio/pointblank](https://github.com/rstudio/pointblank).

## Code of Conduct

Please note that the Pointblank project is released with a [contributor code of conduct](https://www.contributor-covenant.org/version/2/1/code_of_conduct/). By participating in this project you agree to abide by its terms.

## License

Pointblank is licensed under the MIT license.

© Posit Software, PBC.

## Governance

This project is primarily maintained by [Rich Iannone](https://bsky.app/profile/richmeister.bsky.social). Other authors may occasionally assist with some of these duties.
