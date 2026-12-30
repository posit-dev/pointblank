---
name: pointblank
description: >
  Validate DataFrames and database tables with Pointblank. Covers the
  Validate workflow (plan, interrogate, report), column selectors, data
  backends (Polars, Pandas, PySpark, DuckDB, databases via Ibis),
  threshold levels, actions, and result extraction (including per-row
  failure flags). Use when building, running, or troubleshooting
  data-validation pipelines.
license: MIT
compatibility: Requires Python >=3.10.
metadata:
  author: rich-iannone
  version: "1.0"
  tags:
    - data-validation
    - data-quality
    - polars
    - pandas
    - duckdb
    - ibis
    - pyspark
---

# Pointblank

A data-validation library for Python. Define validation steps against a
table, execute them with `interrogate()`, then inspect results as a
rich tabular report or programmatically via pass/fail counts and
data extracts.

## Quick start

```python
import pointblank as pb

validation = (
    pb.Validate(data=pb.load_dataset("small_table"))
    .col_vals_gt(columns="d", value=100)
    .col_vals_not_null(columns="date_time")
    .col_vals_in_set(columns="f", set=["low", "mid", "high"])
    .interrogate()
)

validation  # displays the HTML validation report
```

## Skill directory structure

This skill ships with companion files for agent consumption:

```
skills/pointblank/
+-- SKILL.md                    <- This file
+-- references/
    +-- validation-methods.md   <- All col_vals_* / row / schema methods
    +-- column-selectors.md     <- col(), starts_with(), matches(), etc.
    +-- data-backends.md        <- Polars, Pandas, PySpark, DuckDB, Ibis, files
```

## When to use what

| I want to...                         | Use                                       |
| ------------------------------------ | ----------------------------------------- |
| Check column values meet a condition | `col_vals_gt/lt/eq/...`                   |
| Ensure no nulls in a column          | `col_vals_not_null`                       |
| Ensure no empty/whitespace strings   | `col_vals_not_blank`                      |
| Check values are in an allowed set   | `col_vals_in_set`, `col_vals_in_table`    |
| Match a regex pattern                | `col_vals_regex`                          |
| Check string lengths                 | `col_vals_str_len`                        |
| Validate table schema                | `col_schema_match`                        |
| Check row/column counts              | `row_count_match`, `col_count_match`      |
| Find duplicate rows                  | `rows_distinct`, `rows_near_distinct`     |
| Check data freshness                 | `data_freshness`                          |
| Check coded missing values           | `MissingSpec`, `col_missing_*`            |
| Check column sums/means/SDs          | `col_sum_*`, `col_avg_*`, `col_sd_*`      |
| Reconcile totals with a source       | `tbl_reconcile`                           |
| Combine multiple conditions          | `conjointly`                              |
| Run a custom check                   | `specially`                               |
| Use LLM-based validation             | `prompt`, `calibrate_prompt`              |
| Score rows with a model/function     | `col_vals_scored`, `pb.scorers`           |
| Check text quality, language, PII    | `col_vals_text_quality`, `col_vals_in_language`, `col_vals_no_pii` |
| Check text, chat, or RAG data        | `col_vals_token_len`, `col_vals_chat_format`, `pb.rag` |
| Check coordinates and geometries     | `col_vals_geo_valid`, `col_vals_geo_in_region`, `col_vals_geo_type`, `col_geo_crs_match`, `col_vals_geo_precision`, `col_vals_geo_not_stacked`, `col_vals_geo_speed`, `col_vals_geo_not_overlapping`, `col_vals_geo_coverage`, `col_vals_geo_not_dangling`, `col_vals_geo_noded`, `col_vals_geo_not_isolated`, `pb.geo` |
| Reuse a bundle of steps              | `Steps`, `add_steps`                      |
| Select columns by pattern            | `starts_with`, `contains`, `matches`      |
| Set failure thresholds               | `Thresholds`                              |
| Trigger actions on failure           | `Actions`, `FinalActions`                 |
| Get failing rows                     | `get_data_extracts`                       |
| Split data into pass/fail            | `get_sundered_data`                       |
| Flag the steps each row failed       | `get_row_flags`                           |
| Profile a dataset first              | `DataScan`                                |
| Compare two tables (diff)            | `compare`, `tbl_match(keys=...)`          |
| Define validation in YAML            | `yaml_interrogate`                        |
| Keep each run's results as JSON      | `write_results`, `read_results`           |
| Compare with earlier runs            | `Validate(history=)`, `baseline`, `anomaly`, `trend` |
| Find outliers in a column            | `col_vals_not_outlier` (`window=` for a trend) |
| Compare a run with reference runs    | `col_vals_within_runs`                    |
| Enforce contracts in a pipeline      | `Contract`, `Pipeline`                    |
| Apply one plan to many tables        | `Standard`, `tbl_matches`, `in_schema`    |
| Generate test data                   | `Schema.generate`, field classes          |
| Draft validation with an LLM         | `DraftValidation`                         |
| See which checks matter to a model   | `Ablation`                                |
| Check splits or synthetic data       | `check_splits`, `check_synthetic`         |
| Write a dataset card                 | `to_data_card`                            |

## Core concepts

### The Validate workflow

Every validation follows three phases:

1. **Plan** -- Create a `Validate` object with a data source and chain
   validation methods to define steps.
2. **Interrogate** -- Call `.interrogate()` to execute all steps against
   the data.
3. **Report** -- View results with the built-in HTML report (just
   evaluate the object), or extract results programmatically.

```python
import pointblank as pb

validation = (
    pb.Validate(data=df, tbl_name="orders", label="Daily order check")
    .col_vals_gt(columns="amount", value=0)
    .col_vals_not_null(columns="customer_id")
    .col_vals_between(columns="quantity", left=1, right=1000)
    .interrogate()
)
```

### Data backends

Pointblank works with multiple table types through the same API:

| Backend     | How to supply data                                                  |
| ----------- | ------------------------------------------------------------------- |
| Polars      | `pl.DataFrame` or `pl.LazyFrame`                                    |
| Pandas      | `pd.DataFrame`                                                      |
| DuckDB      | `ibis.Table` via `pb.connect_to_table("duckdb://...::table")`       |
| PostgreSQL  | `ibis.Table` via `pb.connect_to_table("postgresql://...")`          |
| MySQL       | `ibis.Table` via `pb.connect_to_table("mysql://...")`               |
| SQLite      | `ibis.Table` via `pb.connect_to_table("sqlite://...")`              |
| Snowflake   | `ibis.Table` via `pb.connect_to_table("snowflake://...")`           |
| PySpark     | `pyspark.sql.DataFrame`                                             |
| CSV/Parquet | File path string: `"data/orders.csv"`, `"s3://bucket/file.parquet"` |

```python
tbl = pb.connect_to_table("duckdb:///path/to/warehouse.ddb::sales")
validation = pb.Validate(data=tbl).col_vals_gt(columns="revenue", value=0).interrogate()
```

### Column selectors

Instead of naming columns one by one, use selectors to target groups:

```python
from pointblank import col, starts_with, ends_with, contains, matches, everything

# All columns starting with "price"
.col_vals_gt(columns=starts_with("price"), value=0)

# Combine selectors with operators
.col_vals_not_null(columns=starts_with("id") | ends_with("_key"))

# Exclude columns
.col_vals_not_null(columns=everything() - matches("_tmp$"))
```

Selectors: `col()`, `starts_with()`, `ends_with()`, `contains()`,
`matches()`, `everything()`, `first_n()`, `last_n()`.

Operators: `&` (and), `|` (or), `-` (difference), `~` (not).

A field of a struct column is given by its path (`columns="address.country"`,
`pb.col("customer.id")`), and the lengths and elements of a list column by
`pb.list_len("items")` and `pb.elements("items.price")` (with `how="any"`
for at least one element) in `columns=`. A point made from longitude and
latitude columns is `pb.geo.point(lon="lon", lat="lat")`, and the measures
of a geometry column are `pb.geo.area()`, `length()`, `n_points()`, `x()`,
`y()`, `inscribed_radius()`, and `clearance()` (`geodesic=True` gives
areas and lengths in metres).

### Thresholds and actions

Set failure thresholds at three severity levels:

```python
validation = (
    pb.Validate(
        data=df,
        thresholds=pb.Thresholds(warning=0.05, error=0.10, critical=0.25),
        actions=pb.Actions(
            warning="Step {step}: {col} has warnings",
            critical=pb.send_slack_notification(webhook_url="..."),
        ),
    )
    .col_vals_gt(columns="amount", value=0)
    .interrogate()
)
```

Threshold values: `<1` = fraction of failing rows, `>=1` = absolute
count, `True` = any failure (equivalent to 1).

Per-step thresholds override the global setting.

### Extracting results

```python
validation.all_passed()          # True if every step passed
validation.n_passed(i=1)         # count of passing units in step 1
validation.f_failed(i=2)         # fraction of failing units in step 2

# Get the rows that failed step 1
extracts = validation.get_data_extracts(i=1, frame=True)

# Split data into passing and failing subsets
pass_df = validation.get_sundered_data(type="pass")
fail_df = validation.get_sundered_data(type="fail")

# Keep every row, with a pb_failed_<i>_ column per step plus
# pb_n_failed_ and pb_row_score_ (share of the row's checks passed)
flags = validation.get_row_flags()

# JSON report for downstream systems
json_str = validation.get_json_report()
```

### Reporting

```python
# Full HTML report (default display)
validation.get_tabular_report()

# Per-step detail report
validation.get_step_report(i=1, limit=20)

# Customize report sections
validation.get_tabular_report(
    title="Nightly Checks",
    incl_header=True,
    incl_footer=True,
    incl_footer_timings=True,
)
```

### Serialization

Save and reload validation objects for auditing or scheduling:

```python
pb.write_file(validation, filename="nightly_check.pb")
restored = pb.read_file("nightly_check.pb")
```

To keep the results of each run (e.g., of a nightly job), write a
results file: plain JSON with the run's metadata and every step's
results (no table or extracts), safe to read from any source:

```python
pb.write_results(validation, filename="2026-11-28", path="results",
                 metadata={"job": "nightly"})
restored = pb.read_results("results/2026-11-28.json")
restored.get_tabular_report()   # same reports, verdicts, health score
```

Steps that measure a value (`row_count_match`, `col_count_match`,
`col_pct_null`, `col_sum_*`/`col_avg_*`/`col_sd_*`) also record it in the
file as `measure` (with a `measure_key` shared by steps measuring the same
thing), so a directory of results files is the history of each measure.

Those steps can compare the measure with its earlier values instead of a
fixed value: give the earlier runs with `history=` (a directory, glob, or
list of results files, or a `MultiValidate`) and use `pb.baseline()` as
the value. Runs of the same `tbl_name` that ended before this one are used:

```python
validation = (
    pb.Validate(data=df, tbl_name="orders", history="results/")
    .row_count_match(count=pb.baseline(), tol=0.1)          # within 10% of the last run
    .col_sum_ge(columns="amount", value=pb.baseline(stat="median", window=7), tol=0.2)
    .col_pct_null(columns="email", p=pb.baseline(min_runs=3), tol=0.01)
    .interrogate()
)
pb.write_results(validation, filename=f"{today}_orders", path="results")  # history for next time
```

`stat=` is `"last"` (default), `"mean"`, `"median"`, `"min"`, or `"max"`;
`window=` uses the last N runs that have the measure; with fewer than
`min_runs=` (default 1) earlier runs, the step passes with a "No baseline
yet" note. The report shows the value as `101 (baseline)`, with a note on
where it came from. `tbl_name=` and `history=` are required with a
baseline, and a `history=` directory that doesn't exist yet is empty.
Not allowed in row-wise checks like `col_vals_gt()` (`TypeError`).

To check that a measure is in the normal range of the earlier runs (no
tolerance to choose), use `pb.anomaly()` instead:

```python
validation = (
    pb.Validate(data=df, tbl_name="orders", history="results/")
    .row_count_match(count=pb.anomaly())                     # median ± 3 scaled MADs, last 30 runs
    .col_sum_eq(columns="amount", value=pb.anomaly(method="iqr", k=1.5))
    .col_pct_null(columns="email", p=pb.anomaly(method="zscore", window=14))
    .interrogate()
)
```

`method=` is `"mad"` (default, median ± k × 1.4826 × MAD, k=3), `"iqr"`
(quartiles ± k × IQR, k=1.5), or `"zscore"` (mean ± k × SD, k=3);
`window=` (default 30, `None` for all) and `min_runs=` (default 5) work
as for `baseline()`. The range is clipped to possible values (counts are
whole numbers ≥ 0, a fraction of nulls is in [0, 1]). The report shows
`94 – 108 (normal range)`, and the step report the range and its center.
Only with `row_count_match`, `col_count_match`, `col_pct_null`, and the
`_eq` aggregate methods; not with `tol=` or `inverse=True` (`ValueError`).

For row-wise checks, thresholds can also be relative to the earlier runs:
`trend=` of `Thresholds` adds a rise (in points of the fraction) for each
level, compared with the usual fraction of failing test units of the step:

```python
validation = (
    pb.Validate(
        data=df, tbl_name="customers", history="results/",
        thresholds=pb.Thresholds(warning=0.05, error=0.10, trend=pb.trend(warning=0.02)),
    )
    .col_vals_not_null(columns="email")   # 4% failing, usually 1%: warning reached
    .interrogate()
)
```

A level is reached at `f_failed >= fixed` or `f_failed >= usual + rise`;
the usual value is the `stat=` (default `"median"`) of the last `window=`
(default 7) runs, matched by step key, and needs `min_runs=` (default 3)
of them, else only the fixed thresholds apply. A level can have only a
rise. A reached rise adds a "Trend" note; the header shows `0.05 ↑0.02`.
In YAML: `thresholds: {warning: 0.05, trend: {warning: 0.02}}`.

A validation read with `read_results()` has no table or runnable plan:
`interrogate()`, `get_data_extracts()`, `get_sundered_data()`,
`get_row_flags()`, `get_step_report()`, `to_code()` and `to_yaml()` raise
an error. Functions and expressions (e.g., `pre=`) come back as text,
except a `pb.where()` filter, which comes back as itself.

### Multiple validations

Roll up many interrogated validations (e.g., parallel jobs, or one job
over several days) into one report and one verdict:

```python
multi = pb.MultiValidate(validation_1, validation_2)  # or PipelineResults
multi = pb.MultiValidate.from_files("results/*.json")  # write_results() files (or trusted .pkl)
multi = multi.filter(tbl_name="orders", metadata={"env": "prod"})  # keep matching runs

multi.get_tabular_report().write_html("report.html")  # each run in a collapsible section
multi.get_tabular_report(mode="wide")     # steps by runs (matched by step key), trend, change
multi.get_tabular_report(mode="wide", values="measure")  # measures by runs, normal range shaded
multi.get_tabular_report(mode="summary")  # a row per run, most severe first
multi.get_tabular_report(mode="summary", by="tbl_name")  # latest run per table, RUNS, trend
multi.get_dataframe()                     # one row per run and step (+ measure, baseline,
                                          # baseline_lower, baseline_upper)
multi.get_dataframe(shape="wide")         # one row per step, a fraction-passed column per run
multi.get_dataframe(shape="summary", by="tbl_name")  # the summary as data (in run order)
multi.get_dataframe(shape="dimensions")   # one row per run and dimension (n_passed, n, score)
multi.all_passed(), multi.above_threshold(level="error")
multi.get_health_score(by="tbl_name")
multi.get_dimension_scores(by="run")      # {1: {"completeness": 99.0, ...}, 2: {...}}
multi.get_scorecard()                     # per dimension: latest score, trend, change, units
multi.assert_below_threshold(level="error")  # fail a CI job
```

From the terminal, `pb report` reads results files (JSON only, never
pickles) from files, directories, or globs:

```bash
pb report results/                                  # summary table of runs
pb report results/ --by tbl_name --fail-on error    # latest run per table; exit 1 if it failed
pb report "results/*_orders.json" --mode wide       # steps by runs
pb report results/ --values measure                 # measures by runs (implies --mode wide)
pb report results/ -o report.html                   # save the HTML report (--mode summary|wide|long)
pb run checks.yaml --write-results results/         # write a results file per validation
```

### Data standards

Write a plan once and apply it to many tables (a dict of tables, an
Ibis connection or connection string, a directory of CSV/Parquet files,
a glob, or a list of files). Each table gets its own validation:

```python
email_standard = pb.Standard(
    name="email-fields", version="1.0.0", owner="governance",
    steps=[pb.Step("col_vals_not_null", columns=pb.matches("email"))],  # or a Steps object
    applies_to=pb.in_schema("marts") & ~pb.tbl_ends_with("_tmp"),       # default: every table
)
email_standard.find_tables(con)          # names apply() would validate (reads nothing)
result = email_standard.apply(con)       # StandardResult (a MultiValidate, a run per table)
result.passed, result.failing_tables(), result.not_applicable_tables()
result["marts.customers"]                # that table's Validate; result.tables is a dict
result.errors                            # {name: exception} for tables that couldn't be read
result.get_health_score(by="tbl_name")   # and every other MultiValidate report
email_standard.validate(tbl, tbl_name="orders")  # one table; to_validate() to add steps first
```

A selector that matches no columns of a table makes the step inactive
("Not applicable", and `N/A` in the report), not an error; a missing
column named with a string is still an evaluation error. Tables outside
the default schema are listed only for schemas named with `in_schema()`,
and are named `schema.table`.

Standards are kept as YAML (selectors become `python:` blocks, read
without `allow_python=`), and a directory of them is a registry:

```python
email_standard.to_yaml("standards/email-fields.yaml")   # returns the YAML text too
pb.Standard.from_yaml("standards/email-fields.yaml")    # to_dict()/from_dict() as well
registry = pb.StandardsRegistry("standards/")           # subdirectories too; unique names
registry.list_standards(); registry["email-fields"]
results = registry.apply_all(con)                       # {name: StandardResult}
```

```bash
pb standard apply standards/ --source duckdb:///warehouse.ddb --fail-on error
pb standard apply email-fields.yaml -s landing/ -o report.html --write-results results/
pb standard tables standards/ -s landing/               # what each standard would validate
pb standard list standards/
```

With a directory of standards, `-o` and `--write-results` are
directories (a report and a results subdirectory per standard). A table
that couldn't be read fails `--fail-on` at any level.

## Related skills

| Skill               | When to use it                                    |
| ------------------- | ------------------------------------------------- |
| write-validation    | Detailed guidance on choosing and composing steps |
| define-contracts    | Contract and Pipeline boundary validation         |
| scan-and-profile    | Profile data before writing validation rules      |
| validate-yaml       | Define validation plans in YAML                   |
| generate-data       | Create synthetic test data from schemas           |
| draft-validation    | LLM-assisted validation drafting and editing      |
| check-training-data | Text/RAG/ML data checks, ablation, data cards     |

## Gotchas

1. **Call `.interrogate()` last.** Validation methods only define steps;
   nothing executes until `interrogate()` is called.
2. **Column selectors are case-insensitive by default.** Pass
   `case_sensitive=True` to `starts_with()`, `contains()`, etc. if
   needed.
3. **Threshold fractions vs counts.** A threshold of `0.05` is reached
   when 5% or more of test units fail; a threshold of `5` is reached
   when 5 or more fail.
4. **`na_pass=False` is the default.** Null values count as failures
   unless you set `na_pass=True`.
5. **Database tables require Ibis.** Use `pb.connect_to_table()` with a
   connection string to get an Ibis table object.
6. **File paths work directly.** Pass `"data.csv"` or `"data.parquet"`
   as `data=` and Pointblank reads it automatically.
7. **Reports render as HTML.** In notebooks, just evaluate the Validate
   object. In scripts, call `get_tabular_report()` explicitly.
