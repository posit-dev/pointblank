# Roadmap

## Planned -- Near Term

High-priority features that build on existing infrastructure.

### Checks on Nested Data (Done)

Done: field paths in `columns=` and `pb.col()`, and `pb.list_len()` and `pb.elements()` for list columns, in Python and YAML.

Struct and list columns can only be checked with a backend-specific expression in `col_vals_expr()` (e.g., `pl.col("s").struct.field("x") > 0`), and a path such as `columns="s.x"` fails. This is the most-requested feature in the Great Expectations tracker (fivetran/great_expectations#3975, \#2231), where it was declined.

- Struct field paths in `columns=` for the column-based methods (e.g., `columns="address.state"`)
- Checks on list columns: length, and conditions on all or any of the elements
- Built on the Narwhals `struct` and `list` namespaces so that it works across backends
- Field paths in YAML configs

### Checks Written in SQL (Done)

Done: `col_vals_sql()`, and `pb.where()` for a SQL filter in `pre=`, in Python and YAML.

A rule that's easiest to write as a SQL condition needs a Polars or Narwhals expression today. Writing checks in SQL is the most-upvoted idea in the Great Expectations discussions (fivetran/great_expectations#5082, issue \#2004, \#12088, \#12089).

Polars already turns a SQL condition into an expression with `pl.sql_expr()`, and `col_vals_expr(expr=pl.sql_expr("age >= 18 OR age IS NULL"))` works now. It also reads struct fields (`pl.sql_expr("s.x > 0")`), which ties in with nested data.

- A step (e.g., `col_vals_sql()`) that takes a condition that every row should meet, such as `"age >= 18 OR age IS NULL"`
- `pl.sql_expr()` for Polars and the backend's own SQL for Ibis tables
- pandas without converting the table to Polars, since the conversion can change types (e.g., `object` columns, nullable dtypes, `NaN` read as null): either DuckDB querying the DataFrame in place, or no SQL step for pandas at first
- Lets YAML configs have custom row checks without `allow_python`
- Notes on where the SQL dialects differ (Polars SQL vs. the database's)

### Outlier Checks

Scan profiles report outliers, but there's no validation step for them (fivetran/great_expectations#12003, discussion \#7161).

- `col_vals_not_outlier()` (or similar), with IQR and standard-deviation methods and a multiplier
- Failing rows reported like those of other row-based steps

### Blank Values

`col_vals_not_null()` passes empty and whitespace-only strings. The workarounds are `col_vals_regex(pattern=r"\S")` or a [MissingSpec](./reference/MissingSpec.md#pointblank.MissingSpec) with `""`, which doesn't catch whitespace (fivetran/great_expectations#12379).

- A `col_vals_not_blank()` step, or a `blank_is_null=` option for the null checks

### Distribution and Correlation Checks

Smaller checks asked for in the Great Expectations "Suggest an Expectation" thread (fivetran/great_expectations#4276).

- The share of each value of a categorical column, within a tolerance
- The correlation between two columns

### Multi-Table Relationship Checks

`col_vals_in_table()` checks foreign keys against one reference table (and finds orphaned keys). The next step is checking a set of related tables together.

- `pb.ValidateRelationships` or equivalent API for multi-table FK checks
- Cardinality checks (one-to-one, one-to-many) between related tables
- Cross-table aggregate validations across more than one reference table

### Drift Detection Follow-Ons

[DataScan](./reference/DataScan.md#pointblank.DataScan) profiles can be saved, loaded, and compared, with PSI and KS statistics for each column and a report of schema changes. What's left builds on that comparison.

- Distribution visualization
- Automatic validation generation from drift

### YAML Support for RAG Checks

Bring the RAG step bundles (`pb.rag.corpus_checks()` and `pb.rag.eval_checks()`) to YAML validation configs, as was done for the text checks.

### Rich Notification Ecosystem

Expand alerting beyond Slack to additional platforms.

- `send_email()` -- SMTP email notifications
- `trigger_webhook()` -- Generic webhook support
- `send_pagerduty()` -- PagerDuty incident creation
- `send_discord()` -- Discord webhooks
- `send_to_datadog()` -- Datadog events/metrics
- `send_to_opsgenie()` -- Opsgenie alerts

### Pipeline Integration Adapter

A concrete orchestrator integration to complement the Data-Engineering playbook.

- Dagster asset-check adapter
- dbt test adapter

### Validation Registry

Organizational catalog for sharing and discovering validation definitions.

- `pb.ValidationRegistry` for storing and retrieving validations
- Named validation lookup across teams
- Version tracking for validation definitions
- Integration with YAML-based validation configs

### Semantic Validation Enhancements

Improve the existing `.prompt()` LLM-based validation method.

- Batch processing optimization for LLM calls
- Advanced caching and cost optimization
- Fallback strategies for rate limits
- Custom prompt templates

### Test Data Generation Enhancements

Extend the existing [generate_dataset()](./reference/generate_dataset.md#pointblank.generate_dataset) capabilities.

- Edge case generation (boundaries, Unicode, etc.)
- Hypothesis integration for property-based testing

------------------------------------------------------------------------

## Planned -- Medium Term

Features that expand Pointblank's scope into new domains.

### AI-Powered Data Documentation

[Validate.to_data_card()](./reference/Validate.to_data_card.md#pointblank.Validate.to_data_card) writes a Hugging Face dataset card or a datasheet, with the validation's results as evidence of quality. The descriptions in it are still written by hand.

- AI-generated descriptions of the dataset and its columns
- More output formats (HTML, PDF, Quarto)
- Customizable documentation templates
- Incremental documentation updates

### Full Pipeline Integration Framework

First-class integration with additional data orchestration tools.

- Apache Airflow operators
- Prefect tasks and flows
- Luigi tasks
- Kedro hooks

### Data Observability Dashboard

Local web dashboard for monitoring data quality over time.

- Historical validation tracking in DuckDB/SQLite
- Trend visualization for data quality metrics
- Anomaly detection on validation metrics over time
- Alerting rules based on metric trends
- Exportable quality scorecards

------------------------------------------------------------------------

## Planned -- Long Term

Larger efforts for future milestones.

### VS Code Extension

Bring Pointblank directly into the IDE.

- Inline validation preview while writing code
- Validation report viewer in VS Code
- YAML validation schema with autocomplete
- Quick fix suggestions for validation errors
- Data preview with quality indicators

### Jupyter/Notebook Magic Commands

Delightful notebook validation experience.

- `%%pb_validate` cell magic
- `%pb_check` line magic for quick assertions
- `%pb_build` interactive validation builder widget
- `%pb_report` inline report rendering
- Automatic validation suggestions in notebooks

### Schema Inference & Serialization

Seamlessly move between data, schemas, and validations.

- Configurable inference for `Schema.from_table()`
- Export Schema to JSON Schema, Avro, SQL DDL, Pydantic
- Import Schema from Pydantic, SQL, Avro, JSON Schema
- `.with_rules_from_schema()` to auto-generate validation steps
- Schema diff and merge operations
- Schema evolution tracking

### Type Hints & Static Analysis

Enable static type checking for validated data.

- `pb.ValidatedFrame` wrapper with schema tracking
- Schema-aware type stubs for IDE support
- MyPy/Pyright plugin for static validation hints
- Integration with Polars/Pandas type systems
- Autocomplete for validated column names

### Plugin Architecture

Allow third-party extensions to hook into the validation pipeline.

- `@pb.register_validation` decorator for custom validations
- `@pb.register_action` for custom notification actions
- Plugin discovery and loading system
- Plugin marketplace/registry
- Plugin testing utilities

### Backend Expansion

Certify additional database and data lake backends.

- Snowflake (full certification)
- BigQuery (full certification)
- Databricks (full certification)
- Delta Lake
- Apache Iceberg
- Redshift
- ClickHouse

### Benchmarking & Performance

Establish Pointblank as the fastest Python validation library.

- Comprehensive benchmark suite
- Performance comparison with competitors
- Optimization for large datasets (streaming validation)
- Lazy evaluation optimization
- Parallel validation execution
