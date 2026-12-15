# Changelog

This changelog is generated automatically from
[GitHub Releases](https://github.com/posit-dev/pointblank/releases).

# v1.4.0

*2026-12-14* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v1.4.0)

Pointblank `v1.4.0` adds tools for tracking data quality across many validation runs. `MultiValidate` reports on many runs together, `write_results()` saves a run as a portable JSON results file, and `history=`, `pb.baseline()` and `trend()` compare a run with the runs before it. `Standard` applies one validation plan to many tables. There are also new checks: row conditions written in SQL, nested struct and list columns, blank strings, and the metrics of ML training runs. YAML configs can now be composed with Hydra. Many fixes make NaN handling, PyArrow and other backends, and the table comparison reports more reliable.

### New Features

* **`MultiValidate`** --- Collects interrogated validations (given directly, from pipelines, or read from files) and reports on them together. The long report puts each run in a collapsible section. The wide report has a row for each step and a column for each run, with a trend chart. The summary report lists the runs that need attention first. `get_dataframe()` gives the same data as a table, and `filter()` picks out runs by table, label or metadata. ([\#605](https://github.com/posit-dev/pointblank/issues/605), [\#607](https://github.com/posit-dev/pointblank/issues/607), [\#610](https://github.com/posit-dev/pointblank/issues/610), [\#611](https://github.com/posit-dev/pointblank/issues/611))
* **Dimension scores over time** --- `MultiValidate.get_dimension_scores(by=)` and `get_scorecard()` follow a table's data quality dimension scores across runs, with trends and the change from the previous run. ([\#618](https://github.com/posit-dev/pointblank/issues/618))
* **Portable results files** --- `pb.write_results()` and `pb.read_results()` save a run's results as a small, versioned, plain JSON file and load it back. The files are safe to read from any source, unlike pickles. They record what count, null-fraction and aggregate steps measured, and `pb run --write-results DIR` writes them from the CLI. ([\#608](https://github.com/posit-dev/pointblank/issues/608), [\#611](https://github.com/posit-dev/pointblank/issues/611), [\#635](https://github.com/posit-dev/pointblank/issues/635))
* **`pb report` CLI command** --- Reads results files and prints the summary, wide or long report in the terminal. It can also save the HTML report with `-o` and exit with an error with `--fail-on`. ([\#610](https://github.com/posit-dev/pointblank/issues/610), [\#636](https://github.com/posit-dev/pointblank/issues/636))
* **Stable step keys** --- Each step gets a key that identifies it across runs and sessions. Changing thresholds, actions, briefs or labels doesn't change the key, so a step keeps its identity in multi-run reports even when its step number changes. ([\#606](https://github.com/posit-dev/pointblank/issues/606))
* **Comparing with earlier runs** --- With `Validate(history=)` and `pb.baseline()`, `row_count_match()`, `col_count_match()`, `col_pct_null()` and the aggregate methods can compare a measure with its value in earlier runs (the last value, or the mean, median, lowest or highest value over a window) instead of a fixed value. ([\#612](https://github.com/posit-dev/pointblank/issues/612))
* **Trend thresholds** --- `pb.Thresholds(trend=pb.trend(...))` sets a threshold level for a step when its failure rate rises by a given number of points above its usual value in earlier runs. ([\#617](https://github.com/posit-dev/pointblank/issues/617))
* **Data standards** --- `Standard` applies one validation plan to every matching table in a source, using table selectors such as `tbl_starts_with()` and `in_schema()`. A database, a directory or a dict of tables can be the source. Standards can be saved to YAML, kept in a `StandardsRegistry`, and run with `pb standard apply`. The validation report header also now shows a pass/fail verdict. ([\#620](https://github.com/posit-dev/pointblank/issues/620), [\#621](https://github.com/posit-dev/pointblank/issues/621))
* **Hydra composition for YAML configs** --- With the new `hydra` extra, a YAML config with a `defaults:` list is composed from parts kept in separate files, so shared checks and thresholds are written once. `hydra_ablation()` sets up data ablation experiments from Hydra-composed configs. ([\#566](https://github.com/posit-dev/pointblank/issues/566), [\#623](https://github.com/posit-dev/pointblank/issues/623), [\#640](https://github.com/posit-dev/pointblank/issues/640), [@timkpaine](https://github.com/timkpaine))
* **`col_vals_sql()`** --- Checks each row against a SQL condition (e.g., `"end_date >= start_date OR end_date IS NULL"`) in the SQL of the table's own backend. ([\#627](https://github.com/posit-dev/pointblank/issues/627))
* **`pb.where()`** --- Makes a `pre=` function that keeps the rows where a SQL condition is true, e.g., `pre=pb.where("status = 'paid'")`. It works in YAML without `allow_python`. ([\#628](https://github.com/posit-dev/pointblank/issues/628))
* **Checks on nested data** --- A struct field can be named by its path (e.g., `"address.country"`) wherever a column name goes. The new `pb.list_len()` and `pb.elements()` check the lengths and elements of list columns. ([\#629](https://github.com/posit-dev/pointblank/issues/629))
* **Blank string checks** --- `col_vals_not_blank()` and `col_vals_blank()` check for strings that are empty or only whitespace. `MissingSpec(blank_is_missing=True)` and `rows_complete(blank_is_null=True)` can also count blank strings as missing. ([\#632](https://github.com/posit-dev/pointblank/issues/632))
* **Checks for ML training runs** --- `col_vals_not_outlier()` fails values outside a column's normal range, over the whole column or against a rolling window. `col_vals_within_runs()` compares a run with reference runs. They come with a new `training_runs` dataset. ([\#634](https://github.com/posit-dev/pointblank/issues/634))
* **RAG step bundles in YAML** --- `rag.corpus_checks:` and `rag.eval_checks:` can be used as step entries in YAML validation configs. ([\#633](https://github.com/posit-dev/pointblank/issues/633))
* **Reference files for `DraftValidation`** --- The new `attachments=` argument takes images or PDFs (a data dictionary, a schema diagram, a specification), and the drafted plan follows the expectations they describe. ([\#603](https://github.com/posit-dev/pointblank/issues/603))
* **Databricks provider** --- A `databricks` provider is available for the AI features, and the `openai` provider now uses `OPENAI_BASE_URL`, so OpenAI-compatible servers can be used. ([\#604](https://github.com/posit-dev/pointblank/issues/604))

### Enhancements

* The EXT column of the validation report can be left out with `get_tabular_report(incl_extracts=False)` or `pb.config(report_incl_extracts=False)`, for reports rendered to static formats such as PDF. ([\#650](https://github.com/posit-dev/pointblank/issues/650), [@timkpaine](https://github.com/timkpaine))
* Pointblank now requires Great Tables 1.3.0 or later (and Narwhals 2.11 or later). A string that can't be read as a table is now rejected where it's given rather than failing at interrogation. ([\#653](https://github.com/posit-dev/pointblank/issues/653))
* The table comparison reports now show changed values more clearly, align their row samples, label the key column, and reflect how different the tables are. Table comparison also handles tolerances, mixed types and more backends better. ([\#585](https://github.com/posit-dev/pointblank/issues/585), [\#588](https://github.com/posit-dev/pointblank/issues/588), [\#589](https://github.com/posit-dev/pointblank/issues/589), [\#651](https://github.com/posit-dev/pointblank/issues/651))

### Bug Fixes

* NaN is now counted as missing in schema inference, `missing_vals_tbl()`, `DataScan` and `col_summary_tbl()` on every backend. On a DuckDB column with NaN or inf, `col_sd_*()` now reports an evaluation error. ([\#562](https://github.com/posit-dev/pointblank/issues/562), [@SAMARTHJAISWAL](https://github.com/SAMARTHJAISWAL); [\#572](https://github.com/posit-dev/pointblank/issues/572), [\#574](https://github.com/posit-dev/pointblank/issues/574), [\#614](https://github.com/posit-dev/pointblank/issues/614), [\#616](https://github.com/posit-dev/pointblank/issues/616), [@DG47](https://github.com/DG47); [\#579](https://github.com/posit-dev/pointblank/issues/579))

* The `P5` statistic in `col_summary_tbl()` and `DataScan` is now the 5th percentile. ([\#576](https://github.com/posit-dev/pointblank/issues/576), [@DG47](https://github.com/DG47))

* PyArrow tables now work in `schema_from_tbl()`, `preview()`, `Schema`, `col_schema_match()`, and with `segments=` and `pre=`. They're also detected when Ibis isn't installed. ([\#564](https://github.com/posit-dev/pointblank/issues/564), [\#586](https://github.com/posit-dev/pointblank/issues/586), [@draarivpatel-ui](https://github.com/draarivpatel-ui); [\#593](https://github.com/posit-dev/pointblank/issues/593), [@tushar-mahalya](https://github.com/tushar-mahalya); [\#599](https://github.com/posit-dev/pointblank/issues/599), [\#622](https://github.com/posit-dev/pointblank/issues/622), [@Jefferyjia](https://github.com/Jefferyjia))

* `schema_from_tbl()` now supports Polars LazyFrames and PySpark DataFrames, and checksum specs (such as `isbn`, `vin` and `credit_card`) now run on Polars LazyFrames. ([\#564](https://github.com/posit-dev/pointblank/issues/564), [\#662](https://github.com/posit-dev/pointblank/issues/662), [@DG47](https://github.com/DG47))

* `Schema` now gives Ibis tables Ibis's dtype names on every backend. ([\#602](https://github.com/posit-dev/pointblank/issues/602))

* The MCP server's output export now works for Polars data. ([\#587](https://github.com/posit-dev/pointblank/issues/587), [@draarivpatel-ui](https://github.com/draarivpatel-ui))

* NumPy nanosecond datetimes are now kept as datetimes in exports. ([\#631](https://github.com/posit-dev/pointblank/issues/631), [@DG47](https://github.com/DG47))

* Positional and multiset table comparisons with no columns in common no longer pass. `tbl_match()` and `tbl_reconcile()` steps that can't be set up now end with an error note, and `columns_subset=` accepts tuples. ([\#580](https://github.com/posit-dev/pointblank/issues/580), [\#600](https://github.com/posit-dev/pointblank/issues/600))

* The aggregate methods now accept `col()` and column selectors. ([\#601](https://github.com/posit-dev/pointblank/issues/601))

* A one-country `country=` list or dict in `generate_dataset()` is now treated like a plain country code. ([\#590](https://github.com/posit-dev/pointblank/issues/590))

* Several validation report problems were fixed:

  * Briefs are now filled in before interrogation, and the `segments=` spec is shown in the SEGMENT label.
  * The header no longer shows an empty label.
  * Two set translations were corrected.
  * The column summary report was tidied up.
  * Report pages now keep their language and have their own ids.
  * Edge-case numbers are now formatted correctly.

  ([\#569](https://github.com/posit-dev/pointblank/issues/569), [\#570](https://github.com/posit-dev/pointblank/issues/570), [\#577](https://github.com/posit-dev/pointblank/issues/577), [\#594](https://github.com/posit-dev/pointblank/issues/594), [\#641](https://github.com/posit-dev/pointblank/issues/641), [\#643](https://github.com/posit-dev/pointblank/issues/643))

* Dates and datetimes can now be compared with time-zone-aware datetime columns. ([\#643](https://github.com/posit-dev/pointblank/issues/643))

* Many edge cases found while hardening the release were fixed:

  * Results files, history reading and the new validation methods.
  * Comparison tables, extracts and SQL comments in reports.
  * Set checks on mismatched types, and selection by column names in different letter cases.
  * The data inspection functions, thresholds, actions and step counts.
  * Aggregates, schema inference and segments.
  * Post-interrogation outputs, CLI commands, and `add_steps()`.
  * Contract and pipeline fields, and the contract adapters.

  ([\#624](https://github.com/posit-dev/pointblank/issues/624), [\#625](https://github.com/posit-dev/pointblank/issues/625), [\#635](https://github.com/posit-dev/pointblank/issues/635), [\#636](https://github.com/posit-dev/pointblank/issues/636), [\#637](https://github.com/posit-dev/pointblank/issues/637), [\#644](https://github.com/posit-dev/pointblank/issues/644), [\#645](https://github.com/posit-dev/pointblank/issues/645), [\#646](https://github.com/posit-dev/pointblank/issues/646), [\#652](https://github.com/posit-dev/pointblank/issues/652), [\#655](https://github.com/posit-dev/pointblank/issues/655), [\#656](https://github.com/posit-dev/pointblank/issues/656), [\#657](https://github.com/posit-dev/pointblank/issues/657), [\#658](https://github.com/posit-dev/pointblank/issues/658), [\#659](https://github.com/posit-dev/pointblank/issues/659), [\#660](https://github.com/posit-dev/pointblank/issues/660))

### Documentation

* The Quickstart guide was rewritten and the project homepage was improved. ([\#563](https://github.com/posit-dev/pointblank/issues/563), [\#568](https://github.com/posit-dev/pointblank/issues/568))
* The docs are now built with Quarto 2. ([\#648](https://github.com/posit-dev/pointblank/issues/648), [\#649](https://github.com/posit-dev/pointblank/issues/649))
* The YAML and Hydra composition docs were expanded. ([\#623](https://github.com/posit-dev/pointblank/issues/623))
* `config()` now has a reference page. ([\#654](https://github.com/posit-dev/pointblank/issues/654))
* The old blog posts now redirect to the Posit Open Source blog. ([\#595](https://github.com/posit-dev/pointblank/issues/595))

### Maintenance

* pyrefly type checks were added to CI. ([\#581](https://github.com/posit-dev/pointblank/issues/581), [@tylerriccio33](https://github.com/tylerriccio33))
* The test suite now runs faster. ([\#609](https://github.com/posit-dev/pointblank/issues/609), [@FBruzzesi](https://github.com/FBruzzesi))
* The CI configuration was cleaned up. ([\#578](https://github.com/posit-dev/pointblank/issues/578), [@tylerriccio33](https://github.com/tylerriccio33))
* The HTML report snapshots no longer depend on Great Tables releases. ([\#565](https://github.com/posit-dev/pointblank/issues/565), [@FBruzzesi](https://github.com/FBruzzesi); [\#647](https://github.com/posit-dev/pointblank/issues/647))
* Coverage's sysmon fallback warning is now silenced on Python 3.10 and 3.11. ([\#638](https://github.com/posit-dev/pointblank/issues/638), [\#639](https://github.com/posit-dev/pointblank/issues/639))

# v1.3.0

*2026-11-12* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v1.3.0)

Pointblank `v1.3.0` is about the quality of the data used to train and evaluate models. The new `pb.Ablation` measures what each validation step is worth to a model: it retrains the model without the rows that a step flags and compares the result with dropping random rows. `col_vals_scored()` validates rows by their scores from embedding models, rerankers, classifiers and other models, and new text checks find low-quality text, near-duplicates, benchmark contamination, and personal information. `check_splits()` and `check_synthetic()` check dataset splits and synthetic data, and `to_data_card()` writes a dataset card backed by the validation. The release also makes the null checks treat `NaN` the same way on every backend and makes the code that `to_code()` and `yaml_to_python()` generate more reliable.

### New Features

* **Data ablation** --- `pb.Ablation` trains your model on the table with each step's failing rows removed, then compares each version with removing the same number of random rows. It reports paired intervals with Holm-adjusted verdicts (helps, hurts or inconclusive). The strategies are `drop_each()`, `drop_steps()`, `drop_all()`, `drop_all_but_each()` (what each step adds on top of the others), and `drop_groups()`. There's also a `plan()` dry run, a compact report, and `get_effects()` and `to_json()` for the results. ([\#534](https://github.com/posit-dev/pointblank/issues/534), [\#535](https://github.com/posit-dev/pointblank/issues/535))

* **Ablation for production pipelines** --- Ablations can be exported, trained elsewhere and read back with `export()` and `load_results()`, which check fingerprints of the data and the plan. Results can be cached, `run()` can run versions in parallel with `max_workers=` and `executor=`, and `check_determinism()` checks that the evaluation is reproducible. `annotate()` writes the results into the validation's step notes. An ablation can be defined in a YAML `ablation:` block and built with `pb.yaml_ablation()`. The new `pointblank[ml]` extra provides `pb.ablation.sklearn_evaluator()`, a ready-made scikit-learn evaluate function. ([\#535](https://github.com/posit-dev/pointblank/issues/535))

* **Ablation analyses** --- `sweep_score()` and `sweep_step()` plot a dose-response curve over the cutoffs of a score or the values of a step's parameter. `inject()` measures what a defect costs the model, and `suggest_thresholds()` turns that cost into step thresholds. `shapley()` and `get_shapley()` divide the effect of cleaning fairly among the steps. `ci="bootstrap"` gives bootstrap intervals, `pass_as="row_index"` gives `evaluate=` the kept row numbers instead of the table, and `holdout=` validates a holdout set with the same steps. ([\#536](https://github.com/posit-dev/pointblank/issues/536), [\#537](https://github.com/posit-dev/pointblank/issues/537), [\#540](https://github.com/posit-dev/pointblank/issues/540))

* **Model-scored validation** --- `Validate.col_vals_scored()` scores each row with a model and checks the score against `min_val=` and `max_val=`. The scorer can be any function of a batch of rows, or one of the new `pb.scorers` adapters: `embedding_similarity()`, `reranker()`, `classifier()`, `langid()`, `perplexity()`, `text_stat()`, and `token_count()`. Each adapter imports its package only when it's first used. Scores are cached in memory or in an SQLite file that a later run can resume from, and they appear in extracts, step reports and row flags. ([\#536](https://github.com/posit-dev/pointblank/issues/536), [\#537](https://github.com/posit-dev/pointblank/issues/537))

* **Text checks** --- New validation methods for text data:

  * `col_vals_text_quality()`: the Gopher heuristic quality filters.
  * `col_vals_in_language()`: checks the language of the text.
  * `col_vals_token_len()`: checks the length in tokens.
  * `col_vals_no_pii()`: finds personal information.
  * `rows_near_distinct()`: finds near-duplicate rows with MinHash.
  * `rows_not_contaminated()`: finds text that overlaps with benchmark data.
  * `col_vals_chat_format()`: finds malformed chat conversations.

  They chain like any other validation method. ([\#537](https://github.com/posit-dev/pointblank/issues/537), [\#551](https://github.com/posit-dev/pointblank/issues/551))

* **RAG checks** --- `pb.rag.corpus_checks()` and `pb.rag.eval_checks()` provide step bundles for retrieval corpora and their evaluation sets. ([\#538](https://github.com/posit-dev/pointblank/issues/538))

* **Split checks** --- `pb.check_splits()` checks the splits of a dataset. It finds rows that leak between splits (exact copies and, with `near=True`, near-copies), labels that a split is missing or doesn't share with the training split, and distribution drift (PSI and KS) for each column. ([\#537](https://github.com/posit-dev/pointblank/issues/537))

* **Synthetic-data checks** --- `pb.check_synthetic()` compares synthetic data with the real data it was made from. It checks fidelity (the distribution and missing values of each column), diversity (repeated rows and distinct-n of text), and copies of seed rows. ([\#538](https://github.com/posit-dev/pointblank/issues/538))

* **Data cards** --- `Validate.to_data_card()` writes a Hugging Face dataset card or a datasheet, using the validation (and, optionally, an ablation) as evidence of the data's quality. ([\#538](https://github.com/posit-dev/pointblank/issues/538))

* **Multi-judge prompts** --- `prompt()` can use several LLM judges and combine their verdicts with `aggregate=`. `calibrate_prompt()` measures a step's agreement with human labels (Cohen's κ), and Cohere is a new provider. ([\#538](https://github.com/posit-dev/pointblank/issues/538))

* **Per-segment quality scores** --- `get_dimension_scores()`, `get_health_score()`, `get_scorecard()`, and their assertions take `by=`, which breaks a score down by the values of a column. ([\#538](https://github.com/posit-dev/pointblank/issues/538))

* **Row flags** --- `Validate.get_row_flags()` returns the table with a pass/fail column for each row-level step, plus the number of steps each row failed and a weighted row score. Both it and `get_sundered_data()` take `duplicates=` (`"keep_first"`, `"keep_last"` or `"flag_all"`) and `duplicates_order_by=`, so `rows_distinct()` steps can take part. ([\#533](https://github.com/posit-dev/pointblank/issues/533))

* **Row-preserving preprocessing** --- `pb.row_preserving()` marks a `pre=` function as one that keeps the table's rows, so its step counts in row flags and sundering. Pointblank checks the function's output during interrogation. ([\#534](https://github.com/posit-dev/pointblank/issues/534))

### Enhancements

* The reports for ablations, data cards, split checks and synthetic-data checks are localized into all 40 reporting languages. Numbers are formatted for the locale, and Arabic, Hebrew and Persian are laid out right-to-left. `lang=` and `locale=` are new arguments of `Ablation.plan()`, `Ablation.get_tabular_report()`, `Validate.to_data_card()`, `SplitCheck.get_tabular_report()` and `SyntheticCheck.get_tabular_report()`. ([\#541](https://github.com/posit-dev/pointblank/issues/541))
* `columns_subset=` in `rows_distinct()` and `rows_complete()` now takes a column selector (e.g., `pb.starts_with("a")`), in Python and in YAML. The selector is resolved during interrogation into a single step over the matched columns. Before, it raised an `InvalidIntoExprError`. ([\#559](https://github.com/posit-dev/pointblank/issues/559))
* In action strings and briefs, `{col}` for a step without a column now reads "all columns" or "the table", in the report's language. `{value}` now gives the step's main setting, such as the pattern of `col_vals_regex()`, instead of its internal settings. ([\#557](https://github.com/posit-dev/pointblank/issues/557))

### Bug Fixes

* `col_vals_null()`, `col_vals_not_null()`, `rows_complete()`, and `col_pct_null()` now count `NaN` as missing on every backend, not just Pandas. ([\#553](https://github.com/posit-dev/pointblank/issues/553), thanks [@DG47](https://github.com/DG47))
* `specially()` now counts rows with a null result as failing, so `n_passed + n_failed` equals `n`. `col_vals_in_table()` never counts a null or `NaN` key as found, so it gives the same result on Pandas, Polars and DuckDB. `schema_from_tbl()` keeps the observed values of categorical columns named like a place or organization (e.g., `region`, `city`) instead of assigning a preset. Thanks to [@DG47](https://github.com/DG47). ([\#548](https://github.com/posit-dev/pointblank/issues/548))
* `assert_passing()` now raises an `AssertionError` (listing the steps that couldn't be evaluated) instead of a `TypeError` when a step is inactive or couldn't be evaluated. ([\#545](https://github.com/posit-dev/pointblank/issues/545))
* The row-wise comparison methods (`col_vals_gt()`, `col_vals_between()`, and others) now raise a `TypeError` when a step is defined with `pb.ref()`, pointing to the aggregate methods or to `col()`. Before, the error only came at interrogation. ([\#545](https://github.com/posit-dev/pointblank/issues/545))
* `yaml_to_python()` now escapes strings, so values with quotes, regex backslashes (e.g., `\d`, `\b`), or other special characters produce valid code that checks the same thing. ([\#558](https://github.com/posit-dev/pointblank/issues/558))
* `to_code()` and `yaml_to_python()` write infinite and `NaN` values as `float("inf")` and `float("nan")`. NumPy scalars are written as plain Python values and plain YAML numbers. ([\#554](https://github.com/posit-dev/pointblank/issues/554))
* `yaml_to_python()` now writes a `col_schema_match()` schema as a `pb.Schema()` call, and a column selector in a YAML `python:` block is now passed to the step instead of being turned into a string. ([\#556](https://github.com/posit-dev/pointblank/issues/556))
* `conjointly` steps now work in `Pipeline` and in the code from `yaml_to_python()`. ([\#555](https://github.com/posit-dev/pointblank/issues/555), [\#558](https://github.com/posit-dev/pointblank/issues/558))
* `pb.scorers.classifier()` now works with a plain function that takes only the texts. ([\#555](https://github.com/posit-dev/pointblank/issues/555))
* `get_sundered_data(type="fail")` no longer fails on PySpark when there are no row-level steps. ([\#533](https://github.com/posit-dev/pointblank/issues/533))
* `Validate.set_tbl()` no longer fails on interrogated PySpark validations. ([\#540](https://github.com/posit-dev/pointblank/issues/540))

### Behavior Changes

* `rows_complete()` steps now count when sundering, so rows with missing values go to the `"fail"` piece. ([\#533](https://github.com/posit-dev/pointblank/issues/533))
* On Polars, PyArrow, and DuckDB, a `NaN` in a float column now counts as missing in the four null checks above, which can change their counts. ([\#553](https://github.com/posit-dev/pointblank/issues/553))
* `specially()` steps that return nulls now report those rows as failing. ([\#548](https://github.com/posit-dev/pointblank/issues/548))

### Documentation

* New User Guide pages: Scored Validation, Text Checks, RAG Checks, Data Ablation, Data Cards, Checking Splits, and Checking Synthetic Data. ([\#534](https://github.com/posit-dev/pointblank/issues/534), [\#536](https://github.com/posit-dev/pointblank/issues/536), [\#537](https://github.com/posit-dev/pointblank/issues/537), [\#538](https://github.com/posit-dev/pointblank/issues/538))
* The agent skills cover the new features, including a new "check-training-data" skill and references for ablation, scorers, and text/RAG checks. ([\#549](https://github.com/posit-dev/pointblank/issues/549))
* The README and the API reference were updated, including new examples for `SplitCheck` and `SyntheticCheck`. ([\#550](https://github.com/posit-dev/pointblank/issues/550), [\#560](https://github.com/posit-dev/pointblank/issues/560))

### Maintenance

* Python 3.13 is now listed in the package classifiers (it was already tested in CI). ([\#560](https://github.com/posit-dev/pointblank/issues/560))

# v1.2.0

*2026-11-06* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v1.2.0)

Pointblank `v1.2.0` focuses on correctness, consistency, and safety. Every table-level validation step now has a step report, and many step report layouts have been cleaned up. `NaN` is now treated as a missing value in every validation method on every backend. AI-powered `prompt()` steps are much more reliable as they no longer report every row as failing when the model's replies can't be used. Pandas 3 is now supported, and `to_code()`/`to_yaml()` now round-trip every validation method.

### Breaking Changes

* **Python code in YAML configs is opt-in** --- `python:` blocks and the `expr`/`pre`/`active` shortcuts in YAML configs now run only with `allow_python=True` (in `yaml_interrogate()`, `YAMLValidator.build_validation()`, and `execute_workflow()`) or `pb run --allow-python`. Declarative calls such as `pb.load_dataset()`, `pb.col()`, `pb.ref()`, `pb.seg_group()`, and the column selectors are checked without running any code, so they always work. `yaml_to_python()` no longer runs any code. ([\#527](https://github.com/posit-dev/pointblank/issues/527))
* `data_freshness()` now fails when the newest timestamp is later than the reference time. A new `allow_future=` parameter accepts `True` (the old behavior) or a duration such as `"5m"` to allow for clock skew. ([\#518](https://github.com/posit-dev/pointblank/issues/518))
* `Pipeline.run()` now raises a new `ContractViolationError` for contracts with `on_violation="raise"`. Its `result` attribute holds the `PipelineResult`. Before, the error was caught and the run kept going. ([\#517](https://github.com/posit-dev/pointblank/issues/517))

### New Features

* **Step reports for table-level steps** --- `get_step_report()` now returns a summary report for `col_exists()`, `row_count_match()`, `col_count_match()`, `col_pct_null()`, `col_pct_missing()`, `data_freshness()`, and `specially()`. Before, it returned `None` for these steps. Each report shows the value measured during interrogation (counts, null and missing percentages, data age, the closest matching column name, and so on) next to the expected value, with a pass/fail mark. ([\#488](https://github.com/posit-dev/pointblank/issues/488))
* **Pandas 3 support** --- The `pandas<3` pin has been removed. A new CI job runs the test suite with every direct dependency at its minimum declared version. `specially()` also no longer renames columns in place on Pandas results. ([\#496](https://github.com/posit-dev/pointblank/issues/496))

### Enhancements

* `col_vals_expr()` steps are now easier to tell apart in the validation report. The `COLUMNS` cell lists the columns the expression uses, `STEP` shows the expression's name if you set one, and on Python 3.11+ the footer shows the expression as you wrote it. ([\#492](https://github.com/posit-dev/pointblank/issues/492))
* `col_vals_increasing()` and `col_vals_decreasing()` now support date, datetime, and Decimal columns on every backend and skip `MissingSpec` codes the same way they skip nulls. ([\#532](https://github.com/posit-dev/pointblank/issues/532))
* The `col_sum_*()`, `col_avg_*()`, and `col_sd_*()` methods now work on Decimal columns on every backend and accept a `Decimal` `value=`. ([\#529](https://github.com/posit-dev/pointblank/issues/529))
* Comparison steps now accept `Decimal` and `datetime.time` values. Validation methods also accept ISO datetime strings with a UTC offset (e.g., `"2023-10-01T13:45:30+05:00"`). Thanks [@DG47](https://github.com/DG47)! ([\#511](https://github.com/posit-dev/pointblank/issues/511), [\#528](https://github.com/posit-dev/pointblank/issues/528))
* `col_vals_regex()`, `col_vals_str_len()`, and `col_vals_within_spec()` now check Polars Categorical and Enum columns. Thanks [@pcbeingused333](https://github.com/pcbeingused333)! ([\#481](https://github.com/posit-dev/pointblank/issues/481), [\#482](https://github.com/posit-dev/pointblank/issues/482), [\#483](https://github.com/posit-dev/pointblank/issues/483))
* `col_summary_tbl()` and `DataScan` now choose each column's profile from its dtype class. Decimal columns are summarized as numbers, Enum columns as strings, and Time columns get a min and max. Columns that can't be summarized are listed instead of throwing an error. ([\#501](https://github.com/posit-dev/pointblank/issues/501))
* `emit_otel()` gains a `meter_version=` parameter. `OTelExporter` now checks its arguments when it's created. ([\#514](https://github.com/posit-dev/pointblank/issues/514))
* `generate_dataset()` now gives numeric columns their field's dtype (e.g., `int_field(dtype="Int32")` gives an `Int32` column), and `time_field()` columns now hold real `time` values. ([\#515](https://github.com/posit-dev/pointblank/issues/515))
* `pb run` and `pb validate` now show steps that are inactive or couldn't be evaluated, along with the reason. `pb run` adds `Not evaluated:` and `Inactive:` counts and an `incomplete` status, and `--fail-on any` now also fails when a step couldn't be evaluated. ([\#525](https://github.com/posit-dev/pointblank/issues/525))

### Bug Fixes

**Missing values and `NaN`**

* `NaN` is now treated as a missing value on Polars, PyArrow, and DuckDB, as it already was on pandas. This covers comparison steps on DuckDB tables, `col_vals_between()`, `col_vals_outside()`, `col_vals_not_in_set()`, `col_vals_increasing()`, `col_vals_decreasing()`, and `MissingSpec` checks. Range bounds given as `NaN` are now handled too. Thanks [@DG47](https://github.com/DG47) and [@pcbeingused333](https://github.com/pcbeingused333)! ([\#474](https://github.com/posit-dev/pointblank/issues/474), [\#484](https://github.com/posit-dev/pointblank/issues/484), [\#485](https://github.com/posit-dev/pointblank/issues/485), [\#486](https://github.com/posit-dev/pointblank/issues/486), [\#487](https://github.com/posit-dev/pointblank/issues/487), [\#500](https://github.com/posit-dev/pointblank/issues/500), [\#531](https://github.com/posit-dev/pointblank/issues/531))
* A missing value that fails `col_vals_in_set()` now appears among the failing rows in sundered data and data extracts. Thanks [@pcbeingused333](https://github.com/pcbeingused333)! ([\#480](https://github.com/posit-dev/pointblank/issues/480))
* When segments are derived from a Pandas column, missing values now form a `None` segment instead of causing an evaluation error or being skipped. Thank you [@DG47](https://github.com/DG47)! ([\#508](https://github.com/posit-dev/pointblank/issues/508))
* Aggregates that can't be computed (e.g., the standard deviation of one value) are now reported as evaluation errors instead of raising errors or failing silently. ([\#529](https://github.com/posit-dev/pointblank/issues/529))

**AI validation (`prompt()`)**

* When no model reply can be used (because of a refusal, truncated JSON, an empty result, or a cut-off reply), the step is now marked as not evaluated instead of reporting every row as failing. The step note quotes the unusable reply. Thanks [@pcbeingused333](https://github.com/pcbeingused333)! ([\#475](https://github.com/posit-dev/pointblank/issues/475), [\#503](https://github.com/posit-dev/pointblank/issues/503))
* Results in a reply are only accepted for that batch's own rows. ([\#503](https://github.com/posit-dev/pointblank/issues/503))
* Each batch now starts a new conversation, so requests no longer grow with every batch and earlier verdicts can't influence later ones. Thanks [@pcbeingused333](https://github.com/pcbeingused333)! ([\#479](https://github.com/posit-dev/pointblank/issues/479))
* The JSON array is now found when the reply has square brackets before it. Thanks [@pcbeingused333](https://github.com/pcbeingused333)! ([\#471](https://github.com/posit-dev/pointblank/issues/471))
* Row verdicts are now matched to pandas rows by position, so frames with a non-default index get the right results. Thanks [@pcbeingused333](https://github.com/pcbeingused333)! ([\#477](https://github.com/posit-dev/pointblank/issues/477))
* The batch schema is now inferred from every unique row, so sparse text columns no longer cause an error. Thanks [@pcbeingused333](https://github.com/pcbeingused333)! ([\#478](https://github.com/posit-dev/pointblank/issues/478))
* The reply-token limit for Anthropic and Bedrock models has been raised to 16,000. `DraftValidation` and `EditValidation` now raise a clear error when a reply is cut off. ([\#493](https://github.com/posit-dev/pointblank/issues/493))
* The `draft_validation_plan` MCP tool now uses `anthropic:claude-sonnet-5-5` by default, replacing a model that's being retired. Thanks [@pcbeingused333](https://github.com/pcbeingused333)! ([\#470](https://github.com/posit-dev/pointblank/issues/470))

**Step reports**

* `col_schema_match()` step reports now agree with the validation result for every combination of `complete=` and `in_order=`, and they're easier to read! ([\#491](https://github.com/posit-dev/pointblank/issues/491))
* Step report headers, assertion boxes, pass/fail marks, and widths are now consistent across report types. ([\#489](https://github.com/posit-dev/pointblank/issues/489))
* Awkward and ungrammatical text in step reports has been fixed. `conjointly()` and `specially()` reports now name their expressions instead of showing `<lambda>`. ([\#490](https://github.com/posit-dev/pointblank/issues/490))
* `get_dataframe_report()` no longer fails on segmented steps, and checksum specs in `col_vals_within_spec()` no longer stop `interrogate()` on Polars LazyFrames. ([\#495](https://github.com/posit-dev/pointblank/issues/495))

**Column summaries (`col_summary_tbl()` and `DataScan`)**

* `col_summary_tbl()` now explains why it fails when no column can be profiled, instead of raising a bare `AssertionError`. Thanks [@cristianchiriac](https://github.com/cristianchiriac)! ([\#469](https://github.com/posit-dev/pointblank/issues/469))
* List and array columns are now skipped instead of resulting in an error. Thanks [@DG47](https://github.com/DG47)! ([\#499](https://github.com/posit-dev/pointblank/issues/499))
* Empty cells now show `-` on every backend, HTML is no longer shown as text, and string-length statistics now ignore missing values. ([\#495](https://github.com/posit-dev/pointblank/issues/495), [\#502](https://github.com/posit-dev/pointblank/issues/502), [\#506](https://github.com/posit-dev/pointblank/issues/506))

**Serialization (`to_code()`, `to_yaml()`, `yaml_to_python()`)**

* `to_code()` and `to_yaml()` now write out every validation method, and the output gives the same results as the original plan. ([\#494](https://github.com/posit-dev/pointblank/issues/494))
* `Validate(reference=...)` is now written out when the reference is a file path or connection string, so plans that use `pb.ref()` can be rebuilt. ([\#504](https://github.com/posit-dev/pointblank/issues/504))
* Decimal, time, and timezone-aware datetime values are now written out with the imports they need. ([\#528](https://github.com/posit-dev/pointblank/issues/528))
* The original `active=` value is now kept when a plan is serialized after interrogation. ([\#521](https://github.com/posit-dev/pointblank/issues/521))
* `yaml_to_python()` now writes working code for file paths and connection strings. ([\#505](https://github.com/posit-dev/pointblank/issues/505))

**Validation workflow**

* Calling `interrogate()` again now starts over from the steps as they were defined, and `brief` templates are kept. ([\#524](https://github.com/posit-dev/pointblank/issues/524))
* `get_sundered_data()` now returns the right rows for segmented steps and leaves out steps that use `pre=`. ([\#495](https://github.com/posit-dev/pointblank/issues/495), [\#497](https://github.com/posit-dev/pointblank/issues/497))
* Segmented steps are now kept when no segments are found, instead of being dropped from the validation. ([\#516](https://github.com/posit-dev/pointblank/issues/516))
* `add_steps()` now works when copying steps from a `Validate` object for methods that don't take `value=`. ([\#523](https://github.com/posit-dev/pointblank/issues/523))
* `emit_otel()` now sends traces and log records, the same as `OTelExporter.export()`. ([\#514](https://github.com/posit-dev/pointblank/issues/514))

**Data generation**

* With `seed=`, each generated column now gets its own random sequence, so columns are no longer identical or correlated. Seeded multi-country data is now the same in every session. ([\#526](https://github.com/posit-dev/pointblank/issues/526))
* Prefixed `profile_fields()` profiles now each get their own person, location, and employer. ([\#519](https://github.com/posit-dev/pointblank/issues/519))
* The postcode in a generated `address` now matches the row's `postcode` column. ([\#522](https://github.com/posit-dev/pointblank/issues/522))
* `get_data_path()` no longer leaves temporary files behind. ([\#520](https://github.com/posit-dev/pointblank/issues/520))

### Documentation

* The User Guide sections are now ordered to follow how people might use Pointblank: the core validation workflow first, then data tools, production use, and other interfaces. ([\#509](https://github.com/posit-dev/pointblank/issues/509))
* Retired OpenAI and Claude models have been replaced in the AI examples. Thanks [@pcbeingused333](https://github.com/pcbeingused333)! ([\#472](https://github.com/posit-dev/pointblank/issues/472), [\#493](https://github.com/posit-dev/pointblank/issues/493))
* Several small documentation fixes, including clearer report terminology and customization guidance. ([\#512](https://github.com/posit-dev/pointblank/issues/512))

### Maintenance

* The `duckdb` extra now requires `ibis-framework>=11.0.0` and `narwhals>=2.8.0`, which fixes queries on ibis 10.x with DuckDB 1.4+. DuckDB is temporarily capped at `<2` until ibis and Narwhals support it. ([\#476](https://github.com/posit-dev/pointblank/issues/476))
* The minimum versions are now `narwhals>=2.8.0` and `great-tables>=1.1.0`, and the `generate` extra now requires `chatlas>=0.10.0`. ([\#496](https://github.com/posit-dev/pointblank/issues/496), [\#513](https://github.com/posit-dev/pointblank/issues/513))

# v1.1.1

*2026-10-15* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v1.1.1)

Packaging fix release: no functional changes from v1.1.0.

# v1.1.0

*2026-10-15* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v1.1.0)

Pointblank `v1.1.0` adds table comparison and makes validation results more correct across backends. The new `pb.compare()` function, the `tbl_reconcile()` validation step, and the `pb compare` CLI command show exactly how two tables differ: row by row, column by column, and in aggregate. `tbl_match()` now runs on the same engine, with full step reports. This release also fixes how missing values, Ibis tables, and expression errors are handled in many validation methods. Steps that can't be evaluated now report an evaluation error instead of a misleading failure.

### New Features

* **Table comparison with `pb.compare()`** --- Aligns two tables by key, by position, or as multisets (`keys="*"`). Each row is classified as match, changed, missing, extra, or duplicate key, and schema differences are reported too. You can set numeric and datetime tolerances, normalize strings, map renamed columns with `column_map=`, and compare a subset of columns. The result is a `Comparison` object with counts, row samples, a per-column summary, JSON export, and a Great Tables report in all 40 reporting languages. Inputs are scanned lazily, and `partitions=` limits memory use on very large tables. ([\#443](https://github.com/posit-dev/pointblank/issues/443))
* **`tbl_reconcile()` validation step** --- Reconciles aggregates (sum, count, mean, min, max) between two tables, either by key group or as grand totals. ([\#443](https://github.com/posit-dev/pointblank/issues/443))
* **`pb compare` CLI command** --- Compares two tables from the command line, with HTML or JSON output, `--engine duckdb`, and exit codes for CI use (`0` match, `1` differences, `2` error). ([\#443](https://github.com/posit-dev/pointblank/issues/443))
* **A richer `tbl_match()`** --- Now uses the comparison engine and accepts the same settings. It gains a full step report, failing-row extracts from both tables, sundering, a compact settings badge, and `to_code()`/`to_yaml()` support. **Note:** each aligned row now counts as one test unit (before, the whole step was one unit), so fractional thresholds now refer to the share of failing rows. Pass/fail verdicts are unchanged. To fail on any difference as before, use `thresholds=1`. ([\#443](https://github.com/posit-dev/pointblank/issues/443))

### Enhancements

* Anthropic is no longer a required dependency. It's now installed only with the `pointblank[generate]` extra, so core installs are lighter. Thanks [@timkpaine](https://github.com/timkpaine)! ([\#437](https://github.com/posit-dev/pointblank/issues/437))
* `col_vals_increasing()` and `col_vals_decreasing()` gain an `order_by=` parameter, so they now work on database tables, Ibis, and PySpark. Each value is now compared with the last non-missing value before it. ([\#451](https://github.com/posit-dev/pointblank/issues/451))
* `col_vals_not_in_set()` gains an `na_pass=` parameter. Both set-membership methods now document how they handle missing values and `NaN`. ([\#450](https://github.com/posit-dev/pointblank/issues/450))
* `to_code()` and `to_yaml()` now include `col_vals_in_table()` steps (with a placeholder for the reference table). ([\#461](https://github.com/posit-dev/pointblank/issues/461))
* `col_vals_in_table(ref_table=)` now accepts file paths and connection strings. ([\#463](https://github.com/posit-dev/pointblank/issues/463))
* `col_vals_in_table()` now matches join key types across backends and handles numeric dtype mismatches in composite keys. ([\#431](https://github.com/posit-dev/pointblank/issues/431))
* A `pre=` function with a `dfn` parameter now always receives a Narwhals DataFrame, whether it's a lambda, a named function, or another callable. This now also works with `col()` selectors and `segments=`. ([\#458](https://github.com/posit-dev/pointblank/issues/458))

### Bug Fixes

**Evaluation errors instead of misleading failures**

* Invalid expressions in `col_vals_expr()` and `conjointly()` are now reported as evaluation errors. ([\#448](https://github.com/posit-dev/pointblank/issues/448))
* Comparison steps on columns with incompatible types are now reported as evaluation errors. ([\#459](https://github.com/posit-dev/pointblank/issues/459))
* `prompt()` steps now record an evaluation error when an AI provider package is missing or every model request fails (e.g., an invalid API key). Before, every row was reported as failing. ([\#456](https://github.com/posit-dev/pointblank/issues/456))
* Step reports now explain evaluation errors, and failing rows are now extracted for Ibis tables. ([\#452](https://github.com/posit-dev/pointblank/issues/452))
* Tables are now converted to a common backend without changing their dtypes, and conversion failures are reported. ([\#453](https://github.com/posit-dev/pointblank/issues/453))

**Missing values**

* Missing values now fail `col_vals_not_in_set()` on every backend. Thanks [@raashish1601](https://github.com/raashish1601)! ([\#432](https://github.com/posit-dev/pointblank/issues/432))
* `col_vals_eq()` and `col_vals_ne()` now count missing values consistently when comparing against another column. Thanks [@raashish1601](https://github.com/raashish1601)! ([\#433](https://github.com/posit-dev/pointblank/issues/433), [\#449](https://github.com/posit-dev/pointblank/issues/449))
* Rows where a `col_vals_expr()` expression evaluates to null now count as failing. Thanks [@raashish1601](https://github.com/raashish1601)! ([\#435](https://github.com/posit-dev/pointblank/issues/435))

**Backend support**

* `col_vals_increasing()` and `col_vals_decreasing()` now support Polars LazyFrames. Thanks [@raashish1601](https://github.com/raashish1601)! ([\#434](https://github.com/posit-dev/pointblank/issues/434))
* `tbl_match()` now materializes Ibis memtables and other Ibis backends. Thanks [@raashish1601](https://github.com/raashish1601)! ([\#436](https://github.com/posit-dev/pointblank/issues/436))
* `conjointly()` expressions now evaluate on Ibis tables. Thanks [@raashish1601](https://github.com/raashish1601)! ([\#438](https://github.com/posit-dev/pointblank/issues/438))
* `pb.load_dataset()` no longer raises a permission error for DuckDB datasets on Windows. Thanks [@matt-humphrey](https://github.com/matt-humphrey)! ([\#245](https://github.com/posit-dev/pointblank/issues/245))

**Reports**

* Step reports can now be built for passing steps that have no extracts. Thanks [@raashish1601](https://github.com/raashish1601)! ([\#440](https://github.com/posit-dev/pointblank/issues/440))
* `get_dataframe_report()` now supports steps with several columns and serializes non-string values for DuckDB. Thanks [@cristianchiriac](https://github.com/cristianchiriac)! ([\#444](https://github.com/posit-dev/pointblank/issues/444), [\#445](https://github.com/posit-dev/pointblank/issues/445))
* DuckDB report values are now stored as JSON text, full composite keys are reported, and `step_evaluated` is filled in. ([\#454](https://github.com/posit-dev/pointblank/issues/454))
* `col_summary_tbl()` no longer errors on boolean columns, including ones with missing values. ([\#466](https://github.com/posit-dev/pointblank/issues/466))

**Data generation**

* `generate_dataset()` now respects `unique=True` for coherent presets. ([\#447](https://github.com/posit-dev/pointblank/issues/447))

**CDISC conformance**

* The bundled controlled terminology is now generated from the official NCI EVS file for CDISC CT 2024-09-27. Before, only 3 of 19 bundled codelists matched the official ones, so official values (e.g., NY = U, SEX = INTERSEX) were rejected. COUNTRY now covers all ISO 3166-1 alpha-3 codes, and RACE accepts MULTIPLE. ([\#460](https://github.com/posit-dev/pointblank/issues/460))
* The AEACN, FREQ, and EPOCH codelists have been corrected, and ten rules that contradicted SDTMIG 3.4 have been removed (along with the AEREL and AETOXGR codelist rules). ([\#455](https://github.com/posit-dev/pointblank/issues/455), [\#457](https://github.com/posit-dev/pointblank/issues/457), [\#460](https://github.com/posit-dev/pointblank/issues/460))
* SDTMIG 3.4 presence and not-null rules now follow the IG's core designations. ([\#464](https://github.com/posit-dev/pointblank/issues/464))
* Define-XML extensions of extensible CDISC codelists are now accepted in conformance checks. ([\#462](https://github.com/posit-dev/pointblank/issues/462))

### Documentation

* The lambda `pre=` example uses a lambda function again. Thanks [@dpprdan](https://github.com/dpprdan)! ([\#330](https://github.com/posit-dev/pointblank/issues/330))

# v1.0.1

*2026-10-07* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v1.0.1)

Pointblank `v1.0.1` is a maintenance release that makes Pointblank fully compatible with Polars 2.0. Polars 2.0 no longer silently converts between integers and floats in membership checks, and it requires equal-height frames for horizontal concatenation. Both changes caused errors in several validation methods and in schema step reports. This release fixes those errors across the board and corrects row ordering and row numbering for Polars LazyFrames. Polars `1.33.0` and later remain supported. Many thanks to [@FBruzzesi](https://github.com/FBruzzesi) for spotting these issues in Narwhals CI and contributing the first set of fixes!

### Bug Fixes

* `col_vals_in_set()` and `col_vals_not_in_set()` work again on Polars 2.0 when integer columns are checked against float values or float columns against integer values, including mixed sets such as `[1, 2.5]`. ([\#429](https://github.com/posit-dev/pointblank/issues/429), [\#430](https://github.com/posit-dev/pointblank/issues/430))
* Step reports for `col_schema_match()` no longer raise a `ShapeError` on Polars 2.0 when the table and the expected schema have different numbers of columns. ([\#429](https://github.com/posit-dev/pointblank/issues/429))
* Mismatches between integer, float and Decimal types no longer raise errors on Polars 2.0 in `col_vals_in_table()`, `col_pct_missing()`, `col_missing_only_coded()`, `col_missing_consistent()`, `missing_vals_tbl()`, the `missing=` argument of validation methods, segment groups, or the native CDISC conformance rule engine. ([\#430](https://github.com/posit-dev/pointblank/issues/430))
* `get_sundered_data()` now returns rows in their original order for Polars LazyFrames. Polars 2.0's streaming engine could otherwise reorder them. ([\#430](https://github.com/posit-dev/pointblank/issues/430))
* `get_data_extracts()` now reports correct row numbers for Polars LazyFrames. Previously, rows were numbered by the sort order of the first column, on every Polars version. ([\#430](https://github.com/posit-dev/pointblank/issues/430))

### Maintenance

* CI now runs the test suite against the latest Polars and Narwhals releases as well as the minimum supported versions, so new releases of either library are tested as soon as they come out. ([\#430](https://github.com/posit-dev/pointblank/issues/430))

# v1.0.0

*2026-10-06* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v1.0.0)

Pointblank reaches `v1.0.0` with new ways to reuse and compose validation logic, a new string-length validation method, and full compatibility with Great Tables `v1.0.0`. The new `Steps` builder and `Validate.add_steps()` let you define step libraries once and combine them across validation plans, with options to remap column names, override thresholds, or skip specific steps when importing. The new `col_vals_str_len()` method checks that string lengths fall within minimum and/or maximum bounds. This release also restores validation reports under Great Tables `v1.0.0`, which now escapes HTML in table cells by default.

### New Features

* **Composable validation steps**: the new `pb.Steps()` builder records validation steps without attaching them to a table, and `Validate.add_steps()` adds them to any validation plan. When importing steps, you can remap columns with `columns_map=`, override `thresholds=` or `active=`, and drop steps by name or position with `exclude=`. Existing `Validate` objects can also serve as step sources, and `Steps` objects show a formatted HTML summary in notebooks. A new *Composable Steps* article in the User Guide covers the workflow. ([\#424](https://github.com/posit-dev/pointblank/issues/424))
* **`col_vals_str_len()` validation method**: checks whether the character length of string values in one or more columns falls between `min_val=` and/or `max_val=`. It supports the usual `na_pass=`, `pre=`, `segments=`, `thresholds=`, and `actions=` options, has translated autobriefs, and is also available on `Steps`. ([\#422](https://github.com/posit-dev/pointblank/issues/422))

### Bug Fixes

* Validation reports now render correctly with Great Tables `v1.0.0`. Previously, the HTML in the report's cells (status icons, badges, and labels) appeared as escaped markup. The fix also keeps working with earlier Great Tables versions. ([\#426](https://github.com/posit-dev/pointblank/issues/426))
* The MCP server's prompts now import `Message` from FastMCP's current module path, fixing an import error with recent FastMCP releases.
* `sqlglot` is now restricted to versions below `30.18`, since `30.18` and later omit table names in `DROP` statements and break DuckDB and SQLite backends. ([\#425](https://github.com/posit-dev/pointblank/issues/425))

### Documentation

* Added a glossary to the reference section of the User Guide that defines key Pointblank terms.
* LLM examples in the skills docs now use Anthropic model IDs that are still served. ([\#423](https://github.com/posit-dev/pointblank/issues/423))
* Clarified the failing-case example in the length validation docs.

### Maintenance

* Test coverage was expanded substantially across the validation, MCP, metadata, conformance, adapter, scan profile, and data generation modules.

# v0.27.0

*2026-08-13* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.27.0)

Pointblank `v0.27.0` brings referential integrity validation, statistical drift detection, and expanded data profiling capabilities. The new `col_vals_in_table()` validation method enables cross-table foreign key checks, while `DataScan.compare()` and the `DataScanDiff` class make it possible to detect schema and statistical drift between data profiles over time. Several skills are now packaged with the library for immediate use, contract adapters received important additions and fixes, and the MCP integration has been cleaned up with a leaner dependency footprint.

### New Features

* **Referential integrity validation with `col_vals_in_table()`** --- New validation method that checks whether each value (or composite key) in a column exists in a reference table column. Supports single and multi-column keys, `na_pass`, segmentation, and all standard thresholds and actions, making foreign key--style consistency checks a first-class validation step. ([\#419](https://github.com/posit-dev/pointblank/issues/419))

* **Statistical drift measures via `DataScanDiff`** --- `DataScan.compare(baseline)` now returns a `DataScanDiff` object that provides programmatic access to schema changes (columns added, removed, or type-changed) and per-column statistical drift metrics --- Population Stability Index (PSI) for numeric and categorical columns, and Kolmogorov-Smirnov statistic for numerics (with a pure-Python fallback when SciPy is unavailable). Results are surfaced via `get_tabular_report()`, which renders a styled Great Tables report with schema and drift columns. ([\#421](https://github.com/posit-dev/pointblank/issues/421))

* **Packaged skills** --- A set of skills is now distributed with the package (e.g., defining contracts, drafting validations, scanning and profiling data, writing validations, and more). ([\#417](https://github.com/posit-dev/pointblank/issues/417))

### Enhancements

* **Extended `DataScan` class** --- `DataScan` can now be serialized and restored without access to the original data. New methods include `to_dict()`, `to_json()`, `save_to_json()`, `from_dict()`, `from_json()`, and `load_from_json()` for round-trip persistence of data profiles. Stored scans can then be compared against new scans using `compare()` to track drift over time. ([\#420](https://github.com/posit-dev/pointblank/issues/420))

* **Contract adapter additions and fixes** --- The contract adapter system received expanded functionality and correctness fixes across the supported formats (dbt, Frictionless, JSON Schema, ODCS). Adapter import and export coverage was improved, and `ContractImport.to_contract()` and `ContractImport.to_python()` output is now more reliable. ([\#418](https://github.com/posit-dev/pointblank/issues/418))

### Bug Fixes

* Removed the direct `mcp[cli]` dependency and replaced it with an updated `fastmcp>=2.14.2` pin, resolving installation conflicts in environments that use the MCP optional extra. ([\#416](https://github.com/posit-dev/pointblank/issues/416))

### New Contributors

* [@FBruzzezi](https://github.com/FBruzzezi) made their first contribution in [\#416](https://github.com/posit-dev/pointblank/issues/416).

# v0.26.0

*2026-07-27* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/0.26.0)

Pointblank `v0.26.0` is a major release focused on clinical data standards, data quality measurement, and AI-assisted validation editing. This release introduces comprehensive CDISC conformance validation with a built-in rule engine and bundled controlled terminology, a metadata import/export system supporting SDTM, ADaM, Frictionless, and CSVW formats, and structured missingness handling through a new `MissingSpec` type. Validation steps are now automatically tagged with data quality dimensions and rolled up into health scores, and the new `EditValidation` class lets you modify existing validation plans through interaction with an LLM.

#### New Features

* **Data quality dimensions and health scoring** --- Every validation step is now tagged with a data quality dimension (Completeness, Validity, Uniqueness, Consistency, Timeliness, or Volume) inferred automatically from the assertion type. Dimensions are overridable per step via `dimension=` or remappable globally via `pb.config(dimension_map=...)`. New methods `get_dimension_scores()`, `get_health_score()`, `get_scorecard()`, and `get_validation_summary()` expose test-unit-weighted scores, with `assert_dimension_scores()` available to fail a run when a dimension falls below a threshold. The validation report shows color-coded dimension badges on each step number with a health-score summary in the footer. ([\#409](https://github.com/posit-dev/pointblank/issues/409))

* **CDISC submission conformance** --- A new conformance validation framework provides a rule engine, bundled SDTMIG 3.4 rules with SDTM controlled terminology, and public APIs for validating study submission packages. Includes `ConformanceReport` with JSON and Excel export, `findings_df()` and `get_findings_table()` for detailed inspection, and integration with the CDISC CORE engine. ([\#413](https://github.com/posit-dev/pointblank/issues/413))

* **Metadata standards** --- New metadata import, export, and validation workflows for clinical data standards. The `import_metadata()` function reads Frictionless Table Schema, CSVW, CDISC Define-XML, CDISC Controlled Terminology, and SPSS/SAS/Stata files into a unified `MetadataImport` object. Built-in SDTM and ADaM templates enable domain-level structure validation with `validate_sdtm()` and `validate_adam()`. Metadata can be exported back to Frictionless format and converted to Pointblank schemas. ([\#403](https://github.com/posit-dev/pointblank/issues/403))

* **Schema enforcement API** --- A contract import/export system with a modular adapter architecture. `import_contract()` and `export_contract()` translate between external schema formats (JSON Schema, Frictionless Table Schema) and Pointblank validations or contracts. Custom adapters can be registered via the `@register_adapter` decorator. ([\#402](https://github.com/posit-dev/pointblank/issues/402))

* **Structured missingness** --- A new `MissingSpec` type maps sentinel values to reasons, and a `missing=` parameter on `col_vals_*()` methods excludes coded values from checks. Four dedicated validation steps are added: `col_pct_missing()`, `col_missing_coded()`, `col_missing_only_coded()`, and `col_missing_consistent()`. ([\#404](https://github.com/posit-dev/pointblank/issues/404))

* **AI validation editor** --- The new `EditValidation` class lets you modify an existing validation plan from a natural-language instruction, with `diff()`, `changed_steps()`, `preview()`, and `accept()` methods for reviewing changes. Plan serialization via `Validate.to_code()` and `Validate.to_yaml()` is fully round-trippable. Also adds `Validate.suggest_improvements()`, `Validate.from_prompt()`, `Validate.from_plans()`, a syntax-lint guardrail with auto-reprompt, and a `pb edit` CLI command. ([\#408](https://github.com/posit-dev/pointblank/issues/408))

* **`float_field()` `precision=` parameter** --- Generated float values can now be rounded to a specified number of decimal places, useful for prices, scores, and other fields where full floating-point precision is not desired. ([\#412](https://github.com/posit-dev/pointblank/issues/412))

#### Bug Fixes

* Per-row validation checks on Polars LazyFrames are no longer 8--11× slower than v0.24.0. The result-tallying code now computes row, pass, fail, and null counts in a single aggregation instead of issuing three to four separate `.collect()` calls that re-executed the entire lazy plan. ([\#407](https://github.com/posit-dev/pointblank/issues/407))

* Segmented validation on Polars LazyFrames no longer raises an `UnboundLocalError` for `seg_tuples()`. Segment expressions now work consistently for both eager and lazy DataFrames. ([\#414](https://github.com/posit-dev/pointblank/issues/414))

#### Documentation

* CDISC validation user guide examples are now fully executable against sample metadata documents bundled with the package via the new `load_metadata_example()` function. ([\#406](https://github.com/posit-dev/pointblank/issues/406))

# v0.25.0

*2026-06-12* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.25.0)

Pointblank `v0.25.0` introduces powerful new capabilities for data pipeline governance and synthetic data generation. This release adds boundary enforcement through contracts and pipelines, letting you validate data at both the source and target of a transformation. Rich schema inference automatically detects constraints from existing tables (including ranges, categorical values, and semantic presets) enabling realistic synthetic data generation. The `prompt()` validation method now accepts multi-modal attachments (images and PDFs), giving the LLM visual context when evaluating data quality.

### New Features

* **Rich schema inference** --- `Schema.from_table()` and `schema_from_tbl()` automatically extract comprehensive constraints from any supported table, including numeric ranges, categorical values, nullability, date bounds, and 25+ semantic presets (email, address, UUID, etc.) to power realistic synthetic data generation. ([\#391](https://github.com/posit-dev/pointblank/issues/391))

* **Multi-modal attachments in `prompt()`** --- The `prompt()` validation method now accepts an `attachments=` parameter for images and PDFs (local files or URLs), providing visual context to the LLM for richer data validation against brand guides, schema diagrams, or reference documents. ([\#393](https://github.com/posit-dev/pointblank/issues/393))

* **Boundary enforcement with contracts and pipelines** --- New `Contract` and `Pipeline` classes enable dual-boundary validation at the source and target of data transformations. Contracts define schema expectations and validation steps with ownership metadata, while pipelines orchestrate the full validate-transform-validate workflow with short-circuit optimization. ([\#401](https://github.com/posit-dev/pointblank/issues/401))

### Bug Fixes

* Lazy frames are no longer prematurely collected during interrogation, preserving the performance benefits of deferred evaluation with Polars LazyFrames. ([\#398](https://github.com/posit-dev/pointblank/issues/398))

* `rows_distinct()` now correctly handles rows containing null values instead of dropping them from validation results. ([\#399](https://github.com/posit-dev/pointblank/issues/399))

* The MCP server now starts reliably across different versions of the `fastmcp` library by using version-aware instantiation with fallback strategies. ([\#400](https://github.com/posit-dev/pointblank/issues/400))

# v0.24.0

*2026-04-22* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.24.0)

## New Features

* Added the `get_dataframe_report()` method to `Validate` for writing validation results to a DataFrame (supports Polars, Pandas, and DuckDB output). ([@Meghansaha](https://github.com/Meghansaha), [\#341](https://github.com/posit-dev/pointblank/issues/341))
* Added OpenTelemetry (OTel) integration for exporting validation results as metrics, traces, and logs. Available as an optional dependency via the `otel` extra. ([\#383](https://github.com/posit-dev/pointblank/issues/383))
* Added Azure OpenAI as a model provider for both `Validate.prompt()` and `DraftValidation`. ([@howardbaik](https://github.com/howardbaik), [\#385](https://github.com/posit-dev/pointblank/issues/385), [\#387](https://github.com/posit-dev/pointblank/issues/387))

## Docs

* Reorganized demos into the new docs structure. ([\#381](https://github.com/posit-dev/pointblank/issues/381))
* Added a User Guide page on OpenTelemetry integration. ([\#383](https://github.com/posit-dev/pointblank/issues/383))
* Added Azure OpenAI usage and setup instructions to the User Guide. ([\#385](https://github.com/posit-dev/pointblank/issues/385), [\#387](https://github.com/posit-dev/pointblank/issues/387))

## New Contributors

* [@howardbaik](https://github.com/howardbaik) made their first contribution in [\#385](https://github.com/posit-dev/pointblank/issues/385)

Full Changelog: [v0.23.0...v0.24.0](https://github.com/posit-dev/pointblank/compare/v0.23.0...v0.24.0)

# v0.23.0

*2026-04-01* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.23.0)

## Features

* We now run pyrefly to infer types. ([@tylerriccio33](https://github.com/tylerriccio33), [\#374](https://github.com/posit-dev/pointblank/issues/374))
* Data generation now offers a locale code string preset. ([\#375](https://github.com/posit-dev/pointblank/issues/375))
* A credit card provider is now a string preset for data generation. ([\#377](https://github.com/posit-dev/pointblank/issues/377))

## Fixes:

* Audit the performance of lazy transformations by [@tylerriccio33](https://github.com/tylerriccio33) in https://github.com/posit-dev/pointblank/pull/373
* Aggregation and Reference Column Hardening by [@tylerriccio33](https://github.com/tylerriccio33) in https://github.com/posit-dev/pointblank/pull/372

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.22.0...v0.23.0](https://github.com/posit-dev/pointblank/compare/v0.22.0...v0.23.0)

# v0.22.0

*2026-02-26* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.22.0)

## New Features

* Expanded `generate_dataset()` country support with 29 new countries (EC, PA, SA, UA, AM, AZ, BO, CM, DO, GE, GT, HN, IL, JM, JO, KH, KZ, LB, MD, MM, MZ, NP, PY, RS, RW, SV, TZ, UY, UZ), bringing the total to 100 supported countries, along with expanded street lists and normalized industry names across existing countries. ([\#370](https://github.com/posit-dev/pointblank/issues/370), [\#371](https://github.com/posit-dev/pointblank/issues/371))
* Added `profile_fields()` as a composite helper that creates a dictionary of person-profile `StringField` objects for direct unpacking into a `Schema()`. Supports three tiers (`"minimal"`, `"standard"`, `"full"`), name splitting, column include/exclude, and a `prefix=` parameter for namespacing. ([\#367](https://github.com/posit-dev/pointblank/issues/367))
* Significantly expanded YAML workflow support with governance metadata (`owner`, `consumers`, `version`), `final_actions` and `reference` top-level keys, aggregate validation methods (`col_sum_gt`, `col_avg_le`, etc.), `col_pct_null`, `data_freshness`, shortcut syntax for the `active` parameter, unknown-key validation to catch typos, and YAML-to-Python roundtrip fidelity. ([\#369](https://github.com/posit-dev/pointblank/issues/369))

## Bug Fixes

* Fixed `preview()` failing on tables with duration (timedelta) columns by casting them to strings before display. ([\#368](https://github.com/posit-dev/pointblank/issues/368))

## Docs

* Added YAML reference and validation workflow guides covering governance metadata and aggregate methods. ([\#369](https://github.com/posit-dev/pointblank/issues/369))
* Updated data generation documentation with `profile_fields()` usage and 100-country support. ([\#367](https://github.com/posit-dev/pointblank/issues/367), [\#370](https://github.com/posit-dev/pointblank/issues/370), [\#371](https://github.com/posit-dev/pointblank/issues/371))

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.21.0...v0.22.0](https://github.com/posit-dev/pointblank/compare/v0.21.0...v0.22.0)

# v0.21.0

*2026-02-19* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.21.0)

## New Features

* Significantly enhanced `generate_dataset()` with locale mixing (`country=` now accepts lists or weighted dicts), frequency-weighted sampling via a 4-tier system, a `user_agent` preset with country-weighted browser selection, presets for hash digests (`md5`, `sha1`, `sha256`), barcodes (`ean8`, `ean13`), date strings (`date_between`, `date_range`, `future_date`, `past_date`), and ISO 3166-1 country codes (`country_code_2`, `country_code_3`), country-specific license plate formats, industry-coherent person-company pairing, a `generate_dataset` pytest fixture with automatic per-test seeding, and expanded country support (bringing the total to 71). ([\#352](https://github.com/posit-dev/pointblank/issues/352), [\#354](https://github.com/posit-dev/pointblank/issues/354), [\#355](https://github.com/posit-dev/pointblank/issues/355), [\#358](https://github.com/posit-dev/pointblank/issues/358), [\#360](https://github.com/posit-dev/pointblank/issues/360), [\#361](https://github.com/posit-dev/pointblank/issues/361), [\#362](https://github.com/posit-dev/pointblank/issues/362), [\#363](https://github.com/posit-dev/pointblank/issues/363), [\#364](https://github.com/posit-dev/pointblank/issues/364), [\#365](https://github.com/posit-dev/pointblank/issues/365), [\#366](https://github.com/posit-dev/pointblank/issues/366))
* Added expressions support for the `active=` parameter to provide for more flexible and dynamic validation workflows. ([\#349](https://github.com/posit-dev/pointblank/issues/349))

## Docs

* Added validation report notes output display in documentation examples. ([\#350](https://github.com/posit-dev/pointblank/issues/350))
* Improved docstrings for `generate_dataset()` and all `*_field()` functions. ([\#353](https://github.com/posit-dev/pointblank/issues/353))
* Fixed broken links in `quickstart.qmd` by removing incorrect path prefixes. ([@Meghansaha](https://github.com/Meghansaha), [\#357](https://github.com/posit-dev/pointblank/issues/357))
* Updated data generation documentation with new presets and features. ([\#359](https://github.com/posit-dev/pointblank/issues/359))

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.20.0...v0.21.0](https://github.com/posit-dev/pointblank/compare/v0.20.0...v0.21.0)

# v0.20.0

*2026-02-04* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.20.0)

## New Features

* Added the `generate_dataset()` function for creating realistic synthetic test data from `Schema` definitions, with a suite of field helper functions (`int_field()`, `string_field()`, `date_field()`, `name_field()`, etc.) and support for 50 country locales via the `country=` parameter. ([\#348](https://github.com/posit-dev/pointblank/issues/348))

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.19.0...v0.20.0](https://github.com/posit-dev/pointblank/compare/v0.19.0...v0.20.0)

# v0.19.0

*2026-01-21* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.19.0)

## New Features

* We can now specify `owner`, `consumers`, and `version` metadata for data validations within the `Validate` class. ([\#344](https://github.com/posit-dev/pointblank/issues/344))
* The new `data_freshness()` validation method has been added for easily checking the freshness of data. ([\#345](https://github.com/posit-dev/pointblank/issues/345))

## Fixes

* Added the `.step_report()` capability for the aggregate validation methods (e.g., `col_sum_gt()`, `col_sd_lt()`, etc.). ([\#343](https://github.com/posit-dev/pointblank/issues/343))
* Updated SVG icons for all of the aggregate validation methods. ([\#346](https://github.com/posit-dev/pointblank/issues/346))

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.18.0...v0.19.0](https://github.com/posit-dev/pointblank/compare/v0.18.0...v0.19.0)

# v0.18.0

*2026-01-13* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.18.0)

## New Features

* Added several validation methods that work on aggregates of column values (e.g.,`col_sum_gt()`, `col_sd_lt()`, etc.). ([@tylerriccio33](https://github.com/tylerriccio33), [\#332](https://github.com/posit-dev/pointblank/issues/332))

## Fixes

* Implemented fix for handling datetime strings in `_apply_segments()`. ([\#337](https://github.com/posit-dev/pointblank/issues/337))
* Added reference data as a default for aggregation comparison values. ([@tylerriccio33](https://github.com/tylerriccio33), [\#339](https://github.com/posit-dev/pointblank/issues/339))
* Add experimental gradual typing for development. ([@tylerriccio33](https://github.com/tylerriccio33), [\#198](https://github.com/posit-dev/pointblank/issues/198), [\#338](https://github.com/posit-dev/pointblank/issues/338))
* Improved the display of aggregation-type methods in the validation report. ([\#342](https://github.com/posit-dev/pointblank/issues/342))

## Docs

* Updated the reference API with aggregate check methods. ([\#340](https://github.com/posit-dev/pointblank/issues/340))

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.17.0...v0.18.0](https://github.com/posit-dev/pointblank/compare/v0.17.0...v0.18.0)

# v0.17.0

*2025-12-02* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.17.0)

## New Features

* All `col_schema_match()` validation steps are now accompanied by notes that describe the results. ([\#325](https://github.com/posit-dev/pointblank/issues/325))
* Notes appear in validation reports notes when columns are not found or none are resolved by use of column selectors. ([\#326](https://github.com/posit-dev/pointblank/issues/326))
* Validation reports now have informative notes for steps that use the `pre=` parameter. ([\#328](https://github.com/posit-dev/pointblank/issues/328))
* New options are available (in `get_tabular_report()` and globally in `config()`) for enabling/disabling validation report footer sections. ([\#327](https://github.com/posit-dev/pointblank/issues/327))
* Added the `test-core` target for running core tests (large time savings compared to running all tests). ([\#331](https://github.com/posit-dev/pointblank/issues/331))
* New validation method added, `col_pct_null()`, for checking the percentage of Null values in a column. ([\#290](https://github.com/posit-dev/pointblank/issues/290), [@tylerriccio33](https://github.com/tylerriccio33))

## Fixes

* Removed a duplicate paragraph in the docs. ([\#329](https://github.com/posit-dev/pointblank/issues/329), [@dpprdan](https://github.com/dpprdan))

## New Contributors

* [@dpprdan](https://github.com/dpprdan) made their first contribution in https://github.com/posit-dev/pointblank/pull/329

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.16.0...v0.17.0](https://github.com/posit-dev/pointblank/compare/v0.16.0...v0.17.0)

# v0.16.0

*2025-11-18* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.16.0)

## New Features

* Use of local thresholds settings will now produce notes at the bottom of the validation report table. ([\#318](https://github.com/posit-dev/pointblank/issues/318))
* Added the `print_database_tables()` function for printing a list of tables in a database connection. ([\#322](https://github.com/posit-dev/pointblank/issues/322), [@Meghansaha](https://github.com/Meghansaha))
* Added YAML support for several recently added validation methods. ([\#312](https://github.com/posit-dev/pointblank/issues/312))
* There are now report translations for all official EU languages. ([\#314](https://github.com/posit-dev/pointblank/issues/314))

## Fixes

* Ensured that Pointblank is compatible with Python 3.14 ([\#320](https://github.com/posit-dev/pointblank/issues/320))

## Docs

* Revised project website navigation to put the User Guide front and center. ([\#307](https://github.com/posit-dev/pointblank/issues/307), [\#321](https://github.com/posit-dev/pointblank/issues/321))
* Modified logo used in website. ([\#308](https://github.com/posit-dev/pointblank/issues/308))
* Added both the `llms.txt` and `llms-full.txt` files to the project website. ([\#310](https://github.com/posit-dev/pointblank/issues/310))
* Updated documentation with newly-added validation methods. ([\#311](https://github.com/posit-dev/pointblank/issues/311))
* Added a PDF version of the User Guide to the website ([\#313](https://github.com/posit-dev/pointblank/issues/313))
* Improved the appearance of the website's sidebar button (visible at constrained screen widths). ([\#315](https://github.com/posit-dev/pointblank/issues/315))
* Fixed broken contributor info links. ([\#316](https://github.com/posit-dev/pointblank/issues/316), [@Meghansaha](https://github.com/Meghansaha))

## New Contributors

* [@Meghansaha](https://github.com/Meghansaha) made their first contribution in https://github.com/posit-dev/pointblank/pull/316

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.15.0...v0.16.0](https://github.com/posit-dev/pointblank/compare/v0.15.0...v0.16.0)

# v0.15.0

*2025-10-28* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.15.0)

## New Features

* Several new validation methods were incorporated: `col_vals_within_spec()`, `col_vals_increasing()`, `col_vals_decreasing()`, and `tbl_match()`. ([\#304](https://github.com/posit-dev/pointblank/issues/304), [\#305](https://github.com/posit-dev/pointblank/issues/305), [\#306](https://github.com/posit-dev/pointblank/issues/306))
* The option to ignore SSL verification was added to the `DraftValidation` class via the new `verify_ssl=` parameter. ([\#302](https://github.com/posit-dev/pointblank/issues/302))
* Added the (internal for now) 'notes' functionality for validation step, which will allow for useful information in individual validation steps to be available post-interrogation. ([\#303](https://github.com/posit-dev/pointblank/issues/303))

## Fixes

* Altered the HTML tags of 'brief' text in validation reports for better display across different publishing environments. ([\#299](https://github.com/posit-dev/pointblank/issues/299))

## Docs

* Added a User Guide page on validation reports. ([\#300](https://github.com/posit-dev/pointblank/issues/300))

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.14.0...v0.15.0](https://github.com/posit-dev/pointblank/compare/v0.14.0...v0.15.0)

# v0.14.0

*2025-10-10* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.14.0)

## New Features

* Added the `.prompt()` validation method to enable data validation using LLMs, evaluating data in rows against natural language descriptions instead of programmatic rules. ([\#287](https://github.com/posit-dev/pointblank/issues/287))
* The new `write_file()` and `read_file()` functions allow for writing/reading validation objects to and from disk. ([\#291](https://github.com/posit-dev/pointblank/issues/291))
* More translation languages added (`"id"`, `"uk"`, `"he"`, `"th"`, and `"fa"`). ([\#293](https://github.com/posit-dev/pointblank/issues/293))

## Docs

* Summary fields in the `get_validation_summary()` docs examples were updated. ([@jrycw](https://github.com/jrycw), [\#284](https://github.com/posit-dev/pointblank/issues/284))
* The `yaml_to_python()` function now has published docs on the project website. ([@jrycw](https://github.com/jrycw), [\#288](https://github.com/posit-dev/pointblank/issues/288))
* There's now a Posit badge in the header of the project website. ([\#292](https://github.com/posit-dev/pointblank/issues/292))

## Fixes

* Zero-row tables are now better handled in the validation workflow. ([\#297](https://github.com/posit-dev/pointblank/issues/297))

## Chores

* Added many tests to improve code coverage. ([\#294](https://github.com/posit-dev/pointblank/issues/294), [\#298](https://github.com/posit-dev/pointblank/issues/298))
* New tests and documentation now available for validations involving datetime + timezone comparisons. ([\#289](https://github.com/posit-dev/pointblank/issues/289))

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.13.4...v0.14.0](https://github.com/posit-dev/pointblank/compare/v0.13.4...v0.14.0)

# v0.13.4

*2025-09-19* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.13.4)

## New Features

* Add Enum support to `col_vals_in_set()` and `col_vals_not_in_set()`. ([\#280](https://github.com/posit-dev/pointblank/issues/280))
* The `col_vals_regex()` validation method now has the `inverse=` parameter to enable negative regex matching. ([\#282](https://github.com/posit-dev/pointblank/issues/282))

## Fixes

* The usage of `pre=` is now better isolated to the steps using it. ([\#283](https://github.com/posit-dev/pointblank/issues/283))

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.13.3...v0.13.4](https://github.com/posit-dev/pointblank/compare/v0.13.3...v0.13.4)

# v0.13.3

*2025-09-18* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.13.3)

## New Features

* Added the `namespaces=` parameter to `yaml_interrogate()` to facilitate authoring of custom actions. ([@mark-druffel](https://github.com/mark-druffel), [\#277](https://github.com/posit-dev/pointblank/issues/277))

## Fixes

* Fixed error when using `brief=` with `segments=seg_group()`. ([\#275](https://github.com/posit-dev/pointblank/issues/275))

## New Contributors

* [@mark-druffel](https://github.com/mark-druffel) made their first contribution in https://github.com/posit-dev/pointblank/pull/277

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.13.2...v0.13.3](https://github.com/posit-dev/pointblank/compare/v0.13.2...v0.13.3)

# v0.13.2

*2025-09-05* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.13.2)

## New Features

* String-based comparisons are now possible in the `col_vals_eq()` and `col_vals_ne()` validation methods. ([\#272](https://github.com/posit-dev/pointblank/issues/272))

## Fixes

* We can now enable passing of `NaN` values during interrogation when `na_pass=True`. ([\#271](https://github.com/posit-dev/pointblank/issues/271))
* A `col_vals_expr()`-based step can now be used with the `get_step_report()` method. ([\#273](https://github.com/posit-dev/pointblank/issues/273))

## Chores

* Fixed all CI test failures and warnings. ([\#270](https://github.com/posit-dev/pointblank/issues/270))

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.13.1...v0.13.2](https://github.com/posit-dev/pointblank/compare/v0.13.1...v0.13.2)

# v0.13.1

*2025-08-29* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.13.1)

## Fixes

* Several MCP server issues have been fixed. ([\#265](https://github.com/posit-dev/pointblank/issues/265))

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.13.0...v0.13.1](https://github.com/posit-dev/pointblank/compare/v0.13.0...v0.13.1)

# v0.13.0

*2025-08-28* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.13.0)

## New Features

* Incorporated a Model Context Protocol (MCP) server implementation. ([\#239](https://github.com/posit-dev/pointblank/issues/239), [\#264](https://github.com/posit-dev/pointblank/issues/264), [@pipaber](https://github.com/pipaber))

## Docs

* New installation instructions for adding Pointblank to pixi projects. ([\#263](https://github.com/posit-dev/pointblank/issues/263), [@gregorywaynepower](https://github.com/gregorywaynepower))

## Chores

* Added Makefile pre-commit targets. ([\#262](https://github.com/posit-dev/pointblank/issues/262), [@tylerriccio33](https://github.com/tylerriccio33))
* Reorganized tests and added new ones. ([\#261](https://github.com/posit-dev/pointblank/issues/261))

## New Contributors

* [@pipaber](https://github.com/pipaber) made their first contribution in https://github.com/posit-dev/pointblank/pull/239

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.12.2...v0.13.0](https://github.com/posit-dev/pointblank/compare/v0.12.2...v0.13.0)

# v0.12.2

*2025-08-16* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.12.2)

## New Features

* Added the `set_tbl()` method and also the `set_tbl=` parameter to `yaml_interrogate()`. ([\#260](https://github.com/posit-dev/pointblank/issues/260))

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.12.1...v0.12.2](https://github.com/posit-dev/pointblank/compare/v0.12.1...v0.12.2)

# v0.12.1

*2025-08-11* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.12.1)

## New Features

* Pointblank now internally handles all Ibis tables using Narwhals. ([\#257](https://github.com/posit-dev/pointblank/issues/257))

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.12.0...v0.12.1](https://github.com/posit-dev/pointblank/compare/v0.12.0...v0.12.1)

# v0.12.0

*2025-08-07* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.12.0)

## New Features

* The segmentation feature was expanded by way of the new `seg_group()` helper function. ([\#243](https://github.com/posit-dev/pointblank/issues/243))
* You can now validate Spark DataFrames without using Ibis (we now internally process those using Narwhals). ([\#256](https://github.com/posit-dev/pointblank/issues/256))

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.11.6...v0.12.0](https://github.com/posit-dev/pointblank/compare/v0.11.6...v0.12.0)

# v0.11.6

*2025-07-29* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.11.6)

## Docs

* Enhanced YAML documentation by creating two new articles for the User Guide. ([\#249](https://github.com/posit-dev/pointblank/issues/249))

## Fixes

* Specify `ignore_nulls=True` in `nw.all_horizontal`. ([@MarcoGorelli](https://github.com/MarcoGorelli), [\#251](https://github.com/posit-dev/pointblank/issues/251))

## New Contributors

* [@MarcoGorelli](https://github.com/MarcoGorelli) made their first contribution in https://github.com/posit-dev/pointblank/pull/251

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.11.5...v0.11.6](https://github.com/posit-dev/pointblank/compare/v0.11.5...v0.11.6)

# v0.11.5

*2025-07-24* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.11.5)

* Added `pyyaml` as a dependency.

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.11.4...v0.11.5](https://github.com/posit-dev/pointblank/compare/v0.11.4...v0.11.5)

# v0.11.4

*2025-07-23* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.11.4)

## New Features

* It's now possible to define YAML configuration files for validation workflows and run the YAML validations through `yaml_interrogate()` or in the Pointblank CLI via `pb run` ([\#247](https://github.com/posit-dev/pointblank/issues/247), [\#248](https://github.com/posit-dev/pointblank/issues/248))

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.11.3...v0.11.4](https://github.com/posit-dev/pointblank/compare/v0.11.3...v0.11.4)

# v0.11.3

*2025-07-18* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.11.3)

## New Features

* The CLI has the new `pb pl` command, allowing you to run Polars at the command line. ([\#246](https://github.com/posit-dev/pointblank/issues/246))

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.11.2...v0.11.3](https://github.com/posit-dev/pointblank/compare/v0.11.2...v0.11.3)

# v0.11.2

*2025-07-08* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.11.2)

## Fixes

* The display of the CLI's `pb run` output is much improved and more closely follows the tabular HTML output of the Python API. ([\#240](https://github.com/posit-dev/pointblank/issues/240))
* For the CLI's `pb validate` and `pb run` commands, the extract limit is now correctly applied to written CSVs (while displayed extracts will always have a limit of 10). ([\#242](https://github.com/posit-dev/pointblank/issues/242))

## Documentation

* Improved the CLI articles in the User Guide. ([\#236](https://github.com/posit-dev/pointblank/issues/236))
* Updated the CLI demonstration gif for the project website. ([\#241](https://github.com/posit-dev/pointblank/issues/241))

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.11.1...v0.11.2](https://github.com/posit-dev/pointblank/compare/v0.11.1...v0.11.2)

# v0.11.1

*2025-06-26* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.11.1)

## New Features

* Have consistent input ingestion for all classes/functions with a `data=` parameter. ([\#223](https://github.com/posit-dev/pointblank/issues/223))
* Enable data to be obtained via GitHub URLs. ([\#224](https://github.com/posit-dev/pointblank/issues/224))
* Allow CLI's `pb validate` to perform multiple validations. ([\#231](https://github.com/posit-dev/pointblank/issues/231))
* For CLI's `pb validate` allow `--column` to use column index. ([\#233](https://github.com/posit-dev/pointblank/issues/233))

## Fixes

* Use `_process_data()` to centralize data ingest functionality. ([\#225](https://github.com/posit-dev/pointblank/issues/225), [\#226](https://github.com/posit-dev/pointblank/issues/226))
* Improve display of tables in CLI. ([\#227](https://github.com/posit-dev/pointblank/issues/227))
* Simplify use of extracts in CLI. ([\#228](https://github.com/posit-dev/pointblank/issues/228))
* Rework `pb validate` to primarily be a validation script runner. ([\#229](https://github.com/posit-dev/pointblank/issues/229))
* Make CLI table styling consistent across all commands. ([\#234](https://github.com/posit-dev/pointblank/issues/234))
* Improve messages with `pb validate <data>` default and add `--list-checks` option. ([\#230](https://github.com/posit-dev/pointblank/issues/230))

## Documentation

* Update VHS-based terminal recordings. ([\#232](https://github.com/posit-dev/pointblank/issues/232))
* Create two new CLI utility articles. ([\#235](https://github.com/posit-dev/pointblank/issues/235))

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.11.0...v0.11.1](https://github.com/posit-dev/pointblank/compare/v0.11.0...v0.11.1)

# v0.11.0

*2025-06-20* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.11.0)

## New Features

* The `pb` CLI utility has been added to enable: (1) quick data quality checks, (2) exploration of data at the command line, and (3) easy integration with shell scripts and automation workflows. ([\#221](https://github.com/posit-dev/pointblank/issues/221))

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.10.0...v0.11.0](https://github.com/posit-dev/pointblank/compare/v0.10.0...v0.11.0)

# v0.10.0

*2025-06-18* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.10.0)

## New Features

* It's now possible to validate Polars LazyFrames. ([\#200](https://github.com/posit-dev/pointblank/issues/200))
* Paths to CSV and Parquet files can now be used as inputs for `Validate` and `preview()`. ([\#213](https://github.com/posit-dev/pointblank/issues/213), [\#214](https://github.com/posit-dev/pointblank/issues/214), [\#217](https://github.com/posit-dev/pointblank/issues/217))
* The `get_data_path()` function was added so that paths to internal CSV and Parquet example datasets can be accessed. ([\#215](https://github.com/posit-dev/pointblank/issues/215))
* Data connection strings can be used directly with `Validate` to connect to DB tables via Ibis. ([\#216](https://github.com/posit-dev/pointblank/issues/216))

## Fixes

* The `DataScan` class was refactored to expose data and statistics consistently. ([@tylerriccio33](https://github.com/tylerriccio33), [\#94](https://github.com/posit-dev/pointblank/issues/94))
* Pass/fail result counting during interrogation is now more computationally efficient. ([\#203](https://github.com/posit-dev/pointblank/issues/203))
* Validation steps using `col_vals_expr()` can now correctly return data extracts (and produce a CSV button in the validation report table). ([@zilto](https://github.com/zilto), [\#197](https://github.com/posit-dev/pointblank/issues/197))
* A dependency on Pandas during the rendering validation report tables was eliminated. ([\#220](https://github.com/posit-dev/pointblank/issues/220))
* An unwanted scrollbar in the API reference pages (obscuring text for parameters) was removed. ([@matt-humphrey](https://github.com/matt-humphrey), [\#218](https://github.com/posit-dev/pointblank/issues/218))

## Documentation

* The project website's API reference underwent several layout and typesetting changes for the better. ([\#204](https://github.com/posit-dev/pointblank/issues/204), [\#205](https://github.com/posit-dev/pointblank/issues/205), [\#208](https://github.com/posit-dev/pointblank/issues/208), [\#209](https://github.com/posit-dev/pointblank/issues/209))
* Terminology throughout the documentation was improved so that users can better distinguish column- and row-based validation methods. ([\#199](https://github.com/posit-dev/pointblank/issues/199))
* A few more Pointblank demos were added to the project website's Examples page. ([\#210](https://github.com/posit-dev/pointblank/issues/210))
* Several posts were added to the Pointblog. ([\#177](https://github.com/posit-dev/pointblank/issues/177), [\#202](https://github.com/posit-dev/pointblank/issues/202))
* Improved the interlinking in the User Guide thanks to new functionality in quartodoc. ([\#191](https://github.com/posit-dev/pointblank/issues/191), [\#212](https://github.com/posit-dev/pointblank/issues/212))

## New Contributors

* [@zilto](https://github.com/zilto) made their first contribution in https://github.com/posit-dev/pointblank/pull/197
* [@matt-humphrey](https://github.com/matt-humphrey) made their first contribution in https://github.com/posit-dev/pointblank/pull/218

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.9.6...v0.10.0](https://github.com/posit-dev/pointblank/compare/v0.9.6...v0.10.0)

# v0.9.6

*2025-05-23* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.9.6)

## Minor Improvements and bug Fixes

* Added the `above_threshold()` method to determine whether steps exceeded a specific threshold level. ([\#184](https://github.com/posit-dev/pointblank/issues/184))
* There's now support for BigQuery Ibis-backend tables. ([\#190](https://github.com/posit-dev/pointblank/issues/190))

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.9.5...v0.9.6](https://github.com/posit-dev/pointblank/compare/v0.9.5...v0.9.6)

# v0.9.5

*2025-05-20* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.9.5)

## Minor improvements and bug fixes

* Added the `assert_below_threshold()` method to raise an `AssertionError` if validation steps exceed a specified threshold level. ([\#183](https://github.com/posit-dev/pointblank/issues/183))
* We now allow `assert_passing()` to use `interrogate()` when needed. ([\#182](https://github.com/posit-dev/pointblank/issues/182))
* The printing of a `Schema` object no longer errors if a column doesn't have a declared data type. ([\#181](https://github.com/posit-dev/pointblank/issues/181))

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.9.4...v0.9.5](https://github.com/posit-dev/pointblank/compare/v0.9.4...v0.9.5)

# v0.9.4

*2025-05-08* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.9.4)

## New Features and Fixes

* Add the `global_sales` dataset, by [@rich-iannone](https://github.com/rich-iannone) in https://github.com/posit-dev/pointblank/pull/174
* Use Python 3.8 and 3.9 compatible type aliases, by [@rich-iannone](https://github.com/rich-iannone) in https://github.com/posit-dev/pointblank/pull/175
* Incorporate templating variables for segments in `brief=`, by [@rich-iannone](https://github.com/rich-iannone) in https://github.com/posit-dev/pointblank/pull/176

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.9.2...v0.9.4](https://github.com/posit-dev/pointblank/compare/v0.9.2...v0.9.4)

# v0.9.2

*2025-05-06* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.9.2)

## What's Changed

* Added the `specially()` validation method, by [@rich-iannone](https://github.com/rich-iannone) in https://github.com/posit-dev/pointblank/pull/172

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.9.1...v0.9.2](https://github.com/posit-dev/pointblank/compare/v0.9.1...v0.9.2)

# v0.9.1

*2025-05-02* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.9.1)

## New Features

* Added the `rows_complete()` validation method, by [@rich-iannone](https://github.com/rich-iannone) in https://github.com/posit-dev/pointblank/pull/171

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.9.0...v0.9.1](https://github.com/posit-dev/pointblank/compare/v0.9.0...v0.9.1)

# v0.9.0

*2025-04-28* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.9.0)

## New Features

* There's now support for data segmentation within a wide variety of validation methods (with the new `segments=` argument), by [@rich-iannone](https://github.com/rich-iannone) in https://github.com/posit-dev/pointblank/pull/170
* Implemented parallelization of tests to decrease the overall duration of tests, by [@tylerriccio33](https://github.com/tylerriccio33) in https://github.com/posit-dev/pointblank/pull/165

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.8.7...v0.9.0](https://github.com/posit-dev/pointblank/compare/v0.8.7...v0.9.0)

# v0.8.7

*2025-04-21* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.8.7)

## New Features

* Allow `None` in `col_vals_in_set()` by [@tylerriccio33](https://github.com/tylerriccio33), https://github.com/posit-dev/pointblank/pull/162

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.8.6...v0.8.7](https://github.com/posit-dev/pointblank/compare/v0.8.6...v0.8.7)

# v0.8.6

*2025-04-16* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.8.6)

## New Features

* Added the `conjointly()` validation method, by [@rich-iannone](https://github.com/rich-iannone) (https://github.com/posit-dev/pointblank/pull/159, https://github.com/posit-dev/pointblank/pull/160)

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.8.5...v0.8.6](https://github.com/posit-dev/pointblank/compare/v0.8.5...v0.8.6)

# v0.8.5

*2025-04-15* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.8.5)

## New Features

* Added step report functionality for `rows_distinct()` validation steps, by [@rich-iannone](https://github.com/rich-iannone) in https://github.com/posit-dev/pointblank/pull/157

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.8.4...v0.8.5](https://github.com/posit-dev/pointblank/compare/v0.8.4...v0.8.5)

# v0.8.4

*2025-04-12* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.8.4)

## New Features

* All step reports are now translated according to the `Validate(lang=)` value, by [@rich-iannone](https://github.com/rich-iannone) in https://github.com/posit-dev/pointblank/pull/155

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.8.3...v0.8.4](https://github.com/posit-dev/pointblank/compare/v0.8.3...v0.8.4)

# v0.8.3

*2025-04-10* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.8.3)

## New Features

* Added Arabic, Hindi, and Greek translations for automatically-generated briefs and for the validation report table, by [@rich-iannone](https://github.com/rich-iannone) (https://github.com/posit-dev/pointblank/pull/150, https://github.com/posit-dev/pointblank/pull/151, https://github.com/posit-dev/pointblank/pull/152)

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.8.2...v0.8.3](https://github.com/posit-dev/pointblank/compare/v0.8.2...v0.8.3)

# v0.8.2

*2025-04-09* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.8.2)

## New Features and Fixes

* Added the `send_slack_notification()` function for creating a Slack notification action, by [@rich-iannone](https://github.com/rich-iannone) in https://github.com/posit-dev/pointblank/pull/147
* Updated the `get_api_text()` utility function, by [@rich-iannone](https://github.com/rich-iannone) in https://github.com/posit-dev/pointblank/pull/148

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.8.1...v0.8.2](https://github.com/posit-dev/pointblank/compare/v0.8.1...v0.8.2)

# v0.8.1

*2025-04-08* · [GitHub](https://github.com/posit-dev/pointblank/releases/tag/v0.8.1)

## New Features and Fixes

* Added the ability to define final actions for validation (post interrogation), by [@rich-iannone](https://github.com/rich-iannone) in https://github.com/posit-dev/pointblank/pull/146
* Refined translations for the `zh-Hant` lang, by [@jrycw](https://github.com/jrycw) in https://github.com/posit-dev/pointblank/pull/143

**Full Changelog**: [https://github.com/posit-dev/pointblank/compare/v0.8.0...v0.8.1](https://github.com/posit-dev/pointblank/compare/v0.8.0...v0.8.1)
