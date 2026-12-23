# Reference

## Validate

When performing data validation, use the [Validate](Validate.md#pointblank.Validate) class to get the process started. It takes the target table and options for metadata and failure thresholds (using the [Thresholds](Thresholds.md#pointblank.Thresholds) class or shorthands). The [Validate](Validate.md#pointblank.Validate) class has numerous methods for defining validation steps and for obtaining post-interrogation metrics and data.

::: {.definition-list}

* [Validate](Validate.md#pointblank.Validate)
  - Workflow for defining a set of validations on a table and interrogating for results.
* [Thresholds](Thresholds.md#pointblank.Thresholds)
  - Definition of threshold values.
* [Actions](Actions.md#pointblank.Actions)
  - Definition of action values.
* [FinalActions](FinalActions.md#pointblank.FinalActions)
  - Define actions to be taken after validation is complete.
* [Schema](Schema.md#pointblank.Schema)
  - Definition of a schema object.
* [DraftValidation](DraftValidation.md#pointblank.DraftValidation)
  - Draft a validation plan for a given table using an LLM.
* [EditValidation](EditValidation.md#pointblank.EditValidation)
  - Edit an existing validation plan with a plain-English instruction using an LLM.
* [MissingSpec](MissingSpec.md#pointblank.MissingSpec)
  - Specification for structured missing values in a column.

:::

## Contracts and Pipelines

Use [Contract](Contract.md#pointblank.Contract) and [Step](Step.md#pointblank.Step) to define declarative data quality contracts that specify what valid data looks like. Use [Steps](Steps.md#pointblank.Steps) to build reusable step libraries with a fluent API and compose them into [Validate](Validate.md#pointblank.Validate) plans via [add\_steps()](Validate.add_steps.md#pointblank.Validate.add_steps). Use [Pipeline](Pipeline.md#pointblank.Pipeline) to enforce contracts at both boundaries of a data transformation (source and target), producing a [PipelineResult](PipelineResult.md#pointblank.PipelineResult) with full introspection into what passed and what failed.

::: {.definition-list}

* [Contract](Contract.md#pointblank.Contract)
  - A declarative boundary contract for pipeline data.
* [Step](Step.md#pointblank.Step)
  - A single validation step, stored as data.
* [Steps](Steps.md#pointblank.Steps)
  - A reusable collection of validation step definitions.
* [Validate.add\_steps()](Validate.add_steps.md#pointblank.Validate.add_steps)
  - Add the steps from one or more [Steps](Steps.md#pointblank.Steps) collections to the validation.
* [Pipeline](Pipeline.md#pointblank.Pipeline)
  - Enforce data contracts at both ends of a data transformation.
* [PipelineResult](PipelineResult.md#pointblank.PipelineResult)
  - The outcome of running a data pipeline.
* [ContractViolationError](ContractViolationError.md#pointblank.ContractViolationError)
  - The error raised when data fails a contract with `on_violation="raise"`.

:::

## Contract Import/Export

Import external schema definitions (JSON Schema, Frictionless Table Schema, and more) into Pointblank validation workflows, or export Pointblank contracts to those formats. Use [import\_contract()](import_contract.md#pointblank.import_contract) as the entry point, [export\_contract()](export_contract.md#pointblank.export_contract) for the reverse, and [register\_adapter()](register_adapter.md#pointblank.register_adapter) to add support for custom formats.

::: {.definition-list}

* [import\_contract()](import_contract.md#pointblank.import_contract)
  - Import a contract or schema written in another format.
* [export\_contract()](export_contract.md#pointblank.export_contract)
  - Export a Pointblank validation or contract to another format.
* [list\_adapters()](list_adapters.md#pointblank.list_adapters)
  - List the formats available for contract import and export.
* [register\_adapter()](register_adapter.md#pointblank.register_adapter)
  - Register a contract adapter so that it can be used for import and export.
* [ContractImport](ContractImport.md#pointblank.ContractImport)
  - The result of importing a contract or schema from another format.
* [ContractAdapter](ContractAdapter.md#pointblank.ContractAdapter)
  - The base class for adapters that translate contracts to and from other formats.
* [adapters.MappedConstraint](adapters.MappedConstraint.md#pointblank.adapters.MappedConstraint)
  - A rule from an external format, translated into a Pointblank validation step.

:::

## Validation Steps

Validation steps are sequential validations on the target data. Call [Validate](Validate.md#pointblank.Validate)\'s validation methods to build up a validation plan: a collection of steps that provides good validation coverage.

::: {.definition-list}

* [Validate.col\_vals\_gt()](Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt)
  - Are column data greater than a fixed value or data in another column?
* [Validate.col\_vals\_lt()](Validate.col_vals_lt.md#pointblank.Validate.col_vals_lt)
  - Are column data less than a fixed value or data in another column?
* [Validate.col\_vals\_ge()](Validate.col_vals_ge.md#pointblank.Validate.col_vals_ge)
  - Are column data greater than or equal to a fixed value or data in another column?
* [Validate.col\_vals\_le()](Validate.col_vals_le.md#pointblank.Validate.col_vals_le)
  - Are column data less than or equal to a fixed value or data in another column?
* [Validate.col\_vals\_eq()](Validate.col_vals_eq.md#pointblank.Validate.col_vals_eq)
  - Are column data equal to a fixed value or data in another column?
* [Validate.col\_vals\_ne()](Validate.col_vals_ne.md#pointblank.Validate.col_vals_ne)
  - Are column data not equal to a fixed value or data in another column?
* [Validate.col\_vals\_between()](Validate.col_vals_between.md#pointblank.Validate.col_vals_between)
  - Do column data lie between two specified values or data in other columns?
* [Validate.col\_vals\_outside()](Validate.col_vals_outside.md#pointblank.Validate.col_vals_outside)
  - Do column data lie outside of two specified values or data in other columns?
* [Validate.col\_vals\_in\_set()](Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set)
  - Validate whether column values are in a set of values.
* [Validate.col\_vals\_not\_in\_set()](Validate.col_vals_not_in_set.md#pointblank.Validate.col_vals_not_in_set)
  - Validate whether column values are not in a set of values.
* [Validate.col\_vals\_increasing()](Validate.col_vals_increasing.md#pointblank.Validate.col_vals_increasing)
  - Are column data increasing by row?
* [Validate.col\_vals\_decreasing()](Validate.col_vals_decreasing.md#pointblank.Validate.col_vals_decreasing)
  - Are column data decreasing by row?
* [Validate.col\_vals\_not\_outlier()](Validate.col_vals_not_outlier.md#pointblank.Validate.col_vals_not_outlier)
  - Validate whether column values aren't outliers.
* [Validate.col\_vals\_within\_runs()](Validate.col_vals_within_runs.md#pointblank.Validate.col_vals_within_runs)
  - Validate whether column values are within the spread of reference runs.
* [Validate.col\_vals\_null()](Validate.col_vals_null.md#pointblank.Validate.col_vals_null)
  - Validate whether values in a column are Null.
* [Validate.col\_vals\_not\_null()](Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null)
  - Validate whether values in a column are not Null.
* [Validate.col\_vals\_blank()](Validate.col_vals_blank.md#pointblank.Validate.col_vals_blank)
  - Validate whether values in a column are blank strings.
* [Validate.col\_vals\_not\_blank()](Validate.col_vals_not_blank.md#pointblank.Validate.col_vals_not_blank)
  - Validate whether values in a column are not blank strings.
* [Validate.col\_vals\_regex()](Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex)
  - Validate whether column values match a regular expression pattern.
* [Validate.col\_vals\_within\_spec()](Validate.col_vals_within_spec.md#pointblank.Validate.col_vals_within_spec)
  - Validate whether column values fit within a specification.
* [Validate.col\_vals\_str\_len()](Validate.col_vals_str_len.md#pointblank.Validate.col_vals_str_len)
  - Validate whether the length of string values falls within specified bounds.
* [Validate.col\_vals\_in\_table()](Validate.col_vals_in_table.md#pointblank.Validate.col_vals_in_table)
  - Validate that column values exist in a reference table (referential integrity).
* [Validate.col\_vals\_expr()](Validate.col_vals_expr.md#pointblank.Validate.col_vals_expr)
  - Validate column values using a custom expression.
* [Validate.col\_vals\_sql()](Validate.col_vals_sql.md#pointblank.Validate.col_vals_sql)
  - Validate that each row meets a condition written in SQL.
* [Validate.col\_exists()](Validate.col_exists.md#pointblank.Validate.col_exists)
  - Validate whether one or more columns exist in the table.
* [Validate.col\_pct\_null()](Validate.col_pct_null.md#pointblank.Validate.col_pct_null)
  - Validate whether a column has a specific percentage of Null values.
* [Validate.col\_pct\_missing()](Validate.col_pct_missing.md#pointblank.Validate.col_pct_missing)
  - Validate that the percentage of *structured* missing values stays within a limit.
* [Validate.col\_missing\_coded()](Validate.col_missing_coded.md#pointblank.Validate.col_missing_coded)
  - Validate that all missing values in a column are *coded* (no uncoded nulls).
* [Validate.col\_missing\_only\_coded()](Validate.col_missing_only_coded.md#pointblank.Validate.col_missing_only_coded)
  - Validate that a column contains only documented codes and legitimate values.
* [Validate.col\_missing\_consistent()](Validate.col_missing_consistent.md#pointblank.Validate.col_missing_consistent)
  - Validate that related columns share a consistent missingness pattern for a given reason.
* [Validate.rows\_distinct()](Validate.rows_distinct.md#pointblank.Validate.rows_distinct)
  - Validate whether rows in the table are distinct.
* [Validate.rows\_complete()](Validate.rows_complete.md#pointblank.Validate.rows_complete)
  - Validate whether row data are complete by having no missing values.
* [Validate.col\_schema\_match()](Validate.col_schema_match.md#pointblank.Validate.col_schema_match)
  - Do columns in the table (and their types) match a predefined schema?
* [Validate.row\_count\_match()](Validate.row_count_match.md#pointblank.Validate.row_count_match)
  - Validate whether the row count of the table matches a specified count.
* [Validate.col\_count\_match()](Validate.col_count_match.md#pointblank.Validate.col_count_match)
  - Validate whether the column count of the table matches a specified count.
* [Validate.data\_freshness()](Validate.data_freshness.md#pointblank.Validate.data_freshness)
  - Validate that data in a datetime column is not older than a specified maximum age.
* [Validate.tbl\_match()](Validate.tbl_match.md#pointblank.Validate.tbl_match)
  - Validate whether the target table matches a comparison table.
* [Validate.tbl\_reconcile()](Validate.tbl_reconcile.md#pointblank.Validate.tbl_reconcile)
  - Validate that aggregates of the target table reconcile with a comparison table.
* [Validate.conjointly()](Validate.conjointly.md#pointblank.Validate.conjointly)
  - Perform multiple row-wise validations for joint validity.
* [Validate.specially()](Validate.specially.md#pointblank.Validate.specially)
  - Perform a specialized validation with customized logic.
* [Validate.prompt()](Validate.prompt.md#pointblank.Validate.prompt)
  - Validate rows using AI/LLM-powered analysis.
* [Validate.col\_vals\_scored()](Validate.col_vals_scored.md#pointblank.Validate.col_vals_scored)
  - Validate whether rows have a score from a model within bounds.
* [Validate.rows\_near\_distinct()](Validate.rows_near_distinct.md#pointblank.Validate.rows_near_distinct)
  - Validate whether the text of rows has no near duplicates.
* [Validate.rows\_not\_contaminated()](Validate.rows_not_contaminated.md#pointblank.Validate.rows_not_contaminated)
  - Validate whether the text of rows doesn't overlap with a reference, such as a benchmark.
* [Validate.col\_vals\_chat\_format()](Validate.col_vals_chat_format.md#pointblank.Validate.col_vals_chat_format)
  - Validate whether column values are well-formed chat conversations.
* [Validate.col\_vals\_text\_quality()](Validate.col_vals_text_quality.md#pointblank.Validate.col_vals_text_quality)
  - Validate whether text passes the heuristic quality filters of web text.
* [Validate.col\_vals\_in\_language()](Validate.col_vals_in_language.md#pointblank.Validate.col_vals_in_language)
  - Validate whether text is in the expected language.
* [Validate.col\_vals\_token\_len()](Validate.col_vals_token_len.md#pointblank.Validate.col_vals_token_len)
  - Validate whether the length of text in tokens is within bounds.
* [Validate.col\_vals\_no\_pii()](Validate.col_vals_no_pii.md#pointblank.Validate.col_vals_no_pii)
  - Validate whether text has no personal information.

:::

## Geospatial

These validation methods check geometry columns (GeoPandas, WKB, WKT, GeoArrow, and the spatial types of DuckDB and PostGIS) and points made from longitude and latitude columns with [geo.point()](geo.point.md#pointblank.geo.point): whether each is valid, whether it's inside a region (a bounding box, a country, land, any polygon, or a region given in each row), whether it's of the expected types, whether the column is in the expected CRS, whether its coordinates have enough decimals, whether too many rows share a location, and whether the points of a track move faster than they can. Other methods check the rows against each other: for overlapping polygons, polygons that don't form a valid coverage (or leave gaps), lines that dangle or cross with no junction, and points far from all the others. The measures of geometries ([geo.area()](geo.area.md#pointblank.geo.area), [geo.length()](geo.length.md#pointblank.geo.length), [geo.n\_points()](geo.n_points.md#pointblank.geo.n_points), [geo.x()](geo.x.md#pointblank.geo.x), [geo.y()](geo.y.md#pointblank.geo.y), [geo.inscribed\_radius()](geo.inscribed_radius.md#pointblank.geo.inscribed_radius), and [geo.clearance()](geo.clearance.md#pointblank.geo.clearance)) can be checked with the comparison methods.

::: {.definition-list}

* [Validate.col\_vals\_geo\_valid()](Validate.col_vals_geo_valid.md#pointblank.Validate.col_vals_geo_valid)
  - Validate whether geometries (or points) are valid.
* [Validate.col\_vals\_geo\_in\_region()](Validate.col_vals_geo_in_region.md#pointblank.Validate.col_vals_geo_in_region)
  - Validate whether geometries (or points) are inside a region.
* [Validate.col\_vals\_geo\_type()](Validate.col_vals_geo_type.md#pointblank.Validate.col_vals_geo_type)
  - Validate whether geometries are of the given types.
* [Validate.col\_geo\_crs\_match()](Validate.col_geo_crs_match.md#pointblank.Validate.col_geo_crs_match)
  - Validate whether the CRS of a geometry column is the expected one.
* [Validate.col\_vals\_geo\_precision()](Validate.col_vals_geo_precision.md#pointblank.Validate.col_vals_geo_precision)
  - Validate whether coordinates have enough decimals.
* [Validate.col\_vals\_geo\_not\_stacked()](Validate.col_vals_geo_not_stacked.md#pointblank.Validate.col_vals_geo_not_stacked)
  - Validate whether too many rows share a location.
* [Validate.col\_vals\_geo\_speed()](Validate.col_vals_geo_speed.md#pointblank.Validate.col_vals_geo_speed)
  - Validate whether the points of a track move faster than they can.
* [Validate.col\_vals\_geo\_not\_overlapping()](Validate.col_vals_geo_not_overlapping.md#pointblank.Validate.col_vals_geo_not_overlapping)
  - Validate whether the polygons of a column overlap each other.
* [Validate.col\_vals\_geo\_coverage()](Validate.col_vals_geo_coverage.md#pointblank.Validate.col_vals_geo_coverage)
  - Validate whether the polygons of a column form a valid coverage.
* [Validate.col\_vals\_geo\_not\_dangling()](Validate.col_vals_geo_not_dangling.md#pointblank.Validate.col_vals_geo_not_dangling)
  - Validate whether the lines of a column have dangling ends.
* [Validate.col\_vals\_geo\_noded()](Validate.col_vals_geo_noded.md#pointblank.Validate.col_vals_geo_noded)
  - Validate whether the lines of a column meet only at their vertices.
* [Validate.col\_vals\_geo\_not\_isolated()](Validate.col_vals_geo_not_isolated.md#pointblank.Validate.col_vals_geo_not_isolated)
  - Validate whether each geometry has other rows\' geometries near it.
* [geo.point()](geo.point.md#pointblank.geo.point)
  - Make a point from a longitude and a latitude column, as the column of a validation step.
* [geo.area()](geo.area.md#pointblank.geo.area)
  - Get the area of each geometry of a column, as the column of a validation step.
* [geo.length()](geo.length.md#pointblank.geo.length)
  - Get the length of each geometry of a column, as the column of a validation step.
* [geo.n\_points()](geo.n_points.md#pointblank.geo.n_points)
  - Get the number of points of each geometry of a column, as the column of a validation step.
* [geo.x()](geo.x.md#pointblank.geo.x)
  - Get the x coordinate (the longitude) of each point of a column, as the column of a validation step.
* [geo.y()](geo.y.md#pointblank.geo.y)
  - Get the y coordinate (the latitude) of each point of a column, as the column of a validation step.
* [geo.inscribed\_radius()](geo.inscribed_radius.md#pointblank.geo.inscribed_radius)
  - Get the radius of the largest circle inside each polygon of a column, as the column of a validation step.
* [geo.clearance()](geo.clearance.md#pointblank.geo.clearance)
  - Get the minimum clearance of each geometry of a column, as the column of a validation step.

:::

## Aggregation Steps

These validation methods check aggregated column values (sums, averages, standard deviations) against fixed values or column references.

::: {.definition-list}

* [Validate.col\_sum\_gt()](Validate.col_sum_gt.md#pointblank.Validate.col_sum_gt)
  - Does the column sum satisfy a greater than comparison?
* [Validate.col\_sum\_lt()](Validate.col_sum_lt.md#pointblank.Validate.col_sum_lt)
  - Does the column sum satisfy a less than comparison?
* [Validate.col\_sum\_ge()](Validate.col_sum_ge.md#pointblank.Validate.col_sum_ge)
  - Does the column sum satisfy a greater than or equal to comparison?
* [Validate.col\_sum\_le()](Validate.col_sum_le.md#pointblank.Validate.col_sum_le)
  - Does the column sum satisfy a less than or equal to comparison?
* [Validate.col\_sum\_eq()](Validate.col_sum_eq.md#pointblank.Validate.col_sum_eq)
  - Does the column sum satisfy an equal to comparison?
* [Validate.col\_avg\_gt()](Validate.col_avg_gt.md#pointblank.Validate.col_avg_gt)
  - Does the column average satisfy a greater than comparison?
* [Validate.col\_avg\_lt()](Validate.col_avg_lt.md#pointblank.Validate.col_avg_lt)
  - Does the column average satisfy a less than comparison?
* [Validate.col\_avg\_ge()](Validate.col_avg_ge.md#pointblank.Validate.col_avg_ge)
  - Does the column average satisfy a greater than or equal to comparison?
* [Validate.col\_avg\_le()](Validate.col_avg_le.md#pointblank.Validate.col_avg_le)
  - Does the column average satisfy a less than or equal to comparison?
* [Validate.col\_avg\_eq()](Validate.col_avg_eq.md#pointblank.Validate.col_avg_eq)
  - Does the column average satisfy an equal to comparison?
* [Validate.col\_sd\_gt()](Validate.col_sd_gt.md#pointblank.Validate.col_sd_gt)
  - Does the column standard deviation satisfy a greater than comparison?
* [Validate.col\_sd\_lt()](Validate.col_sd_lt.md#pointblank.Validate.col_sd_lt)
  - Does the column standard deviation satisfy a less than comparison?
* [Validate.col\_sd\_ge()](Validate.col_sd_ge.md#pointblank.Validate.col_sd_ge)
  - Does the column standard deviation satisfy a greater than or equal to comparison?
* [Validate.col\_sd\_le()](Validate.col_sd_le.md#pointblank.Validate.col_sd_le)
  - Does the column standard deviation satisfy a less than or equal to comparison?
* [Validate.col\_sd\_eq()](Validate.col_sd_eq.md#pointblank.Validate.col_sd_eq)
  - Does the column standard deviation satisfy an equal to comparison?

:::

## Scorers

Scorers give each row a score with a model, for [Validate.col\_vals\_scored()](Validate.col_vals_scored.md#pointblank.Validate.col_vals_scored). Any function of a batch of rows is a scorer; [from\_function()](scorers.from_function.md#pointblank.scorers.from_function) gives one a name, a version, and a batch size, and the adapters use models from common packages (embeddings, rerankers, text classifiers, language identification, and perplexity). Scores are cached by the scorer's name and version, in memory or on disk.

::: {.definition-list}

* [scorers.Scorer](scorers.Scorer.md#pointblank.scorers.Scorer)
  - The protocol of the scorers used by [Validate.col\_vals\_scored()](Validate.col_vals_scored.md#pointblank.Validate.col_vals_scored).
* [scorers.from\_function()](scorers.from_function.md#pointblank.scorers.from_function)
  - Make a scorer from a function, with a name, a version, and a batch size.
* [scorers.embedding\_similarity()](scorers.embedding_similarity.md#pointblank.scorers.embedding_similarity)
  - Score text by its similarity to reference texts, with an embedding model.
* [scorers.reranker()](scorers.reranker.md#pointblank.scorers.reranker)
  - Score how relevant a document is to a query, with a reranking model.
* [scorers.classifier()](scorers.classifier.md#pointblank.scorers.classifier)
  - Score text with a text-classification model from Hugging Face.
* [scorers.langid()](scorers.langid.md#pointblank.scorers.langid)
  - Score text by how likely it is to be in the expected languages.
* [scorers.perplexity()](scorers.perplexity.md#pointblank.scorers.perplexity)
  - Score text by its perplexity under a language model.
* [scorers.text\_stat()](scorers.text_stat.md#pointblank.scorers.text_stat)
  - Score text by a simple statistic, like its number of words or its share of bullet lines.
* [scorers.token\_count()](scorers.token_count.md#pointblank.scorers.token_count)
  - Score text by its number of tokens.
* [scorers.clear\_cache()](scorers.clear_cache.md#pointblank.scorers.clear_cache)
  - Clear the scores that [Validate.col\_vals\_scored()](Validate.col_vals_scored.md#pointblank.Validate.col_vals_scored) keeps in memory.

:::

## RAG Checks

Checks of the data of a retrieval-augmented generation (RAG) system. Each function makes a [Steps](Steps.md#pointblank.Steps) collection of ordinary validation steps: [rag.corpus\_checks()](rag.corpus_checks.md#pointblank.rag.corpus_checks) checks the chunks of the corpus (text, unique ids, metadata, length, near duplicates, and freshness), and [rag.eval\_checks()](rag.eval_checks.md#pointblank.rag.eval_checks) checks the evaluation set (queries, near-duplicate queries, gold documents in the corpus, and the relevance of the gold passages).

::: {.definition-list}

* [rag.corpus\_checks()](rag.corpus_checks.md#pointblank.rag.corpus_checks)
  - Make validation steps that check the corpus of a RAG system.
* [rag.eval\_checks()](rag.eval_checks.md#pointblank.rag.eval_checks)
  - Make validation steps that check the evaluation set of a RAG system.

:::

## Column Selection

Use the [col()](col.md#pointblank.col) function along with column selection helpers to flexibly select columns for validation. Combine [col()](col.md#pointblank.col) with [starts\_with()](starts_with.md#pointblank.starts_with), [matches()](matches.md#pointblank.matches), etc. for selecting multiple target columns. A field of a struct column is given by its path (e.g., `"address.country"`), and the lengths and elements of a list column are checked with [list\_len()](list_len.md#pointblank.list_len) and [elements()](elements.md#pointblank.elements).

::: {.definition-list}

* [col()](col.md#pointblank.col)
  - Helper function for referencing a column in the input table.
* [starts\_with()](starts_with.md#pointblank.starts_with)
  - Select columns that start with specified text.
* [ends\_with()](ends_with.md#pointblank.ends_with)
  - Select columns that end with specified text.
* [contains()](contains.md#pointblank.contains)
  - Select columns that contain specified text.
* [matches()](matches.md#pointblank.matches)
  - Select columns that match a specified regular expression pattern.
* [everything()](everything.md#pointblank.everything)
  - Select all columns.
* [first\_n()](first_n.md#pointblank.first_n)
  - Select the first `n` columns in the column list.
* [last\_n()](last_n.md#pointblank.last_n)
  - Select the last `n` columns in the column list.
* [expr\_col()](expr_col.md#pointblank.expr_col)
  - Create a column expression for use in [Validate.conjointly()](Validate.conjointly.md#pointblank.Validate.conjointly) validation.
* [list\_len()](list_len.md#pointblank.list_len)
  - Check the number of elements in each row's list, as the column of a validation step.
* [elements()](elements.md#pointblank.elements)
  - Check each element of each row's list, as the column of a validation step.

:::

## Segment Groups

Combine multiple values into a single segment using `seg_*()` helper functions.

::: {.definition-list}

* [seg\_group()](seg_group.md#pointblank.seg_group)
  - Group together values for segmentation.

:::

## Interrogation and Reporting

The validation plan is executed when [interrogate()](Validate.interrogate.md#pointblank.Validate.interrogate) is called. After interrogation, view validation reports, extract metrics, or split data based on results.

::: {.definition-list}

* [Validate.interrogate()](Validate.interrogate.md#pointblank.Validate.interrogate)
  - Execute each validation step against the table and store the results.
* [Validate.set\_tbl()](Validate.set_tbl.md#pointblank.Validate.set_tbl)
  - Set or replace the table associated with the Validate object.
* [Validate.get\_tabular\_report()](Validate.get_tabular_report.md#pointblank.Validate.get_tabular_report)
  - Validation report as a GT table.
* [Validate.get\_step\_report()](Validate.get_step_report.md#pointblank.Validate.get_step_report)
  - Get a detailed report for a single validation step.
* [Validate.get\_json\_report()](Validate.get_json_report.md#pointblank.Validate.get_json_report)
  - Get a report of the validation results as a JSON-formatted string.
* [Validate.get\_dataframe\_report()](Validate.get_dataframe_report.md#pointblank.Validate.get_dataframe_report)
  - Get a report of the validation results as a DataFrame.
* [Validate.to\_code()](Validate.to_code.md#pointblank.Validate.to_code)
  - Render this validation plan as canonical Pointblank Python code.
* [Validate.to\_yaml()](Validate.to_yaml.md#pointblank.Validate.to_yaml)
  - Serialize this validation plan to a [yaml\_interrogate()](yaml_interrogate.md#pointblank.yaml_interrogate)-compatible YAML config.
* [Validate.to\_json\_schema()](Validate.to_json_schema.md#pointblank.Validate.to_json_schema)
  - Export this validation plan as a JSON Schema document.
* [Validate.to\_data\_card()](Validate.to_data_card.md#pointblank.Validate.to_data_card)
  - Write a data card for the table, with the evidence of the validation.
* [Validate.suggest\_improvements()](Validate.suggest_improvements.md#pointblank.Validate.suggest_improvements)
  - Propose AI-generated improvements to this validation plan.
* [Validate.from\_prompt()](Validate.from_prompt.md#pointblank.Validate.from_prompt)
  - Build a validation plan for this table from a natural-language prompt.
* [Validate.get\_sundered\_data()](Validate.get_sundered_data.md#pointblank.Validate.get_sundered_data)
  - Get the data that passed or failed the validation steps.
* [Validate.get\_row\_flags()](Validate.get_row_flags.md#pointblank.Validate.get_row_flags)
  - Get the target table with columns flagging the validation steps each row failed.
* [Validate.get\_data\_extracts()](Validate.get_data_extracts.md#pointblank.Validate.get_data_extracts)
  - Get the rows that failed for each validation step.
* [Validate.calibrate\_prompt()](Validate.calibrate_prompt.md#pointblank.Validate.calibrate_prompt)
  - Measure how well a [prompt()](Validate.prompt.md#pointblank.Validate.prompt) step agrees with labels given by a person.
* [Validate.all\_passed()](Validate.all_passed.md#pointblank.Validate.all_passed)
  - Determine if every validation step passed perfectly, with no failing test units.
* [Validate.assert\_passing()](Validate.assert_passing.md#pointblank.Validate.assert_passing)
  - Raise an `AssertionError` if all tests are not passing.
* [Validate.assert\_below\_threshold()](Validate.assert_below_threshold.md#pointblank.Validate.assert_below_threshold)
  - Raise an `AssertionError` if validation steps exceed a specified threshold level.
* [Validate.assert\_dimension\_scores()](Validate.assert_dimension_scores.md#pointblank.Validate.assert_dimension_scores)
  - Raise an `AssertionError` if any dimension's health score falls below a minimum.
* [Validate.above\_threshold()](Validate.above_threshold.md#pointblank.Validate.above_threshold)
  - Check if any validation steps exceed a specified threshold level.
* [Validate.get\_dimension\_scores()](Validate.get_dimension_scores.md#pointblank.Validate.get_dimension_scores)
  - Get per-dimension health scores from the validation results.
* [Validate.get\_health\_score()](Validate.get_health_score.md#pointblank.Validate.get_health_score)
  - Get the overall data quality health score from the validation results.
* [Validate.get\_scorecard()](Validate.get_scorecard.md#pointblank.Validate.get_scorecard)
  - Get a data quality scorecard as a GT table.
* [Validate.n()](Validate.n.md#pointblank.Validate.n)
  - Provides a dictionary of the number of test units for each validation step.
* [Validate.n\_passed()](Validate.n_passed.md#pointblank.Validate.n_passed)
  - Provides a dictionary of the number of test units that passed for each validation step.
* [Validate.n\_failed()](Validate.n_failed.md#pointblank.Validate.n_failed)
  - Provides a dictionary of the number of test units that failed for each validation step.
* [Validate.f\_passed()](Validate.f_passed.md#pointblank.Validate.f_passed)
  - Provides a dictionary of the fraction of test units that passed for each validation step.
* [Validate.f\_failed()](Validate.f_failed.md#pointblank.Validate.f_failed)
  - Provides a dictionary of the fraction of test units that failed for each validation step.
* [Validate.warning()](Validate.warning.md#pointblank.Validate.warning)
  - Get the 'warning' level status for each validation step.
* [Validate.error()](Validate.error.md#pointblank.Validate.error)
  - Get the 'error' level status for each validation step.
* [Validate.critical()](Validate.critical.md#pointblank.Validate.critical)
  - Get the 'critical' level status for each validation step.

:::

## Multiple Validations

Write the results of each run to a JSON file with [write\_results()](write_results.md#pointblank.write_results) (and read one back with [read\_results()](read_results.md#pointblank.read_results)), then collect interrogated validations (e.g., from parallel jobs, or from results files) in a [MultiValidate](MultiValidate.md#pointblank.MultiValidate) object, and get one report, one DataFrame of results, and one verdict for all of them. A new run can compare what its steps measure with earlier runs by using [baseline()](baseline.md#pointblank.baseline) as an expected value, or check that it's in the normal range of the earlier runs with [anomaly()](anomaly.md#pointblank.anomaly). With [trend()](trend.md#pointblank.trend) in a step's thresholds, a level is also reached when the fraction of failing test units rises above its usual value. The scores of the data quality dimensions can be followed over the runs with [MultiValidate.get\_scorecard()](MultiValidate.get_scorecard.md#pointblank.MultiValidate.get_scorecard).

::: {.definition-list}

* [write\_results()](write_results.md#pointblank.write_results)
  - Write the results of an interrogated validation to a JSON file.
* [read\_results()](read_results.md#pointblank.read_results)
  - Read the results of a validation from a file written by [write\_results()](write_results.md#pointblank.write_results).
* [baseline()](baseline.md#pointblank.baseline)
  - Use a value from earlier runs of the validation as the expected value of a step.
* [anomaly()](anomaly.md#pointblank.anomaly)
  - Check that a measure of the table is in the normal range of its values in earlier runs.
* [trend()](trend.md#pointblank.trend)
  - Reach a threshold level when a step's failure rate rises above its usual rate.
* [MultiValidate](MultiValidate.md#pointblank.MultiValidate)
  - Collect many interrogated validations and report on them together.
* [MultiValidate.from\_files()](MultiValidate.from_files.md#pointblank.MultiValidate.from_files)
  - Collect validations saved with [write\_results()](write_results.md#pointblank.write_results) or [write\_file()](write_file.md#pointblank.write_file).
* [MultiValidate.add()](MultiValidate.add.md#pointblank.MultiValidate.add)
  - Add more validations.
* [MultiValidate.filter()](MultiValidate.filter.md#pointblank.MultiValidate.filter)
  - Keep the runs that match.
* [MultiValidate.get\_tabular\_report()](MultiValidate.get_tabular_report.md#pointblank.MultiValidate.get_tabular_report)
  - Get a report on all runs: each run's report on one page, a table of steps by runs, or a table of runs.
* [MultiValidate.get\_dataframe()](MultiValidate.get_dataframe.md#pointblank.MultiValidate.get_dataframe)
  - Get the results of every step of every run as a DataFrame.
* [MultiValidate.all\_passed()](MultiValidate.all_passed.md#pointblank.MultiValidate.all_passed)
  - Determine if every step of every run passed.
* [MultiValidate.assert\_passing()](MultiValidate.assert_passing.md#pointblank.MultiValidate.assert_passing)
  - Raise an `AssertionError` if any step of any run failed.
* [MultiValidate.assert\_below\_threshold()](MultiValidate.assert_below_threshold.md#pointblank.MultiValidate.assert_below_threshold)
  - Raise an `AssertionError` if any run reached a threshold level.
* [MultiValidate.above\_threshold()](MultiValidate.above_threshold.md#pointblank.MultiValidate.above_threshold)
  - Determine if any run reached a threshold level.
* [MultiValidate.get\_health\_score()](MultiValidate.get_health_score.md#pointblank.MultiValidate.get_health_score)
  - Get the health score of all runs together, or of each run or table.
* [MultiValidate.get\_dimension\_scores()](MultiValidate.get_dimension_scores.md#pointblank.MultiValidate.get_dimension_scores)
  - Get the score of each data quality dimension over all runs, or for each run or table.
* [MultiValidate.get\_scorecard()](MultiValidate.get_scorecard.md#pointblank.MultiValidate.get_scorecard)
  - Get a scorecard of the data quality dimensions, with how each one changed over the runs.
* [MultiValidateReport](MultiValidateReport.md#pointblank.MultiValidateReport)
  - The validation reports of the runs of a [MultiValidate](MultiValidate.md#pointblank.MultiValidate) object, on one page.
* [MultiValidateReport.as\_raw\_html()](MultiValidateReport.as_raw_html.md#pointblank.MultiValidateReport.as_raw_html)
  - Get the HTML text of the reports.
* [MultiValidateReport.write\_html()](MultiValidateReport.write_html.md#pointblank.MultiValidateReport.write_html)
  - Write the reports to an HTML file.

:::

## Data Standards

Write a validation plan once and apply it to many tables with a [Standard](Standard.md#pointblank.Standard). Its steps use column selectors, so they check the matching columns of each table, and its table selectors ([tbl\_matches()](tbl_matches.md#pointblank.tbl_matches), [in\_schema()](in_schema.md#pointblank.in_schema), and the others) choose the tables of a database, a directory of files, or a dictionary of tables. [Standard.apply()](Standard.apply.md#pointblank.Standard.apply) validates each selected table separately and returns a [StandardResult](StandardResult.md#pointblank.StandardResult), which reports on all of the tables and tells which ones failed. Standards are kept as YAML files with [Standard.to\_yaml()](Standard.to_yaml.md#pointblank.Standard.to_yaml), and a directory of them is a [StandardsRegistry](StandardsRegistry.md#pointblank.StandardsRegistry), whose standards are applied all at once.

::: {.definition-list}

* [Standard](Standard.md#pointblank.Standard)
  - A validation plan that's written once and applied to many tables.
* [Standard.apply()](Standard.apply.md#pointblank.Standard.apply)
  - Validate every table of a source that the standard applies to.
* [Standard.find\_tables()](Standard.find_tables.md#pointblank.Standard.find_tables)
  - List the tables of a source that the standard applies to.
* [Standard.validate()](Standard.validate.md#pointblank.Standard.validate)
  - Check a single table against the standard.
* [Standard.to\_validate()](Standard.to_validate.md#pointblank.Standard.to_validate)
  - Compile the standard into a validation plan for a table, without running it.
* [Standard.to\_yaml()](Standard.to_yaml.md#pointblank.Standard.to_yaml)
  - Write the standard as YAML.
* [Standard.from\_yaml()](Standard.from_yaml.md#pointblank.Standard.from_yaml)
  - Read a standard from a YAML file.
* [Standard.to\_dict()](Standard.to_dict.md#pointblank.Standard.to_dict)
  - Convert the standard to a dictionary.
* [Standard.from\_dict()](Standard.from_dict.md#pointblank.Standard.from_dict)
  - Create a standard from a dictionary.
* [StandardResult](StandardResult.md#pointblank.StandardResult)
  - The results of applying a standard to the tables of a source.
* [StandardResult.passed](StandardResult.passed.md#pointblank.StandardResult.passed)
  - Whether every table passed.
* [StandardResult.failing\_tables()](StandardResult.failing_tables.md#pointblank.StandardResult.failing_tables)
  - Get the names of the tables that didn't pass.
* [StandardResult.not\_applicable\_tables()](StandardResult.not_applicable_tables.md#pointblank.StandardResult.not_applicable_tables)
  - Get the names of the tables that none of the standard's steps apply to.
* [StandardsRegistry](StandardsRegistry.md#pointblank.StandardsRegistry)
  - A directory of standards, kept as YAML files.
* [StandardsRegistry.list\_standards()](StandardsRegistry.list_standards.md#pointblank.StandardsRegistry.list_standards)
  - Get the names of the standards in the registry.
* [StandardsRegistry.find\_tables()](StandardsRegistry.find_tables.md#pointblank.StandardsRegistry.find_tables)
  - List the tables of a source that each standard of the registry applies to.
* [StandardsRegistry.apply\_all()](StandardsRegistry.apply_all.md#pointblank.StandardsRegistry.apply_all)
  - Apply every standard of the registry to the tables of a source.
* [tbl\_starts\_with()](tbl_starts_with.md#pointblank.tbl_starts_with)
  - Select tables whose names start with some text.
* [tbl\_ends\_with()](tbl_ends_with.md#pointblank.tbl_ends_with)
  - Select tables whose names end with some text.
* [tbl\_contains()](tbl_contains.md#pointblank.tbl_contains)
  - Select tables whose names contain some text.
* [tbl\_matches()](tbl_matches.md#pointblank.tbl_matches)
  - Select tables whose names match a regular expression.
* [tbl\_everything()](tbl_everything.md#pointblank.tbl_everything)
  - Select every table.
* [in\_schema()](in_schema.md#pointblank.in_schema)
  - Select the tables in a database schema.

:::

## Inspection and Assistance

Functions for getting to grips with a new data table. Use [DataScan](DataScan.md#pointblank.DataScan) for a quick overview, [preview()](preview.md#pointblank.preview) for first/last rows, [col\_summary\_tbl()](col_summary_tbl.md#pointblank.col_summary_tbl) for column summaries, and [missing\_vals\_tbl()](missing_vals_tbl.md#pointblank.missing_vals_tbl) for missing value analysis.

::: {.definition-list}

* [DataScan](DataScan.md#pointblank.DataScan)
  - Get a summary of a dataset.
* [DataScanDiff](DataScanDiff.md#pointblank.DataScanDiff)
  - The result of comparing two [DataScan](DataScan.md#pointblank.DataScan) profiles.
* [preview()](preview.md#pointblank.preview)
  - Display a table preview that shows some rows from the top, some from the bottom.
* [col\_summary\_tbl()](col_summary_tbl.md#pointblank.col_summary_tbl)
  - Generate a column-level summary table of a dataset.
* [missing\_vals\_tbl()](missing_vals_tbl.md#pointblank.missing_vals_tbl)
  - Display a table that shows the missing values in the input table.
* [load\_dataset()](load_dataset.md#pointblank.load_dataset)
  - Load a dataset hosted in the library as specified table type.
* [get\_data\_path()](get_data_path.md#pointblank.get_data_path)
  - Get the file path to a dataset included with the Pointblank package.
* [connect\_to\_table()](connect_to_table.md#pointblank.connect_to_table)
  - Connect to a database table using a connection string.
* [print\_database\_tables()](print_database_tables.md#pointblank.print_database_tables)
  - List all tables in a database from a connection string.

:::

## DataScan Methods

Methods for the DataScan class

::: {.definition-list}

* [DataScan.get\_tabular\_report()](DataScan.get_tabular_report.md#pointblank.DataScan.get_tabular_report)
  - Get a tabular report of the scan.
* [DataScan.summary\_data](DataScan.summary_data.md#pointblank.DataScan.summary_data)
  - The column statistics as a DataFrame.
* [DataScan.compare()](DataScan.compare.md#pointblank.DataScan.compare)
  - Compare this scan against a baseline and return the differences.
* [DataScan.save\_to\_json()](DataScan.save_to_json.md#pointblank.DataScan.save_to_json)
  - Save the profile to a JSON file.
* [DataScan.load\_from\_json()](DataScan.load_from_json.md#pointblank.DataScan.load_from_json)
  - Load a [DataScan](DataScan.md#pointblank.DataScan) from a JSON file produced by [save\_to\_json()](DataScan.save_to_json.md#pointblank.DataScan.save_to_json).
* [DataScan.to\_json()](DataScan.to_json.md#pointblank.DataScan.to_json)
  - Export the profile as a JSON string.
* [DataScan.from\_json()](DataScan.from_json.md#pointblank.DataScan.from_json)
  - Restore a [DataScan](DataScan.md#pointblank.DataScan) from a JSON string.
* [DataScan.to\_dict()](DataScan.to_dict.md#pointblank.DataScan.to_dict)
  - Export the profile as a structured dictionary.
* [DataScan.from\_dict()](DataScan.from_dict.md#pointblank.DataScan.from_dict)
  - Restore a [DataScan](DataScan.md#pointblank.DataScan) from a dictionary.

:::

## Table Comparison

Compare two tables row by row. [compare()](compare.md#pointblank.compare) aligns the rows of a source and a target table (by key, by position, or as multisets) and reports missing, extra, and changed rows, plus schema differences. The result is a [Comparison](Comparison.md#pointblank.Comparison) object with counts, row samples, and a tabular report. The same comparison is available as a validation step through [Validate.tbl\_match()](Validate.tbl_match.md#pointblank.Validate.tbl_match), and [Validate.tbl\_reconcile()](Validate.tbl_reconcile.md#pointblank.Validate.tbl_reconcile) compares aggregates (e.g., totals per group) instead of rows.

::: {.definition-list}

* [compare()](compare.md#pointblank.compare)
  - Compare two tables row by row and report how they differ.
* [Comparison](Comparison.md#pointblank.Comparison)
  - The result of comparing a source table with a target table.
* [SchemaDiff](SchemaDiff.md#pointblank.SchemaDiff)
  - Differences between the schemas of the source and target tables.

:::

## Comparison Methods

Methods for the Comparison class

::: {.definition-list}

* [Comparison.identical](Comparison.identical.md#pointblank.Comparison.identical)
  - Whether the tables match under the comparison settings.
* [Comparison.schema\_ok](Comparison.schema_ok.md#pointblank.Comparison.schema_ok)
  - Whether the schema check passed.
* [Comparison.status\_counts](Comparison.status_counts.md#pointblank.Comparison.status_counts)
  - The number of test units with each row status.
* [Comparison.n](Comparison.n.md#pointblank.Comparison.n)
  - The number of test units (aligned rows).
* [Comparison.n\_passed](Comparison.n_passed.md#pointblank.Comparison.n_passed)
  - The number of test units that passed.
* [Comparison.n\_failed](Comparison.n_failed.md#pointblank.Comparison.n_failed)
  - The number of test units that failed.
* [Comparison.rows()](Comparison.rows.md#pointblank.Comparison.rows)
  - Get a sample of rows with a given status.
* [Comparison.column\_summary()](Comparison.column_summary.md#pointblank.Comparison.column_summary)
  - Get a per-column summary of value mismatches.
* [Comparison.numeric\_summary()](Comparison.numeric_summary.md#pointblank.Comparison.numeric_summary)
  - Measure how much the numeric values changed between aligned rows.
* [Comparison.get\_tabular\_report()](Comparison.get_tabular_report.md#pointblank.Comparison.get_tabular_report)
  - Get a tabular report of the comparison.
* [Comparison.to\_dict()](Comparison.to_dict.md#pointblank.Comparison.to_dict)
  - Get the comparison results as a JSON-serializable dict.
* [Comparison.to\_json()](Comparison.to_json.md#pointblank.Comparison.to_json)
  - Get the comparison results as a JSON string.

:::

## Split Checks

Check the splits of a dataset (training, validation, and test) before training a model: [check\_splits()](check_splits.md#pointblank.check_splits) finds the rows of a later split that are also in an earlier one (exactly or nearly the same), labels that a split is missing or that only it has, and columns whose distribution changes between splits. The result is a [SplitCheck](SplitCheck.md#pointblank.SplitCheck) object with the issues found, the overlapping rows, and a tabular report.

::: {.definition-list}

* [check\_splits()](check_splits.md#pointblank.check_splits)
  - Check the splits of a dataset for leaks, label coverage, and drift.
* [SplitCheck](SplitCheck.md#pointblank.SplitCheck)
  - The results of [`check_splits()`](check_splits.md#pointblank.check_splits).
* [SplitCheck.get\_overlap()](SplitCheck.get_overlap.md#pointblank.SplitCheck.get_overlap)
  - Get the rows of a split that are also in an earlier split.
* [SplitCheck.get\_tabular\_report()](SplitCheck.get_tabular_report.md#pointblank.SplitCheck.get_tabular_report)
  - Get a tabular report of the checks of the splits.
* [SplitCheck.to\_dict()](SplitCheck.to_dict.md#pointblank.SplitCheck.to_dict)
  - Get the results as a dictionary (that can be written as JSON).

:::

## Synthetic Data Checks

Check synthetic data against the real data it was made from (its seed): [check\_synthetic()](check_synthetic.md#pointblank.check_synthetic) compares the distribution and the share of missing values of each column, measures the diversity of the rows and of the text, and finds synthetic rows that copy a seed row (exactly or nearly). The result is a [SyntheticCheck](SyntheticCheck.md#pointblank.SyntheticCheck) object with the issues found, the copied rows, and a tabular report.

::: {.definition-list}

* [check\_synthetic()](check_synthetic.md#pointblank.check_synthetic)
  - Check synthetic data against its seed for fidelity, diversity, and copies.
* [SyntheticCheck](SyntheticCheck.md#pointblank.SyntheticCheck)
  - The results of [`check_synthetic()`](check_synthetic.md#pointblank.check_synthetic).
* [SyntheticCheck.get\_copies()](SyntheticCheck.get_copies.md#pointblank.SyntheticCheck.get_copies)
  - Get the synthetic rows that copy a seed row.
* [SyntheticCheck.get\_tabular\_report()](SyntheticCheck.get_tabular_report.md#pointblank.SyntheticCheck.get_tabular_report)
  - Get a tabular report of the checks of the synthetic data.
* [SyntheticCheck.to\_dict()](SyntheticCheck.to_dict.md#pointblank.SyntheticCheck.to_dict)
  - Get the results as a dictionary (that can be written as JSON).

:::

## Table Pre-checks

Helper functions for use with the `active=` parameter of validation methods. These inspect the target table before a step runs and conditionally skip the step when preconditions are not met.

::: {.definition-list}

* [has\_columns()](has_columns.md#pointblank.has_columns)
  - Check whether one or more columns exist in a table.
* [has\_rows()](has_rows.md#pointblank.has_rows)
  - Check whether a table has a certain number of rows.

:::

## Preprocessing

Helper functions for use with the `pre=` parameter of validation methods.

::: {.definition-list}

* [row\_preserving()](row_preserving.md#pointblank.row_preserving)
  - Mark a `pre=` function as one that keeps the rows of the table.
* [where()](where.md#pointblank.where)
  - Keep the rows of the table where a SQL condition is true, as a `pre=` function.

:::

## Data Ablation

Measure how the rows that fail validation steps affect a downstream model. An [Ablation](Ablation.md#pointblank.Ablation) trains and evaluates a model (with a function you provide) on the full table and on versions of it with the failing rows of some steps removed, repeats this over several seeds, and compares each version to the full table and to a version with the same number of rows removed at random.

::: {.definition-list}

* [Ablation](Ablation.md#pointblank.Ablation)
  - Measure how the rows that fail validation steps affect a model trained on the data.
* [AblationVariant](AblationVariant.md#pointblank.AblationVariant)
  - A version of the training table evaluated in an ablation.
* [ablation.Stratified](ablation.Stratified.md#pointblank.ablation.Stratified)
  - A control that removes random rows in proportion to groups of the table.
* [ablation.sklearn\_evaluator()](ablation.sklearn_evaluator.md#pointblank.ablation.sklearn_evaluator)
  - Make an `evaluate=` function that trains a scikit-learn model and scores it on held-out data.

:::

## Ablation Methods

Methods for the Ablation class

::: {.definition-list}

* [Ablation.drop\_steps()](Ablation.drop_steps.md#pointblank.Ablation.drop_steps)
  - Add a variant that removes the rows failing any of the given steps.
* [Ablation.drop\_each()](Ablation.drop_each.md#pointblank.Ablation.drop_each)
  - Add a variant for each step, removing only the rows that failed that step.
* [Ablation.drop\_all()](Ablation.drop_all.md#pointblank.Ablation.drop_all)
  - Add a variant that removes the rows failing any step.
* [Ablation.drop\_all\_but\_each()](Ablation.drop_all_but_each.md#pointblank.Ablation.drop_all_but_each)
  - Add a variant for each step, removing the rows that failed every other step.
* [Ablation.drop\_groups()](Ablation.drop_groups.md#pointblank.Ablation.drop_groups)
  - Add a variant for each group of rows, removing the rows of that group.
* [Ablation.sweep\_score()](Ablation.sweep_score.md#pointblank.Ablation.sweep_score)
  - Add a variant for each cutoff of a score, removing the rows on the wrong side of it.
* [Ablation.sweep\_step()](Ablation.sweep_step.md#pointblank.Ablation.sweep_step)
  - Add a variant for each value of a step's parameter, removing the rows that fail it.
* [Ablation.inject()](Ablation.inject.md#pointblank.Ablation.inject)
  - Add a variant for each rate of a defect, put into clean rows of the table.
* [Ablation.shapley()](Ablation.shapley.md#pointblank.Ablation.shapley)
  - Split the effect of removing the steps\' rows fairly among the steps (Shapley values).
* [Ablation.plan()](Ablation.plan.md#pointblank.Ablation.plan)
  - Show the versions of the table that the ablation will evaluate.
* [Ablation.run()](Ablation.run.md#pointblank.Ablation.run)
  - Evaluate the full table, each variant, and each control.
* [Ablation.check\_determinism()](Ablation.check_determinism.md#pointblank.Ablation.check_determinism)
  - Check that `evaluate=` gives the same result twice for the same table and seed.
* [Ablation.export()](Ablation.export.md#pointblank.Ablation.export)
  - Write out the versions of the table to evaluate, for training them elsewhere.
* [Ablation.load\_results()](Ablation.load_results.md#pointblank.Ablation.load_results)
  - Read the results of evaluations made elsewhere, and compute the effects.
* [Ablation.get\_effects()](Ablation.get_effects.md#pointblank.Ablation.get_effects)
  - Get the results of the ablation as a table.
* [Ablation.get\_shapley()](Ablation.get_shapley.md#pointblank.Ablation.get_shapley)
  - Get the Shapley values of the steps as a table.
* [Ablation.suggest\_thresholds()](Ablation.suggest_thresholds.md#pointblank.Ablation.suggest_thresholds)
  - Suggest thresholds for the steps, from what their failing test units cost the model.
* [Ablation.get\_tabular\_report()](Ablation.get_tabular_report.md#pointblank.Ablation.get_tabular_report)
  - Get a tabular report of the ablation's results.
* [Ablation.annotate()](Ablation.annotate.md#pointblank.Ablation.annotate)
  - Add the results of the ablation to the steps of the validation, as notes.
* [Ablation.to\_dict()](Ablation.to_dict.md#pointblank.Ablation.to_dict)
  - Get the settings and results of the ablation as a JSON-serializable dict.
* [Ablation.to\_json()](Ablation.to_json.md#pointblank.Ablation.to_json)
  - Get the settings and results of the ablation as a JSON string.

:::

## YAML

Functions for using YAML to orchestrate validation workflows.

::: {.definition-list}

* [yaml\_interrogate()](yaml_interrogate.md#pointblank.yaml_interrogate)
  - Execute a YAML-based validation workflow.
* [validate\_yaml()](validate_yaml.md#pointblank.validate_yaml)
  - Validate YAML configuration against the expected structure.
* [yaml\_to\_python()](yaml_to_python.md#pointblank.yaml_to_python)
  - Convert YAML validation configuration to equivalent Python code.
* [yaml\_ablation()](yaml_ablation.md#pointblank.yaml_ablation)
  - Set up an ablation from a YAML configuration.
* [hydra\_compose()](hydra_compose.md#pointblank.hydra_compose)
  - Compose a validation configuration with Hydra.
* [hydra\_interrogate()](hydra_interrogate.md#pointblank.hydra_interrogate)
  - Compose a validation configuration with Hydra and run it.
* [hydra\_validate()](hydra_validate.md#pointblank.hydra_validate)
  - Compose a validation configuration with Hydra and build it, without running it.
* [hydra\_ablation()](hydra_ablation.md#pointblank.hydra_ablation)
  - Compose a configuration with Hydra and set up the ablation in it.
* [hydra\_steps()](hydra_steps.md#pointblank.hydra_steps)
  - Get a check collection as a [Steps](Steps.md#pointblank.Steps) object.

:::

## Utility Functions

Functions for accessing metadata about the target data and managing configuration.

::: {.definition-list}

* [get\_column\_count()](get_column_count.md#pointblank.get_column_count)
  - Get the number of columns in a table.
* [get\_row\_count()](get_row_count.md#pointblank.get_row_count)
  - Get the number of rows in a table.
* [get\_action\_metadata()](get_action_metadata.md#pointblank.get_action_metadata)
  - Access step-level metadata when authoring custom actions.
* [get\_validation\_summary()](get_validation_summary.md#pointblank.get_validation_summary)
  - Access validation summary information when authoring final actions.
* [write\_file()](write_file.md#pointblank.write_file)
  - Write a Validate object to disk as a serialized file.
* [read\_file()](read_file.md#pointblank.read_file)
  - Read a Validate object from disk that was previously saved with [write\_file()](write_file.md#pointblank.write_file).
* [ref()](ref.md#pointblank.ref)
  - Reference a column from the reference data for aggregate comparisons.
* [config()](config.md#pointblank.config)
  - Configuration settings for the Pointblank library.

:::

## Test Data Generation

Generate synthetic test data based on schema definitions. Use [generate\_dataset()](generate_dataset.md#pointblank.generate_dataset) to create data from a Schema object, or [schema\_from\_tbl()](schema_from_tbl.md#pointblank.schema_from_tbl) to infer a generation-ready schema from an existing table (Polars, Pandas, or Ibis/DuckDB).

::: {.definition-list}

* [generate\_dataset()](generate_dataset.md#pointblank.generate_dataset)
  - Generate synthetic test data from a schema.
* [schema\_from\_tbl()](schema_from_tbl.md#pointblank.schema_from_tbl)
  - Create a Schema from an existing table with inferred Field constraints.
* [int\_field()](int_field.md#pointblank.int_field)
  - Create an integer column specification for use in a schema.
* [float\_field()](float_field.md#pointblank.float_field)
  - Create a floating-point column specification for use in a schema.
* [string\_field()](string_field.md#pointblank.string_field)
  - Create a string column specification for use in a schema.
* [bool\_field()](bool_field.md#pointblank.bool_field)
  - Create a boolean column specification for use in a schema.
* [date\_field()](date_field.md#pointblank.date_field)
  - Create a date column specification for use in a schema.
* [datetime\_field()](datetime_field.md#pointblank.datetime_field)
  - Create a datetime column specification for use in a schema.
* [time\_field()](time_field.md#pointblank.time_field)
  - Create a time column specification for use in a schema.
* [duration\_field()](duration_field.md#pointblank.duration_field)
  - Create a duration column specification for use in a schema.
* [geo\_field()](geo_field.md#pointblank.geo_field)
  - Create a geometry column specification for use in a schema.
* [profile\_fields()](profile_fields.md#pointblank.profile_fields)
  - Create a dict of string field specifications representing a person profile.

:::

## Prebuilt Actions

Prebuilt action functions for common notification patterns.

::: {.definition-list}

* [send\_slack\_notification()](send_slack_notification.md#pointblank.send_slack_notification)
  - Create an action that sends a Slack notification about a validation.
* [emit\_otel()](emit_otel.md#pointblank.emit_otel)
  - Create a final action that sends a validation's results to OpenTelemetry.

:::

## Metadata Import/Export

Import variable-level metadata from external data standards files (CDISC Define-XML, Controlled Terminology, SPSS `.sav`, SAS XPORT, Stata `.dta`, and more) and export metadata to various formats. Use [import\_metadata()](import_metadata.md#pointblank.import_metadata) as the entry point and [export\_metadata()](export_metadata.md#pointblank.export_metadata) for the reverse.

::: {.definition-list}

* [import\_metadata()](import_metadata.md#pointblank.import_metadata)
  - Import metadata from a statistical-package file or a metadata standard.
* [export\_metadata()](export_metadata.md#pointblank.export_metadata)
  - Export metadata as a Frictionless Table Schema.
* [load\_metadata\_example()](load_metadata_example.md#pointblank.load_metadata_example)
  - Get the path to a bundled metadata example file.
* [MetadataImport](MetadataImport.md#pointblank.MetadataImport)
  - The metadata for a single dataset.
* [MetadataPackage](MetadataPackage.md#pointblank.MetadataPackage)
  - The metadata for several datasets, read from one source.
* [VariableMetadata](VariableMetadata.md#pointblank.VariableMetadata)
  - The metadata for a single variable (column).
* [Codelist](Codelist.md#pointblank.Codelist)
  - A set of permitted values, each with a label.
* [CodelistEntry](CodelistEntry.md#pointblank.CodelistEntry)
  - A single permitted value in a codelist.
* [MissingValueCode](MissingValueCode.md#pointblank.MissingValueCode)
  - A declared missing-value code, as read from a metadata file.

:::

## SDTM Validation

Validate clinical datasets against CDISC SDTM domain templates. Use [validate\_sdtm()](validate_sdtm.md#pointblank.validate_sdtm) to generate a full [Validate](Validate.md#pointblank.Validate) workflow, or [validate\_sdtm\_structure()](validate_sdtm_structure.md#pointblank.validate_sdtm_structure) for a quick structural conformance check. Retrieve domain templates with [get\_sdtm\_domain()](get_sdtm_domain.md#pointblank.get_sdtm_domain) and [list\_sdtm\_domains()](list_sdtm_domains.md#pointblank.list_sdtm_domains).

::: {.definition-list}

* [validate\_sdtm()](validate_sdtm.md#pointblank.validate_sdtm)
  - Build a validation plan for a dataset from an SDTM domain template.
* [validate\_sdtm\_structure()](validate_sdtm_structure.md#pointblank.validate_sdtm_structure)
  - Check a dataset's variables against an SDTM domain template.
* [sdtm\_to\_metadata()](sdtm_to_metadata.md#pointblank.sdtm_to_metadata)
  - Convert an SDTM domain template to a [MetadataImport](MetadataImport.md#pointblank.MetadataImport) object.
* [get\_sdtm\_domain()](get_sdtm_domain.md#pointblank.get_sdtm_domain)
  - Get the template for an SDTM domain.
* [list\_sdtm\_domains()](list_sdtm_domains.md#pointblank.list_sdtm_domains)
  - List the SDTM domains that have a template.
* [SDTMDomainTemplate](SDTMDomainTemplate.md#pointblank.SDTMDomainTemplate)
  - The structural template for an SDTM domain.
* [SDTMVariableSpec](SDTMVariableSpec.md#pointblank.SDTMVariableSpec)
  - The specification of one variable in an SDTM domain template.

:::

## ADaM Validation

Validate analysis datasets against CDISC ADaM templates. Use [validate\_adam()](validate_adam.md#pointblank.validate_adam) to generate a full [Validate](Validate.md#pointblank.Validate) workflow, or [validate\_adam\_structure()](validate_adam_structure.md#pointblank.validate_adam_structure) for a quick structural conformance check. Retrieve dataset templates with [get\_adam\_dataset()](get_adam_dataset.md#pointblank.get_adam_dataset) and [list\_adam\_datasets()](list_adam_datasets.md#pointblank.list_adam_datasets).

::: {.definition-list}

* [validate\_adam()](validate_adam.md#pointblank.validate_adam)
  - Build a validation plan for a dataset from an ADaM dataset template.
* [validate\_adam\_structure()](validate_adam_structure.md#pointblank.validate_adam_structure)
  - Check a dataset's variables against an ADaM dataset template.
* [adam\_to\_metadata()](adam_to_metadata.md#pointblank.adam_to_metadata)
  - Convert an ADaM dataset template to a [MetadataImport](MetadataImport.md#pointblank.MetadataImport) object.
* [get\_adam\_dataset()](get_adam_dataset.md#pointblank.get_adam_dataset)
  - Get the template for a type of ADaM dataset.
* [list\_adam\_datasets()](list_adam_datasets.md#pointblank.list_adam_datasets)
  - List the ADaM dataset templates.
* [ADaMDatasetTemplate](ADaMDatasetTemplate.md#pointblank.ADaMDatasetTemplate)
  - The structural template for an ADaM dataset.
* [ADaMVariableSpec](ADaMVariableSpec.md#pointblank.ADaMVariableSpec)
  - The specification of one variable in an ADaM dataset template.

:::

## CDISC Submission Conformance

Validate SDTM datasets for CDISC conformance. [validate\_sdtmig()](validate_sdtmig.md#pointblank.validate_sdtmig) is the primary entry point: pass a dictionary of domain DataFrames and receive a [ConformanceReport](ConformanceReport.md#pointblank.ConformanceReport) with 362 SDTMIG 3.4 rules evaluated in-process. To work with a whole submission (including cross-dataset referential integrity and SUPP-- linkage, with `validate_conformance(engine="validate")`), use [SubmissionPackage](SubmissionPackage.md#pointblank.SubmissionPackage). For the authoritative CDISC-certified rule set, use [validate\_cdisc\_submission()](validate_cdisc_submission.md#pointblank.validate_cdisc_submission) (requires the CORE CLI) or `SubmissionPackage.validate_conformance(engine="core")`. All paths return a [ConformanceReport](ConformanceReport.md#pointblank.ConformanceReport).

::: {.definition-list}

* [validate\_sdtmig()](validate_sdtmig.md#pointblank.validate_sdtmig)
  - Check SDTM datasets with Pointblank's bundled SDTMIG conformance rules.
* [validate\_cdisc\_submission()](validate_cdisc_submission.md#pointblank.validate_cdisc_submission)
  - Check a CDISC submission with the CDISC CORE engine.
* [SubmissionPackage](SubmissionPackage.md#pointblank.SubmissionPackage)
  - A study's datasets, gathered for CDISC conformance validation.
* [ConformanceReport](ConformanceReport.md#pointblank.ConformanceReport)
  - The results of a CDISC conformance check.

:::

## Integrations

Classes for integrating Pointblank with external observability, monitoring, and workflow systems. Use [OTelExporter](integrations.otel.OTelExporter.md#pointblank.integrations.otel.OTelExporter) to export validation results as OpenTelemetry metrics, traces, and logs, and [ValidationModel](integrations.ccflow.ValidationModel.md#pointblank.integrations.ccflow.ValidationModel) to run a composed validation as a ccflow model.

::: {.definition-list}

* [integrations.otel.OTelExporter](integrations.otel.OTelExporter.md#pointblank.integrations.otel.OTelExporter)
  - Export Pointblank validation results as OpenTelemetry signals.
* [integrations.ccflow.ValidationModel](integrations.ccflow.ValidationModel.md#pointblank.integrations.ccflow.ValidationModel)
  - Run a composed validation as a ccflow model.
* [integrations.ccflow.ValidationResult](integrations.ccflow.ValidationResult.md#pointblank.integrations.ccflow.ValidationResult)
  - The result of a [`ValidationModel`](integrations.ccflow.ValidationModel.md#pointblank.integrations.ccflow.ValidationModel).

:::
