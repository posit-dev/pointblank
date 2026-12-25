import inspect
import re
from pathlib import Path


def get_api_details(module, exported_list) -> str:
    """
    Retrieve the signatures and docstrings of the functions/classes in the exported list.

    Parameters
    ----------
    module : module
        The module from which to retrieve the functions/classes.
    exported_list : list
        A list of function/class names as strings.

    Returns
    -------
    str
        A string containing the combined class name, signature, and docstring.
    """
    api_text = ""

    for fn in exported_list:
        # Split the attribute path to handle nested attributes
        parts = fn.split(".")
        obj = module
        for part in parts:
            obj = getattr(obj, part)

        # Get the name of the object (with its submodule, e.g., `rag.corpus_checks`)
        obj_name = obj.__name__
        if len(parts) > 1 and inspect.ismodule(getattr(module, parts[0])):
            obj_name = f"{parts[0]}.{obj_name}"

        # Get the function signature
        sig = inspect.signature(obj)

        # Get the docstring
        doc = obj.__doc__

        # Fallback for dynamically generated aggregation methods that might not have
        # their docstrings properly attached yet
        if not doc and obj_name.startswith("col_") and "_" in obj_name:
            # Check if this looks like a dynamically generated aggregation method
            # (e.g., col_sum_gt, col_avg_eq, col_sd_le)
            parts_name = obj_name.split("_")
            if (
                len(parts_name) == 3
                and parts_name[1] in ["sum", "avg", "sd"]
                and parts_name[2] in ["gt", "ge", "lt", "le", "eq"]
            ):
                try:
                    from pointblank.validate import _generate_agg_docstring

                    doc = _generate_agg_docstring(obj_name)
                except Exception:  # pragma: no cover
                    pass

        # Combine the class name, signature, and docstring
        api_text += f"{obj_name}{sig}\n{doc}\n\n"

    return api_text


def _get_api_text() -> str:
    """
    Get the API documentation for the Pointblank library.

    Returns
    -------
    str
        The API documentation for the Pointblank library.
    """

    import pointblank

    sep_line = "-" * 70

    api_text = (
        f"{sep_line}\nThis is the API documentation for the Pointblank library.\n{sep_line}\n\n"
    )

    #
    # Lists of exported functions and methods in different families
    #

    validate_exported = [
        "Validate",
        "Thresholds",
        "Actions",
        "FinalActions",
        "Schema",
        "DraftValidation",
    ]

    val_steps_exported = [
        "Validate.col_vals_gt",
        "Validate.col_vals_lt",
        "Validate.col_vals_ge",
        "Validate.col_vals_le",
        "Validate.col_vals_eq",
        "Validate.col_vals_ne",
        "Validate.col_vals_between",
        "Validate.col_vals_outside",
        "Validate.col_vals_in_set",
        "Validate.col_vals_not_in_set",
        "Validate.col_vals_increasing",
        "Validate.col_vals_decreasing",
        "Validate.col_vals_not_outlier",
        "Validate.col_vals_within_runs",
        "Validate.col_vals_null",
        "Validate.col_vals_not_null",
        "Validate.col_vals_blank",
        "Validate.col_vals_not_blank",
        "Validate.col_vals_regex",
        "Validate.col_vals_within_spec",
        "Validate.col_vals_expr",
        "Validate.col_vals_sql",
        "Validate.col_sum_gt",
        "Validate.col_sum_lt",
        "Validate.col_sum_ge",
        "Validate.col_sum_le",
        "Validate.col_sum_eq",
        "Validate.col_avg_gt",
        "Validate.col_avg_lt",
        "Validate.col_avg_ge",
        "Validate.col_avg_le",
        "Validate.col_avg_eq",
        "Validate.col_sd_gt",
        "Validate.col_sd_lt",
        "Validate.col_sd_ge",
        "Validate.col_sd_le",
        "Validate.col_sd_eq",
        "Validate.rows_distinct",
        "Validate.rows_complete",
        "Validate.col_exists",
        "Validate.col_pct_null",
        "Validate.data_freshness",
        "Validate.col_schema_match",
        "Validate.row_count_match",
        "Validate.col_count_match",
        "Validate.tbl_match",
        "Validate.tbl_reconcile",
        "Validate.conjointly",
        "Validate.specially",
        "Validate.prompt",
        "Validate.col_vals_scored",
        "Validate.rows_near_distinct",
        "Validate.rows_not_contaminated",
        "Validate.col_vals_chat_format",
        "Validate.col_vals_geo_valid",
        "Validate.col_vals_geo_in_region",
        "Validate.col_vals_geo_type",
        "Validate.col_geo_crs_match",
        "Validate.col_vals_geo_precision",
        "Validate.col_vals_geo_not_stacked",
        "Validate.col_vals_geo_speed",
        "Validate.col_vals_geo_not_overlapping",
        "Validate.col_vals_geo_coverage",
        "Validate.col_vals_geo_not_dangling",
        "Validate.col_vals_geo_noded",
        "Validate.col_vals_geo_not_isolated",
        "Validate.col_vals_text_quality",
        "Validate.col_vals_in_language",
        "Validate.col_vals_token_len",
        "Validate.col_vals_no_pii",
    ]

    column_selection_exported = [
        "col",
        "starts_with",
        "ends_with",
        "contains",
        "matches",
        "everything",
        "first_n",
        "last_n",
        "expr_col",
        "list_len",
        "elements",
        "geo.point",
        "geo.area",
        "geo.length",
        "geo.n_points",
        "geo.x",
        "geo.y",
        "geo.inscribed_radius",
        "geo.clearance",
    ]

    segments_exported = [
        "seg_group",
    ]

    interrogation_exported = [
        "Validate.interrogate",
        "Validate.set_tbl",
        "Validate.get_tabular_report",
        "Validate.get_step_report",
        "Validate.get_json_report",
        "Validate.get_sundered_data",
        "Validate.get_data_extracts",
        "Validate.get_scorecard",
        "Validate.calibrate_prompt",
        "Validate.to_data_card",
        "Validate.all_passed",
        "Validate.assert_passing",
        "Validate.assert_below_threshold",
        "Validate.above_threshold",
        "Validate.n",
        "Validate.n_passed",
        "Validate.n_failed",
        "Validate.f_passed",
        "Validate.f_failed",
        "Validate.warning",
        "Validate.error",
        "Validate.critical",
    ]

    multi_validation_exported = [
        "write_results",
        "read_results",
        "baseline",
        "anomaly",
        "trend",
        "MultiValidate",
        "MultiValidate.from_files",
        "MultiValidate.add",
        "MultiValidate.filter",
        "MultiValidate.get_tabular_report",
        "MultiValidate.get_dataframe",
        "MultiValidate.all_passed",
        "MultiValidate.assert_passing",
        "MultiValidate.assert_below_threshold",
        "MultiValidate.above_threshold",
        "MultiValidate.get_health_score",
        "MultiValidate.get_dimension_scores",
        "MultiValidate.get_scorecard",
    ]

    standards_exported = [
        "Standard",
        "Standard.apply",
        "Standard.find_tables",
        "Standard.validate",
        "Standard.to_validate",
        "Standard.to_yaml",
        "Standard.from_yaml",
        "Standard.to_dict",
        "Standard.from_dict",
        "StandardResult",
        "StandardResult.failing_tables",
        "StandardResult.not_applicable_tables",
        "StandardsRegistry",
        "StandardsRegistry.list_standards",
        "StandardsRegistry.find_tables",
        "StandardsRegistry.apply_all",
        "tbl_starts_with",
        "tbl_ends_with",
        "tbl_contains",
        "tbl_matches",
        "tbl_everything",
        "in_schema",
    ]

    inspect_exported = [
        "DataScan",
        "preview",
        "col_summary_tbl",
        "missing_vals_tbl",
        "assistant",
        "load_dataset",
        "get_data_path",
        "connect_to_table",
        "print_database_tables",
    ]

    comparison_exported = [
        "compare",
        "Comparison",
        "SchemaDiff",
    ]

    data_for_models_exported = [
        "rag.corpus_checks",
        "rag.eval_checks",
        "scorers.from_function",
        "scorers.embedding_similarity",
        "scorers.reranker",
        "scorers.classifier",
        "scorers.langid",
        "scorers.perplexity",
        "scorers.text_stat",
        "scorers.token_count",
        "check_splits",
        "SplitCheck",
        "check_synthetic",
        "SyntheticCheck",
        "Ablation",
    ]

    yaml_exported = [
        "yaml_interrogate",
        "validate_yaml",
        "yaml_to_python",
        "yaml_ablation",
    ]

    utility_exported = [
        "get_column_count",
        "get_row_count",
        "get_action_metadata",
        "get_validation_summary",
        "write_file",
        "read_file",
        "config",
    ]

    test_data_generation_exported = [
        "generate_dataset",
        "int_field",
        "float_field",
        "string_field",
        "bool_field",
        "date_field",
        "datetime_field",
        "time_field",
        "duration_field",
        "geo_field",
        "profile_fields",
    ]

    prebuilt_actions_exported = [
        "send_slack_notification",
    ]

    validate_desc = """When peforming data validation, you'll need the `Validate` class to get the
process started. It's given the target table and you can optionally provide some metadata and/or
failure thresholds (using the `Thresholds` class or through shorthands for this task). The
`Validate` class has numerous methods for defining validation steps and for obtaining
post-interrogation metrics and data."""

    val_steps_desc = """Validation steps can be thought of as sequential validations on the target
data. We call `Validate`'s validation methods to build up a validation plan: a collection of steps
that, in the aggregate, provides good validation coverage."""

    column_selection_desc = """A flexible way to select columns for validation is to use the `col()`
function along with column selection helper functions. A combination of `col()` + `starts_with()`,
`matches()`, etc., allows for the selection of multiple target columns (mapping a validation across
many steps). Furthermore, the `col()` function can be used to declare a comparison column (e.g.,
for the `value=` argument in many `col_vals_*()` methods) when you can't use a fixed value
for comparison."""

    segments_desc = (
        """Combine multiple values into a single segment using `seg_*()` helper functions."""
    )

    interrogation_desc = """The validation plan is put into action when `interrogate()` is called.
The workflow for performing a comprehensive validation is then: (1) `Validate()`, (2) adding
validation steps, (3) `interrogate()`. After interrogation of the data, we can view a validation
report table (by printing the object or using `get_tabular_report()`), extract key metrics, or we
can split the data based on the validation results (with `get_sundered_data()`)."""

    multi_validation_desc = """The *Multiple Validations* group collects interrogated validations
(e.g., one for each of several parallel jobs, or one for each run of a job over time) in a
`MultiValidate` object. The results of each run can be written to a JSON file with `write_results()`
(and read back as a validation with all the reports with `read_results()`). The validations can be
given directly, as `PipelineResult` objects, or read from results files (or files written by
`write_file()`) with `MultiValidate.from_files()`, and narrowed to some of the runs with
`filter()`. The object reports on all of the runs with `get_tabular_report()`: each run's report in a collapsible section (`mode="long"`), a table of
steps by runs with trends (`mode="wide"`), or a table of runs with those needing attention first
(`mode="summary"`, with `by="tbl_name"` for the latest run of each table). It also gives the
results as a DataFrame in the same three shapes (`get_dataframe()`, which also has
`shape="dimensions"` for the score of each data quality dimension in each run), and roll-up verdicts: `all_passed()`,
`above_threshold()`, `get_health_score()`, `assert_passing()`, and `assert_below_threshold()`.
`get_dimension_scores(by=)` gives the dimension scores over all runs or by run, table, or label,
and `get_scorecard()` shows each dimension's latest score with its trend over the runs and the
change from the run before. From the terminal, `pb run --write-results` writes a results file for
each validation it runs, and `pb report` reports on a directory of results files and can exit with
an error with `--fail-on`. A new run can be compared with earlier ones: give `Validate(history=)` a
directory of results files (or a `MultiValidate` object) and use `baseline()` as the expected value
of `row_count_match()`, `col_count_match()`, `col_pct_null()`, or an aggregate method (e.g.,
`row_count_match(count=pb.baseline(), tol=0.1)`, or `pb.baseline(stat="median", window=7)`), or
use `anomaly()` to check that the measure is in the normal range of the earlier runs (e.g.,
`row_count_match(count=pb.anomaly())`, with a MAD, IQR, or z-score range). With `trend()` in the
thresholds, a level is also reached when a step's fraction of failing test units rises above its
usual value in the earlier runs (e.g., `pb.Thresholds(warning=0.05, trend=pb.trend(warning=0.02))`)."""

    inspect_desc = """The *Inspection and Assistance* group contains functions that are helpful for
getting to grips on a new data table. Use the `DataScan` class to get a quick overview of the data,
`preview()` to see the first and last few rows of a table, `col_summary_tbl()` for a column-level
summary of a table, `missing_vals_tbl()` to see where there are missing values in a table, and
`get_column_count()`/`get_row_count()` to get the number of columns and rows in a table. Several
datasets included in the package can be accessed via the `load_dataset()` function. Finally, the
`config()` utility lets us set global configuration parameters. Want to chat with an assistant? Use
the `assistant()` function to get help with Pointblank."""

    comparison_desc = """The *Table Comparison* group compares two tables row by row. The `compare()`
function aligns the rows of a source table (the expected data) and a target table by key, by
position, or as multisets, and classifies every aligned row as matching, changed, missing from the
target, extra in the target, or having a duplicated key. It also reports schema differences. Numeric
and datetime tolerances, string normalization, and column renames are supported, and large files
can be compared lazily (with `partitions=` to bound memory). The result is a `Comparison` object
with counts, samples of differing rows, and a tabular report. The same comparison is available as a
validation step with `Validate.tbl_match()`, and `Validate.tbl_reconcile()` compares aggregates
(e.g., sums or counts per group of key columns) instead of rows."""

    data_for_models_desc = """The *Data for Models* group checks data that trains or evaluates a
model. The `rag.corpus_checks()` and `rag.eval_checks()` functions make validation steps for the
corpus and the evaluation set of a retrieval-augmented generation (RAG) system, which are added to
a validation with `add_steps()`. The `scorers.*` functions make scorers (of embeddings, rerankers,
classifiers, and more) for `col_vals_scored()`; the checks of text data (`col_vals_text_quality()`,
`col_vals_in_language()`, `col_vals_token_len()`, and `col_vals_no_pii()`) are validation methods.
The `check_splits()` function checks the splits of a dataset for overlapping rows, label coverage,
and drift, and `check_synthetic()` checks synthetic data against its seed for fidelity, diversity,
and copies. An `Ablation` measures how the rows that fail validation steps affect a model, by
training it on the data with them removed."""

    standards_desc = """The *Data Standards* group applies one validation plan to many tables. A
`Standard` holds validation steps (`Step` objects, or a `Steps` object) that use column selectors,
so each step checks the matching columns of each table, and an `applies_to=` table selector
(`tbl_starts_with()`, `tbl_ends_with()`, `tbl_contains()`, `tbl_matches()`, `tbl_everything()`, and
`in_schema()`, combined with `&`, `|`, `-`, and `~`). `Standard.apply()` finds the tables of a
source (a dictionary of tables, an Ibis connection or connection string, a directory of CSV and
Parquet files, a glob pattern, or a list of files), validates each selected table separately, and
returns a `StandardResult`: a `MultiValidate` object with a run for each table, plus `passed`,
`failing_tables()`, `not_applicable_tables()`, and `errors` (the tables that couldn't be read). A
step whose column selector matches none of a table's columns is not applicable to that table (an
inactive step with a note) rather than an error. `find_tables()` lists the tables that `apply()`
would validate, without reading them. `Standard.to_yaml()` and `Standard.from_yaml()` keep a
standard as a YAML file (its selectors as `python:` blocks, which are read without `allow_python=`),
and a `StandardsRegistry` reads a directory of these files, with `list_standards()`,
`find_tables()`, and `apply_all()` (a `StandardResult` for each standard). On the command line,
`pb standard apply <file or directory> --source <source>` applies standards, with `--fail-on` for
the exit code."""

    yaml_desc = """The *YAML* group contains functions that allow for the use of YAML to orchestrate
validation workflows. The `yaml_interrogate()` function can be used to run a validation workflow
from YAML strings or files. The `validate_yaml()` function checks if the YAML configuration passes
its own validity checks. The `yaml_to_python()` function converts YAML configuration to equivalent
Python code."""

    utility_desc = """The Utility Functions group contains functions that are useful for accessing
metadata about the target data. Use `get_column_count()` or `get_row_count()` to get the number of
columns or rows in a table. The `get_action_metadata()` function is useful when building custom
actions since it returns metadata about the validation step that's triggering the action. Lastly,
the `config()` utility lets us set global configuration parameters."""

    test_data_generation_desc = """Generate synthetic test data based on schema definitions. Use
`generate_dataset()` to create data from a `Schema` object. The helper functions define typed fields
with constraints for realistic test data generation."""

    prebuilt_actions_desc = """The Prebuilt Actions group contains a function that can be used to
send a Slack notification when validation steps exceed failure threshold levels or just to provide a
summary of the validation results, including the status, number of steps, passing and failing steps,
table information, and timing details."""

    #
    # Add headings (`*_desc` text) and API details for each family of functions/methods
    #

    api_text += f"""\n## The Validate family\n\n{validate_desc}\n\n"""
    api_text += get_api_details(module=pointblank, exported_list=validate_exported)

    api_text += f"""\n## The Validation Steps family\n\n{val_steps_desc}\n\n"""
    api_text += get_api_details(module=pointblank, exported_list=val_steps_exported)

    api_text += f"""\n## The Column Selection family\n\n{column_selection_desc}\n\n"""
    api_text += get_api_details(module=pointblank, exported_list=column_selection_exported)

    api_text += f"""\n## The Segments family\n\n{segments_desc}\n\n"""
    api_text += get_api_details(module=pointblank, exported_list=segments_exported)

    api_text += f"""\n## The Interrogation and Reporting family\n\n{interrogation_desc}\n\n"""
    api_text += get_api_details(module=pointblank, exported_list=interrogation_exported)

    api_text += f"""\n## The Multiple Validations family\n\n{multi_validation_desc}\n\n"""
    api_text += get_api_details(module=pointblank, exported_list=multi_validation_exported)

    api_text += f"""\n## The Data Standards family\n\n{standards_desc}\n\n"""
    api_text += get_api_details(module=pointblank, exported_list=standards_exported)

    api_text += f"""\n## The Inspection and Assistance family\n\n{inspect_desc}\n\n"""
    api_text += get_api_details(module=pointblank, exported_list=inspect_exported)

    api_text += f"""\n## The Table Comparison family\n\n{comparison_desc}\n\n"""
    api_text += get_api_details(module=pointblank, exported_list=comparison_exported)

    api_text += f"""\n## The Data for Models family\n\n{data_for_models_desc}\n\n"""
    api_text += get_api_details(module=pointblank, exported_list=data_for_models_exported)

    api_text += f"""\n## The YAML family\n\n{yaml_desc}\n\n"""
    api_text += get_api_details(module=pointblank, exported_list=yaml_exported)

    api_text += f"""\n## The Utility Functions family\n\n{utility_desc}\n\n"""
    api_text += get_api_details(module=pointblank, exported_list=utility_exported)

    api_text += f"""\n## The Test Data Generation family\n\n{test_data_generation_desc}\n\n"""
    api_text += get_api_details(module=pointblank, exported_list=test_data_generation_exported)

    api_text += f"""\n## The Prebuilt Actions family\n\n{prebuilt_actions_desc}\n\n"""
    api_text += get_api_details(module=pointblank, exported_list=prebuilt_actions_exported)

    # Modify language syntax in all code cells
    api_text = api_text.replace("{python}", "python")

    # Remove code cells that contain `#| echo: false` (i.e., don't display the code)
    api_text = re.sub(r"```python\n\s*.*\n\s*.*\n.*\n.*\n.*```\n\s*", "", api_text)

    return api_text


def _get_examples_text() -> str:
    """
    Get the examples for the Pointblank library. These examples are extracted from the Quarto
    documents in the `examples` directory.

    Returns
    -------
    str
        The examples for the Pointblank library.
    """

    sep_line = "-" * 70

    examples_text = (
        f"{sep_line}\nThis is a set of examples for the Pointblank library.\n{sep_line}\n\n"
    )

    # Examples are organized in the examples/ directory under category subdirectories,
    # each containing Quarto documents with title and description in YAML front matter

    examples_dir = Path("examples")

    # Collect all .qmd files from category subdirectories, sorted for deterministic order
    example_files = sorted(examples_dir.glob("*/*.qmd"))

    for example_file in example_files:
        # Build the link URL from the file path (e.g., examples/01-getting-started/starter.html)
        link = (
            f"https://posit-dev.github.io/pointblank/"
            f"{example_file.parent.name}/{example_file.stem}.html"
        )

        example_text = example_file.read_text(encoding="utf-8")

        # Extract title and description from YAML front matter
        title_match = re.search(r'^title:\s*"(.+?)"', example_text, re.MULTILINE)
        desc_match = re.search(r'^description:\s*"(.+?)"', example_text, re.MULTILINE)

        if not title_match or not desc_match:  # pragma: no cover
            continue

        title = title_match.group(1)
        desc = desc_match.group(1)

        # Get the plain ```python code blocks (not ```{python} executable blocks)
        code_blocks = re.findall(r"```python\n(.*?)```", example_text, re.DOTALL)

        # Wrap each code block with a leading ```python and trailing ```
        code_blocks = [f"```python\n{code}```" for code in code_blocks]

        # Collapse all code blocks into a single string
        code_text = "\n\n".join(code_blocks)

        # Add the example title, description, and code to the examples text
        examples_text += f"### {title} ({link})\n\n{desc}\n\n{code_text}\n\n"

    return examples_text


def _get_api_and_examples_text() -> str:
    """
    Get the combined API and examples text for the Pointblank library.

    Returns
    -------
    str
        The combined API and examples text for the Pointblank library.
    """

    api_text = _get_api_text()
    examples_text = _get_examples_text()

    return f"{api_text}\n\n{examples_text}"
