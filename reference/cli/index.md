# CLI Reference

::: {.definition-list}

* [pb](pb.md)
  - Pointblank CLI: Data validation and quality tools for data engineers.

:::

## Commands

::: {.definition-list}

* [pb info](info.md)
  - Display information about a data source.
* [pb preview](preview.md)
  - Preview a data table showing head and tail rows.
* [pb scan](scan.md)
  - Generate a data scan profile report.
* [pb missing](missing.md)
  - Generate a missing values report for a data table.
* [pb validate](validate.md)
  - Perform single or multiple data validations.
* [pb compare](compare.md)
  - Compare two tables row by row.
* [pb datasets](datasets.md)
  - List available built-in datasets.
* [pb requirements](requirements.md)
  - Check installed dependencies and their availability.
* [pb make-template](make_template.md)
  - Create a validation script or YAML configuration template.
* [pb run](run.md)
  - Run a Pointblank validation script or YAML configuration.
* [pb report](report.md)
  - Report on many validation runs from their results files.
* [pb compose](compose.md)
  - Compose a YAML configuration with Hydra and print the result.
* [pb edit](edit.md)
  - Edit an existing validation plan with a natural-language instruction (AI Validation Editor).
* [pb pl](pl.md)
  - Execute Polars expressions and display results.

:::

## standard

Apply data standards: validation plans written once and applied to many tables.

::: {.definition-list}

* [pb standard](standard.md)
  - Apply data standards: validation plans written once and applied to many tables.
* [pb standard apply](standard/apply.md)
  - Apply a standard (or a directory of standards) to the tables of a source.
* [pb standard tables](standard/tables.md)
  - List the tables of a source that a standard (or each of a directory of standards) applies to.
* [pb standard list](standard/list.md)
  - List the standards of a directory (or the standard of a YAML file).

:::
