# pb

Pointblank CLI: Data validation and quality tools for data engineers.

``` bash
pb [OPTIONS] COMMAND [ARGS]...
```

Use this CLI to validate data quality, explore datasets, and generate comprehensive reports for CSV, Parquet, and database sources. Suitable for data pipelines, ETL validation, and exploratory data analysis from the command line.

Quick Examples:

pb preview data.csv Preview your data pb scan data.csv Generate data profile pb validate data.csv Run basic validation

Use pb COMMAND -help for detailed help on any command.

Full `--help` output

    Usage: pb [OPTIONS] COMMAND [ARGS]...

      Pointblank CLI: Data validation and quality tools for data engineers.

      Use this CLI to validate data quality, explore datasets, and generate
      comprehensive reports for CSV, Parquet, and database sources. Suitable for
      data pipelines, ETL validation, and exploratory data analysis from the
      command line.

      Quick Examples:

        pb preview data.csv              Preview your data
        pb scan data.csv                 Generate data profile
        pb validate data.csv             Run basic validation

      Use pb COMMAND --help for detailed help on any command.

    Options:
      -v, --version  Show the version and exit.
      -h, --help     Show this message and exit.

    Commands:
      info           Display information about a data source.
      preview        Preview a data table showing head and tail rows.
      scan           Generate a data scan profile report.
      missing        Generate a missing values report for a data table.
      validate       Perform single or multiple data validations.
      run            Run a Pointblank validation script or YAML configuration.
      report         Report on many validation runs from their results files.
      compose        Compose a YAML configuration with Hydra and print the...
      standard       Apply data standards: validation plans written once and...
      compare        Compare two tables row by row.
      make-template  Create a validation script or YAML configuration template.
      pl             Execute Polars expressions and display results.
      datasets       List available built-in datasets.
      requirements   Check installed dependencies and their availability.
      edit           Edit an existing validation plan with a natural-language...

## Options

`-v, --version`  
Show the version and exit.

## Commands

`info`  
[Display information about a data source.](info.md)

`preview`  
[Preview a data table showing head and tail rows.](preview.md)

`scan`  
[Generate a data scan profile report.](scan.md)

`missing`  
[Generate a missing values report for a data table.](missing.md)

`validate`  
[Perform single or multiple data validations.](validate.md)

`compare`  
[Compare two tables row by row.](compare.md)

`datasets`  
[List available built-in datasets.](datasets.md)

`requirements`  
[Check installed dependencies and their availability.](requirements.md)

`make-template`  
[Create a validation script or YAML configuration template.](make_template.md)

`run`  
[Run a Pointblank validation script or YAML configuration.](run.md)

`report`  
[Report on many validation runs from their results files.](report.md)

`standard`  
[Apply data standards: validation plans written once and applied to many tables.](standard.md)

`compose`  
[Compose a YAML configuration with Hydra and print the result.](compose.md)

`edit`  
[Edit an existing validation plan with a natural-language instruction (AI Validation Editor).](edit.md)

`pl`  
[Execute Polars expressions and display results.](pl.md)
