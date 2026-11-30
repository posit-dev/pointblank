# pb standard apply

Apply a standard (or a directory of standards) to the tables of a source.

``` bash
pb standard apply [OPTIONS] [STANDARD]
```

STANDARD is a YAML file of a standard, or a directory of them (a registry, whose subdirectories are read too). Each standard validates the tables of the source that its applies_to selector chooses, and a summary of each standard's result is printed: its verdict and a row for each table.

With `--output-html`, the HTML report of the result is saved. With a directory of standards, `--output-html` is a directory, and each standard's report is saved in it (named by the standard). With `--write-results`, a results file is written for each table's validation, so that a scheduled job keeps the history of its runs for `pb report`.

Python code in a standard (beyond the column and table selectors, which are always read) isn't run unless you use `--allow-python`.

Full `--help` output

    Usage: pb standard apply [OPTIONS] STANDARD

      Apply a standard (or a directory of standards) to the tables of a source.

      STANDARD is a YAML file of a standard, or a directory of them (a registry,
      whose subdirectories are read too). Each standard validates the tables of
      the source that its applies_to selector chooses, and a summary of each
      standard's result is printed: its verdict and a row for each table.

      With --output-html, the HTML report of the result is saved. With a directory
      of standards, --output-html is a directory, and each standard's report is
      saved in it (named by the standard). With --write-results, a results file is
      written for each table's validation, so that a scheduled job keeps the
      history of its runs for 'pb report'.

      Python code in a standard (beyond the column and table selectors, which are
      always read) isn't run unless you use --allow-python.

      Examples:

      pb standard apply email-fields.yaml --source landing/
      pb standard apply email-fields.yaml -s orders.parquet -s customers.parquet
      pb standard apply standards/ --source duckdb:///warehouse.ddb -o reports/
      pb standard apply standards/ --source duckdb:///warehouse.ddb --fail-on error
      pb standard apply standards/ --source "landing/*.parquet" --write-results results/

    Options:
      -s, --source TEXT               The tables: a database connection string
                                      (without a ::table part, e.g.,
                                      duckdb:///warehouse.ddb), a directory of CSV
                                      and Parquet files, a glob pattern, or a file
                                      (give --source more than once for several
                                      files)
      -o, --output-html PATH          Save the HTML report to file (with a
                                      directory of standards, a directory with a
                                      report for each standard)
      --write-results DIRECTORY       Write a results file for each table's
                                      validation to this directory, for 'pb
                                      report' (with a directory of standards, a
                                      subdirectory for each standard)
      --fail-on [critical|error|warning|any]
                                      Exit with non-zero code when a table reached
                                      this threshold level ('any' also counts
                                      failing test units and steps that couldn't
                                      be evaluated) or a table couldn't be read
      --lang TEXT                     The language of the reports, as a two-letter
                                      code (e.g., 'fr')
      --allow-python                  Run Python code in the standards (python:
                                      blocks beyond the column and table
                                      selectors). The code has full access to your
                                      system, so only use this with standards you
                                      trust
      --help                          Show this message and exit.

## Arguments

`STANDARD: PATH`  
Optional.

## Options

`-s, --source: TEXT`  
The tables: a database connection string (without a ::table part, e.g., duckdb:///warehouse.ddb), a directory of CSV and Parquet files, a glob pattern, or a file (give `--source` more than once for several files)

`-o, --output-html: PATH`  
Save the HTML report to file (with a directory of standards, a directory with a report for each standard)

`--write-results: DIRECTORY`  
Write a results file for each table's validation to this directory, for `pb report` (with a directory of standards, a subdirectory for each standard)

`--fail-on: [critical|error|warning|any]`  
Exit with non-zero code when a table reached this threshold level ('any' also counts failing test units and steps that couldn't be evaluated) or a table couldn't be read

`--lang: TEXT`  
The language of the reports, as a two-letter code (e.g., `fr`)

`--allow-python`  
Run Python code in the standards (python: blocks beyond the column and table selectors). The code has full access to your system, so only use this with standards you trust

## Examples

``` bash

pb standard apply email-fields.yaml --source landing/
pb standard apply email-fields.yaml -s orders.parquet -s customers.parquet
pb standard apply standards/ --source duckdb:///warehouse.ddb -o reports/
pb standard apply standards/ --source duckdb:///warehouse.ddb --fail-on error
pb standard apply standards/ --source "landing/*.parquet" --write-results results/
```
