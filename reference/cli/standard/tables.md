# pb standard tables

List the tables of a source that a standard (or each of a directory of standards) applies to.

``` bash
pb standard tables [OPTIONS] [STANDARD]
```

The tables are found and selected with each standard's applies_to selector, without reading or validating any of them, so this is a quick check of a standard's selector before applying it.

Full `--help` output

    Usage: pb standard tables [OPTIONS] STANDARD

      List the tables of a source that a standard (or each of a directory of
      standards) applies to.

      The tables are found and selected with each standard's applies_to selector,
      without reading or validating any of them, so this is a quick check of a
      standard's selector before applying it.

      Examples:

      pb standard tables dimension-tables.yaml --source duckdb:///warehouse.ddb
      pb standard tables standards/ --source landing/

    Options:
      -s, --source TEXT  The tables: a database connection string (without a
                         ::table part, e.g., duckdb:///warehouse.ddb), a directory
                         of CSV and Parquet files, a glob pattern, or a file (give
                         --source more than once for several files)
      --allow-python     Run Python code in the standards (python: blocks beyond
                         the column and table selectors). The code has full access
                         to your system, so only use this with standards you trust
      --help             Show this message and exit.

## Arguments

`STANDARD: PATH`  
Optional.

## Options

`-s, --source: TEXT`  
The tables: a database connection string (without a ::table part, e.g., duckdb:///warehouse.ddb), a directory of CSV and Parquet files, a glob pattern, or a file (give `--source` more than once for several files)

`--allow-python`  
Run Python code in the standards (python: blocks beyond the column and table selectors). The code has full access to your system, so only use this with standards you trust

## Examples

``` bash

pb standard tables dimension-tables.yaml --source duckdb:///warehouse.ddb
pb standard tables standards/ --source landing/
```
