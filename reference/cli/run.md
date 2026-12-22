# pb run

Run a Pointblank validation script or YAML configuration.

```bash
pb run [OPTIONS] [VALIDATION_FILE] [OVERRIDES]...
```

* VALIDATION\_FILE can be:
* A Python file (.py) that defines validation logic
* A YAML configuration file (.yaml, .yml) that defines validation steps

Python scripts should load their own data and create validation objects.
YAML configurations define data sources and validation steps declaratively.

If `--data` is provided, it will automatically replace the data source in your
validation objects (Python scripts) or override the `tbl` field (YAML configs).

Python code in a YAML config isn't run unless you use `--allow-python`. Only do that
for YAML you trust, since the code runs with full access to your system (as a
Python script does).

A YAML config with a `defaults:` list is composed with Hydra (this needs the `hydra`
extra). OVERRIDES select config group options or set values, and `--config-dir` adds a
directory of config groups. Without a VALIDATION\_FILE, the config is made up of the
groups selected in OVERRIDES. Use `pb compose` to see the composed config. A composed
config can name Python objects with `_target_`, which are imported and called, so
these also need `--allow-python`.

With `--write-results`, a results file is written for each validation to the
directory (named by the time the interrogation ended and the table name), so
that a scheduled job keeps the history of its runs for `pb report`.

To get started quickly, use `pb make-template` to create templates.

DATA can be:

* CSV file path (e.g., data.csv)
* Parquet file path or pattern (e.g., data.parquet, data/\*.parquet)
* GitHub URL to CSV/Parquet (e.g., https://github.com/user/repo/blob/main/data.csv)
* Database connection string (e.g., duckdb:///path/to/db.ddb::table\_name)
* Dataset name from pointblank (small\_table, game\_revenue, nycflights, global\_sales,
* training\_runs, depots, service\_zones, toronto\_roads, toronto\_districts,
* weather\_stations, pacific\_tracks, lisbon\_parcels, eu\_shipments,
* china\_rail\_stations, china\_rail\_lines, australia\_roads, german\_wind\_turbines)

```
Usage: pb run [OPTIONS] [VALIDATION_FILE] [OVERRIDES]...

  Run a Pointblank validation script or YAML configuration.

  VALIDATION_FILE can be: - A Python file (.py) that defines validation logic
  - A YAML configuration file (.yaml, .yml) that defines validation steps

  Python scripts should load their own data and create validation objects.
  YAML configurations define data sources and validation steps declaratively.

  If --data is provided, it will automatically replace the data source in your
  validation objects (Python scripts) or override the 'tbl' field (YAML
  configs).

  Python code in a YAML config isn't run unless you use --allow-python. Only
  do that for YAML you trust, since the code runs with full access to your
  system (as a Python script does).

  A YAML config with a 'defaults:' list is composed with Hydra (this needs the
  'hydra' extra). OVERRIDES select config group options or set values, and
  --config-dir adds a directory of config groups. Without a VALIDATION_FILE,
  the config is made up of the groups selected in OVERRIDES. Use 'pb compose'
  to see the composed config. A composed config can name Python objects with
  '_target_', which are imported and called, so these also need --allow-
  python.

  With --write-results, a results file is written for each validation to the
  directory (named by the time the interrogation ended and the table name), so
  that a scheduled job keeps the history of its runs for 'pb report'.

  To get started quickly, use 'pb make-template' to create templates.

  DATA can be:

  - CSV file path (e.g., data.csv)
  - Parquet file path or pattern (e.g., data.parquet, data/*.parquet)
  - GitHub URL to CSV/Parquet (e.g., https://github.com/user/repo/blob/main/data.csv)
  - Database connection string (e.g., duckdb:///path/to/db.ddb::table_name)
  - Dataset name from pointblank (small_table, game_revenue, nycflights, global_sales,
    training_runs, depots, service_zones, toronto_roads, toronto_districts,
    weather_stations, pacific_tracks, lisbon_parcels, eu_shipments,
    china_rail_stations, china_rail_lines, australia_roads, german_wind_turbines)

  Examples:

  pb make-template my_validation.py  # Create a Python template
  pb run validation_script.py
  pb run validation_config.yaml
  pb run validation_script.py --data data.csv
  pb run validation_config.yaml --data small_table --output-html report.html
  pb run validation_script.py --show-extract --fail-on error
  pb run validation_config.yaml --write-extract extracts_folder --fail-on critical
  pb run validation_config.yaml --write-results results/  # Keep the run's results
  pb run trusted_config.yaml --allow-python  # Run Python code in the YAML
  pb run composed_config.yaml pointblank/thresholds=strict thresholds.warning=0.2
  pb run pointblank/tbl=small_table pointblank/checks=[ids] --config-dir config

Options:
  --data TEXT                     Data source to replace in validation objects
                                  (Python scripts and YAML configs)
  --config-dir DIRECTORY          Directory of config groups to add to the
                                  search path of a composed YAML config
  --output-html PATH              Save HTML validation report to file
  --output-json PATH              Save JSON validation summary to file
  --write-results DIRECTORY       Write a results file for each validation to
                                  this directory (for 'pb report' and
                                  MultiValidate.from_files())
  --show-extract                  Show extract of failing rows if validation
                                  fails
  --write-extract TEXT            Save failing rows to folders (one CSV per
                                  step). Provide base name for folder.
  --limit INTEGER RANGE           Maximum number of failing rows to save to
                                  CSV (default: 500)  [x>=1]
  --fail-on [critical|error|warning|any]
                                  Exit with non-zero code when validation
                                  reaches this threshold level ('any' also
                                  counts failing test units and steps that
                                  couldn't be evaluated)
  --allow-python                  Run Python code in a YAML config (python:
                                  blocks, the expr/pre/active shortcuts, and
                                  the _target_ objects of a composed config).
                                  The code has full access to your system, so
                                  only use this with YAML you trust
  --help                          Show this message and exit.
```

## Arguments

::: {.definition-list}

* `VALIDATION_FILE`
  - Optional.
* `OVERRIDES`
  - Optional.

:::

## Options

::: {.definition-list}

* `--data: TEXT`
  - Data source to replace in validation objects (Python scripts and YAML configs)
* `--config-dir: DIRECTORY`
  - Directory of config groups to add to the search path of a composed YAML config
* `--output-html: PATH`
  - Save HTML validation report to file
* `--output-json: PATH`
  - Save JSON validation summary to file
* `--write-results: DIRECTORY`
  - Write a results file for each validation to this directory (for `pb report` and MultiValidate.from\_files())
* `--show-extract`
  - Show extract of failing rows if validation fails
* `--write-extract: TEXT`
  - Save failing rows to folders (one CSV per step). Provide base name for folder.
* `--limit: INTEGER RANGE = 500`
  - Maximum number of failing rows to save to CSV (default: 500)
* `--fail-on: [critical|error|warning|any]`
  - Exit with non-zero code when validation reaches this threshold level ('any' also counts failing test units and steps that couldn't be evaluated)
* `--allow-python`
  - Run Python code in a YAML config (python: blocks, the expr/pre/active shortcuts, and the \_target\_ objects of a composed config). The code has full access to your system, so only use this with YAML you trust

:::

## Examples

```bash

pb make-template my_validation.py  # Create a Python template
pb run validation_script.py
pb run validation_config.yaml
pb run validation_script.py --data data.csv
pb run validation_config.yaml --data small_table --output-html report.html
pb run validation_script.py --show-extract --fail-on error
pb run validation_config.yaml --write-extract extracts_folder --fail-on critical
pb run validation_config.yaml --write-results results/  # Keep the run's results
pb run trusted_config.yaml --allow-python  # Run Python code in the YAML
pb run composed_config.yaml pointblank/thresholds=strict thresholds.warning=0.2
pb run pointblank/tbl=small_table pointblank/checks=[ids] --config-dir config
```
