# pb report

Report on many validation runs from their results files.

``` bash
pb report [OPTIONS] [FILES]...
```

FILES are results files written by pb.write_results() (.json files), directories (all of their .json files are read), or glob patterns. The runs are ordered by the time their interrogation ended. A file of a directory or a pattern that isn't a results file (or can't be read) is skipped with a warning, and a run that's in several files (e.g., a copy) is reported once.

Without `--output-html`, the report is printed as a table in the terminal. The summary report (the default) has a row for each run, with the runs that most need attention first; with `--by` tbl_name, it has a row for each table, with the values of its latest run and a trend of the health scores of its runs. The wide report has a row for each step and a column for each run. The long report adds the failing steps of each run. With `--values` measure, the wide report has a row for each step that measures a value (like the row count of row_count_match) and shows the measure of each run instead of the fraction of test units that passed.

Pickles written by pb.write_file() (.pkl files) aren't read, since reading a pickle can run code that's in it. To report on pickles you trust, use pb.MultiValidate.from_files() in Python.

With `--fail-on`, the exit code is 1 when the runs in the report reached the threshold level (every run, or with `--by` tbl_name in the summary report, the latest run of each table). Runs without a table name are shown in one row with `--by` tbl_name, but each of them counts for `--fail-on`, since they may be runs of different tables.

Full `--help` output

    Usage: pb report [OPTIONS] [FILES]...

      Report on many validation runs from their results files.

      FILES are results files written by pb.write_results() (.json files),
      directories (all of their .json files are read), or glob patterns. The runs
      are ordered by the time their interrogation ended. A file of a directory or
      a pattern that isn't a results file (or can't be read) is skipped with a
      warning, and a run that's in several files (e.g., a copy) is reported once.

      Without --output-html, the report is printed as a table in the terminal. The
      summary report (the default) has a row for each run, with the runs that most
      need attention first; with --by tbl_name, it has a row for each table, with
      the values of its latest run and a trend of the health scores of its runs.
      The wide report has a row for each step and a column for each run. The long
      report adds the failing steps of each run. With --values measure, the wide
      report has a row for each step that measures a value (like the row count of
      row_count_match) and shows the measure of each run instead of the fraction
      of test units that passed.

      Pickles written by pb.write_file() (.pkl files) aren't read, since reading a
      pickle can run code that's in it. To report on pickles you trust, use
      pb.MultiValidate.from_files() in Python.

      With --fail-on, the exit code is 1 when the runs in the report reached the
      threshold level (every run, or with --by tbl_name in the summary report, the
      latest run of each table). Runs without a table name are shown in one row
      with --by tbl_name, but each of them counts for --fail-on, since they may be
      runs of different tables.

      Examples:

      pb report results/                       # Summary of every run in results/
      pb report results/ --by tbl_name         # One row for each table
      pb report "results/*.json" --mode wide   # Steps by runs
      pb report results/ --values measure      # The measures of the steps by runs
      pb report results/ -o report.html        # Save the HTML report
      pb report results/ --by tbl_name --fail-on error

    Options:
      --mode [summary|wide|long]      The kind of report: a table of runs
                                      (summary), a table of steps by runs (wide),
                                      or each run's report (long)  [default:
                                      summary]
      --by [run|tbl_name]             For the summary report, a row for each run,
                                      or for each table (its latest run)
                                      [default: run]
      -o, --output-html PATH          Save the HTML report to file (as a web page)
      --fail-on [critical|error|warning|any]
                                      Exit with non-zero code when a run in the
                                      report reached this threshold level ('any'
                                      also counts failing test units and steps
                                      that couldn't be evaluated)
      --title TEXT                    The title of the report (default:
                                      'Pointblank Validations')
      --lang TEXT                     The language of the report, as a two-letter
                                      code (e.g., 'fr')
      --max-runs INTEGER RANGE        The number of most recent runs in the wide
                                      report (and in the trends in the terminal)
                                      [default: 20; x>=1]
      --values [fraction|measure]     What the wide report shows for each step:
                                      the fraction of test units that passed, or
                                      the value that the step measured (for the
                                      steps that measure one, like
                                      row_count_match); 'measure' gives the wide
                                      report if --mode isn't given  [default:
                                      fraction]
      --help                          Show this message and exit.

## Arguments

`FILES`  
Optional.

## Options

`--mode: [summary|wide|long] = summary`  
The kind of report: a table of runs (summary), a table of steps by runs (wide), or each run's report (long)

`--by: [run|tbl_name] = run`  
For the summary report, a row for each run, or for each table (its latest run)

`-o, --output-html: PATH`  
Save the HTML report to file (as a web page)

`--fail-on: [critical|error|warning|any]`  
Exit with non-zero code when a run in the report reached this threshold level ('any' also counts failing test units and steps that couldn't be evaluated)

`--title: TEXT`  
The title of the report (default: `Pointblank Validations`)

`--lang: TEXT`  
The language of the report, as a two-letter code (e.g., `fr`)

`--max-runs: INTEGER RANGE = 20`  
The number of most recent runs in the wide report (and in the trends in the terminal)

`--values: [fraction|measure] = fraction`  
What the wide report shows for each step: the fraction of test units that passed, or the value that the step measured (for the steps that measure one, like row_count_match); `measure` gives the wide report if `--mode` isn't given

## Examples

``` bash

pb report results/                       # Summary of every run in results/
pb report results/ --by tbl_name         # One row for each table
pb report "results/*.json" --mode wide   # Steps by runs
pb report results/ --values measure      # The measures of the steps by runs
pb report results/ -o report.html        # Save the HTML report
pb report results/ --by tbl_name --fail-on error
```
