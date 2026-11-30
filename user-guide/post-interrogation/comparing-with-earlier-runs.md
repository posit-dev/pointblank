# Comparing with Earlier Runs

Some checks are hard to write with a fixed value. A table of orders grows a little every day, so `row_count_match(count=1000)` is wrong by next week, and a check on the sum of the order amounts can't know in advance what a normal day looks like. What these checks are really asking is "is this run like the ones before it?", and the answer depends on the earlier runs, not on a number written into the validation.

For that, Pointblank can take the expected value of a step from the history of the validation. The earlier runs are given with `Validate(history=)`, and [`baseline()`](../../reference/baseline.md#pointblank.baseline) takes the place of the fixed value. When the validation is interrogated, the baseline is resolved to a number from the earlier runs, and the step is checked as if that number had been given.

## Comparing with the Last Run

Let's say that an `orders` table is validated every day. Here are three days of runs, each with a check on the row count:

``` python
import pointblank as pb
import polars as pl


def orders_on(n_rows, amount=20.0):
    return pl.DataFrame({"amount": [amount] * n_rows})


runs = [
    pb.Validate(data=orders_on(n_rows), tbl_name="orders", label=day)
    .row_count_match(count=100, tol=0.1)
    .interrogate()
    for day, n_rows in [("Monday", 98), ("Tuesday", 104), ("Wednesday", 101)]
]

history = pb.MultiValidate(*runs)
```

On Thursday, the table has 82 rows. Instead of a fixed count, the row count is compared with that of the last run, with 10% allowed either way:

``` python
validation = (
    pb.Validate(data=orders_on(82), tbl_name="orders", label="Thursday", history=history)
    .row_count_match(count=pb.baseline(), tol=0.1)
    .interrogate()
)

validation
```

[TABLE]

The VALUES column shows `101 (baseline)`, the row count of Wednesday's run, and 82 rows is more than 10% fewer than that, so the step fails. The note below the table says where the baseline came from. The `tol=` argument works as it always does, so a check that the row count didn't drop by more than 10% (but can grow freely) is `tol=(0.1, 0)`.

The earlier runs are the runs of the same table (the same `tbl_name=`) that ended before this run started. A validation that uses [baseline()](../../reference/baseline.md#pointblank.baseline) needs a `tbl_name=` and a `history=`, and interrogating one without them raises an error.

## Summarizing Several Runs

The value of a single run can be unusual itself. With `stat=`, the baseline summarizes the earlier runs instead: `"mean"`, `"median"`, `"min"`, or `"max"` (the default is `"last"`). With `window=`, only the last few runs that have the measure are used:

``` python
validation = (
    pb.Validate(data=orders_on(82), tbl_name="orders", label="Thursday", history=history)
    .row_count_match(count=pb.baseline(stat="median", window=3), tol=0.2)
    .row_count_match(count=pb.baseline(stat="min"), tol=(0.1, 0))
    .interrogate()
)

validation
```

[TABLE]

The median of the last three row counts is 101, and 82 rows is within 20% of that, so the first step passes. The second step compares with the lowest count of all the runs (98), allowing it to fall by at most 10%, and it fails.

[baseline()](../../reference/baseline.md#pointblank.baseline) can be the expected value in these places:

- `count=` of [`row_count_match()`](../../reference/Validate.row_count_match.md#pointblank.Validate.row_count_match) and [`col_count_match()`](../../reference/Validate.col_count_match.md#pointblank.Validate.col_count_match)
- `p=` of [`col_pct_null()`](../../reference/Validate.col_pct_null.md#pointblank.Validate.col_pct_null)
- `value=` of the aggregate methods, like [`col_sum_eq()`](../../reference/Validate.col_sum_eq.md#pointblank.Validate.col_sum_eq), [`col_avg_ge()`](../../reference/Validate.col_avg_ge.md#pointblank.Validate.col_avg_ge), and [`col_sd_le()`](../../reference/Validate.col_sd_le.md#pointblank.Validate.col_sd_le)

Row-wise comparisons, like [`col_vals_gt()`](../../reference/Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt), compare each value of a column, so there's no single measure to take from the earlier runs, and they raise an error when given a baseline.

## When There's No Baseline Yet

The first run of a new validation has no earlier runs to compare with, and neither does a step that was just added to a validation. Such a step passes, and a note says that there was no baseline yet. Here, none of the earlier runs had a step for the sum of `amount`:

``` python
validation = (
    pb.Validate(data=orders_on(82), tbl_name="orders", label="Thursday", history=history)
    .col_sum_eq(columns="amount", value=pb.baseline(), tol=0.2)
    .interrogate()
)

validation
```

[TABLE]

The step still measures the sum, so the next run has a value to compare with (as long as this run's results are kept, which is covered below). With `min_runs=`, a baseline needs a number of earlier runs: `pb.baseline(stat="mean", min_runs=5)` passes with a note until five earlier runs have the measure, so that a mean of only one or two values isn't used.

## The Step Report

The step report of a step with a baseline shows the values of the earlier runs that the baseline was found from:

``` python
validation = (
    pb.Validate(data=orders_on(82), tbl_name="orders", label="Thursday", history=history)
    .row_count_match(count=pb.baseline(stat="mean"), tol=0.1)
    .interrogate()
)

validation.get_step_report(i=1)
```

[TABLE]

The table compares the row count of the run with the baseline and its tolerance, and the note below it lists the earlier runs (up to the last ten) with their values.

## Keeping the History in Results Files

A [MultiValidate](../../reference/MultiValidate.md#pointblank.MultiValidate) object is handy for trying things out, but a validation that runs every day usually runs in a separate job each time. Each job keeps its results with [`write_results()`](../../reference/write_results.md#pointblank.write_results), and the next job gives the directory of those results files to `history=`:

``` python
import tempfile
from pathlib import Path

results_dir = Path(tempfile.mkdtemp()) / "results"

for run in runs:
    pb.write_results(run, filename=f"{run.label}_orders", path=results_dir)
```

Thursday's job reads the history from the directory, and then adds its own results to it for the runs that come after:

``` python
validation = (
    pb.Validate(data=orders_on(82), tbl_name="orders", label="Thursday", history=results_dir)
    .row_count_match(count=pb.baseline(stat="median", window=7), tol=0.1)
    .interrogate()
)

pb.write_results(validation, filename="Thursday_orders", path=results_dir)

validation
```

[TABLE]

The median of the three earlier row counts (101) is the baseline, as it was with the [MultiValidate](../../reference/MultiValidate.md#pointblank.MultiValidate) object. A job like this works from its very first run, too: when the `results` directory doesn't exist yet, that counts as an empty history, so the step passes with a note, and [write_results()](../../reference/write_results.md#pointblank.write_results) then creates the directory with the first results file.

`history=` also takes a glob pattern (like `"results/*_orders.json"`) or a list of paths. It only reads results files, never the `.pkl` files of [`write_file()`](../../reference/write_file.md#pointblank.write_file), since reading a pickle can run code that's in it. The history is only read from, never written to, so keeping each run's results is up to the job (with [write_results()](../../reference/write_results.md#pointblank.write_results), or with the `--write-results` option of `pb run`).

The results file of a run with a baseline keeps the baseline as well: its value, how it was found, and the earlier values it was found from. A report made later from the file (with [`read_results()`](../../reference/read_results.md#pointblank.read_results) or [`MultiValidate.from_files()`](../../reference/MultiValidate.from_files.md#pointblank.MultiValidate.from_files)) shows the same `(baseline)` value and note as the original run.

## How the Earlier Values Are Found

The values of a measure are matched across runs by what is measured: the measure (the row count, the sum, and so on), the column, and the step's `pre=` and segment. The value it's compared with, the tolerance, and the comparison aren't part of the match. So a validation that had `row_count_match(count=100)` until last week and has `row_count_match(count=pb.baseline())` now already has a history, and [col_sum_eq()](../../reference/Validate.col_sum_eq.md#pointblank.Validate.col_sum_eq) and [col_sum_ge()](../../reference/Validate.col_sum_ge.md#pointblank.Validate.col_sum_ge) steps on the same column share the history of the sum.

Runs that don't have the measure are skipped: those without a step for it, those whose step couldn't be evaluated, and those whose results files were written by versions of Pointblank before measures were kept. The `window=` counts only the runs that have the measure.

## In YAML

In a YAML configuration, `history:` gives the directory (or glob, or list of paths) of the earlier runs, and `pb.baseline()` can be written as the value. Both work without `allow_python`:

``` yaml
tbl: orders.csv
tbl_name: orders
history: results/
steps:
  - row_count_match:
      count: pb.baseline(stat="median", window=7)
      tol: 0.1
  - col_sum_ge:
      columns: amount
      value: pb.baseline()
      tol: 0.2
```

Run it on a schedule with `pb run orders.yaml --write-results results/`, and every run compares with the ones before it and leaves its own results for the next. The [`to_code()`](../../reference/Validate.to_code.md#pointblank.Validate.to_code) and [`to_yaml()`](../../reference/Validate.to_yaml.md#pointblank.Validate.to_yaml) methods keep both the `history=` and the baselines (a [MultiValidate](../../reference/MultiValidate.md#pointblank.MultiValidate) given as `history=` can't be written out, so it's left as a placeholder in code and left out of YAML).

## Wrapping Up

With `history=` and [baseline()](../../reference/baseline.md#pointblank.baseline), a validation compares what it measures with what it measured before, rather than with fixed values that need updating as the data changes. Start with `pb.baseline()` and a tolerance for the last run, or use `stat=` and `window=` for a steadier baseline. Keep each run's results in a directory that's given to `history=`, and the history builds up on its own, starting from a first run that passes with a note.
