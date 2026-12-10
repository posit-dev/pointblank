# Comparing with Earlier Runs

Some checks are hard to write with a fixed value. A table of orders grows a little every day, so
`row_count_match(count=1000)` is wrong by next week, and a check on the sum of the order amounts
can't know in advance what a normal day looks like. What these checks are really asking is "is
this run like the ones before it?", and the answer depends on the earlier runs, not on a number
written into the validation.

For that, Pointblank can take the expected value of a step from the history of the validation.
The earlier runs are given with `Validate(history=)`, and [`baseline()`](../../reference/baseline.md#pointblank.baseline)
takes the place of the fixed value. When the validation is interrogated, the baseline is resolved
to a number from the earlier runs, and the step is checked as if that number had been given.

# Comparing with the Last Run

Let's say that an `orders` table is validated every day. Here are three days of runs, each with a
check on the row count:

```{.python .cell-code}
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

On Thursday, the table has 82 rows. Instead of a fixed count, the row count is compared with that
of the last run, with 10% allowed either way:

```{.python .cell-code}
validation = (
    pb.Validate(data=orders_on(82), tbl_name="orders", label="Thursday", history=history)
    .row_count_match(count=pb.baseline(), tol=0.1)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The VALUES column shows `101 (baseline)`, the row count of Wednesday's run, and 82 rows is more
than 10% fewer than that, so the step fails. The note below the table says where the baseline
came from. The `tol=` argument works as it always does, so a check that the row count didn't drop
by more than 10% (but can grow freely) is `tol=(0.1, 0)`.

The earlier runs are the runs of the same table (the same `tbl_name=`) that ended before this run
started. A validation that uses [baseline()](../../reference/baseline.md#pointblank.baseline) needs a `tbl_name=` and a `history=`, and
interrogating one without them raises an error.

# Summarizing Several Runs

The value of a single run can be unusual itself. With `stat=`, the baseline summarizes the earlier
runs instead: `"mean"`, `"median"`, `"min"`, or `"max"` (the default is `"last"`). With `window=`,
only the last few runs that have the measure are used:

```{.python .cell-code}
validation = (
    pb.Validate(data=orders_on(82), tbl_name="orders", label="Thursday", history=history)
    .row_count_match(count=pb.baseline(stat="median", window=3), tol=0.2)
    .row_count_match(count=pb.baseline(stat="min"), tol=(0.1, 0))
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The median of the last three row counts is 101, and 82 rows is within 20% of that, so the first
step passes. The second step compares with the lowest count of all the runs (98), allowing it to
fall by at most 10%, and it fails.

[baseline()](../../reference/baseline.md#pointblank.baseline) can be the expected value in these places:

* `count=` of [`row_count_match()`](../../reference/Validate.row_count_match.md#pointblank.Validate.row_count_match) and
  [`col_count_match()`](../../reference/Validate.col_count_match.md#pointblank.Validate.col_count_match)
* `p=` of [`col_pct_null()`](../../reference/Validate.col_pct_null.md#pointblank.Validate.col_pct_null)
* `value=` of the aggregate methods, like [`col_sum_eq()`](../../reference/Validate.col_sum_eq.md#pointblank.Validate.col_sum_eq),
  [`col_avg_ge()`](../../reference/Validate.col_avg_ge.md#pointblank.Validate.col_avg_ge), and
  [`col_sd_le()`](../../reference/Validate.col_sd_le.md#pointblank.Validate.col_sd_le)

Row-wise comparisons, like [`col_vals_gt()`](../../reference/Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt), compare each
value of a column, so there's no single measure to take from the earlier runs, and they raise an
error when given a baseline.

# When There's No Baseline Yet

The first run of a new validation has no earlier runs to compare with, and neither does a step
that was just added to a validation. Such a step passes, and a note says that there was no
baseline yet. Here, none of the earlier runs had a step for the sum of `amount`:

```{.python .cell-code}
validation = (
    pb.Validate(data=orders_on(82), tbl_name="orders", label="Thursday", history=history)
    .col_sum_eq(columns="amount", value=pb.baseline(), tol=0.2)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The step still measures the sum, so the next run has a value to compare with (as long as this
run's results are kept, which is covered below). With `min_runs=`, a baseline needs a number of
earlier runs: `pb.baseline(stat="mean", min_runs=5)` passes with a note until five earlier runs
have the measure, so that a mean of only one or two values isn't used.

# The Step Report

The step report of a step with a baseline shows the values of the earlier runs that the baseline
was found from:

```{.python .cell-code}
validation = (
    pb.Validate(data=orders_on(82), tbl_name="orders", label="Thursday", history=history)
    .row_count_match(count=pb.baseline(stat="mean"), tol=0.1)
    .interrogate()
)

validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

The table compares the row count of the run with the baseline and its tolerance, and the note
below it lists the earlier runs (up to the last ten) with their values.

# Flagging Unusual Values

A baseline needs a tolerance, and a good tolerance is hard to choose: too tight and a normal day
fails, too loose and a real problem passes. With [`anomaly()`](../../reference/anomaly.md#pointblank.anomaly), the earlier
runs set the width of the check as well. The step finds the *normal range* of the measure in the
earlier runs, and fails when the measure is outside of it.

Here's a month of nightly runs of the `orders` table, with about 1,000 rows each night:

```{.python .cell-code}
import random

rng = random.Random(23)

month = [
    pb.Validate(data=orders_on(round(rng.gauss(1000, 10))), tbl_name="orders", label=f"Day {day}")
    .row_count_match(count=1000, tol=0.1)
    .interrogate()
    for day in range(1, 31)
]

month_history = pb.MultiValidate(*month)
```

The row count of each of those runs was well within 10% of 1,000. On the next night, 940 rows
arrive, 6% fewer than usual. A check with a 10% tolerance lets that through, but it's far from
what the table usually looks like:

```{.python .cell-code}
validation = (
    pb.Validate(data=orders_on(940), tbl_name="orders", label="Day 31", history=month_history)
    .row_count_match(count=pb.baseline(stat="median"), tol=0.1)
    .row_count_match(count=pb.anomaly())
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The first step passes, and the second fails: the VALUES column shows the normal range of the
row count, and 940 is well below it. By default, the range is the median of the last 30 runs plus
or minus three *scaled median absolute deviations* (MAD). The MAD is the median distance of the
values from their median, and scaled (multiplied by 1.4826) it's about the same as the standard
deviation for values that are normally distributed. Unlike the standard deviation, a few unusual
runs in the history hardly change it, so an earlier bad night doesn't widen the range for the
nights after it.

The step report shows the range, its center, and how far outside of it the measure was:

```{.python .cell-code}
validation.get_step_report(i=2)
```

*\[Rich HTML output --- view on the documentation site\]*

There are three ways to find the range, chosen with `method=`, and `k=` sets how wide it is:

* `"mad"` (the default): the median plus or minus `k` scaled MADs (`k=3` by default)
* `"iqr"`: from the first quartile minus `k` interquartile ranges to the third quartile plus `k`
  of them, as in the whiskers of a box plot (`k=1.5` by default)
* `"zscore"`: the mean plus or minus `k` standard deviations (`k=3` by default), which assumes
  that the values are roughly normal and that there are no unusual runs in the history

```{.python .cell-code}
validation = (
    pb.Validate(data=orders_on(940), tbl_name="orders", label="Day 31", history=month_history)
    .row_count_match(count=pb.anomaly(method="iqr"))
    .row_count_match(count=pb.anomaly(method="zscore", window=7))
    .row_count_match(count=pb.anomaly(k=8))
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

A larger `k=` gives a wider range, so `k=8` lets 940 rows through. The `window=` argument (30 by
default, or `None` for all of the earlier runs) and the `min_runs=` argument work as they do for
[baseline()](../../reference/baseline.md#pointblank.baseline). A normal range from only a few values says little, so `min_runs=` is 5 by default:
until five earlier runs have the measure, the step passes with a note.

The range is kept to the values that the measure can have. A row count or a column count is a
whole number that's never negative, so the range of a count is rounded inward to whole numbers
and starts at zero at the lowest. The fraction of Null values is between 0 and 1, and a standard
deviation is never negative.

[anomaly()](../../reference/anomaly.md#pointblank.anomaly) can be used in the same places as [baseline()](../../reference/baseline.md#pointblank.baseline), except that among the aggregate
methods only the `_eq` ones take it (e.g., `col_sum_eq(columns="amount", value=pb.anomaly())`),
since a normal range has two ends rather than a single value to be greater or less than. The
width of the range comes from `k=`, so `tol=` can't be used with it, and neither can
`inverse=True`.

An [anomaly()](../../reference/anomaly.md#pointblank.anomaly) checks a measure of the whole table against the same measure in earlier runs. To
check each value of a column against the values at the same key in earlier runs (the loss of a
training run at each step, say), use [col\_vals\_within\_runs()](../../reference/Validate.col_vals_within_runs.md#pointblank.Validate.col_vals_within_runs), and to check
each value against the rest of its column, use [col\_vals\_not\_outlier()](../../reference/Validate.col_vals_not_outlier.md#pointblank.Validate.col_vals_not_outlier). The
[Checking Training Runs](../table-comparison/checking-training-runs.md) guide uses all three.

# Keeping the History in Results Files

A [MultiValidate](../../reference/MultiValidate.md#pointblank.MultiValidate) object is handy for trying things out, but a validation that runs every day
usually runs in a separate job each time. Each job keeps its results with
[`write_results()`](../../reference/write_results.md#pointblank.write_results), and the next job gives the directory of those
results files to `history=`:

```{.python .cell-code}
import tempfile
from pathlib import Path

results_dir = Path(tempfile.mkdtemp()) / "results"

for run in runs:
    pb.write_results(run, filename=f"{run.label}_orders", path=results_dir)
```

Thursday's job reads the history from the directory, and then adds its own results to it for the
runs that come after:

```{.python .cell-code}
validation = (
    pb.Validate(data=orders_on(82), tbl_name="orders", label="Thursday", history=results_dir)
    .row_count_match(count=pb.baseline(stat="median", window=7), tol=0.1)
    .interrogate()
)

pb.write_results(validation, filename="Thursday_orders", path=results_dir)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The median of the three earlier row counts (101) is the baseline, as it was with the
[MultiValidate](../../reference/MultiValidate.md#pointblank.MultiValidate) object. A job like this works from its very first run, too: when the `results`
directory doesn't exist yet, that counts as an empty history, so the step passes with a note, and
[write\_results()](../../reference/write_results.md#pointblank.write_results) then creates the directory with the first results file.

`history=` also takes a glob pattern (like `"results/*_orders.json"`) or a list of paths. It only
reads results files, never the `.pkl` files of [`write_file()`](../../reference/write_file.md#pointblank.write_file), since
reading a pickle can run code that's in it. Other `.json` files of the directory (ones that aren't
results files, or can't be read) are skipped with a warning, and a run whose file was copied is
still counted once. The history is only read from, never written to, so keeping each run's
results is up to the job (with [write\_results()](../../reference/write_results.md#pointblank.write_results), or with the `--write-results` option of `pb run`).

The results file of a run with a baseline keeps the baseline as well: its value, how it was
found, and the earlier values it was found from (and for an [anomaly()](../../reference/anomaly.md#pointblank.anomaly), the normal range). A
report made later from the file (with [`read_results()`](../../reference/read_results.md#pointblank.read_results) or
[`MultiValidate.from_files()`](../../reference/MultiValidate.from_files.md#pointblank.MultiValidate.from_files)) shows the same values and
notes as the original run.

# Following the Measures over Time

The report of a single run says whether the measure was normal on that night, but not how the
measure has been moving. The wide report of
[`MultiValidate.get_tabular_report()`](../../reference/MultiValidate.get_tabular_report.md#pointblank.MultiValidate.get_tabular_report) has a row
for each step and a column for each run, and with `values="measure"`, it shows the measures
themselves rather than the fraction of test units that passed.

Here's a month of nightly runs that each check the row count and the sum of `amount` with
[anomaly()](../../reference/anomaly.md#pointblank.anomaly), every run with the runs before it as its history. On the last night, 940 rows
arrive:

```{.python .cell-code}
rng = random.Random(31)

nightly = []
for day in range(1, 32):
    n_rows = 940 if day == 31 else round(rng.gauss(1000, 10))
    nightly.append(
        pb.Validate(
            data=orders_on(n_rows),
            tbl_name="orders",
            label=f"Day {day}",
            history=pb.MultiValidate(*nightly),
        )
        .row_count_match(count=pb.anomaly())
        .col_sum_eq(columns="amount", value=pb.anomaly())
        .interrogate()
    )
```

```{.python .cell-code}
nightly_runs = pb.MultiValidate(*nightly)

nightly_runs.get_tabular_report(mode="wide", values="measure", max_runs=7)
```

*\[Rich HTML output --- view on the documentation site\]*

Each cell is the measure of the step in that run, in the color of the step's status, and its
tooltip has the normal range that the measure was checked against. The TREND column charts the
measure over the runs (all of them, not only the seven with a column), scaled to its values, with
the normal ranges shaded behind it: the drop on the last night is far below the band. For a step
with a [baseline()](../../reference/baseline.md#pointblank.baseline), the trend has a dashed line at the baseline instead. The CHANGE column is the
change in the measure from the run before the last, in gray, since a measure going up or down
isn't good or bad in itself.

Only the steps that measure a value are in this report, so a row-wise check like `col_vals_gt()`
is left out. As in the wide report of the fractions, the steps are matched across the runs by
their step keys, so a step that changes from `count=1000` to `count=pb.anomaly()` starts a new
row (even though its measure has the same history).

The same values are in the table of
[`MultiValidate.get_dataframe()`](../../reference/MultiValidate.get_dataframe.md#pointblank.MultiValidate.get_dataframe), with a `measure`
column and the [baseline](../../reference/baseline.md#pointblank.baseline), `baseline_lower`, and `baseline_upper` columns of what each measure
was checked against:

```{.python .cell-code}
(
    nightly_runs.get_dataframe()
    .select("run", "step_description", "measure", "baseline_lower", "baseline_upper")
    .tail(4)
)
```

*\[Rich HTML output --- view on the documentation site\]*

That's a place to start for a chart of your own or for a dashboard. In the terminal, `pb report results/ --values measure` prints the wide report of the measures of the results files in the
`results` directory.

# Watching the Failure Rate

A row-wise check, like [`col_vals_not_null()`](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null), has no
single measure to compare with earlier runs, but it does have a fraction of failing test units,
and the [thresholds](../validation-plan/thresholds.md) of the step say how large that
fraction can be. A fixed threshold is a compromise, though. Say that about 1% of the emails in a
`customers` table are missing on a normal day, and the warning threshold is 5% so that a normal
day doesn't warn. When 4% are missing, four times as many as usual, nothing warns.

With the `trend=` argument of [`Thresholds`](../../reference/Thresholds.md#pointblank.Thresholds), a level is also reached
when the fraction rises above its usual value by a given amount. Here's a week of runs with 4 to 7
missing emails of 500:

```{.python .cell-code}
def customers_on(n_missing):
    return pl.DataFrame({"email": [None] * n_missing + ["a@example.com"] * (500 - n_missing)})


week = [
    pb.Validate(data=customers_on(n_missing), tbl_name="customers", label=f"Day {day}")
    .col_vals_not_null(columns="email")
    .interrogate()
    for day, n_missing in enumerate([5, 4, 6, 5, 5, 7, 4], start=1)
]
```

On the next day, 20 emails are missing (4%). The warning threshold stays at 5%, and
[`trend()`](../../reference/trend.md#pointblank.trend) adds a warning for a rise of 2 percentage points:

```{.python .cell-code}
validation = (
    pb.Validate(
        data=customers_on(20),
        tbl_name="customers",
        label="Day 8",
        history=pb.MultiValidate(*week),
        thresholds=pb.Thresholds(warning=0.05, error=0.10, trend=pb.trend(warning=0.02)),
    )
    .col_vals_not_null(columns="email")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

The usual fraction is the median of the earlier runs (1%), and 4% is 3 points above it, so the
warning level is reached even though 4% is below the fixed threshold. The note below the table
says how much the fraction rose and which runs the usual fraction came from. In the header, the
rise is shown next to the fixed threshold of its level (`↑0.02`).

The rises are in points of the fraction, not relative to it: `warning=0.02` is reached by a rise
from 1% to 3%, and from 30% to 32%. A level is reached when the fraction is at or above the fixed
threshold, or when it rose by at least the level's rise, and a level can have a rise without a
fixed threshold (as in `pb.Thresholds(warning=0.05, trend=pb.trend(error=0.03))`). Reaching a
level by a rise is the same as reaching it by a fixed threshold, so the level's
[actions](../validation-plan/actions.md) run, and
[`assert_below_threshold()`](../../reference/Validate.assert_below_threshold.md#pointblank.Validate.assert_below_threshold) raises for it.

The `stat=`, `window=`, and `min_runs=` arguments of [trend()](../../reference/trend.md#pointblank.trend) work as they do for [baseline()](../../reference/baseline.md#pointblank.baseline),
but with other defaults: the usual fraction is the median of the last seven runs, and it needs at
least three of them. With fewer earlier runs, only the fixed thresholds apply. Thresholds with a
trend can be given to `Validate(thresholds=)` for all of the steps, or to the `thresholds=` of a
single step, and each step's fraction is compared with that step's own history. Like a baseline,
a trend needs a `tbl_name=` and a `history=`.

# How the Earlier Values Are Found

The values of a measure are matched across runs by what is measured: the measure (the row count,
the sum, and so on), the column, and the step's `pre=` and segment. The value it's compared with,
the tolerance, and the comparison aren't part of the match. So a validation that had
`row_count_match(count=100)` until last week and has `row_count_match(count=pb.baseline())` now
already has a history, and [col\_sum\_eq()](../../reference/Validate.col_sum_eq.md#pointblank.Validate.col_sum_eq) and [col\_sum\_ge()](../../reference/Validate.col_sum_ge.md#pointblank.Validate.col_sum_ge) steps on the same column share the
history of the sum.

Runs that don't have the measure are skipped: those without a step for it, those whose step
couldn't be evaluated, and those whose results files were written by versions of Pointblank
before measures were kept. The `window=` counts only the runs that have the measure.

The fractions of failing test units for a [trend()](../../reference/trend.md#pointblank.trend) are matched by the step key, as in the wide
report: a step's method, columns, comparison values, `pre=`, and segment. The thresholds aren't
part of the step key, so adding a [trend()](../../reference/trend.md#pointblank.trend) to a step keeps its history, but changing what the step
checks starts a new one. Runs whose step couldn't be evaluated or wasn't active are skipped.

# In YAML

In a YAML configuration, `history:` gives the directory (or glob, or list of paths) of the earlier
runs, and `pb.baseline()` or `pb.anomaly()` can be written as the value. They all work without
`allow_python`:

```yaml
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
  - col_sum_eq:
      columns: amount
      value: pb.anomaly(method="iqr")
```

A [trend()](../../reference/trend.md#pointblank.trend) is written as a `trend:` dictionary of its arguments in `thresholds:`, either for the
whole validation or for a step:

```yaml
tbl: customers.csv
tbl_name: customers
history: results/
thresholds:
  warning: 0.05
  error: 0.10
  trend:
    warning: 0.02
steps:
  - col_vals_not_null:
      columns: email
      thresholds:
        warning: 0.02
        trend: {warning: 0.01, stat: mean, window: 14}
```

Run it on a schedule with `pb run orders.yaml --write-results results/`, and every run compares
with the ones before it and leaves its own results for the next. The
[`to_code()`](../../reference/Validate.to_code.md#pointblank.Validate.to_code) and [`to_yaml()`](../../reference/Validate.to_yaml.md#pointblank.Validate.to_yaml)
methods keep both the `history=` and the baselines (a [MultiValidate](../../reference/MultiValidate.md#pointblank.MultiValidate) given as `history=` can't be
written out, so it's left as a placeholder in code and left out of YAML).

# Wrapping Up

With `history=` and [baseline()](../../reference/baseline.md#pointblank.baseline), a validation compares what it measures with what it measured
before, rather than with fixed values that need updating as the data changes. Start with
`pb.baseline()` and a tolerance for the last run, or use `stat=` and `window=` for a steadier
baseline. To flag the values that are unusual for the earlier runs without choosing a tolerance,
use `pb.anomaly()`. For row-wise checks, `pb.Thresholds(trend=pb.trend())` reaches a level when
the fraction of failing test units rises above its usual value, even while it's below the fixed
thresholds. Keep each run's results in a directory that's given to `history=`, and the history
builds up on its own, starting from a first run that passes with a note. To see how the measures
have moved over the runs, use the wide report with `values="measure"`.
