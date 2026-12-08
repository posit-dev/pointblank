# Checking Training Runs

A training run writes its metrics as it goes: the loss, the gradient norm, the throughput, and the memory in use, at every logging step. A run that goes wrong usually shows it there before anyone looks at its evals: a loss that becomes NaN, a gradient that spikes, a loss that falls more slowly than it did in earlier runs, or a run that's slower than the ones before it. The metrics are a table, so they can be validated like one, and a few steps check a run for all of these.

This guide checks the metrics of a run in four ways: whether the run is healthy on its own, whether its loss is like that of reference runs of the same training code, whether it's as fast as earlier runs, and whether its evals match those of the model it should replace. It ends with the same checks in a YAML file, for a CI job that runs after each training run.

## The Runs

Let's make the metrics of a few runs: one value of each metric every 10 steps, for 2,000 steps. The loss falls toward 1.2, with a little noise that's proportional to the loss (as it is in practice, where the noise comes from the batches), and the throughput of each run is around 50,000 tokens a second. Three runs with different seeds are the reference runs:

``` python
import numpy as np
import polars as pl

steps = np.arange(10, 2010, 10)


def training_run(seed, tokens_per_sec=50_000):
    rng = np.random.default_rng(seed)
    n = len(steps)
    loss = 3.0 * np.exp(-steps / 400) + 1.2
    return pl.DataFrame(
        {
            "step": steps,
            "loss": loss * (1 + rng.normal(0, 0.004, n)),
            "grad_norm": np.exp(rng.normal(0, 0.1, n)),
            "tokens_per_sec": rng.normal(tokens_per_sec + rng.normal(0, 400), 500, n),
            "mem_gb": rng.normal(61, 0.3, n),
        }
    )


reference_runs = [training_run(seed) for seed in (1, 2, 3)]
```

The run we'll check went wrong in a few ways: its gradient norm spiked to 25 at step 1200, its loss was NaN at step 1210, its loss drifts up from step 1500 on (by 10% at step 2000), and it ran about 8% slower than the others, at about 46,000 tokens a second:

``` python
run = training_run(4, tokens_per_sec=47_000)
drift = np.where(steps > 1500, 1 + (steps - 1500) / 5_000, 1)
run = run.with_columns(
    loss=pl.when(pl.col("step") == 1210).then(float("nan")).otherwise(pl.col("loss") * drift),
    grad_norm=pl.when(pl.col("step") == 1200).then(25.0).otherwise(pl.col("grad_norm")),
)

pb.preview(run)
```

| PolarsRows200Columns5 |  |  |  |  |  |
|----|----|----|----|----|----|
|  | step *Int64* | loss *Float64* | grad_norm *Float64* | tokens_per_sec *Float64* | mem_gb *Float64* |
| 1 | 10 | 4.115172758091887 | 0.9159528968181111 | 45443.55626109666 | 61.77547915825976 |
| 2 | 20 | 4.050855275745826 | 1.074413969103626 | 46780.695918530495 | 61.500606757395595 |
| 3 | 30 | 4.009738443297077 | 1.1747949473337163 | 46305.09796960385 | 60.649806810772425 |
| 4 | 40 | 3.9248332218838233 | 0.8509087393821871 | 46612.64281122834 | 61.29710643768141 |
| 5 | 50 | 3.8222296643991993 | 1.1245983281043694 | 45632.73661052031 | 61.19183803254988 |
| 196 | 1960 | 1.3311716452938698 | 1.0168101130776388 | 45505.32762424147 | 60.62236488738314 |
| 197 | 1970 | 1.3425511314013014 | 0.968899307319778 | 46064.6094131665 | 61.138495283455036 |
| 198 | 1980 | 1.34563789909497 | 1.0334446988001145 | 45590.43882017094 | 61.24202940614535 |
| 199 | 1990 | 1.3430525908182336 | 0.9975232894106213 | 47076.39962629502 | 60.69525143296838 |
| 200 | 2000 | 1.3419907416834185 | 0.9246171630085136 | 45752.366653063895 | 61.294403177923215 |

These four runs are also in the `"training_runs"` dataset, in one table with a `run` column (`pb.load_dataset(dataset="training_runs")`), for trying the checks without the code above. The function is used again below, to make more runs.

## Is the Run Healthy?

Some checks need nothing but the run itself. Each step should be logged once and in order, the loss should never be missing, the gradient norm shouldn't spike, and the memory should stay below what the device has (80 GB here):

``` python
health = (
    pb.Validate(data=run, tbl_name="run_4", label="Is the run healthy?")
    .rows_distinct(columns_subset="step")
    .col_vals_increasing(columns="step")
    .col_vals_not_null(columns="loss")
    .col_vals_not_outlier(columns="grad_norm", window=20, k=10)
    .col_vals_between(columns="mem_gb", left=0, right=80)
    .interrogate()
)

health
```

[TABLE]

Two steps have a failing row each. [col_vals_not_null()](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null) counts a NaN as missing, so the loss at step 1210 fails it. The [col_vals_not_outlier()](../../reference/Validate.col_vals_not_outlier.md#pointblank.Validate.col_vals_not_outlier) step compares each gradient norm with the 20 values before it (with `window=20`): their median, plus or minus 10 times their median absolute deviation (scaled to estimate the standard deviation), which is about 0.1 here, so the range is about 0 to 2. That range moves with the run, which matters for metrics that trend, and only the spike to 25 at step 1200 falls outside it. The report's note says how the range was found, and that the first 20 rows, which have fewer than 20 values before them, pass.

The default `k=3` suits a single column of values, where a value 3 standard deviations out is already rare. A run is checked once for each of its rows, though, and a window of 20 values gives a rough estimate of the spread, so with `k=3` a few rows of every run fail on noise alone (the section after next has the numbers). A spike is many times the usual spread, so a large `k=` still catches it. The rows of a Polars DataFrame are in order, so the window is taken in that order; for a database table or a PySpark DataFrame, give the step column as `order_by=` (as [col_vals_increasing()](../../reference/Validate.col_vals_increasing.md#pointblank.Validate.col_vals_increasing) also needs there).

The failing rows are in the extract of the step:

``` python
health.get_data_extracts(i=4, frame=True)
```

shape: (1, 6)

| \_row_num\_ | step | loss     | grad_norm | tokens_per_sec | mem_gb    |
|-------------|------|----------|-----------|----------------|-----------|
| u32         | i64  | f64      | f64       | f64            | f64       |
| 120         | 1200 | 1.340158 | 25.0      | 46417.59411    | 61.327226 |

## Does It Match the Reference Runs?

Two runs of the same training code don't give the same losses, so a run can't be compared with a single earlier run, and the noise isn't the same throughout a run (here it's larger early on, when the loss is larger), so a single tolerance is too tight in one part of the run or too loose in another. The [col_vals_within_runs()](../../reference/Validate.col_vals_within_runs.md#pointblank.Validate.col_vals_within_runs) method gives each step its own band, from the losses of the reference runs at that step: by default, their mean plus or minus 5 standard deviations. Three losses give a rough standard deviation at a single step, so it's pooled from all the steps instead, as a share of the mean (the noise of these runs is 0.4% of the loss throughout), which makes it a steady estimate:

``` python
match = (
    pb.Validate(data=run, tbl_name="run_4", label="Does it match the reference runs?")
    .col_vals_within_runs(columns="loss", runs=reference_runs, keys="step")
    .interrogate()
)

match
```

[TABLE]

Of the 200 rows, 41 fail: the NaN at step 1210 (a missing value fails, unless `na_pass=True`), and 40 rows from step 1590 on. The note of the step says how the bands were found: the pooled standard deviation is 0.38% of the mean, so each band is the mean plus or minus about 2.2% of it. The loss starts drifting at step 1500, but the first rows of the drift are within their bands, and from step 1620 on (where the loss is 2.5% higher), every row fails. The step report has the failing rows:

``` python
match.get_step_report(i=1)
```

| Report for Validation Step 1 ✗ ASSERTION `loss within 3 runs (pooled z-score, k = 5)` **41** / **200** TEST UNIT FAILURES IN COLUMN **2** EXTRACT OF FIRST **10** ROWS (WITH TEST UNIT FAILURES IN RED): |  |  |  |  |  |
|----|----|----|----|----|----|
|  | step *Int64* | loss *Float64* | grad_norm *Float64* | tokens_per_sec *Float64* | mem_gb *Float64* |
| 121 | 1210 | NaN | 0.9833698668729192 | 46119.73870198181 | 60.46736293242705 |
| 159 | 1590 | 1.2803303964931139 | 1.0801486430263139 | 46128.01701009517 | 61.08268332633756 |
| 162 | 1620 | 1.2812745752285395 | 1.0755676353141 | 46876.428121167315 | 61.315465583407814 |
| 163 | 1630 | 1.2884372110117277 | 0.9361077324530355 | 46810.7920456346 | 61.25549281473777 |
| 164 | 1640 | 1.284187674887708 | 0.9433587819242443 | 46152.49468883761 | 61.24307068698037 |
| 165 | 1650 | 1.2957416385295748 | 0.9331885010935314 | 45175.168331201865 | 60.17574793833233 |
| 166 | 1660 | 1.2883097863676416 | 0.8736117280494815 | 45899.083394092675 | 61.040670564979 |
| 167 | 1670 | 1.2731638672714576 | 1.2726142910293763 | 46548.0162911434 | 60.967699147967906 |
| 168 | 1680 | 1.2875384963320415 | 0.980777371065872 | 46215.56722835765 | 60.7026055902904 |
| 169 | 1690 | 1.2997424827623298 | 0.965555597108489 | 45852.489898104526 | 61.180411471337635 |

`runs=` takes the reference runs as tables, as file paths (read at interrogation, like the comparison table of [tbl_match()](../../reference/Validate.tbl_match.md#pointblank.Validate.tbl_match)), or as functions that return a table, and `keys=` aligns their rows with those of the run. A run on another backend than the table is collected (its keys and the column only) and made again on the table's backend. The pooled spread suits a metric whose noise is about the same share of its value throughout the run, as the loss's is. For one that isn't, like a metric that's near 0 at some steps, `spread="key"` gives each band the standard deviation of the values at its step alone (with `k=3`), and that needs widening with `atol=` or `rtol=` (see [How Often Does a Good Run Fail?](#how-often-does-a-good-run-fail)). The band can also be the median plus or minus scaled median absolute deviations (`method="mad"`, for more runs, some of which may be off), the interquartile range widened by `k=` of them (`method="iqr"`), or the lowest to the highest value (`method="range"`, usually with `atol=` or `rtol=`); these always use the values at each key.

### When the Numbers Should Be the Same

Sometimes a run should give the same numbers as an earlier run: after a refactor of the data loader, say, with the same seed and the same data. Then the band of the reference runs is far too wide, and [tbl_match()](../../reference/Validate.tbl_match.md#pointblank.Validate.tbl_match) with a tight tolerance is the check. This run has the same losses as the first reference run, to about six digits, until step 800, and then drifts away by a little, up to 0.12% at step 2000:

``` python
rng = np.random.default_rng(5)
refactor = reference_runs[0].with_columns(
    loss=pl.col("loss")
    * (1 + rng.normal(0, 1e-6, len(steps)))
    * pl.when(pl.col("step") > 800).then(1 + (pl.col("step") - 800) / 1_000_000).otherwise(1)
)

(
    pb.Validate(data=refactor, tbl_name="refactor", label="Is it the same run?")
    .tbl_match(reference_runs[0], keys="step", columns="loss", tolerance={"loss": {"rtol": 1e-4}})
    .col_vals_within_runs(columns="loss", runs=reference_runs, keys="step")
    .interrogate()
)
```

[TABLE]

The [tbl_match()](../../reference/Validate.tbl_match.md#pointblank.Validate.tbl_match) step fails the 110 rows from step 910 on, where the losses differ by more than 0.01%, while every row is within the band of the reference runs.

## How Often Does a Good Run Fail?

A check that fails good runs gets ignored, so it's worth trying it on runs that should pass. Let's make 20 more runs like the reference runs (with none of the faults) and count their failing rows with the settings above and with a few others:

``` python
counts = []
for seed in range(5, 25):
    good_run = training_run(seed)
    validation = (
        pb.Validate(data=good_run)
        .col_vals_within_runs(columns="loss", runs=reference_runs, keys="step")
        .col_vals_within_runs(columns="loss", runs=reference_runs, keys="step", spread="key")
        .col_vals_within_runs(
            columns="loss", runs=reference_runs, keys="step", spread="key", rtol=0.015
        )
        .col_vals_not_outlier(columns="grad_norm", window=20, k=10)
        .col_vals_not_outlier(columns="grad_norm", window=20)
        .interrogate()
    )
    counts.append(validation.n_failed())

pl.DataFrame(
    {
        "check": [
            "loss, pooled spread",
            "loss, spread='key'",
            "loss, spread='key', rtol=0.015",
            "grad_norm, window=20, k=10",
            "grad_norm, window=20, k=3",
        ],
        "failing_rows": [sum(c[i] for c in counts) for i in range(1, 6)],
        "runs_with_failing_rows": [sum(c[i] > 0 for c in counts) for i in range(1, 6)],
    }
)
```

shape: (5, 3)

| check                            | failing_rows | runs_with_failing_rows |
|----------------------------------|--------------|------------------------|
| str                              | i64          | i64                    |
| "loss, pooled spread"            | 0            | 0                      |
| "loss, spread='key'"             | 576          | 20                     |
| "loss, spread='key', rtol=0.015" | 0            | 0                      |
| "grad_norm, window=20, k=10"     | 0            | 0                      |
| "grad_norm, window=20, k=3"      | 95           | 20                     |

With the settings above, none of the 4,000 rows of the 20 good runs fail. With `spread="key"`, every one of the runs has failing rows: the bands of the loss are too narrow at some steps, since three values give a rough standard deviation (576 rows fail, about one in seven), and widening them by 1.5% of the mean (`rtol=0.015`, about four times the noise) is needed for none to fail. The gradient norm check fails 95 rows on noise with the default `k=3`. When some failing rows are acceptable, `thresholds=` can say how many (e.g., `thresholds=pb.Thresholds(error=5)`, with `--fail-on error` in CI).

## Is It as Fast as Before?

The throughput of a run isn't compared step by step but as a whole, with the earlier runs. Each run's validation is kept in a results file with [`write_results()`](../../reference/write_results.md#pointblank.write_results), and the directory of those files is given to `history=` (see [Comparing with Earlier Runs](../post-interrogation/comparing-with-earlier-runs.md)). Here, the 20 runs before this one were checked against a fixed average throughput, 50,000 tokens a second give or take 10%:

``` python
import tempfile
from pathlib import Path

results_dir = Path(tempfile.mkdtemp()) / "results"

for seed in range(101, 121):
    earlier = (
        pb.Validate(data=training_run(seed), tbl_name="training_run", label=f"run_{seed}")
        .col_avg_eq(columns="tokens_per_sec", value=50_000, tol=0.1)
        .interrogate()
    )
    pb.write_results(earlier, filename=f"run_{seed}", path=results_dir)
```

The average of this run passes the fixed check, but compared with the averages of the last 20 runs by [`anomaly()`](../../reference/anomaly.md#pointblank.anomaly), it's far outside their normal range (by default, their median plus or minus 3 scaled median absolute deviations):

``` python
(
    pb.Validate(data=run, tbl_name="training_run", label="Is it as fast?", history=results_dir)
    .col_avg_eq(columns="tokens_per_sec", value=50_000, tol=0.1)
    .col_avg_eq(columns="tokens_per_sec", value=pb.anomaly(window=20))
    .interrogate()
)
```

[TABLE]

The averages of the 20 earlier runs are between 49,000 and 51,000 tokens a second, so the normal range is from 48,192 to 51,506, and this run's 45,989 is far below it, though it's within the 10% of the fixed check. The two steps share the history of the average, as the history is matched by what is measured (the average of `tokens_per_sec`), not by what it's compared with, so a validation can switch from a fixed value to `pb.anomaly()` without losing its earlier runs. The earlier runs are found by the table's name, so `tbl_name=` needs to be the same in every run.

## The Evals

The evals of the model are a small table of scores by benchmark, and they're compared with those of the model it should replace with [tbl_match()](../../reference/Validate.tbl_match.md#pointblank.Validate.tbl_match), with an absolute tolerance on the score (a point of accuracy here):

``` python
baseline_evals = pl.DataFrame(
    {"benchmark": ["mmlu", "gsm8k", "humaneval", "arc"], "score": [0.712, 0.584, 0.433, 0.801]}
)
evals = pl.DataFrame(
    {"benchmark": ["mmlu", "gsm8k", "humaneval", "arc"], "score": [0.709, 0.551, 0.437, 0.803]}
)

(
    pb.Validate(data=evals, tbl_name="evals", label="Do the evals match?")
    .tbl_match(baseline_evals, keys="benchmark", tolerance={"score": {"atol": 0.01}})
    .interrogate()
)
```

[TABLE]

The GSM8K score fell by 3.3 points, so its row fails, and the other three are within a point of the baseline. A benchmark missing from either table would fail as well, as an unmatched row.

## In CI

The checks of the metrics can be kept in a YAML file, with the reference runs and the results directory as paths:

``` yaml
tbl: runs/latest.parquet
tbl_name: training_run
history: results/
steps:
  - rows_distinct:
      columns_subset: step
  - col_vals_increasing:
      columns: step
  - col_vals_not_null:
      columns: loss
  - col_vals_not_outlier:
      columns: grad_norm
      window: 20
      k: 10
  - col_vals_between:
      columns: mem_gb
      left: 0
      right: 80
  - col_vals_within_runs:
      columns: loss
      runs: [runs/run_1.parquet, runs/run_2.parquet, runs/run_3.parquet]
      keys: step
  - col_avg_eq:
      columns: tokens_per_sec
      value: pb.anomaly(window=20)
```

A CI job runs it after each training run, with the run's metrics as `--data`:

``` bash
pb run training_checks.yaml --data runs/run_4.parquet --write-results results/ --fail-on any
```

With `--fail-on any`, the job fails if any row fails a step (or if a step can't be evaluated, like a reference run that can't be read). `--write-results` adds the run's results to the directory, so the next run's throughput is compared with this one's as well. None of this needs `--allow-python`: `pb.anomaly()` is read as a value, not run as code.

## Wrapping Up

The metrics of a training run are a table, and a handful of steps check them:

- [rows_distinct()](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct), [col_vals_increasing()](../../reference/Validate.col_vals_increasing.md#pointblank.Validate.col_vals_increasing), [col_vals_not_null()](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null), and [col_vals_between()](../../reference/Validate.col_vals_between.md#pointblank.Validate.col_vals_between) for the logging and the limits of a run
- [col_vals_not_outlier()](../../reference/Validate.col_vals_not_outlier.md#pointblank.Validate.col_vals_not_outlier) with `window=` for spikes in a metric that trends
- [col_vals_within_runs()](../../reference/Validate.col_vals_within_runs.md#pointblank.Validate.col_vals_within_runs) for a run whose metrics should be like those of reference runs, with a band at each step
- [tbl_match()](../../reference/Validate.tbl_match.md#pointblank.Validate.tbl_match) with a tight tolerance for a run that should give the same numbers, and with an absolute tolerance for the evals
- `history=` with `pb.anomaly()` for a measure of the whole run, like its average throughput

Try the checks on runs that should pass before relying on them: a short window with the default `k=3`, or bands from the values at each step alone, fail a share of good rows, and `atol=`, `rtol=`, `k=`, or `thresholds=` set how much noise a check lets through.
