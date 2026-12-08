# Training runs reference

The metrics of a training run (one row per logging step: loss, gradient
norm, throughput, memory) are a table, so they're checked with
validation steps. Two steps are made for them,
`col_vals_not_outlier()` and `col_vals_within_runs()`; the rest are
ordinary steps, `tbl_match()`, and `history=` with `pb.anomaly()`.

## col_vals_not_outlier()

```python
validation.col_vals_not_outlier(
    columns,                 # numeric column(s); one step per column
    method="mad",            # "mad", "iqr", or "zscore" (the methods of pb.anomaly())
    k=None,                  # 3 for "mad" and "zscore", 1.5 for "iqr"
    window=None,             # None: the whole column; n >= 2: the n values before each row
    order_by=None,           # column(s) for the row order of window= (needed for Ibis/PySpark)
    na_pass=False,           # NaN counts as missing on every backend
    pre=None, segments=None, thresholds=None, actions=None,
    brief=None, active=True, dimension=None,   # dimension defaults to "validity"
)
```

- **Normal range.** `"mad"`: median +/- k x 1.4826 x MAD. `"iqr"`:
  Q1 - k x IQR to Q3 + k x IQR. `"zscore"`: mean +/- k x SD (sample).
  Missing values aren't used.
- **Spread of 0.** With `"mad"`, if more than half the values are the
  same, the range is that one value and every other value fails. Use
  `method="zscore"` for a column that's constant most of the time (a
  learning rate schedule).
- **Whole column** (`window=None`): aggregates on the backend, nothing
  collected (SQLite, which has no median, falls back to Python). The
  note gives the center and the bounds.
- **Rolling** (`window=n`): each value against the `n` non-missing
  values before it (not itself, so a spike can't widen its own range).
  The first `n` rows pass; the note says how many. The order columns
  and the column are collected; `order_by=` columns need no ties and no
  missing values, or the step has an evaluation error. Without
  `window=`, `order_by=` isn't used.
- **False failures.** With `window=20` and the default `k=3`, about 1
  value in 50 of normal noise fails with `"mad"` (1 in 120 with
  `"zscore"`); with `k=5`, about 1 in 800. A run has hundreds of rows,
  so for a check that should pass a good run with no failing row, use
  a large `k=` (10 catches a spike to many times the usual spread), or
  `thresholds=` that allow a few rows.

## col_vals_within_runs()

```python
validation.col_vals_within_runs(
    columns,                 # numeric column(s), in every run
    runs,                    # list of >= 2: tables, file paths, connection strings, or callables
    keys,                    # column(s) aligning rows with the runs (e.g. "step")
    method="zscore",         # "zscore", "mad", "iqr", or "range"
    k=None,                  # 5 with the pooled spread; else 3 ("zscore"/"mad"), 1.5 ("iqr"), 0 ("range")
    spread=None,             # "pooled" (the default for "zscore") or "key"
    atol=0,                  # widen each band on both sides by atol + rtol * |center|
    rtol=0,
    min_runs=2,              # values a key needs to have a band (2 to len(runs))
    na_pass=False,
    pre=None,                # applied to each run as well
    segments=None,           # splits the table's rows only; the bands come from the whole runs
    thresholds=None, actions=None, brief=None, active=True,
    dimension=None,          # defaults to "consistency"
)
```

- **Band per key, pooled spread** (the default). The mean of the runs'
  values at the key +/- k x s x |mean| x sqrt(1 + 1/n), where s is the
  relative SD (SD / mean) pooled from all the keys with at least
  `min_runs` values and a mean that isn't 0, and n is the number of
  values at the key. The note gives s as a percentage and the number of
  keys pooled. This assumes noise proportional to the value (as the
  loss's is).
- **Band per key, `spread="key"`.** From the runs' non-missing values at
  the key alone: `"zscore"` mean +/- k x SD, `"mad"` median +/- k x
  scaled MAD, `"iqr"` quartiles widened by k x IQR, `"range"` min to max
  widened by k x (max - min). `"mad"`, `"iqr"`, and `"range"` always
  use this (`spread="pooled"` with them is a `ValueError`). The center
  for `rtol=` is the mean (`"zscore"`, `"range"`) or the median.
- **No band, fails.** A key with fewer than `min_runs` values, or a
  missing key, has no band and fails (as an unmatched row does in
  `tbl_match()`). The note gives the count.
- **Runs.** Files and connection strings are read at interrogation;
  callables are called then. Each run needs the column, the keys, and
  one row per key (a repeated key is an evaluation error, as is a run
  that can't be read). A run on another backend (or another database
  connection) has its keys and values collected and rebuilt on the
  table's backend; otherwise the band is aggregates on the backend
  (SQLite falls back to Python for the median and quantiles).
- **False failures.** With the pooled default, about 1 value in a
  million of a run just like the references fails when the noise is
  proportional to the value (about 1 in 50,000 when it isn't), so a run
  of hundreds of rows passes without widening. With `spread="key"` and 3
  runs, about 1 value in 8 fails (1 in 20 with 5 runs; half of them with
  `"range"` and no widening): set `atol=` or `rtol=` to about four times
  the run-to-run noise for a run of hundreds of rows to pass. Use
  `spread="key"` (with `atol=`) for a metric whose mean is near 0 at
  some keys, since its relative SD doesn't pool.
- **Report.** The step shows a compact "N RUNS" badge; the step report
  says "within N runs"; the note gives the method, `k`, the widening,
  and the counts of missing values and keys without a band.

## Patterns

`pb.load_dataset("training_runs")` has four runs of this kind (800 rows:
`run`, `step`, `loss`, `grad_norm`, `tokens_per_sec`, `mem_gb`); `run_4`
has a grad_norm spike at step 1200, a NaN loss at step 1210, a loss
drift from step 1500, and a lower throughput.

### Health of a single run

```python
health = (
    pb.Validate(data=metrics, tbl_name="run_4")
    .rows_distinct(columns_subset="step")
    .col_vals_increasing(columns="step")                  # order_by="step" on DuckDB/PySpark
    .col_vals_not_null(columns="loss")                    # catches NaN
    .col_vals_not_outlier(columns="grad_norm", window=20, k=10)
    .col_vals_between(columns="mem_gb", left=0, right=80)
    .interrogate()
)
```

### Like the reference runs, or the same numbers

```python
# Same code, different seeds: a band per step
.col_vals_within_runs(columns="loss", runs=["runs/run_1.parquet", "runs/run_2.parquet",
                      "runs/run_3.parquet"], keys="step")

# A change that should give the same numbers (refactor, same seed): a tight tolerance
.tbl_match(reference_run, keys="step", columns="loss", tolerance={"loss": {"rtol": 1e-4}})
```

`tbl_match()` also suits evals: `tbl_match(baseline_evals,
keys="benchmark", tolerance={"score": {"atol": 0.01}})`.

### Throughput against earlier runs

```python
validation = (
    pb.Validate(data=metrics, tbl_name="training_run", history="results/")
    .col_avg_eq(columns="tokens_per_sec", value=pb.anomaly(window=20))
    .interrogate()
)
pb.write_results(validation, filename="run_4", path="results/")
```

The history is found by `tbl_name=` (needed, and the same in every
run) and matched by the measure and column, not the comparison, so a
step that was `col_avg_eq(value=50_000, tol=0.1)` keeps its history
when it becomes `value=pb.anomaly()`.

### YAML and CI

```yaml
tbl: runs/latest.parquet
tbl_name: training_run
history: results/
steps:
  - col_vals_not_null:
      columns: loss
  - col_vals_not_outlier:
      columns: grad_norm
      window: 20
      k: 10
  - col_vals_within_runs:
      columns: loss
      runs: [runs/run_1.parquet, runs/run_2.parquet, runs/run_3.parquet]
      keys: step
  - col_avg_eq:
      columns: tokens_per_sec
      value: pb.anomaly(window=20)
```

```bash
pb run training_checks.yaml --data runs/run_4.parquet --write-results results/ --fail-on any
```

`--fail-on any` exits non-zero for any failing row or evaluation error;
none of this needs `--allow-python`. `to_yaml()` and `to_code()` write
`runs:` as the list of file paths; runs given as tables become
placeholders (`your_reference_run_1`, ...) to replace with paths.

## Gotchas

1. **Check the checks on good runs.** Validate a few runs that should
   pass and count their failing rows before enforcing a step in CI.
2. **`k=3` is for one column, not a long rolling series.** Use a large
   `k=` with `window=`.
3. **Three runs give a rough SD at one key.** The pooled default needs
   no widening; with `spread="key"`, set `atol=` or `rtol=` unless the
   runs are many.
4. **Missing values fail both steps** unless `na_pass=True`; a NaN loss
   fails `col_vals_not_null()` as well.
5. **Rows of Ibis and PySpark tables have no order:** give `order_by=`
   with `window=` (and to `col_vals_increasing()`).
6. **Segments don't split the runs.** To compare groups (several eval
   sets), add the group column to `keys=`.
