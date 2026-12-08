# Validate.col_vals_within_runs()

Validate whether column values are within the spread of reference runs.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L11862-L12227)

``` python
Validate.col_vals_within_runs(
    columns,
    runs,
    keys,
    method="zscore",
    k=None,
    spread=None,
    atol=0,
    rtol=0,
    min_runs=2,
    na_pass=False,
    pre=None,
    segments=None,
    thresholds=None,
    actions=None,
    brief=None,
    active=True,
    dimension=None,
)
```

The `col_vals_within_runs()` validation method checks each value of a numeric column against the values of several reference runs at the same key. Two runs of the same training code don't give the same loss at each step (the data order, the seeds, and the kernels all add noise), and the noise isn't the same at every step: it's larger early in a run, when the loss is larger. So instead of one fixed tolerance, each key gets a band around the mean of the reference runs' values at that key (by default, plus or minus 5 standard deviations, with the standard deviation as a share of the mean, pooled from all the keys), and a value passes if it's in the band of its key. Each row is a test unit.

Use it to check that a change to training code (a new kernel, a refactor of the data loader, another precision) gives a run like the runs before it, step by step. For a change that should give the same numbers as one reference run, use [`tbl_match()`](../reference/Validate.tbl_match.md#pointblank.Validate.tbl_match) with a `tolerance=` instead.

## Parameters

`columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals`  
A single column or a list of columns to validate. Can also use [`col()`](../reference/col.md#pointblank.col) with column selectors to specify one or more columns. If multiple columns are supplied or resolved, there will be a separate validation step generated for each column. The columns must be numeric, and be in every run.

`runs: list[Any]`  
A list of at least two reference runs. Each can be a table (Polars, pandas, Ibis, or PySpark), a path to a CSV or Parquet file, a database connection string, or a function that returns one of these (called at interrogation). See *Reference Runs* below.

`keys: str | list[str]`  
The column (or list of columns) that aligns the rows of the table with the rows of the runs (e.g., `"step"`). The runs need these columns too, with one row for each key.

`method: Literal["zscore", "mad", "iqr", "range"] = "zscore"`  
How the band of each key is found from the runs' values (see *The Band* below): `"zscore"` (the default) is the mean plus or minus `k=` standard deviations, `"mad"` is the median plus or minus `k=` scaled median absolute deviations, `"iqr"` is the quartiles widened by `k=` interquartile ranges, and `"range"` is the lowest to the highest value, widened by `k=` times their difference.

`k: float | None = None`  
How wide the band is, in units of the method's spread. The default, `None`, is `5` with a pooled spread (see `spread=`), and otherwise `3` for `"zscore"` and `"mad"`, `1.5` for `"iqr"`, and `0` for `"range"`.

`spread: Literal["pooled", "key"] | None = None`  
Where the standard deviation of `"zscore"` comes from. `"pooled"` pools a single one from all the keys, as a share of each key's mean, so that it's a steady estimate even with 3 runs. `"key"` uses the values at each key alone. The default, `None`, is `"pooled"` for `"zscore"` and `"key"` for the other methods (whose spread is always found at each key). See *The Band* below.

`atol: float = 0`  
An absolute amount that widens each band on both sides (the default is `0`). Runs that give nearly the same values have a band that's nearly a single value, so a floor like this keeps float noise from failing a value.

`rtol: float = 0`  
A relative amount that widens each band on both sides, as a fraction of the band's center (the default is `0`). With `atol=`, the band is widened by `atol + rtol * |center|`, as in `tbl_match()`.

`min_runs: int = 2`  
The number of reference values that a key needs to have a band (the default is `2`, and it can't be more than the number of runs). A row whose key has fewer (e.g., a step that only one run logged) has no band and fails, and the report's note says how many rows did.

`na_pass: bool = False`  
Should any encountered None, NA, or Null values be considered as passing test units? By default, this is `False`. Set to `True` to pass test units with missing values. A `NaN` in a float column also counts as missing on every backend.

`pre: Callable | None = None`  
An optional preprocessing function or lambda to apply to the data table during interrogation. This function should take a table as input and return a modified table. It's applied to each reference run too, so that a column it adds can be checked.

`segments: SegmentSpec | None = None`  
An optional directive on segmentation, which serves to split a validation step into multiple (one step per segment). Can be a single column name, a tuple that specifies a column name and its corresponding values to segment on, or a combination of both (provided as a list). Only the rows of the table are split: the bands come from the whole runs, so to compare groups (e.g., several eval sets), add their column to `keys=` as well.

`thresholds: int | float | bool | tuple | dict | Thresholds | None = None`  
Set threshold failure levels for reporting and reacting to exceedences of the levels. The thresholds are set at the step level and will override any global thresholds set in `Validate(thresholds=...)`. The default is `None`, which means that no thresholds will be set locally and global thresholds (if any) will take effect.

`actions: Actions | None = None`  
Optional actions to take when the validation step meets or exceeds any set threshold levels. If provided, the [`Actions`](../reference/Actions.md#pointblank.Actions) class should be used to define the actions.

`brief: str | bool | None = None`  
An optional brief description of the validation step that will be displayed in the reporting table. You can use the templating elements like `"{step}"` to insert the step number, or `"{auto}"` to include an automatically generated brief. If `True` the entire brief will be automatically generated. If `None` (the default) then there won't be a brief.

`active: bool | Callable = True`  
A boolean value or callable that determines whether the validation step should be active. Using `False` will make the validation step inactive (still reporting its presence and keeping indexes for the steps unchanged). A callable can also be provided; it will receive the data table as its single argument and must return a boolean value. The callable is evaluated *before* any `pre=` processing.

`dimension: str | None = None`  
An optional data quality dimension to categorize this validation step for health scoring. One of `"completeness"`, `"validity"`, `"uniqueness"`, `"consistency"`, `"timeliness"`, or `"volume"` (or any custom string). If `None` (the default), the dimension is `"consistency"`. This label appears in the validation report and feeds the overall and per-dimension health scores.

## Returns

`Validate`  
The [Validate](../reference/Validate.md#pointblank.Validate) object with the added validation step.

## Raises

`ValueError`  
If `runs=` isn't a list of at least two runs, if `keys=` isn't a column name or a list of them, if `method=` isn't one of `"zscore"`, `"mad"`, `"iqr"`, or `"range"`, if `spread=` isn't `"pooled"`, `"key"`, or `None` (or is `"pooled"` with another method than `"zscore"`), if `k=`, `atol=`, or `rtol=` is negative (or `k=` is 0 for a method other than `"range"`), or if `min_runs=` isn't a whole number from 2 to the number of runs.

## The Band

For each key, the band is found from the non-missing values of the runs at that key (one for each run that has the key). By default (`method="zscore"` with `spread="pooled"`), it's their mean plus or minus `k=5` standard deviations, with one standard deviation for all the keys: that of each key's values as a share of their mean, pooled from all the keys that have a band (and a mean other than 0). The noise of a metric like the loss is usually about the same share of its value throughout a run, so this standard deviation is found from hundreds of values rather than from 3, and it's steady even with a few runs. Each band is also widened by a factor of `sqrt(1 + 1/n)`, for the `n` values at its key, since their mean is only an estimate of the center. Then only about 1 in a million values of a run just like the reference runs falls outside its band, so even a run of hundreds of rows almost never has one, while a value that drifts by more than about 6 standard deviations fails at every key.

With `spread="key"`, each band is found from the values at its key alone, with the methods of [`anomaly()`](../reference/anomaly.md#pointblank.anomaly):

- `"zscore"`: the mean of the values, plus or minus `k=` sample standard deviations (by default, `k=3`).
- `"mad"`: the median, plus or minus `k=` times the median absolute deviation (scaled by 1.4826, so that it estimates the standard deviation of normally distributed values). It suits a larger number of runs, some of which may be off.
- `"iqr"`: from the first quartile minus `k=` interquartile ranges to the third quartile plus `k=` interquartile ranges.
- `"range"`: from the lowest to the highest value, widened by `k=` times their difference (by default, `k=0`). A value passes if it's no further out than the runs went.

Each band is then widened on both sides by `atol + rtol * |center|` (the center is the mean for `"zscore"` and `"range"`, and the median otherwise). The bands are aggregates on the backend of the table: the runs are stacked, grouped by the keys, and joined to the table, so nothing is collected (unless a run is on another backend; see below). A backend that can't find a statistic of the method (like SQLite with the median) has the runs' keys and values collected, and the bands found in Python.

The pooled spread needs the noise to be about the same share of the value at every key. When the noise is the same amount instead (for a loss falling from 4 to 1.2, say), the band is too narrow where the values are small, and about 1 in 50,000 values of a good run falls outside it. For a metric that's near 0 at some keys (whose band is then nearly 0), use `spread="key"` with an `atol=`.

With `spread="key"` and few runs, the spread of the runs at a key is itself uncertain, and at some keys the runs are close by chance, so the band is too narrow. With 3 runs and `"zscore"` (`k=3`), about 1 in 8 values of a run just like the reference runs falls outside its band (1 in 20 with 5 runs; with `"range"` and no widening, half of them do with 3 runs). A floor of about twice the run-to-run noise, with `atol=` (or with `rtol=` when the noise grows with the value), brings this under 1 in 200 (`"range"` needs about three times the noise). A run of hundreds of rows still often has a value outside its band then, so for a run that should have none, a floor of about four times the noise is safer. With any settings, it's worth trying them on a few runs that should pass.

## Reference Runs

A run given as a file path or a connection string is read at interrogation, as [`tbl_match()`](../reference/Validate.tbl_match.md#pointblank.Validate.tbl_match) reads its comparison table, and a function is called then. `pre=` is applied to each run as it is to the table. A run on another backend than the table (e.g., Polars runs for a DuckDB table), or in another database, has its keys and values collected and made again on the table's backend.

Each run needs the column and the `keys=` columns, and one row for each key (a key given twice would count that run twice). A run that doesn't meet this, or can't be read, gives the step an evaluation error. A row of the table with a missing key has no band, and fails.

## Examples

For the examples here, we'll use the `"training_runs"` dataset: the metrics of four runs of a training job, logged every 10 steps for 2,000 steps. The first three runs are the reference runs, and the fourth is the run to check:

``` python
import pointblank as pb
import polars as pl

training_runs = pb.load_dataset(dataset="training_runs")

runs = [training_runs.filter(pl.col("run") == f"run_{i}") for i in (1, 2, 3)]
run_4 = training_runs.filter(pl.col("run") == "run_4")

pb.preview(run_4)
```

|  | run *String* | step *Int64* | loss *Float64* | grad_norm *Float64* | tokens_per_sec *Float64* | mem_gb *Float64* |
|----|----|----|----|----|----|----|
| 1 | run_4 | 10 | 4.115172758091887 | 0.9159528968181111 | 45443.55626109666 | 61.77547915825976 |
| 2 | run_4 | 20 | 4.050855275745826 | 1.074413969103626 | 46780.695918530495 | 61.500606757395595 |
| 3 | run_4 | 30 | 4.009738443297077 | 1.1747949473337163 | 46305.09796960385 | 60.649806810772425 |
| 4 | run_4 | 40 | 3.9248332218838233 | 0.8509087393821871 | 46612.64281122834 | 61.29710643768141 |
| 5 | run_4 | 50 | 3.8222296643992 | 1.1245983281043694 | 45632.73661052031 | 61.19183803254988 |
| 196 | run_4 | 1960 | 1.3311716452938698 | 1.0168101130776388 | 45505.32762424147 | 60.62236488738314 |
| 197 | run_4 | 1970 | 1.3425511314013014 | 0.968899307319778 | 46064.6094131665 | 61.138495283455036 |
| 198 | run_4 | 1980 | 1.34563789909497 | 1.0334446988001145 | 45590.43882017094 | 61.24202940614535 |
| 199 | run_4 | 1990 | 1.3430525908182336 | 0.9975232894106213 | 47076.39962629502 | 60.69525143296838 |
| 200 | run_4 | 2000 | 1.3419907416834185 | 0.9246171630085136 | 45752.366653063895 | 61.294403177923215 |

Let's check that the loss of `run_4` is within the spread of the reference runs at each step:

``` python
validation = (
    pb.Validate(data=run_4)
    .col_vals_within_runs(columns="loss", runs=runs, keys="step")
    .interrogate()
)

validation
```

[TABLE]

Of the 200 rows, 41 fail: the NaN loss at step 1210 (a missing value fails, unless `na_pass=True`), and 40 rows from step 1590 on, where the loss drifts up. The note of the step says how the bands were found: the standard deviation of the runs is 0.38% of their mean, pooled from all 200 steps, so each band is the mean plus or minus about 2.2% of it. From step 1620 on, where the loss is 2.5% or more above the mean of the runs, every row fails.

With `spread="key"`, each band uses the standard deviation of the three losses at its step alone (and the default `k=` is then 3):

``` python
validation = (
    pb.Validate(data=run_4)
    .col_vals_within_runs(columns="loss", runs=runs, keys="step", spread="key")
    .interrogate()
)

validation
```

[TABLE]

Now 68 rows fail, and 21 of them are before step 1500, where `run_4` is just like the reference runs. Three values give a rough standard deviation, and at some steps they're close together by chance, so those bands are too narrow. For a band from each key's values alone, widen it with `atol=` or `rtol=` (here, `rtol=0.015` leaves just the NaN loss and the drift failing).

## See Also

[tbl_match()](../reference/Validate.tbl_match.md#pointblank.Validate.tbl_match)  
Check that a table matches a comparison table, row by row.

[col_vals_not_outlier()](../reference/Validate.col_vals_not_outlier.md#pointblank.Validate.col_vals_not_outlier)  
Check that column values aren't outliers.

[anomaly()](../reference/anomaly.md#pointblank.anomaly)  
Check a measure of the table against the normal range of earlier runs.
