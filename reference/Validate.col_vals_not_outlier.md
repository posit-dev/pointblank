# Validate.col_vals_not_outlier()

Validate whether column values aren't outliers.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L11652-L11925)

``` python
Validate.col_vals_not_outlier(
    columns,
    method="mad",
    k=None,
    window=None,
    order_by=None,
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

The `col_vals_not_outlier()` validation method checks that each value of a numeric column is in the normal range of the column's values: a value far from the rest (a spike in the gradient norm of a training run, a reading from a broken sensor, an amount typed with too many zeros) fails. The normal range isn't given; it's found from the values themselves, with the same methods as [`anomaly()`](../reference/anomaly.md#pointblank.anomaly) (the median and the median absolute deviation by default). With `window=`, each value is compared with the values just before it instead, which suits a column that drifts or trends, like the loss of a training run. Each row is a test unit.

## Parameters

`columns: str | list[str] | Column | ColumnSelector | ColumnSelectorNarwhals`  
A single column or a list of columns to validate. Can also use [`col()`](../reference/col.md#pointblank.col) with column selectors to specify one or more columns. If multiple columns are supplied or resolved, there will be a separate validation step generated for each column. The columns must be numeric.

`method: Literal["mad", "iqr", "zscore"] = "mad"`  
How the normal range is found (see *The Normal Range* below): `"mad"` (the default) is the median plus or minus `k=` scaled median absolute deviations, `"iqr"` is the quartiles widened by `k=` interquartile ranges, and `"zscore"` is the mean plus or minus `k=` standard deviations.

`k: float | None = None`  
How wide the normal range is, in units of the method's spread. The default, `None`, is `3` for `"mad"` and `"zscore"` and `1.5` for `"iqr"`. A larger `k=` flags fewer values.

`window: int | None = None`  
The number of values that each value is compared with. The default, `None`, compares every value with the normal range of the whole column (in the segment, after `pre=`). With a number (of at least 2), each value is compared with the normal range of the `window=` non-missing values before it (see *Rolling Windows* below).

`order_by: str | list[str] | None = None`  
The column (or list of columns) that puts the rows in order for `window=`, in ascending order. If `None` (the default), the table's own row order is used. Tables without an inherent row order (e.g., Ibis tables or PySpark DataFrames) need `order_by=` with `window=`. It isn't used without `window=`.

`na_pass: bool = False`  
Should any encountered None, NA, or Null values be considered as passing test units? By default, this is `False`. Set to `True` to pass test units with missing values. A `NaN` in a float column also counts as missing on every backend.

`pre: Callable | None = None`  
An optional preprocessing function or lambda to apply to the data table during interrogation. This function should take a table as input and return a modified table.

`segments: SegmentSpec | None = None`  
An optional directive on segmentation, which serves to split a validation step into multiple (one step per segment). Can be a single column name, a tuple that specifies a column name and its corresponding values to segment on, or a combination of both (provided as a list). The normal range is found in each segment.

`thresholds: int | float | bool | tuple | dict | Thresholds | None = None`  
Set threshold failure levels for reporting and reacting to exceedences of the levels. The thresholds are set at the step level and will override any global thresholds set in `Validate(thresholds=...)`. The default is `None`, which means that no thresholds will be set locally and global thresholds (if any) will take effect.

`actions: Actions | None = None`  
Optional actions to take when the validation step meets or exceeds any set threshold levels. If provided, the [`Actions`](../reference/Actions.md#pointblank.Actions) class should be used to define the actions.

`brief: str | bool | None = None`  
An optional brief description of the validation step that will be displayed in the reporting table. You can use the templating elements like `"{step}"` to insert the step number, or `"{auto}"` to include an automatically generated brief. If `True` the entire brief will be automatically generated. If `None` (the default) then there won't be a brief.

`active: bool | Callable = True`  
A boolean value or callable that determines whether the validation step should be active. Using `False` will make the validation step inactive (still reporting its presence and keeping indexes for the steps unchanged). A callable can also be provided; it will receive the data table as its single argument and must return a boolean value. The callable is evaluated *before* any `pre=` processing.

`dimension: str | None = None`  
An optional data quality dimension to categorize this validation step for health scoring. One of `"completeness"`, `"validity"`, `"uniqueness"`, `"consistency"`, `"timeliness"`, or `"volume"` (or any custom string). If `None` (the default), the dimension is `"validity"`. This label appears in the validation report and feeds the overall and per-dimension health scores.

## Returns

`Validate`  
The [Validate](../reference/Validate.md#pointblank.Validate) object with the added validation step.

## Raises

`ValueError`  
If `method=` isn't one of `"mad"`, `"iqr"`, or `"zscore"`, if `k=` isn't a positive number, if `window=` isn't a whole number of at least 2, or if `order_by=` isn't a column name or a list of them.

## The Normal Range

The three methods are those of [`anomaly()`](../reference/anomaly.md#pointblank.anomaly), so a flagged value is explained in the same way:

- `"mad"`: the median of the values, plus or minus `k=` times their median absolute deviation (MAD, the median of the distances from the median), scaled by 1.4826 so that it estimates the standard deviation of normally distributed values. A few outliers hardly move the median and the MAD, so this is the default.
- `"iqr"`: from the first quartile minus `k=` interquartile ranges (IQR, the third quartile minus the first) to the third quartile plus `k=` IQRs (the fences of a box plot).
- `"zscore"`: the mean of the values, plus or minus `k=` sample standard deviations. The outliers themselves move the mean and widen the standard deviation, so a large outlier can hide a smaller one.

The missing values (null or NaN) aren't used to find the range. When more than half of the values are the same, the spread is 0 with `"mad"` (and with `"iqr"` when more than half of the values are between the quartiles and equal), and the range is that one value, so every other value fails. For a column like that (e.g., a learning rate that's constant for most of a run), use `method="zscore"`, whose spread is only 0 when all the values are the same.

Without `window=`, the statistics are aggregates on the table's backend, so nothing is collected (a backend that can't find one, like SQLite with the median, has the column collected and the statistics found in Python). The report's note gives the center and the bounds of the range.

## Rolling Windows

With `window=n`, each value is compared with the normal range of the `n` non-missing values before it, in the order of `order_by=` (or the table's row order). The value itself isn't in its window, so a single spike can't widen the range that should catch it. The first `n` values have fewer than `n` values before them, so they pass, and the report's note says how many rows did.

A small window gives a rough estimate of the spread, and a long series is checked once for each row, so some values of plain noise fail with the default `k=`: with `window=20` and `"mad"`, about 1 in 50 values of normally distributed noise (1 in 120 with `"zscore"`). With `k=5`, it's about 1 in 800, but a series of hundreds of rows still often has one. A spike is usually many times the spread, so to catch spikes in a long series without failing on its noise, use a larger `k=` (like 10), or set `thresholds=` that allow a few failing rows.

The order columns and the column are collected and the ranges are found in Python, then joined back to the table by the order columns. So the `order_by=` columns must have no missing values and no ties (two rows with the same values of them), or the step has an evaluation error.

## Examples

For the examples here, we'll use the metrics of a training run that went wrong, the fourth run of the `"training_runs"` dataset, with a row for every 10 steps:

``` python
import pointblank as pb
import polars as pl

run_4 = pb.load_dataset(dataset="training_runs").filter(pl.col("run") == "run_4")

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

Let's check that no gradient norm is an outlier, by the median and the MAD of the column:

``` python
validation = (
    pb.Validate(data=run_4)
    .col_vals_not_outlier(columns="grad_norm")
    .interrogate()
)

validation
```

[TABLE]

The note below the report gives the normal range: about 0.69 to 1.30. Two rows fail: the spike to 25 at step 1200, and a gradient norm of 1.32 at step 670, which is just noise. With the default `k=3`, a value of normally distributed noise is outside the range about once in 370 values, so a column of hundreds of them often has one.

Comparing each value with the values before it gives a range that moves with the run, which matters for metrics that trend. Here, each gradient norm is compared with the 20 values before it, with a larger `k=` so that only a value many times the usual spread fails:

``` python
validation = (
    pb.Validate(data=run_4)
    .col_vals_not_outlier(columns="grad_norm", window=20, k=10, order_by="step")
    .interrogate()
)

validation
```

[TABLE]

Only the spike at step 1200 fails now. The first 20 rows have no 20 values before them, so they pass, and the note says so.

## See Also

[anomaly()](../reference/anomaly.md#pointblank.anomaly)  
Check a measure of the table against the normal range of earlier runs.

[col_vals_within_runs()](../reference/Validate.col_vals_within_runs.md#pointblank.Validate.col_vals_within_runs)  
Check values against the spread of reference runs at each key.
