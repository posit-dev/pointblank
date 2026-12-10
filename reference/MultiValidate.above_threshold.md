# MultiValidate.above\_threshold()

Determine if any run reached a threshold level.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/multivalidate.py#L2166-L2210)

```python
MultiValidate.above_threshold(level="warning")
```

## Parameters

::: {.definition-list}

* `level: str = "warning"`
  - The threshold level: `"warning"` (the default), `"error"`, or `"critical"`.

:::

## Returns

::: {.definition-list}

* `bool`
  - `True` if a step of any run reached the threshold level, `False` otherwise.

:::

## Raises

::: {.definition-list}

* `ValueError`
  - If `level=` isn't a threshold level.

:::

## Examples

Here, the second run reaches the warning level (one failing test unit), but not the error
level (two):

```{.python .cell-code}
import pointblank as pb
import polars as pl

multi = pb.MultiValidate(
    *[
        pb.Validate(data=pl.DataFrame({"a": a}), thresholds=(1, 2))
        .col_vals_gt(columns="a", value=0)
        .interrogate()
        for a in ([1, 2, 3], [4, -5, 6])
    ]
)

multi.above_threshold(level="warning"), multi.above_threshold(level="error")
```

```
(True, False)
```

A job that collects the results can use this to decide whether to stop or to alert
someone.
