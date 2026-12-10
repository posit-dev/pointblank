# MultiValidate.all\_passed()

Determine if every step of every run passed.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/multivalidate.py#L2130-L2164)

```python
MultiValidate.all_passed()
```

A run passes when [`Validate.all_passed()`](Validate.all_passed.md#pointblank.Validate.all_passed) is `True`
for it: every active step was evaluated and had no failing test units. Thresholds don't
affect this; for a verdict based on threshold levels, use
[`above_threshold()`](MultiValidate.above_threshold.md#pointblank.MultiValidate.above_threshold).

## Returns

::: {.definition-list}

* `bool`
  - `True` if every run passed (or if there are no runs), `False` otherwise.

:::

## Examples

Of these two runs, the second has a failing test unit:

```{.python .cell-code}
import pointblank as pb
import polars as pl

multi = pb.MultiValidate(
    *[
        pb.Validate(data=pl.DataFrame({"a": a})).col_vals_gt(columns="a", value=0).interrogate()
        for a in ([1, 2, 3], [4, -5, 6])
    ]
)

multi.all_passed()
```

```
False
```

So the set as a whole doesn't pass.
