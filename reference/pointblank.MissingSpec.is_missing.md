# MissingSpec.is\_missing()

Check whether a value should be considered missing under this spec.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/missing.py#L342-L381)

```python
MissingSpec.is_missing(value)
```

This applies the same rule that validation methods use with `missing=`: a value is missing
if it's one of the declared sentinel values, if it's null and the spec treats nulls as
missing, or if it's a blank string and the spec treats blanks as missing.

## Parameters

::: {.definition-list}

* `value: Any`
  - A value from the data.

:::

## Returns

::: {.definition-list}

* `bool`
  - `True` if `value` is a declared sentinel value, if `value` is null (`None` or a float
    `NaN`) and `null_is_missing=True`, or if `value` is a blank string and
    `blank_is_missing=True`.

:::

## Examples

```{.python .cell-code}
import pointblank as pb

spec = pb.MissingSpec(reasons={-99: "not_asked"}, null_is_missing=False)

print(spec.is_missing(-99))
print(spec.is_missing(None))
print(spec.is_missing(42))
```

```
True
False
False
```

Only the sentinel `-99` counts as missing here. With `null_is_missing=False` a null
doesn't count either, so in a `col_vals_*()` method it would be handled by `na_pass=`
instead.
