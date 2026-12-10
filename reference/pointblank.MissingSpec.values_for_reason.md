# MissingSpec.values\_for\_reason()

Get all sentinel values that correspond to a given reason.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/missing.py#L383-L414)

```python
MissingSpec.values_for_reason(reason)
```

## Parameters

::: {.definition-list}

* `reason: str`
  - A reason label.

:::

## Returns

::: {.definition-list}

* `list`
  - All sentinel values mapped to `reason`, or an empty list if no sentinel value has that
    reason. Nulls and blank strings are never included, even when `reason` is the spec's
    `null_reason` or `blank_reason`.

:::

## Examples

```{.python .cell-code}
import pointblank as pb

spec = pb.MissingSpec(
    reasons={".": "system_missing", "._": "system_missing", ".R": "refused"}
)

spec.values_for_reason("system_missing")
```

```
['.', '._']
```

Both SAS-style codes for system missing values are returned. This is the reverse of
[`reason_for()`](pointblank.MissingSpec.reason_for.md), which goes from a value to its
reason.
