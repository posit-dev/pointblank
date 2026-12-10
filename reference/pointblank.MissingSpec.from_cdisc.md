# MissingSpec.from\_cdisc()

Create a [MissingSpec](MissingSpec.md#pointblank.MissingSpec) for the standard HL7/CDISC null flavors (short alias).

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/missing.py#L569-L601)

```python
MissingSpec.from_cdisc(**kwargs)
```

This is a shorter name for
[`from_cdisc_null_flavors()`](pointblank.MissingSpec.from_cdisc_null_flavors.md), and it
takes the same keyword arguments (`null_is_missing=`, `null_reason=`, and
`description=`).

## Parameters

::: {.definition-list}

* `**kwargs: Any`
  - Keyword arguments passed on to [from\_cdisc\_null\_flavors()](pointblank.MissingSpec.from_cdisc_null_flavors.md).

:::

## Returns

::: {.definition-list}

* `MissingSpec`
  - A spec with the standard null flavor codes.

:::

## Examples

```{.python .cell-code}
import pointblank as pb

cdisc_missing = pb.MissingSpec.from_cdisc(null_reason="unknown")

cdisc_missing.reason_for(None)
```

```
'unknown'
```

Here nulls get the `"unknown"` reason rather than the default `"no_information"`, which
still places them in the `"unknown"` category.
