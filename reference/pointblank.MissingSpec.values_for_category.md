# MissingSpec.values\_for\_category()

Get all sentinel values whose reason falls in a given category.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/missing.py#L416-L451)

```python
MissingSpec.values_for_category(category)
```

## Parameters

::: {.definition-list}

* `category: str`
  - A category name defined in `categories`.

:::

## Returns

::: {.definition-list}

* `list`
  - All sentinel values whose reason label is in the given category. Returns an empty
    list if `categories` is `None` or the category is undefined.

:::

## Examples

```{.python .cell-code}
import pointblank as pb

spec = pb.MissingSpec(
    reasons={-99: "not_asked", -98: "refused", -97: "dont_know"},
    categories={"item_nonresponse": ["refused", "dont_know"]},
)

print(spec.values_for_category("item_nonresponse"))
print(spec.values_for_category("design"))
```

```
[-98, -97]
[]
```

The `"item_nonresponse"` category covers the `"refused"` and `"dont_know"` reasons, so its
values are `-98` and `-97`. The `"design"` category isn't defined, and the result is an
empty list rather than an error, so check the category name if you get no values back.
