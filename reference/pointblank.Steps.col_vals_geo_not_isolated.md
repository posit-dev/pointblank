# Steps.col\_vals\_geo\_not\_isolated()

Add a `col_vals_geo_not_isolated()` step to the collection.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/steps.py#L1798-L1844)

```python
Steps.col_vals_geo_not_isolated(
    columns,
    max_distance,
    min_rows=1,
    format=None,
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

The step records a call to
[`Validate.col_vals_geo_not_isolated()`](Validate.col_vals_geo_not_isolated.md#pointblank.Validate.col_vals_geo_not_isolated),
which checks whether each point has at least `min_rows=` other rows within
`max_distance=` of it. It takes the same arguments as that method, so see its reference
page for what each one does. Nothing is checked when the step is recorded: it runs when
the collection is added to a validation with
[`Validate.add_steps()`](Validate.add_steps.md#pointblank.Validate.add_steps) and the validation is
interrogated.

## Returns

::: {.definition-list}

* `Steps`
  - This same [Steps](Steps.md#pointblank.Steps) object, with the new step added at the end, so that calls
    can be chained.

:::
