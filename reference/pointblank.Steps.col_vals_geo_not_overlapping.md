# Steps.col\_vals\_geo\_not\_overlapping()

Add a `col_vals_geo_not_overlapping()` step to the collection.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/steps.py#L1612-L1656)

```python
Steps.col_vals_geo_not_overlapping(
    columns,
    max_overlap=0,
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
[`Validate.col_vals_geo_not_overlapping()`](Validate.col_vals_geo_not_overlapping.md#pointblank.Validate.col_vals_geo_not_overlapping),
which checks whether the polygon of each row overlaps that of another row by more than
`max_overlap`. It takes the same arguments as that method, so see its reference page for
what each one does. Nothing is checked when the step is recorded: it runs when the
collection is added to a validation with
[`Validate.add_steps()`](Validate.add_steps.md#pointblank.Validate.add_steps) and the validation is
interrogated.

## Returns

::: {.definition-list}

* `Steps`
  - This same [Steps](Steps.md#pointblank.Steps) object, with the new step added at the end, so that calls
    can be chained.

:::
