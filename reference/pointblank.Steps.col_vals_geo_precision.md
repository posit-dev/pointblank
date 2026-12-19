# Steps.col\_vals\_geo\_precision()

Add a `col_vals_geo_precision()` step to the collection.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/steps.py#L1467-L1510)

```python
Steps.col_vals_geo_precision(
    columns,
    min_decimals,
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
[`Validate.col_vals_geo_precision()`](Validate.col_vals_geo_precision.md#pointblank.Validate.col_vals_geo_precision), which checks whether each location has a coordinate with
at least `min_decimals` decimals. It takes the same arguments as that method, so see its reference page
for what each one does. Nothing is checked when the step is recorded: it runs when the
collection is added to a validation with
[`Validate.add_steps()`](Validate.add_steps.md#pointblank.Validate.add_steps) and the validation is
interrogated.

## Returns

::: {.definition-list}

* `Steps`
  - This same [Steps](Steps.md#pointblank.Steps) object, with the new step added at the end, so that calls
    can be chained.

:::
