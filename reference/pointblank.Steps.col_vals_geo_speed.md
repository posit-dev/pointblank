# Steps.col\_vals\_geo\_speed()

Add a `col_vals_geo_speed()` step to the collection.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/steps.py#L1559-L1608)

```python
Steps.col_vals_geo_speed(
    columns,
    max_speed,
    order_by,
    by=None,
    units="km/h",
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
[`Validate.col_vals_geo_speed()`](Validate.col_vals_geo_speed.md#pointblank.Validate.col_vals_geo_speed), which checks
whether the points of each track move no faster than `max_speed`. It takes the same
arguments as that method, so see its reference page for what each one does. Nothing is
checked when the step is recorded: it runs when the collection is added to a validation
with [`Validate.add_steps()`](Validate.add_steps.md#pointblank.Validate.add_steps) and the validation is
interrogated.

## Returns

::: {.definition-list}

* `Steps`
  - This same [Steps](Steps.md#pointblank.Steps) object, with the new step added at the end, so that calls
    can be chained.

:::
