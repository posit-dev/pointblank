# Steps.col\_vals\_geo\_valid()

Add a `col_vals_geo_valid()` step to the collection.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/steps.py#L1320-L1371)

```python
Steps.col_vals_geo_valid(
    columns,
    allow_empty=False,
    allow_null_island=False,
    allow_antimeridian_jump=False,
    orientation=None,
    crs_area=False,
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
[`Validate.col_vals_geo_valid()`](Validate.col_vals_geo_valid.md#pointblank.Validate.col_vals_geo_valid), which checks whether each geometry (or
point) is valid. It takes the same arguments as that method, so see its reference page for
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
