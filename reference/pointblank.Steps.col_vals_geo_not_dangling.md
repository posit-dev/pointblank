# Steps.col\_vals\_geo\_not\_dangling()

Add a `col_vals_geo_not_dangling()` step to the collection.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/steps.py#L1704-L1748)

```python
Steps.col_vals_geo_not_dangling(
    columns,
    tolerance,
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
[`Validate.col_vals_geo_not_dangling()`](Validate.col_vals_geo_not_dangling.md#pointblank.Validate.col_vals_geo_not_dangling),
which checks whether any line of a column has a dangling end: an end within `tolerance`
of a line that it doesn't touch. It takes the same arguments as that method, so see its
reference page for what each one does. Nothing is checked when the step is recorded: it
runs when the collection is added to a validation with
[`Validate.add_steps()`](Validate.add_steps.md#pointblank.Validate.add_steps) and the validation is
interrogated.

## Returns

::: {.definition-list}

* `Steps`
  - This same [Steps](Steps.md#pointblank.Steps) object, with the new step added at the end, so that calls
    can be chained.

:::
