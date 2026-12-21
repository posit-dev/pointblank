# Steps.col\_vals\_geo\_noded()

Add a `col_vals_geo_noded()` step to the collection.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/steps.py#L1752-L1796)

```python
Steps.col_vals_geo_noded(
    columns,
    at="vertices",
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
[`Validate.col_vals_geo_noded()`](Validate.col_vals_geo_noded.md#pointblank.Validate.col_vals_geo_noded),
which checks whether the lines of a column meet each other only at their vertices (or,
with `at="ends"`, only at their ends). It takes the same arguments as that method, so
see its reference page for what each one does. Nothing is checked when the step is
recorded: it runs when the collection is added to a validation with
[`Validate.add_steps()`](Validate.add_steps.md#pointblank.Validate.add_steps) and the validation is
interrogated.

## Returns

::: {.definition-list}

* `Steps`
  - This same [Steps](Steps.md#pointblank.Steps) object, with the new step added at the end, so that calls
    can be chained.

:::
