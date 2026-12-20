# Steps.col\_geo\_crs\_match()

Add a `col_geo_crs_match()` step to the collection.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/steps.py#L1656-L1695)

```python
Steps.col_geo_crs_match(
    columns,
    crs,
    exact=False,
    pre=None,
    thresholds=None,
    actions=None,
    brief=None,
    active=True,
    dimension=None,
)
```

The step records a call to
[`Validate.col_geo_crs_match()`](Validate.col_geo_crs_match.md#pointblank.Validate.col_geo_crs_match), which checks whether the CRS of a
geometry column is the expected one. It takes the same arguments as that method, so see
its reference page for what each one does. Nothing is checked when the step is recorded:
it runs when the collection is added to a validation with
[`Validate.add_steps()`](Validate.add_steps.md#pointblank.Validate.add_steps) and the validation is
interrogated.

## Returns

::: {.definition-list}

* `Steps`
  - This same [Steps](Steps.md#pointblank.Steps) object, with the new step added at the end, so that calls
    can be chained.

:::
