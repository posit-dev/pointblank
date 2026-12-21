# Steps.col\_vals\_geo\_coverage()

Add a `col_vals_geo_coverage()` step to the collection.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/steps.py#L1658-L1704)

```python
Steps.col_vals_geo_coverage(
    columns,
    gap_width=0,
    match_vertices=True,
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
[`Validate.col_vals_geo_coverage()`](Validate.col_vals_geo_coverage.md#pointblank.Validate.col_vals_geo_coverage),
which checks whether the polygons of a column form a valid coverage, with no gap narrower
than `gap_width` (and, with `match_vertices=False`, whether or not their vertices match). It takes the same arguments as that method, so see its reference page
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
