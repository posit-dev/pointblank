# Steps.col\_vals\_within\_runs()

Add a `col_vals_within_runs()` step to the collection.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/steps.py#L891-L947)

```python
Steps.col_vals_within_runs(
    columns,
    runs,
    keys,
    method="zscore",
    k=None,
    spread=None,
    atol=0,
    rtol=0,
    min_runs=2,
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
[`Validate.col_vals_within_runs()`](Validate.col_vals_within_runs.md#pointblank.Validate.col_vals_within_runs), which
checks each value of a numeric column against the spread of several reference runs at
the same key. It takes the same arguments as that method, so see its reference page for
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
