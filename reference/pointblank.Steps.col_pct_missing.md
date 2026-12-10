# Steps.col\_pct\_missing()

Add a `col_pct_missing()` step to the collection.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/steps.py#L1716-L1757)

```python
Steps.col_pct_missing(
    columns,
    missing,
    max_pct,
    reason=None,
    category=None,
    thresholds=None,
    actions=None,
    brief=None,
    active=True,
    dimension=None,
)
```

The step records a call to
[`Validate.col_pct_missing()`](Validate.col_pct_missing.md#pointblank.Validate.col_pct_missing), which checks whether
the percentage of structured missing values in a column stays within a limit. It takes the
same arguments as that method, so see its reference page for what each one does. Nothing is
checked when the step is recorded: it runs when the collection is added to a validation with
[`Validate.add_steps()`](Validate.add_steps.md#pointblank.Validate.add_steps) and the validation is
interrogated.

## Returns

::: {.definition-list}

* `Steps`
  - This same [Steps](Steps.md#pointblank.Steps) object, with the new step added at the end, so that calls
    can be chained.

:::
