# Steps.rows\_complete()

Add a `rows_complete()` step to the collection.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/steps.py#L1984-L2023)

```python
Steps.rows_complete(
    columns_subset=None,
    blank_is_null=False,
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
[`Validate.rows_complete()`](Validate.rows_complete.md#pointblank.Validate.rows_complete), which checks whether rows
are complete, with no missing values across all columns or a subset of them. It takes the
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
