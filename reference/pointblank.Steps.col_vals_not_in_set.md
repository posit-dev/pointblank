# Steps.col\_vals\_not\_in\_set()

Add a `col_vals_not_in_set()` step to the collection.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/steps.py#L698-L741)

```python
Steps.col_vals_not_in_set(
    columns,
    set,
    na_pass=False,
    missing=None,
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
[`Validate.col_vals_not_in_set()`](Validate.col_vals_not_in_set.md#pointblank.Validate.col_vals_not_in_set), which checks
whether column values avoid a set of disallowed values. It takes the same arguments as that
method, so see its reference page for what each one does. Nothing is checked when the step
is recorded: it runs when the collection is added to a validation with
[`Validate.add_steps()`](Validate.add_steps.md#pointblank.Validate.add_steps) and the validation is
interrogated.

## Returns

::: {.definition-list}

* `Steps`
  - This same [Steps](Steps.md#pointblank.Steps) object, with the new step added at the end, so that calls
    can be chained.

:::
