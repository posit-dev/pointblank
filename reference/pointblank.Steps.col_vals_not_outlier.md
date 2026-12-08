# Steps.col_vals_not_outlier()

Add a `col_vals_not_outlier()` step to the collection.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/steps.py#L841-L889)

``` python
Steps.col_vals_not_outlier(
    columns,
    method="mad",
    k=None,
    window=None,
    order_by=None,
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

The step records a call to [`Validate.col_vals_not_outlier()`](../reference/Validate.col_vals_not_outlier.md#pointblank.Validate.col_vals_not_outlier), which checks that the values of a numeric column aren't outliers (far from the rest of the column, or from the values just before them). It takes the same arguments as that method, so see its reference page for what each one does. Nothing is checked when the step is recorded: it runs when the collection is added to a validation with [`Validate.add_steps()`](../reference/Validate.add_steps.md#pointblank.Validate.add_steps) and the validation is interrogated.

## Returns

`Steps`  
This same [Steps](../reference/Steps.md#pointblank.Steps) object, with the new step added at the end, so that calls can be chained.
