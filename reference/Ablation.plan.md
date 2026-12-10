# Ablation.plan()

Show the versions of the table that the ablation will evaluate.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/ablation.py#L2989-L3158)

```python
Ablation.plan(
    lang=None,
    locale=None,
)
```

The plan is a dry run: it finds the rows that each variant removes, without evaluating
anything. It lists the full table, each variant, and each control, with the number and
share of rows they remove, and gives the number of evaluations that
[`run()`](Ablation.run.md#pointblank.Ablation.run) will make in its header. Variants that won't be used
(e.g., because they remove no rows) are listed in the notes at the bottom.

## Parameters

::: {.definition-list}

* `lang: str | None = None`
  - The language of the plan's text, as a two-letter language code (e.g., `"fr"` or
    `"de"`; see the `lang=` argument of [`Validate`](Validate.md#pointblank.Validate) for the
    languages). By default, the plan is in the language of the validation.
* `locale: str | None = None`
  - The locale for the numbers in the plan (e.g., `"de-CH"`), which sets the decimal mark
    and the thousands separator. By default, it's the locale of the validation (when the
    plan is in the validation's language), or `lang=`.

:::

## Returns

::: {.definition-list}

* `GT`
  - A Great Tables object.

:::

## Examples

Here's an ablation of a table of temperature readings, checked for missing values and for
values out of range, and also for duplicate readings (there are none).

```{.python .cell-code}
import pointblank as pb
import polars as pl

temps = [20 + (k * 37 % 11 - 5) * 0.6 for k in range(300)]
for k in range(0, 300, 25):
    temps[k] *= 10
for k in range(7, 300, 40):
    temps[k] = None
readings = pl.DataFrame({"id": range(300), "temp": temps})

def evaluate(train, *, seed, variant):
    sample = train.drop_nulls().sample(fraction=1.0, with_replacement=True, seed=seed)
    return abs(sample["temp"].mean() - 20)

validation = (
    pb.Validate(data=readings)
    .col_vals_not_null(columns="temp")
    .col_vals_between(columns="temp", left=-10, right=45, na_pass=True)
    .rows_distinct(columns_subset="id")
    .interrogate()
)

ablation = pb.Ablation(
    validation, evaluate=evaluate, metric="error", higher_is_better=False, repeats=10
).drop_each()

ablation.plan()
```

*\[Rich HTML output --- view on the documentation site\]*

No row failed step 3, so it has no variant, as the note says. With 10 repeats of the full
table, two variants, and two controls, the run will make 50 evaluations.

## See Also

::: {.definition-list}

* [run()](Ablation.run.md#pointblank.Ablation.run)
  - Evaluate the full table, each variant, and each control.

:::
