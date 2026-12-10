# Ablation.get\_tabular\_report()

Get a tabular report of the ablation's results.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/ablation.py#L5023-L5374)

```python
Ablation.get_tabular_report(
    metric=None,
    title=None,
    lang=None,
    locale=None,
)
```

The report has a row for each variant, with the rows it removed, the metric's mean and
standard deviation across the repeats, and its difference from the control (or from the
full table, if `control=None`). The difference is shown with its interval, as a bar
around zero (on the same scale for every variant), and with the verdict as a badge. The
variants of [`drop_all_but_each()`](Ablation.drop_all_but_each.md#pointblank.Ablation.drop_all_but_each) are in a
group of their own, showing what the left-out step's rows add to the other steps. So is
each sweep (from [`sweep_score()`](Ablation.sweep_score.md#pointblank.Ablation.sweep_score) or
[`sweep_step()`](Ablation.sweep_step.md#pointblank.Ablation.sweep_step)), and a plot of its curve at the
bottom shows the difference from the full table at each of its values, next to that of
removing as many random rows. The defects of [`inject()`](Ablation.inject.md#pointblank.Ablation.inject)
are shown in the same way, compared with the full table. The Shapley values of
[`shapley()`](Ablation.shapley.md#pointblank.Ablation.shapley) are in a group of their own, with each
step's share of the total effect. The header gives the metric for the full table and the
settings of the run, and notes at the bottom list the variants and steps that weren't
used.

## Parameters

::: {.definition-list}

* `metric: str | None = None`
  - The metric to show. By default, it's the one that verdicts are based on (named in
    `metric=` when the ablation was created). Verdicts are only shown for that metric.
* `title: str | None = None`
  - An optional title replacing the default.
* `lang: str | None = None`
  - The language of the report's text, as a two-letter language code (e.g., `"fr"` or
    `"de"`; see the `lang=` argument of [`Validate`](Validate.md#pointblank.Validate) for the
    languages). By default, the report is in the language of the validation. The names
    of the variants given in [`drop_steps()`](Ablation.drop_steps.md#pointblank.Ablation.drop_steps), the
    metrics, and the briefs of the steps are shown as they are.
* `locale: str | None = None`
  - The locale for the numbers in the report (e.g., `"de-CH"`), which sets the decimal
    mark and the thousands separator. By default, it's the locale of the validation (when
    the report is in the validation's language), or `lang=`.

:::

## Returns

::: {.definition-list}

* `GT`
  - A Great Tables object.

:::

## Examples

Here's an ablation of a table of temperature readings with missing values and with
readings that were recorded in tenths of a degree (so they're ten times too high). The
'model' estimates the average temperature, ignoring missing readings. The `evaluate()`
function returns two metrics: the error against the true average of `20`, which the
verdicts are based on, and the estimate itself.

```{.python .cell-code}
import pointblank as pb
import polars as pl

temps = [20 + (k * 37 % 11 - 5) * 0.6 for k in range(300)]
for k in range(0, 300, 25):
    temps[k] *= 10
for k in range(7, 300, 40):
    temps[k] = None
readings = pl.DataFrame({"temp": temps})

def evaluate(train, *, seed, variant):
    sample = train.drop_nulls().sample(fraction=1.0, with_replacement=True, seed=seed)
    estimate = sample["temp"].mean()
    return {"error": abs(estimate - 20), "estimate": estimate}

validation = (
    pb.Validate(data=readings)
    .col_vals_not_null(columns="temp")
    .col_vals_between(columns="temp", left=-10, right=45, na_pass=True)
    .interrogate()
)

ablation = (
    pb.Ablation(validation, evaluate=evaluate, metric="error", higher_is_better=False)
    .drop_each()
    .run()
)

ablation.get_tabular_report(title="Which checks matter for the temperature model?")
```

*\[Rich HTML output --- view on the documentation site\]*

Removing the readings in tenths (step 2) helps, while removing the missing readings
(step 1) makes no clear difference. The error doesn't say in which direction the model
was wrong, though. The report for the other metric does:

```{.python .cell-code}
ablation.get_tabular_report(metric="estimate")
```

*\[Rich HTML output --- view on the documentation site\]*

The readings in tenths pull the estimate up, to about 27 degrees, and removing them brings
it back to about 20. There are no verdicts in this report, since they're based on the
error. The report can also be in another language, with `lang=` (e.g., `lang="fr"`), and
use the number formats of another locale, with `locale=`.

## See Also

::: {.definition-list}

* [get\_effects()](Ablation.get_effects.md#pointblank.Ablation.get_effects)
  - Get the results of the ablation as a table.
* [annotate()](Ablation.annotate.md#pointblank.Ablation.annotate)
  - Add the results of the ablation to the validation, as notes.

:::
