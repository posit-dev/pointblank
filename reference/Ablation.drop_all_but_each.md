# Ablation.drop\_all\_but\_each()

Add a variant for each step, removing the rows that failed every other step.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/ablation.py#L1277-L1392)

```python
Ablation.drop_all_but_each(steps=None)
```

The variants of [`drop_each()`](Ablation.drop_each.md#pointblank.Ablation.drop_each) say whether each check
helps on its own. This strategy asks a different question: 'does this check add anything,
once the other checks have been applied?' Two checks can find mostly the same rows, so
that each helps on its own but either one makes the other redundant. Each variant leaves
out one step: it removes the rows that failed any of the other steps, and is compared with
the variant that removes the rows of every step (which this method adds too, as with
[`drop_all()`](Ablation.drop_all.md#pointblank.Ablation.drop_all)).

## Parameters

::: {.definition-list}

* `steps: list[int] | None = None`
  - The step numbers to use (at least two). By default, every row-level step that the
    ablation can use is included.

:::

## Returns

::: {.definition-list}

* `Ablation`
  - The [Ablation](Ablation.md#pointblank.Ablation) object, with the variants added.

:::

## Details

The effect of a left-out step is what its rows add on top of the other steps: the
difference between removing the rows of every step and removing the rows of the other
steps (`delta_added` in [`get_effects()`](Ablation.get_effects.md#pointblank.Ablation.get_effects)). Removing
the step's rows also means removing more rows, so with a control (the default), the
comparison is with removing the rows of the other steps plus as many random rows as the
step adds. Each variant has a control of its own for that.

The verdict is `"helps"` or `"hurts"` when the step's rows make a clear difference on top
of the others. When they don't, but the step's rows help on their own (its variant from
[drop\_each()](Ablation.drop_each.md#pointblank.Ablation.drop_each) helps), the verdict is `"redundant"`: the other steps already remove what
matters. So it's best to use this strategy together with [drop\_each()](Ablation.drop_each.md#pointblank.Ablation.drop_each).

A variant that removes the same rows as another version of the table (e.g., when every
row the step failed also failed another step) isn't evaluated again, and the results of
that version are used.

## Examples

Here's a table of temperature readings where some readings were recorded in tenths of a
degree, so they're ten times too high. Step 1 finds all of them, while step 2 has a looser
limit and only finds the highest ones.

```{.python .cell-code}
import pointblank as pb
import polars as pl

temps = [20 + (k * 37 % 11 - 5) * 0.6 for k in range(300)]
for k in range(0, 300, 25):
    temps[k] *= 10
readings = pl.DataFrame({"temp": temps})

def evaluate(train, *, seed):
    sample = train.sample(fraction=1.0, with_replacement=True, seed=seed)
    return abs(sample["temp"].mean() - 20)

validation = (
    pb.Validate(data=readings)
    .col_vals_between(columns="temp", left=-10, right=45)
    .col_vals_lt(columns="temp", value=200)
    .interrogate()
)

ablation = (
    pb.Ablation(validation, evaluate=evaluate, metric="error", higher_is_better=False)
    .drop_each()
    .drop_all_but_each()
    .run()
)

ablation
```

*\[Rich HTML output --- view on the documentation site\]*

Both steps help on their own. On top of step 2, step 1 still helps, since it removes the
bad readings that step 2 misses. But step 2 is redundant: every row it finds also fails
step 1, so leaving it out removes the same rows as using both steps.

## See Also

::: {.definition-list}

* [drop\_each()](Ablation.drop_each.md#pointblank.Ablation.drop_each)
  - Remove the rows failing each step, one step at a time.
* [drop\_all()](Ablation.drop_all.md#pointblank.Ablation.drop_all)
  - Remove the rows failing any step.
* [shapley()](Ablation.shapley.md#pointblank.Ablation.shapley)
  - Share the effect of the validation among its steps.

:::
