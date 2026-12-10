# Ablation.shapley()

Split the effect of removing the steps\' rows fairly among the steps (Shapley values).

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/ablation.py#L2164-L2330)

```python
Ablation.shapley(
    steps=None,
    permutations=200,
    seed=None,
)
```

When steps fail many of the same rows, the variants of
[`drop_each()`](Ablation.drop_each.md#pointblank.Ablation.drop_each) can't say which step deserves the
credit: each one looks useful on its own, and
[`drop_all_but_each()`](Ablation.drop_all_but_each.md#pointblank.Ablation.drop_all_but_each) shows each adding little
on top of the others. Shapley values settle it the way game theory splits a payout among
players: each step gets its average contribution over the orders in which the steps could
be added. Steps that remove the same rows share the credit for them, and the values of
the steps add up to the effect of removing every step's rows. This method adds the
variants that the values need (one for each group of steps), and after the run, the
report shows the values in a group of their own. They're also available from
[`get_shapley()`](Ablation.get_shapley.md#pointblank.Ablation.get_shapley).

## Parameters

::: {.definition-list}

* `steps: int | list[int] | None = None`
  - The steps to split the effect among, as a list of step numbers. By default, it's every
    step that the ablation can use. Steps that no row failed are left out (with a note),
    and at least two steps must remain.
* `permutations: int = 200`
  - The number of random orders of the steps to average over, when there are too many
    steps to use every order. With `k` steps, there are `k!` orders: when that's at most
    `permutations=` (with the default of `200`, for up to 5 steps), every group of steps is
    evaluated and the values are exact.
* `seed: int | None = None`
  - The seed of the random orders. By default, it's the `seed=` of the ablation.

:::

## Returns

::: {.definition-list}

* `Ablation`
  - The [Ablation](Ablation.md#pointblank.Ablation) object, with the variants added (replacing those of an earlier
    [shapley()](Ablation.shapley.md#pointblank.Ablation.shapley)).

:::

## Details

The value of a group of steps is the effect of removing the rows that fail any of them,
compared with the control (or with the full table, with `control=None`), as for the
verdicts of the other variants. The Shapley value of a step is the average of what it adds
to the value of the steps before it, over the orders of the steps. The exact values need
every group of the `k` steps (`2^k - 1` of them), and the estimated ones need the groups
that start each random order. Each group is a variant (with its control) evaluated
`repeats=` times, so the values can take many evaluations: check
[`plan()`](Ablation.plan.md#pointblank.Ablation.plan) first. A variant of another strategy that removes
the rows of the same steps is reused, and a group that removes the same rows as another
isn't evaluated again.

The values are computed for each repeat, so each has an interval and a p-value across the
repeats, and a verdict like that of a variant (`"helps"`, `"hurts"`, or
`"inconclusive"`), with the p-values adjusted across the steps. The groups of steps are
listed in the plan, and in the results of [`get_effects()`](Ablation.get_effects.md#pointblank.Ablation.get_effects)
(with the strategy `"shapley"`), but not in the report.

## Examples

Here's a table of temperature readings, some of them recorded in tenths of a degree and
some with the sentinel value `-999`. Step 1 catches the sentinels, and step 2 catches both
kinds of bad readings, so the steps overlap.

```{.python .cell-code}
import pointblank as pb
import polars as pl

temps = [20 + (k * 37 % 11 - 5) * 0.6 for k in range(300)]
for k in range(0, 300, 25):
    temps[k] *= 10
for k in range(7, 300, 40):
    temps[k] = -999
readings = pl.DataFrame({"temp": temps})

def evaluate(train, *, seed):
    sample = train.sample(fraction=1.0, with_replacement=True, seed=seed)
    return abs(sample["temp"].mean() - 20)

validation = (
    pb.Validate(data=readings)
    .col_vals_gt(columns="temp", value=-50)
    .col_vals_between(columns="temp", left=-50, right=50)
    .interrogate()
)

ablation = (
    pb.Ablation(
        validation, evaluate=evaluate, metric="error", higher_is_better=False, repeats=10
    )
    .shapley()
    .run()
)

ablation
```

*\[Rich HTML output --- view on the documentation site\]*

Both steps remove the sentinels, so they share the credit for them equally. Step 2 also
gets all the credit for the readings in tenths of a degree, which only it catches, so its
Shapley value is the larger one. As the note at the bottom says, the two values add up to
the effect of removing the rows of both steps.

## See Also

::: {.definition-list}

* [get\_shapley()](Ablation.get_shapley.md#pointblank.Ablation.get_shapley)
  - Get the Shapley values of the steps as a table.
* [drop\_all\_but\_each()](Ablation.drop_all_but_each.md#pointblank.Ablation.drop_all_but_each)
  - Remove the rows failing every step but one, for each step.

:::
