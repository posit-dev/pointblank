# Ablation.run()

Evaluate the full table, each variant, and each control.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/ablation.py#L3160-L3307)

```python
Ablation.run(
    max_workers=None,
    executor="thread",
)
```

The `evaluate=` function is called `repeats=` times for each version of the table, with
the seeds `seed`, `seed + 1`, and so on. The full table is evaluated first, then each
variant, then each control. A control is drawn anew for each repeat, so that the
comparison with it doesn't depend on one random draw of rows. Once the run is done, the
results are available from [`get_tabular_report()`](Ablation.get_tabular_report.md#pointblank.Ablation.get_tabular_report),
[`get_effects()`](Ablation.get_effects.md#pointblank.Ablation.get_effects), and
[`to_json()`](Ablation.to_json.md#pointblank.Ablation.to_json). Running again repeats every evaluation,
except those in the cache (see `cache=`).

## Parameters

::: {.definition-list}

* `max_workers: int | None = None`
  - The number of evaluations to make at the same time. By default (or with `1`), they're
    made one after another. Models that already use several cores (e.g., with
    `n_jobs=-1`) usually gain little from this.
* `executor: str = "thread"`
  - How evaluations are made at the same time, when `max_workers=` is more than `1`. With
    `"thread"` (the default), they run in threads of this process, which suits models
    that release Python's global interpreter lock while training (as most libraries
    written in C, C++, or Rust do). With `"process"`, each runs in a separate process:
    the `evaluate=` function must then be one that can be pickled (e.g., defined at the
    top level of a module, rather than in a notebook or a lambda), and the training table
    must be a Polars, pandas, or PyArrow table.

:::

## Returns

::: {.definition-list}

* `Ablation`
  - The [Ablation](Ablation.md#pointblank.Ablation) object, with the results of the run.

:::

## Details

The results are the same whatever `max_workers=` is: the evaluations are made in a
different order, but each gets the same table and seed, and the results are put back in
order. If an evaluation fails, the evaluations that haven't started are canceled and the
error is raised. With a cache, the results that were already made are kept, so running
again picks up where the run stopped.

## Examples

Here's an ablation of a table of temperature readings, some of them recorded in tenths of
a degree. The `evaluate()` function also returns the number of rows it was given, which is
a second metric in the results. With `max_workers=4`, the run makes four evaluations at a
time.

```{.python .cell-code}
import pointblank as pb
import polars as pl

temps = [20 + (k * 37 % 11 - 5) * 0.6 for k in range(300)]
for k in range(0, 300, 25):
    temps[k] *= 10
readings = pl.DataFrame({"temp": temps})

def evaluate(train, *, seed, variant):
    sample = train.sample(fraction=1.0, with_replacement=True, seed=seed)
    return {"error": abs(sample["temp"].mean() - 20), "n_train": train.height}

validation = (
    pb.Validate(data=readings)
    .col_vals_between(columns="temp", left=-10, right=45)
    .interrogate()
)

ablation = (
    pb.Ablation(validation, evaluate=evaluate, metric="error", higher_is_better=False)
    .drop_each()
    .run(max_workers=4)
)

ablation
```

*\[Rich HTML output --- view on the documentation site\]*

After the run, the [Ablation](Ablation.md#pointblank.Ablation) object shows its report, for the metric named in `metric=`.
Removing the 12 readings in tenths helps. The other metric has a report of its own, from
`get_tabular_report(metric="n_train")`, and both are in the results of
[`get_effects()`](Ablation.get_effects.md#pointblank.Ablation.get_effects):

```{.python .cell-code}
ablation.get_effects().select("variant", "metric", "mean", "delta_vs_control", "verdict")
```

*\[Rich HTML output --- view on the documentation site\]*

The full table has 300 rows, and the variant and its control have 288. There's no verdict
for `n_train`, since verdicts are only for the metric in `metric=`.

Making the evaluations at the same time doesn't change the results, since each evaluation
gets the same table and seed either way. Here's the same ablation, run one evaluation after
another:

```{.python .cell-code}
serial = (
    pb.Ablation(validation, evaluate=evaluate, metric="error", higher_is_better=False)
    .drop_each()
    .run()
)

serial.get_effects().equals(ablation.get_effects())
```

```
True
```

The results are identical. Making evaluations at the same time pays off when each one
takes a while (e.g., training a real model), and when they don't already use every core.

## See Also

::: {.definition-list}

* [plan()](Ablation.plan.md#pointblank.Ablation.plan)
  - Show the versions of the table that the ablation will evaluate.
* [check\_determinism()](Ablation.check_determinism.md#pointblank.Ablation.check_determinism)
  - Check that `evaluate=` gives the same result twice.
* [get\_effects()](Ablation.get_effects.md#pointblank.Ablation.get_effects)
  - Get the results of the ablation as a table.

:::
