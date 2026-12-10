# Ablation.sweep\_score()

Add a variant for each cutoff of a score, removing the rows on the wrong side of it.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/ablation.py#L1513-L1718)

```python
Ablation.sweep_score(
    score,
    quantiles=None,
    values=None,
    remove=None,
)
```

A score (e.g., from a quality classifier) doesn't say where to draw the line between the
rows to keep and those to remove. This strategy measures it: each variant removes more of
the lowest-scoring rows than the last, so the results trace how the model changes as the
cutoff gets stricter (a dose-response curve). The report plots the curve, along with what
removing as many random rows does. The cutoffs are given as shares of the scored rows to
remove (`quantiles=`) or as score values (`values=`).

## Parameters

::: {.definition-list}

* `score: int | str`
  - Where the scores come from: the number of a
    [`col_vals_scored()`](Validate.col_vals_scored.md#pointblank.Validate.col_vals_scored) step that kept its scores
    (`keep_scores=True`, the default), or the name of a numeric column of the table.
* `quantiles: list[float] | None = None`
  - The shares of the scored rows to remove, each greater than `0` and at most `1` (e.g.,
    `0.1` removes the tenth of the rows with the lowest scores). This is the default, with
    the shares `0.05`, `0.1`, `0.2`, `0.3`, `0.4`, and `0.5`.
* `values: list[float] | None = None`
  - Score cutoffs to use instead of `quantiles=`: each variant removes the rows that score
    below the cutoff (or above it, with `remove="highest"`).
* `remove: str | None = None`
  - Which rows to remove: `"lowest"` (the lowest-scoring rows) or `"highest"`. By default,
    it's `"highest"` for a step with only `max_val=` (e.g., a toxicity or perplexity score,
    where a high score is bad) and `"lowest"` otherwise.

:::

## Returns

::: {.definition-list}

* `Ablation`
  - The [Ablation](Ablation.md#pointblank.Ablation) object, with the variants added.

:::

## Details

The rows without a score (a missing value, a row the scorer gave no score, or a row
outside a segmented step's segment) are never removed, and a note says how many there are.
With `quantiles=`, the rows are ranked by their score, and ties are broken by row order,
so each share removes a set number of rows. Each point of the sweep is a variant like any
other: it's compared with removing the same number of random rows and gets a verdict. A
point that removes no rows is left out, and a point that removes the same rows as another
version of the table isn't evaluated again.

## Examples

Here's a table of temperature readings, some of them recorded in tenths of a degree, and a
scorer that rates how plausible each reading is (from `0` to `1`). The 'model' estimates
the average temperature and is evaluated by its error against the true average of `20`.

```{.python .cell-code}
import pointblank as pb
import polars as pl

temps = [20 + (k * 37 % 11 - 5) * 0.6 for k in range(300)]
for k in range(0, 300, 25):
    temps[k] *= 10
readings = pl.DataFrame({"temp": temps})

def plausibility(rows):
    return [1 / (1 + abs(row["temp"] - 20) / 5) for row in rows]

def evaluate(train, *, seed):
    sample = train.sample(fraction=1.0, with_replacement=True, seed=seed)
    return abs(sample["temp"].mean() - 20)

validation = (
    pb.Validate(data=readings)
    .col_vals_scored(columns="temp", scorer=plausibility, min_val=0.5)
    .interrogate()
)

ablation = (
    pb.Ablation(validation, evaluate=evaluate, metric="error", higher_is_better=False)
    .sweep_score(1, quantiles=[0.02, 0.04, 0.1, 0.2])
    .run()
)

ablation
```

*\[Rich HTML output --- view on the documentation site\]*

Removing the lowest-scoring 4% of the rows takes out every bad reading, and the curve below
the report shows the error dropping to near zero there. Removing more rows than that makes
no further difference.

## See Also

::: {.definition-list}

* [sweep\_step()](Ablation.sweep_step.md#pointblank.Ablation.sweep_step)
  - Vary a parameter of a step, removing the rows that fail it.

:::
