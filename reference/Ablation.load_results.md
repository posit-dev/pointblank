# Ablation.load\_results()

Read the results of evaluations made elsewhere, and compute the effects.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/ablation.py#L3584-L3770)

```python
Ablation.load_results(
    results,
    manifest=None,
)
```

This is the second half of an ablation split with
[`export()`](Ablation.export.md#pointblank.Ablation.export): once each version of the table has been
trained and scored, this method reads the metrics and computes the results, as
[`run()`](Ablation.run.md#pointblank.Ablation.run) would. The ablation must have the same variants and
settings as the one that was exported (e.g., it's made by the same code).

## Parameters

::: {.definition-list}

* `results: Any`
  - The metrics of the evaluations: the path of a CSV file, the path of a directory with a
    `results.csv` file (e.g., the directory written by [export()](Ablation.export.md#pointblank.Ablation.export)), or
    a table (e.g., a Polars or pandas DataFrame). It needs a `variant` column (the id of the
    version of the table), a `seed` column, and a column for each metric. A `repeat` column
    is checked if it's there, and any other column is a metric.
* `manifest: str | os.PathLike[str] | None = None`
  - The path of the `manifest.json` file written by [export()](Ablation.export.md#pointblank.Ablation.export) (or of
    its directory). By default, a manifest in the same directory as the results file is used
    if there is one. Its fingerprints are checked against the ablation, which makes sure
    that the results are for the same data and the same versions of the table.

:::

## Returns

::: {.definition-list}

* `Ablation`
  - The [Ablation](Ablation.md#pointblank.Ablation) object, with the results.

:::

## Details

There must be exactly one row for each evaluation in the plan, with a value for every
metric. The results are checked in the same way as those from `evaluate=`: when there's
more than one metric, `metric=` must name the one that verdicts are based on.

## Examples

Here's an ablation of a table of temperature readings, exported for training elsewhere.

```{.python .cell-code}
import tempfile
import pointblank as pb
import polars as pl

temps = [20 + (k * 37 % 11 - 5) * 0.6 for k in range(300)]
for k in range(0, 300, 25):
    temps[k] *= 10
readings = pl.DataFrame({"temp": temps})

validation = (
    pb.Validate(data=readings)
    .col_vals_between(columns="temp", left=-10, right=45)
    .interrogate()
)

ablation = pb.Ablation(validation, metric="error", higher_is_better=False).drop_each()
directory = ablation.export(tempfile.mkdtemp())
```

Here, the 'training' happens in the same session, reading each table from the manifest
and filling in the template, but it could be done anywhere.

```{.python .cell-code}
import json

manifest = json.loads((directory / "manifest.json").read_text())

def train_and_score(table, seed):
    sample = table.sample(fraction=1.0, with_replacement=True, seed=seed)
    return abs(sample["temp"].mean() - 20)

results = pl.DataFrame(
    [
        {
            "variant": run["variant"],
            "seed": run["seed"],
            "error": train_and_score(pl.read_parquet(directory / run["file"]), run["seed"]),
        }
        for run in manifest["runs"]
    ]
)
results.write_csv(directory / "results.csv")

ablation.load_results(directory)
```

*\[Rich HTML output --- view on the documentation site\]*

The results were found in the directory, next to the manifest, and the report is the same
as a run with the same evaluations would give.

## See Also

::: {.definition-list}

* [export()](Ablation.export.md#pointblank.Ablation.export)
  - Write out the versions of the table, for training them elsewhere.

:::
