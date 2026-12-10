# Ablation.drop\_groups()

Add a variant for each group of rows, removing the rows of that group.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/ablation.py#L1394-L1511)

```python
Ablation.drop_groups(
    column,
    values=None,
)
```

The other strategies remove the rows that failed validation steps. This one removes the
rows with a value in a column (e.g., every record from one source, region, or batch), to
find out whether a part of the data helps or hurts the model. A group that hurts is worth
a closer look: it may have a problem that no check has found yet.

## Parameters

::: {.definition-list}

* `column: str`
  - The column whose values define the groups.
* `values: Any = None`
  - The values of `column=` to make variants for: one value or a list of them (`None` in
    a list stands for the rows where the column is missing). By default, every value in
    the column gets a variant, as long as there are no more than 50 of them.

:::

## Returns

::: {.definition-list}

* `Ablation`
  - The [Ablation](Ablation.md#pointblank.Ablation) object, with the variants added.

:::

## Details

The variants are named after the column and value (e.g., `"source = web"`, with the id
`"source=web"`), and the rows where the column is missing are a group of their own
(`"source is missing"`). Like any other variant, a group is compared with removing the
same number of random rows. A group with most of the table's rows gives a warning (see
`max_removed=`), since without it the training table is mostly a different dataset.

## Examples

Here's a table of temperature readings from three sensors, where sensor `"c"` reads five
degrees too high. No check of the validation finds this, since the readings are all in the
expected range.

```{.python .cell-code}
import pointblank as pb
import polars as pl

temps = [20 + (k * 37 % 11 - 5) * 0.6 for k in range(300)]
sensors = ["a", "b", "c"] * 100
temps = [t + 5 if s == "c" else t for t, s in zip(temps, sensors)]
readings = pl.DataFrame({"sensor": sensors, "temp": temps})

def evaluate(train, *, seed):
    sample = train.sample(fraction=1.0, with_replacement=True, seed=seed)
    return abs(sample["temp"].mean() - 20)

validation = (
    pb.Validate(data=readings)
    .col_vals_between(columns="temp", left=-10, right=45)
    .interrogate()
)

ablation = (
    pb.Ablation(validation, evaluate=evaluate, metric="error", higher_is_better=False)
    .drop_groups("sensor")
    .run()
)

ablation
```

*\[Rich HTML output --- view on the documentation site\]*

Removing the readings of sensor `"c"` helps, while removing either of the other sensors
hurts, since it leaves a larger share of the readings from sensor `"c"`.

## See Also

::: {.definition-list}

* [Stratified](ablation.Stratified.md#pointblank.ablation.Stratified)
  - Draw the rows of controls in proportion to groups of rows.

:::
