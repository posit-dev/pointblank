# SyntheticCheck.get\_tabular\_report()

Get a tabular report of the checks of the synthetic data.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/synthetic.py#L563-L789)

```python
SyntheticCheck.get_tabular_report(
    title=None,
    lang=None,
    locale=None,
)
```

The report has a group of rows for each check: the fidelity of each column, the
diversity of the rows and of the text, and the copies of seed rows. Each row has a badge
with its result, and the header says how many issues there are.

## Parameters

::: {.definition-list}

* `title: str | None = None`
  - An optional title replacing the default.
* `lang: str | None = None`
  - The language of the report's text, as a two-letter language code (e.g., `"fr"` or
    `"de"`; see the `lang=` argument of [`Validate`](Validate.md#pointblank.Validate) for the
    languages). By default, the report is in English. The names of the columns are shown
    as they are.
* `locale: str | None = None`
  - The locale for the numbers in the report (e.g., `"de-CH"`), which sets the decimal
    mark and the thousands separator. By default, it's `lang=`.

:::

## Returns

::: {.definition-list}

* `GT`
  - A Great Tables object.

:::

## Examples

```{.python .cell-code}
import pointblank as pb
import polars as pl

seed = pl.DataFrame({"x": list(range(100)), "y": ["a", "b"] * 50})
synthetic = pl.DataFrame({"x": [k % 10 for k in range(100)], "y": ["a", "b"] * 50})

pb.check_synthetic(synthetic, seed).get_tabular_report()
```

*\[Rich HTML output --- view on the documentation site\]*

The synthetic values of [x](geo.x.md#pointblank.geo.x) are all small, so the synthetic rows repeat each other, and
every one of them is a copy of a seed row.
