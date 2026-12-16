# SplitCheck.get\_tabular\_report()

Get a tabular report of the checks of the splits.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/splits.py#L587-L800)

```python
SplitCheck.get_tabular_report(
    title=None,
    lang=None,
    locale=None,
)
```

The report has a group of rows for each check: the overlap of each pair of splits, the
labels of each split, and the drift of each column in each split after the first. Each
row has a badge with its result, and the header says how many issues there are.

## Parameters

::: {.definition-list}

* `title: str | None = None`
  - An optional title replacing the default.
* `lang: str | None = None`
  - The language of the report's text, as a two-letter language code (e.g., `"fr"` or
    `"de"`; see the `lang=` argument of [`Validate`](Validate.md#pointblank.Validate) for the
    languages). By default, the report is in English. The names of the splits and the
    columns, and the labels, are shown as they are.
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

train = pl.DataFrame({"x": list(range(100)), "y": ["a", "b"] * 50})
test = pl.DataFrame({"x": list(range(50, 100)), "y": ["a"] * 50})

pb.check_splits(train=train, test=test, label="y").get_tabular_report()
```

*\[Rich HTML output --- view on the documentation site\]*

Each row of the test split is also in the training split, the test split has none of the
label `"b"`, and its values of [x](geo.x.md#pointblank.geo.x) are larger.
