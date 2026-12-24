# Comparison.numeric\_summary()

Measure how much the numeric values changed between aligned rows.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/_compare.py#L2356-L2467)

```python
Comparison.numeric_summary()
```

A mismatch count does not show the size or direction of a change. This summary uses
the original values in each aligned numeric column pair, including differences within
the comparison's tolerance. Only rows present on both sides are considered, and a
pair is skipped if either value is missing, or if either value or the difference
can't be represented as a finite Float64. Integers above 2\*\*53 and high-precision
decimals may lose precision in this summary. The comparison's pass/fail results are
unchanged.

This method runs an additional aggregate query on demand (one per nonempty partition).
For lazy inputs, only aggregate results are collected, not the underlying rows.

## Returns

::: {.definition-list}

* `Any`
  - A table (Polars if available, else Pandas), with one row per compared column that
    is numeric on both sides. It gives the source and target column names, counts of
    usable and skipped pairs, the minimum, maximum and mean for each side, and three
    measures of the difference (target minus source): the signed mean, the mean
    absolute difference, and the maximum absolute difference. `n_pairs` and
    `n_skipped` add up to the number of aligned rows: a row is skipped for a column
    when either value (or both) is null, NaN, or infinite, or when the difference
    overflows. Statistics with no usable pairs are null.

:::

## Raises

::: {.definition-list}

* `ValueError`
  - If the comparison uses `keys="*"` (multiset mode), which has no row pairing.

:::

## Examples

Here, a price list is updated: some prices go up, one is cut, and one item is restocked.

```{.python .cell-code}
import pointblank as pb
import polars as pl

prices_old = pl.DataFrame(
    {
        "sku": ["A", "B", "C", "D"],
        "name": ["bolt", "nut", "hinge", "washer"],
        "price": [10.0, 25.0, 40.0, 8.0],
        "stock": [5, 0, 12, 3],
    }
)
prices_new = pl.DataFrame(
    {
        "sku": ["A", "B", "C", "D"],
        "name": ["bolt", "nut", "hinge", "washer"],
        "price": [11.0, 25.0, 36.0, 9.0],
        "stock": [5, 2, 12, 3],
    }
)

comparison = pb.compare(prices_old, prices_new, keys="sku")

comparison.numeric_summary()
```

*\[Rich HTML output --- view on the documentation site\]*

Three prices changed, but `mean_delta` for `price` is only -0.5, because the cut of 4.0
offsets the two increases of 1.0. The mean absolute difference (1.5) and the largest one
(4.0) show how big the changes are. `stock` changed in a single row, by 2. The `name`
column isn't numeric, so it isn't in the summary.
