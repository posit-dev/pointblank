# tbl\_matches()

Select tables whose names match a regular expression.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/standard.py#L424-L489)

```python
tbl_matches(
    pattern,
    case_sensitive=False,
)
```

[tbl\_matches()](tbl_matches.md#pointblank.tbl_matches) selects the tables whose names match the regular expression `pattern=`. As
with the column selector [`matches()`](matches.md#pointblank.matches), a name matches when the pattern
is found anywhere in it (as with `re.search()`), so use `^` and `$` to match a whole name
(e.g., `r"^(customers|orders)$"` selects exactly those two tables, while
`"customers|orders"` would also select `customers_archive`). Like the other table selectors,
it's used in the `applies_to=` argument of a [`Standard`](Standard.md#pointblank.Standard) or of
[`Standard.apply()`](Standard.apply.md#pointblank.Standard.apply). The name tested is the table's own name,
without a schema or a file extension.

## Parameters

::: {.definition-list}

* `pattern: str`
  - The regular expression that a table's name must match.
* `case_sensitive: bool = False`
  - Whether the matching is case-sensitive. The default is `False`.

:::

## Returns

::: {.definition-list}

* `TableSelector`
  - A table selector, which can be combined with other table selectors with `&` (and), `|`
    (or), `-` (difference), and `~` (not).

:::

## Raises

::: {.definition-list}

* `ValueError`
  - If `pattern=` isn't a valid regular expression.

:::

## Examples

Monthly extracts are often named with the year and month. This selector finds the extracts
of 2026:

```{.python .cell-code}
import pointblank as pb
import polars as pl

tables = {
    "sales_2025_12": pl.DataFrame({"amount": [10.0]}),
    "sales_2026_01": pl.DataFrame({"amount": [12.5]}),
    "sales_2026_02": pl.DataFrame({"amount": [9.0]}),
    "sales_summary": pl.DataFrame({"amount": [31.5]}),
}

sales_standard = pb.Standard(
    name="monthly-sales",
    steps=[pb.Step("col_vals_ge", columns="amount", value=0)],
    applies_to=pb.tbl_matches(r"^sales_2026_\d{2}$"),
)

sales_standard.find_tables(tables)
```

```
['sales_2026_01', 'sales_2026_02']
```

The extract of December 2025 and the summary table don't match the pattern.
