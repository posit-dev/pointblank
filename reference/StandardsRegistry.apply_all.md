# StandardsRegistry.apply_all()

Apply every standard of the registry to the tables of a source.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/standard.py#L2569-L2643)

``` python
StandardsRegistry.apply_all(source)
```

Each standard is applied with [`Standard.apply()`](../reference/Standard.apply.md#pointblank.Standard.apply), so it validates the tables of the source that its `applies_to=` selector chooses, each table separately. A connection string is connected to once, for all the standards.

## Parameters

`source: Any`  
The tables: a dictionary of names to tables, an Ibis connection or a connection string, a directory, a glob pattern, or a list of files (see the *Sources of Tables* section of [`Standard`](../reference/Standard.md#pointblank.Standard)).

## Returns

`dict[str, StandardResult]`  
The [`StandardResult`](../reference/StandardResult.md#pointblank.StandardResult) of each standard, by the standard's name (in the order of [`list_standards()`](../reference/StandardsRegistry.list_standards.md#pointblank.StandardsRegistry.list_standards)).

## Examples

Let's make a registry with a standard for amount columns and one for ID columns, and apply both to three tables.

``` python
import pointblank as pb
import polars as pl
import tempfile
from pathlib import Path

standards_dir = Path(tempfile.mkdtemp())

pb.Standard(
    name="amounts",
    steps=[pb.Step("col_vals_ge", columns=pb.ends_with("_amount"), value=0)],
).to_yaml(standards_dir / "amounts.yaml")
pb.Standard(
    name="ids",
    steps=[pb.Step("col_vals_not_null", columns=pb.ends_with("_id"))],
).to_yaml(standards_dir / "ids.yaml")

tables = {
    "orders": pl.DataFrame({"order_id": [1, 2], "order_amount": [20.0, -5.0]}),
    "refunds": pl.DataFrame({"refund_id": [1, None], "refund_amount": [3.0, 4.0]}),
    "regions": pl.DataFrame({"region": ["EU", "US"]}),
}

results = pb.StandardsRegistry(standards_dir).apply_all(tables)

results["amounts"]
```

Standard: amounts

FAIL

TABLES

3

PASS

1

FAIL

1

Not applicable

1

Health Score

75%

2026-12-10 01:32:03 UTC

[](#pb-mv-run-1-f8f7a6b4 "1. orders (FAIL)")[](#pb-mv-run-2-f8f7a6b4 "2. refunds (PASS)")[](#pb-mv-run-3-f8f7a6b4 "3. regions (N/A)")

STEPS

PASS

FAIL

Health Score

1PolarsordersStandard: amounts

2026-12-10 01:32:03 UTC

1

0

1

50%

[TABLE]

2PolarsrefundsStandard: amounts

2026-12-10 01:32:03 UTC

1

1

0

100%

[TABLE]

3PolarsregionsStandard: amounts

2026-12-10 01:32:03 UTC

1

0

0

--

N/A

|  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| Standard: amounts Polarsregions |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  |  | STEP | COLUMNS | VALUES | TBL | EVAL | UNITS | PASS | FAIL | W | E | C | EXT |
| \#4CA64C66 | 1 |  col_vals_ge     col_vals_ge() | EndsWith(text='\_amount', case_sensitive=False) | 0 |  | -- | -- | -- | -- | -- | -- | -- | -- |
|  **Notes** STEP 1 (not_applicable) Not applicable -- The column expression `EndsWith(text='_amount', case_sensitive=False)` does not resolve to any columns. |  |  |  |  |  |  |  |  |  |  |  |  |  |

Each standard has its own result, with its own report. The verdicts of all the standards can be gathered in code:

``` python
{name: result.failing_tables() for name, result in results.items()}
```

    {'amounts': ['orders'], 'ids': ['refunds']}

The negative amount fails `orders` against the amounts standard, and the missing ID fails `refunds` against the ID standard. The `regions` table has neither kind of column, so neither standard applies to it.
