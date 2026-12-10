# StandardResult

The results of applying a standard to the tables of a source.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/standard.py#L2041-L2325)

``` python
StandardResult(
    *validations,
    standard=None,
    errors=None,
    order="given",
)
```

A [StandardResult](../reference/StandardResult.md#pointblank.StandardResult) is what [`Standard.apply()`](../reference/Standard.apply.md#pointblank.Standard.apply) returns. It holds an interrogated [`Validate`](../reference/Validate.md#pointblank.Validate) object for each table that the standard was applied to, and answers the questions asked of a whole group of tables: did every table pass (`passed`), which ones failed ([`failing_tables()`](../reference/StandardResult.failing_tables.md#pointblank.StandardResult.failing_tables)), and which ones the standard didn't apply to ([`not_applicable_tables()`](../reference/StandardResult.not_applicable_tables.md#pointblank.StandardResult.not_applicable_tables)).

It's a kind of [`MultiValidate`](../reference/MultiValidate.md#pointblank.MultiValidate) object, with a run for each table (in the order of the source), so all of its reports and roll-ups work too. Displaying the result shows every table's validation report on one page, [`get_health_score(by="tbl_name")`](../reference/MultiValidate.get_health_score.md#pointblank.MultiValidate.get_health_score) and [`get_dimension_scores(by="tbl_name")`](../reference/MultiValidate.get_dimension_scores.md#pointblank.MultiValidate.get_dimension_scores) score each table, [`get_scorecard()`](../reference/MultiValidate.get_scorecard.md#pointblank.MultiValidate.get_scorecard) gives the dimension scores of each table, and [`get_dataframe()`](../reference/MultiValidate.get_dataframe.md#pointblank.MultiValidate.get_dataframe) gives all the results as one DataFrame. The validations can be saved with [`write_results()`](../reference/write_results.md#pointblank.write_results) to follow the tables over time.

You don't normally create a [StandardResult](../reference/StandardResult.md#pointblank.StandardResult) yourself.

## Attributes

`standard`  
The [`Standard`](../reference/Standard.md#pointblank.Standard) that was applied.

`tables: dict[str, Validate]`  
A dictionary of the validation of each table, by the table's name (in the order of the source). `result.tables["orders"]` is the same as `result["orders"]`.

`passed: bool`  
Whether every table passed: `True` when every test unit of every applicable step passed in each table's validation (as with [`all_passed()`](../reference/MultiValidate.all_passed.md#pointblank.MultiValidate.all_passed)) and every table could be read. Steps that don't apply to a table don't count.

`errors: dict[str, Exception]`  
A dictionary of the tables that couldn't be read (such as a database view whose query fails), with the exception raised for each. These tables have no validation, and they count as failing.

## Examples

Let's apply a standard for ID columns to three tables. Every column whose name ends with `"_id"` must be complete.

``` python
import pointblank as pb
import polars as pl

id_standard = pb.Standard(
    name="id-columns",
    steps=[pb.Step("col_vals_not_null", columns=pb.ends_with("_id"))],
)

result = id_standard.apply(
    {
        "orders": pl.DataFrame({"order_id": [1, 2], "customer_id": [5, None]}),
        "customers": pl.DataFrame({"customer_id": [5, 6], "name": ["Ann", "Bo"]}),
        "countries": pl.DataFrame({"code": ["FR", "JP"], "name": ["France", "Japan"]}),
    }
)

result
```

Standard: id-columns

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

83.33%

2026-12-10 15:14:55 UTC

[](#pb-mv-run-1-940ee180 "1. orders (FAIL)")[](#pb-mv-run-2-940ee180 "2. customers (PASS)")[](#pb-mv-run-3-940ee180 "3. countries (N/A)")

STEPS

PASS

FAIL

Health Score

1PolarsordersStandard: id-columns

2026-12-10 15:14:55 UTC

2

1

1

75%

[TABLE]

2PolarscustomersStandard: id-columns

2026-12-10 15:14:55 UTC

1

1

0

100%

[TABLE]

3PolarscountriesStandard: id-columns

2026-12-10 15:14:55 UTC

1

0

0

--

N/A

|  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| Standard: id-columns Polarscountries |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  |  | STEP | COLUMNS | VALUES | TBL | EVAL | UNITS | PASS | FAIL | W | E | C | EXT |
| \#4CA64C66 | 1 |  col_vals_not_null       col_vals_not_null() | EndsWith(text='\_id', case_sensitive=False) | -- |  | -- | -- | -- | -- | -- | -- | -- | -- |
|  **Notes** STEP 1 (not_applicable) Not applicable -- The column expression `EndsWith(text='_id', case_sensitive=False)` does not resolve to any columns. |  |  |  |  |  |  |  |  |  |  |  |  |  |

Printing the result lists the tables and their status:

``` python
print(result)
```

    StandardResult: id-columns (3 tables)
      orders     2 steps  failed
      customers  1 step  passed
      countries  not applicable
    All passed: no (2 of 3 tables passed)

The `orders` table has a missing customer ID, and the `countries` table has no ID column, so the standard doesn't apply to it. The health score of each table shows how far each one is from meeting the standard:

``` python
result.get_health_score(by="tbl_name")
```

    {'orders': 75.0, 'customers': 100.0}

A table with no applicable steps has no score, so `countries` isn't in the dictionary.
