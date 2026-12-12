# StandardResult

The results of applying a standard to the tables of a source.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/standard.py#L2041-L2325)

```python
StandardResult(
    *validations,
    standard=None,
    errors=None,
    order="given",
)
```

A [StandardResult](StandardResult.md#pointblank.StandardResult) is what [`Standard.apply()`](Standard.apply.md#pointblank.Standard.apply) returns. It
holds an interrogated [`Validate`](Validate.md#pointblank.Validate) object for each table that the
standard was applied to, and answers the questions asked of a whole group of tables: did
every table pass ([`passed`](StandardResult.passed.md#pointblank.StandardResult.passed)), which ones failed
([`failing_tables()`](StandardResult.failing_tables.md#pointblank.StandardResult.failing_tables)), and which ones the
standard didn't apply to
([`not_applicable_tables()`](StandardResult.not_applicable_tables.md#pointblank.StandardResult.not_applicable_tables)).

It's a kind of [`MultiValidate`](MultiValidate.md#pointblank.MultiValidate) object, with a run for each
table (in the order of the source), so all of its reports and roll-ups work too. Displaying
the result shows every table's validation report on one page,
[`get_health_score(by="tbl_name")`](MultiValidate.get_health_score.md#pointblank.MultiValidate.get_health_score) and
[`get_dimension_scores(by="tbl_name")`](MultiValidate.get_dimension_scores.md#pointblank.MultiValidate.get_dimension_scores)
score each table, [`get_scorecard()`](MultiValidate.get_scorecard.md#pointblank.MultiValidate.get_scorecard) gives the
dimension scores of each table, and
[`get_dataframe()`](MultiValidate.get_dataframe.md#pointblank.MultiValidate.get_dataframe) gives all the results as one
DataFrame. The validations can be saved with [`write_results()`](write_results.md#pointblank.write_results)
to follow the tables over time.

You don't normally create a [StandardResult](StandardResult.md#pointblank.StandardResult) yourself.

## Attributes

::: {.definition-list}

* `standard`
  - The [`Standard`](Standard.md#pointblank.Standard) that was applied.
* `tables: dict[str, Validate]`
  - A dictionary of the validation of each table, by the table's name (in the order of the
    source). `result.tables["orders"]` is the same as `result["orders"]`.
* `passed: bool`
  - Whether every table passed: `True` when every test unit of every applicable step passed
    in each table's validation (as with [`all_passed()`](MultiValidate.all_passed.md#pointblank.MultiValidate.all_passed))
    and every table could be read. Steps that don't apply to a table don't count.
* `errors: dict[str, Exception]`
  - A dictionary of the tables that couldn't be read (such as a database view whose query
    fails), with the exception raised for each. These tables have no validation, and they
    count as failing.

:::

## Examples

Let's apply a standard for ID columns to three tables. Every column whose name ends with
`"_id"` must be complete.

```{.python .cell-code}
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

*\[Rich HTML output --- view on the documentation site\]*

Printing the result lists the tables and their status:

```{.python .cell-code}
print(result)
```

```
StandardResult: id-columns (3 tables)
  orders     2 steps  failed
  customers  1 step  passed
  countries  not applicable
All passed: no (2 of 3 tables passed)
```

The `orders` table has a missing customer ID, and the `countries` table has no ID column, so
the standard doesn't apply to it. The health score of each table shows how far each one is
from meeting the standard:

```{.python .cell-code}
result.get_health_score(by="tbl_name")
```

```
{'orders': 75.0, 'customers': 100.0}
```

A table with no applicable steps has no score, so `countries` isn't in the dictionary.
