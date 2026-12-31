# export\_contract()

Export a Pointblank validation or contract to another format.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/adapters/_api.py#L305-L500)

```python
export_contract(
    validation_or_contract,
    destination=None,
    *,
    format,
    **kwargs,
)
```

Data quality rules written in Pointblank are often useful to tools that don't run Pointblank.
An API team may want a JSON Schema, an analytics engineering team may want the tests in a dbt
`schema.yml` file, and a data catalog may accept Open Data Contract Standard (ODCS) documents.
[export\_contract()](export_contract.md#pointblank.export_contract) translates a [`Contract`](Contract.md#pointblank.Contract) or a
[`Validate`](Validate.md#pointblank.Validate) object into one of these formats, so a single set of rules
can be published wherever it's needed.

Contracts export most completely because they carry a name, a description, and a
[`Schema`](Schema.md#pointblank.Schema) with column types. A [Validate](Validate.md#pointblank.Validate) object is exported from the
steps in its plan; it doesn't need to be interrogated first. The translation is lossy by
nature: only checks that have an equivalent in the target format are written, and the rest are
left out without a warning (see the *What Gets Exported* section). To bring a definition back
into Pointblank, use [`import_contract()`](import_contract.md#pointblank.import_contract).

## Parameters

::: {.definition-list}

* `validation_or_contract: Any`
  - The [Contract](Contract.md#pointblank.Contract) or [Validate](Validate.md#pointblank.Validate) object to export.
* `destination: str | None = None`
  - A file path to write the exported document to. Parent directories are created as needed.
    If `None` (the default), nothing is written and the document is only returned.
* `format: str`
  - The name of the adapter to use: `"json_schema"`, `"frictionless"`, `"dbt"`, or `"odcs"`
    for the built-in formats, or the name of a custom adapter. This argument is required and
    must be given by keyword.
* `**kwargs: Any`
  - Options for the adapter. None of the built-in adapters currently take any options.

:::

## Returns

::: {.definition-list}

* `str | dict`
  - The exported document. The built-in adapters return it as a dictionary (whether or not it's
    also written to `destination=`), which can be serialized with `json.dumps()` or
    `yaml.dump()`.

:::

## Raises

::: {.definition-list}

* `ValueError`
  - If no adapter is registered under `format=` (the message lists the available ones), or if
    the adapter doesn't support exporting.
* `TypeError`
  - If `validation_or_contract` is neither a [Contract](Contract.md#pointblank.Contract) nor a [Validate](Validate.md#pointblank.Validate) object.

:::

## What Gets Exported

The column types come from the contract's schema, and the name of the document (in every format
but Frictionless, which has no name) from the contract's name, or, for a [Validate](Validate.md#pointblank.Validate) object, from
its `tbl_name=`. Each built-in adapter translates these checks:

* **JSON Schema** (`"json_schema"`): a draft 2020-12 object schema whose `title` and
  `description` come from the contract. [col\_vals\_not\_null()](Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null) adds the
  column to `required`;
  [col\_vals\_ge()](Validate.col_vals_ge.md#pointblank.Validate.col_vals_ge)/[col\_vals\_le()](Validate.col_vals_le.md#pointblank.Validate.col_vals_le) become
  `minimum`/`maximum`, [col\_vals\_gt()](Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt)/[col\_vals\_lt()](Validate.col_vals_lt.md#pointblank.Validate.col_vals_lt)
  become `exclusiveMinimum`/`exclusiveMaximum`, and [col\_vals\_between()](Validate.col_vals_between.md#pointblank.Validate.col_vals_between)
  sets both bounds (as exclusive ones where `inclusive=` says so).
  [col\_vals\_in\_set()](Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set) becomes `enum`,
  [col\_vals\_regex()](Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex) becomes `pattern`,
  [col\_vals\_str\_len()](Validate.col_vals_str_len.md#pointblank.Validate.col_vals_str_len) becomes `minLength`/`maxLength`,
  [col\_vals\_eq()](Validate.col_vals_eq.md#pointblank.Validate.col_vals_eq) becomes `const`, and
  [col\_vals\_within\_spec()](Validate.col_vals_within_spec.md#pointblank.Validate.col_vals_within_spec) becomes a `format` for the `email`, `url`,
  `ipv4`, and `ipv6` specs.
* **Frictionless Table Schema** (`"frictionless"`): a `fields` list with field constraints.
  [col\_vals\_not\_null()](Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null) becomes `required`,
  [rows\_distinct()](Validate.rows_distinct.md#pointblank.Validate.rows_distinct) on one column becomes `unique`, the comparison steps
  and [col\_vals\_between()](Validate.col_vals_between.md#pointblank.Validate.col_vals_between) become `minimum`/`maximum` and
  `exclusiveMinimum`/`exclusiveMaximum`, [col\_vals\_in\_set()](Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set) becomes
  `enum`, [col\_vals\_regex()](Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex) becomes `pattern`, and
  [col\_vals\_str\_len()](Validate.col_vals_str_len.md#pointblank.Validate.col_vals_str_len) becomes `minLength`/`maxLength`.
* **dbt** (`"dbt"`): a `version: 2` document with one model named after the contract.
  [col\_vals\_not\_null()](Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null), [rows\_distinct()](Validate.rows_distinct.md#pointblank.Validate.rows_distinct), and
  [col\_vals\_in\_set()](Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set) become the generic tests `not_null`, `unique`, and
  `accepted_values`. [col\_vals\_not\_blank()](Validate.col_vals_not_blank.md#pointblank.Validate.col_vals_not_blank) becomes the dbt-utils test
  `not_empty_string` (and [col\_vals\_ne()](Validate.col_vals_ne.md#pointblank.Validate.col_vals_ne) with `value=""` becomes that
  test with `trim_whitespace: false`). Since dbt's test lets nulls pass, a `not_null` test is
  added unless the step has `na_pass=True`. A [rows\_distinct()](Validate.rows_distinct.md#pointblank.Validate.rows_distinct) step on
  several columns becomes the model-level dbt-utils test `unique_combination_of_columns`.
* **Open Data Contract Standard** (`"odcs"`): an ODCS v3.0.2 `DataContract` document with one
  schema object named after the contract, holding a property for each column (with a
  `logicalType` and the Pointblank type as its `physicalType`). The document's `version` is the
  version of the contract or [Validate](Validate.md#pointblank.Validate) object (or `"1.0.0"`), and its `status` is `"active"`.
  [col\_vals\_not\_null()](Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null) sets `required`,
  [rows\_distinct()](Validate.rows_distinct.md#pointblank.Validate.rows_distinct) on one column sets `unique`,
  [col\_vals\_in\_set()](Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set) becomes a `validValues` quality rule,
  [col\_vals\_regex()](Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex) becomes the `pattern` option,
  [col\_vals\_str\_len()](Validate.col_vals_str_len.md#pointblank.Validate.col_vals_str_len) becomes the `minLength`/`maxLength` options, and the
  comparison steps and [col\_vals\_between()](Validate.col_vals_between.md#pointblank.Validate.col_vals_between) become the
  `minimum`/`maximum` options (with `exclusiveMinimum`/`exclusiveMaximum` set for a bound that
  isn't inclusive).

Any other step, along with thresholds, actions, and owner information, isn't exported. Neither
is a step that doesn't check the table's values as they are: one with `pre=`, `segments=`, or
`missing=`, one that isn't active, a [col\_vals\_regex()](Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex) step with
`inverse=True`, a step whose bound isn't a number (such as a date, or another column given
with [col()](col.md#pointblank.col)), or one whose value or set of values isn't made of numbers, strings, and
booleans. When a column has several steps that set the same rule, the last one is used.

When `destination=` is given, the JSON Schema and Frictionless documents are written as JSON
and the dbt document as YAML. ODCS documents are written as JSON if the path ends in `.json`
and as YAML otherwise.

## Examples

Let's start with a [Contract](Contract.md#pointblank.Contract) for a table of orders. It has a schema with column types, a
description, and a mix of checks.

```{.python .cell-code}
import pointblank as pb
import json

orders_contract = pb.Contract(
    name="orders",
    description="One row per customer order.",
    schema=pb.Schema(order_id="Int64", status="String", amount="Float64"),
    steps=[
        pb.Step("col_vals_not_null", columns=["order_id", "status"]),
        pb.Step("rows_distinct", columns_subset="order_id"),
        pb.Step("col_vals_in_set", columns="status", set=["placed", "shipped", "returned"]),
        pb.Step("col_vals_between", columns="amount", left=0, right=10000),
    ],
)
```

Exporting it as a JSON Schema gives us a dictionary, which we can print with `json.dumps()`.

```{.python .cell-code}
orders_json_schema = pb.export_contract(orders_contract, format="json_schema")

print(json.dumps(orders_json_schema, indent=2))
```

```
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "title": "orders",
  "description": "One row per customer order.",
  "properties": {
    "order_id": {
      "type": "integer"
    },
    "status": {
      "type": "string",
      "enum": [
        "placed",
        "shipped",
        "returned"
      ]
    },
    "amount": {
      "type": "number",
      "minimum": 0,
      "maximum": 10000
    }
  },
  "required": [
    "order_id",
    "status"
  ]
}
```

The Pointblank types became JSON types, the not-null check filled the `required` list, the set
of statuses became an `enum`, and the range check became `minimum` and `maximum` values. The
[rows\_distinct()](Validate.rows_distinct.md#pointblank.Validate.rows_distinct) step was left out because JSON Schema has no way to say
that a value must be unique across records.

The same contract can be written out as a dbt `schema.yml` file. Here we write it to a
`models` directory (which is created if it doesn't exist) and print the file's contents.

```{.python .cell-code}
from pathlib import Path

pb.export_contract(orders_contract, "models/schema.yml", format="dbt")

print(Path("models/schema.yml").read_text())
```

```
version: 2
models:
- name: orders
  description: One row per customer order.
  columns:
  - name: order_id
    data_type: integer
    data_tests:
    - not_null
    - unique
  - name: status
    data_type: string
    data_tests:
    - not_null
    - accepted_values:
        values:
        - placed
        - shipped
        - returned
  - name: amount
    data_type: float
    data_tests: []
```

This time the uniqueness check is kept (as dbt's `unique` test) but the range check is not,
since dbt has no generic test for it. The `amount` column is still listed, with its type and an
empty list of tests.

An exported document can be imported again with [import\_contract()](import_contract.md#pointblank.import_contract). Doing so is a
quick way to see which rules survive the round trip.

```{.python .cell-code}
print(pb.import_contract(orders_json_schema).summary())
```

```
Contract Import Summary
  Format: json_schema
  Format version: https://json-schema.org/draft/2020-12/schema
  Columns detected: 3
  Constraints mapped: 5
  Coverage: 100%
```

All five constraints in the JSON Schema were mapped back, so the coverage is 100%. The range
check returns as two steps (one each for `minimum` and `maximum`), and the uniqueness check is
gone because it was dropped on export. Coverage measures how much of the *document* was
understood, not how much of the original contract survived. To find what an export loses,
compare the steps before and after.

## See Also

::: {.definition-list}

* [import\_contract()](import_contract.md#pointblank.import_contract)
  - Import an external definition into Pointblank.
* [list\_adapters()](list_adapters.md#pointblank.list_adapters)
  - List the formats available for import and export.
* [register\_adapter()](register_adapter.md#pointblank.register_adapter)
  - Add support for another format.
* [Contract](Contract.md#pointblank.Contract)
  - The declarative contract that exports most completely.

:::
