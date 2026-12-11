# Validate.to\_json\_schema()

Export this validation plan as a JSON Schema document.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L25833-L25942)

```python
Validate.to_json_schema(path=None)
```

The [to\_json\_schema()](Validate.to_json_schema.md#pointblank.Validate.to_json_schema) method walks the validation steps and maps each one to its closest
JSON Schema equivalent. This lets you share your validation rules as a portable,
language-neutral schema that tools across many ecosystems can consume.

When the [Validate](Validate.md#pointblank.Validate) object has data attached, the schema is enriched with column type
information inferred from the data (e.g., `"type": "integer"` for Int64 columns).

## Parameters

::: {.definition-list}

* `path: str | Path | None = None`
  - An optional file path. If provided, the JSON Schema is written to this file (parent
    directories are created as needed) in addition to being returned.

:::

## Returns

::: {.definition-list}

* `dict[str, Any]`
  - The JSON Schema document as a dictionary. This is a valid JSON Schema that can be
    serialized with `json.dumps()` or consumed by any JSON Schema validator.

:::

## Supported Mappings

The following validation methods have direct JSON Schema equivalents:

| Pointblank method                                                                                      | JSON Schema keyword                                     |
| ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------- |
| [col\_vals\_not\_null()](Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null)          | `required`                                              |
| [col\_vals\_gt()](Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt)                             | `exclusiveMinimum`                                      |
| [col\_vals\_ge()](Validate.col_vals_ge.md#pointblank.Validate.col_vals_ge)                             | `minimum`                                               |
| [col\_vals\_lt()](Validate.col_vals_lt.md#pointblank.Validate.col_vals_lt)                             | `exclusiveMaximum`                                      |
| [col\_vals\_le()](Validate.col_vals_le.md#pointblank.Validate.col_vals_le)                             | `maximum`                                               |
| [col\_vals\_eq()](Validate.col_vals_eq.md#pointblank.Validate.col_vals_eq)                             | `const`                                                 |
| [col\_vals\_in\_set()](Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set)                | `enum`                                                  |
| [col\_vals\_between()](Validate.col_vals_between.md#pointblank.Validate.col_vals_between)              | `minimum` + `maximum`                                   |
| [col\_vals\_regex()](Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex)                    | `pattern`                                               |
| [col\_vals\_not\_blank()](Validate.col_vals_not_blank.md#pointblank.Validate.col_vals_not_blank)       | `pattern` (`\S`), and `required` without `na_pass=True` |
| [col\_vals\_within\_spec()](Validate.col_vals_within_spec.md#pointblank.Validate.col_vals_within_spec) | `format`                                                |

Steps with no JSON Schema equivalent (e.g., [rows\_distinct()](Validate.rows_distinct.md#pointblank.Validate.rows_distinct),
[tbl\_match()](Validate.tbl_match.md#pointblank.Validate.tbl_match), [col\_vals\_outside()](Validate.col_vals_outside.md#pointblank.Validate.col_vals_outside)) are
silently skipped.

## Examples

Let's write a validation plan for a table of user accounts and export it as JSON Schema.

```{.python .cell-code}
import pointblank as pb
import polars as pl
import json

accounts = pl.DataFrame(
    {
        "name": ["Ana", "Ben", "Chloé"],
        "age": [34, 27, 45],
        "status": ["active", "inactive", "active"],
    }
)

validation = (
    pb.Validate(data=accounts)
    .col_vals_gt(columns="age", value=0)
    .col_vals_not_null(columns="name")
    .col_vals_in_set(columns="status", set=["active", "inactive"])
    .rows_distinct()
)

schema = validation.to_json_schema()

print(json.dumps(schema, indent=2))
```

```
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "properties": {
    "age": {
      "exclusiveMinimum": 0,
      "type": "integer"
    },
    "name": {
      "type": "string"
    },
    "status": {
      "enum": [
        "active",
        "inactive"
      ],
      "type": "string"
    }
  },
  "required": [
    "name"
  ]
}
```

Each column has a property: `age > 0` became `exclusiveMinimum`, the set of statuses
became `enum`, and the not-null check on `name` put it in `required`. The `type` of each
property comes from the data attached to the plan. The
[`rows_distinct()`](Validate.rows_distinct.md#pointblank.Validate.rows_distinct) step has no JSON Schema
equivalent (a schema describes one record at a time), so it isn't in the output. Since the
result is a standard schema, it can be given to any JSON Schema validator, for example to
check records in an API before they're loaded into the table. With `path=`, the schema is
also written to a file.
