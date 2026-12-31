# Importing External Schemas

Many teams already have data schemas defined in other tools: JSON Schema files for API validation,
Frictionless Table Schemas for open data, dbt `schema.yml` files for analytics pipelines, or ODCS
data contracts for cross-team governance. Rather than manually rewriting these specifications as
Pointblank validation steps, you can **import** them directly.

The [`import_contract()`](../../reference/import_contract.md#pointblank.import_contract) function reads an external schema definition
and produces a [ContractImport](../../reference/ContractImport.md#pointblank.ContractImport) object containing everything Pointblank needs to validate data:
column types, constraints, and mapped validation steps. From there you can create a [Validate](../../reference/Validate.md#pointblank.Validate)
workflow, a [Contract](../../reference/Contract.md#pointblank.Contract) object, generate equivalent Python code, or produce a YAML definition, all
with a single function call.

# Quick Start

The fastest path from an external schema to running validation:

```{.python .cell-code}
import pointblank as pb
import polars as pl

# Define a JSON Schema (could also be loaded from a file)
user_schema = {
    "type": "object",
    "properties": {
        "user_id": {"type": "integer"},
        "email": {"type": "string", "format": "email"},
        "age": {"type": "integer", "minimum": 0, "maximum": 150},
        "status": {"type": "string", "enum": ["active", "inactive", "pending"]},
    },
    "required": ["user_id", "email"],
}

# Import the schema
result = pb.import_contract(user_schema, format="json_schema")

# Create sample data and validate
users = pl.DataFrame(
    {
        "user_id": [1, 2, 3, 4, 5],
        "email": [
            "alice@example.com",
            "bob@corp.io",
            "charlie@mail.org",
            "dave@startup.co",
            "eve@company.net",
        ],
        "age": [28, 34, 45, 22, 31],
        "status": ["active", "active", "inactive", "pending", "active"],
    }
)

result.to_validate(data=users).interrogate()
```

*\[Rich HTML output --- view on the documentation site\]*

That's it. The JSON Schema `minimum`, `maximum`, `enum`, `format`, and `required` keywords were
automatically translated into the appropriate Pointblank validation steps. Each keyword becomes a
dedicated validation check: `minimum` becomes [col\_vals\_ge()](../../reference/Validate.col_vals_ge.md#pointblank.Validate.col_vals_ge), `maximum`
becomes [col\_vals\_le()](../../reference/Validate.col_vals_le.md#pointblank.Validate.col_vals_le), `enum` becomes
[col\_vals\_in\_set()](../../reference/Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set), and so on. The schema's `required` array generates
[col\_vals\_not\_null()](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null) steps for each listed field, ensuring that null values
are caught at validation time. The other steps let nulls pass, since in JSON Schema only `required`
rules out a missing value.

# How It Works

The import process has three stages:

1.  **Parse**: the external schema is read (from a file path, a dict, or a Python object)
2.  **Map**: each constraint in the source format is translated to a Pointblank validation method
3.  **Package**: the results are stored in a [ContractImport](../../reference/ContractImport.md#pointblank.ContractImport) object with multiple output options

The [ContractImport](../../reference/ContractImport.md#pointblank.ContractImport) object is your bridge between the external world and Pointblank. It doesn't
execute anything on its own. Rather, it holds the *translated specification* and lets you choose
how to use it. This separation is intentional: you can inspect the translation results, check
for any warnings, and decide how to proceed before committing to a particular output format.

# The `ContractImport` Object

After calling [import\_contract()](../../reference/import_contract.md#pointblank.import_contract), you get back a [ContractImport](../../reference/ContractImport.md#pointblank.ContractImport) with these key
attributes and methods:

| Attribute / Method   | Description                                                                                                                             |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `.columns`           | List of `(column_name, dtype)` tuples detected from the source                                                                          |
| `.constraints`       | List of [MappedConstraint](../../reference/adapters.MappedConstraint.md#pointblank.adapters.MappedConstraint) objects (method + kwargs) |
| `.warnings`          | Messages about constraints that couldn't be translated                                                                                  |
| `.coverage`          | Fraction of source constraints successfully mapped (0.0--1.0)                                                                           |
| `.metadata`          | Extra metadata (title, description) from the source                                                                                     |
| `.to_validate(data)` | Build a [Validate](../../reference/Validate.md#pointblank.Validate) object ready for `.interrogate()`                                   |
| `.to_contract(name)` | Build a [Contract](../../reference/Contract.md#pointblank.Contract) object for pipeline use                                             |
| `.to_python()`       | Generate equivalent Python code as a string                                                                                             |
| `.to_yaml()`         | Generate Pointblank YAML configuration                                                                                                  |
| `.summary()`         | Return a human-readable summary                                                                                                         |

## Inspecting What Was Imported

Before running validation, it's often useful to inspect what the import produced:

```{.python .cell-code}
result = pb.import_contract(user_schema, format="json_schema")
print(result.summary())
```

```
Contract Import Summary
  Format: json_schema
  Columns detected: 4
  Constraints mapped: 6
  Coverage: 100%
```

If any constraints couldn't be mapped, they appear in `.warnings`:

```{.python .cell-code}
# A schema with an unmappable format
schema_with_date = {
    "type": "object",
    "properties": {
        "created_at": {"type": "string", "format": "date-time"},
    },
}
result = pb.import_contract(schema_with_date, format="json_schema")

if result.warnings:
    for w in result.warnings:
        print(f"⚠ {w}")

print(f"\nCoverage: {result.coverage:.0%}")
```

```
⚠ Column 'created_at': JSON Schema format 'date-time' has no Pointblank equivalent -- skipped.

Coverage: 0%
```

The `coverage` metric tells you what fraction of the source constraints were successfully
translated. A coverage of 100% means everything mapped cleanly; lower values mean some constraints
were skipped (with details in `warnings`). This transparency is important because no translation
between formats is perfect. By checking `coverage` and `warnings` before running validation, you
can be confident about exactly which parts of your original schema are being enforced and which
parts might need manual attention.

# Supported Formats

Pointblank ships with adapters for four widely-used schema and contract formats.

```{.python .cell-code}
pb.list_adapters()
```

```
{'dbt': {'class': 'DbtAdapter',
  'file_extensions': ['.yml', '.yaml'],
  'supports_import': True,
  'supports_export': True},
 'frictionless': {'class': 'FrictionlessAdapter',
  'file_extensions': ['.resource.json', '.datapackage.json'],
  'supports_import': True,
  'supports_export': True},
 'json_schema': {'class': 'JSONSchemaAdapter',
  'file_extensions': ['.schema.json'],
  'supports_import': True,
  'supports_export': True},
 'odcs': {'class': 'ODCSAdapter',
  'file_extensions': ['.odcs.yml', '.odcs.yaml', '.odcs.json'],
  'supports_import': True,
  'supports_export': True}}
```

In all four formats, a rule for the values (such as a minimum, a pattern, or a set of allowed
values) doesn't apply to nulls: only a required or not-null rule rules them out. The imported steps
work the same way. The comparison and pattern steps have `na_pass=True`, and `None` is added to the
set of a [col\_vals\_in\_set()](../../reference/Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set) step, so a null fails only the not-null check.

## JSON Schema

[JSON Schema](https://json-schema.org/) is a widely used format for describing the structure of JSON
data. Because tabular data (DataFrames) can be modeled as arrays of JSON objects, JSON Schema is a
natural fit for defining column-level constraints. The schema can be for one of those objects (a row
of the table) or for the whole array, with the schema of its rows as the `items`.

**Constraint mapping:**

| JSON Schema Keyword                                           | Pointblank Method                                                                                             |
| ------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `type: "integer"` / `"number"` / `"string"` / `"boolean"`     | Schema dtype check                                                                                            |
| `minimum`                                                     | [col\_vals\_ge()](../../reference/Validate.col_vals_ge.md#pointblank.Validate.col_vals_ge)                    |
| `maximum`                                                     | [col\_vals\_le()](../../reference/Validate.col_vals_le.md#pointblank.Validate.col_vals_le)                    |
| `exclusiveMinimum`                                            | [col\_vals\_gt()](../../reference/Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt)                    |
| `exclusiveMaximum`                                            | [col\_vals\_lt()](../../reference/Validate.col_vals_lt.md#pointblank.Validate.col_vals_lt)                    |
| `exclusiveMinimum: true` / `exclusiveMaximum: true` (draft 4) | Makes `minimum` / `maximum` exclusive                                                                         |
| `enum`                                                        | [col\_vals\_in\_set()](../../reference/Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set)       |
| `pattern`                                                     | [col\_vals\_regex()](../../reference/Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex)           |
| `minLength` / `maxLength` (of a string)                       | [col\_vals\_str\_len()](../../reference/Validate.col_vals_str_len.md#pointblank.Validate.col_vals_str_len)    |
| `format: "email"`                                             | `col_vals_within_spec(spec="email")`                                                                          |
| `format: "uri"`                                               | `col_vals_within_spec(spec="url")`                                                                            |
| `format: "ipv4"` / `"ipv6"`                                   | `col_vals_within_spec(spec="ipv4"/"ipv6")`                                                                    |
| `const`                                                       | [col\_vals\_eq()](../../reference/Validate.col_vals_eq.md#pointblank.Validate.col_vals_eq)                    |
| `required` (array of field names)                             | [col\_vals\_not\_null()](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null) |
| Other keywords (`multipleOf`, `format: "date"`, `allOf`, ...) | ⚠ Warning                                                                                                     |

A `required` property whose type allows `null` (such as `"type": ["string", "null"]`) doesn't get a
not-null step, and a property given as `anyOf` (or `oneOf`) of a schema and `{"type": "null"}` is
read as that schema with nulls allowed.

**Importing from a file:**

```python
# File-based import (auto-detects .schema.json extension)
result = pb.import_contract("models/user_profile.schema.json")
```

**Importing from a dict:**

```{.python .cell-code}
product_schema = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Product Catalog",
    "description": "Expected structure for product data",
    "type": "object",
    "properties": {
        "sku": {"type": "string", "pattern": "^[A-Z]{3}-[0-9]{4}$"},
        "price": {"type": "number", "exclusiveMinimum": 0},
        "category": {"type": "string", "enum": ["electronics", "clothing", "food", "other"]},
        "in_stock": {"type": "boolean"},
    },
    "required": ["sku", "price", "category"],
}

result = pb.import_contract(product_schema, format="json_schema")

# Inspect what was mapped
for c in result.constraints:
    print(f"  {c.method}({c.kwargs})")
```

```
  col_vals_not_null({'columns': 'sku'})
  col_vals_regex({'columns': 'sku', 'pattern': '^[A-Z]{3}-[0-9]{4}$', 'na_pass': True})
  col_vals_not_null({'columns': 'price'})
  col_vals_gt({'columns': 'price', 'value': 0, 'na_pass': True})
  col_vals_not_null({'columns': 'category'})
  col_vals_in_set({'columns': 'category', 'set': ['electronics', 'clothing', 'food', 'other', None]})
```

Each constraint from the JSON Schema has been translated into the corresponding Pointblank method
call. The `pattern` keyword on the `sku` field became a [col\_vals\_regex()](../../reference/Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex)
step, `exclusiveMinimum` became [col\_vals\_gt()](../../reference/Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt) (note the strict inequality),
and the three `required` fields each generated a [col\_vals\_not\_null()](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null) step.
You can iterate over `result.constraints` like this to verify the translation before running any
validation.

## Frictionless Data Table Schema

[Frictionless Data](https://frictionlessdata.io/) is a set of standards for describing and
packaging data. The **Table Schema** format is particularly well-suited for tabular data validation,
with explicit support for column types, constraints, and primary/foreign keys.

**Constraint mapping:**

| Frictionless Feature                                                | Pointblank Method                                                                                                                                                                                                                                   |
| ------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `type`                                                              | Schema dtype check                                                                                                                                                                                                                                  |
| `constraints.required: true`                                        | [col\_vals\_not\_null()](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null)                                                                                                                                       |
| `constraints.unique: true`                                          | [rows\_distinct()](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct)                                                                                                                                                     |
| `constraints.minimum` / `maximum`                                   | [col\_vals\_ge()](../../reference/Validate.col_vals_ge.md#pointblank.Validate.col_vals_ge) / [col\_vals\_le()](../../reference/Validate.col_vals_le.md#pointblank.Validate.col_vals_le)                                                             |
| `constraints.exclusiveMinimum` / `exclusiveMaximum`                 | [col\_vals\_gt()](../../reference/Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt) / [col\_vals\_lt()](../../reference/Validate.col_vals_lt.md#pointblank.Validate.col_vals_lt)                                                             |
| `constraints.enum`                                                  | [col\_vals\_in\_set()](../../reference/Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set)                                                                                                                                             |
| `constraints.pattern`                                               | [col\_vals\_regex()](../../reference/Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex), with the pattern anchored to the whole value                                                                                                   |
| `constraints.minLength` / `maxLength` (of a string)                 | [col\_vals\_str\_len()](../../reference/Validate.col_vals_str_len.md#pointblank.Validate.col_vals_str_len)                                                                                                                                          |
| `categories`                                                        | [col\_vals\_in\_set()](../../reference/Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set)                                                                                                                                             |
| `format: "email"` / `"uri"` (in a `string` field)                   | `col_vals_within_spec(spec="email"/"url")`                                                                                                                                                                                                          |
| `primaryKey`                                                        | [col\_vals\_not\_null()](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null) on each key column + [rows\_distinct()](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct) over all of them |
| `uniqueKeys`                                                        | [rows\_distinct()](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct) over the columns of each key                                                                                                                        |
| `foreignKeys`                                                       | ⚠ Warning (cross-table not yet supported)                                                                                                                                                                                                           |
| Other constraints and formats (`jsonSchema`, `format: "uuid"`, ...) | ⚠ Warning                                                                                                                                                                                                                                           |

**Importing a standalone Table Schema:**

```{.python .cell-code}
inventory_schema = {
    "fields": [
        {"name": "item_id", "type": "integer", "constraints": {"required": True, "unique": True}},
        {"name": "name", "type": "string", "constraints": {"required": True}},
        {"name": "quantity", "type": "integer", "constraints": {"minimum": 0}},
        {"name": "warehouse", "type": "string", "constraints": {"enum": ["NYC", "LAX", "ORD"]}},
    ],
    "primaryKey": "item_id",
}

result = pb.import_contract(inventory_schema, format="frictionless")
print(result.summary())
```

```
Contract Import Summary
  Format: frictionless
  Columns detected: 4
  Constraints mapped: 5
  Coverage: 100%
```

Notice how the `primaryKey` field generates both a not-null check and a uniqueness check for
`item_id`. This is the correct semantic interpretation: a primary key must always be present and
must uniquely identify each row. The field-level `constraints.required` and `constraints.unique`
ask for the same checks, and a check that's asked for more than once becomes a single step. With a
primary key of several fields, it's the combination of their values that must be unique, so a
single [rows\_distinct()](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct) step checks all of the key columns together.

**Importing from a Data Package:**

Data Packages bundle multiple resources (tables) together. You can select which resource to import
by name or index:

```{.python .cell-code}
data_package = {
    "name": "ecommerce-data",
    "resources": [
        {
            "name": "customers",
            "path": "customers.csv",
            "schema": {
                "fields": [
                    {"name": "id", "type": "integer", "constraints": {"required": True}},
                    {"name": "email", "type": "string"},
                ],
            },
        },
        {
            "name": "orders",
            "path": "orders.csv",
            "schema": {
                "fields": [
                    {"name": "order_id", "type": "integer", "constraints": {"required": True}},
                    {"name": "amount", "type": "number", "constraints": {"minimum": 0}},
                ],
            },
        },
    ],
}

# Import a specific resource by name
orders_import = pb.import_contract(data_package, format="frictionless", resource="orders")
print(f"Columns: {[name for name, _ in orders_import.columns]}")
print(f"Constraints: {len(orders_import.constraints)}")
```

```
Columns: ['order_id', 'amount']
Constraints: 2
```

The `resource=` parameter accepts either a string (the resource name) or an integer (the resource
index). When omitted, the first resource in the package is used. This makes it straightforward to
work with multi-table data packages where each table has its own schema definition.

A single Data Resource can be imported too, such as the `.resource.json` file that you get from
`frictionless describe orders.csv --json`. The `schema` of a resource is often written out in the
document, but it can also be the path of a file with the Table Schema (relative to the folder of the
document).

## dbt `schema.yml`

[dbt](https://www.getdbt.com/) (data build tool) is the standard for transformation workflows in
modern analytics stacks. dbt models declare column-level tests in `schema.yml` files, and Pointblank
can import these definitions directly.

**Constraint mapping:**

| dbt Feature                                                                | Pointblank Method                                                                                                                                                                                                                                   |
| -------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `data_type`                                                                | Schema dtype check                                                                                                                                                                                                                                  |
| `not_null` test                                                            | [col\_vals\_not\_null()](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null)                                                                                                                                       |
| `unique` test                                                              | [rows\_distinct()](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct)                                                                                                                                                     |
| `accepted_values` test                                                     | [col\_vals\_in\_set()](../../reference/Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set)                                                                                                                                             |
| Model-level `unique` or `dbt_utils.unique_combination_of_columns` test     | [rows\_distinct()](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct) over the columns                                                                                                                                    |
| `dbt_utils.not_empty_string` test                                          | [col\_vals\_not\_blank()](../../reference/Validate.col_vals_not_blank.md#pointblank.Validate.col_vals_not_blank) with `na_pass=True`                                                                                                                |
| `dbt_utils.not_empty_string` test with `trim_whitespace: false`            | [col\_vals\_ne()](../../reference/Validate.col_vals_ne.md#pointblank.Validate.col_vals_ne) with `value=""` and `na_pass=True`                                                                                                                       |
| `relationships` test                                                       | Warning (cross-table not yet supported)                                                                                                                                                                                                             |
| A test with a [where](../../reference/where.md#pointblank.where) condition | Warning (it checks only some rows)                                                                                                                                                                                                                  |
| `not_null` constraint                                                      | [col\_vals\_not\_null()](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null)                                                                                                                                       |
| `unique` constraint                                                        | [rows\_distinct()](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct)                                                                                                                                                     |
| `primary_key` constraint                                                   | [col\_vals\_not\_null()](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null) on each key column + [rows\_distinct()](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct) over all of them |
| `check`, `foreign_key`, and `custom` constraints                           | Warning                                                                                                                                                                                                                                             |

Both the newer `data_tests` key (dbt v1.8+) and the legacy `tests` key are supported, and a test's
arguments can be given directly or under `arguments:` (as dbt v1.10+ asks for). The name of a test
can also be given in a `test_name:` key. A test that's turned off with `enabled: false` is left out,
since dbt doesn't run it.

The dbt-utils test `not_empty_string` lets nulls pass and, by default, trims the values before
checking that they aren't `""`, so it finds the same strings as
[col\_vals\_not\_blank()](../../reference/Validate.col_vals_not_blank.md#pointblank.Validate.col_vals_not_blank). (Pointblank counts all Unicode whitespace as blank,
on every backend, whereas a database's `trim()` may only strip spaces.) With `trim_whitespace: false`, only the empty string fails. On export, [col\_vals\_not\_blank()](../../reference/Validate.col_vals_not_blank.md#pointblank.Validate.col_vals_not_blank)
becomes `not_empty_string`, plus a `not_null` test unless the step has `na_pass=True`.

The `constraints:` of a model contract are read for each column and for the model as a whole. A rule
that's given both as a test and as a constraint becomes a single step.

**Importing from a dict:**

```{.python .cell-code}
dbt_schema = {
    "version": 2,
    "models": [
        {
            "name": "orders",
            "description": "Cleaned order data",
            "columns": [
                {
                    "name": "order_id",
                    "data_type": "integer",
                    "data_tests": ["not_null", "unique"],
                },
                {
                    "name": "status",
                    "data_type": "string",
                    "data_tests": [
                        {"accepted_values": {"values": ["pending", "shipped", "delivered"]}}
                    ],
                },
                {
                    "name": "amount",
                    "data_type": "float",
                },
            ],
        }
    ],
}

result = pb.import_contract(dbt_schema, format="dbt")
print(result.summary())
```

```
Contract Import Summary
  Format: dbt
  Columns detected: 3
  Constraints mapped: 3
  Coverage: 100%
```

**Importing from a file:**

```python
# File-based import (auto-detects .yml / .yaml with dbt structure)
result = pb.import_contract("models/schema.yml", format="dbt")
```

**Selecting a specific model:**

When a `schema.yml` file contains multiple models, use the `model=` parameter to pick one:

```{.python .cell-code}
multi_model = {
    "version": 2,
    "models": [
        {"name": "users", "columns": [{"name": "id", "data_tests": ["not_null"]}]},
        {"name": "orders", "columns": [{"name": "order_id", "data_tests": ["not_null", "unique"]}]},
    ],
}

result = pb.import_contract(multi_model, format="dbt", model="orders")
print(f"Imported model: {result.metadata.get('title')}")
print(f"Constraints: {len(result.constraints)}")
```

```
Imported model: orders
Constraints: 2
```

dbt sources are also supported. When a file contains `sources` with `tables`, each table is treated
as a model candidate:

```python
result = pb.import_contract("sources.yml", format="dbt", model="raw_events")
```

## ODCS (Open Data Contract Standard)

The [Open Data Contract Standard](https://github.com/bitol-io/open-data-contract-standard) (ODCS)
is a vendor-neutral format for defining data contracts between producers and consumers. Pointblank
reads ODCS v3 documents, where the `schema` key holds a list of objects (tables) and each object has
a list of `properties` (columns), and also the older v2 documents, where the `dataset` key holds a
list of tables and each table has a list of `columns`.

**Constraint mapping (v3):**

| ODCS Feature                                                   | Pointblank Method                                                                                                                                                                                                                                                                          |
| -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `physicalType` (or `logicalType`)                              | Schema dtype check                                                                                                                                                                                                                                                                         |
| `required: true`                                               | [col\_vals\_not\_null()](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null)                                                                                                                                                                              |
| `unique: true`                                                 | [rows\_distinct()](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct)                                                                                                                                                                                            |
| `primaryKey: true`                                             | [col\_vals\_not\_null()](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null) on each key column + [rows\_distinct()](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct) over all of them (in the order of `primaryKeyPosition`) |
| `logicalTypeOptions.minimum` / `maximum`                       | [col\_vals\_ge()](../../reference/Validate.col_vals_ge.md#pointblank.Validate.col_vals_ge) / [col\_vals\_le()](../../reference/Validate.col_vals_le.md#pointblank.Validate.col_vals_le)                                                                                                    |
| `logicalTypeOptions.exclusiveMinimum` / `exclusiveMaximum`     | [col\_vals\_gt()](../../reference/Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt) / [col\_vals\_lt()](../../reference/Validate.col_vals_lt.md#pointblank.Validate.col_vals_lt)                                                                                                    |
| `logicalTypeOptions.pattern`                                   | [col\_vals\_regex()](../../reference/Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex)                                                                                                                                                                                        |
| `logicalTypeOptions.minLength` / `maxLength`                   | [col\_vals\_str\_len()](../../reference/Validate.col_vals_str_len.md#pointblank.Validate.col_vals_str_len)                                                                                                                                                                                 |
| Library quality rule `validValues`                             | [col\_vals\_in\_set()](../../reference/Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set)                                                                                                                                                                                    |
| Library quality rule `nullValues` (allowing none)              | [col\_vals\_not\_null()](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null)                                                                                                                                                                              |
| Library quality rule `duplicateCount` (allowing none)          | [rows\_distinct()](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct)                                                                                                                                                                                            |
| Other options and quality rules (`multipleOf`, SQL rules, ...) | ⚠ Warning                                                                                                                                                                                                                                                                                  |

**Constraint mapping (v2):**

| ODCS Feature                                                                            | Pointblank Method                                                                                                                                                                                                                                   |
| --------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `logicalType`                                                                           | Schema dtype check                                                                                                                                                                                                                                  |
| `isNullable: false`                                                                     | [col\_vals\_not\_null()](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null)                                                                                                                                       |
| `isUnique: true`                                                                        | [rows\_distinct()](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct)                                                                                                                                                     |
| `isPrimaryKey: true`                                                                    | [col\_vals\_not\_null()](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null) on each key column + [rows\_distinct()](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct) over all of them |
| `enum` / [values](../../reference/MetadataPackage.md#pointblank.MetadataPackage.values) | [col\_vals\_in\_set()](../../reference/Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set)                                                                                                                                             |
| `pattern`                                                                               | [col\_vals\_regex()](../../reference/Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex)                                                                                                                                                 |
| `minimum` / `maximum`                                                                   | [col\_vals\_ge()](../../reference/Validate.col_vals_ge.md#pointblank.Validate.col_vals_ge) / [col\_vals\_le()](../../reference/Validate.col_vals_le.md#pointblank.Validate.col_vals_le)                                                             |
| `minLength` / `maxLength`                                                               | [col\_vals\_str\_len()](../../reference/Validate.col_vals_str_len.md#pointblank.Validate.col_vals_str_len)                                                                                                                                          |
| Custom checks / SodaCL                                                                  | ⚠ Warning (no automatic mapping)                                                                                                                                                                                                                    |

**Importing an ODCS v3 contract:**

```{.python .cell-code}
odcs_contract = {
    "apiVersion": "v3.0.2",
    "kind": "DataContract",
    "id": "customer-data",
    "version": "1.0.0",
    "status": "active",
    "name": "Customer Data",
    "description": {"purpose": "Contract for customer records"},
    "schema": [
        {
            "name": "customers",
            "logicalType": "object",
            "properties": [
                {"name": "customer_id", "logicalType": "integer", "primaryKey": True},
                {
                    "name": "email",
                    "logicalType": "string",
                    "required": True,
                    "logicalTypeOptions": {"pattern": r"^[^@]+@[^@]+\.[^@]+$"},
                },
                {
                    "name": "tier",
                    "logicalType": "string",
                    "quality": [
                        {
                            "type": "library",
                            "rule": "validValues",
                            "validValues": ["free", "pro", "enterprise"],
                        }
                    ],
                },
                {
                    "name": "lifetime_value",
                    "logicalType": "number",
                    "logicalTypeOptions": {"minimum": 0},
                },
            ],
        }
    ],
}

result = pb.import_contract(odcs_contract, format="odcs")
print(result.summary())
```

```
Contract Import Summary
  Format: odcs
  Format version: v3.0.2
  Columns detected: 4
  Constraints mapped: 6
  Coverage: 100%
```

The primary key on `customer_id` gives both a not-null check and a uniqueness check, the
`logicalTypeOptions` give the pattern and the lower bound, and the `validValues` quality rule gives
the set of allowed tiers.

**Selecting a specific table:**

For contracts with several tables (schema objects in v3, dataset tables in v2), use `table=` with
the name of the table:

```python
result = pb.import_contract("contract.odcs.yml", format="odcs", table="orders")
```

**Importing from a file:**

```python
# YAML files
result = pb.import_contract("contracts/customer_data.odcs.yml", format="odcs")

# JSON files
result = pb.import_contract("contracts/customer_data.odcs.json", format="odcs")
```

# Output Options

Once you have a [ContractImport](../../reference/ContractImport.md#pointblank.ContractImport), you can use it in several ways depending on your workflow.

## Direct Validation with `.to_validate()`

The most common path is to get a [Validate](../../reference/Validate.md#pointblank.Validate) object, pass your data, and run it:

```{.python .cell-code}
schema = {
    "type": "object",
    "properties": {
        "temperature": {"type": "number", "minimum": -50, "maximum": 60},
        "humidity": {"type": "number", "minimum": 0, "maximum": 100},
        "station_id": {"type": "string"},
    },
    "required": ["temperature", "humidity", "station_id"],
}

weather_data = pl.DataFrame(
    {
        "temperature": [22.5, 18.3, -5.1, 35.0, 28.7],
        "humidity": [45.0, 78.2, 30.0, 92.5, 55.0],
        "station_id": ["WX-001", "WX-002", "WX-003", "WX-001", "WX-004"],
    }
)

imported = pb.import_contract(schema, format="json_schema")
imported.to_validate(data=weather_data).interrogate()
```

*\[Rich HTML output --- view on the documentation site\]*

The `.to_validate()` method returns a fully configured [Validate](../../reference/Validate.md#pointblank.Validate) object with all imported
constraints already applied as validation steps. You get the familiar validation report showing
pass/fail counts for each check. Because the [Validate](../../reference/Validate.md#pointblank.Validate) object is not yet interrogated when
created, you also have the option of adding additional validation steps before calling
`.interrogate()`.

You can also pass additional arguments to the [Validate](../../reference/Validate.md#pointblank.Validate) constructor:

```python
imported.to_validate(
    data=weather_data,
    tbl_name="weather_readings",
    label="Daily sensor check",
    thresholds=pb.Thresholds(warning=0.05, error=0.10),
)
```

Any keyword argument accepted by the [Validate](../../reference/Validate.md#pointblank.Validate) class can be passed through here, including
`tbl_name`, `label`, `thresholds`, `owner`, and `consumers`. This gives you full control over
how the validation is configured without needing to modify the import result.

## Creating a Reusable Contract with `.to_contract()`

If you want to store the imported schema as a Pointblank [Contract](../../reference/Contract.md#pointblank.Contract) for use in pipelines or
repeated validation:

```{.python .cell-code}
imported = pb.import_contract(inventory_schema, format="frictionless")
contract = imported.to_contract(name="inventory_check", version="1.0.0", owner="warehouse-team")
print(contract)
```

```
Contract(name='inventory_check', direction='source', version='1.0.0', schema=<defined>, steps=5)
```

The resulting [Contract](../../reference/Contract.md#pointblank.Contract) can be serialized to YAML, used in [Pipeline](../../reference/Pipeline.md#pointblank.Pipeline), or shared with other teams.
This is particularly valuable when you want to maintain a stable contract definition that outlives
the original external schema file. The [Contract](../../reference/Contract.md#pointblank.Contract) object carries all the metadata (version, owner,
description) that makes it suitable for team workflows and CI/CD pipelines.

## Generating Python Code with `.to_python()`

When you want to see (or save) the equivalent Pointblank Python code that would be generated from
the import:

```{.python .cell-code}
imported = pb.import_contract(user_schema, format="json_schema")
print(imported.to_python())
```

```
import pointblank as pb

validation = (
    pb.Validate(data=data)
    .col_schema_match(schema=pb.Schema(user_id="Int64", email="String", age="Int64", status="String"))
    .col_vals_not_null(columns="user_id")
    .col_vals_not_null(columns="email")
    .col_vals_within_spec(columns="email", spec="email", na_pass=True)
    .col_vals_ge(columns="age", value=0, na_pass=True)
    .col_vals_le(columns="age", value=150, na_pass=True)
    .col_vals_in_set(columns="status", set=["active", "inactive", "pending", None])
)

validation.interrogate()
```

The generated code is syntactically valid Python that you can copy directly into a script or
notebook. It uses the standard Pointblank method-chaining style, making it easy to read and modify.
This is especially useful for:

* understanding exactly what validation steps an import produces
* generating starter code that you can then customize
* documentation and onboarding (show teams what their schema "means" in validation terms)

Once you have the generated code, you can paste it into your project and modify it freely. Add
extra validation steps, remove checks that don't apply, or adjust parameter values. The generated
code has no dependency on the original schema file, so it serves as a clean handoff point between
the schema world and your Python codebase.

## Generating YAML with `.to_yaml()`

For workflows that use Pointblank's YAML-based validation:

```{.python .cell-code}
imported = pb.import_contract(user_schema, format="json_schema")
print(imported.to_yaml())
```

```
tbl: your_data
steps:
- col_schema_match:
    schema:
      columns:
      - - user_id
        - Int64
      - - email
        - String
      - - age
        - Int64
      - - status
        - String
- col_vals_not_null:
    columns:
    - user_id
    - email
- col_vals_within_spec:
    columns: email
    spec: email
    na_pass: true
- col_vals_ge:
    columns: age
    value: 0
    na_pass: true
- col_vals_le:
    columns: age
    value: 150
    na_pass: true
- col_vals_in_set:
    columns: status
    set:
    - active
    - inactive
    - pending
    - null
```

The YAML output follows Pointblank's validation YAML format, with each constraint appearing as a
separate step entry. You can save this output to a file and use it with `pb.yaml_interrogate()` or
`pb.validate_yaml()` for configuration-driven workflows where validation rules are managed as YAML
files rather than Python code. The table isn't part of an import, so replace the `your_data` of
`tbl:` with your own table, or give it to `pb.yaml_interrogate()` in `set_tbl=`.

# Exporting Contracts

The reverse operation (taking a Pointblank [Contract](../../reference/Contract.md#pointblank.Contract) or [Validate](../../reference/Validate.md#pointblank.Validate) object and writing it out in
an external format) is handled by [`export_contract()`](../../reference/export_contract.md#pointblank.export_contract):

```{.python .cell-code}
# Create a contract
contract = pb.Contract(
    name="sensor_data",
    schema=pb.Schema(temperature="Float64", humidity="Float64", station_id="String"),
    steps=[
        pb.Step("col_vals_ge", columns="temperature", value=-50),
        pb.Step("col_vals_le", columns="temperature", value=60),
        pb.Step("col_vals_ge", columns="humidity", value=0),
        pb.Step("col_vals_le", columns="humidity", value=100),
        pb.Step("col_vals_not_null", columns=["temperature", "humidity", "station_id"]),
    ],
)

# Export to JSON Schema
json_schema = pb.export_contract(contract, format="json_schema")
json_schema
```

```
{'$schema': 'https://json-schema.org/draft/2020-12/schema',
 'type': 'object',
 'title': 'sensor_data',
 'properties': {'temperature': {'type': 'number',
   'minimum': -50,
   'maximum': 60},
  'humidity': {'type': 'number', 'minimum': 0, 'maximum': 100},
  'station_id': {'type': 'string'}},
 'required': ['temperature', 'humidity', 'station_id']}
```

```{.python .cell-code}
# Export to Frictionless Table Schema
table_schema = pb.export_contract(contract, format="frictionless")
table_schema
```

```
{'fields': [{'name': 'temperature',
   'type': 'number',
   'constraints': {'minimum': -50, 'maximum': 60, 'required': True}},
  {'name': 'humidity',
   'type': 'number',
   'constraints': {'minimum': 0, 'maximum': 100, 'required': True}},
  {'name': 'station_id', 'type': 'string', 'constraints': {'required': True}}]}
```

```{.python .cell-code}
# Export to dbt schema.yml
dbt_doc = pb.export_contract(contract, format="dbt")
dbt_doc
```

```
{'version': 2,
 'models': [{'name': 'sensor_data',
   'columns': [{'name': 'temperature',
     'data_type': 'float',
     'data_tests': ['not_null']},
    {'name': 'humidity', 'data_type': 'float', 'data_tests': ['not_null']},
    {'name': 'station_id',
     'data_type': 'string',
     'data_tests': ['not_null']}]}]}
```

```{.python .cell-code}
# Export to ODCS
odcs_doc = pb.export_contract(contract, format="odcs")
odcs_doc
```

```
{'apiVersion': 'v3.0.2',
 'kind': 'DataContract',
 'id': 'sensor_data',
 'name': 'sensor_data',
 'version': '1.0.0',
 'status': 'active',
 'schema': [{'name': 'sensor_data',
   'logicalType': 'object',
   'properties': [{'name': 'temperature',
     'logicalType': 'number',
     'physicalType': 'Float64',
     'logicalTypeOptions': {'minimum': -50, 'maximum': 60},
     'required': True},
    {'name': 'humidity',
     'logicalType': 'number',
     'physicalType': 'Float64',
     'logicalTypeOptions': {'minimum': 0, 'maximum': 100},
     'required': True},
    {'name': 'station_id',
     'logicalType': 'string',
     'physicalType': 'String',
     'required': True}]}]}
```

Each format produces the output structure that is native to that standard. JSON Schema export
creates a valid `$schema`-annotated document with `properties`, `type`, and `required` fields.
Frictionless export creates a Table Schema with `fields` and `constraints` entries. dbt export
creates a `version: 2` document with models and column-level `data_tests` (and a
`dbt_utils.unique_combination_of_columns` test on the model for a
[rows\_distinct()](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct) step over several columns). ODCS export creates a v3.0.2
document with the table as a `schema` object whose `properties` hold the column types, `required`
and `unique` flags, `logicalTypeOptions` for bounds, patterns, and lengths, and `validValues`
quality rules for sets. All formats can be fed directly into tools that consume those standards.

Only the steps that each format can express are exported, and the others are left out. A step with
`pre=`, `segments=`, or `missing=`, or one that isn't active, doesn't check the values of the table
as they are, so it isn't written as a rule. The same goes for a regex step with `inverse=True`, a
bound that isn't a number (such as a date or a [col()](../../reference/col.md#pointblank.col) reference), and a value or a set that holds
something other than strings, numbers, and booleans. When several steps set the same rule for a
column (two minimums, say), the last one is used.

You can also write directly to a file:

```python
pb.export_contract(contract, "output/sensor_data.schema.json", format="json_schema")
pb.export_contract(contract, "output/sensor_data.resource.json", format="frictionless")
pb.export_contract(contract, "output/schema.yml", format="dbt")
pb.export_contract(contract, "output/sensor_data.odcs.yml", format="odcs")
```

When a `destination` path is provided, the output is written to that file (creating parent
directories as needed) and also returned from the function. This makes it convenient to both
persist the output and inspect it in the same call.

`<i class="callout-icon"></i>`{=html}

TipShortcut for JSON Schema

If you're working with a [Validate](../../reference/Validate.md#pointblank.Validate) object and want JSON Schema output specifically, you can use the
[`to_json_schema()`](../../reference/Validate.to_json_schema.md#pointblank.Validate.to_json_schema) convenience method directly on the [Validate](../../reference/Validate.md#pointblank.Validate)
object. It delegates to [export\_contract()](../../reference/export_contract.md#pointblank.export_contract) and additionally enriches the schema with
column type information inferred from the data. See the [Serializing Validation
Plans](../advanced-validation/plan-serialization.md#exporting-a-plan-as-json-schema) guide for
details.

# Round-Trip Fidelity

Importing a schema and then exporting it back should produce an equivalent result. This is important
for workflows where you maintain schemas in an external format but want to validate with Pointblank:

```{.python .cell-code}
# Start with a JSON Schema
original = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "minimum": 0, "maximum": 100},
        "grade": {"type": "string", "enum": ["A", "B", "C", "D", "F"]},
    },
    "required": ["score"],
}

# Import → Contract → Export
imported = pb.import_contract(original, format="json_schema")
contract = imported.to_contract(name="grades")
exported = pb.export_contract(contract, format="json_schema")

# The exported schema preserves the constraints
print(f"Original constraints on 'score': minimum={original['properties']['score']['minimum']}, "
      f"maximum={original['properties']['score']['maximum']}")
print(f"Exported constraints on 'score': minimum={exported['properties']['score'].get('minimum')}, "
      f"maximum={exported['properties']['score'].get('maximum')}")
```

```
Original constraints on 'score': minimum=0, maximum=100
Exported constraints on 'score': minimum=0, maximum=100
```

Round-trip fidelity is tested as part of Pointblank's test suite. The general guarantee is that
any constraint that can be expressed in both Pointblank and the target format will survive the
round trip. Constraints that are unique to one format (like JSON Schema's `$ref` or Pointblank's
`pre=` argument) may not survive, but the core numeric bounds, enum checks, null checks, and
pattern constraints will always round-trip cleanly.

# Auto-Detection

When the format is obvious from the source content, you can omit the `format=` parameter:

```{.python .cell-code}
# JSON Schema: detected by presence of "$schema" or "type" + "properties"
result = pb.import_contract({"type": "object", "properties": {"x": {"type": "integer"}}})
print(f"Detected: {result.source_format}")

# Frictionless: detected by presence of "fields" list
result = pb.import_contract({"fields": [{"name": "x", "type": "integer"}]})
print(f"Detected: {result.source_format}")

# dbt: detected by "models" or "sources" key
result = pb.import_contract({"version": 2, "models": [{"name": "t", "columns": []}]})
print(f"Detected: {result.source_format}")

# ODCS: detected by "kind": "DataContract"
result = pb.import_contract({
    "kind": "DataContract", "apiVersion": "v3.0.2",
    "schema": [{"name": "t", "properties": [{"name": "x", "logicalType": "integer"}]}],
})
print(f"Detected: {result.source_format}")
```

```
Detected: json_schema
Detected: frictionless
Detected: dbt
Detected: odcs
```

For file-based imports, the extension is also used for detection (`.schema.json` maps to JSON
Schema, `.resource.json` or `.datapackage.json` maps to Frictionless, `.odcs.yml` or `.odcs.json`
maps to ODCS). Note that `.yml` and `.yaml` extensions are shared between dbt and ODCS, so for YAML
files without a distinguishing extension, auto-detection falls through to content-based inspection.
When working with ambiguous files or dict inputs that could match multiple formats, it is best to
specify `format=` explicitly to avoid any possibility of misdetection.

# Combining Imports with Extra Checks

An imported schema gives you a baseline, but you can always add more Pointblank checks on top:

```{.python .cell-code}
imported = pb.import_contract(user_schema, format="json_schema")

# Start from the import but add custom checks
validation = (
    imported
    .to_validate(data=users, tbl_name="enriched_check")
    .col_vals_regex(columns="email", pattern=r".*\.(com|io|org|net|co)$")
    .rows_distinct(columns_subset="user_id")
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

This pattern works well when the external schema covers structural and type constraints, but your
team has additional business rules that only make sense in the Pointblank context. The imported
constraints form the foundation, and your additional `.col_vals_*()` or `.rows_*()` calls layer on
top. Because `.to_validate()` returns a standard [Validate](../../reference/Validate.md#pointblank.Validate) object, you have full access to the
entire Pointblank API for adding checks, setting thresholds, or attaching actions.

# Migration from Other Tools

A key use case for [import\_contract()](../../reference/import_contract.md#pointblank.import_contract) is **migration**: bringing existing validation
definitions from other tools into Pointblank without manual rewriting.

## Coming from JSON Schema

If your team uses JSON Schema for API validation and you want the same rules applied to DataFrames:

```python
# Your existing JSON Schema (maybe generated by your API framework)
result = pb.import_contract("api/schemas/user.schema.json")

# Now use it for DataFrame validation in your data pipeline
validation = result.to_validate(data=raw_users_df).interrogate()
```

This approach is particularly powerful when your API team already maintains JSON Schema definitions
for request/response validation. Those same schemas can now serve double duty: validating API
payloads at the service boundary and validating the resulting DataFrames in your analytics pipeline.
You get consistent enforcement across both layers without writing the rules twice.

## Coming from Frictionless

If you have data packages from open data sources or research datasets:

```python
# Import from an existing data package descriptor
result = pb.import_contract("data/datapackage.json", resource="observations")

# Validate the actual CSV data against the declared schema
validation = result.to_validate(data=observations_df).interrogate()
```

Frictionless Data Packages are common in open data portals, government datasets, and academic
research repositories. By importing their Table Schemas directly, you can validate downloaded data
against its declared structure without needing to manually inspect the descriptor file and rewrite
each constraint. This is especially valuable when working with unfamiliar datasets where the schema
descriptor is your primary documentation of what the data should contain.

## Coming from dbt

If your analytics team maintains dbt models with schema tests:

```python
# Import the tests from your dbt schema.yml
result = pb.import_contract("models/schema.yml", format="dbt", model="orders")

# Now validate source data before it reaches dbt
validation = result.to_validate(data=raw_orders_df).interrogate()
```

This is really valuable for "shift-left" validation: catching data quality issues in raw source data
before it enters the dbt transformation pipeline. Your dbt schema tests define what the transformed
data should look like. Importing those same rules into Pointblank lets you apply them at the
ingestion boundary.

## Coming from ODCS

If your organization uses the Open Data Contract Standard for cross-team data governance:

```python
# Import a data contract
result = pb.import_contract("contracts/customer_data.odcs.yml", format="odcs")

# Validate data against the contract
validation = result.to_validate(data=customer_df).interrogate()
```

ODCS contracts are increasingly used in data mesh architectures where domain teams publish contracts
for their data products. Importing these contracts into Pointblank lets consumers validate incoming
data against the producer's declared contract, without needing to manually rewrite the constraints.

## Generating a Starting Point

Even if you don't plan to keep using the external format, importing is a great way to bootstrap
a Pointblank contract:

```python
# Import from your existing schema
imported = pb.import_contract("legacy_schema.json", format="json_schema")

# Save as a YAML contract you'll maintain going forward
contract = imported.to_contract(name="my_table", version="1.0.0")
contract.to_yaml("contracts/my_table.yaml")
```

Now you have a Pointblank-native contract that you can extend and evolve independently of the
original source. You can add new validation steps, adjust thresholds, or incorporate business rules
that go beyond what the original schema format could express.

# Conclusion

The contract import/export system lets you bridge the gap between external schema definitions and
Pointblank's validation engine. Rather than maintaining duplicate specifications across tools, you
can keep your source of truth in whichever format suits your team and import it into Pointblank
whenever you need runtime validation. The key points to remember:

* Use `pb.import_contract()` to read external schemas and translate them into Pointblank checks
* The [ContractImport](../../reference/ContractImport.md#pointblank.ContractImport) object gives you multiple output options: direct validation, reusable
  contracts, generated Python code, or YAML
* Check `.coverage` and `.warnings` to understand how completely the translation covered your
  original schema
* Use `pb.export_contract()` to write Pointblank contracts back to external formats for sharing
  with other tools
* Combine imports with additional Pointblank-specific checks for the most thorough validation
  coverage

Whether you are migrating from another validation tool, bootstrapping contracts from existing
schemas, or maintaining interoperability with external systems, the adapter framework gives you a
clean path between external specifications and Pointblank's validation engine. The four built-in
adapters (JSON Schema, Frictionless, dbt, and ODCS) cover the most common schema formats in the data
ecosystem. And if you need to support a proprietary format, the custom adapter system (covered in
the next section) makes it straightforward to extend the framework.
