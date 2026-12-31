# import\_contract()

Import a contract or schema written in another format.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/adapters/_api.py#L9-L302)

```python
import_contract(
    source,
    *,
    format=None,
    **kwargs,
)
```

Data is often already described somewhere outside of Pointblank: a JSON Schema for an API
payload, a Frictionless Table Schema inside a Data Package, the `schema.yml` file of a dbt
project, or an Open Data Contract Standard (ODCS) document. [import\_contract()](import_contract.md#pointblank.import_contract)
reads such a definition and translates its rules into Pointblank validation steps. That way the
existing definition can be checked against real data without rewriting it by hand, and the rules
stay in the place where they're already maintained.

The result is a [`ContractImport`](ContractImport.md#pointblank.ContractImport) object. It holds the column
names and types, the mapped constraints, any metadata from the source (such as a title and a
description), and a warning for every rule that has no Pointblank equivalent. From there you
can:

* get a [`Validate`](Validate.md#pointblank.Validate) object, ready to interrogate, with
  [`to_validate()`](ContractImport.md#pointblank.ContractImport.to_validate)
* get a reusable [`Contract`](Contract.md#pointblank.Contract) (for a
  [`Pipeline`](Pipeline.md#pointblank.Pipeline), or to save as YAML) with
  [`to_contract()`](ContractImport.md#pointblank.ContractImport.to_contract)
* generate equivalent Python code with
  [`to_python()`](ContractImport.md#pointblank.ContractImport.to_python)
* review what was and wasn't translated with
  [`summary()`](ContractImport.md#pointblank.ContractImport.summary)

The reverse direction is handled by [`export_contract()`](export_contract.md#pointblank.export_contract).
Support for further formats can be added with
[`register_adapter()`](register_adapter.md#pointblank.register_adapter).

## Parameters

::: {.definition-list}

* `source: Any`
  - The definition to import. This can be a path to a file, given as a string, or a dictionary
    holding content that has already been loaded (e.g., with `json.load()` or
    `yaml.safe_load()`). `pathlib.Path` objects aren't accepted, so pass `str(path)` instead.
* `format: str | None = None`
  - The name of the adapter to use: `"json_schema"`, `"frictionless"`, `"dbt"`, or `"odcs"`
    for the built-in formats, or the name of a custom adapter. If `None` (the default), the
    format is detected from the file name or the content (see the *Format Detection* section).
* `**kwargs: Any`
  - Options for the adapter. The Frictionless adapter takes `resource=` (the name or position
    of the resource to use in a Data Package), the dbt adapter takes `model=` (the name of a
    model or source table), and the ODCS adapter takes `table=` (the name or physical name of a
    schema object, or the name of a v2 dataset table).
    Each defaults to the first entry in the document. The JSON Schema adapter takes no
    options. Options that an adapter doesn't recognize are ignored.

:::

## Returns

::: {.definition-list}

* `ContractImport`
  - The imported columns, constraints, metadata, and warnings, along with methods for turning
    them into a [Validate](Validate.md#pointblank.Validate) object, a [Contract](Contract.md#pointblank.Contract), Python code, or a text summary.

:::

## Raises

::: {.definition-list}

* `ValueError`
  - If the format can't be detected, if no adapter is registered under `format=`, or if the
    adapter doesn't support importing. Adapters also raise `ValueError` when the document lacks
    the content they need (e.g., a dbt file with no models) or when a `resource=`, `model=`, or
    `table=` value doesn't match anything in it.
* `FileNotFoundError`
  - If `source` is a path to a file that doesn't exist.

:::

## Supported Formats

Each built-in adapter reads the column names and types and the following rules. In all of these
formats a rule for the values (such as a minimum or a set of allowed values) doesn't apply to
nulls, which only a required or not-null rule rules out. So the steps made from them let nulls
pass: the comparison and pattern steps have `na_pass=True`, and `None` is added to the set of
a [col\_vals\_in\_set()](Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set) step.

* **JSON Schema** (`"json_schema"`): the `properties` of an object schema, or of the `items` of
  an array of objects, become the columns.
  `required` maps to [col\_vals\_not\_null()](Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null) (unless the property's type
  allows `null`), `minimum`/`maximum` to
  [col\_vals\_ge()](Validate.col_vals_ge.md#pointblank.Validate.col_vals_ge)/ [col\_vals\_le()](Validate.col_vals_le.md#pointblank.Validate.col_vals_le),
  `exclusiveMinimum`/`exclusiveMaximum` to
  [col\_vals\_gt()](Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt)/[col\_vals\_lt()](Validate.col_vals_lt.md#pointblank.Validate.col_vals_lt) (in draft 4, where
  they're `true` or `false`, they make `minimum`/`maximum` exclusive), `enum` to
  [col\_vals\_in\_set()](Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set), `pattern` to
  [col\_vals\_regex()](Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex), `minLength`/`maxLength` to
  [col\_vals\_str\_len()](Validate.col_vals_str_len.md#pointblank.Validate.col_vals_str_len), and `const` to
  [col\_vals\_eq()](Validate.col_vals_eq.md#pointblank.Validate.col_vals_eq). The `format` values `email`, `uri`, `ipv4`, and `ipv6`
  map to [col\_vals\_within\_spec()](Validate.col_vals_within_spec.md#pointblank.Validate.col_vals_within_spec); other formats (such as `date`) produce
  a warning. A property given as `anyOf` (or `oneOf`) of a schema and `{"type": "null"}` is read
  as that schema with nulls allowed. The `title` and `description` keywords are kept as metadata
  and `$schema` is recorded as the source version.
* **Frictionless Table Schema** (`"frictionless"`): a standalone Table Schema (with `fields`), a
  Data Resource (with a `schema`, or the path of its file relative to the document), or a Data
  Package (with `resources`). The field constraints `required`, `unique`, `minimum`,
  `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `minLength`, `maxLength`, `enum`, and
  `pattern` are mapped, and a `primaryKey` becomes
  [col\_vals\_not\_null()](Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null) on each key column plus
  [rows\_distinct()](Validate.rows_distinct.md#pointblank.Validate.rows_distinct) over all of them. Each of the `uniqueKeys` becomes a
  [rows\_distinct()](Validate.rows_distinct.md#pointblank.Validate.rows_distinct) step, and the `categories` of a field and the `email`
  and `uri` formats of a string field are mapped as well. Foreign keys produce a warning.
* **dbt** (`"dbt"`): the models and source tables of a `schema.yml` file. The column tests
  `not_null`, `unique`, and `accepted_values` are mapped (from either `data_tests:` or the older
  `tests:` key, with their arguments given directly or under `arguments:`), as is a model-level
  `unique` or `dbt_utils.unique_combination_of_columns` test with `combination_of_columns`. The
  dbt-utils test `not_empty_string` becomes [col\_vals\_not\_blank()](Validate.col_vals_not_blank.md#pointblank.Validate.col_vals_not_blank) with
  `na_pass=True` (dbt's test lets nulls pass), or, with `trim_whitespace: false`,
  [col\_vals\_ne()](Validate.col_vals_ne.md#pointblank.Validate.col_vals_ne) with `value=""`. A test with a [where](where.md#pointblank.where) condition checks
  only some of the rows, so it produces a warning, as do `relationships` and any other tests. The
  `constraints:` of a model contract are mapped too, for a column or for the model: `not_null`,
  `unique`, and `primary_key` (the other types, such as `check` and `foreign_key`, produce a
  warning). The model name becomes the title.
* **Open Data Contract Standard** (`"odcs"`): ODCS v3 documents, with a `schema:` list of
  objects (tables) and their `properties` (columns), and the older v2 documents, with a
  `dataset:` list of tables and their `columns`. In v3, `required`, `unique`, `primaryKey` (in
  the order of `primaryKeyPosition`), and the `logicalTypeOptions` `minimum`, `maximum`,
  `exclusiveMinimum`, `exclusiveMaximum`, and `pattern` are mapped, as are the library quality
  rules for valid values, nulls, and duplicates that allow none; the column type comes from
  `physicalType` (or `logicalType`). In v2, `isNullable: false`, `isUnique`, `isPrimaryKey`,
  `enum` (or [values](MetadataPackage.md#pointblank.MetadataPackage.values)), `pattern`, and `minimum`/`maximum` are mapped. Other options and quality
  rules (such as SQL rules) produce a warning.

## Format Detection

When `format=` isn't given, a file path is first matched against the file extensions of the
registered adapters: `.schema.json` (JSON Schema), `.resource.json` and `.datapackage.json`
(Frictionless), `.yml` and `.yaml` (dbt), and `.odcs.yml`, `.odcs.yaml`, and `.odcs.json`
(ODCS). The longest one that matches is used, so `orders.odcs.yml` is read as an ODCS document.
If no extension matches, or only a plain one that several formats can have (such as `.yml`),
each adapter in turn inspects the content of the file or dictionary (e.g., a `fields` list
identifies a Table Schema, a `models` list a dbt file, and `kind: DataContract` an ODCS
document). Use [`list_adapters()`](list_adapters.md#pointblank.list_adapters) to see the registered formats and
their extensions.

## Coverage And Warnings

Not every rule in an external format can be expressed as a Pointblank validation step. When an
adapter finds a rule it can't translate (such as `multipleOf` in a JSON Schema), it adds a
message to `warnings` and leaves the rule out. The `coverage` value is the share of the rules
that were translated, so `1.0` means nothing was dropped. Parts of a document that aren't rules
for the data (such as a description or examples) are skipped without a warning. A rule that
appears more than once (such as a column that's both required and part of a primary key)
becomes a single step.

## Examples

Suppose an API team publishes a JSON Schema for user profiles and we want to check a table of
profiles against it. The schema can be passed as a dictionary (here it's written inline, but it
would usually come from `json.load()`). Because it has a `$schema` key, the format is detected
without needing `format=`.

```{.python .cell-code}
import pointblank as pb
import polars as pl

user_schema = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "user_profile",
    "description": "A registered user of the app.",
    "type": "object",
    "properties": {
        "user_id": {"type": "integer", "minimum": 1},
        "email": {"type": "string", "format": "email"},
        "country": {"type": "string", "pattern": "^[A-Z]{2}$"},
        "plan": {"type": "string", "enum": ["free", "pro", "team"]},
    },
    "required": ["user_id", "email"],
}

imported = pb.import_contract(user_schema)

imported
```

```
ContractImport(format='json_schema', columns=4, constraints=6, coverage=100%)
```

The printed form gives the counts at a glance: four columns, six constraints, and nothing left
untranslated. The [`summary()`](ContractImport.md#pointblank.ContractImport.summary) method gives a little more
detail, including the version of the source specification.

```{.python .cell-code}
print(imported.summary())
```

```
Contract Import Summary
  Format: json_schema
  Format version: https://json-schema.org/draft/2020-12/schema
  Columns detected: 4
  Constraints mapped: 6
  Coverage: 100%
```

Now let's validate some data. The [`to_validate()`](ContractImport.md#pointblank.ContractImport.to_validate)
method builds a [Validate](Validate.md#pointblank.Validate) object with a schema check followed by one step per constraint, and
it accepts the usual [Validate](Validate.md#pointblank.Validate) arguments such as `tbl_name=` and `label=`.

```{.python .cell-code}
users = pl.DataFrame(
    {
        "user_id": [1, 2, 3, 0],
        "email": ["ana@example.com", "ben@example", "cy@example.org", None],
        "country": ["US", "CA", "gb", "DE"],
        "plan": ["free", "pro", "enterprise", "team"],
    }
)

imported.to_validate(users, tbl_name="users", label="Checks from user_profile").interrogate()
```

*\[Rich HTML output --- view on the documentation site\]*

The table has the right columns and types, so the schema check passes. The remaining failures
come straight from the JSON Schema rules: a `user_id` of `0` (below the minimum of `1`), a
missing email (which fails the `required` check, while the `email` format check lets it pass,
as JSON Schema does), an email without a valid domain, a lowercase country code, and a plan
that isn't in the `enum`.

Files work the same way. In this next example a dbt `schema.yml` file with two models is
written to the working directory. The `.yml` extension identifies it as a dbt file, and
`model=` picks the model to import (without it, the first model would be used).

```{.python .cell-code}
from pathlib import Path

dbt_yml = '''
version: 2
models:
  - name: customers
    columns:
      - name: customer_id
        data_tests: [not_null, unique]
  - name: orders
    description: One row per order.
    columns:
      - name: order_id
        data_type: integer
        data_tests: [not_null, unique]
      - name: customer_id
        data_type: integer
        data_tests:
          - not_null
          - relationships:
              to: ref('customers')
              field: customer_id
      - name: status
        data_type: varchar(20)
        data_tests:
          - accepted_values:
              values: [placed, shipped, returned]
'''

Path("schema.yml").write_text(dbt_yml)

orders_import = pb.import_contract("schema.yml", model="orders")

print(orders_import.summary())
```

```
Contract Import Summary
  Format: dbt
  Source: schema.yml
  Columns detected: 3
  Constraints mapped: 4
  Coverage: 80%
  Warnings (1):
    - Column 'customer_id': relationship test (customer_id → ref('customers').customer_id) skipped (cross-table validation not supported).
```

Four of the five tests were translated. The `relationships` test checks values against another
model, which a single-table validation can't do, so it was reported as a warning and the
coverage is 80%. Note also that the dbt type `varchar(20)` was read as Pointblank's `String`
type.

The import can also be turned into a [Contract](Contract.md#pointblank.Contract) with
[`to_contract()`](ContractImport.md#pointblank.ContractImport.to_contract), which accepts any [Contract](Contract.md#pointblank.Contract)
argument. Printing the contract as YAML shows that the schema, the steps, and the model's
description were all carried over.

```{.python .cell-code}
orders_contract = orders_import.to_contract(name="orders", owner="analytics")

print(orders_contract.to_yaml())
```

```
contract:
  name: orders
  owner: analytics
  description: One row per order.
  schema:
    order_id: Int64
    customer_id: Int64
    status: String
  steps:
  - col_vals_not_null:
      columns: order_id
  - rows_distinct:
      columns_subset: order_id
  - col_vals_not_null:
      columns: customer_id
  - col_vals_in_set:
      columns: status
      set:
      - placed
      - shipped
      - returned
      - null
```

The contract now has a name and an owner, and the dbt model's four translated tests are its
steps. From here it works like any other contract: it can be saved as YAML next to the dbt
project, enforced with [`Contract.validate()`](pointblank.Contract.validate.md), or used as a
boundary in a [`Pipeline`](Pipeline.md#pointblank.Pipeline).

## See Also

::: {.definition-list}

* [export\_contract()](export_contract.md#pointblank.export_contract)
  - Export a [Validate](Validate.md#pointblank.Validate) object or [Contract](Contract.md#pointblank.Contract) to an external format.
* [ContractImport](ContractImport.md#pointblank.ContractImport)
  - The object returned by this function.
* [list\_adapters()](list_adapters.md#pointblank.list_adapters)
  - List the formats available for import and export.
* [register\_adapter()](register_adapter.md#pointblank.register_adapter)
  - Add support for another format.
* [Contract](Contract.md#pointblank.Contract)
  - Pointblank's own declarative contract.

:::
