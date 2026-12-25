# Importing Metadata from External Standards

Many data files carry rich metadata that goes beyond raw values: variable labels describing what
each column means, value labels mapping codes to human-readable categories, controlled
terminologies defining permitted values, and constraints specifying valid ranges and formats. This
metadata lives in files like SPSS `.sav` archives, CDISC Define-XML documents, and Frictionless
Data Packages, and it represents a significant investment in documenting data expectations.

Pointblank's metadata import system reads these external descriptions and converts them into
validation workflows automatically. Rather than manually translating a Define-XML specification
or an SPSS codebook into validation code, you can call [import\_metadata()](../../reference/import_metadata.md#pointblank.import_metadata) and let Pointblank
generate the appropriate checks for you. The result is a [MetadataImport](../../reference/MetadataImport.md#pointblank.MetadataImport) object that bridges
between domain-specific formats and Pointblank's validation engine.

# Quick Start

The fastest path from a metadata file to a running validation uses three steps: import the metadata,
provide your data, and call [`to_validate()`](../../reference/pointblank.MetadataImport.to_validate.md). Here is the basic
pattern:

```python
import pointblank as pb

# Import metadata from any supported format
meta = pb.import_metadata("define.xml", format="cdisc_define")

# Convert to a validation workflow and run it
validation = meta.to_validate(data=my_dataframe).interrogate()
```

The [import\_metadata()](../../reference/import_metadata.md#pointblank.import_metadata) function is the single entry point for all supported formats. It returns
a [MetadataImport](../../reference/MetadataImport.md#pointblank.MetadataImport) object containing parsed variable definitions, codelists, missing value codes,
and dataset-level metadata. From there, you can generate a [Schema](../../reference/Schema.md#pointblank.Schema), a full [Validate](../../reference/Validate.md#pointblank.Validate) workflow,
or inspect individual variables and their constraints.

# Supported Formats

Pointblank can import metadata from a range of domain-specific standards. Each format is handled
by a dedicated reader that understands the structure and semantics of that standard.

| Format                         | Description                                         | File Types         |
| ------------------------------ | --------------------------------------------------- | ------------------ |
| `spss` / `sav`                 | SPSS variable labels, value labels, missing codes   | `.sav`, `.zsav`    |
| `xpt` / `sas`                  | SAS Transport variable labels and formats           | `.xpt`             |
| `stata` / `dta`                | Stata variable labels and value labels              | `.dta`             |
| `frictionless` / `datapackage` | Frictionless Data Package schemas and constraints   | `.json`            |
| `table_schema`                 | Standalone Frictionless Table Schema                | `.json`            |
| `csvw`                         | W3C CSV on the Web metadata                         | `.json`, `.jsonld` |
| `cdisc_define` / `define_xml`  | CDISC Define-XML variable definitions and codelists | `.xml`             |
| `cdisc_ct`                     | CDISC Controlled Terminology packages               | `.xml`             |
| `cdisc_sdtm`                   | SDTM domain validation templates                    | (built-in)         |
| `cdisc_adam`                   | ADaM dataset validation templates                   | (built-in)         |

The format can be specified explicitly or auto-detected from the file extension in many cases.
For ambiguous formats (like XML files that could be Define-XML or Controlled Terminology),
Pointblank inspects the file content to determine the correct reader.

# The `MetadataImport` Object

Every call to [import\_metadata()](../../reference/import_metadata.md#pointblank.import_metadata) returns a [MetadataImport](../../reference/MetadataImport.md#pointblank.MetadataImport) instance. This object holds all
the information extracted from the source file, organized into a structure that Pointblank can
work with. Understanding its components helps you get the most out of imported metadata.

The key attributes are:

| Attribute             | Type                     | Description                                                |
| --------------------- | ------------------------ | ---------------------------------------------------------- |
| `source_format`       | `str`                    | Which format was parsed (e.g., `"spss"`, `"cdisc_define"`) |
| `source_path`         | `str` or `None`          | File path that was read                                    |
| `dataset_name`        | `str` or `None`          | Name of the dataset from the metadata                      |
| `dataset_label`       | `str` or `None`          | Human-readable dataset label                               |
| `variables`           | `list[VariableMetadata]` | Per-variable metadata (labels, constraints, types)         |
| `codelists`           | `dict[str, Codelist]`    | Named controlled terminologies / value sets                |
| `missing_value_codes` | `dict[str, list]`        | Sentinel values that indicate missingness                  |

Each [VariableMetadata](../../reference/VariableMetadata.md#pointblank.VariableMetadata) object describes a single column, including its name, data type, label,
and any constraints that were defined in the source file. Constraints are automatically mapped
to Pointblank validation methods when you call [to\_validate()](../../reference/pointblank.MetadataImport.to_validate.md).

# Converting to a Schema

The [to\_schema()](../../reference/pointblank.MetadataImport.to_schema.md) method produces a Pointblank [Schema](../../reference/Schema.md#pointblank.Schema) reflecting the column names and data types
from the metadata. This is useful for structural validation (ensuring a DataFrame has the expected
shape) without running value-level checks.

```python
meta = pb.import_metadata("clinical_data.xpt", format="xpt")

# Get just the schema (column names + types)
schema = meta.to_schema()

# Use it in a validation
validation = (
    pb.Validate(data=my_data)
    .col_schema_match(schema=schema)
    .interrogate()
)
```

The schema captures what the metadata says the table *should* look like, not what the data
actually contains. This makes it valuable for catching structural drift: columns that were
renamed, retyped, or dropped since the metadata was last updated.

# Converting to a Validation Workflow

The [`to_validate()`](../../reference/pointblank.MetadataImport.to_validate.md) method is where all the power lives. It reads
all constraints from the metadata and generates a complete [Validate](../../reference/Validate.md#pointblank.Validate) object with the appropriate
validation steps. Each constraint type maps to a specific Pointblank method:

| Metadata Constraint              | Generated Validation Step                                                                                                 |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `required=True`                  | [col\_vals\_not\_null()](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null)             |
| `unique=True`                    | [rows\_distinct()](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct)                           |
| `primary_key` of several columns | [rows\_distinct()](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct) over all of them together |
| `min_val` / `max_val`            | [col\_vals\_between()](../../reference/Validate.col_vals_between.md#pointblank.Validate.col_vals_between)                 |
| `max_length`                     | [col\_vals\_expr()](../../reference/Validate.col_vals_expr.md#pointblank.Validate.col_vals_expr) (string length check)    |
| `pattern`                        | [col\_vals\_regex()](../../reference/Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex)                       |
| `allowed_values` or codelist     | [col\_vals\_in\_set()](../../reference/Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set)                   |
| Schema (column names + types)    | [col\_schema\_match()](../../reference/Validate.col_schema_match.md#pointblank.Validate.col_schema_match)                 |

The generated workflow covers everything the metadata specifies. You can run it as-is for
comprehensive validation, or add your own steps on top for business rules that go beyond
what the metadata captures:

```python
meta = pb.import_metadata("survey_data.sav", format="spss")

# Generate validation from metadata, then add custom checks
validation = (
    meta.to_validate(data=df)
    .col_vals_between(columns="response_time_ms", left=100, right=30000)
    .interrogate()
)
```

# Format Auto-Detection

When the format is unambiguous from the file extension, you can omit the `format=` parameter
and let Pointblank detect it automatically:

```python
# These are equivalent:
meta = pb.import_metadata("data.sav", format="spss")
meta = pb.import_metadata("data.sav")  # auto-detected from .sav extension

# Same for other unambiguous extensions:
meta = pb.import_metadata("delivery.xpt")   # detected as SAS Transport
meta = pb.import_metadata("panel.dta")       # detected as Stata
```

For JSON files, you need to specify the format explicitly because a `.json` file could be a
Frictionless Data Package, a Table Schema, or a CSVW document. For XML files, Pointblank
inspects the content (namespace declarations and root element) to distinguish between
Define-XML and Controlled Terminology formats.

# Working with Variables

The `variables` list on a [MetadataImport](../../reference/MetadataImport.md#pointblank.MetadataImport) contains one [VariableMetadata](../../reference/VariableMetadata.md#pointblank.VariableMetadata) object per column.
Each carries all the information that was available in the source file for that column.

```python
meta = pb.import_metadata("demographics.sav", format="spss")

# Inspect individual variables
for var in meta.variables:
    print(f"{var.name}: {var.dtype}, label={var.label!r}")
    if var.allowed_values:
        print(f"  Allowed: {var.allowed_values}")
    if var.required:
        print(f"  Required (non-null)")
```

Different source formats populate different fields. An SPSS file provides value labels and
missing value codes but not controlled terminology references. A CDISC Define-XML provides
computational methods and codelist references but not display formats. The [VariableMetadata](../../reference/VariableMetadata.md#pointblank.VariableMetadata)
dataclass is a superset that accommodates all source formats.

# Working with Codelists

Codelists represent controlled terminologies: named sets of permitted values with labels and
optional descriptions. They appear in CDISC files, SPSS value labels, and Frictionless enum
constraints.

```python
meta = pb.import_metadata("define.xml", format="cdisc_define")

# List available codelists
for name, codelist in meta.codelists.items():
    print(f"{name}: {len(codelist)} entries, extensible={codelist.extensible}")

# Get the valid values from a codelist
sex_values = meta.codelists["C66731"].to_set()
# e.g., ["M", "F", "U", "UNDIFFERENTIATED"]

# Get value-to-label mapping
sex_labels = meta.codelists["C66731"].to_dict()
# e.g., {"M": "Male", "F": "Female", "U": "Unknown", ...}
```

When [to\_validate()](../../reference/pointblank.MetadataImport.to_validate.md) encounters a variable with a `codelist_ref`, it
generates a [col\_vals\_in\_set()](../../reference/Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set) step using the codelist's values. For
non-extensible codelists, any value outside the set is a failure. For extensible codelists,
additional values are permitted (the check still runs but serves as documentation of expected
values).

# Handling Missing Value Codes

Statistical packages like SPSS and SAS use sentinel values to represent different kinds of
missingness. A value of `-99` might mean "not asked", while `-98` means "refused". These are
not null values in the data; they are valid numeric entries that carry semantic meaning.

The `missing_value_codes` dictionary maps variable names to their defined missing value codes:

```python
meta = pb.import_metadata("survey.sav", format="spss")

# Check what missing codes are defined
for var_name, codes in meta.missing_value_codes.items():
    for code in codes:
        print(f"{var_name}: {code.value} = {code.label}")
```

When generating validation, these codes inform Pointblank about which values should be treated
as missing rather than as data errors. This prevents false positives where a valid missing
code like `-99` would otherwise fail a `col_vals_ge(value=0)` check.

# Conclusion

The metadata import system transforms domain-specific data descriptions into actionable
validation workflows. Whether you are working with statistical package files from survey
research, CDISC documents from clinical trials, or Frictionless schemas from open data
platforms, the pattern is the same: call [import\_metadata()](../../reference/import_metadata.md#pointblank.import_metadata), inspect what was extracted, and
then convert it to a [Schema](../../reference/Schema.md#pointblank.Schema) or [Validate](../../reference/Validate.md#pointblank.Validate) object. The following pages in this section cover
each format family in detail, starting with statistical packages and then moving to CDISC
clinical data standards.
