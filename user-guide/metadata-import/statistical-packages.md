# Statistical Package Metadata

Statistical software packages like SPSS, SAS, and Stata store rich metadata alongside data values.
Variable labels describe what each column represents, value labels map numeric codes to meaningful
categories, and missing value definitions distinguish between different reasons for absent data.
This metadata represents a carefully curated description of data expectations, often built up over
years of survey design and data management work.

Pointblank can read this embedded metadata and translate it directly into validation rules. When
you import a `.sav`, `.xpt`, or `.dta` file, Pointblank extracts the full metadata catalog and
maps each element to the appropriate validation method. Value labels become
[col\_vals\_in\_set()](../../reference/Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set) checks, data types become schema constraints, and missing
value codes inform how validation handles sentinel values.

# Prerequisites

Reading metadata from statistical package files requires the `pyreadstat` library. This is an
optional dependency that you can install separately:

```bash
pip install pyreadstat
```

Or install Pointblank with the stats extra to get everything you need:

```bash
pip install pointblank[stats]
```

The `pyreadstat` library reads SPSS, SAS, and Stata file metadata without loading the full dataset
into memory. This makes the import fast even for large files, since only the metadata header is
parsed.

# SPSS (.sav) Files

SPSS `.sav` files are the most metadata-rich of the statistical package formats. They carry
variable labels, value labels for categorical variables, defined missing value codes, display
formats, and variable measurement levels. Pointblank extracts all of these and maps them to
validation concepts.

## What Gets Extracted

When you import an SPSS file, Pointblank reads the following metadata:

| Metadata Element                  | Pointblank Mapping                                                                                       |
| --------------------------------- | -------------------------------------------------------------------------------------------------------- |
| Variable names                    | Column names in Schema                                                                                   |
| Variable labels                   | Stored as `label` on [VariableMetadata](../../reference/VariableMetadata.md#pointblank.VariableMetadata) |
| Variable types (numeric/string)   | Mapped to `dtype` (Float64, Int64, String, Date, etc.)                                                   |
| Value labels                      | `allowed_values` list and [Codelist](../../reference/Codelist.md#pointblank.Codelist) objects            |
| Missing value codes               | [MissingValueCode](../../reference/MissingValueCode.md#pointblank.MissingValueCode) entries with labels  |
| Display formats (F8.2, A20, etc.) | Stored as `display_format`                                                                               |
| Date/time formats                 | Mapped to Date, Time, or Datetime dtypes                                                                 |

## Basic Usage

The simplest usage reads the file and converts to a validation workflow:

```python
import pointblank as pb

# Import metadata from an SPSS file
meta = pb.import_metadata("survey_responses.sav", format="spss")

# See what was extracted
print(f"Dataset: {meta.dataset_name}")
print(f"Variables: {len(meta.variables)}")
print(f"Codelists: {len(meta.codelists)}")

# Generate validation from the metadata
validation = meta.to_validate(data=my_data).interrogate()
```

The `format="spss"` parameter is optional here because Pointblank auto-detects `.sav` files from
their extension.

## Value Labels and Codelists

SPSS value labels define the permitted values for categorical variables. For example, a variable
`GENDER` might have labels `{1: "Male", 2: "Female", 3: "Non-binary"}`. Pointblank converts
these into [Codelist](../../reference/Codelist.md#pointblank.Codelist) objects and generates [col\_vals\_in\_set()](../../reference/Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set) checks:

```python
meta = pb.import_metadata("demographics.sav")

# Inspect a specific variable's allowed values
for var in meta.variables:
    if var.allowed_values:
        print(f"{var.name}: {var.allowed_values}")

# The codelists are also available directly
for cl_name, codelist in meta.codelists.items():
    values = codelist.to_set()
    labels = codelist.to_dict()
    print(f"{cl_name}: {labels}")
```

When validation is generated, each variable with value labels gets a
[col\_vals\_in\_set()](../../reference/Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set) step that ensures all data values appear in the labeled
set. Values outside the set are flagged as failures in the validation report.

## Missing Value Codes

SPSS supports up to three discrete missing value codes per variable, plus an optional range of
missing values. These codes carry semantic meaning: a value of `-99` might indicate "question not
asked", while `-98` means "respondent refused to answer".

```python
meta = pb.import_metadata("survey.sav")

# Examine defined missing value codes
for var_name, codes in meta.missing_value_codes.items():
    for code in codes:
        print(f"  {var_name}: value={code.value}, meaning={code.label}")
```

Missing value codes are preserved in the [MetadataImport](../../reference/MetadataImport.md#pointblank.MetadataImport) object so downstream tools can handle
them appropriately. When validation is generated, these codes are documented in the metadata
rather than generating explicit exclusion rules, since the correct handling depends on your
analysis context.

### Turning missing codes into `MissingSpec` objects

To put these codes to work in validation and reporting, convert them into
[`MissingSpec`](../../reference/MissingSpec.md#pointblank.MissingSpec) objects. The
[`MetadataImport.missing_specs()`](../../reference/MetadataImport.md#pointblank.MetadataImport) method does this for every variable
that declares missing values, returning a `{column: MissingSpec}` mapping (the reason labels are
derived from the variables\' value labels):

```python
meta = pb.import_metadata("survey.sav")

# Auto-generate a {column: MissingSpec} mapping from the declared missing values
specs = meta.missing_specs()

# Use the specs in a structured missingness report...
pb.missing_vals_tbl(data, missing=specs)

# ...or in missingness-aware validation
validation = (
    pb.Validate(data=data)
    .col_vals_between(columns="age", left=0, right=120, missing=specs["age"])
    .interrogate()
)
```

You can also build a spec for a single variable with
[`VariableMetadata.to_missing_spec()`](../../reference/VariableMetadata.md#pointblank.VariableMetadata), or construct one directly
from SPSS-style values via `pb.MissingSpec.from_spss(missing_values=[...], labels={...})`. See the
*Missing Values Reporting* and *Validation Methods* articles for what you can do with these specs.

## Type Detection from Formats

SPSS stores numeric variables with format strings that indicate how they should be displayed. These
formats also carry type information. A format like `DATE11` indicates a date variable, `DATETIME20`
indicates a datetime, and `F8.0` (eight characters, zero decimal places) suggests an integer.
Pointblank uses these format strings to infer the most appropriate Pointblank dtype:

| SPSS Format         | Inferred Dtype |
| ------------------- | -------------- |
| `F8.2`, `F5.1`      | Float64        |
| `F8.0`, `F3.0`      | Int64          |
| `A20`, `A8`         | String         |
| `DATE11`, `ADATE10` | Date           |
| `TIME8`             | Time           |
| `DATETIME20`        | Datetime       |

This inference makes the generated schema more precise than simply marking everything as
numeric or string.

# SAS Transport (.xpt) Files

SAS Transport (`.xpt`) files are the standard delivery format for regulatory submissions,
particularly in pharmaceutical clinical trials. They carry variable names, labels, types, and
length constraints. While less metadata-rich than SPSS files (no value labels), they provide the
structural foundation for CDISC-compliant data packages.

## What Gets Extracted

| Metadata Element                   | Pointblank Mapping                                                                                       |
| ---------------------------------- | -------------------------------------------------------------------------------------------------------- |
| Variable names                     | Column names in Schema                                                                                   |
| Variable labels                    | Stored as `label` on [VariableMetadata](../../reference/VariableMetadata.md#pointblank.VariableMetadata) |
| Variable types (numeric/character) | Mapped to `dtype`                                                                                        |
| Variable lengths                   | `max_length` constraint (for character variables)                                                        |
| SAS formats (DATE9., etc.)         | `display_format` + dtype inference                                                                       |
| Dataset name                       | `dataset_name` on [MetadataImport](../../reference/MetadataImport.md#pointblank.MetadataImport)          |
| Dataset label                      | `dataset_label` on [MetadataImport](../../reference/MetadataImport.md#pointblank.MetadataImport)         |

## Basic Usage

```python
import pointblank as pb

# Import metadata from a SAS Transport file
meta = pb.import_metadata("demographics.xpt", format="xpt")

# Examine the extracted metadata
print(f"Dataset: {meta.dataset_name}")
print(f"Label: {meta.dataset_label}")

for var in meta.variables:
    constraint_info = []
    if var.max_length:
        constraint_info.append(f"max_length={var.max_length}")
    if var.required:
        constraint_info.append("required")
    print(f"  {var.name} ({var.dtype}): {var.label}")
    if constraint_info:
        print(f"    Constraints: {', '.join(constraint_info)}")
```

## Length Constraints

Character variables in SAS Transport files have defined maximum lengths. Pointblank captures these
as `max_length` constraints on the [VariableMetadata](../../reference/VariableMetadata.md#pointblank.VariableMetadata) object. When you call
[`to_validate()`](../../reference/pointblank.MetadataImport.to_validate.md), variables with length constraints get a
[col\_vals\_expr()](../../reference/Validate.col_vals_expr.md#pointblank.Validate.col_vals_expr) step that checks string length does not exceed the specified
maximum.

This is particularly important for CDISC submissions where variable lengths are strictly defined
in the submission specification. A variable defined as `$200.` (200 characters) must not contain
values longer than 200 characters, and Pointblank will flag any violations.

## Format-Based Type Detection

Like SPSS, SAS formats encode type information. A variable with format `DATE9.` is a date, one
with `DATETIME20.` is a datetime, and `$CHAR200.` is a 200-character string:

| SAS Format                             | Inferred Dtype |
| -------------------------------------- | -------------- |
| `DATE9.`, `MMDDYY10.`, `E8601DA.`      | Date           |
| `TIME8.`, `TOD.`, `E8601TM.`           | Time           |
| `DATETIME20.`, `DATEAMPM.`, `E8601DT.` | Datetime       |
| `$CHAR200.`, `$50.`                    | String         |
| Numeric (no date format)               | Float64        |

# Stata (.dta) Files

Stata `.dta` files provide variable labels, value labels (similar to SPSS), and typed storage
with distinct integer and floating-point types. The format is commonly used in economics, public
health, and social science research.

## What Gets Extracted

| Metadata Element                                     | Pointblank Mapping                                                                                       |
| ---------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| Variable names                                       | Column names in Schema                                                                                   |
| Variable labels                                      | Stored as `label` on [VariableMetadata](../../reference/VariableMetadata.md#pointblank.VariableMetadata) |
| Storage types (byte, int, long, float, double, strN) | Mapped to `dtype`                                                                                        |
| Value labels                                         | `allowed_values` list and [Codelist](../../reference/Codelist.md#pointblank.Codelist) objects            |
| Dataset label                                        | `dataset_label`                                                                                          |

## Basic Usage

```python
import pointblank as pb

# Import metadata from a Stata file
meta = pb.import_metadata("panel_data.dta", format="stata")

# Inspect what was found
print(f"Variables: {len(meta.variables)}")
for var in meta.variables:
    type_info = f"({var.dtype})"
    label_info = f" - {var.label}" if var.label else ""
    print(f"  {var.name} {type_info}{label_info}")
```

## Type Mapping

Stata has more granular numeric types than SPSS, which Pointblank maps to appropriate dtypes:

| Stata Type               | Inferred Dtype |
| ------------------------ | -------------- |
| `byte`, `int`, `long`    | Int64          |
| `float`, `double`        | Float64        |
| `str1` through `str2045` | String         |

The distinction between integer and floating-point types is preserved, which produces more
accurate schema validation. A variable stored as `int` in Stata should contain only integer
values, and the generated schema reflects that expectation.

Stata keeps dates and times as numbers with a date or time display format, so the format decides
the dtype, whatever the storage type:

| Stata Format                             | Inferred Dtype |
| ---------------------------------------- | -------------- |
| `%td`, `%d`, `%tdD_m_Y`, `%tdCCYY-NN-DD` | Date           |
| `%tc`, `%tC`                             | Datetime       |
| `%tcHH:MM:SS`, `%tcHH:MM`                | Time           |

# Generating Validation from Statistical Metadata

Once you have imported metadata from any statistical package file, the workflow for generating
validation is the same. The [`to_validate()`](../../reference/pointblank.MetadataImport.to_validate.md) method examines every
variable's constraints and creates the appropriate validation steps.

For a typical SPSS file with value labels and types defined, the generated validation includes:

1.  A [col\_schema\_match()](../../reference/Validate.col_schema_match.md#pointblank.Validate.col_schema_match) step verifying column names and data types
2.  [col\_vals\_in\_set()](../../reference/Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set) steps for every variable with value labels
3.  [col\_vals\_not\_null()](../../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null) steps for variables marked as required
4.  [col\_vals\_expr()](../../reference/Validate.col_vals_expr.md#pointblank.Validate.col_vals_expr) steps for variables with length constraints (from SAS
    Transport)

```python
import pointblank as pb

# Import and validate in one chain
meta = pb.import_metadata("study_data.sav")
validation = meta.to_validate(data=df).interrogate()

# Or generate just the schema for a lightweight structural check
schema = meta.to_schema()
lightweight = (
    pb.Validate(data=df)
    .col_schema_match(schema=schema)
    .interrogate()
)
```

You can also combine metadata-generated validation with your own custom steps. The
[to\_validate()](../../reference/pointblank.MetadataImport.to_validate.md) method returns an un-interrogated [Validate](../../reference/Validate.md#pointblank.Validate) object, so
you can chain additional methods before calling `.interrogate()`:

```python
meta = pb.import_metadata("survey.sav")

# Start from metadata, add custom business rules
validation = (
    meta.to_validate(data=df)
    .col_vals_between(columns="completion_time_min", left=5, right=120)
    .rows_distinct(columns_subset=["respondent_id"])
    .interrogate()
)
```

# Conclusion

Statistical package metadata provides a ready-made specification of data expectations that you can
leverage directly in Pointblank. Rather than manually inspecting a codebook and writing validation
rules by hand, importing the metadata gives you instant, comprehensive coverage of the constraints
that the data's creators intended. The next page covers CDISC standards for clinical trial data,
which build on these same concepts with additional domain-specific validation rules for regulatory
compliance.
