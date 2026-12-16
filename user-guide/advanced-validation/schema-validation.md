# Schema Validation

Schema validation in Pointblank allows you to verify that your data conforms to an expected
structure and type specification. This is particularly useful when ensuring data consistency across
systems or validating incoming data against predefined requirements.

Let's first look at the dataset we'll use for the first example:

```{.python .cell-code}
import pointblank as pb

# Preview the small_table dataset we'll use throughout this guide
pb.preview(pb.load_dataset(dataset="small_table", tbl_type="polars"))
```

*\[Rich HTML output --- view on the documentation site\]*

# Schema Definition and Validation

A schema in Pointblank is created using the [Schema](../../reference/Schema.md#pointblank.Schema) class which defines the expected structure of a
table. Once created, you apply schema validation through the [`Validate.col_schema_match()`](../../reference/Validate.col_schema_match.md#pointblank.Validate.col_schema_match)
validation step.

```{.python .cell-code}
# Create a schema definition matching small_table structure
schema = pb.Schema(
    columns=[
        ("date_time",),   # Only check column name
        ("date",),        # Only check column name
        ("a", "Int64"),   # Check name and type
        ("b", "String"),  # Check name and type
        ("c", "Int64"),   # Check name and type
        ("d", "Float64"), # Check name and type
        ("e", "Boolean"), # Check name and type
        ("f",),           # Only check column name
    ]
)

# Validate the small_table against the schema
small_table_validation = (
    pb.Validate(
        data=pb.load_dataset(dataset="small_table", tbl_type="polars"),
        label="Schema validation of `small_table`.",
    )
    .col_schema_match(schema=schema)
    .interrogate()
)

small_table_validation
```

*\[Rich HTML output --- view on the documentation site\]*

The output shows the validation passed successfully. When all columns have the correct names and
types as specified in the schema, the validation passes with a single passing test unit. If there
were discrepancies, this would fail, but the basic output wouldn't show specific issues.

For detailed information about validation results, use [`Validate.get_step_report()`](../../reference/Validate.get_step_report.md#pointblank.Validate.get_step_report):

```{.python .cell-code}
small_table_validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

The step report provides specific details about which columns were checked and whether they matched
the schema, helping diagnose issues when validation fails.

# Schema Components and Column Types

When defining a schema, you need to specify column names and optionally their data types. By
default, Pointblank enforces strict validation where:

* all columns in your table must match the specified schema
* column order must match the schema
* column types are case-sensitive
* type names must match exactly

The schema definition accepts column types as string representations, which vary depending on your
data source:

* `string`: Character data (may also be `"String"`, `"varchar"`, `"character"`, etc.)
* `integer`: Integer values (may also be `"Int64"`, `"int"`, `"bigint"`, etc.)
* `numeric`: Numeric values including integers and floating-point numbers (may also be `"Float64"`,
  `"double"`, `"decimal"`, etc.)
* `boolean`: Logical values (`True`/`False`) (may also be `"Boolean"`, `"bool"`, etc.)
* `datetime`: Date and time values (may also be `"Datetime"`, `"timestamp"`, etc.)
* `date`: Date values (may also be `"Date"`, etc.)
* `time`: Time values

For specific database engines or DataFrame libraries, you may need to use their exact type names
(like `"VARCHAR(255)"` for SQL databases or `"Int64"` for Polars integers).

# Discovering Column Types

To easily determine the correct type string for columns in your data, Pointblank provides two
helpful functions:

```{.python .cell-code}
import polars as pl
from datetime import date

# Define a sample dataframe
sample_df = pl.DataFrame({
    "id": [1, 2, 3],
    "name": ["Alice", "Bob", "Charlie"],
    "join_date": [date(2020, 1, 1), date(2021, 3, 15), date(2022, 7, 10)]
})
```

```{.python .cell-code}
# Method 1: Using `preview()` with `show_types=True` to see column types
pb.preview(sample_df)
```

*\[Rich HTML output --- view on the documentation site\]*

```{.python .cell-code}
# Method 2: Using `col_summary_tbl()` which shows column types and other details
pb.col_summary_tbl(sample_df)
```

*\[Rich HTML output --- view on the documentation site\]*

These functions help you identify the exact type strings to use in your schema definitions,
eliminating guesswork and ensuring compatibility with your data source.

# Creating a Schema

You can create a schema in four different ways, each with its own advantages. All schema objects
can be printed to display their column names and data types.

## 1. Using a List of Tuples with `columns=`

This approach allows for mixed validation: some columns checked for both name and type, others only
for name:

```{.python .cell-code}
schema_tuples = pb.Schema(

    # List of tuples approach: flexible for mixed type/name checking ---
    columns=[
        ("name", "String"), # Check name and type
        ("age", "Int64"),   # Check name and type
        ("height",)         # Check name only
    ]
)

print(schema_tuples)
```

```
Pointblank Schema
  name: String
  age: Int64
  height: <ANY>
```

This is the only method that allows checking just column names for some columns while checking both
names and types for others.

## 2. Using a Dictionary with `columns=`

This approach is often the most readable when defining a schema manually, especially for larger
schemas:

```{.python .cell-code}
schema_dict = pb.Schema(

    # Dictionary approach (keys are column names, values are data types) ---
    columns={
        "name": "String",
        "age": "Int64",
        "height": "Float64",
        "created_at": "Datetime"
    }
)

print(schema_dict)
```

```
Pointblank Schema
  name: String
  age: Int64
  height: Float64
  created_at: Datetime
```

With this method, you must always provide both column names (as keys) and their types (as values).

## 3. Using Keyword Arguments

For more readable code with a small number of columns:

```{.python .cell-code}
schema_kwargs = pb.Schema(

    # Keyword arguments approach (more readable for simple schemas) ---
    name="String",
    age="Int64",
    height="Float64"
)

print(schema_kwargs)
```

```
Pointblank Schema
  name: String
  age: Int64
  height: Float64
```

Like the dictionary method, this approach requires both column names and types.

## 4. Extracting from an Existing Table with `tbl=`

You can automatically extract a schema from an existing table:

```{.python .cell-code}
import polars as pl

# Create a sample dataframe
df = pl.DataFrame({
    "name": ["Alice", "Bob", "Charlie"],
    "age": [25, 30, 35],
    "height": [5.6, 6.0, 5.8]
})

# Extract schema from table
schema_from_table = pb.Schema(tbl=df)

print(schema_from_table)
```

```
Pointblank Schema
  name: String
  age: Int64
  height: Float64
```

This is especially useful when you want to validate that future data matches the structure of a
reference dataset.

# Multiple Data Types for a Column

You can specify multiple acceptable types for a column by providing a list of types:

```{.python .cell-code}
# Schema with multiple possible types for a column
schema_multi_types = pb.Schema(
    columns={
        "name": "String",
        "age": ["Int64", "Float64"],  # Accept either integer or float
        "active": "Boolean"
    }
)

print(schema_multi_types)
```

```
Pointblank Schema
  name: String
  age: ['Int64', 'Float64']
  active: Boolean
```

This is useful when working with data sources that might represent the same information in different
ways (e.g., integers sometimes stored as floats).

# Schema Validation Options

When using [col\_schema\_match()](../../reference/Validate.col_schema_match.md#pointblank.Validate.col_schema_match), you can customize validation behavior with
several important options:

| Option                    | Default | Description                                              |
| ------------------------- | ------- | -------------------------------------------------------- |
| `complete`                | `True`  | Require exact column presence (no extra columns allowed) |
| `in_order`                | `True`  | Enforce column order                                     |
| `case_sensitive_colnames` | `True`  | Make column name matching case-sensitive                 |
| `case_sensitive_dtypes`   | `True`  | Make data type matching case-sensitive                   |
| `full_match_dtypes`       | `True`  | Require exact (not partial) type name matches            |

## Controlling Column Presence

By default, [`Validate.col_schema_match()`](../../reference/Validate.col_schema_match.md#pointblank.Validate.col_schema_match) requires a complete match between the schema's columns
and the table's columns. You can make this more flexible:

```{.python .cell-code}
# Create a sample table
users_table_extra = pl.DataFrame({
    "id": [1, 2, 3],
    "name": ["Alice", "Bob", "Charlie"],
    "age": [25, 30, 35],
    "extra_col": ["a", "b", "c"]  # Extra column not in schema
})

# Create a schema
schema = pb.Schema(
    columns={"id": "Int64", "name": "String", "age": "Int64"}
)

# Validate without requiring all columns to be present
validation = (
    pb.Validate(data=users_table_extra)
    .col_schema_match(
        schema=schema,

        # Allow schema columns to be a subset ---
        complete=False
    )
    .interrogate()
)

validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

## Column Order Enforcement

You can control whether column order matters in your validation:

```{.python .cell-code}
# Create a sample table
users_table = pl.DataFrame({
    "id": [1, 2, 3],
    "name": ["Alice", "Bob", "Charlie"],
    "age": [25, 30, 35],
})

# Create a schema
schema = pb.Schema(
    columns={"name": "String", "age": "Int64", "id": "Int64"}
)

# Validate without enforcing column order
validation = (
    pb.Validate(data=users_table)
    .col_schema_match(
        schema=schema,

        # Don't enforce column order ---
        in_order=False
    )
    .interrogate()
)

validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

## Case Sensitivity

Control whether column names and data types are case-sensitive:

```{.python .cell-code}
# Create schema with different case charactistics
case_schema = pb.Schema(
    columns={"ID": "int64", "NAME": "string", "AGE": "int64"}
)

# Create validation with case-insensitive column names and types
validation = (
    pb.Validate(data=users_table)
    .col_schema_match(
        schema=case_schema,

        # Ignore case in column names ---
        case_sensitive_colnames=False,

        # Ignore case in data type names ---
        case_sensitive_dtypes=False
    )
    .interrogate()
)

validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

## Type Matching Precision

Control how strictly data types must match:

```{.python .cell-code}
# Create schema with simplified type names
type_schema = pb.Schema(

    # Using simplified type names ---
    columns={"id": "int", "name": "str", "age": "int"}
)

# Allow partial type matches
validation = (
    pb.Validate(data=users_table)
    .col_schema_match(
        schema=type_schema,

        # Ignore case in data type names ---
        case_sensitive_dtypes=False,

        # Allow partial type name matches ---
        full_match_dtypes=False
    )
    .interrogate()
)

validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

## Data Type Names Across Backends

Data type names depend on the kind of table. A Polars DataFrame has Polars names (`"String"`,
`"Int64"`, `"List(String)"`), while an Ibis table has Ibis names (`"string"`, `"int64"`,
`"array<string>"`) whichever backend holds it. So a schema written for an Ibis table on DuckDB
while developing locally also works for the same table on PySpark in production. A few Ibis
types still differ between backends, such as a timestamp's precision (`"timestamp(6)"` on DuckDB
but `"timestamp"` on PySpark), and `full_match_dtypes=False` lets a `"timestamp"` dtype match
either one. To accept several names for a column, give the column a list of dtypes:

```{.python .cell-code}
# Accept the Polars name or the Ibis name for each column
mixed_names_schema = pb.Schema(
    columns={"id": ["Int64", "int64"], "name": ["String", "string"], "age": ["Int64", "int64"]}
)

validation = (
    pb.Validate(data=users_table)
    .col_schema_match(schema=mixed_names_schema)
    .interrogate()
)

validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

Geometry columns are an exception: a GeoPandas `GeoSeries`, a GeoArrow column, a column of a
GeoParquet file, and the spatial type of a database table all have the type `geometry`, with the
CRS in brackets when there is one (e.g., `"geometry[EPSG:4326]"`). A schema type of `"geometry"`
matches a geometry column of any kind and CRS, and `"geometry[EPSG:4326]"` matches only a column
in that CRS. The [Validating Geospatial Data](geospatial-data.md#checking-the-crs)
page has an example.

# Common Schema Validation Patterns

This section explores common patterns for applying schema validation to different scenarios. Each
pattern addresses specific validation needs you might encounter when working with real-world data.
We'll examine the step reports ([`Validate.get_step_report()`](../../reference/Validate.get_step_report.md#pointblank.Validate.get_step_report)) for these validations since they
provide more detailed information about what was checked and how the validation performed, offering
an intuitive way to understand the results beyond simple pass/fail indicators.

## Structural Validation Only

When you only care about column names but not their types:

```{.python .cell-code}
# Create a schema with only column names
structure_schema = pb.Schema(
    columns=["id", "name", "age", "extra_col"]
)

# Validate structure only
validation = (
    pb.Validate(data=users_table_extra)
    .col_schema_match(schema=structure_schema)
    .interrogate()
)

validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

## Mixed Validation

Validate types for critical columns but just presence for others:

```{.python .cell-code}
# Mixed validation for different columns
mixed_schema = pb.Schema(
    columns=[
        ("id", "Int64"),     # Check name and type
        ("name", "String"),  # Check name and type
        ("age",),            # Check name only
        ("extra_col",)       # Check name only
    ]
)

# Validate with mixed approach
validation = (
    pb.Validate(data=users_table_extra)
    .col_schema_match(schema=mixed_schema)
    .interrogate()
)

validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

## Progressive Schema Evolution

As your data evolves, you might need to adapt your validation approach:

```{.python .cell-code}
# Original schema
original_schema = pb.Schema(
    columns={
        "id": "Int64",
        "name": "String"
    }
)

# New data with additional columns
evolved_data = pl.DataFrame({
    "id": [1, 2, 3],
    "name": ["Alice", "Bob", "Charlie"],
    "age": [25, 30, 35],           # New column
    "active": [True, False, True]  # New column
})

# Validate with flexible parameters
validation = (
    pb.Validate(evolved_data)
    .col_schema_match(
        schema=original_schema,

        # Allow extra columns ---
        complete=False,

        # Don't enforce order ---
        in_order=False
    )
    .interrogate()
)

validation.get_step_report(i=1)
```

*\[Rich HTML output --- view on the documentation site\]*

# Integrating with Larger Validation Workflows

Schema validation is often just one part of a comprehensive data validation strategy. You can
combine schema checks with other validation steps:

```{.python .cell-code}
# Define a schema
schema = pb.Schema(
    columns={
        "id": "Int64",
        "name": "String",
        "age": "Int64"
    }
)

# Create a validation plan
validation = (
    pb.Validate(
        users_table,
        label="User data validation",
        thresholds=pb.Thresholds(warning=0.05, error=0.1)
    )

    # Add schema validation ---
    .col_schema_match(schema=schema)

    # Add other validation steps ---
    .col_vals_not_null(columns="id")
    .col_vals_gt(columns="age", value=26)
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

This approach allows you to first validate the structure of your data and then check specific
business rules or constraints.

# Best Practices

1.  Define schemas early: document and define expected data structures early in your data
    workflow.

2.  Choose the right creation method:

    * use `columns=<dict>` for readability with many columns
    * use `columns=<list of tuples>` for mixed name/type validation
    * use `kwargs` for small schemas with simple column names
    * use `tbl=` to extract schemas from reference datasets

3.  Be deliberate about strictness: choose validation parameters based on your specific needs:

    * strict validation (`complete=True`) for critical data interfaces
    * flexible validation (`complete=False`, `in_order=False`) for evolving datasets

4.  Reuse schemas: create schema definitions that can be reused across multiple validation
    contexts.

5.  Version control schemas: as your data evolves, maintain versions of your schemas to track
    changes.

6.  Extract schemas from reference data: when you have a 'golden' dataset that represents your
    ideal structure, use `Schema(tbl=reference_data)` to extract its schema.

7.  Consider type flexibility: use multiple types per column (`["Int64", "Float64"]`) when
    working with data from diverse sources.

8.  Combine with targeted validation: use schema validation for structural checks and add
    specific validation steps for business rules.

# Conclusion

Schema validation provides a powerful mechanism for ensuring your data adheres to expected
structural requirements. It serves as an excellent first line of defense in your data validation
strategy, verifying that the data you're working with has the expected shape before applying more
detailed business rule validations.

The [Schema](../../reference/Schema.md#pointblank.Schema) class offers multiple ways to define schemas, from manual specification with
dictionaries or keyword arguments to automatic extraction from reference tables. When combined with
the flexible options of [`Validate.col_schema_match()`](../../reference/Validate.col_schema_match.md#pointblank.Validate.col_schema_match), you can implement validation approaches
ranging from strict structural enforcement to more flexible evolution-friendly checks.

By understanding the different schema creation methods and validation options, you can efficiently
validate the structure of your data tables and ensure they meet your requirements before processing.
