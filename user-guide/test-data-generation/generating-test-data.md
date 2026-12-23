# Generating Test Data

Pointblank provides a built-in test data generation system that creates realistic, locale-aware
synthetic data based on schema definitions. This is useful for testing validation rules, creating
sample datasets, and generating fixture data for development.

This page covers the basics: defining a schema with typed fields, the available presets, and
the output formats. The rest of this section covers [profile fields](profile-fields.md) for
bundles of person data, [country-specific data](country-specific-data.md) for locale-aware
generation, and the [pytest fixture](pytest-fixture.md) for using generated data in tests.

`<i class="callout-icon"></i>`{=html}

Note

Throughout this guide, we use `pb.preview()` to display generated datasets with nice HTML
formatting. This is optional: `pb.generate_dataset()` returns a standard DataFrame that you can
display or manipulate however you prefer.

# Quick Start

Generate test data using a schema with field constraints:

```{.python .cell-code}
import pointblank as pb

# Define a schema with typed field specifications
schema = pb.Schema(
    user_id=pb.int_field(min_val=1, unique=True),
    name=pb.string_field(preset="name"),
    email=pb.string_field(preset="email"),
    age=pb.int_field(min_val=18, max_val=80),
    status=pb.string_field(allowed=["active", "pending", "inactive"]),
)

# Generate 100 rows of test data (seed ensures reproducibility)
pb.preview(pb.generate_dataset(schema, n=100, seed=23))
```

*\[Rich HTML output --- view on the documentation site\]*

# Field Types

Pointblank provides helper functions for defining typed columns with constraints:

| Function                                                                         | Description                   | Key Parameters                                                                                            |
| -------------------------------------------------------------------------------- | ----------------------------- | --------------------------------------------------------------------------------------------------------- |
| [int\_field()](../../reference/int_field.md#pointblank.int_field)                | Integer columns               | `min_val`, `max_val`, `allowed`, `unique`                                                                 |
| [float\_field()](../../reference/float_field.md#pointblank.float_field)          | Float columns                 | `min_val`, `max_val`, `allowed`, `preset`                                                                 |
| [string\_field()](../../reference/string_field.md#pointblank.string_field)       | String columns                | `preset`, `pattern`, `allowed`, `unique`                                                                  |
| [bool\_field()](../../reference/bool_field.md#pointblank.bool_field)             | Boolean columns               | `p_true` (probability of True)                                                                            |
| [date\_field()](../../reference/date_field.md#pointblank.date_field)             | Date columns                  | `min_date`, `max_date`                                                                                    |
| [datetime\_field()](../../reference/datetime_field.md#pointblank.datetime_field) | Datetime columns              | `min_date`, `max_date`                                                                                    |
| [time\_field()](../../reference/time_field.md#pointblank.time_field)             | Time columns                  | `min_time`, `max_time`                                                                                    |
| [duration\_field()](../../reference/duration_field.md#pointblank.duration_field) | Duration columns              | `min_duration`, `max_duration`                                                                            |
| [geo\_field()](../../reference/geo_field.md#pointblank.geo_field)                | Geometry columns (WKT or WKB) | `types`, `region`, `size`, [n\_points](../../reference/geo.n_points.md#pointblank.geo.n_points), `format` |
| [profile\_fields()](../../reference/profile_fields.md#pointblank.profile_fields) | Bundled person-profile fields | `set`, `split_name`, `include`, `exclude`, `prefix`                                                       |

## Integer Fields

Integer fields support range constraints with `min_val` and `max_val`, discrete allowed values with
`allowed`, and uniqueness enforcement with `unique=True`:

```{.python .cell-code}
schema = pb.Schema(
    id=pb.int_field(min_val=1000, max_val=9999, unique=True),
    quantity=pb.int_field(min_val=1, max_val=100),
    rating=pb.int_field(allowed=[1, 2, 3, 4, 5]),
)

pb.preview(pb.generate_dataset(schema, n=100, seed=23))
```

*\[Rich HTML output --- view on the documentation site\]*

The `unique=True` constraint ensures no duplicate values appear in that column, which is useful for
generating primary keys or identifiers.

## Float Fields

Float fields work similarly to integers, with `min_val` and `max_val` defining the range of
generated values:

```{.python .cell-code}
schema = pb.Schema(
    price=pb.float_field(min_val=0.0, max_val=1000.0),
    discount=pb.float_field(min_val=0.0, max_val=0.5),
    temperature=pb.float_field(min_val=-40.0, max_val=50.0),
)

pb.preview(pb.generate_dataset(schema, n=100, seed=23))
```

*\[Rich HTML output --- view on the documentation site\]*

Values are uniformly distributed across the specified range, making this useful for simulating
measurements, prices, or any continuous numeric data.

## String Fields with Presets

Presets generate realistic data like names, emails, and addresses. When you include related
fields like `name` and `email` in the same schema, Pointblank ensures **coherence** (e.g., the email
address will be derived from the person's name), making the generated data more realistic:

```{.python .cell-code}
schema = pb.Schema(
    full_name=pb.string_field(preset="name"),
    email=pb.string_field(preset="email"),
    company=pb.string_field(preset="company"),
    city=pb.string_field(preset="city"),
)

pb.preview(pb.generate_dataset(schema, n=100, seed=23))
```

*\[Rich HTML output --- view on the documentation site\]*

This coherence extends to other related fields like `user_name`, which will also reflect the
person's name when included alongside name and email fields.

## String Fields with Patterns

Use regex patterns to generate strings matching specific formats:

```{.python .cell-code}
schema = pb.Schema(
    product_code=pb.string_field(pattern=r"[A-Z]{3}-[0-9]{4}"),
    phone=pb.string_field(pattern=r"\([0-9]{3}\) [0-9]{3}-[0-9]{4}"),
    hex_color=pb.string_field(pattern=r"#[0-9A-F]{6}"),
)

pb.preview(pb.generate_dataset(schema, n=100, seed=23))
```

*\[Rich HTML output --- view on the documentation site\]*

Patterns support standard regex character classes and quantifiers, giving you flexibility to
generate data matching virtually any format specification.

## Boolean Fields

Control the probability of `True` values:

```{.python .cell-code}
schema = pb.Schema(
    is_active=pb.bool_field(p_true=0.8),      # 80% True
    is_premium=pb.bool_field(p_true=0.2),     # 20% True
    is_verified=pb.bool_field(),              # 50% True (default)
)

pb.preview(pb.generate_dataset(schema, n=100, seed=23))
```

*\[Rich HTML output --- view on the documentation site\]*

This probabilistic control is helpful when you need to simulate real-world distributions where
certain states are more common than others.

## Date and Datetime Fields

Temporal fields accept Python `date` and `datetime` objects for their range boundaries, generating
values uniformly distributed within the specified period:

```{.python .cell-code}
from datetime import date, datetime

schema = pb.Schema(
    birth_date=pb.date_field(
        min_date=date(1960, 1, 1),
        max_date=date(2005, 12, 31)
    ),
    created_at=pb.datetime_field(
        min_date=datetime(2024, 1, 1),
        max_date=datetime(2024, 12, 31)
    ),
)

pb.preview(pb.generate_dataset(schema, n=100, seed=23))
```

*\[Rich HTML output --- view on the documentation site\]*

The same pattern applies to [time\_field()](../../reference/time_field.md#pointblank.time_field) and [duration\_field()](../../reference/duration_field.md#pointblank.duration_field), allowing you to generate
realistic temporal data for any use case.

## Geometry Fields

A [geo\_field()](../../reference/geo_field.md#pointblank.geo_field) generates points, lines, and polygons (and their multi types) in longitude and
latitude, as WKT text or, with `format="wkb"`, as WKB. With no `region=`, each geometry is placed
near the row's city, so it agrees with the address presets and with the `"latitude"` and
`"longitude"` presets of [float\_field()](../../reference/float_field.md#pointblank.float_field). With a `region=` (a country code, a bounding box, or a
polygon), the geometries are placed anywhere inside it:

```{.python .cell-code}
schema = pb.Schema(
    city=pb.string_field(preset="city"),
    lat=pb.float_field(preset="latitude"),
    lon=pb.float_field(preset="longitude"),
    depot=pb.geo_field(),
    zone=pb.geo_field(types="Polygon", region="CA", size=0.5),
)

depots = pb.generate_dataset(schema, n=100, seed=23, country="CA")

pb.preview(depots)
```

*\[Rich HTML output --- view on the documentation site\]*

The lines and polygons are valid by construction, and the geometries of a `region=` are inside it,
so the data passes the geospatial validation steps:

```{.python .cell-code}
(
    pb.Validate(data=depots)
    .col_vals_geo_valid(columns="zone", format="wkt")
    .col_vals_geo_in_region(columns="zone", region="CA", format="wkt")
    .col_vals_geo_in_region(columns=pb.geo.point(lon="lon", lat="lat"), region="CA")
    .interrogate()
)
```

*\[Rich HTML output --- view on the documentation site\]*

Shapes as WKT need nothing beyond Pointblank itself, while WKB and a `region=` of countries or of a
polygon need shapely (installed with `pip install "pointblank[geo]"`). A custom `generator=` can
give faulty geometries, to check that a validation catches them.

# Available Presets

The `preset=` parameter in [string\_field()](../../reference/string_field.md#pointblank.string_field) supports many data types:

**Personal Data:**

* `name`: full name (first + last)
* `name_full`: full name with optional prefix/suffix (e.g., "Dr. Ana Sousa", "Prof. Tanaka Yuki")
* `first_name`: first name only
* `last_name`: last name only
* `gender`: person's gender (`"male"` or `"female"`), coherent with name fields
* `email`: email address
* `phone_number`: phone number in country-specific format

**Location Data:**

* `address`: full street address
* `city`: city name
* `state`: state/province name
* `country`: country name
* `country_code_2`: ISO 3166-1 alpha-2 country code (e.g., `"US"`)
* `country_code_3`: ISO 3166-1 alpha-3 country code (e.g., `"USA"`)
* `postcode`: postal/ZIP code
* `latitude`: latitude coordinate (also a preset of [float\_field()](../../reference/float_field.md#pointblank.float_field), as a number)
* `longitude`: longitude coordinate (also a preset of [float\_field()](../../reference/float_field.md#pointblank.float_field), as a number)

**Business Data:**

* `company`: company name
* `job`: job title
* `catch_phrase`: business catch phrase

**Internet Data:**

* `url`: website URL
* `domain_name`: domain name
* `ipv4`: IPv4 address
* `ipv6`: IPv6 address
* `user_name`: username
* `password`: password

**Financial Data:**

* `credit_card_number`: credit card number
* `credit_card_provider`: card network name (Visa, Mastercard, American Express, or Discover); coherent with `credit_card_number`
* `iban`: International Bank Account Number
* `currency_code`: currency code (USD, EUR, etc.)

**Identifiers:**

* `uuid4`: UUID version 4
* `md5`: MD5 hash (32 hex characters)
* `sha1`: SHA-1 hash (40 hex characters)
* `sha256`: SHA-256 hash (64 hex characters)
* `ssn`: Social Security Number (country-specific format)
* `license_plate`: vehicle license plate (location-aware for CA, US, DE, AU, GB)

**Barcodes:**

* `ean8`: EAN-8 barcode with valid check digit
* `ean13`: EAN-13 barcode with valid check digit

**Date/Time:**

* `date_this_year`: a date within the current year
* `date_this_decade`: a date within the current decade
* `date_between`: a random date between 2000 and 2025
* `date_range`: two dates joined with an en-dash (e.g., `"2012-05-12 - 2015-11-22"`)
* `future_date`: a date up to 1 year in the future
* `past_date`: a date up to 10 years in the past
* `time`: a time value

**Text:**

* `word`: single word
* `sentence`: full sentence
* `paragraph`: paragraph of text
* `text`: multiple paragraphs

**Miscellaneous:**

* `color_name`: color name
* `file_name`: file name
* `file_extension`: file extension
* `mime_type`: MIME type
* `user_agent`: browser user agent string (country-weighted)
* `locale_code`: locale identifier (e.g., `"en_US"`, `"de_DE"`; multilingual countries return a random official locale)

# Output Formats

The [generate\_dataset()](../../reference/generate_dataset.md#pointblank.generate_dataset) function supports multiple output formats via the `output=` parameter,
making it easy to integrate with your preferred data processing library.

```{.python .cell-code}
schema = pb.Schema(
    id=pb.int_field(min_val=1),
    name=pb.string_field(preset="name"),
)
```

The default output is a Polars DataFrame, which offers excellent performance and a modern API for
data manipulation:

```{.python .cell-code}
polars_df = pb.generate_dataset(schema, n=100, seed=23, output="polars")

pb.preview(polars_df)
```

*\[Rich HTML output --- view on the documentation site\]*

If your workflow uses Pandas, simply specify `output="pandas"` to get a **Pandas DataFrame**:

```{.python .cell-code}
pandas_df = pb.generate_dataset(schema, n=100, seed=23, output="pandas")

pb.preview(pandas_df)
```

*\[Rich HTML output --- view on the documentation site\]*

Both formats work seamlessly with Pointblank's validation functions, so you can choose whichever
fits best with your existing data pipeline.

# Using Generated Data for Validation Testing

A common use case is generating test data to validate your validation rules:

```{.python .cell-code}
# Define a schema with constraints
schema = pb.Schema(
    user_id=pb.int_field(min_val=1, unique=True),
    email=pb.string_field(preset="email"),
    age=pb.int_field(min_val=18, max_val=100),
    status=pb.string_field(allowed=["active", "pending", "inactive"]),
)

# Generate test data
test_data = pb.generate_dataset(schema, n=100, seed=23)

# Validate the generated data (it should pass all checks)
validation = (
    pb.Validate(test_data)
    .col_vals_gt("user_id", 0)
    .col_vals_regex("email", r".+@.+\..+")
    .col_vals_between("age", 18, 100)
    .col_vals_in_set("status", ["active", "pending", "inactive"])
    .interrogate()
)

validation
```

*\[Rich HTML output --- view on the documentation site\]*

Since the generated data respects the constraints defined in the schema, it should pass all
validation checks. This workflow is particularly useful for testing validation logic before
applying it to production data, or for creating reproducible test fixtures in your CI/CD pipeline.

# Conclusion

Test data generation provides a convenient way to create realistic synthetic datasets directly from
schema definitions. While the concept is straightforward (defining field types and constraints, then
generating matching data), the feature can be invaluable in many development and testing workflows.
By incorporating test data generation into your process, you can:

* quickly prototype validation rules before working with production data
* create reproducible test fixtures for automated testing and CI/CD pipelines
* generate locale-specific data for internationalization testing across 100 countries
* ensure coherent relationships between related fields like names, emails, addresses, jobs, and
  license plates
* produce datasets of any size with consistent, realistic values

Whether you're building validation logic, testing data pipelines, or simply need sample data for
development, the schema-based generation approach gives you precise control over data
characteristics while maintaining the realism needed to uncover edge cases and validate your
assumptions about data quality.
