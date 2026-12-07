# Checking Nested Data

Tables that come from JSON, Parquet files, event streams, and APIs often have nested columns. A *struct* column has a few named fields in each row (an `address` with a `country` and a `postal_code`), and a *list* column has a list of values in each row (the `tags` of an order, or its `items`, each a struct with a `sku` and a `price`). Pointblank checks the fields of structs and the lengths and elements of lists with the usual validation methods, so a nested table is validated like any other.

## A Table with Nested Columns

Let's make a small table of orders. The `customer` and `address` columns are structs, `items` is a list of structs, and `tags` is a list of strings. A few of the values have problems: a customer without an `id`, an email address without a domain, an address in a country that isn't served, an order with no items, an item with a negative price, and a tag that isn't one of the known ones.

``` python
import pointblank as pb
import polars as pl

orders = pl.DataFrame(
    {
        "order_id": [101, 102, 103, 104, 105],
        "customer": [
            {"id": 1, "email": "ana@example.com"},
            {"id": 2, "email": None},
            {"id": None, "email": "li@example.com"},
            {"id": 4, "email": "sam@example.com"},
            {"id": 5, "email": "kim@example"},
        ],
        "address": [
            {"country": "CA", "postal_code": "K1A 0B1"},
            {"country": "US", "postal_code": "10001"},
            {"country": "MX", "postal_code": "06600"},
            {"country": "FR", "postal_code": "75001"},
            None,
        ],
        "items": [
            [{"sku": "A1", "price": 12.5, "qty": 1}],
            [{"sku": "B2", "price": 8.0, "qty": 2}, {"sku": "C3", "price": -3.0, "qty": 1}],
            [],
            [{"sku": "D4", "price": 20.0, "qty": 3}],
            None,
        ],
        "tags": [["gift"], ["sale", "new"], [], ["clearance"], ["sale"]],
    }
)

pb.preview(orders)
```

|  | order_id *Int64* | customer *Struct* | address *Struct* | items *List* | tags *List* |
|----|----|----|----|----|----|
| 1 | 101 | {"id": 1, "email": "ana@example.com"} | {"country": "CA", "postal_code": "K1A 0B1"} | \[{"sku": "A1", "price": 12.5, "qty": 1}\] | \["gift"\] |
| 2 | 102 | {"id": 2, "email": null} | {"country": "US", "postal_code": "10001"} | \[{"sku": "B2", "price": 8.0, "qty": 2}, {"sku": "C3", "price": -3.0, "qty": 1}\] | \["sale", "new"\] |
| 3 | 103 | {"id": null, "email": "li@example.com"} | {"country": "MX", "postal_code": "06600"} | \[\] | \[\] |
| 4 | 104 | {"id": 4, "email": "sam@example.com"} | {"country": "FR", "postal_code": "75001"} | \[{"sku": "D4", "price": 20.0, "qty": 3}\] | \["clearance"\] |
| 5 | 105 | {"id": 5, "email": "kim@example"} | None | None | \["sale"\] |

The preview, the reports, and the data extracts show a nested value as its JSON text.

## Fields of Struct Columns

A field of a struct column is given by its *path*: the name of the column, a dot, and the name of the field. A path can be used anywhere that a column name can, so `columns="address.country"` checks the `country` field of the `address` column:

``` python
(
    pb.Validate(data=orders, tbl_name="orders")
    .col_vals_not_null(columns="customer.id")
    .col_vals_regex(columns="customer.email", pattern=r"^[^@]+@[^@]+\.[a-z]+$", na_pass=True)
    .col_vals_in_set(columns="address.country", set=["CA", "US", "MX"])
    .interrogate()
)
```

[TABLE]

The report shows the paths, and each row of the table is a test unit, as for any column. The last step has two failing rows: order `104`, whose address is in France, and order `105`, whose address is null (a field of a null struct is null). The data extract of a step has the failing rows with all of their columns, and the field that the step checked is added to it under its path:

``` python
validation = (
    pb.Validate(data=orders, tbl_name="orders")
    .col_vals_in_set(columns="address.country", set=["CA", "US", "MX"])
    .interrogate()
)

pb.preview(validation.get_data_extracts(i=1, frame=True))
```

|  | order_id *Int64* | customer *Struct* | address *Struct* | items *List* | tags *List* | address.country *String* |
|----|----|----|----|----|----|----|
| 4 | 104 | {"id": 4, "email": "sam@example.com"} | {"country": "FR", "postal_code": "75001"} | \[{"sku": "D4", "price": 20.0, "qty": 3}\] | \["clearance"\] | FR |
| 5 | 105 | {"id": 5, "email": "kim@example"} | None | None | \["sale"\] | None |

Paths work in the other places that take a column name too:

- comparisons with another column, as in `col_vals_gt(columns="order_id", value=pb.col("customer.id"))`;
- the aggregate methods, as in `col_avg_ge(columns="items_summary.total", value=10)`;
- `columns_subset=` in [`Validate.rows_distinct()`](../../reference/Validate.rows_distinct.md#pointblank.Validate.rows_distinct) and [`Validate.rows_complete()`](../../reference/Validate.rows_complete.md#pointblank.Validate.rows_complete), to compare or check the fields of rows;
- [`Validate.col_exists()`](../../reference/Validate.col_exists.md#pointblank.Validate.col_exists), which checks that the struct has the field.

A path can go through several levels of structs (e.g., `"order.customer.id"`).

### How a Path Is Read

A column with exactly the name given is always used, so a column whose own name has a dot (e.g., a column named `"address.country"`) keeps its meaning. Otherwise the name is split on its dots: the first part must be a column of the table, and each part after it a field of the struct before it. When a field isn't there, the step can't be evaluated, and its note gives the fields that the struct has:

``` python
(
    pb.Validate(data=orders, tbl_name="orders")
    .col_vals_not_null(columns="address.street")
    .interrogate()
)
```

|  |  | STEP | COLUMNS | VALUES | TBL | EVAL | UNITS | PASS | FAIL | W | E | C | EXT |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| \#4CA64C66 | 1 |  col_vals_not_null       col_vals_not_null() | address.street | -- |  | 💥 | -- | -- | -- | -- | -- | -- | -- |
|  **Notes** STEP 1 (eval_error) `address` has no field `street`; its fields are `country`, `postal_code`. |  |  |  |  |  |  |  |  |  |  |  |  |  |

The other steps of a validation are still interrogated when one of them has an evaluation error.

## Lengths of Lists

A list column can't be compared with a value, but the lengths of its lists can. [`list_len()`](../../reference/list_len.md#pointblank.list_len) is given to `columns=` in place of a column name, and the step checks the number of elements in each row's list, as though it were a column of integers. Let's check that each order has between 1 and 50 items:

``` python
validation = (
    pb.Validate(data=orders, tbl_name="orders")
    .col_vals_between(columns=pb.list_len("items"), left=1, right=50)
    .interrogate()
)

validation
```

[TABLE]

Two orders failed: order `103` has an empty list (a length of `0`), and the list of order `105` is null (so its length is null, which fails unless `na_pass=True`). The extract has the lengths in a `list_len(items)` column:

``` python
pb.preview(validation.get_data_extracts(i=1, frame=True))
```

|  | order_id *Int64* | customer *Struct* | address *Struct* | items *List* | tags *List* | list_len(items) *UInt32* |
|----|----|----|----|----|----|----|
| 3 | 103 | {"id": null, "email": "li@example.com"} | {"country": "MX", "postal_code": "06600"} | \[\] | \[\] | 0 |
| 5 | 105 | {"id": 5, "email": "kim@example"} | None | None | \["sale"\] | None |

[list_len()](../../reference/list_len.md#pointblank.list_len) works with the methods that check the values of a column: the comparisons (also with a `pb.col()` value), the ranges, the sets, the null checks, and the aggregates (e.g., `col_avg_ge(columns=pb.list_len("tags"), value=1)` checks the average number of tags).

## Elements of Lists

[`elements()`](../../reference/elements.md#pointblank.elements) checks each element of each row's list. Each row is still one test unit, and it passes when all of its elements pass. For a list of structs, the path can go on into the fields of the elements, so `pb.elements("items.price")` checks the `price` of every item:

``` python
(
    pb.Validate(data=orders, tbl_name="orders")
    .col_vals_gt(columns=pb.elements("items.price"), value=0)
    .col_vals_in_set(columns=pb.elements("tags"), set=["gift", "sale", "new"])
    .col_vals_in_set(columns=pb.elements("tags", how="any"), set=["sale"])
    .interrogate()
)
```

[TABLE]

In the first step, order `102` failed for its item with a negative price, and order `105` for its null list of items. A null list passes or fails as `na_pass=` says, as a null value does, and a null element is checked as any null value is. The second step failed only order `104`, whose `"clearance"` tag isn't one of the known tags. Order `103` passed it, since an empty list has no elements that fail.

The third step uses `how="any"`: a row passes when at least one of its elements passes, so it checks that each order has the `"sale"` tag. Here an empty list fails, since none of its elements pass, and orders `101`, `103`, and `104` failed.

[elements()](../../reference/elements.md#pointblank.elements) works with the methods that check each value on its own: the comparisons, the ranges, the sets, the null checks, [`Validate.col_vals_regex()`](../../reference/Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex), [`Validate.col_vals_within_spec()`](../../reference/Validate.col_vals_within_spec.md#pointblank.Validate.col_vals_within_spec), and [`Validate.col_vals_str_len()`](../../reference/Validate.col_vals_str_len.md#pointblank.Validate.col_vals_str_len). With the methods that look at a column as a whole (e.g., the aggregates, or [`Validate.col_vals_increasing()`](../../reference/Validate.col_vals_increasing.md#pointblank.Validate.col_vals_increasing)) it's an error.

## Failing Rows

Since the test units of these steps are the rows of the table, the failing rows can be flagged and split off as for any other step. Here's the table from [`Validate.get_row_flags()`](../../reference/Validate.get_row_flags.md#pointblank.Validate.get_row_flags), with a flag for each step:

``` python
validation = (
    pb.Validate(data=orders, tbl_name="orders")
    .col_vals_in_set(columns="address.country", set=["CA", "US", "MX"])
    .col_vals_between(columns=pb.list_len("items"), left=1, right=50)
    .col_vals_gt(columns=pb.elements("items.price"), value=0)
    .interrogate()
)

pb.preview(validation.get_row_flags())
```

|  | order_id *Int64* | customer *Struct* | address *Struct* | items *List* | tags *List* | pb_failed_1\_ *Boolean* | pb_failed_2\_ *Boolean* | pb_failed_3\_ *Boolean* | pb_n_failed\_ *Int64* | pb_row_score\_ *Float64* |
|----|----|----|----|----|----|----|----|----|----|----|
| 1 | 101 | {"id": 1, "email": "ana@example.com"} | {"country": "CA", "postal_code": "K1A 0B1"} | \[{"sku": "A1", "price": 12.5, "qty": 1}\] | \["gift"\] | False | False | False | 0 | 1.0 |
| 2 | 102 | {"id": 2, "email": null} | {"country": "US", "postal_code": "10001"} | \[{"sku": "B2", "price": 8.0, "qty": 2}, {"sku": "C3", "price": -3.0, "qty": 1}\] | \["sale", "new"\] | False | False | True | 1 | 0.6666666666666666 |
| 3 | 103 | {"id": null, "email": "li@example.com"} | {"country": "MX", "postal_code": "06600"} | \[\] | \[\] | False | True | False | 1 | 0.6666666666666666 |
| 4 | 104 | {"id": 4, "email": "sam@example.com"} | {"country": "FR", "postal_code": "75001"} | \[{"sku": "D4", "price": 20.0, "qty": 3}\] | \["clearance"\] | True | False | False | 1 | 0.6666666666666666 |
| 5 | 105 | {"id": 5, "email": "kim@example"} | None | None | \["sale"\] | True | True | True | 3 | 0.0 |

The rows that passed every step are the ones from [`Validate.get_sundered_data()`](../../reference/Validate.get_sundered_data.md#pointblank.Validate.get_sundered_data):

``` python
pb.preview(validation.get_sundered_data(type="pass"))
```

|  | order_id *Int64* | customer *Struct* | address *Struct* | items *List* | tags *List* |
|----|----|----|----|----|----|
| 1 | 101 | {"id": 1, "email": "ana@example.com"} | {"country": "CA", "postal_code": "K1A 0B1"} | \[{"sku": "A1", "price": 12.5, "qty": 1}\] | \["gift"\] |

Only order `101` passed all three steps, with its nested values as they were.

## In YAML

A path is a string, so it's written as a column name. The helpers are written as they are in Python, and a YAML configuration can use them without `allow_python=True`:

``` python
yaml_config = """
tbl: orders
steps:
  - col_vals_in_set:
      columns: address.country
      set: [CA, US, MX]
  - col_vals_between:
      columns: pb.list_len("items")
      left: 1
      right: 50
  - col_vals_gt:
      columns: pb.elements("items.price")
      value: 0
"""

pb.yaml_interrogate(yaml_config, set_tbl=orders)
```

[TABLE]

[`Validate.to_code()`](../../reference/Validate.to_code.md#pointblank.Validate.to_code) and [`Validate.to_yaml()`](../../reference/Validate.to_yaml.md#pointblank.Validate.to_yaml) write paths and helpers in the same way, so a validation with them can be saved and read back.

## Backends

Fields and lists are read with each backend's own operations, so the checks run in the database for an Ibis table and in Spark for a PySpark DataFrame.

| Table | Fields and [list_len()](../../reference/list_len.md#pointblank.list_len) | [elements()](../../reference/elements.md#pointblank.elements) |
|----|----|----|
| Polars DataFrame or LazyFrame | yes | yes |
| pyarrow Table | yes | yes (the lists are taken apart with Polars) |
| pandas DataFrame with `ArrowDtype` columns | yes | yes (the lists are taken apart with Polars) |
| pandas DataFrame with `object` columns | no | no |
| Ibis table (e.g., DuckDB) | yes | yes |
| PySpark DataFrame | yes | yes |

A fixed-size list (e.g., the Polars `Array` type) is checked as a list. The values of a pandas `object` column of dicts and lists can't be read as fields or lists, so a step on one is an evaluation error with a note that says so. A pandas DataFrame with nested columns can be read with `ArrowDtype` columns (e.g., `pd.read_parquet(path, dtype_backend="pyarrow")`), or converted to a Polars DataFrame.

## Checks Written in SQL

[`Validate.col_vals_sql()`](../../reference/Validate.col_vals_sql.md#pointblank.Validate.col_vals_sql) reads nested values too, in the SQL of the table's backend. A field is written with a dot in Polars, DuckDB, and Spark SQL, and the length of a list with a function, whose name depends on the SQL (`array_length()` in Polars, `len()` in DuckDB):

``` python
(
    pb.Validate(data=orders, tbl_name="orders")
    .col_vals_sql("address.country IN ('CA', 'US', 'MX')")
    .col_vals_sql("array_length(tags) >= 1")
    .interrogate()
)
```

[TABLE]

This is handy for a rule that combines a few values of a row (e.g., a field and a list length), but a path or a helper is written the same way for every backend, and gives a report, notes, and extracts that show the field or list that was checked.

## Not Yet Supported

These aren't supported at present:

- field names that contain a dot (in a path, every dot separates a column or field from the field after it);
- an index into a list (e.g., the first tag), maps (key-value columns), and lists of lists;
- a path, [list_len()](../../reference/list_len.md#pointblank.list_len), or [elements()](../../reference/elements.md#pointblank.elements) in `segments=`;
- pandas `object` columns of dicts and lists.

For any of these, a step on a column made with `pre=` (or a [`Validate.col_vals_expr()`](../../reference/Validate.col_vals_expr.md#pointblank.Validate.col_vals_expr) or `col_vals_sql()` step) can do the check.
