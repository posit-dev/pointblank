# elements()

Check each element of each row's list, as the column of a validation step.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/_nested.py#L567-L689)

``` python
elements(
    column,
    how="all",
)
```

Given to the `columns=` argument of a validation method, `elements("tags")` makes the step check every element of the lists in the `tags` column: `col_vals_in_set(columns=pb.elements("tags"), set=["gift", "sale", "new"])` checks that each tag is one of those. Each row is still one test unit, and it passes when all of its elements pass (or, with `how="any"`, when at least one of them does). So the step's counts and its failing rows (in the data extracts, [get_row_flags()](../reference/Validate.get_row_flags.md#pointblank.Validate.get_row_flags), and [get_sundered_data()](../reference/Validate.get_sundered_data.md#pointblank.Validate.get_sundered_data)) are those of the table's rows.

An empty list passes with `how="all"` (none of its elements fail) and fails with `how="any"` (none of them pass). A null list passes or fails as `na_pass=` says, and a null element is checked as any null value is (e.g., it passes [col_vals_gt()](../reference/Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt) only with `na_pass=True`).

For a list of structs, the path can go on into the fields of the elements: `elements("items.price")` checks the `price` of each element of `items`. The list itself can also be a field of a struct column (e.g., `"order.lines"`), and a column with exactly the name given is used if there is one. A fixed-size list (e.g., the Polars `Array` type) is checked as a list.

It works with the methods that check each value on its own: the comparisons ([col_vals_gt()](../reference/Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt) and the others, also with a `pb.col()` value, which is the value of the element's row), [col_vals_between()](../reference/Validate.col_vals_between.md#pointblank.Validate.col_vals_between), [col_vals_outside()](../reference/Validate.col_vals_outside.md#pointblank.Validate.col_vals_outside), [col_vals_in_set()](../reference/Validate.col_vals_in_set.md#pointblank.Validate.col_vals_in_set), [col_vals_not_in_set()](../reference/Validate.col_vals_not_in_set.md#pointblank.Validate.col_vals_not_in_set), [col_vals_null()](../reference/Validate.col_vals_null.md#pointblank.Validate.col_vals_null), [col_vals_not_null()](../reference/Validate.col_vals_not_null.md#pointblank.Validate.col_vals_not_null), [col_vals_blank()](../reference/Validate.col_vals_blank.md#pointblank.Validate.col_vals_blank), [col_vals_not_blank()](../reference/Validate.col_vals_not_blank.md#pointblank.Validate.col_vals_not_blank), [col_vals_regex()](../reference/Validate.col_vals_regex.md#pointblank.Validate.col_vals_regex), [col_vals_within_spec()](../reference/Validate.col_vals_within_spec.md#pointblank.Validate.col_vals_within_spec), and [col_vals_str_len()](../reference/Validate.col_vals_str_len.md#pointblank.Validate.col_vals_str_len). With any other method it's an error.

A column that isn't in the table, one that isn't a list, or a field that the elements don't have makes the step an evaluation error, with a note that says why. The lists of a pandas `object` column can't be read, so use `ArrowDtype` columns (or a Polars table) for them. The lists of pyarrow and pandas tables are taken apart with Polars, so Polars needs to be installed for those.

The step is shown as `elements(tags)` in the reports (`elements(tags, any)` with `how="any"`). The helper is written out exactly by [`Validate.to_code()`](../reference/Validate.to_code.md#pointblank.Validate.to_code) and [`Validate.to_yaml()`](../reference/Validate.to_yaml.md#pointblank.Validate.to_yaml), so a YAML configuration can use it (`columns: pb.elements("tags")`) without `allow_python=True`.

## Parameters

`column: str`  
The name of a list column, or a path to a list field of a struct column (e.g., `"order.lines"`). For a list of structs, the path can end with a field of the elements (e.g., `"items.price"`).

`how: Literal["all", "any"] = "all"`  
Whether a row passes when all of its elements pass (`"all"`, the default) or when at least one of them does (`"any"`).

## Returns

`ListElements`  
The elements of the lists, for the `columns=` argument of a validation method.

## Examples

Here's a table of orders with a list of items (each a struct with a `sku` and a `price`) and a list of tags:

``` python
import pointblank as pb
import polars as pl

orders = pl.DataFrame(
    {
        "order_id": [1, 2, 3, 4],
        "items": [
            [{"sku": "A1", "price": 12.5}],
            [],
            [{"sku": "B2", "price": 8.0}, {"sku": "C3", "price": -3.0}],
            None,
        ],
        "tags": [["gift", "sale"], ["new"], ["sale", "promo"], []],
    }
)

pb.preview(orders)
```

|  | order_id *Int64* | items *List* | tags *List* |
|----|----|----|----|
| 1 | 1 | \[{"sku": "A1", "price": 12.5}\] | \["gift", "sale"\] |
| 2 | 2 | \[\] | \["new"\] |
| 3 | 3 | \[{"sku": "B2", "price": 8.0}, {"sku": "C3", "price": -3.0}\] | \["sale", "promo"\] |
| 4 | 4 | None | \[\] |

Let's check that every tag is a known one, that every item has a positive price, and that each order has the `"sale"` tag:

``` python
validation = (
    pb.Validate(data=orders)
    .col_vals_in_set(columns=pb.elements("tags"), set=["gift", "sale", "new"])
    .col_vals_gt(columns=pb.elements("items.price"), value=0)
    .col_vals_in_set(columns=pb.elements("tags", how="any"), set=["sale"])
    .interrogate()
)

validation
```

[TABLE]

Each step has four test units, one for each order. In the first step, order `3` failed (its `"promo"` tag isn't in the set), and order `4` passed, since an empty list has no element that fails. The second step failed order `3`, for its item with a negative price, and order `4`, for its null list of items. The third step failed orders `2` and `4`, which don't have a `"sale"` tag. The failing rows of a step are the orders, with their lists:

``` python
pb.preview(validation.get_data_extracts(i=2, frame=True))
```

|  | order_id *Int64* | items *List* | tags *List* |
|----|----|----|----|
| 3 | 3 | \[{"sku": "B2", "price": 8.0}, {"sku": "C3", "price": -3.0}\] | \["sale", "promo"\] |
| 4 | 4 | None | \[\] |

Order `2` passed the second step: its list of items is empty, so none of its prices fail.

## See Also

[list_len()](../reference/list_len.md#pointblank.list_len)  
Check the number of elements in each row's list, as the column of a validation step.
