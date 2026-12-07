# list_len()

Check the number of elements in each row's list, as the column of a validation step.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/_nested.py#L464-L562)

``` python
list_len(column)
```

A list column (e.g., `items`, with a list of the items of an order in each row) can't be compared with a value, but the lengths of its lists can. Given to the `columns=` argument of a validation method, `list_len("items")` makes the step check the number of elements in each row's list, as though it were a column of integers: `col_vals_between(columns=pb.list_len("items"), left=1, right=50)` checks that every order has between 1 and 50 items. An empty list has a length of `0`, and a null list a null length (so it passes or fails as `na_pass=` says).

It works with the methods that check the values of a column: the comparisons (e.g., [col_vals_gt()](../reference/Validate.col_vals_gt.md#pointblank.Validate.col_vals_gt), also with a `pb.col()` value), the ranges, the sets, the null checks, and the aggregate methods (e.g., [col_avg_ge()](../reference/Validate.col_avg_ge.md#pointblank.Validate.col_avg_ge) checks the average length). It can't be used in [col_exists()](../reference/Validate.col_exists.md#pointblank.Validate.col_exists) (which takes the name of the list column) or in `columns_subset=`.

The column can be a list field of a struct column, given by its path (e.g., `"order.lines"`), and a column with exactly the name given is used if there is one. A fixed-size list (e.g., the Polars `Array` type) is checked as a list. A column that isn't in the table, or that isn't a list, makes the step an evaluation error, with a note that says why. The lists of a pandas `object` column can't be read, so use `ArrowDtype` columns (or a Polars table) for them.

The step is shown as `list_len(items)` in the reports, and the column of lengths is in its data extracts under that name. The helper is written out exactly by [`Validate.to_code()`](../reference/Validate.to_code.md#pointblank.Validate.to_code) and [`Validate.to_yaml()`](../reference/Validate.to_yaml.md#pointblank.Validate.to_yaml), so a YAML configuration can use it (`columns: pb.list_len("items")`) without `allow_python=True`.

## Parameters

`column: str`  
The name of a list column, or a path to a list field of a struct column (e.g., `"order.lines"`).

## Returns

`ListLength`  
The lengths of the lists, for the `columns=` argument of a validation method.

## Examples

Here's a table of orders, each with a list of its items (one order has no items, and the items of another are missing):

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
    }
)

pb.preview(orders)
```

|  | order_id *Int64* | items *List* |
|----|----|----|
| 1 | 1 | \[{"sku": "A1", "price": 12.5}\] |
| 2 | 2 | \[\] |
| 3 | 3 | \[{"sku": "B2", "price": 8.0}, {"sku": "C3", "price": -3.0}\] |
| 4 | 4 | None |

Let's check that every order has between 1 and 10 items, with [list_len()](../reference/list_len.md#pointblank.list_len) as the column of the step:

``` python
validation = (
    pb.Validate(data=orders)
    .col_vals_between(columns=pb.list_len("items"), left=1, right=10)
    .interrogate()
)

validation
```

[TABLE]

Orders `2` (an empty list) and `4` (a null list) failed the step. The data extract of the step has the failing rows, with the lengths of their lists in the `list_len(items)` column:

``` python
pb.preview(validation.get_data_extracts(i=1, frame=True))
```

|     | order_id *Int64* | items *List* | list_len(items) *UInt32* |
|-----|------------------|--------------|--------------------------|
| 2   | 2                | \[\]         | 0                        |
| 4   | 4                | None         | None                     |

The length of order `4`'s list is null, so it would pass the step with `na_pass=True`.

## See Also

[elements()](../reference/elements.md#pointblank.elements)  
Check each element of each row's list, as the column of a validation step.
