# Reconciling Aggregates

Validation of order lines against the orders they belong to:

*\[Rich HTML output --- view on the documentation site\]*

`<br>`{=html}
`<p style="text-transform: uppercase;">`{=html}Report for *Step 2*, which compares the orders one by one:`</p>`{=html}

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb
import polars as pl

orders = pl.DataFrame(
    {
        "order_id": [1001, 1002, 1003, 1004, 1005, 1006],
        "customer": ["Ana", "Ben", "Cho", "Dev", "Eli", "Fay"],
        "total": [60.00, 45.50, 12.75, 99.99, 30.00, 18.25],
    }
)

order_lines = pl.DataFrame(
    {
        "order_id": [1001, 1001, 1002, 1002, 1003, 1005, 1005, 1006, 1007],
        "item": ["mug", "tea", "pen", "ink", "map", "cap", "bag", "kit", "lamp"],
        "amount": [25.00, 35.00, 40.50, 5.50, 12.75, 10.00, 20.00, 18.25, 97.00],
    }
)

validation = (
    pb.Validate(data=order_lines, tbl_name="order_lines", label="Order lines")
    .col_vals_in_table(  # STEP 1: every line has an order
        columns="order_id", ref_table=orders, ref_column="order_id"
    )
    .tbl_reconcile(      # STEP 2: each order's lines add up to its total
        tbl_compare=orders, keys="order_id", measures="total", column_map={"total": "amount"}
    )
    .tbl_reconcile(      # STEP 3: the grand total, within 1%
        tbl_compare=orders,
        measures="total",
        column_map={"total": "amount"},
        tolerance={"rtol": 0.01},
    )
    .interrogate()
)
```

```python
validation.get_step_report(i=2)
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
