# Checking Column Aggregates

Validation of this month's orders, with last month's as the reference:

*\[Rich HTML output --- view on the documentation site\]*

`<br>`{=html}
`<p style="text-transform: uppercase;">`{=html}Report for *Step 1*, with the two sums that were compared:`</p>`{=html}

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb
import polars as pl

last_month = pl.DataFrame(
    {
        "amount": [120.0, 85.5, 240.0, 60.0, 150.0, 99.0, 310.0, 45.0, 180.0, 75.0],
        "paid": [120.0, 85.5, 240.0, 60.0, 150.0, 99.0, 310.0, 45.0, 180.0, 75.0],
        "discount": [0.0, 0.05, 0.1, 0.0, 0.05, 0.0, 0.15, 0.0, 0.1, 0.05],
    }
)

orders = pl.DataFrame(
    {
        "amount": [110.0, 92.0, 205.0, 48.0, 130.0, 101.0, 260.0, 39.0, 75.0, 66.0],
        "paid": [110.0, 92.0, 205.0, 48.0, 130.0, 101.0, 206.0, 39.0, 75.0, 66.0],
        "discount": [0.0, 0.05, 0.1, 0.0, 0.05, 0.6, 0.15, 0.0, 0.5, 0.05],
    }
)

validation = (
    pb.Validate(data=orders, tbl_name="orders", label="Order totals", reference=last_month)
    .col_sum_eq(columns="amount", value=pb.ref("amount"), tol=0.1)  # STEP 1: last month's, ±10%
    .col_sum_eq(columns="paid", value=pb.col("amount"))             # STEP 2: paid in full
    .col_avg_le(columns="discount", value=0.1)                      # STEP 3: mean discount
    .col_sd_lt(columns="discount", value=0.1)                       # STEP 4: discount spread
    .col_avg_gt(columns="amount", value=50)                         # STEP 5: mean order
    .interrogate()
)
```

```python
validation.get_step_report(i=1)
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
