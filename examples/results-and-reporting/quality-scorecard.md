# Quality Scorecard

A scorecard of the data quality of a week of sales:

*\[Rich HTML output --- view on the documentation site\]*

`<br>`{=html}
`<p style="text-transform: uppercase;">`{=html}The same scores for each store, from steps segmented by store:`</p>`{=html}

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb
import polars as pl
import random

rng = random.Random(3)
payments = ["card", "cash", "voucher"]


# The till at Eastgate drops some customer IDs and takes loyalty points (which it shouldn't),
# and Riverside has charged 10% too much for some items
def receipt(store, k):
    price = round(rng.uniform(2, 80), 2)
    quantity = rng.randint(1, 4)
    total = price * quantity * (1.1 if store == "Riverside" and k % 9 == 0 else 1)
    return {
        "receipt_id": f"{store[0]}-{k:04d}",
        "store": store,
        "customer_id": None if store == "Eastgate" and k % 5 == 0 else rng.randint(1, 999),
        "payment": "points" if store == "Eastgate" and k % 7 == 0 else rng.choice(payments),
        "price": price,
        "quantity": quantity,
        "total": round(total, 2),
    }


stores = {"Northside": 120, "Riverside": 90, "Eastgate": 60}
sales = pl.DataFrame([receipt(store, k) for store, n in stores.items() for k in range(1, n + 1)])

# Three receipts from Northside were loaded twice
sales = pl.concat([sales, sales.head(3)])

validation = (
    pb.Validate(data=sales, tbl_name="sales", label="A week of sales")
    .col_vals_not_null(columns="customer_id", segments="store")          # STEPS 1-3: completeness
    .col_vals_in_set(columns="payment", set=payments, segments="store")  # STEPS 4-6: validity
    .col_vals_gt(columns="price", value=0, segments="store")             # STEPS 7-9: validity
    .col_vals_expr(                                                      # STEPS 10-12: consistency
        expr=(pl.col("total") - pl.col("price") * pl.col("quantity")).abs() < 0.01,
        segments="store",
        dimension="consistency",
    )
    .rows_distinct(columns_subset="receipt_id", segments="store")        # STEPS 13-15: uniqueness
    .interrogate()
)

validation.get_scorecard()
```

```python
validation.get_scorecard(by="store")
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
