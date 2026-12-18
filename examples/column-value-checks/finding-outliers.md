# Finding Outliers

Validation of daily orders that grow over two months:

*\[Rich HTML output --- view on the documentation site\]*

`<br>`{=html}
`<p style="text-transform: uppercase;">`{=html}Report for *Step 2*, which compares each day with the week before it:`</p>`{=html}

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb
import polars as pl
from datetime import date

orders = [100 + round(day * 3.4) + (day * 7 % 11 - 5) for day in range(60)]
orders[40] = 900  # A spike from a duplicated import
orders[50] = 150  # A drop from a partial load

returns = [5 + day * 3 % 4 for day in range(60)]
returns[20] = 40

daily = pl.DataFrame(
    {
        "date": pl.date_range(date(2026, 10, 1), date(2026, 11, 29), eager=True),
        "orders": orders,
        "returns": returns,
    }
)

validation = (
    pb.Validate(data=daily, tbl_name="daily", label="Daily orders and returns")
    .col_vals_not_outlier(columns="orders")                                  # STEP 1: all values
    .col_vals_not_outlier(columns="orders", window=7, k=5, order_by="date")  # STEP 2: the past week
    .col_vals_not_outlier(columns="returns", method="iqr")                   # STEP 3: by quartiles
    .interrogate()
)
```

```python
validation.get_step_report(i=2)
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
