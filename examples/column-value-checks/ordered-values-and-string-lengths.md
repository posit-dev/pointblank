# Ordered Values and String Lengths

Validation of the trip log of a delivery van:

*\[Rich HTML output --- view on the documentation site\]*

`<br>`{=html}
`<p style="text-transform: uppercase;">`{=html}Report for *Step 2*, which allows a repeated reading and a small drop:`</p>`{=html}

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb
import polars as pl
from datetime import date

trips = pl.DataFrame(
    {
        "trip": ["T-0001", "T-0002", "T-003", "T-0004", "T-0005", "T-00006", "T-0007", "T-0008"],
        "date": pl.date_range(date(2026, 11, 2), date(2026, 11, 9), eager=True),
        "driver": ["Ana", "Ben", "", "Cho", "  ", "Ana", "Dev", "Eli"],
        "odometer": [10230, 10412, 10412, 10655, 10590, 10871, 10869, 11102],
    }
)

validation = (
    pb.Validate(data=trips, tbl_name="trips", label="Trip log")
    .col_vals_increasing(columns="odometer", order_by="date")  # STEP 1: strictly increasing
    .col_vals_increasing(                                      # STEP 2: repeats and drops of 5 pass
        columns="odometer", order_by="date", allow_stationary=True, decreasing_tol=5
    )
    .col_vals_str_len(columns="trip", min_val=6, max_val=6)    # STEP 3: six characters
    .col_vals_not_blank(columns="driver")                      # STEP 4: empty or only spaces
    .interrogate()
)
```

```python
validation.get_step_report(i=2)
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
