# Segmented Validation

Validation of game revenue, with steps for segments of the data:

*\[Rich HTML output --- view on the documentation site\]*

`<br>`{=html}
`<p style="text-transform: uppercase;">`{=html}Report for *Step 4*, the segment of players from paid campaigns:`</p>`{=html}

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb

game_revenue = pb.load_dataset(dataset="game_revenue", tbl_type="polars")

paid = ["facebook", "google", "apple", "other_campaign"]
unpaid = ["organic", "crosspromo"]

validation = (
    pb.Validate(data=game_revenue, tbl_name="game_revenue", label="Revenue by segment")
    .col_vals_gt(  # STEPS 1-2: each item type
        columns="item_revenue", value=0, segments="item_type"
    )
    .col_vals_le(  # STEP 3: ads only
        columns="item_revenue", value=1.5, segments=("item_type", ["ad"])
    )
    .col_vals_ge(  # STEPS 4-5: paid and unpaid
        columns="session_duration",
        value=5,
        segments=("acquisition", pb.seg_group([paid, unpaid])),
    )
    .interrogate()
)
```

```python
validation.get_step_report(
    i=4, columns_subset=["player_id", "item_type", "session_duration", "acquisition"]
)
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
