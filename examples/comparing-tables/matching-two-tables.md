# Matching Two Tables

Validation of a rewritten pipeline against the output of the old one:

*\[Rich HTML output --- view on the documentation site\]*

`<br>`{=html}
`<p style="text-transform: uppercase;">`{=html}Report for *Step 3*, with the differences that are left:`</p>`{=html}

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb
import polars as pl

old_output = pl.DataFrame(
    {
        "order_id": [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008],
        "customer": ["Ana", "Ben", "Cho", "Dev", "Eli", "Fay", "Gus", "Hal"],
        "amount": [25.00, 40.50, 12.75, 99.99, 5.00, 18.25, 64.10, 30.00],
    }
)

new_output = pl.DataFrame(
    {
        "order_id": [1001, 1002, 1004, 1005, 1006, 1007, 1008, 1009],
        "customer": ["Ana", "Ben", "Dev", "eli ", "Fay", "Gus", "Hal", "Ivy"],
        "amount": [25.00, 40.504, 99.99, 5.00, 18.25, 64.10, 33.00, 7.50],
    }
)

validation = (
    pb.Validate(data=new_output, tbl_name="new_output", label="Rewritten pipeline")
    .tbl_match(tbl_compare=old_output, keys="order_id")  # STEP 1: lined up by key
    .tbl_match(                                          # STEP 2: rounding is fine
        tbl_compare=old_output, keys="order_id", tolerance={"amount": 0.01}
    )
    .tbl_match(                                          # STEP 3: and name case, spaces
        tbl_compare=old_output,
        keys="order_id",
        tolerance={"amount": 0.01},
        normalize={"customer": ["strip", "lower"]},
    )
    .interrogate()
)
```

```python
validation.get_step_report(i=3)
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
