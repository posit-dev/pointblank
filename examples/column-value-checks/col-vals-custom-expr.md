# Custom Expression for Checking Column Values

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb

validation = (
    pb.Validate(
        data=pb.load_dataset(dataset="small_table", tbl_type="pandas")
    )
    .col_vals_expr(expr=lambda df: (df["d"] % 1 != 0) & (df["a"] < 10))  # Pandas column expr
    .interrogate()
)

validation
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
