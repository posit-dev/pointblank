# Sundered Data

*\[Rich HTML output --- view on the documentation site\]*

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb
import polars as pl

validation = (
    pb.Validate(
        data=pb.load_dataset(dataset="small_table", tbl_type="pandas"),
        tbl_name="small_table",
        label="Sundering Data"
    )
    .col_vals_gt(columns="d", value=1000)
    .col_vals_le(columns="c", value=5)
    .interrogate()
)

validation
```

```python
pb.preview(validation.get_sundered_data(type="pass"))
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
