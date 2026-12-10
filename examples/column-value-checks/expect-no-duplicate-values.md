# Checking for Duplicate Values

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb

validation = (
    pb.Validate(
        data=pb.load_dataset(dataset="small_table", tbl_type="polars")
    )
    .rows_distinct(columns_subset="b")   # expect no duplicate values in 'b'
    .interrogate()
)

validation
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
