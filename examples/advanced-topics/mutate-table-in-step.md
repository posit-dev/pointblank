# Mutate the Table in a Validation Step

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb
import polars as pl
import narwhals as nw

# Define preprocessing functions
def get_median_a(df):
    """Use a Polars expression to aggregate column `a`."""
    return df.select(pl.median("a"))

def add_b_length_column(df):
    """Use Narwhals to add a string length column `b_len`."""
    return (
        nw.from_native(df)
        .with_columns(b_len=nw.col("b").str.len_chars())
    )

validation = (
    pb.Validate(
        data=pb.load_dataset(dataset="small_table", tbl_type="polars")
    )
    .col_vals_between(
        columns="a",
        left=3, right=6,
        pre=get_median_a
    )
    .col_vals_eq(
        columns="b_len",
        value=9,
        pre=add_b_length_column
    )
    .interrogate()
)

validation
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
