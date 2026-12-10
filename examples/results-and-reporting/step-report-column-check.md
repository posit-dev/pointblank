# Step Reports for Column Data Checks

*\[Rich HTML output --- view on the documentation site\]*

*\[Rich HTML output --- view on the documentation site\]*

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb

validation = (
    pb.Validate(
        data=pb.load_dataset(dataset="small_table"),
        tbl_name="small_table",
        label="Step reports for column data checks"
    )
    .col_vals_ge(columns="c", value=4, na_pass=True)                # has failing test units
    .col_vals_regex(columns="b", pattern=r"\d-[a-z]{3}-\d{3}")      # no failing test units
    .interrogate()
)

validation
```

```python
validation.get_step_report(i=1)
```

```python
validation.get_step_report(i=2)
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
