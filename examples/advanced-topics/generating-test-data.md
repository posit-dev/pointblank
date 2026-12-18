# Generating Test Data

Validation of generated customer data:

*\[Rich HTML output --- view on the documentation site\]*

`<br>`{=html}
`<p style="text-transform: uppercase;">`{=html}Report for *Step 1*, the generated table compared to its schema:`</p>`{=html}

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb

schema = pb.Schema(
    customer_id=pb.int_field(min_val=1000, max_val=9999, unique=True),
    **pb.profile_fields(set="minimal"),  # names, emails, and phone numbers that go together
    country=pb.string_field(preset="country_code_2"),
    plan=pb.string_field(allowed=["free", "pro", "team"]),
    monthly_fee=pb.float_field(min_val=0, max_val=99, precision=2),
    signup_date=pb.date_field(min_date="2025-01-01", max_date="2026-11-30"),
    referral_code=pb.string_field(pattern=r"REF-[A-Z]{4}", nullable=True, null_probability=0.2),
)

# 200 rows of customers from three countries
customers = pb.generate_dataset(schema, n=200, seed=23, country=["US", "DE", "JP"])

validation = (
    pb.Validate(data=customers, tbl_name="customers", label="Generated customers")
    .col_schema_match(schema=schema)                                        # STEP 1
    .rows_distinct(columns_subset="customer_id")                            # STEP 2
    .col_vals_regex(columns="email", pattern=r"^[^@\s]+@[^@\s]+\.[a-z]+$")  # STEP 3
    .col_vals_in_set(columns="country", set=["US", "DE", "JP"])             # STEP 4
    .col_vals_in_set(columns="plan", set=["free", "pro", "team"])           # STEP 5
    .col_vals_between(columns="monthly_fee", left=0, right=99)              # STEP 6
    .col_vals_between(                                                      # STEP 7
        columns="signup_date", left="2025-01-01", right="2026-11-30"
    )
    .col_vals_regex(                                                        # STEP 8
        columns="referral_code", pattern=r"^REF-[A-Z]{4}$", na_pass=True
    )
    .interrogate()
)
```

```python
validation.get_step_report(i=1)
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
