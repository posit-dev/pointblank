# Nested Data

Validation of orders, with structs and lists in their columns:

*\[Rich HTML output --- view on the documentation site\]*

`<br>`{=html}
`<p style="text-transform: uppercase;">`{=html}Report for *Step 4*, the orders with an item that has a malformed SKU:`</p>`{=html}

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb
import polars as pl


def item(sku, qty, price):
    return {"sku": sku, "qty": qty, "price": price}


orders = pl.DataFrame(
    {
        "order_id": [5001, 5002, 5003, 5004, 5005, 5006, 5007, 5008],
        "customer": [
            {"name": "Ana Silva", "email": "ana.silva@example.com", "country": "PT"},
            {"name": "Ben Okafor", "email": "ben.okafor@example.com", "country": "NG"},
            {"name": "Chloé Martin", "email": "chloe.martin@example", "country": "FR"},
            {"name": "Dev Patel", "email": "dev.patel@example.com", "country": "IN"},
            {"name": "Emma Berg", "email": None, "country": "SE"},
            {"name": "Felix Wagner", "email": "felix.wagner@example.com", "country": "DE"},
            {"name": "Grace Kim", "email": "grace.kim@example.com", "country": "KR"},
            {"name": "Hugo Rossi", "email": "hugo.rossi@example.com", "country": "IT"},
        ],
        "items": [
            [item("MUG-01", 2, 12.0), item("TEA-07", 1, 8.5)],
            [item("KTL-02", 1, 49.0)],
            [item("MUG-01", 4, 12.0), item("TEA-03", 2, 6.0), item("TEA-07", 1, 8.5)],
            [],
            [item("TEA-03", 0, 6.0)],
            [item("KTL-02", 1, 49.0), item("MUG-01", 1, -12.0)],
            [item("TEA-07", 3, 8.5), item("MUG-01", 0, 12.0)],
            [item("tea-11", 1, 7.0), item("MUG-01", 1, 12.0)],
        ],
        "tags": [
            ["gift"], [], ["sale", "gift"], ["new"], ["sale"], ["gift", "promo"], [], ["new"],
        ],
    }
)

# Patterns for the emails and the SKUs
email = r"^[^@\s]+@[^@\s]+\.[a-z]+$"
sku = r"^[A-Z]{3}-\d{2}$"

validation = (
    pb.Validate(data=orders, tbl_name="orders", label="Orders, with nested data")
    .col_vals_not_null(columns="customer.email")                                # STEP 1: a struct
    .col_vals_regex(columns="customer.email", pattern=email, na_pass=True)      # STEP 2
    .col_vals_between(columns=pb.list_len("items"), left=1, right=20)           # STEP 3: lengths
    .col_vals_regex(columns=pb.elements("items.sku"), pattern=sku)              # STEP 4: each item
    .col_vals_gt(columns=pb.elements("items.qty"), value=0)                     # STEP 5
    .col_vals_gt(columns=pb.elements("items.price"), value=0)                   # STEP 6
    .col_vals_in_set(columns=pb.elements("tags"), set=["gift", "sale", "new"])  # STEP 7: each tag
    .interrogate()
)
```

```python
validation.get_step_report(i=4, columns_subset=["order_id", "items"])
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
