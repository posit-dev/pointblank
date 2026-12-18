# YAML Validation

Validation of game revenue, from a YAML configuration:

*\[Rich HTML output --- view on the documentation site\]*

`<br>`{=html}
`<p style="text-transform: uppercase;">`{=html}The same validation, written as Python code:`</p>`{=html}

```python
import pointblank as pb

(
    pb.Validate(
        data=pb.load_dataset("game_revenue", tbl_type="polars"),
        tbl_name="game_revenue",
        label="Daily checks of game revenue",
        thresholds=pb.Thresholds(warning=0.01, error=0.05),
        brief=True,
    )
    .col_vals_regex(columns="player_id", pattern="^[A-Z]{12}[0-9]{3}$")
    .col_vals_gt(columns=["item_revenue", "session_duration"], value=0)
    .col_vals_ge(columns="session_duration", value=5)
    .col_vals_in_set(columns="item_type", set=["iap", "ad"])
    .col_vals_le(
        columns="item_revenue",
        value=1.5,
        segments=[("item_type", "ad")],
        brief="Ads never pay more than 1.50",
    )
    .col_vals_le(columns="start_day", value=pb.col("session_start"))
    .rows_distinct(columns_subset=["player_id", "session_id", "time"])
    .interrogate()
)
```

```python
import pointblank as pb

config = """
tbl: game_revenue
tbl_name: game_revenue
label: Daily checks of game revenue
thresholds:
  warning: 0.01
  error: 0.05
brief: true
steps:
- col_vals_regex:   # STEP 1: well-formed player IDs
    columns: player_id
    pattern: ^[A-Z]{12}[0-9]{3}$
- col_vals_gt:      # STEPS 2-3: a step per column
    columns: [item_revenue, session_duration]
    value: 0
- col_vals_ge:      # STEP 4
    columns: session_duration
    value: 5
- col_vals_in_set:  # STEP 5
    columns: item_type
    set: [iap, ad]
- col_vals_le:      # STEP 6: a check of the ads only
    columns: item_revenue
    value: 1.5
    segments: [[item_type, ad]]
    brief: Ads never pay more than 1.50
- col_vals_le:      # STEP 7: compared to another column
    columns: start_day
    value: pb.col("session_start")
- rows_distinct:    # STEP 8
    columns_subset: [player_id, session_id, time]
"""

validation = pb.yaml_interrogate(config)
```

```python
print(pb.yaml_to_python(config))
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
