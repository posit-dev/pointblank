# Checking Coordinates

Validation of depot locations held as longitude and latitude:

*\[Rich HTML output --- view on the documentation site\]*

`<br>`{=html}
`<p style="text-transform: uppercase;">`{=html}Report for *Step 2*, with the reason each point failed:`</p>`{=html}

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb
import polars as pl

depots = pl.DataFrame(
    {
        "depot": [
            "Toronto", "Ottawa", "Montréal", "Québec", "Kingston",
            "London", "Burlington", "North Bay", "Rouyn-Noranda", "Cornwall",
        ],
        "lat": [43.653, 45.421, 45.502, 46.813, -76.486, 42.984, 44.476, 91.309, 0.0, None],
        "lon": [-79.383, -75.697, -73.567, -71.208, 44.231, 81.246, -73.212, -79.461, 0.0, None],
    }
)

# Treat the two columns as a single point
point = pb.geo.point(lon="lon", lat="lat")

validation = (
    pb.Validate(data=depots, tbl_name="depots", label="Depot locations", thresholds=(1, 0.2))
    .col_vals_geo_valid(columns=point)                           # STEP 1: out of range, null island, missing
    .col_vals_geo_in_region(columns=point, region="CA")          # STEP 2: swapped, sign dropped, in the US
    .col_vals_geo_in_region(columns=point, region=["CA", "US"])  # STEP 3: the US depot now passes
    .interrogate()
)
```

```python
validation.get_step_report(i=2)
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
