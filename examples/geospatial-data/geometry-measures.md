# Measures of Geometries

Validation of delivery routes stored as WKT strings:

*\[Rich HTML output --- view on the documentation site\]*

`<br>`{=html}
`<p style="text-transform: uppercase;">`{=html}Report for *Step 3*, with the computed length of each failing route:`</p>`{=html}

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb
import polars as pl

routes = pl.DataFrame(
    {
        "route": [
            "Toronto-Montréal", "Montréal-Québec", "Ottawa-Gatineau", "Windsor-Detroit",
            "Kingston (swapped)", "Hamilton depot", "Barrie loop",
        ],
        "path": [
            "LINESTRING (-79.38 43.65, -76.48 44.23, -73.57 45.50)",
            "LINESTRING (-73.57 45.50, -72.54 46.34, -71.21 46.81)",
            "LINESTRING (-75.70 45.42, -75.70 45.48)",
            "LINESTRING (-83.04 42.32, -83.05 42.33)",
            "LINESTRING (44.23 -76.48, 45.42 -75.70)",
            "POINT (-79.87 43.26)",
            "LINESTRING (-79.69 44.39, -79.69 44.39)",
        ],
    }
)

# Geodesic length in metres, with the WKT taken as longitude and latitude
route_length = pb.geo.length("path", format="wkt", geodesic=True)

validation = (
    pb.Validate(data=routes, tbl_name="routes", label="Route lengths and shapes")
    .col_vals_geo_type(columns="path", types="LineString", format="wkt")  # STEP 1: a point
    .col_vals_ge(columns=pb.geo.n_points("path", format="wkt"), value=2)  # STEP 2: a single vertex
    .col_vals_between(columns=route_length, left=1_000, right=1_000_000)  # STEP 3: zero-length routes
    .col_sum_lt(columns=route_length, value=1_000_000)                    # STEP 4: total under 1,000 km
    .interrogate()
)
```

```python
validation.get_step_report(i=3)
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
