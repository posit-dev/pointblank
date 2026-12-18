# Custom Regions

Validation of store locations against three kinds of region:

*\[Rich HTML output --- view on the documentation site\]*

`<br>`{=html}
`<p style="text-transform: uppercase;">`{=html}Report for *Step 2*, the check against the WKT polygon:`</p>`{=html}

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb
import geopandas as gpd
import polars as pl
import shapely

stores = pl.DataFrame(
    {
        "store": [
            "Union", "Yorkdale", "Scarborough", "Mississauga",
            "Hamilton", "Barrie", "Oshawa", "Kingston",
        ],
        "lon": [-79.380, -79.452, -79.257, -79.644, -79.869, -79.690, -78.866, -76.486],
        "lat": [43.645, 43.725, 43.775, 43.589, 43.256, 44.389, 43.897, 44.231],
    }
)

# A region can be a WKT polygon...
gta = "POLYGON ((-80 43.4, -79 43.4, -79 43.8, -79.6 44.1, -80 44.1, -80 43.4))"

# ...or a table of polygons, where a point passes if it falls in any of them
delivery_zones = gpd.GeoDataFrame(
    {"zone": ["Toronto", "Hamilton"]},
    geometry=[
        shapely.Point(-79.45, 43.75).buffer(0.3),
        shapely.Point(-79.85, 43.25).buffer(0.2),
    ],
    crs="EPSG:4326",
)

point = pb.geo.point(lon="lon", lat="lat")

validation = (
    pb.Validate(data=stores, tbl_name="stores", label="Stores in the Greater Toronto Area")
    .col_vals_geo_in_region(columns=point, region=(-80, 43.4, -78.8, 44.1))  # STEP 1: a bounding box
    .col_vals_geo_in_region(columns=point, region=gta)                       # STEP 2: a WKT polygon
    .col_vals_geo_in_region(columns=point, region=delivery_zones)            # STEP 3: a GeoDataFrame
    .interrogate()
)
```

```python
validation.get_step_report(i=2)
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
