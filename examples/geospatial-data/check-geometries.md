# Checking Geometries

Validation of service-zone polygons in a GeoDataFrame:

*\[Rich HTML output --- view on the documentation site\]*

`<br>`{=html}
`<p style="text-transform: uppercase;">`{=html}Report for *Step 1*, with the reason each geometry is invalid:`</p>`{=html}

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb
import geopandas as gpd
import shapely

zones = gpd.GeoDataFrame(
    {
        "zone": ["Toronto", "Ottawa", "Montréal", "Kingston", "Mauricie", "Estrie", "Saguenay"],
        "geometry": [
            shapely.Point(-79.45, 43.75).buffer(0.6, quad_segs=4),
            shapely.Point(-75.4, 45.3).buffer(0.7, quad_segs=4),
            shapely.Point(-73.6, 45.6).buffer(0.5, quad_segs=4),
            shapely.Polygon([(-77.6, 44.0), (-76.3, 44.4), (-76.3, 44.0), (-77.6, 44.4)]),
            shapely.Polygon(),
            shapely.GeometryCollection(
                [
                    shapely.Point(-72.3, 45.5).buffer(0.6, quad_segs=4),
                    shapely.LineString([(-72.3, 45.5), (-71.5, 45.3)]),
                ]
            ),
            shapely.Polygon([(-71.4, 48.2), (-70.7, 48.2), (-71.05, 48.7)]),
        ],
    },
    crs="EPSG:4326",
)

validation = (
    pb.Validate(data=zones, tbl_name="zones", label="Service zones", thresholds=(1, 0.2))
    .col_vals_geo_valid(columns="geometry")                                    # STEP 1: bow-tie, empty
    .col_vals_geo_type(columns="geometry", types=["Polygon", "MultiPolygon"])  # STEP 2: empty, collection
    .col_vals_ge(columns=pb.geo.n_points("geometry"), value=5)                 # STEP 3: too few vertices
    .col_geo_crs_match(columns="geometry", crs=4326)                           # STEP 4: CRS is WGS 84
    .interrogate()
)
```

```python
validation.get_step_report(i=1)
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
