# Geospatial Checks in DuckDB

Validation of a DuckDB table with a geometry column:

*\[Rich HTML output --- view on the documentation site\]*

`<br>`{=html}
`<p style="text-transform: uppercase;">`{=html}Report for *Step 3*, with the reason each route failed:`</p>`{=html}

*\[Rich HTML output --- view on the documentation site\]*

```python
import pointblank as pb
import ibis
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

# Make a DuckDB table where `path` is a GEOMETRY column
con = ibis.duckdb.connect()
con.load_extension("spatial")
con.create_table("routes_wkt", routes)
con.raw_sql("CREATE VIEW routes AS SELECT route, ST_GeomFromText(path) AS path FROM routes_wkt")

route_length = pb.geo.length("path", geodesic=True)

# Each check is compiled to DuckDB's spatial SQL and runs in the database
validation = (
    pb.Validate(data=con.table("routes"), tbl_name="routes", label="Routes in DuckDB")
    .col_vals_geo_valid(columns="path")                                   # STEP 1: a zero-length line
    .col_vals_geo_type(columns="path", types="LineString")                # STEP 2: a point
    .col_vals_geo_in_region(columns="path", region="CA")                  # STEP 3: swapped, crosses the US
    .col_vals_between(columns=route_length, left=1_000, right=1_000_000)  # STEP 4: zero-length routes
    .interrogate()
)
```

```python
validation.get_step_report(i=3)
```

Preview of Input Table

*\[Rich HTML output --- view on the documentation site\]*
