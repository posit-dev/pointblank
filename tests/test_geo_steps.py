from __future__ import annotations

import json
import os
import pickle

import pytest

import pointblank as pb
from pointblank import _geo_region
from pointblank._geo_region import parse_region

pl = pytest.importorskip("polars")
pd = pytest.importorskip("pandas")
shapely = pytest.importorskip("shapely")

from shapely.geometry import Point, Polygon, box  # noqa: E402

POINT = pb.geo.point(lon="lon", lat="lat")

# Toronto, Ottawa, Vancouver, Vancouver swapped, a missing longitude, Null Island, and Paris
STORES = {
    "store": ["toronto", "ottawa", "vancouver", "swapped", "missing", "origin", "paris"],
    "lon": [-79.38, -75.70, -123.12, 49.28, None, 0.0, 2.35],
    "lat": [43.65, 45.42, 49.28, -123.12, 10.0, 0.0, 48.86],
}

# A valid square, a bowtie (self-intersecting), a missing value, an empty polygon, and a point at
# the origin, as WKT
PARCELS_WKT = [
    "POLYGON ((0.5 0.5, 1 0.5, 1 1, 0.5 1, 0.5 0.5))",
    "POLYGON ((0 0, 1 1, 1 0, 0 1, 0 0))",
    None,
    "POLYGON EMPTY",
    "POINT (0 0)",
]


def _units(validation, i=1):
    info = validation.validation_info[i - 1]
    return info.n_passed, info.n_failed


def _note(validation, key, i=1):
    return validation.validation_info[i - 1].notes[key]["text"]


def _stores(kind):
    if kind == "polars":
        return pl.DataFrame(STORES)
    if kind == "polars-lazy":
        return pl.LazyFrame(STORES)
    if kind == "pandas":
        return pd.DataFrame(STORES)
    if kind == "pyarrow":
        pa = pytest.importorskip("pyarrow")
        return pa.table(STORES)
    ibis = pytest.importorskip("ibis")
    if kind == "duckdb":
        con = ibis.duckdb.connect()
    else:
        con = ibis.sqlite.connect()
    con.create_table("stores", pd.DataFrame(STORES))
    return con.table("stores")


BACKENDS = ["polars", "polars-lazy", "pandas", "pyarrow", "duckdb", "sqlite"]


# ---------------------------------------------------------------------------
# `pb.geo.point()`
# ---------------------------------------------------------------------------


def test_point():
    point = pb.geo.point(lon="x", lat="y")
    assert point.columns == ["x", "y"]
    assert str(point) == "point(x, y)"
    assert repr(point) == 'pb.geo.point(lon="x", lat="y")'
    assert point == pb.geo.point(lon="x", lat="y")
    assert point != pb.geo.point(lon="y", lat="x")
    assert hash(point) == hash(pb.geo.point(lon="x", lat="y"))
    assert pickle.loads(pickle.dumps(point)) == point


@pytest.mark.parametrize("lon, lat", [("", "lat"), ("lon", 1), ("lon", "lon")])
def test_point_errors(lon, lat):
    with pytest.raises(ValueError):
        pb.geo.point(lon=lon, lat=lat)


def test_point_is_keyword_only():
    with pytest.raises(TypeError):
        pb.geo.point("lon", "lat")  # type: ignore[misc]


# ---------------------------------------------------------------------------
# `col_vals_geo_valid()` with points
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", BACKENDS)
def test_geo_valid_points(kind):
    validation = pb.Validate(_stores(kind)).col_vals_geo_valid(POINT).interrogate()
    # The swapped point is out of range, and the missing one and Null Island fail
    assert _units(validation) == (4, 3)
    assert _note(validation, "geo_valid") == (
        "2 rows aren't valid: 1 out of range (`out_of_range`) and 1 at (0, 0) (`null_island`). "
        "The reason for each row is in the `pb_reason_` column. 1 row had a missing value and "
        "failed."
    )


def test_geo_valid_points_options():
    tbl = pl.DataFrame(STORES)
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_valid(POINT, allow_null_island=True, na_pass=True)
        .interrogate()
    )
    assert _units(validation) == (6, 1)
    assert _note(validation, "geo_valid").endswith(
        "1 row had a missing value and passed with `na_pass=True`."
    )


def test_geo_valid_points_nan_and_infinity():
    tbl = pl.DataFrame({"lon": [float("nan"), float("inf"), 10.0], "lat": [1.0, 1.0, 1.0]})
    validation = pb.Validate(tbl).col_vals_geo_valid(POINT).interrogate()
    assert _units(validation) == (1, 2)


def test_geo_valid_every_point_valid():
    tbl = pl.DataFrame({"lon": [1.0, 2.0], "lat": [3.0, 4.0]})
    validation = pb.Validate(tbl).col_vals_geo_valid(POINT).interrogate()
    assert _units(validation) == (2, 0)
    assert _note(validation, "geo_valid") == "Every point is valid."


def test_geo_valid_points_need_numbers():
    tbl = pl.DataFrame({"lon": ["1"], "lat": [2.0]})
    validation = pb.Validate(tbl).col_vals_geo_valid(POINT).interrogate()
    assert validation.validation_info[0].eval_error


def test_geo_valid_struct_fields():
    tbl = pl.DataFrame({"loc": [{"lon": 1.0, "lat": 2.0}, {"lon": 1.0, "lat": 99.0}]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_valid(pb.geo.point(lon="loc.lon", lat="loc.lat"))
        .interrogate()
    )
    assert _units(validation) == (1, 1)


# ---------------------------------------------------------------------------
# `col_vals_geo_valid()` with geometries
# ---------------------------------------------------------------------------


def _parcels(kind):
    if kind == "wkt":
        return pl.DataFrame({"id": range(5), "geom": PARCELS_WKT})
    geometries = [None if wkt is None else shapely.from_wkt(wkt) for wkt in PARCELS_WKT]
    if kind == "geopandas":
        gpd = pytest.importorskip("geopandas")
        return gpd.GeoDataFrame(
            {"id": range(5)}, geometry=geometries, crs="EPSG:4326"
        ).rename_geometry("geom")
    wkb = [None if g is None else shapely.to_wkb(g) for g in geometries]
    if kind == "wkb":
        return pl.DataFrame(
            {"id": range(5), "geom": wkb}, schema={"id": pl.Int64, "geom": pl.Binary}
        )
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    try:
        con.raw_sql("INSTALL spatial; LOAD spatial;")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"DuckDB's spatial extension isn't available ({e})")
    rows = ", ".join(
        f"({i}, {'NULL' if wkt is None else f'ST_GeomFromText({wkt!r})'})"
        for i, wkt in enumerate(PARCELS_WKT)
    )
    con.raw_sql(f"CREATE TABLE parcels AS SELECT * FROM (VALUES {rows}) AS t(id, geom)")
    return con.table("parcels")


@pytest.mark.parametrize("kind", ["wkt", "wkb", "geopandas", "duckdb"])
def test_geo_valid_geometries(kind):
    format = "wkt" if kind == "wkt" else None
    validation = pb.Validate(_parcels(kind)).col_vals_geo_valid("geom", format=format).interrogate()
    assert _units(validation) == (1, 4)
    note = _note(validation, "geo_valid")
    assert note.startswith("3 rows aren't valid: 1 invalid (`invalid")
    assert "1 empty (`empty`), and 1 at (0, 0) (`null_island`)" in note
    if kind != "duckdb":
        # (DuckDB has no `ST_IsValidReason()`)
        assert "`invalid`: 1 self-intersection" in note
    assert note.endswith("1 row had a missing value and failed.")


def test_geo_valid_geometry_options():
    validation = (
        pb.Validate(_parcels("wkt"))
        .col_vals_geo_valid("geom", allow_empty=True, allow_null_island=True, format="wkt")
        .interrogate()
    )
    assert _units(validation) == (3, 2)


def test_geo_valid_undecodable():
    tbl = pl.DataFrame({"geom": ["POINT (1 2)", "POINT (1", "not WKT"]})
    validation = pb.Validate(tbl).col_vals_geo_valid("geom", format="wkt").interrogate()
    assert _units(validation) == (1, 2)
    assert _note(validation, "geo_valid").startswith(
        "2 rows aren't valid: 2 can't be decoded (`undecodable`)."
    )


def test_geo_valid_out_of_range_only_when_geographic():
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("pyproj")
    far = [Point(500_000, 4_000_000)]
    projected = gpd.GeoDataFrame(geometry=far, crs="EPSG:32617")
    geographic = gpd.GeoDataFrame(geometry=far, crs="EPSG:4326")
    assert _units(pb.Validate(projected).col_vals_geo_valid("geometry").interrogate()) == (1, 0)
    assert _units(pb.Validate(geographic).col_vals_geo_valid("geometry").interrogate()) == (0, 1)


def test_geo_valid_step_report_has_the_reasons():
    validation = pb.Validate(_parcels("wkt")).col_vals_geo_valid("geom", format="wkt").interrogate()
    extract = validation.get_data_extracts(i=1, frame=True)
    reasons = extract["pb_reason_"].to_list()
    assert reasons[0].startswith("invalid: Self-intersection")
    assert reasons[1:] == [None, "empty", "null_island"]
    html = validation.get_step_report(i=1).as_raw_html()
    assert "pb_reason_" in html
    assert "null_island" in html


# ---------------------------------------------------------------------------
# `col_vals_geo_in_region()` with points
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", BACKENDS)
def test_in_country(kind):
    validation = pb.Validate(_stores(kind)).col_vals_geo_in_region(POINT, region="CA").interrogate()
    assert _units(validation) == (3, 4)
    assert _note(validation, "geo_in_region") == (
        "1 of the 3 failing points is inside the region with latitude and longitude swapped. "
        "1 row had a missing value and failed."
    )


@pytest.mark.parametrize("kind", BACKENDS)
def test_in_bbox(kind):
    validation = (
        pb.Validate(_stores(kind))
        .col_vals_geo_in_region(POINT, region=(-130, 40, -70, 60), na_pass=True)
        .interrogate()
    )
    assert _units(validation) == (4, 3)
    assert _note(validation, "geo_in_region") == (
        "1 of the 3 failing points is inside the region with latitude and longitude swapped. "
        "1 row had a missing value and passed with `na_pass=True`."
    )


@pytest.mark.parametrize("kind", BACKENDS)
def test_in_bbox_across_the_antimeridian(kind):
    tbl = {"lon": [179.5, -179.5, 0.0, 175.0], "lat": [-17.0, -17.0, -17.0, -30.0]}
    if kind in ("duckdb", "sqlite"):
        ibis = pytest.importorskip("ibis")
        con = ibis.duckdb.connect() if kind == "duckdb" else ibis.sqlite.connect()
        con.create_table("t", pd.DataFrame(tbl))
        data = con.table("t")
    else:
        data = {"polars": pl.DataFrame, "polars-lazy": pl.LazyFrame, "pandas": pd.DataFrame}.get(
            kind, pl.DataFrame
        )(tbl)
    validation = (
        pb.Validate(data).col_vals_geo_in_region(POINT, region=(177, -21, -178, -12)).interrogate()
    )
    assert _units(validation) == (2, 2)


def test_in_bbox_boundary():
    tbl = pl.DataFrame({"lon": [0.0, 0.5, 1.0], "lat": [0.5, 0.5, 0.5]})
    region = (0, 0, 1, 1)
    touching = pb.Validate(tbl).col_vals_geo_in_region(POINT, region=region).interrogate()
    strict = (
        pb.Validate(tbl).col_vals_geo_in_region(POINT, region=region, boundary=False).interrogate()
    )
    assert _units(touching) == (3, 0)
    assert _units(strict) == (1, 2)
    assert _note(touching, "geo_in_region") == "Every point is inside the region."


@pytest.mark.parametrize("kind", ["polars", "pandas", "duckdb", "sqlite"])
def test_in_polygon_boundary(kind):
    tbl = {"lon": [0.0, 0.5, 2.0], "lat": [0.5, 0.5, 0.5]}
    if kind in ("duckdb", "sqlite"):
        ibis = pytest.importorskip("ibis")
        con = ibis.duckdb.connect() if kind == "duckdb" else ibis.sqlite.connect()
        con.create_table("t", pd.DataFrame(tbl))
        data = con.table("t")
    else:
        data = {"polars": pl.DataFrame, "pandas": pd.DataFrame}[kind](tbl)
    region = "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"
    touching = pb.Validate(data).col_vals_geo_in_region(POINT, region=region).interrogate()
    strict = (
        pb.Validate(data).col_vals_geo_in_region(POINT, region=region, boundary=False).interrogate()
    )
    assert _units(touching) == (2, 1)
    assert _units(strict) == (1, 2)


def test_all_failing_points_swapped():
    tbl = pl.DataFrame({"lon": [43.65, 45.42], "lat": [-79.38, -75.70]})
    validation = pb.Validate(tbl).col_vals_geo_in_region(POINT, region="CA").interrogate()
    assert _units(validation) == (0, 2)
    assert _note(validation, "geo_in_region") == (
        "2 points are outside the region, but all of them are inside it with latitude and "
        "longitude swapped."
    )


def test_points_with_nan_are_outside():
    tbl = pl.DataFrame({"lon": [float("nan"), -79.38], "lat": [43.65, 43.65]})
    validation = pb.Validate(tbl).col_vals_geo_in_region(POINT, region="CA").interrogate()
    assert _units(validation) == (1, 1)


def test_in_region_of_each_kind(tmp_path):
    square = box(-80, 43, -78, 45)
    geojson = json.loads(shapely.to_geojson(square))
    path = tmp_path / "square.geojson"
    path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [{"type": "Feature", "properties": {}, "geometry": geojson}],
            }
        )
    )
    tbl = pl.DataFrame(STORES)
    for region in (square, square.wkt, geojson, json.dumps(geojson), str(path), path):
        validation = pb.Validate(tbl).col_vals_geo_in_region(POINT, region=region).interrogate()
        assert _units(validation) == (1, 6), region


def test_in_table_region():
    gpd = pytest.importorskip("geopandas")
    zones = gpd.GeoDataFrame(
        geometry=[
            box(-80, 43, -78, 45),
            box(-76, 45, -75, 46),
            Polygon([(0, 0), (1, 1), (1, 0), (0, 1), (0, 0)]),
            Point(5, 5),
            None,
        ],
        crs="EPSG:4326",
    )
    validation = pb.Validate(pl.DataFrame(STORES)).col_vals_geo_in_region(POINT, region=zones)
    validation = validation.interrogate()
    assert _units(validation) == (2, 5)
    assert _note(validation, "geo_in_region").endswith(
        "The table in `region=` had 1 geometry that isn't a polygon and 1 invalid polygon, which "
        "were left out of the region."
    )
    assert "table [2 polygons]" in validation.get_tabular_report().as_raw_html()


def test_large_and_small_regions_in_duckdb():
    # A large region is joined to its grid cells, and a small one is checked whole; both must give
    # what shapely gives
    ibis = pytest.importorskip("ibis")
    import numpy as np

    rng = np.random.default_rng(1)
    lon = rng.uniform(-145, -50, 2_000)
    lat = rng.uniform(38, 85, 2_000)
    frame = pd.DataFrame({"lon": lon, "lat": lat})
    con = ibis.duckdb.connect()
    con.create_table("t", frame)
    for region in ("CA", "LU", box(-100, 50, -99.9, 50.1)):
        for boundary in (True, False):
            in_db = (
                pb.Validate(con.table("t"))
                .col_vals_geo_in_region(POINT, region=region, boundary=boundary)
                .interrogate()
            )
            in_memory = (
                pb.Validate(pl.from_pandas(frame))
                .col_vals_geo_in_region(POINT, region=region, boundary=boundary)
                .interrogate()
            )
            assert _units(in_db) == _units(in_memory), (region, boundary)
    canada = pb.Validate(pl.from_pandas(frame)).col_vals_geo_in_region(POINT, region="CA")
    assert 0 < canada.interrogate().validation_info[0].n_passed < 2_000


def test_in_region_in_pyspark():
    if os.environ.get("SKIP_PYSPARK_TESTS", "").lower() in ("true", "1", "yes"):
        pytest.skip("PySpark tests disabled via SKIP_PYSPARK_TESTS environment variable")
    pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession

    try:
        spark = (
            SparkSession.builder.appName("PointblankGeoStepTests")
            .master("local[1]")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "2")
            .getOrCreate()
        )
    except Exception:  # pragma: no cover
        pytest.skip("PySpark can't start")
    rows = list(zip(STORES["store"], STORES["lon"], STORES["lat"]))
    tbl = spark.createDataFrame(rows, "store string, lon double, lat double")
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_valid(POINT)
        .col_vals_geo_in_region(POINT, region="CA")
        .col_vals_geo_in_region(POINT, region=(-130, 40, -70, 60))
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2, 3)] == [(4, 3), (3, 4), (3, 4)]


# ---------------------------------------------------------------------------
# `col_vals_geo_in_region()` with geometries
# ---------------------------------------------------------------------------

# Inside, on the edge, outside, a point with x and y swapped, missing, empty, and undecodable
SITES_WKT = [
    "POLYGON ((0.2 0.2, 0.4 0.2, 0.4 0.4, 0.2 0.2))",
    "LINESTRING (0 0, 0.5 0)",
    "POINT (5 5)",
    "POINT (3 0.5)",
    None,
    "POINT EMPTY",
    "POINT (1",
]
SITES_REGION = "POLYGON ((0 0, 1 0, 1 4, 0 4, 0 0))"


def _sites(kind):
    if kind == "wkt":
        return pl.DataFrame({"geom": SITES_WKT})
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    try:
        con.raw_sql("INSTALL spatial; LOAD spatial;")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"DuckDB's spatial extension isn't available ({e})")
    # (the database has no undecodable geometries)
    rows = ", ".join(
        f"({'NULL' if wkt is None else f'ST_GeomFromText({wkt!r})'})" for wkt in SITES_WKT[:-1]
    )
    con.raw_sql(f"CREATE TABLE sites AS SELECT * FROM (VALUES {rows}) AS t(geom)")
    return con.table("sites")


@pytest.mark.parametrize("kind", ["wkt", "duckdb"])
def test_geometries_in_region(kind):
    format = "wkt" if kind == "wkt" else None
    tbl = _sites(kind)
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_in_region("geom", region=SITES_REGION, format=format)
        .col_vals_geo_in_region("geom", region=SITES_REGION, format=format, boundary=False)
        .col_vals_geo_in_region("geom", region=SITES_REGION, format=format, na_pass=True)
        .interrogate()
    )
    n_null_like = 3 if kind == "wkt" else 2
    assert _units(validation, 1) == (2, 2 + n_null_like)
    assert _units(validation, 2) == (1, 3 + n_null_like)
    assert _units(validation, 3) == (2 + n_null_like, 2)
    note = _note(validation, "geo_in_region", 1)
    assert note.startswith(
        "1 of the 2 failing geometries is a point inside the region with x and y swapped."
    )
    if kind == "wkt":
        assert "1 row had an empty geometry and 1 row had one that can't be decoded; like " in note
    else:
        assert "1 row had an empty geometry; like missing values, they failed." in note
    assert note.endswith("1 row had a missing value and failed.")


def test_geometries_in_country():
    gpd = pytest.importorskip("geopandas")
    sites = gpd.GeoDataFrame(
        geometry=[Point(-79.38, 43.65), box(-81, 44, -80, 45), box(-80, 43, 10, 44)],
        crs="EPSG:4326",
    )
    validation = pb.Validate(sites).col_vals_geo_in_region("geometry", region="CA").interrogate()
    assert _units(validation) == (2, 1)
    assert _note(validation, "geo_in_region") == "1 geometry is outside the region."


def test_geometries_in_large_region_in_duckdb():
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    try:
        con.raw_sql("INSTALL spatial; LOAD spatial;")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"DuckDB's spatial extension isn't available ({e})")
    wkt = [
        "POINT (-79.38 43.65)",
        "POINT (43.65 -79.38)",
        "POLYGON ((-80 43, -79 43, -79 44, -80 44, -80 43))",
        "LINESTRING (-123 49, -75 45)",
        "LINESTRING (-123 49, 2 48)",
        "POINT (2.35 48.86)",
    ]
    rows = ", ".join(f"(ST_GeomFromText({w!r}))" for w in wkt)
    con.raw_sql(f"CREATE TABLE sites AS SELECT * FROM (VALUES {rows}) AS t(geom)")
    in_db = pb.Validate(con.table("sites")).col_vals_geo_in_region("geom", region="CA")
    in_db = in_db.interrogate()
    in_memory = pb.Validate(pl.DataFrame({"geom": wkt})).col_vals_geo_in_region(
        "geom", region="CA", format="wkt"
    )
    in_memory = in_memory.interrogate()
    assert _units(in_db) == _units(in_memory)
    assert _note(in_db, "geo_in_region") == _note(in_memory, "geo_in_region")


# ---------------------------------------------------------------------------
# Regions
# ---------------------------------------------------------------------------


def test_region_labels():
    assert parse_region("ca").label == "CA"
    assert parse_region((-80, 43, -78.5, 44.5)).label == "bbox [-80, 43, -78.5, 44.5]"
    assert parse_region(box(0, 0, 1, 1)).label == "polygon [5 points]"
    assert parse_region(parse_region("CA")).label == "CA"
    assert parse_region((170, 0, -170, 10)).crosses_antimeridian


def test_region_pickles_without_its_grid():
    region = parse_region("LU")
    region.grid()
    copy = pickle.loads(pickle.dumps(region))
    assert copy._grid is None
    assert copy.label == "LU"


def test_country_codes_are_bundled():
    codes = _geo_region.country_codes()
    assert len(codes) > 200
    assert {"CA", "US", "FR", "FJ", "RU", "NO"} <= set(codes)
    assert _geo_region.country_boundary("FJ").is_valid


@pytest.mark.parametrize(
    "region",
    [
        "XX",
        "not a region",
        (1, 2, 3),
        (0, 10, 1, 0),
        (0, 0, float("inf"), 1),
        ("a", 0, 1, 1),
        "POLYGON ((0 0, 1",
        "LINESTRING (0 0, 1 1)",
        "POLYGON EMPTY",
        "POLYGON ((0 0, 1 1, 1 0, 0 1, 0 0))",
        "missing.geojson",
        '{"type": "Nope"}',
    ],
)
def test_region_errors(region):
    with pytest.raises(ValueError):
        pb.Validate(pl.DataFrame(STORES)).col_vals_geo_in_region(POINT, region=region)


def test_region_type_error():
    with pytest.raises(TypeError):
        pb.Validate(pl.DataFrame(STORES)).col_vals_geo_in_region(POINT, region=42)


def test_format_errors():
    tbl = pl.DataFrame(STORES)
    with pytest.raises(ValueError, match="format="):
        pb.Validate(tbl).col_vals_geo_valid("store", format="geojson")
    with pytest.raises(ValueError, match="pb.geo.point"):
        pb.Validate(tbl).col_vals_geo_valid(POINT, format="wkt")
    with pytest.raises(ValueError):
        pb.Validate(tbl).col_vals_geo_valid([POINT, 3])


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def test_reports():
    validation = (
        pb.Validate(pl.DataFrame(STORES))
        .col_vals_geo_valid(POINT, allow_null_island=True)
        .col_vals_geo_in_region(POINT, region="CA", boundary=False)
        .col_vals_geo_in_region(POINT, region=(-130, 40, -70, 60), brief=True)
        .interrogate()
    )
    html = validation.get_tabular_report().as_raw_html()
    assert "point(lon, lat)" in html
    assert "ALLOW (0, 0)" in html
    assert "INTERIOR" in html
    assert "bbox [-130, 40, -70, 60]" in html
    assert validation.validation_info[2].autobrief == (
        "Expect that each point (`lon`, `lat`) is inside bbox [-130, 40, -70, 60]."
    )
    for i in (1, 2, 3):
        step_report = validation.get_step_report(i=i).as_raw_html()
        assert "lon" in step_report and "lat" in step_report
    assert "strictly inside CA" in validation.get_step_report(i=2).as_raw_html()


def test_several_point_columns():
    tbl = pl.DataFrame({"lon": [1.0], "lat": [2.0], "lon2": [1.0], "lat2": [95.0]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_valid([POINT, pb.geo.point(lon="lon2", lat="lat2")])
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2)] == [(1, 0), (0, 1)]


def test_steps_collection():
    steps = pb.Steps().col_vals_geo_valid(POINT).col_vals_geo_in_region(POINT, region="CA")
    validation = pb.Validate(pl.DataFrame(STORES)).add_steps(steps).interrogate()
    assert [_units(validation, i) for i in (1, 2)] == [(4, 3), (3, 4)]


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def test_regions_round_trip(tmp_path):
    square = box(-80, 43, -78, 45)
    path = tmp_path / "square.geojson"
    path.write_text(shapely.to_geojson(square))
    geojson = json.loads(shapely.to_geojson(square))
    tbl = pl.DataFrame(STORES)
    validation = pb.Validate(tbl, tbl_name="stores")
    for region in ("CA", (170, 0, -170, 20), square.wkt, geojson, path, square):
        validation = validation.col_vals_geo_in_region(POINT, region=region)
    validation = validation.col_vals_geo_valid(
        "store", allow_empty=True, allow_null_island=True, format="wkt"
    )

    code = validation.to_code()
    assert (
        '.col_vals_geo_in_region(columns=pb.geo.point(lon="lon", lat="lat"), region="CA")' in code
    )
    assert "region=(170, 0, -170, 20)" in code
    assert f"region={json.dumps(str(path))}" in code
    # (a shapely geometry is written as WKT)
    assert code.count(f'region="{square.wkt}"') == 2
    assert 'allow_empty=True, allow_null_island=True, format="wkt"' in code
    namespace = {}
    exec(code.replace("your_data", "data"), {"pb": pb, "data": tbl}, namespace)
    from_code = namespace["validation"].interrogate()

    yaml_str = validation.to_yaml()
    assert 'columns: pb.geo.point(lon="lon", lat="lat")' in yaml_str
    # (no `allow_python=True` is needed)
    from_yaml = pb.yaml_interrogate(yaml_str, set_tbl=tbl)

    expected = [_units(validation.interrogate(), i) for i in range(1, 8)]
    assert [_units(from_code, i) for i in range(1, 8)] == expected
    assert [_units(from_yaml, i) for i in range(1, 8)] == expected


def test_table_region_is_a_placeholder():
    gpd = pytest.importorskip("geopandas")
    zones = gpd.GeoDataFrame(geometry=[box(-80, 43, -78, 45)], crs="EPSG:4326")
    validation = pb.Validate(pl.DataFrame(STORES)).col_vals_geo_in_region(POINT, region=zones)
    with pytest.warns(UserWarning, match="table of polygons"):
        code = validation.to_code()
    assert "region=your_region_table" in code


def test_yaml_with_points():
    yaml_str = """
    tbl: small_table
    steps:
    - col_vals_geo_valid:
        columns: pb.geo.point(lon="a", lat="c")
        na_pass: true
    - col_vals_geo_in_region:
        columns: pb.geo.point(lon="a", lat="c")
        region: [0, 0, 5, 10]
        boundary: false
    """
    validation = pb.yaml_interrogate(yaml_str)
    assert [_units(validation, i) for i in (1, 2)] == [(13, 0), (8, 5)]
    assert 'columns=pb.geo.point(lon="a", lat="c"), region=[0, 0, 5, 10]' in pb.yaml_to_python(
        yaml_str
    )


def test_results_file_round_trip(tmp_path):
    gpd = pytest.importorskip("geopandas")
    square = box(-80, 43, -78, 45)
    zones = gpd.GeoDataFrame(geometry=[square, Point(0, 0)], crs="EPSG:4326")
    validation = pb.Validate(pl.DataFrame(STORES), tbl_name="stores")
    for region in ("CA", (170, 0, -170, 20), square.wkt, json.loads(shapely.to_geojson(square))):
        validation = validation.col_vals_geo_in_region(POINT, region=region)
    validation = (
        validation.col_vals_geo_in_region(POINT, region=square, boundary=False)
        .col_vals_geo_in_region(POINT, region=zones)
        .col_vals_geo_valid(POINT, allow_null_island=True)
        .interrogate()
    )
    pb.write_results(validation, "geo.json", path=tmp_path)
    restored = pb.read_results(tmp_path / "geo.json")

    assert restored.get_json_report() == validation.get_json_report()
    regions = [step.values["region"] for step in restored.validation_info[:6]]
    assert [region.label for region in regions] == [
        "CA",
        "bbox [170, 0, -170, 20]",
        "polygon [5 points]",
        "polygon [5 points]",
        "polygon [5 points]",
        "table [1 polygon]",
    ]
    # (a shapely geometry comes back as a geometry, and a table region keeps its counts)
    assert regions[4].source.equals(square)
    assert regions[5].excluded == {"not_polygonal": 1}
    assert restored.validation_info[0].column == POINT
    assert restored.get_dataframe_report()["columns"].to_list() == ["point(lon, lat)"] * 7


def test_dataframe_report_of_helper_columns():
    tbl = pl.DataFrame({"x": [[1], [1, 2]], "lon": [1.0, 2.0], "lat": [3.0, 4.0]})
    validation = (
        pb.Validate(tbl).col_vals_gt(pb.list_len("x"), 0).col_vals_geo_valid(POINT).interrogate()
    )
    assert validation.get_dataframe_report()["columns"].to_list() == [
        "list_len(x)",
        "point(lon, lat)",
    ]


def test_results_file_without_shapely(tmp_path, monkeypatch):
    validation = (
        pb.Validate(pl.DataFrame(STORES))
        .col_vals_geo_in_region(POINT, region=box(-80, 43, -78, 45))
        .interrogate()
    )
    pb.write_results(validation, "geo.json", path=tmp_path)
    monkeypatch.setattr("pointblank._geo._shapely_or_none", lambda: None)
    region = pb.read_results(tmp_path / "geo.json").validation_info[0].values["region"]
    assert region._unread == ("wkt", "POLYGON ((-78 43, -78 45, -80 45, -80 43, -78 43))")
    assert region.source == region._unread[1]
