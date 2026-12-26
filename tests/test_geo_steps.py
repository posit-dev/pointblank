from __future__ import annotations

import datetime
import functools
import gc
import json
import os
import pickle
import uuid

import pytest

import pointblank as pb
from pointblank import _geo_region, _geo_steps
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


def _table(kind, data):
    # A table of the data (a dictionary of columns) of one of the `BACKENDS`
    if kind == "polars":
        return pl.DataFrame(data)
    if kind == "polars-lazy":
        return pl.LazyFrame(data)
    if kind == "pandas":
        return pd.DataFrame(data)
    if kind == "pyarrow":
        pa = pytest.importorskip("pyarrow")
        return pa.table(data)
    ibis = pytest.importorskip("ibis")
    if kind == "postgis":
        # (a table name of its own, since the database is shared by the tests)
        return _postgis().create_table(f"t_{uuid.uuid4().hex[:12]}", pd.DataFrame(data))
    con = ibis.duckdb.connect() if kind == "duckdb" else ibis.sqlite.connect()
    return con.create_table("t", pd.DataFrame(data))


def _stores(kind):
    return _table(kind, STORES)


BACKENDS = ["polars", "polars-lazy", "pandas", "pyarrow", "duckdb", "sqlite", "postgis"]


def _postgis():
    # A connection to the PostGIS database at `POINTBLANK_POSTGIS_URL` (set in CI, which runs a
    # PostGIS service); the tests that need one are skipped without it
    url = os.environ.get("POINTBLANK_POSTGIS_URL")
    if not url:
        pytest.skip("POINTBLANK_POSTGIS_URL isn't set")
    pytest.importorskip("ibis")
    return _postgis_connection(url)


@functools.cache
def _postgis_connection(url):
    import ibis

    con = ibis.connect(url)
    con.raw_sql("CREATE EXTENSION IF NOT EXISTS postgis").close()
    return con


def _geometry_table(kind, name, wkts, ids=True, srid=None, keys=None):
    # A table of geometries (after an `id` column, with `ids=True`, and a `key` column of text, with
    # `keys=`) in DuckDB or PostGIS, with a `geometry` column (with the SRID `srid`), or a
    # `geography` column for `postgis-geography`
    cast = "::geography" if kind == "postgis-geography" else ""

    def geometry(wkt):
        if wkt is None:
            return "NULL"
        return f"ST_GeomFromText({wkt!r}{'' if srid is None else f', {srid}'}){cast}"

    def row(i, wkt):
        values = [str(i)] if ids else []
        if keys is not None:
            values.append("NULL" if keys[i] is None else repr(keys[i]))
        return f"({', '.join([*values, geometry(wkt)])})"

    rows = ", ".join(row(i, wkt) for i, wkt in enumerate(wkts))
    columns = ", ".join([*(["id"] if ids else []), *(["key"] if keys is not None else []), "geom"])
    if kind == "duckdb":
        ibis = pytest.importorskip("ibis")
        con = ibis.duckdb.connect()
        try:
            con.raw_sql("INSTALL spatial; LOAD spatial;")
        except Exception as e:  # pragma: no cover
            pytest.skip(f"DuckDB's spatial extension isn't available ({e})")
        con.raw_sql(f"CREATE TABLE {name} AS SELECT * FROM (VALUES {rows}) AS t({columns})")
        return con.table(name)

    # (a table name of its own, since the database is shared by the tests)
    con = _postgis()
    name = f"{name}_{uuid.uuid4().hex[:12]}"
    type_ = "geography" if kind == "postgis-geography" else "geometry"
    key = "key text, " if keys is not None else ""
    con.raw_sql(f"CREATE TABLE {name} ({'id integer, ' if ids else ''}{key}geom {type_})").close()
    con.raw_sql(f"INSERT INTO {name} ({columns}) VALUES {rows}").close()
    return con.table(name)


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
    return _geometry_table(kind, "parcels", PARCELS_WKT)


@pytest.mark.parametrize("kind", ["wkt", "wkb", "geopandas", "duckdb", "postgis"])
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
    assert reasons[0] == "invalid: self-intersection at (0.5, 0.5)"
    assert reasons[1:] == ["missing", "empty", "null_island"]
    html = validation.get_step_report(i=1).as_raw_html()
    assert "pb_reason_" in html
    assert "null_island" in html


# ---------------------------------------------------------------------------
# `col_vals_geo_valid()`: the antimeridian, orientation, and the CRS's area of use
# ---------------------------------------------------------------------------

# A route from Tokyo to San Francisco and a polygon around Fiji with their longitudes wrapped, a
# route from London to New York, a box of the whole world, a box from -179° to 179° (whose top
# and bottom edges can't be told from jumps), a multi-part line, a collection with a jump in both
# its polygon and its line (the line's is given), and a point
ANTIMERIDIAN_WKT = [
    "LINESTRING (139.7 35.7, -122.4 37.8)",
    "POLYGON ((177 -17, 179.9 -17, -179.5 -16.5, -179.5 -18, 177 -18, 177 -17))",
    "LINESTRING (-0.45 51.47, -73.78 40.64)",
    "POLYGON ((-180 -90, 180 -90, 180 90, -180 90, -180 -90))",
    "POLYGON ((-179 -85, 179 -85, 179 85, -179 85, -179 -85))",
    "MULTILINESTRING ((0 0, 1 1), (170 0, -170 0))",
    "GEOMETRYCOLLECTION (POLYGON ((170 0, -170 0, -170 1, 170 0)), LINESTRING (170 5, -170 5))",
    "POINT (179 0)",
]
ANTIMERIDIAN_REASONS = {
    0: "antimeridian: jump at (139.7, 35.7)",
    1: "antimeridian: jump at (179.9, -17)",
    4: "antimeridian: jump at (-179, -85)",
    5: "antimeridian: jump at (170, 0)",
    6: "antimeridian: jump at (170, 5)",
}

# A square with a hole wound each way, a multipolygon with a clockwise part, a clockwise square,
# a line, and a collection with a clockwise triangle
ORIENTATION_WKT = [
    "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0), (0.2 0.2, 0.2 0.4, 0.4 0.4, 0.4 0.2, 0.2 0.2))",
    "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0), (0.2 0.2, 0.4 0.2, 0.4 0.4, 0.2 0.4, 0.2 0.2))",
    "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)), ((5 5, 5 6, 6 6, 5 5)))",
    "POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))",
    "LINESTRING (0 0, 1 1)",
    "GEOMETRYCOLLECTION (POINT (1 1), POLYGON ((0 0, 0 1, 1 1, 0 0)))",
]
ORIENTATION_REASONS = {
    "ccw": {
        1: "orientation: hole counterclockwise",
        2: "orientation: exterior ring clockwise",
        3: "orientation: exterior ring clockwise",
        5: "orientation: exterior ring clockwise",
    },
    "cw": {k: "orientation: exterior ring counterclockwise" for k in (0, 1, 2)},
}

GEOMETRY_KINDS = ["wkt", "wkb", "geopandas", "pyarrow", "duckdb", "postgis"]


def _geometries(kind, wkts, crs=None, keys=None):
    # A table of geometries with an `id` column (and a `key` column of text, with `keys=`), in one
    # of the `GEOMETRY_KINDS` (in PostGIS, `crs=` is an SRID; DuckDB tables have no CRS)
    ids = list(range(len(wkts)))
    extra = {} if keys is None else {"key": keys}
    if kind == "wkt":
        return pl.DataFrame({"id": ids, **extra, "geom": wkts})
    geometries = [None if wkt is None else shapely.from_wkt(wkt) for wkt in wkts]
    wkb = [None if g is None else shapely.to_wkb(g) for g in geometries]
    if kind == "wkb":
        schema = {"id": pl.Int64, **{name: pl.String for name in extra}, "geom": pl.Binary}
        return pl.DataFrame({"id": ids, **extra, "geom": wkb}, schema=schema)
    if kind == "geopandas":
        gpd = pytest.importorskip("geopandas")
        return gpd.GeoDataFrame({"id": ids, **extra}, geometry=geometries, crs=crs).rename_geometry(
            "geom"
        )
    if kind == "pyarrow":
        pa = pytest.importorskip("pyarrow")
        metadata = {"ARROW:extension:name": "geoarrow.wkb"}
        if crs is not None:
            metadata["ARROW:extension:metadata"] = json.dumps({"crs": crs})
        geom = pa.field("geom", pa.binary(), metadata=metadata)
        fields = [pa.field("id", pa.int64()), *(pa.field(name, pa.string()) for name in extra)]
        arrays = [pa.array(ids), *(pa.array(v, type=pa.string()) for v in extra.values())]
        return pa.Table.from_arrays(
            [*arrays, pa.array(wkb, type=pa.binary())], schema=pa.schema([*fields, geom])
        )
    return _geometry_table(kind, "geoms", wkts, srid=crs, keys=keys)


def _failing_reasons(validation, i=1):
    # The reasons of the failing rows, by their `id`
    nw = pytest.importorskip("narwhals")
    extract = nw.from_native(validation.get_data_extracts(i=i, frame=True), eager_only=True)
    return dict(zip(extract["id"].to_list(), extract["pb_reason_"].to_list()))


@pytest.mark.parametrize("kind", GEOMETRY_KINDS)
def test_geo_valid_antimeridian(kind):
    tbl = _geometries(kind, ANTIMERIDIAN_WKT)
    format = "wkt" if kind == "wkt" else None
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_valid("geom", format=format)
        .col_vals_geo_valid("geom", allow_antimeridian_jump=True, format=format)
        .interrogate()
    )
    assert _units(validation) == (3, 5)
    assert _failing_reasons(validation) == ANTIMERIDIAN_REASONS
    assert _units(validation, 2) == (8, 0)
    assert "5 rows aren't valid: 5 with a jump across the antimeridian (`antimeridian`)." in (
        _note(validation, "geo_valid")
    )
    assert "use `allow_antimeridian_jump=True` if the jumps are meant." in (
        _note(validation, "geo_valid")
    )


@pytest.mark.parametrize("kind", ["geopandas", "postgis"])
def test_geo_valid_antimeridian_in_a_crs(kind):
    pytest.importorskip("pyproj")
    geographic = _geometries(kind, ANTIMERIDIAN_WKT, crs=4326)
    projected = _geometries(kind, ANTIMERIDIAN_WKT, crs=3857)
    assert _units(pb.Validate(geographic).col_vals_geo_valid("geom").interrogate()) == (3, 5)
    # (in a projected CRS, a difference of more than 180 in x is no jump)
    assert _units(pb.Validate(projected).col_vals_geo_valid("geom").interrogate()) == (8, 0)


@pytest.mark.parametrize("kind", ["wkt", "duckdb", "postgis"])
def test_geo_valid_antimeridian_with_no_crs_out_of_range(kind):
    # (with no CRS, coordinates outside [-180, 180] x [-90, 90] aren't longitudes and latitudes)
    wkts = ["LINESTRING (500000 4000000, 100 4000000)", "LINESTRING (170 0, -170 0)"]
    format = "wkt" if kind == "wkt" else None
    validation = (
        pb.Validate(_geometries(kind, wkts)).col_vals_geo_valid("geom", format=format).interrogate()
    )
    assert _failing_reasons(validation) == {1: "antimeridian: jump at (170, 0)"}


@pytest.mark.parametrize("orientation", ["ccw", "cw"])
@pytest.mark.parametrize("kind", GEOMETRY_KINDS)
def test_geo_valid_orientation(kind, orientation):
    tbl = _geometries(kind, ORIENTATION_WKT)
    format = "wkt" if kind == "wkt" else None
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_valid("geom", orientation=orientation, format=format)
        .col_vals_geo_valid("geom", format=format)
        .interrogate()
    )
    expected = ORIENTATION_REASONS[orientation]
    assert _units(validation) == (len(ORIENTATION_WKT) - len(expected), len(expected))
    assert _failing_reasons(validation) == expected
    assert "`shapely.orient_polygons()` winds polygons counterclockwise" in (
        _note(validation, "geo_valid")
    )
    # (without `orientation=`, it isn't checked)
    assert _units(validation, 2) == (len(ORIENTATION_WKT), 0)


def test_geo_valid_orientation_comes_after_the_other_reasons():
    wkts = [
        "POLYGON ((0 0, 1 1, 0 1, 1 0, 0 0))",
        "POLYGON EMPTY",
        "POLYGON ((0 0, 0 1, 1 1, 0 0))",
    ]
    validation = (
        pb.Validate(_geometries("wkt", wkts))
        .col_vals_geo_valid("geom", orientation="ccw", format="wkt")
        .interrogate()
    )
    reasons = _failing_reasons(validation)
    assert reasons[0].startswith("invalid") and reasons[1] == "empty"
    assert reasons[2] == "orientation: exterior ring clockwise"


def _sf_points():
    # San Francisco in California zone III in US feet (EPSG:2227) and in metres (EPSG:26943),
    # and in longitude and latitude
    from pyproj import Transformer

    lonlat = (-122.4194, 37.7749)
    feet = Transformer.from_crs(4326, 2227, always_xy=True).transform(*lonlat)
    metres = Transformer.from_crs(4326, 26943, always_xy=True).transform(*lonlat)
    return [f"POINT ({x} {y})" for x, y in (feet, metres, lonlat)]


@pytest.mark.parametrize("kind", ["geopandas", "postgis"])
def test_geo_valid_crs_area(kind):
    pytest.importorskip("pyproj")
    wkts = _sf_points()
    validation = (
        pb.Validate(_geometries(kind, wkts, crs=2227))
        .col_vals_geo_valid("geom", crs_area=True)
        .col_vals_geo_valid("geom")
        .interrogate()
    )
    # (the point in metres is outside the area of use in feet, and the one in degrees is near
    # (0, 0))
    assert _failing_reasons(validation) == {
        1: "crs_area: outside the area of use of EPSG:2227",
        2: "degrees",
    }
    assert _note(validation, "geo_valid") == (
        "2 rows aren't valid: 1 apparently in degrees (`degrees`) and 1 outside the CRS's area of "
        "use (`crs_area`). The reason for each row is in the `pb_reason_` column."
    )
    assert _units(validation, 2) == (3, 0)
    # (and in metres, the point in feet is outside)
    in_metres = _geometries(kind, wkts, crs=26943)
    validation = pb.Validate(in_metres).col_vals_geo_valid("geom", crs_area=True).interrogate()
    assert _failing_reasons(validation) == {
        0: "crs_area: outside the area of use of EPSG:26943",
        2: "degrees",
    }


def test_geo_valid_crs_area_in_a_geographic_crs():
    pytest.importorskip("pyproj")
    tbl = _geometries("geopandas", ["POINT (-122.4 37.8)"], crs=4326)
    validation = pb.Validate(tbl).col_vals_geo_valid("geom", crs_area=True).interrogate()
    assert _units(validation) == (1, 0)
    assert _note(validation, "geo_valid") == "Every geometry is valid."


@pytest.mark.parametrize("kind", ["wkt", "duckdb"])
def test_geo_valid_crs_area_with_no_crs(kind):
    format = "wkt" if kind == "wkt" else None
    tbl = _geometries(kind, ["POINT (1 2)", "POINT (500000 4000000)"])
    validation = (
        pb.Validate(tbl).col_vals_geo_valid("geom", crs_area=True, format=format).interrogate()
    )
    assert _units(validation) == (2, 0)
    assert _note(validation, "geo_valid") == (
        "Every geometry is valid. The CRS's area of use wasn't checked, since the column has no "
        "CRS."
    )


def test_geo_valid_crs_area_unknown():
    pyproj = pytest.importorskip("pyproj")
    crs = pyproj.CRS("+proj=laea +lat_0=60 +lon_0=10 +datum=WGS84 +units=m")
    assert crs.area_of_use is None
    tbl = _geometries("geopandas", ["POINT (1 2)"], crs=crs)
    validation = pb.Validate(tbl).col_vals_geo_valid("geom", crs_area=True).interrogate()
    assert _units(validation) == (1, 0)
    assert _note(validation, "geo_valid").endswith("isn't known, so it wasn't checked.")


def test_geo_valid_crs_area_needs_pyproj(monkeypatch):
    _no_pyproj(monkeypatch)
    tbl = _geometries("pyarrow", ["POINT (1 2)"], crs="EPSG:2227")
    validation = pb.Validate(tbl).col_vals_geo_valid("geom", crs_area=True).interrogate()
    assert validation.validation_info[0].eval_error
    assert "col_vals_geo_valid(crs_area=True) needs pyproj" in _note(validation, "eval_error")


def _geoparquet(tmp_path, wkts, orientation="counterclockwise"):
    # A GeoParquet file whose metadata declares the orientation of its polygons
    gpd = pytest.importorskip("geopandas")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "areas.parquet"
    gdf = gpd.GeoDataFrame(
        {"id": range(len(wkts))}, geometry=shapely.from_wkt(wkts), crs="EPSG:4326"
    )
    gdf.to_parquet(path)
    table = pq.read_table(path)
    metadata = dict(table.schema.metadata)
    geo = json.loads(metadata[b"geo"])
    geo["columns"]["geometry"]["orientation"] = orientation
    metadata[b"geo"] = json.dumps(geo).encode()
    pq.write_table(table.replace_schema_metadata(metadata), path)
    return path


@pytest.mark.parametrize("reader", ["path", "pyarrow"])
def test_geo_valid_declared_geoparquet_orientation(tmp_path, reader):
    pq = pytest.importorskip("pyarrow.parquet")
    path = _geoparquet(tmp_path, ORIENTATION_WKT[:4])
    tbl = str(path) if reader == "path" else pq.read_table(path)
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_valid("geometry")
        .col_vals_geo_valid("geometry", orientation="ccw")
        .interrogate()
    )
    # (the polygons that break the declared orientation pass, but the note counts them)
    assert _units(validation) == (4, 0)
    assert _note(validation, "geo_valid") == (
        "Every geometry is valid. 3 geometries have polygons that aren't wound counterclockwise, "
        'as the GeoParquet file declares; they passed, but fail with `orientation="ccw"`.'
    )
    assert _units(validation, 2) == (1, 3)
    assert "GeoParquet" not in _note(validation, "geo_valid", 2)


def test_geo_valid_declared_geoparquet_orientation_kept_by_its_polygons(tmp_path):
    path = _geoparquet(tmp_path, ORIENTATION_WKT[:1])
    validation = pb.Validate(str(path)).col_vals_geo_valid("geometry").interrogate()
    assert _note(validation, "geo_valid") == "Every geometry is valid."


def test_geoparquet_orientations():
    from pointblank import _geo

    geo = {"columns": {"a": {"orientation": "counterclockwise"}, "b": {}, "c": None}}
    assert _geo._geoparquet_orientations({"geo": json.dumps(geo)}) == {"a": "ccw"}
    assert _geo._geoparquet_orientations({"geo": "not JSON"}) == {}
    assert _geo._geoparquet_orientations(None) == {}


def test_geo_valid_reasons_notes_in_other_languages():
    tbl = _geometries("wkt", [ANTIMERIDIAN_WKT[0], ORIENTATION_WKT[3]])
    validation = (
        pb.Validate(tbl, lang="fr")
        .col_vals_geo_valid("geom", orientation="ccw", crs_area=True, format="wkt")
        .interrogate()
    )
    assert _note(validation, "geo_valid") == (
        "Lignes non valides : 2 (avec un saut par-dessus l'antiméridien (`antimeridian`): 1; "
        "orienté dans le mauvais sens (`orientation`): 1). La raison pour chaque ligne figure "
        "dans la colonne `pb_reason_`. Découpez une géométrie qui saute par-dessus l'antiméridien "
        "à 180° (p. ex. avec `fix_polygon()` ou `fix_line_string()` du paquet `antimeridian`), ou "
        "utilisez `allow_antimeridian_jump=True` si les sauts sont voulus. "
        "`shapely.orient_polygons()` oriente les polygones dans le sens antihoraire (ou horaire, "
        "avec `exterior_cw=True`). La zone d'utilisation du SRC n'a pas été vérifiée, car la "
        "colonne n'a pas de SRC."
    )


def test_geo_valid_reasons_badges_and_brief():
    tbl = _geometries("wkt", ORIENTATION_WKT)
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_valid(
            "geom", allow_antimeridian_jump=True, orientation="cw", crs_area=True, format="wkt"
        )
        .interrogate()
    )
    html = validation.get_tabular_report().as_raw_html()
    for badge in ("ALLOW ANTIMERIDIAN", "CW", "CRS AREA"):
        assert badge in html
    assert "pb_reason_" in validation.get_step_report(i=1).as_raw_html()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"orientation": "up"},
        {"orientation": "CCW"},
        {"allow_antimeridian_jump": "yes"},
        {"crs_area": 1},
    ],
)
def test_geo_valid_reasons_errors(kwargs):
    with pytest.raises(ValueError):
        pb.Validate(pl.DataFrame({"geom": ["POINT (1 2)"]})).col_vals_geo_valid("geom", **kwargs)


def test_geo_valid_reasons_round_trip(tmp_path):
    tbl = _geometries("wkt", ANTIMERIDIAN_WKT + ORIENTATION_WKT)
    validation = (
        pb.Validate(tbl, tbl_name="geoms")
        .col_vals_geo_valid("geom", format="wkt")
        .col_vals_geo_valid("geom", allow_antimeridian_jump=True, format="wkt")
        .col_vals_geo_valid("geom", orientation="ccw", crs_area=True, format="wkt")
    )
    code = validation.to_code()
    # (the options at their defaults aren't written)
    assert '.col_vals_geo_valid(columns="geom", format="wkt")' in code
    assert "allow_antimeridian_jump=True, format=" in code
    assert 'crs_area=True, orientation="ccw", format="wkt"' in code
    namespace = {}
    exec(code.replace("your_data", "data"), {"pb": pb, "data": tbl}, namespace)
    from_code = namespace["validation"].interrogate()

    yaml_str = validation.to_yaml()
    assert "allow_antimeridian_jump: true" in yaml_str
    assert "orientation: ccw" in yaml_str
    assert "crs_area: true" in yaml_str
    from_yaml = pb.yaml_interrogate(yaml_str, set_tbl=tbl)

    validation = validation.interrogate()
    expected = [_units(validation, i) for i in (1, 2, 3)]
    assert expected == [(9, 5), (14, 0), (5, 9)]
    assert [_units(from_code, i) for i in (1, 2, 3)] == expected
    assert [_units(from_yaml, i) for i in (1, 2, 3)] == expected

    pb.write_results(validation, "geo.json", path=tmp_path)
    restored = pb.read_results(tmp_path / "geo.json")
    assert restored.get_json_report() == validation.get_json_report()
    assert restored.validation_info[2].values["orientation"] == "ccw"


def test_geo_valid_reasons_in_steps():
    tbl = _geometries("wkt", ORIENTATION_WKT)
    steps = pb.Steps().col_vals_geo_valid("geom", orientation="cw", format="wkt")
    validation = pb.Validate(tbl).add_steps(steps).interrogate()
    assert _units(validation) == (3, 3)


def test_flat_parts_keep_the_order_of_the_parts():
    geoms = shapely.from_wkt(
        [
            "GEOMETRYCOLLECTION (POINT (1 1), MULTILINESTRING ((0 0, 1 1), (2 2, 3 3)), "
            "POINT (4 4))",
            "POINT (5 5)",
        ]
    )
    parts, owner = _geo_steps._flat_parts(geoms)
    assert [part.wkt for part in parts] == [
        "POINT (1 1)",
        "LINESTRING (0 0, 1 1)",
        "LINESTRING (2 2, 3 3)",
        "POINT (4 4)",
        "POINT (5 5)",
    ]
    assert owner.tolist() == [0, 0, 0, 0, 1]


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
def test_in_countries(kind):
    validation = (
        pb.Validate(_stores(kind)).col_vals_geo_in_region(POINT, region=["CA", "FR"]).interrogate()
    )
    assert _units(validation) == (4, 3)
    assert _note(validation, "geo_in_region") == (
        "1 of the 2 failing points is inside the region with latitude and longitude swapped. "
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
    data = _table(kind, tbl)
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


@pytest.mark.parametrize("kind", ["polars", "pandas", "duckdb", "sqlite", "postgis"])
def test_in_polygon_boundary(kind):
    tbl = {"lon": [0.0, 0.5, 2.0], "lat": [0.5, 0.5, 0.5]}
    data = _table(kind, tbl)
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


# Toronto, Toronto with the sign of its longitude and of its latitude lost, Toronto swapped, and
# Paris
LOST_SIGNS = {
    "lon": [-79.38, 79.38, -79.38, 43.65, 2.35],
    "lat": [43.65, 43.65, -43.65, -79.38, 48.86],
}


@pytest.mark.parametrize("kind", BACKENDS)
@pytest.mark.parametrize("region", ["CA", (-130, 40, -70, 60)])
def test_points_with_a_lost_sign(kind, region):
    data = _table(kind, LOST_SIGNS)
    validation = pb.Validate(data).col_vals_geo_in_region(POINT, region=region).interrogate()
    assert _units(validation) == (1, 4)
    assert _note(validation, "geo_in_region") == (
        "Of the 4 failing points, 1 is inside the region with latitude and longitude swapped, and "
        "2 with the sign of a coordinate changed."
    )


def test_all_failing_points_with_a_lost_sign():
    tbl = pl.DataFrame({"lon": [79.38, 75.70], "lat": [43.65, 45.42]})
    validation = pb.Validate(tbl).col_vals_geo_in_region(POINT, region="CA").interrogate()
    assert _note(validation, "geo_in_region") == (
        "2 points are outside the region, but all of them are inside it with the sign of a "
        "coordinate changed."
    )
    tbl = pl.DataFrame({"lon": [79.38, 2.35], "lat": [43.65, 48.86]})
    validation = pb.Validate(tbl).col_vals_geo_in_region(POINT, region="CA").interrogate()
    assert _note(validation, "geo_in_region") == (
        "1 of the 2 failing points is inside the region with the sign of a coordinate changed."
    )


@pytest.mark.parametrize("kind", ["wkt", "duckdb", "postgis", "postgis-geography"])
def test_geometries_with_a_lost_sign(kind):
    # (a line is checked with its signs changed too, and is inside Canada once they are, except in
    # a DuckDB database without `ST_Scale()`, where only a point is)
    wkt = [f"POINT ({lon} {lat})" for lon, lat in zip(LOST_SIGNS["lon"], LOST_SIGNS["lat"])] + [
        "LINESTRING (79 43, 80 44)"
    ]
    if kind == "wkt":
        tbl = pl.DataFrame({"geom": wkt})
    else:
        tbl = _geometry_table(kind, "lost_signs", wkt, ids=False)
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_in_region("geom", region="CA", format="wkt" if kind == "wkt" else None)
        .interrogate()
    )
    assert _units(validation) == (1, 5)
    axes = "latitude and longitude" if kind == "postgis-geography" else "x and y"
    n_signs = 2 if kind == "duckdb" and not _geo_steps._duckdb_has_scale(tbl) else 3
    assert _note(validation, "geo_in_region") == (
        f"Of the 5 failing geometries, 1 is inside the region with {axes} swapped, and {n_signs} "
        "with the sign of a coordinate changed."
    )


@pytest.mark.parametrize("kind", ["polars", "polars-lazy", "pandas", "pyarrow", "duckdb", "sqlite"])
@pytest.mark.parametrize("region", ["CA", (-80, 43, -78, 45)])
def test_points_with_nan_are_missing(kind, region):
    # A NaN coordinate is a missing value, as in the other checks, so `na_pass=` decides
    tbl = _table(kind, {"lon": [float("nan"), -79.38, None], "lat": [43.65, 43.65, 43.65]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_valid(POINT, na_pass=True)
        .col_vals_geo_in_region(POINT, region=region)
        .col_vals_geo_in_region(POINT, region=region, na_pass=True)
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2, 3)] == [(3, 0), (1, 2), (3, 0)]
    assert _note(validation, "geo_in_region", 2) == (
        "No point is outside the region. 2 rows had a missing value and failed."
    )


def test_points_far_away_or_nan_in_duckdb():
    # Coordinates that are NaN, huge, or infinite can't be the keys of grid cells, and are checked
    # against the whole region
    ibis = pytest.importorskip("ibis")
    data = {"lon": [-79.38, float("nan"), float("inf"), 1e300, -1e300], "lat": [43.65] * 5}
    con = ibis.duckdb.connect()
    in_db = pb.Validate(con.create_table("t", pd.DataFrame(data)))
    in_db = in_db.col_vals_geo_in_region(POINT, region="CA").interrogate()
    in_memory = pb.Validate(pl.DataFrame(data)).col_vals_geo_in_region(POINT, region="CA")
    assert _units(in_db) == _units(in_memory.interrogate()) == (1, 4)

    wkts = ["POINT (-79.38 43.65)", "POINT (1e300 43)", "LINESTRING (-79 43, 1e300 43)"]
    in_db = pb.Validate(_geometry_table("duckdb", "far", wkts, ids=False))
    in_db = in_db.col_vals_geo_in_region("geom", region="CA").interrogate()
    in_memory = pb.Validate(pl.DataFrame({"geom": wkts}))
    in_memory = in_memory.col_vals_geo_in_region("geom", region="CA", format="wkt").interrogate()
    assert _units(in_db) == _units(in_memory) == (1, 2)


def test_region_in_another_crs():
    # A region whose CRS isn't the column's is an evaluation error, unless both are in longitude
    # and latitude
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("pyproj")
    zone = gpd.GeoDataFrame(geometry=[box(-80, 43, -78, 45)], crs="EPSG:4326")
    validation = (
        pb.Validate(pl.DataFrame(STORES))
        .col_vals_geo_in_region(POINT, region=zone.to_crs(3857))
        .col_vals_geo_in_region(POINT, region=zone.to_crs(4269))
        .col_vals_geo_in_region(POINT, region=gpd.GeoDataFrame(geometry=zone.geometry.values))
        .interrogate()
    )
    assert validation.validation_info[0].eval_error
    assert _note(validation, "eval_error") == (
        "The points of `pb.geo.point()` are in EPSG:4326, but `region=` is in EPSG:3857, so their "
        "coordinates can't be compared: transform one of them to the CRS of the other (e.g., with "
        "GeoPandas' `to_crs()`)."
    )
    assert [_units(validation, i) for i in (2, 3)] == [(1, 6), (1, 6)]

    sites = gpd.GeoDataFrame(geometry=[Point(-79.38, 43.65)], crs="EPSG:4326").to_crs(3857)
    validation = (
        pb.Validate(sites)
        .col_vals_geo_in_region("geometry", region="CA")
        .col_vals_geo_in_region("geometry", region=zone)
        .col_vals_geo_in_region("geometry", region=zone.to_crs(3857))
        .col_vals_geo_in_region("geometry", region=(-9e6, 5e6, -8e6, 6e6))
        .interrogate()
    )
    assert [validation.validation_info[i].eval_error for i in range(4)] == [
        True,
        True,
        None,
        None,
    ]
    assert _note(validation, "eval_error").startswith(
        "The column 'geometry' is in EPSG:3857, but `region=` is in EPSG:4326"
    )
    assert [_units(validation, i) for i in (3, 4)] == [(1, 0), (1, 0)]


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
    # (the database has no undecodable geometries)
    return _geometry_table(kind, "sites", SITES_WKT[:-1], ids=False)


@pytest.mark.parametrize("kind", ["wkt", "duckdb", "postgis", "postgis-geography"])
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
    # (a PostGIS geography is in EPSG:4326, so its axes are the latitude and longitude)
    axes = "latitude and longitude" if kind == "postgis-geography" else "x and y"
    assert note.startswith(
        f"1 of the 2 failing geometries is inside the region with {axes} swapped."
    )
    if kind == "wkt":
        assert "1 row had an empty geometry and 1 row had one that can't be decoded; like " in note
    else:
        assert "1 row had an empty geometry; like missing values, it failed." in note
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


def test_geometries_across_a_border():
    # A line from Calgary to Great Falls is in neither country alone, but is in the two of them
    wkt = ["LINESTRING (-114.07 51.05, -111.3 47.5)", "LINESTRING (-123.12 49.28, 2.35 48.86)"]
    tbl = pl.DataFrame({"geom": wkt})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_in_region("geom", region="CA", format="wkt")
        .col_vals_geo_in_region("geom", region="US", format="wkt")
        .col_vals_geo_in_region("geom", region=["CA", "US"], format="wkt")
        .interrogate()
    )
    assert [_units(validation, i) for i in range(1, 4)] == [(0, 2), (0, 2), (1, 1)]


def test_geometries_in_countries_in_duckdb():
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    try:
        con.raw_sql("INSTALL spatial; LOAD spatial;")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"DuckDB's spatial extension isn't available ({e})")
    wkt = [
        "POINT (-79.38 43.65)",
        "POINT (-74.0 40.71)",
        "LINESTRING (-114.07 51.05, -111.3 47.5)",
        "LINESTRING (-123 49, 2 48)",
        "POINT (2.35 48.86)",
        "POINT (-99.13 19.43)",
    ]
    rows = ", ".join(f"(ST_GeomFromText({w!r}))" for w in wkt)
    con.raw_sql(f"CREATE TABLE sites AS SELECT * FROM (VALUES {rows}) AS t(geom)")
    in_db = pb.Validate(con.table("sites")).col_vals_geo_in_region("geom", region=["CA", "US"])
    in_db = in_db.interrogate()
    in_memory = pb.Validate(pl.DataFrame({"geom": wkt})).col_vals_geo_in_region(
        "geom", region=["CA", "US"], format="wkt"
    )
    in_memory = in_memory.interrogate()
    assert _units(in_db) == _units(in_memory) == (3, 3)


# ---------------------------------------------------------------------------
# Regions
# ---------------------------------------------------------------------------


def test_region_labels():
    assert parse_region("ca").label == "CA"
    assert parse_region((-80, 43, -78.5, 44.5)).label == "bbox [-80, 43, -78.5, 44.5]"
    assert parse_region(box(0, 0, 1, 1)).label == "polygon [5 points]"
    assert parse_region(parse_region("CA")).label == "CA"
    # (a list of countries, whose codes are in upper case and without repeats)
    countries = parse_region(["ca", "US", "CA"])
    assert countries.label == "CA or US" and countries.codes == ("CA", "US")
    assert countries.code is None and countries.crs == "EPSG:4326"
    assert parse_region(("US",)).label == "US" and parse_region(["US"]).code == "US"
    assert parse_region((170, 0, -170, 10)).crosses_antimeridian
    # (a bounding box of NumPy numbers, or a NumPy array, as from GeoPandas' `total_bounds`)
    np = pytest.importorskip("numpy")
    assert parse_region(np.array([-80, 43, -78.5, 44.5])).label == "bbox [-80, 43, -78.5, 44.5]"
    assert parse_region(tuple(np.array([-80, 43, -78, 44]))).label == "bbox [-80, 43, -78, 44]"


def test_countries_region_is_the_union_of_their_boundaries():
    region = parse_region(["CA", "US"]).geometry()
    for code in ("CA", "US"):
        assert region.covers(_geo_region.country_boundary(code).representative_point())
    assert not region.covers(Point(2.35, 48.86))


def test_region_pickled_with_only_a_country_code():
    # (a region pickled before regions of several countries has `code` but not `codes`)
    region = parse_region("LU")
    state = region.__getstate__()
    del state["codes"]
    old = _geo_region.Region.__new__(_geo_region.Region)
    old.__setstate__(state)
    assert old.codes == ("LU",) and old.label == "LU"
    assert old.geometry().covers(Point(6.13, 49.61))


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


def test_city_boxes_are_in_their_countries():
    # The coordinates of generated addresses come from the city boxes of the country data, so
    # each box's centre is in its country, except for the West Bank settlements of the IL data
    # (in PS) and two islands too small for the bundled boundaries
    from pathlib import Path

    expected = {
        ("IL", "Kiryat Arba"),
        ("IL", "Alon Shvut"),
        ("MZ", "Ibo"),
        ("PA", "Isla Contadora"),
    }
    outside = set()
    data = Path(pb.__file__).parent / "countries" / "data"
    for path in sorted(data.glob("*/address.json")):
        code = path.parent.name
        boundary = _geo_region.country_boundary(code)
        for locations in json.loads(path.read_text(encoding="utf-8"))["locations"].values():
            for location in locations:
                if "lat_min" not in location:
                    continue
                centre = Point(
                    (location["lon_min"] + location["lon_max"]) / 2,
                    (location["lat_min"] + location["lat_max"]) / 2,
                )
                if not boundary.covers(centre):
                    outside.add((code, location["city"]))
    assert outside == expected


@pytest.mark.parametrize(
    "region",
    [
        "XX",
        ["CA", "XX"],
        ["CA", 3],
        ["CA", None],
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


def test_format_of_a_text_column():
    # A text column is WKT with `format="wkt"` (a categorical one too), and isn't WKB
    wkts = ["POINT (1 1)", "LINESTRING (0 0, 1 1)"]
    tables = [
        pl.DataFrame({"geom": wkts}, schema={"geom": pl.Categorical}),
        pl.DataFrame({"geom": wkts}, schema={"geom": pl.Enum(wkts)}),
        pl.LazyFrame({"geom": wkts}, schema={"geom": pl.Categorical}),
        pd.DataFrame({"geom": pd.Categorical(wkts)}),
    ]
    for tbl in tables:
        validation = pb.Validate(tbl).col_vals_geo_type("geom", types="Point", format="wkt")
        assert _units(validation.interrogate()) == (1, 1)
    validation = (
        pb.Validate(pl.DataFrame({"geom": wkts}))
        .col_vals_geo_valid("geom")
        .col_vals_geo_valid("geom", format="wkb")
        .interrogate()
    )
    assert _note(validation, "eval_error", 1) == (
        "The column 'geom' of the col_vals_geo_valid() step isn't a geometry column (it's "
        'String); if it holds WKT, use `format="wkt"`.'
    )
    assert _note(validation, "eval_error", 2) == (
        "The column 'geom' of the col_vals_geo_valid() step was given `format=\"wkb\"`, but it "
        "isn't binary (it's String); if it holds WKT, use `format=\"wkt\"`."
    )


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
    for region in ("CA", (170, 0, -170, 20), square.wkt, geojson, path, square, ["ca", "FR"]):
        validation = validation.col_vals_geo_in_region(POINT, region=region)
    validation = validation.col_vals_geo_valid(
        "store", allow_empty=True, allow_null_island=True, format="wkt"
    )
    n_steps = len(validation.validation_info)

    code = validation.to_code()
    assert (
        '.col_vals_geo_in_region(columns=pb.geo.point(lon="lon", lat="lat"), region="CA")' in code
    )
    assert "region=(170, 0, -170, 20)" in code
    assert f"region={json.dumps(str(path))}" in code
    # (a shapely geometry is written as WKT)
    assert code.count(f'region="{square.wkt}"') == 2
    assert 'allow_empty=True, allow_null_island=True, format="wkt"' in code
    assert 'region=["ca", "FR"]' in code
    namespace = {}
    exec(code.replace("your_data", "data"), {"pb": pb, "data": tbl}, namespace)
    from_code = namespace["validation"].interrogate()

    yaml_str = validation.to_yaml()
    assert 'columns: pb.geo.point(lon="lon", lat="lat")' in yaml_str
    # (no `allow_python=True` is needed)
    from_yaml = pb.yaml_interrogate(yaml_str, set_tbl=tbl)

    expected = [_units(validation.interrogate(), i) for i in range(1, n_steps + 1)]
    assert [_units(from_code, i) for i in range(1, n_steps + 1)] == expected
    assert [_units(from_yaml, i) for i in range(1, n_steps + 1)] == expected
    assert from_yaml.validation_info[6].values["region"].label == "CA or FR"

    # (and the countries are kept in a results file)
    pb.write_results(validation, "geo.json", path=tmp_path)
    restored = pb.read_results(tmp_path / "geo.json").validation_info[6].values["region"]
    assert restored.codes == ("CA", "FR") and restored.label == "CA or FR"
    assert restored.geometry().covers(Point(2.35, 48.86))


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
    assert (
        '        columns=pb.geo.point(lon="a", lat="c"),\n        region=[0, 0, 5, 10],\n'
    ) in pb.yaml_to_python(yaml_str)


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


# ---------------------------------------------------------------------------
# `col_vals_geo_type()`
# ---------------------------------------------------------------------------

# A square, two triangles, a line, a point, a missing value, and an empty polygon, as WKT
SHAPES_WKT = [
    "POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))",
    "MULTIPOLYGON (((5 5, 6 5, 6 6, 5 5)), ((7 7, 8 7, 8 8, 7 7)))",
    "LINESTRING (3 3, 4 3, 4 4, 3 4)",
    "POINT (3 4)",
    None,
    "POLYGON EMPTY",
]

SHAPE_KINDS = [
    "wkt",
    "wkb",
    "pandas",
    "geopandas",
    "pyarrow",
    "duckdb",
    "sqlite",
    "postgis",
    "postgis-geography",
]


def _shapes(kind, crs=None, wkts=SHAPES_WKT):
    ids = list(range(len(wkts)))
    if kind == "wkt":
        return pl.DataFrame({"id": ids, "geom": wkts})
    geometries = [None if wkt is None else shapely.from_wkt(wkt) for wkt in wkts]
    wkb = [None if g is None else shapely.to_wkb(g) for g in geometries]
    if kind == "wkb":
        return pl.DataFrame({"id": ids, "geom": wkb}, schema={"id": pl.Int64, "geom": pl.Binary})
    if kind == "pandas":
        return pd.DataFrame({"id": ids, "geom": wkb})
    if kind == "geopandas":
        gpd = pytest.importorskip("geopandas")
        return gpd.GeoDataFrame({"id": ids}, geometry=geometries, crs=crs).rename_geometry("geom")
    if kind == "pyarrow":
        pa = pytest.importorskip("pyarrow")
        metadata = {"ARROW:extension:name": "geoarrow.wkb"}
        if crs is not None:
            metadata["ARROW:extension:metadata"] = json.dumps({"crs": crs})
        geom = pa.field("geom", pa.binary(), metadata=metadata)
        return pa.Table.from_arrays(
            [pa.array(ids), pa.array(wkb, type=pa.binary())],
            schema=pa.schema([pa.field("id", pa.int64()), geom]),
        )
    ibis = pytest.importorskip("ibis")
    if kind == "sqlite":
        # (WKB, decoded through a lookup of the distinct values)
        con = ibis.sqlite.connect()
        con.create_table("shapes", pd.DataFrame({"id": ids, "geom": wkb}))
        return con.table("shapes")
    # (in PostGIS, `crs=` is an SRID)
    return _geometry_table(kind, "shapes", wkts, srid=crs)


def _format(kind):
    return "wkt" if kind == "wkt" else ("wkb" if kind == "pandas" else None)


@pytest.mark.parametrize("kind", SHAPE_KINDS)
def test_geo_type(kind):
    validation = (
        pb.Validate(_shapes(kind))
        .col_vals_geo_type("geom", types=["Polygon", "MultiPolygon"], format=_format(kind))
        .col_vals_geo_type("geom", types="point", format=_format(kind), na_pass=True)
        .interrogate()
    )
    assert _units(validation, 1) == (2, 4)
    assert _note(validation, "geo_type", 1) == (
        "2 geometries have another type: 1 LineString and 1 Point. 1 row had an empty geometry; "
        "like missing values, it failed. 1 row had a missing value and failed."
    )
    assert _units(validation, 2) == (3, 3)
    assert _note(validation, "geo_type", 2).startswith(
        "3 geometries have another type: 1 LineString, 1 MultiPolygon, and 1 Polygon."
    )


def test_geo_type_passing_and_undecodable():
    tbl = pl.DataFrame({"geom": ["POINT (1 2)", "POINT (1", "MULTIPOINT ((1 2), (3 4))"]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_type("geom", types=["Point", "MultiPoint"], format="wkt")
        .col_vals_geo_type("geom", types=["POINT", "multipoint"], format="wkt", na_pass=True)
        .interrogate()
    )
    assert _units(validation, 1) == (2, 1)
    assert _note(validation, "geo_type", 1) == (
        "No geometry has another type. 1 row had a geometry that can't be decoded; like missing "
        "values, it failed."
    )
    assert _units(validation, 2) == (3, 0)
    assert _note(validation, "geo_type", 2).startswith("No geometry has another type.")


def test_geo_type_types_are_canonical():
    validation = pb.Validate(_shapes("wkt")).col_vals_geo_type(
        "geom", types=["polygon", "POLYGON", "multiPolygon"], format="wkt"
    )
    assert validation.validation_info[0].values["types"] == ["Polygon", "MultiPolygon"]


@pytest.mark.parametrize("types", ["Circle", [], ["Point", 3], None])
def test_geo_type_errors(types):
    with pytest.raises(ValueError, match="types="):
        pb.Validate(_shapes("wkt")).col_vals_geo_type("geom", types=types, format="wkt")


def test_geo_type_of_a_point_is_an_error():
    with pytest.raises(ValueError, match="always a point"):
        pb.Validate(pl.DataFrame(STORES)).col_vals_geo_type(POINT, types="Point")


def test_geo_type_reports():
    validation = (
        pb.Validate(_shapes("wkt"))
        .col_vals_geo_type("geom", types=["Polygon", "MultiPolygon"], format="wkt", brief=True)
        .interrogate()
    )
    assert validation.validation_info[0].autobrief == (
        "Expect that each geometry in `geom` is a Polygon or MultiPolygon."
    )
    html = validation.get_tabular_report().as_raw_html()
    assert "Polygon, MultiPolygon" in html
    assert "WKT" in html
    step_report = validation.get_step_report(i=1).as_raw_html()
    assert "is a {Polygon, MultiPolygon}" in step_report
    assert "LINESTRING" in step_report


# 2D, 3D (with Z values of 0, and not), measured, and 4D polygons, a 3D point, a missing value,
# and an empty 3D polygon, as WKT
DIMS_WKT = [
    "POLYGON ((0 0, 2 0, 2 2, 0 0))",
    "POLYGON Z ((0 0 0, 2 0 0, 2 2 0, 0 0 0))",
    "POLYGON Z ((0 0 1, 2 0 1, 2 2 1, 0 0 1))",
    "POLYGON M ((0 0 5, 2 0 5, 2 2 5, 0 0 5))",
    "POLYGON ZM ((0 0 0 5, 2 0 0 5, 2 2 0 5, 0 0 0 5))",
    "POINT Z (1 2 3)",
    None,
    "POLYGON Z EMPTY",
]


@pytest.mark.parametrize("kind", SHAPE_KINDS)
def test_geo_type_dims(kind):
    format = _format(kind)
    validation = (
        pb.Validate(_shapes(kind, wkts=DIMS_WKT))
        .col_vals_geo_type("geom", types="Polygon", dims="xyz", format=format)
        .col_vals_geo_type("geom", types="Polygon", dims="xy", format=format, na_pass=True)
        .col_vals_geo_type("geom", types=["Polygon", "Point"], dims="xyzm", format=format)
        .col_vals_geo_type("geom", types="Polygon", format=format)
        .interrogate()
    )
    assert [_units(validation, i) for i in range(1, 5)] == [(2, 6), (3, 5), (1, 7), (5, 3)]
    missing = (
        " 1 row had an empty geometry; like missing values, it failed. 1 row had a missing value "
        "and failed."
    )
    assert _note(validation, "geo_type", 1) == (
        "1 geometry has another type: 1 Point. 3 geometries of an allowed type have dimensions "
        "other than XYZ: 1 XY, 1 XYM, and 1 XYZM." + missing
    )
    assert _note(validation, "geo_type", 3) == (
        "No geometry has another type. 5 geometries of an allowed type have dimensions other than "
        "XYZM: 3 XYZ, 1 XY, and 1 XYM." + missing
    )
    # (without `dims=`, there's no note on the Z values of 0, since one polygon's aren't)
    assert _note(validation, "geo_type", 4) == "1 geometry has another type: 1 Point." + missing
    info = validation.validation_info[3].val_info
    assert info["dims"] == {"xy": 1, "xyz": 3, "xym": 1, "xyzm": 1}
    assert (info["n_zero_z"], info["n_nonzero_z"]) == (2, 2)


@pytest.mark.parametrize("kind", SHAPE_KINDS)
def test_geo_type_zero_z(kind):
    format = _format(kind)
    validation = (
        pb.Validate(_shapes(kind, wkts=[DIMS_WKT[0], DIMS_WKT[1], DIMS_WKT[4], None]))
        .col_vals_geo_type("geom", types="Polygon", format=format, na_pass=True)
        .col_vals_geo_type("geom", types="Polygon", format=format, dims="xy")
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2)] == [(4, 0), (1, 3)]
    assert _note(validation, "geo_type", 1) == (
        "No geometry has another type. All 2 geometries with Z have Z values of 0 only, so they "
        'may be 2D geometries written as 3D: `dims="xy"` would fail them, and a `force_2d()` (of '
        "GeoPandas or shapely) in `pre=` would drop the Z. 1 row had a missing value and passed "
        "with `na_pass=True`."
    )
    # (with `dims=`, the dimensions are checked, so there's no note on them)
    assert "Z values of 0" not in _note(validation, "geo_type", 2)

    one = (
        pb.Validate(_shapes(kind, wkts=DIMS_WKT[:2]))
        .col_vals_geo_type("geom", types="Polygon", format=format)
        .interrogate()
    )
    assert _note(one, "geo_type") == (
        "Every geometry has one of the types. The geometry with Z has Z values of 0 only, so it "
        'may be a 2D geometry written as 3D: `dims="xy"` would fail it, and a `force_2d()` (of '
        "GeoPandas or shapely) in `pre=` would drop the Z."
    )


def test_geo_type_dims_in_any_case():
    validation = pb.Validate(_shapes("wkt")).col_vals_geo_type(
        "geom", types="Polygon", dims="XYZ", format="wkt"
    )
    assert validation.validation_info[0].values["dims"] == "xyz"


@pytest.mark.parametrize("dims", ["xyzt", "", 3, ["xy"]])
def test_geo_type_dims_errors(dims):
    with pytest.raises(ValueError, match="dims="):
        pb.Validate(_shapes("wkt")).col_vals_geo_type(
            "geom", types="Polygon", dims=dims, format="wkt"
        )


def test_geo_type_dims_reports():
    validation = (
        pb.Validate(_shapes("wkt", wkts=DIMS_WKT))
        .col_vals_geo_type("geom", types=["Polygon", "MultiPolygon"], dims="xyz", format="wkt")
        .col_vals_geo_type("geom", types="Polygon", dims="xy", format="wkt", brief=True)
        .interrogate()
    )
    assert validation.validation_info[1].autobrief == (
        "Expect that each geometry in `geom` is a Polygon (XY)."
    )
    html = validation.get_tabular_report().as_raw_html()
    assert "Polygon, MultiPolygon (XYZ)" in html
    assert "is a {Polygon, MultiPolygon} (XYZ)" in validation.get_step_report(i=1).as_raw_html()


# ---------------------------------------------------------------------------
# `col_geo_crs_match()`
# ---------------------------------------------------------------------------


def _no_pyproj(monkeypatch):
    monkeypatch.setattr("pointblank._geo_steps._pyproj_or_none", lambda: None)


def test_crs_match_from_geoarrow_without_pyproj(monkeypatch):
    _no_pyproj(monkeypatch)
    tbl = _shapes("pyarrow", crs="OGC:CRS84")
    validation = (
        pb.Validate(tbl)
        .col_geo_crs_match("geom", crs="EPSG:4326")
        .col_geo_crs_match("geom", crs=4326)
        .col_geo_crs_match("geom", crs="OGC:CRS84")
        .col_geo_crs_match("geom", crs=3857)
        .col_geo_crs_match("geom", crs="EPSG:4326", exact=True)
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2, 3, 4)] == [(1, 0), (1, 0), (1, 0), (0, 1)]
    assert validation.validation_info[0].n == 1
    assert _note(validation, "geo_crs_match", 1) == (
        "The CRS of `geom` is OGC:CRS84, which matches EPSG:4326."
    )
    assert _note(validation, "geo_crs_match", 4) == "The CRS of `geom` is OGC:CRS84, not EPSG:3857."
    # (`exact=True` needs pyproj)
    assert validation.validation_info[4].eval_error
    assert "needs pyproj" in _note(validation, "eval_error", 5)


def test_crs_match_without_an_authority_needs_pyproj(monkeypatch):
    projjson = {"type": "GeographicCRS", "name": "Custom"}
    _no_pyproj(monkeypatch)
    validation = (
        pb.Validate(_shapes("pyarrow", crs="EPSG:4326"))
        .col_geo_crs_match("geom", crs=projjson)
        .interrogate()
    )
    assert validation.validation_info[0].eval_error
    assert "no authority code" in _note(validation, "eval_error")


def test_crs_match_exact_with_pyproj():
    pytest.importorskip("pyproj")
    tbl = _shapes("geopandas", crs="EPSG:4326")
    validation = (
        pb.Validate(tbl)
        .col_geo_crs_match("geom", crs="OGC:CRS84")
        .col_geo_crs_match("geom", crs="OGC:CRS84", exact=True)
        .col_geo_crs_match("geom", crs="EPSG:4326", exact=True)
        .col_geo_crs_match("geom", crs="EPSG:32617", exact=True)
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2, 3, 4)] == [(1, 0), (0, 1), (1, 0), (0, 1)]
    assert _note(validation, "geo_crs_match", 2) == (
        "The CRS of `geom` is EPSG:4326, which matches OGC:CRS84 only with `exact=False` (they "
        "may differ in the order of their axes)."
    )
    assert _note(validation, "geo_crs_match", 4) == (
        "The CRS of `geom` is EPSG:4326, not EPSG:32617."
    )


def test_crs_match_of_pyproj_crs_and_projjson():
    pyproj = pytest.importorskip("pyproj")
    tbl = _shapes("geopandas", crs="EPSG:32617")
    projjson = pyproj.CRS("EPSG:32617").to_json_dict()
    validation = (
        pb.Validate(tbl)
        .col_geo_crs_match("geom", crs=pyproj.CRS("EPSG:32617"))
        .col_geo_crs_match("geom", crs=projjson)
        .interrogate()
    )
    assert validation.validation_info[0].values["crs"] == "EPSG:32617"
    assert [_units(validation, i) for i in (1, 2)] == [(1, 0), (1, 0)]


def test_crs_match_from_geoparquet(tmp_path):
    gpd = pytest.importorskip("geopandas")
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("pyproj")
    path = tmp_path / "shapes.parquet"
    gpd.GeoDataFrame(geometry=[Point(1, 2)], crs="EPSG:3857").to_parquet(path)
    validation = (
        pb.Validate(pq.read_table(path)).col_geo_crs_match("geometry", crs=3857).interrogate()
    )
    assert _units(validation) == (1, 0)


@pytest.mark.parametrize(
    "kind, reason",
    [("wkb", "WKB"), ("wkt", "text"), ("duckdb", "DuckDB"), ("postgis", "no SRID")],
)
def test_crs_match_with_no_crs(kind, reason):
    validation = pb.Validate(_shapes(kind)).col_geo_crs_match("geom", crs=4326).interrogate()
    assert _units(validation) == (0, 1)
    note = _note(validation, "geo_crs_match")
    assert note.startswith("`geom` has no CRS")
    assert reason in note
    assert note.endswith("so it doesn't match EPSG:4326.")


def test_crs_match_in_postgis():
    validation = (
        pb.Validate(_shapes("postgis", crs=4326))
        .col_geo_crs_match("geom", crs="EPSG:4326")
        .col_geo_crs_match("geom", crs=3857)
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2)] == [(1, 0), (0, 1)]
    assert _note(validation, "geo_crs_match", 1) == (
        "The CRS of `geom` is EPSG:4326 (from `ST_SRID()`)."
    )
    assert _note(validation, "geo_crs_match", 2) == (
        "The CRS of `geom` is EPSG:4326, not EPSG:3857."
    )

    # A geography is always in EPSG:4326
    geography = _shapes("postgis-geography")
    validation = pb.Validate(geography).col_geo_crs_match("geom", crs=4326).interrogate()
    assert _units(validation) == (1, 0)
    assert _note(validation, "geo_crs_match") == "The CRS of `geom` is EPSG:4326."


def test_crs_of_ibis_types():
    ibis = pytest.importorskip("ibis")
    import ibis.expr.datatypes as dt

    from pointblank._geo import column_crs

    tbl = ibis.table(
        {
            "geom": "geometry",
            "geog": "geography",
            "projected": dt.GeoSpatial(geotype="geometry", srid=3857),
            "nad83": dt.GeoSpatial(geotype="geography", srid=4269),
        },
        name="t",
    )
    assert column_crs(tbl, "geom") is None
    assert column_crs(tbl, "geog") == "EPSG:4326"
    assert column_crs(tbl, "projected") == "EPSG:3857"
    assert column_crs(tbl, "nad83") == "EPSG:4269"


def test_crs_match_of_mixed_srids_in_postgis():
    tbl = _geometry_table("postgis", "mixed", ["POINT (1 2)"], srid=4326)
    tbl.get_backend().raw_sql(
        f"INSERT INTO {tbl.get_name()} VALUES (1, ST_GeomFromText('POINT (3 4)', 3857))"
    ).close()
    validation = pb.Validate(tbl).col_geo_crs_match("geom", crs=4326).interrogate()
    assert _units(validation) == (0, 1)
    assert _note(validation, "geo_crs_match") == (
        "The geometries of `geom` have different CRSs (EPSG:3857 and EPSG:4326), so the column "
        "doesn't match EPSG:4326."
    )

    # (the region has no SRID, and each geometry is compared with it whatever its SRID is)
    validation = pb.Validate(tbl).col_vals_geo_in_region("geom", region=(0, 0, 5, 5)).interrogate()
    assert _units(validation) == (2, 0)


def test_crs_match_of_a_column_that_isnt_geometry():
    tbl = pl.DataFrame({"geom": [1, 2]})
    validation = pb.Validate(tbl).col_geo_crs_match("geom", crs=4326).interrogate()
    assert validation.validation_info[0].eval_error
    assert "isn't a geometry column" in _note(validation, "eval_error")


@pytest.mark.parametrize(
    "crs, error",
    [(True, TypeError), (4.5, TypeError), (0, ValueError), ("", ValueError), ("  ", ValueError)],
)
def test_crs_errors(crs, error):
    with pytest.raises(error, match="crs="):
        pb.Validate(_shapes("wkb")).col_geo_crs_match("geom", crs=crs)


def test_crs_unknown_to_pyproj():
    pytest.importorskip("pyproj")
    with pytest.raises(ValueError, match="pyproj knows"):
        pb.Validate(_shapes("wkb")).col_geo_crs_match("geom", crs="EPSG:999999999")


def test_crs_of_a_point_is_an_error():
    with pytest.raises(ValueError, match="WGS 84 by definition"):
        pb.Validate(pl.DataFrame(STORES)).col_geo_crs_match(POINT, crs=4326)


def test_crs_reports():
    validation = (
        pb.Validate(_shapes("pyarrow", crs="OGC:CRS84"))
        .col_geo_crs_match("geom", crs="EPSG:4326", brief=True)
        .col_geo_crs_match("geom", crs=3857)
        .interrogate()
    )
    assert validation.validation_info[0].autobrief == (
        "Expect that the CRS of `geom` is EPSG:4326."
    )
    assert validation.validation_info[0].dimension == "consistency"
    html = validation.get_tabular_report().as_raw_html()
    assert "EPSG:4326" in html and "EPSG:3857" in html
    for i in (1, 2):
        step_report = validation.get_step_report(i=i).as_raw_html()
        assert "CRS(geom)" in step_report
        assert "OGC:CRS84" in step_report


def test_crs_on_an_empty_table():
    tbl = _shapes("pyarrow", crs="EPSG:4326").slice(0, 0)
    validation = pb.Validate(tbl).col_geo_crs_match("geom", crs=4326).interrogate()
    assert _units(validation) == (1, 0)


# ---------------------------------------------------------------------------
# `pb.geo.area()`, `length()`, `n_points()`, `x()`, and `y()`
# ---------------------------------------------------------------------------

TRIANGLES = 2 * (2 + 2**0.5)

MEASURED = {
    "area": [4.0, 1.0, 0.0, 0.0, None, None],
    "length": [8.0, TRIANGLES, 3.0, 0.0, None, None],
    "n_points": [5, 8, 4, 1, None, None],
    "x": [None, None, None, 3.0, None, None],
    "y": [None, None, None, 4.0, None, None],
}


def _measured(tbl, measure):
    import narwhals as nw

    from pointblank._geo_steps import with_geo_measure

    results, info = with_geo_measure(tbl, measure, "pb_measure_")
    # (without the geometries, which older Ibis needs geoarrow to collect)
    results = results.select("id", "pb_measure_")
    if isinstance(results, nw.LazyFrame):
        results = results.collect()
    values = results.sort("id")["pb_measure_"].to_list()
    return [None if pd.isna(v) else v for v in values], info


@pytest.mark.parametrize("kind", SHAPE_KINDS)
@pytest.mark.parametrize("name", list(MEASURED))
def test_measures(kind, name):
    measure = getattr(pb.geo, name)("geom", format=_format(kind))
    values, info = _measured(_shapes(kind), measure)
    assert values == pytest.approx(MEASURED[name])
    assert info["flags"] == ({"empty": 1, "not_point": 3} if name in ("x", "y") else {"empty": 1})


def test_measure_helpers():
    area = pb.geo.area("geom", format="wkt")
    assert str(area) == "area(geom)"
    assert repr(area) == 'pb.geo.area("geom", format="wkt")'
    assert repr(pb.geo.n_points("geom")) == 'pb.geo.n_points("geom")'
    assert area == pb.geo.area("geom", format="wkt")
    assert area != pb.geo.length("geom", format="wkt")
    assert pickle.loads(pickle.dumps(area)) == area
    with pytest.raises(ValueError):
        pb.geo.area("")
    with pytest.raises(ValueError, match="format="):
        pb.geo.x("geom", format="geojson")


@pytest.mark.parametrize("kind", SHAPE_KINDS)
def test_measures_in_steps(kind):
    format = _format(kind)
    validation = (
        pb.Validate(_shapes(kind))
        .col_vals_ge(pb.geo.area("geom", format=format), 1, na_pass=True)
        .col_vals_between(pb.geo.length("geom", format=format), 1, 7)
        .col_vals_le(pb.geo.n_points("geom", format=format), 5)
        .col_vals_between(pb.geo.x("geom", format=format), 0, 5)
        .col_vals_gt(pb.geo.y("geom", format=format), 0, na_pass=True)
        .col_sum_eq(pb.geo.area("geom", format=format), 5)
        .interrogate()
    )
    assert [_units(validation, i) for i in range(1, 7)] == [
        (4, 2),
        (2, 4),
        (3, 3),
        (1, 5),
        (6, 0),
        (1, 0),
    ]
    # (a PostGIS geography is in EPSG:4326, so its areas are in square degrees)
    degrees = (
        " The areas are in square degrees, since the CRS of `geom` (EPSG:4326) is geographic: "
        "project the geometries first (e.g., with `to_crs()` in `pre=`) for areas in square metres."
        if kind == "postgis-geography"
        else ""
    )
    assert _note(validation, "geo_measure", 1) == (
        "`geom` had 1 empty geometry, with no area; it passed with `na_pass=True`." + degrees
    )
    assert _note(validation, "geo_measure", 4) == (
        "`geom` had 1 empty geometry and 3 that aren't points, with no x coordinate; they failed."
    )
    assert _note(validation, "geo_measure", 6) == (
        "`geom` had 1 empty geometry, with no area; it was left out." + degrees
    )


def test_measures_of_a_lazy_frame():
    tbl = _shapes("wkt").lazy()
    validation = pb.Validate(tbl).col_vals_le(pb.geo.area("geom", format="wkt"), 4).interrogate()
    assert _units(validation) == (4, 2)


def test_measures_in_geographic_crs():
    pytest.importorskip("pyproj")
    validation = (
        pb.Validate(_shapes("geopandas", crs="EPSG:4326").iloc[:4])
        .col_vals_le(pb.geo.area("geom"), 10)
        .col_vals_le(pb.geo.length("geom"), 10)
        .col_vals_le(pb.geo.n_points("geom"), 10)
        .interrogate()
    )
    assert _note(validation, "geo_measure", 1) == (
        "The areas are in square degrees, since the CRS of `geom` (EPSG:4326) is geographic: "
        "project the geometries first (e.g., with `to_crs()` in `pre=`) for areas in square metres."
    )
    assert "lengths are in degrees" in _note(validation, "geo_measure", 2)
    assert "geo_measure" not in (validation.validation_info[2].notes or {})

    projected = (
        pb.Validate(_shapes("geopandas", crs="EPSG:32617").iloc[:4])
        .col_vals_le(pb.geo.area("geom"), 10)
        .interrogate()
    )
    assert "geo_measure" not in (projected.validation_info[0].notes or {})


# The geodesic measures of the shapes, as longitudes and latitudes on WGS 84 (from DuckDB's
# `_Spheroid` functions)
GEODESIC = {
    "area": [49231584297.431, 12242460967.301, 0.0, 0.0, None, None],
    "length": [887442.13761, 755366.56968, 332796.51270, 0.0, None, None],
}


def _close(values, expected):
    # (pytest 9's `approx()` doesn't take None, so the missing measures are compared apart)
    missing = [value is None for value in expected]
    return [value is None for value in values] == missing and [
        value for value in values if value is not None
    ] == pytest.approx([value for value in expected if value is not None], rel=1e-6)


@pytest.mark.parametrize("kind", SHAPE_KINDS)
@pytest.mark.parametrize("name", list(GEODESIC))
def test_geodesic_measures(kind, name):
    pytest.importorskip("pyproj")
    measure = getattr(pb.geo, name)("geom", format=_format(kind), geodesic=True)
    values, info = _measured(_shapes(kind), measure)
    assert _close(values, GEODESIC[name])
    assert info["flags"] == {"empty": 1}
    assert info["geodesic"] and not info["geographic"]


@pytest.mark.parametrize("kind", ["duckdb", "postgis", "postgis-geography"])
@pytest.mark.parametrize("name", list(GEODESIC))
def test_geodesic_measures_of_parts_in_the_database(kind, name):
    # Holes, multi-part geometries and nested collections, measured as they are in memory (DuckDB
    # 1.2 gives 0 for a multi-part geometry unless its parts are measured one by one)
    pytest.importorskip("pyproj")
    wkts = [
        "POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0), (1 1, 2 1, 2 2, 1 2, 1 1))",
        "MULTIPOLYGON (((0 0, 4 0, 4 4, 0 4, 0 0), (1 1, 2 1, 2 2, 1 2, 1 1)), "
        "((10 10, 11 10, 11 11, 10 10)))",
        "MULTILINESTRING ((0 0, 1 0), (0 1, 1 1))",
        "GEOMETRYCOLLECTION (MULTIPOLYGON (((5 5, 6 5, 6 6, 5 5)), ((7 7, 8 7, 8 8, 7 7))), "
        "LINESTRING (0 0, 1 0), GEOMETRYCOLLECTION (POINT (1 1), MULTILINESTRING ((0 0, 0 1), "
        "(2 2, 3 3))))",
        "MULTIPOINT ((1 1), (2 2))",
    ]
    measure = getattr(pb.geo, name)
    in_memory, _ = _measured(
        pl.DataFrame({"id": range(len(wkts)), "geom": wkts}),
        measure("geom", format="wkt", geodesic=True),
    )
    values, _ = _measured(_geometry_table(kind, "parts", wkts), measure("geom", geodesic=True))
    assert _close(values, in_memory)


@pytest.mark.parametrize("kind", SHAPE_KINDS)
def test_geodesic_measures_in_steps(kind):
    pytest.importorskip("pyproj")
    format = _format(kind)
    validation = (
        pb.Validate(_shapes(kind))
        .col_vals_ge(pb.geo.area("geom", format=format, geodesic=True), 1e10, na_pass=True)
        .col_vals_between(pb.geo.length("geom", format=format, geodesic=True), 1, 8e5)
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2)] == [(4, 2), (2, 4)]
    # (a PostGIS geography is in EPSG:4326, and the other columns have no CRS)
    assumed = (
        ""
        if kind == "postgis-geography"
        else " The geodesic areas are in square metres, with `geom` taken to be in longitude and "
        "latitude on WGS 84, since it has no CRS."
    )
    assert _note(validation, "geo_measure", 1) == (
        "`geom` had 1 empty geometry, with no area; it passed with `na_pass=True`." + assumed
    )


@pytest.mark.parametrize("kind", ["wkt", "duckdb", "postgis"])
def test_geodesic_measures_out_of_range(kind):
    pytest.importorskip("pyproj")
    wkts = ["LINESTRING (0 0, 1 0)", "LINESTRING (0 0, 0 95)", "POINT (200 0)"]
    tbl = pl.DataFrame({"id": [0, 1, 2], "geom": wkts}) if kind == "wkt" else None
    if tbl is None:
        tbl = _geometry_table(kind, "lines", wkts)
    measure = pb.geo.length("geom", format=_format(kind), geodesic=True)
    values, info = _measured(tbl, measure)
    assert _close(values, [111319.49079, None, None])
    assert info["flags"] == {"out_of_range": 2}
    validation = pb.Validate(tbl).col_vals_lt(measure, 2e5, na_pass=True).interrogate()
    assert _units(validation) == (3, 0)
    assert _note(validation, "geo_measure").startswith(
        "`geom` had 2 geometries with a coordinate out of range, with no length; they passed "
        "with `na_pass=True`."
    )


def test_geodesic_measures_use_the_ellipsoid_of_the_crs():
    pytest.importorskip("pyproj")
    # (ED50 is on the International 1924 ellipsoid, which is larger than WGS 84's)
    values, info = _measured(
        _shapes("geopandas", crs="EPSG:4230"), pb.geo.area("geom", geodesic=True)
    )
    assert values[0] == pytest.approx(49234058227.110, rel=1e-9)
    assert info["crs"] == "EPSG:4230"

    validation = (
        pb.Validate(_shapes("geopandas", crs="EPSG:4326"))
        .col_vals_gt(pb.geo.area("geom", geodesic=True), 0, na_pass=True)
        .interrogate()
    )
    assert _note(validation, "geo_measure") == (
        "`geom` had 1 empty geometry, with no area; it passed with `na_pass=True`."
    )


def test_geodesic_measures_of_a_projected_crs_are_an_error():
    pytest.importorskip("pyproj")
    validation = (
        pb.Validate(_shapes("geopandas", crs="EPSG:32617"))
        .col_vals_gt(pb.geo.length("geom", geodesic=True), 0)
        .interrogate()
    )
    assert validation.validation_info[0].eval_error
    assert _note(validation, "eval_error") == (
        "pb.geo.length(geodesic=True) measures geometries in longitude and latitude, but the CRS "
        "of 'geom' (EPSG:32617) isn't geographic: leave out `geodesic=True` for the measure in "
        "the units of the CRS."
    )


def test_geodesic_measures_need_pyproj_in_memory(monkeypatch):
    _no_pyproj(monkeypatch)
    validation = (
        pb.Validate(_shapes("wkt"))
        .col_vals_gt(pb.geo.area("geom", format="wkt", geodesic=True), 0)
        .interrogate()
    )
    assert validation.validation_info[0].eval_error
    assert "needs pyproj" in _note(validation, "eval_error")


def test_geodesic_measure_helpers(tmp_path):
    area = pb.geo.area("geom", format="wkt", geodesic=True)
    assert str(area) == "area(geom, geodesic)"
    assert repr(area) == 'pb.geo.area("geom", format="wkt", geodesic=True)'
    assert repr(pb.geo.length("geom", geodesic=True)) == 'pb.geo.length("geom", geodesic=True)'
    assert area != pb.geo.area("geom", format="wkt")
    assert pickle.loads(pickle.dumps(area)) == area
    with pytest.raises(ValueError, match="geodesic="):
        pb.geo.area("geom", geodesic="yes")

    # (a measure pickled before `geodesic=` has a column and a format)
    old = type(area).__new__(type(area))
    old.__setstate__(("geom", "wkt"))
    assert old == pb.geo.area("geom", format="wkt")

    pytest.importorskip("pyproj")
    validation = (
        pb.Validate(_shapes("wkt"), tbl_name="shapes")
        .col_vals_ge(area, 1e10, na_pass=True)
        .col_vals_le(pb.geo.length("geom", format="wkt", geodesic=True), 8e5)
    )
    tbl = _shapes("wkt")
    expected = [_units(validation.interrogate(), i) for i in (1, 2)]
    assert expected == [(4, 2), (3, 3)]

    namespace = {}
    exec(validation.to_code().replace("your_data", "data"), {"pb": pb, "data": tbl}, namespace)
    from_code = namespace["validation"].interrogate()
    from_yaml = pb.yaml_interrogate(validation.to_yaml(), set_tbl=tbl)
    assert [_units(from_code, i) for i in (1, 2)] == expected
    assert [_units(from_yaml, i) for i in (1, 2)] == expected

    pb.write_results(validation, "shapes.json", path=tmp_path)
    restored = pb.read_results(tmp_path / "shapes.json")
    assert restored.validation_info[0].column == area
    assert "area(geom, geodesic)" in restored.get_tabular_report().as_raw_html()


def test_measure_of_a_missing_or_non_geometry_column():
    tbl = pl.DataFrame({"id": [1, 2], "geom": [1.0, 2.0]})
    validation = (
        pb.Validate(tbl)
        .col_vals_gt(pb.geo.area("nowhere"), 0)
        .col_vals_gt(pb.geo.area("geom"), 0)
        .interrogate()
    )
    assert [validation.validation_info[i].eval_error for i in (0, 1)] == [True, True]
    assert "nowhere" in _note(validation, "eval_error", 1)
    assert _note(validation, "eval_error", 2) == (
        "The column 'geom' of `pb.geo.area()` isn't a geometry column (it's Float64)."
    )


def test_measure_columns_that_are_errors():
    tbl = _shapes("wkt")
    with pytest.raises(ValueError, match="geometry column"):
        pb.Validate(tbl).col_exists(pb.geo.area("geom"))
    with pytest.raises(ValueError, match="geospatial step"):
        pb.Validate(tbl).col_vals_geo_valid(pb.geo.area("geom"), format="wkt")
    # (a measure, or a point, isn't a value to compare with)
    with pytest.raises(ValueError, match="can go only in `columns=`"):
        pb.Validate(tbl).col_vals_lt(pb.geo.x("geom"), pb.geo.y("geom"))
    with pytest.raises(ValueError, match="can go only in `columns=`"):
        pb.Validate(tbl).col_vals_between(pb.geo.x("geom"), 0, POINT)


# The inscribed radius and the clearance of each of the shapes (the radius of the triangles is
# found to within a thousandth of their size, which differs a little between the backends)
SHAPE_MEASURES = {
    "inscribed_radius": [1.0, (2 - 2**0.5) / 2, None, None, None, None],
    "clearance": [2.0, 2**0.5 / 2, 1.0, None, None, None],
}


@pytest.mark.parametrize("kind", SHAPE_KINDS)
@pytest.mark.parametrize("name", list(SHAPE_MEASURES))
def test_shape_measures(kind, name):
    measure = getattr(pb.geo, name)("geom", format=_format(kind))
    values, info = _measured(_shapes(kind), measure)
    assert [value is None for value in values] == [v is None for v in SHAPE_MEASURES[name]]
    assert [value for value in values if value is not None] == pytest.approx(
        [value for value in SHAPE_MEASURES[name] if value is not None], rel=1e-2
    )
    flag = {"not_polygon": 2} if name == "inscribed_radius" else {"no_clearance": 1}
    assert info["flags"] == {"empty": 1, **flag}


@pytest.mark.parametrize("name", list(SHAPE_MEASURES))
def test_shape_measures_through_shapely_on_duckdb(monkeypatch, name):
    # (DuckDB 1.2 has no `ST_MaximumInscribedCircle()`, and no version has a clearance function,
    # so their geometries are read as WKB and measured with shapely)
    monkeypatch.setattr("pointblank._geo_steps._duckdb_has_function", lambda native, name: False)
    values, info = _measured(_shapes("duckdb"), getattr(pb.geo, name)("geom"))
    assert values[:2] == pytest.approx(SHAPE_MEASURES[name][:2], rel=1e-2)
    assert values[2:] == SHAPE_MEASURES[name][2:]
    assert info["flags"]["empty"] == 1


def test_shape_measures_of_other_geometries():
    wkts = [
        # (the largest part's radius, and a radius that's limited by a hole)
        "MULTIPOLYGON (((0 0, 4 0, 4 4, 0 4, 0 0)), ((10 10, 11 10, 11 11, 10 11, 10 10)))",
        "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0), (4 4, 6 4, 6 6, 4 6, 4 4))",
        # (a clearance of 0.001 for a vertex that's almost on an edge)
        "POLYGON ((40 0, 50 0, 50 0.001, 50 10, 40 10, 40 0))",
        "GEOMETRYCOLLECTION (POINT (1 1), POLYGON ((0 0, 1 0, 1 1, 0 0)))",
        "MULTIPOINT ((0 0), (3 4))",
    ]
    tbl = pl.DataFrame({"id": range(len(wkts)), "geom": wkts})
    radii, info = _measured(tbl, pb.geo.inscribed_radius("geom", format="wkt"))
    assert radii[:3] == pytest.approx([2.0, 4 * 2**0.5 / (1 + 2**0.5), 5.0], rel=1e-2)
    assert radii[3:] == [None, None]
    assert info["flags"] == {"not_polygon": 2}
    clearances, info = _measured(tbl, pb.geo.clearance("geom", format="wkt"))
    assert clearances[2:] == pytest.approx([0.001, 2**0.5 / 2, 5.0])
    assert not info["flags"]


@pytest.mark.parametrize("kind", SHAPE_KINDS)
def test_shape_measures_in_steps(kind):
    format = _format(kind)
    validation = (
        pb.Validate(_shapes(kind))
        .col_vals_ge(pb.geo.inscribed_radius("geom", format=format), 0.5)
        .col_vals_ge(pb.geo.clearance("geom", format=format), 0.8, na_pass=True)
        .col_sum_gt(pb.geo.clearance("geom", format=format), 3)
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2, 3)] == [(1, 5), (5, 1), (1, 0)]

    def degrees(nouns):
        # (a PostGIS geography is in EPSG:4326, so its measures are in degrees)
        if kind != "postgis-geography":
            return ""
        return (
            f" The {nouns} are in degrees, since the CRS of `geom` (EPSG:4326) is geographic: "
            f"project the geometries first (e.g., with `to_crs()` in `pre=`) for {nouns} in metres."
        )

    assert _note(validation, "geo_measure", 1) == (
        "`geom` had 1 empty geometry and 2 that aren't polygons, with no inscribed radius; they "
        "failed." + degrees("inscribed radii")
    )
    assert _note(validation, "geo_measure", 2) == (
        "`geom` had 1 empty geometry and 1 of a single point, with no clearance; they passed with "
        "`na_pass=True`." + degrees("clearances")
    )
    assert _note(validation, "geo_measure", 3) == (
        "`geom` had 1 empty geometry and 1 of a single point, with no clearance; they were left "
        "out." + degrees("clearances")
    )


def test_shape_measures_in_geographic_crs():
    pytest.importorskip("pyproj")
    validation = (
        pb.Validate(_shapes("geopandas", crs="EPSG:4326").iloc[:2])
        .col_vals_le(pb.geo.inscribed_radius("geom"), 10)
        .col_vals_le(pb.geo.clearance("geom"), 10)
        .interrogate()
    )
    assert _note(validation, "geo_measure", 1) == (
        "The inscribed radii are in degrees, since the CRS of `geom` (EPSG:4326) is geographic: "
        "project the geometries first (e.g., with `to_crs()` in `pre=`) for inscribed radii in "
        "metres."
    )
    assert "The clearances are in degrees" in _note(validation, "geo_measure", 2)


def test_shape_measure_helpers():
    radius = pb.geo.inscribed_radius("geom", format="wkt")
    assert str(radius) == "inscribed_radius(geom)"
    assert repr(radius) == 'pb.geo.inscribed_radius("geom", format="wkt")'
    assert repr(pb.geo.clearance("geom")) == 'pb.geo.clearance("geom")'
    assert radius != pb.geo.clearance("geom", format="wkt")
    assert pickle.loads(pickle.dumps(radius)) == radius
    with pytest.raises(ValueError, match="format="):
        pb.geo.clearance("geom", format="geojson")


def test_measure_reports():
    validation = (
        pb.Validate(_shapes("wkt"))
        .col_vals_ge(pb.geo.area("geom", format="wkt"), 1, brief=True)
        .interrogate()
    )
    html = validation.get_tabular_report().as_raw_html()
    assert "area(geom)" in html
    assert "area(geom)" in validation.validation_info[0].autobrief
    assert validation.get_dataframe_report()["columns"].to_list() == ["area(geom)"]
    assert "area(geom)" in validation.get_step_report(i=1).as_raw_html()


# ---------------------------------------------------------------------------
# Serialization of types, CRSs, and measures
# ---------------------------------------------------------------------------


def _types_crs_and_measures():
    return (
        pb.Validate(_shapes("wkt"), tbl_name="shapes")
        .col_vals_geo_type("geom", types="Polygon", format="wkt")
        .col_vals_geo_type("geom", types=["Polygon", "MultiPolygon"], format="wkt", na_pass=True)
        .col_geo_crs_match("geom", crs=4326)
        .col_geo_crs_match("geom", crs="OGC:CRS84", exact=True)
        .col_vals_ge(pb.geo.area("geom", format="wkt"), 1, na_pass=True)
        .col_vals_le(pb.geo.n_points("geom", format="wkt"), 5)
        .col_avg_gt(pb.geo.length("geom", format="wkt"), 1)
    )


def test_types_crs_and_measures_round_trip():
    validation = _types_crs_and_measures()
    tbl = _shapes("wkt")

    code = validation.to_code()
    assert '.col_vals_geo_type(columns="geom", types="Polygon", format="wkt")' in code
    assert 'types=["Polygon", "MultiPolygon"], format="wkt", na_pass=True' in code
    assert '.col_geo_crs_match(columns="geom", crs="EPSG:4326")' in code
    assert 'crs="OGC:CRS84", exact=True' in code
    assert 'columns=pb.geo.area("geom", format="wkt"), value=1, na_pass=True' in code
    namespace = {}
    exec(code.replace("your_data", "data"), {"pb": pb, "data": tbl}, namespace)
    from_code = namespace["validation"].interrogate()

    yaml_str = validation.to_yaml()
    assert 'columns: pb.geo.n_points("geom", format="wkt")' in yaml_str
    # (no `allow_python=True` is needed)
    from_yaml = pb.yaml_interrogate(yaml_str, set_tbl=tbl)

    expected = [_units(validation.interrogate(), i) for i in range(1, 8)]
    assert [_units(from_code, i) for i in range(1, 8)] == expected
    assert [_units(from_yaml, i) for i in range(1, 8)] == expected


def _dims_and_shape_measures():
    return (
        pb.Validate(_shapes("wkt", wkts=DIMS_WKT), tbl_name="shapes")
        .col_vals_geo_type("geom", types="Polygon", dims="xyz", format="wkt")
        .col_vals_geo_type(
            "geom", types=["Polygon", "Point"], dims="xy", format="wkt", na_pass=True
        )
        .col_vals_ge(pb.geo.inscribed_radius("geom", format="wkt"), 0.5, na_pass=True)
        .col_vals_ge(pb.geo.clearance("geom", format="wkt"), 1)
    )


def test_dims_and_shape_measures_round_trip(tmp_path):
    validation = _dims_and_shape_measures()
    tbl = _shapes("wkt", wkts=DIMS_WKT)

    code = validation.to_code()
    assert '.col_vals_geo_type(columns="geom", types="Polygon", dims="xyz", format="wkt")' in code
    assert 'columns=pb.geo.inscribed_radius("geom", format="wkt"), value=0.5' in code
    assert 'columns=pb.geo.clearance("geom", format="wkt"), value=1' in code
    namespace = {}
    exec(code.replace("your_data", "data"), {"pb": pb, "data": tbl}, namespace)
    from_code = namespace["validation"].interrogate()

    yaml_str = validation.to_yaml()
    assert "dims: xyz" in yaml_str
    assert 'columns: pb.geo.inscribed_radius("geom", format="wkt")' in yaml_str
    from_yaml = pb.yaml_interrogate(yaml_str, set_tbl=tbl)

    interrogated = validation.interrogate()
    expected = [_units(interrogated, i) for i in range(1, 5)]
    assert expected == [(2, 6), (3, 5), (8, 0), (5, 3)]
    assert [_units(from_code, i) for i in range(1, 5)] == expected
    assert [_units(from_yaml, i) for i in range(1, 5)] == expected

    pb.write_results(interrogated, "shapes.json", path=tmp_path)
    restored = pb.read_results(tmp_path / "shapes.json")
    assert restored.get_json_report() == interrogated.get_json_report()
    assert restored.validation_info[0].values["dims"] == "xyz"
    assert restored.validation_info[2].column == pb.geo.inscribed_radius("geom", format="wkt")
    assert "(XYZ)" in restored.get_tabular_report().as_raw_html()


def test_dims_and_shape_measures_in_steps_collection():
    steps = (
        pb.Steps()
        .col_vals_geo_type("geom", types="Polygon", dims="xyz", format="wkt")
        .col_vals_ge(pb.geo.clearance("geom", format="wkt"), 1)
    )
    validation = pb.Validate(_shapes("wkt", wkts=DIMS_WKT)).add_steps(steps).interrogate()
    assert [_units(validation, i) for i in (1, 2)] == [(2, 6), (5, 3)]


def test_crs_as_projjson_round_trip(monkeypatch):
    _no_pyproj(monkeypatch)
    projjson = {"type": "GeographicCRS", "name": "Custom"}
    validation = pb.Validate(_shapes("wkb")).col_geo_crs_match("geom", crs=projjson)
    assert validation.validation_info[0].values["crs"] == projjson
    assert 'crs={"type": "GeographicCRS", "name": "Custom"}' in validation.to_code()
    from_yaml = pb.yaml_interrogate(validation.to_yaml(), set_tbl=_shapes("wkb"))
    assert from_yaml.validation_info[0].values["crs"] == projjson


def test_types_crs_and_measures_results_file(tmp_path):
    validation = _types_crs_and_measures().interrogate()
    pb.write_results(validation, "shapes.json", path=tmp_path)
    restored = pb.read_results(tmp_path / "shapes.json")
    assert restored.get_json_report() == validation.get_json_report()
    assert restored.validation_info[4].column == pb.geo.area("geom", format="wkt")
    assert restored.validation_info[1].values["types"] == ["Polygon", "MultiPolygon"]
    assert restored.get_tabular_report() is not None


def test_types_crs_and_measures_in_steps_collection():
    steps = (
        pb.Steps()
        .col_vals_geo_type("geom", types="Polygon", format="wkt")
        .col_geo_crs_match("geom", crs=4326)
        .col_vals_ge(pb.geo.area("geom", format="wkt"), 1)
    )
    validation = pb.Validate(_shapes("wkt")).add_steps(steps).interrogate()
    assert [_units(validation, i) for i in (1, 2, 3)] == [(1, 5), (0, 1), (2, 4)]


# ---------------------------------------------------------------------------
# Step keys and translations
# ---------------------------------------------------------------------------


def _key(validation, i=1):
    from pointblank._step_keys import _step_key

    return _step_key(validation.validation_info[i - 1])


def test_step_keys_of_regions(tmp_path):
    gpd = pytest.importorskip("geopandas")
    square = box(-80, 43, -78, 45)
    zones = gpd.GeoDataFrame(geometry=[square], crs="EPSG:4326")
    regions = ["CA", "ca", "US", [170, 0, -170, 20], (170.0, 0, -170, 20), square, square.wkt]
    regions += [box(-80, 43, -77, 45), zones]
    regions += [["CA"], ["CA", "US"], ("us", "CA", "US")]
    validation = pb.Validate(pl.DataFrame(STORES))
    for region in regions:
        validation = validation.col_vals_geo_in_region(POINT, region=region)
    validation = validation.col_vals_geo_in_region(POINT, region="CA", boundary=False).interrogate()
    n_steps = len(regions) + 1
    keys = [_key(validation, i) for i in range(1, n_steps + 1)]

    # A region has the same key however it's written (a country code in any case, or as a list of
    # one, countries in any order, a bounding box as a list or a tuple, a shapely geometry or its
    # WKT), and different regions have different keys (as does a region whose boundary is left
    # out)
    assert keys[0] == keys[1] == keys[9]
    assert keys[3] == keys[4] and keys[5] == keys[6] and keys[10] == keys[11]
    assert len({keys[0], keys[2], keys[3], keys[5], keys[7], keys[8], keys[10], keys[12]}) == 8
    assert all(key is not None for key in keys)

    # (the keys are the same after a results file is read back)
    pb.write_results(validation, "geo.json", path=tmp_path)
    restored = pb.read_results(tmp_path / "geo.json")
    assert [_key(restored, i) for i in range(1, n_steps + 1)] == keys


def test_step_keys_of_types_and_crs():
    tbl = _shapes("wkt")
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_type("geom", types=["Polygon", "MultiPolygon"], format="wkt")
        .col_vals_geo_type("geom", types=["MultiPolygon", "Polygon"], format="wkt")
        .col_vals_geo_type("geom", types="polygon", format="wkt")
        .col_vals_geo_type("geom", types=["Polygon"], format="wkt")
        .col_geo_crs_match("geom", crs=4326)
        .col_geo_crs_match("geom", crs="EPSG:4326")
        .col_geo_crs_match("geom", crs="EPSG:4326", exact=True)
        .col_geo_crs_match("geom", crs=3857)
    )
    keys = [_key(validation, i) for i in range(1, 9)]
    # The types can be given in any order (and in any case), and a CRS in any form
    assert keys[0] == keys[1] and keys[2] == keys[3] and keys[0] != keys[2]
    assert keys[4] == keys[5] and len({keys[4], keys[6], keys[7]}) == 3


def test_step_keys_of_dims():
    validation = (
        pb.Validate(_shapes("wkt"))
        .col_vals_geo_type("geom", types="Polygon", format="wkt")
        .col_vals_geo_type("geom", types="Polygon", dims=None, format="wkt")
        .col_vals_geo_type("geom", types="Polygon", dims="xy", format="wkt")
        .col_vals_geo_type("geom", types="Polygon", dims="XY", format="wkt")
        .col_vals_geo_type("geom", types="Polygon", dims="xyz", format="wkt")
    )
    keys = [_key(validation, i) for i in range(1, 6)]
    # (a step without `dims=` keeps the key it had before there was a `dims=`, since it isn't in
    # the step's code)
    without = pb.Validate(_shapes("wkt")).col_vals_geo_type("geom", types="Polygon", format="wkt")
    assert "dims" not in without.to_code()
    assert keys[0] == keys[1] and keys[2] == keys[3]
    assert len({keys[0], keys[2], keys[4]}) == 3


GEO_TEXT_KEYS = {
    "col_vals_geo_valid": ["{column_text}"],
    "col_vals_geo_valid_point": ["{column_text}"],
    "col_vals_geo_in_region": ["{column_text}", "{region_text}"],
    "col_vals_geo_in_region_point": ["{column_text}", "{region_text}"],
    "col_vals_geo_type": ["{column_text}", "{types}"],
    "col_geo_crs_match": ["{column_text}", "{crs}"],
    "col_vals_geo_precision": ["{column_text}", "{min_decimals}"],
    "col_vals_geo_not_stacked": ["{column_text}", "{max_rows}"],
    "col_vals_geo_not_stacked_within": ["{column_text}", "{max_rows}", "{within}"],
    "col_vals_geo_not_overlapping": ["{column_text}", "{max_overlap}"],
    "col_vals_geo_coverage": ["{column_text}", "{gap_width}"],
    "col_vals_geo_not_dangling": ["{column_text}", "{tolerance}"],
    "col_vals_geo_noded": ["{column_text}"],
    "col_vals_geo_noded_ends": ["{column_text}"],
}


def test_translations_are_complete():
    from pointblank._constants_translations import EXPECT_FAIL_TEXT, NOTES_TEXT

    languages = set(NOTES_TEXT["step_set_inactive"])
    for name, placeholders in GEO_TEXT_KEYS.items():
        for type_ in ("expectation", "failure"):
            key = f"{name}_{type_}_text"
            assert set(EXPECT_FAIL_TEXT[key]) == languages, key
            for lang, text in EXPECT_FAIL_TEXT[key].items():
                for placeholder in placeholders:
                    assert placeholder in text, (key, lang, placeholder)
                # The templates take no other fields
                text.format(
                    column_text="c",
                    region_text="r",
                    types="t",
                    crs="x",
                    min_decimals=1,
                    max_rows=1,
                    within=0.1,
                    max_overlap=0,
                    gap_width=0,
                    tolerance=0,
                )
    for key in ("geo_inside_text", "geo_strictly_inside_text", "geo_or_text"):
        assert set(EXPECT_FAIL_TEXT[key]) == languages, key
    for key in ("geo_inside_text", "geo_strictly_inside_text"):
        for lang, text in EXPECT_FAIL_TEXT[key].items():
            assert "{region}" in text, (key, lang)
            text.format(region="r")


def _fields(text):
    import string

    return {field for _, field, _, _ in string.Formatter().parse(text) if field}


def test_step_report_translations_are_complete():
    from pointblank._constants_translations import NOTES_TEXT, STEP_REPORT_TEXT

    languages = set(NOTES_TEXT["step_set_inactive"])
    keys = [key for key in STEP_REPORT_TEXT if key.startswith("geo_")]
    assert {
        "geo_has_precision",
        "geo_not_stacked",
        "geo_not_overlapping",
        "geo_coverage",
        "geo_not_dangling",
        "geo_noded",
        "geo_noded_ends",
    } <= set(keys)
    for key in keys:
        assert set(STEP_REPORT_TEXT[key]) == languages, key
        fields = _fields(STEP_REPORT_TEXT[key]["en"])
        for lang, text in STEP_REPORT_TEXT[key].items():
            assert _fields(text) == fields, (key, lang)


def test_note_translations_are_complete():
    from pointblank._constants_translations import NOTES_TEXT, VALIDATION_REPORT_TEXT
    from pointblank._geo_steps import VALID_REASONS
    from pointblank.validate import _NO_CRS_REASONS

    languages = set(NOTES_TEXT["step_set_inactive"])
    keys = [key for key in NOTES_TEXT if key.startswith("geo_note_")]
    for key in keys + ["notes_header", "notes_step"]:
        table = NOTES_TEXT if key in NOTES_TEXT else VALIDATION_REPORT_TEXT
        assert set(table[key]) == languages, key
        # (every translation takes the fields of the English text, and no others)
        fields = _fields(table[key]["en"])
        for lang, text in table[key].items():
            assert _fields(text) == fields, (key, lang)
    # The labels of the reasons, the columns with no CRS, and the polygons left out of a region
    names = (
        [f"reason_{code}" for code in VALID_REASONS]
        + [f"no_crs_{missing}" for missing in _NO_CRS_REASONS]
        + [f"excluded_{reason}" for reason in ("empty", "not_polygonal", "invalid")]
    )
    for name in names:
        assert f"geo_note_{name}" in keys, name


def test_briefs_in_other_languages():
    validation = (
        pb.Validate(pl.DataFrame(STORES), lang="fr")
        .col_vals_geo_valid(POINT)
        .col_vals_geo_in_region(POINT, region="CA", boundary=False, brief=True)
        .col_vals_geo_valid("store", format="wkt")
        .col_vals_geo_type("store", types=["Polygon", "MultiPolygon"], format="wkt")
        .col_geo_crs_match("store", crs=4326)
        .interrogate()
    )
    assert [info.autobrief for info in validation.validation_info] == [
        "On s'attend à ce que chaque point (`lon`, `lat`) soit valide.",
        "On s'attend à ce que chaque point (`lon`, `lat`) soit strictement à l'intérieur de CA.",
        "On s'attend à ce que chaque géométrie de `store` soit valide.",
        "On s'attend à ce que chaque géométrie de `store` soit de type Polygon ou MultiPolygon.",
        "On s'attend à ce que le système de coordonnées de `store` soit EPSG:4326.",
    ]
    assert "strictement à l'intérieur de CA" in validation.get_tabular_report().as_raw_html()
    ja = (
        pb.Validate(pl.DataFrame(STORES), lang="ja")
        .col_vals_geo_in_region(POINT, region="CA")
        .interrogate()
    )
    assert ja.validation_info[0].autobrief == "各点(`lon`, `lat`)がCAの内側にあることを期待します。"


@pytest.mark.parametrize("lang, label", [("en", "CA, US or MX"), ("de", "CA, US oder MX")])
def test_region_of_several_countries_in_other_languages(lang, label):
    validation = (
        pb.Validate(pl.DataFrame(STORES), lang=lang)
        .col_vals_geo_in_region(POINT, region=["CA", "US", "MX"])
        .interrogate()
    )
    # (in the VALUES cell of the report, the brief, and the step report)
    assert label in validation.get_tabular_report().as_raw_html()
    assert label in validation.validation_info[0].autobrief
    assert label in validation.get_step_report(i=1).as_raw_html()


def test_notes_in_other_languages():
    parcels = pl.DataFrame({"geom": PARCELS_WKT})
    validation = (
        pb.Validate(pl.DataFrame(STORES), lang="fr")
        .col_vals_geo_valid(POINT)
        .col_vals_geo_in_region(POINT, region=["CA", "US"])
        .col_vals_geo_valid("geom", format="wkt", pre=lambda _: parcels)
        .col_vals_geo_type("geom", types="Polygon", format="wkt", pre=lambda _: parcels)
        .col_geo_crs_match("geom", crs=4326, pre=lambda _: parcels)
        .col_vals_ge(pb.geo.area("geom", format="wkt"), 0, pre=lambda _: parcels)
        .col_vals_ge(pb.geo.length("geom", format="wkt", geodesic=True), 0, pre=lambda _: parcels)
        .interrogate()
    )
    missing = "Lignes avec une valeur manquante : 1 (en échec)."
    assert _note(validation, "geo_valid", 1) == (
        "Lignes non valides : 2 (hors limites (`out_of_range`): 1; en (0, 0) (`null_island`): 1). "
        f"La raison pour chaque ligne figure dans la colonne `pb_reason_`. {missing}"
    )
    assert _note(validation, "geo_in_region", 2) == (
        "Points à l'extérieur de la région : 3. Parmi eux, points à l'intérieur de la région avec "
        f"la latitude et la longitude interverties : 1. {missing}"
    )
    # (the kinds of invalid geometries and the names of the types stay in English)
    assert _note(validation, "geo_valid", 3).startswith(
        "Lignes non valides : 3 (non valide (`invalid`): 1 (self-intersection: 1); "
        "vide (`empty`): 1; en (0, 0) (`null_island`): 1)."
    )
    assert _note(validation, "geo_type", 4) == (
        "Géométries d'un autre type : 1 (Point: 1). Lignes avec une géométrie vide : 1 (en échec). "
        f"{missing}"
    )
    assert _note(validation, "geo_crs_match", 5) == (
        "`geom` n'a pas de système de coordonnées (c'est une colonne de texte) ; il ne correspond "
        "donc pas à EPSG:4326."
    )
    assert _note(validation, "geo_measure", 6) == (
        "Géométries de `geom` sans valeur de `pb.geo.area()` (en échec) : vide: 1. Géométries non "
        "valides de `geom`, dont la surface peut être fausse (vérifiez-les avec "
        "`col_vals_geo_valid()`) : 1."
    )
    assert _note(validation, "geo_measure", 7).endswith(
        "Les longueurs géodésiques sont en mètres, `geom` étant considéré en longitude et "
        "latitude sur le WGS 84, car il n'a pas de système de coordonnées."
    )
    # The report's notes have a header and step labels in the language too
    html = validation.get_tabular_report().as_raw_html()
    assert "<strong>Notes</strong>" in html and "Étape 2" in html
    assert "Step 2" not in html


def test_dims_and_shape_measure_notes_in_other_languages():
    tbl = pl.DataFrame({"geom": DIMS_WKT})
    points = pl.DataFrame({"geom": ["POINT (1 2)", "POLYGON ((0 0, 1 0, 1 1, 0 0))"]})
    validation = (
        pb.Validate(tbl, lang="fr")
        .col_vals_geo_type("geom", types="Polygon", format="wkt", dims="xyz")
        .col_vals_geo_type("geom", types="Polygon", format="wkt", pre=lambda t: t.head(2))
        .col_vals_gt(pb.geo.inscribed_radius("geom", format="wkt"), 0)
        .col_vals_gt(pb.geo.clearance("geom", format="wkt"), 0, pre=lambda _: points)
        .interrogate()
    )
    assert _note(validation, "geo_type", 1) == (
        "Géométries d'un autre type : 1 (Point: 1). Géométries de ces types avec d'autres "
        "dimensions que XYZ : 3 (XY: 1; XYM: 1; XYZM: 1). Lignes avec une géométrie vide : 1 "
        "(en échec). Lignes avec une valeur manquante : 1 (en échec)."
    )
    assert _note(validation, "geo_type", 2) == (
        "Chaque géométrie est de l'un des types. Géométries avec des valeurs Z toutes nulles : 1. "
        'Il peut s\'agir de géométries 2D écrites en 3D : `dims="xy"` les ferait échouer, et un '
        "`force_2d()` (de GeoPandas ou de shapely) dans `pre=` supprimerait le Z."
    )
    assert _note(validation, "geo_measure", 3) == (
        "Géométries de `geom` sans valeur de `pb.geo.inscribed_radius()` (en échec) : vide: 1; "
        "pas un polygone: 1."
    )
    assert _note(validation, "geo_measure", 4) == (
        "Géométries de `geom` sans valeur de `pb.geo.clearance()` (en échec) : un seul point: 1."
    )


def test_notes_in_other_languages_format_counts_for_the_locale():
    tbl = pl.DataFrame({"lon": [None] * 1234 + [2.35], "lat": [10.0] * 1234 + [48.86]})
    validation = (
        pb.Validate(tbl, lang="de")
        .col_vals_geo_in_region(POINT, region="CA", na_pass=True)
        .interrogate()
    )
    assert _note(validation, "geo_in_region") == (
        "Punkte außerhalb der Region: 1. "
        "Zeilen mit einem fehlenden Wert: 1.234 (bestanden mit `na_pass=True`)."
    )
    html = validation.get_tabular_report().as_raw_html()
    assert "<strong>Hinweise</strong>" in html and "Schritt 1" in html
    # (Japanese puts no space between sentences)
    ja = pb.Validate(tbl, lang="ja").col_vals_geo_in_region(POINT, region="CA").interrogate()
    assert _note(ja, "geo_in_region") == "領域外の点: 1。欠損値のある行: 1,234（不合格）。"


def test_crs_notes_in_other_languages():
    from pointblank.validate import _GeoNoteText, _geo_crs_note_text

    t = _GeoNoteText("fr")
    crs = {"expected": "EPSG:4326", "actual": "OGC:CRS84"}
    assert _geo_crs_note_text({**crs, "passed": True, "source": "crs_of"}, "geom", t) == (
        "Le système de coordonnées de `geom` est OGC:CRS84, qui correspond à EPSG:4326. "
        "Il a été obtenu avec `crs_of()`."
    )
    assert _geo_crs_note_text({**crs, "loose": True}, "geom", t).startswith(
        "Le système de coordonnées de `geom` est OGC:CRS84, qui ne correspond à EPSG:4326 qu'avec "
        "`exact=False`"
    )
    assert _geo_crs_note_text(crs, "geom", t) == (
        "Le système de coordonnées de `geom` est OGC:CRS84, et non EPSG:4326."
    )
    assert "(sa table geometry_columns n'en donne pas)" in _geo_crs_note_text(
        {"expected": "EPSG:4326", "actual": None, "missing": "geometry_columns"}, "geom", t
    )
    mixed = {**crs, "mixed": ["EPSG:4326", "EPSG:3857"]}
    assert "(EPSG:4326, EPSG:3857)" in _geo_crs_note_text(mixed, "geom", t)


# ---------------------------------------------------------------------------
# Every kind of table
# ---------------------------------------------------------------------------

POLARS_2 = int(pl.__version__.split(".")[0]) >= 2

# Each kind of `_shapes()`, and also a lazy table of WKB, a Polars column of the `geoarrow.wkb`
# extension type, and a PostGIS column of geometries with an SRID
EVERY_KIND = SHAPE_KINDS + ["wkb-lazy", "polars-ext", "postgis-4326"]


def _shapes_of_every_kind(kind):
    if kind == "wkb-lazy":
        return _shapes("wkb").lazy()
    if kind == "polars-ext":
        if not POLARS_2:
            pytest.skip("Polars reads the `geoarrow.wkb` extension type only from version 2")
        import io

        buffer = io.BytesIO()
        _shapes("geopandas", crs="EPSG:4326").to_parquet(buffer)
        buffer.seek(0)
        return pl.read_parquet(buffer)
    if kind == "postgis-4326":
        return _shapes("postgis", crs=4326)
    return _shapes(kind)


def _first_rows(tbl, n):
    if isinstance(tbl, (pl.DataFrame, pl.LazyFrame)):
        return tbl.head(n)
    if isinstance(tbl, pd.DataFrame):
        return tbl.iloc[:n]
    if type(tbl).__module__.startswith("pyarrow"):
        return tbl.slice(0, n)
    return tbl.limit(n)


def _every_step(validation, format):
    return (
        validation.col_vals_geo_valid("geom", format=format)
        .col_vals_geo_valid("geom", format=format, na_pass=True)
        .col_vals_geo_in_region("geom", region=(0, 0, 5, 5), format=format)
        .col_vals_geo_in_region("geom", region=(0, 0, 5, 5), format=format, na_pass=True)
        .col_vals_geo_type("geom", types=["Polygon", "MultiPolygon"], format=format)
        .col_vals_geo_type("geom", types=["Polygon", "MultiPolygon"], format=format, na_pass=True)
        .col_vals_lt(pb.geo.area("geom", format=format), 3, na_pass=True)
        .col_vals_geo_precision("geom", min_decimals=1, format=format)
        .col_vals_geo_not_stacked("geom", format=format, na_pass=True)
        .col_vals_geo_not_overlapping("geom", format=format)
        .col_vals_geo_coverage("geom", format=format)
        .col_vals_geo_not_dangling("geom", tolerance=0.5, format=format)
        .col_vals_geo_noded("geom", format=format)
    )


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_every_kind_of_table(kind):
    validation = _every_step(pb.Validate(_shapes_of_every_kind(kind)), _format(kind))
    validation = validation.interrogate()
    assert [_units(validation, i) for i in range(1, 14)] == [
        (4, 2),
        (5, 1),
        (3, 3),
        (5, 1),
        (2, 4),
        (4, 2),
        (5, 1),
        (0, 6),
        (6, 0),
        (2, 4),
        (2, 4),
        (1, 5),
        (1, 5),
    ]
    assert not any(info.eval_error for info in validation.validation_info)


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_every_kind_of_table_in_segments(kind):
    format = _format(kind)
    validation = (
        pb.Validate(_shapes_of_every_kind(kind))
        .col_vals_geo_type("geom", types="Polygon", format=format, segments=("id", [0, 1]))
        .col_vals_geo_precision("geom", min_decimals=1, format=format, segments=("id", [0, 1]))
        .col_vals_geo_not_stacked("geom", format=format, segments=("id", [0, 1]))
        .col_vals_geo_not_overlapping("geom", format=format, segments=("id", [0, 1]))
        .col_vals_geo_coverage("geom", format=format, segments=("id", [0, 1]))
        .col_vals_geo_not_dangling("geom", tolerance=0.5, format=format, segments=("id", [0, 1]))
        .col_vals_geo_noded("geom", format=format, segments=("id", [0, 1]))
        .interrogate()
    )
    assert [_units(validation, i) for i in range(1, 15)] == [
        (1, 0),
        (0, 1),
        (0, 1),
        (0, 1),
        (1, 0),
        (1, 0),
        (1, 0),
        (1, 0),
        (1, 0),
        (1, 0),
        (0, 1),
        (0, 1),
        (0, 1),
        (0, 1),
    ]


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_every_kind_of_empty_table(kind):
    # The steps of an empty table are like those of other methods
    tbl = _first_rows(_shapes_of_every_kind(kind), 0)
    validation = _every_step(pb.Validate(tbl).col_vals_not_null("id"), _format(kind))
    validation = validation.interrogate()
    expected = validation.validation_info[0]
    assert expected.n == 0
    for info in validation.validation_info[1:]:
        assert (info.n, info.eval_error) == (expected.n, expected.eval_error)


@pytest.mark.parametrize("format", ["wkb", "wkt", None])
@pytest.mark.parametrize("n", [0, 2])
def test_pandas_column_with_no_values(format, n):
    # A pandas `object` column with no values (or no rows) could hold any kind of geometry
    tbl = pd.DataFrame({"id": list(range(n)), "geom": pd.Series([None] * n, dtype=object)})
    validation = _every_step(pb.Validate(tbl).col_vals_not_null("id"), format).interrogate()
    if n == 0:
        expected = validation.validation_info[0]
        for info in validation.validation_info[1:]:
            assert (info.n, info.eval_error) == (expected.n, expected.eval_error)
        return
    assert [_units(validation, i) for i in range(2, 15)] == [
        (0, 2),
        (2, 0),
        (0, 2),
        (2, 0),
        (0, 2),
        (2, 0),
        (2, 0),
        (0, 2),
        (2, 0),
        (0, 2),
        (0, 2),
        (0, 2),
        (0, 2),
    ]
    assert not any(info.eval_error for info in validation.validation_info)


@pytest.mark.parametrize("kind", ["postgis", "postgis-4326", "postgis-geography"])
def test_postgis_geometries_in_extracts_and_reports(kind):
    import narwhals as nw

    validation = (
        pb.Validate(_shapes_of_every_kind(kind)).col_vals_geo_type("geom", types="Point")
    ).interrogate()

    # The failing rows have their geometries as (extended) WKB, which shapely decodes
    extract = nw.from_native(validation.get_data_extracts(i=1, frame=True)).sort("id")
    found = [None if v is None else shapely.from_wkb(v).wkt for v in extract["geom"].to_list()]
    expected = [None if w is None else shapely.from_wkt(w).wkt for w in SHAPES_WKT]
    assert found == [wkt for wkt in expected if wkt != "POINT (3 4)"]

    validation.get_tabular_report().as_raw_html()
    assert "LINESTRING" in validation.get_step_report(i=1).as_raw_html()


# ---------------------------------------------------------------------------
# GeoPolars' native types
# ---------------------------------------------------------------------------

# The stores as points, and the parcels that are polygons
NATIVE_WKT = {
    "points": [
        None if lon is None else f"POINT ({lon} {lat})"
        for lon, lat in zip(STORES["lon"], STORES["lat"])
    ],
    "polygons": [wkt for wkt in PARCELS_WKT if wkt is None or wkt.startswith("POLYGON")],
}


def _native_steps(validation):
    return (
        validation.col_vals_geo_valid("geom")
        .col_vals_geo_valid("geom", na_pass=True)
        .col_vals_geo_in_region("geom", region="CA")
        .col_vals_geo_in_region("geom", region=(-130, 40, 0.9, 50), na_pass=True)
        .col_vals_geo_type("geom", types="Point")
        .col_geo_crs_match("geom", crs=4326)
        .col_vals_lt(pb.geo.x("geom"), 0)
        .col_vals_gt(pb.geo.area("geom"), 0, na_pass=True)
        .col_vals_eq(pb.geo.n_points("geom"), 1)
        .col_vals_geo_not_overlapping("geom")
        .col_vals_geo_coverage("geom")
        .col_vals_geo_not_dangling("geom", tolerance=0.5)
        .col_vals_geo_noded("geom")
        .rows_distinct(columns_subset=["geom"])
        .col_vals_gt("id", 2, segments="id")
    )


def _native_table(shape, lazy=False):
    gp = pytest.importorskip("geopolars")
    dtype = gp.PointXY() if shape == "points" else gp.PolygonXY()
    tbl = pl.DataFrame({"id": list(range(len(NATIVE_WKT[shape]))), "geom": NATIVE_WKT[shape]})
    tbl = tbl.with_columns(gp.from_wkt(pl.col("geom"), dtype=dtype))
    if shape == "points":
        tbl = tbl.with_columns(gp.set_crs("geom", "EPSG:4326"))
    return tbl.lazy() if lazy else tbl


def _results(validation):
    return [
        (info.n_passed, info.n_failed, info.eval_error, (info.notes or {}).get("eval_error"))
        for info in validation.validation_info
    ]


@pytest.mark.skipif(not POLARS_2, reason="GeoPolars needs Polars 2")
@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("shape", ["points", "polygons"])
def test_geopolars_native_types(shape, lazy):
    gpd = pytest.importorskip("geopandas")
    tbl = _native_table(shape, lazy=lazy)
    geometries = [None if wkt is None else shapely.from_wkt(wkt) for wkt in NATIVE_WKT[shape]]
    crs = "EPSG:4326" if shape == "points" else None
    reference = gpd.GeoDataFrame(
        {"id": list(range(len(geometries)))}, geometry=geometries, crs=crs
    ).rename_geometry("geom")

    # The steps give what they give for the same geometries in a GeoDataFrame
    validation = _native_steps(pb.Validate(tbl)).interrogate()
    assert _results(validation) == _results(_native_steps(pb.Validate(reference)).interrogate())
    assert not any(info.eval_error for info in validation.validation_info)

    # The column is a geometry column, with its CRS
    label = "geometry[EPSG:4326]" if shape == "points" else "geometry"
    assert dict(pb.Schema(tbl=tbl).columns)["geom"] == label


@pytest.mark.skipif(not POLARS_2, reason="GeoPolars needs Polars 2")
@pytest.mark.parametrize("lazy", [False, True])
def test_geopolars_native_types_in_extracts_and_reports(lazy):
    tbl = _native_table("points", lazy=lazy)
    dtype = tbl.collect_schema()["geom"]
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_in_region("geom", region="CA")
        .rows_distinct(columns_subset=["geom"])
        .interrogate()
    )

    # The rows given back keep the native type (and its CRS)
    extract = validation.get_data_extracts(i=1, frame=True)
    assert extract.schema["geom"] == dtype
    assert extract["id"].to_list() == [3, 4, 5, 6]
    for passed in (True, False):
        sundered = validation.get_sundered_data(type="pass" if passed else "fail")
        sundered = sundered.collect() if lazy else sundered
        assert sundered.schema["geom"] == dtype

    # Tables show the geometries as WKT
    assert "POINT (-79.38 43.65)" in pb.preview(tbl).as_raw_html()
    assert "POINT (49.28 -123.12)" in validation.get_step_report(i=1).as_raw_html()
    validation.get_tabular_report().as_raw_html()
    pb.missing_vals_tbl(tbl).as_raw_html()


@pytest.mark.skipif(not POLARS_2, reason="GeoPolars needs Polars 2")
@pytest.mark.parametrize("shape", ["points", "polygons"])
def test_geopolars_native_types_in_a_data_scan(shape):
    from pointblank.scan_profile import _GeometryProfile

    scan = pb.DataScan(_native_table(shape))
    assert scan.profile.skipped_columns == {}
    profile = scan.profile.column_profiles[1]
    assert profile.coltype == ("PointXY" if shape == "points" else "PolygonXY")
    stats = {s.name: s.val for s in profile.statistics}
    wkts = NATIVE_WKT[shape]
    assert stats["n_missing"] == sum(wkt is None for wkt in wkts)
    assert sum(stats["freqs"].values()) == sum(wkt is not None for wkt in wkts)
    assert stats["crs"] == ("EPSG:4326" if shape == "points" else None)
    restored = pb.DataScan.from_json(scan.to_json())
    assert isinstance(restored.profile.column_profiles[1], _GeometryProfile)
    restored.get_tabular_report().as_raw_html()


@pytest.mark.parametrize("kind", [kind for kind in EVERY_KIND if kind != "wkt"])
def test_data_scan_of_geometries_of_every_kind(kind):
    # A geometry column of every kind has the statistics of the same geometries in a GeoDataFrame
    def stats(tbl):
        scan = pb.DataScan(tbl)
        assert scan.profile.skipped_columns == {}
        profile = next(prof for prof in scan.profile.column_profiles if prof.colname == "geom")
        return {s.name: s.val for s in profile.statistics if s.name != "crs"}

    found, expected = stats(_shapes_of_every_kind(kind)), stats(_shapes("geopandas"))
    assert found.pop("freqs") == expected.pop("freqs")
    assert found == pytest.approx(expected)


# Columns of pandas' nullable and PyArrow-backed types (as `dtype_backend="pyarrow"` gives), whose
# missing values are `pd.NA`, and a PyArrow dictionary (categorical) column
NULLABLE_KINDS = [
    "string[python]",
    "string[pyarrow]",
    "arrow-string",
    "arrow-large_string",
    "arrow-binary",
    "arrow-large_binary",
    "pyarrow-dictionary",
]


def _nullable_shapes(kind):
    pa = pytest.importorskip("pyarrow")
    ids = list(range(len(SHAPES_WKT)))
    if kind == "pyarrow-dictionary":
        return pa.table({"id": ids, "geom": pa.array(SHAPES_WKT).dictionary_encode()})
    if kind.startswith("string"):
        return pd.DataFrame({"id": ids, "geom": pd.array(SHAPES_WKT, dtype=kind)})
    arrow_type = getattr(pa, kind.removeprefix("arrow-"))()
    values = SHAPES_WKT
    if pa.types.is_binary(arrow_type) or pa.types.is_large_binary(arrow_type):
        values = [None if wkt is None else shapely.to_wkb(shapely.from_wkt(wkt)) for wkt in values]
    return pd.DataFrame({"id": ids, "geom": pd.array(values, dtype=pd.ArrowDtype(arrow_type))})


def _with_notes(validation):
    return [
        (info.n_passed, info.n_failed, info.eval_error, info.notes)
        for info in validation.validation_info
    ]


@pytest.mark.parametrize("kind", NULLABLE_KINDS)
def test_nullable_and_arrow_backed_columns(kind):
    tbl = _nullable_shapes(kind)
    format = None if kind.endswith("binary") else "wkt"

    # The steps (and their notes) are what they are for the same geometries in a Polars column
    validation = _every_step(pb.Validate(tbl), format).interrogate()
    reference = _every_step(pb.Validate(_shapes("wkt")), "wkt").interrogate()
    assert _with_notes(validation) == _with_notes(reference)

    # Tables show the geometries as WKT
    assert "POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))" in pb.preview(tbl).as_raw_html()
    report = validation.get_step_report(i=3).as_raw_html()
    assert "MULTIPOLYGON (((5 5, 6 5, 6 6, 5 5))" in report


@pytest.mark.parametrize("kind", NULLABLE_KINDS[:-1])
def test_nullable_column_with_a_missing_first_value(kind):
    # (the kind of geometry in a pandas column is found from its first value that isn't missing)
    tbl = _nullable_shapes(kind).iloc[[4, 0, 2]]
    format = None if kind.endswith("binary") else "wkt"
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_valid("geom", format=format)
        .col_vals_geo_type("geom", types="Polygon", format=format, na_pass=True)
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2)] == [(2, 1), (2, 1)]
    assert _note(validation, "geo_valid", 1) == (
        "Every geometry is valid. 1 row had a missing value and failed."
    )
    extract = validation.get_data_extracts(i=1, frame=True)
    assert extract["pb_reason_"].to_list() == ["missing"]


@pytest.mark.parametrize("dtype", ["Float64", "Int64", "float64[pyarrow]"])
@pytest.mark.parametrize(
    "region", ["CA", (-80, 43, -78, 45), "POLYGON ((-80 43, -78 43, -78 45, -80 45, -80 43))"]
)
def test_points_of_nullable_columns(dtype, region):
    # A missing coordinate in a nullable column is `pd.NA` (the points are near Toronto, in Paris,
    # and missing)
    lon = [-79, 2, None] if dtype == "Int64" else [-79.38, 2.35, None]
    tbl = pd.DataFrame({"lon": lon, "lat": [44, 49, 44]}).astype(dtype)
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_valid(POINT)
        .col_vals_geo_in_region(POINT, region=region)
        .col_vals_geo_in_region(POINT, region=region, na_pass=True)
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2, 3)] == [(2, 1), (1, 2), (2, 1)]
    assert not any(info.eval_error for info in validation.validation_info)


@pytest.mark.parametrize(
    "step",
    [
        lambda v: v.col_vals_gt(POINT, 0),
        lambda v: v.col_vals_not_null(["store", POINT]),
        lambda v: v.col_exists(POINT),
        lambda v: v.col_pct_null(POINT, p=0),
        lambda v: v.col_sum_gt(POINT, 0),
        lambda v: v.col_vals_increasing(POINT),
        lambda v: v.col_vals_decreasing(POINT),
        lambda v: v.col_vals_not_outlier(POINT),
        lambda v: v.tbl_match(pl.DataFrame(STORES), keys=POINT),
    ],
)
def test_point_in_other_steps_is_an_error(step):
    with pytest.raises(ValueError, match=r"can only be used in the geospatial validation methods"):
        step(pb.Validate(pl.DataFrame(STORES)))


@pytest.mark.parametrize(
    "step",
    [
        lambda v: v.rows_distinct(columns_subset=POINT),
        lambda v: v.rows_complete(columns_subset=["store", POINT]),
        lambda v: v.rows_distinct(columns_subset=[pb.geo.x("geom", format="wkt")]),
        lambda v: v.col_vals_in_table(POINT, ref_table=pl.DataFrame(STORES), ref_column="store"),
        lambda v: v.col_vals_in_table(
            pb.geo.area("geom", format="wkt"), ref_table=pl.DataFrame(STORES), ref_column="store"
        ),
    ],
)
def test_point_or_measure_for_names_of_columns_is_an_error(step):
    with pytest.raises(ValueError, match=r"a `pb.geo` measure .* or `pb.geo.point\(\)`"):
        step(pb.Validate(pl.DataFrame(STORES)))


# ---------------------------------------------------------------------------
# Notes, step reports, and badges
# ---------------------------------------------------------------------------


def test_points_inside_only_within_the_margin_of_a_country():
    # (a point just south of the 49th parallel is in the US, but within the margin around Canada)
    tbl = pl.DataFrame({"lon": [-100.0, -100.0, -100.0, 10.0], "lat": [55.0, 48.98, 48.97, 10.0]})
    validation = pb.Validate(tbl).col_vals_geo_in_region(POINT, region="CA").interrogate()
    assert _units(validation) == (3, 1)
    assert _note(validation, "geo_in_region") == (
        "1 point is outside the region. 2 points passed only within the margin of about 5 km "
        "around the simplified country boundaries."
    )
    validation = (
        pb.Validate(tbl, lang="de").col_vals_geo_in_region(POINT, region="CA").interrogate()
    )
    assert _note(validation, "geo_in_region").endswith(
        "Punkte, die nur in der Toleranzzone von etwa 5 km um die vereinfachten Landesgrenzen "
        "innerhalb der Region liegen: 2."
    )


def test_notes_for_one_row():
    tbl = pl.DataFrame({"geom": ["POINT (1 2)", "POINT EMPTY", None]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_in_region("geom", region=SITES_REGION, format="wkt")
        .col_vals_geo_type("geom", types="Point", format="wkt")
        .interrogate()
    )
    assert _note(validation, "geo_in_region", 1) == (
        "No geometry is outside the region. 1 row had an empty geometry; like missing values, it "
        "failed. 1 row had a missing value and failed."
    )
    assert _note(validation, "geo_type", 2) == (
        "No geometry has another type. 1 row had an empty geometry; like missing values, it "
        "failed. 1 row had a missing value and failed."
    )


def test_reasons_of_failing_rows_in_a_region():
    tbl = pl.DataFrame({"geom": ["POINT (0.5 1)", "POINT (9 9)", "POINT EMPTY", None]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_in_region("geom", region=SITES_REGION, format="wkt")
        .interrogate()
    )
    extract = validation.get_data_extracts(i=1, frame=True)
    assert extract["pb_reason_"].to_list() == ["outside", "empty", "missing"]


def test_measure_note_for_invalid_geometries():
    tbl = pl.DataFrame({"geom": [PARCELS_WKT[1], "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"]})
    validation = pb.Validate(tbl).col_vals_ge(pb.geo.area("geom", format="wkt"), 0).interrogate()
    assert _note(validation, "geo_measure").endswith(
        "1 geometry of `geom` is invalid, so its area may be wrong: check it with "
        "`col_vals_geo_valid()`."
    )


@pytest.mark.parametrize(
    "value, text",
    [
        (None, "None"),
        (float("nan"), "None"),
        (0, "0"),
        (0.0, "0"),
        (12345, "12,345"),
        (0.5, "0.5"),
        (-0.00012, "-0.00012"),
        (1.0, "1"),
        (1234.5, "1,234.5"),
        (2.74e-11, "2.74×10⁻¹¹"),
        (1e16, "1×10¹⁶"),
    ],
)
def test_measure_cell_text(value, text):
    from pointblank.validate import _measure_cell_text

    assert _measure_cell_text(value) == text


def test_measure_step_report_highlights_the_measure():
    tbl = pl.DataFrame(
        {
            "geom": [
                "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))",
                None,
                "POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))",
            ]
        }
    )
    validation = pb.Validate(tbl).col_vals_le(pb.geo.area("geom", format="wkt"), 2).interrogate()
    html = validation.get_step_report(i=1).as_raw_html()
    assert "area(geom)" in html
    # (the measure and its column are highlighted, and a missing measure is shown as None)
    assert html.count("FFC1C1") == 2
    assert ">None<" in html
    assert ">nan<" not in html.lower()


def test_crs_step_report_names_the_crs_and_why_there_is_none():
    pytest.importorskip("pyproj")
    gpd = pytest.importorskip("geopandas")
    shapes = gpd.GeoDataFrame(geometry=[Point(1, 2)], crs=4326)
    validation = pb.Validate(shapes).col_geo_crs_match("geometry", crs=4326).interrogate()
    assert "EPSG:4326 (WGS 84)" in validation.get_step_report(i=1).as_raw_html()

    tbl = pl.DataFrame({"geom": ["POINT (1 2)"]})
    validation = pb.Validate(tbl).col_geo_crs_match("geom", crs=4326).interrogate()
    html = validation.get_step_report(i=1).as_raw_html()
    assert "— (it's a column of text)" in html
    assert "EPSG:4326 (WGS 84)" in html


def test_crs_names_dont_repeat_the_code():
    pytest.importorskip("pyproj")
    from pointblank._geo import crs_with_name

    # (pyproj names OGC:CRS84 `WGS 84 (CRS84)`)
    assert crs_with_name("OGC:CRS84") == "OGC:CRS84 (WGS 84)"
    assert crs_with_name("EPSG:3857") == "EPSG:3857 (WGS 84 / Pseudo-Mercator)"
    assert crs_with_name("not a crs") == "not a crs"


def test_step_report_numbers_follow_the_locale():
    tbl = pl.DataFrame({"geom": ["POINT (1 2)"] * 12345})
    validation = (
        pb.Validate(tbl, locale="fr").col_vals_geo_valid("geom", format="wkt").interrogate()
    )
    html = validation.get_step_report(i=1).as_raw_html()
    assert "12 345" in html or "12 345" in html or "12 345" in html
    assert "12,345" not in html


def test_duckdb_geometry_is_labeled_in_the_step_report():
    tbl = _geometry_table("duckdb", "bowtie", ["POLYGON ((0 0, 1 1, 1 0, 0 1, 0 0))"])
    validation = pb.Validate(tbl).col_vals_geo_valid("geom").interrogate()
    html = validation.get_step_report(i=1).as_raw_html()
    assert ">geometry<" in html
    assert "Binary" not in html
    reasons = validation.get_data_extracts(i=1, frame=True)["pb_reason_"].to_list()
    assert reasons == ["invalid: self-intersection at (0.5, 0.5)"]


@pytest.mark.parametrize("kind", ["polars", "pyarrow"])
def test_wkb_column_is_labeled_in_the_step_report_of_a_step_that_reads_it(kind):
    wkbs = [shapely.from_wkt(wkt).wkb for wkt in ("POINT (0 0)", PARCELS_WKT[1])]
    tbl = pl.DataFrame({"geom": wkbs, "blob": [b"x", b"y"]})
    validation = (
        pb.Validate(tbl if kind == "polars" else tbl.to_arrow())
        .col_vals_geo_valid("geom")
        .col_vals_geo_type("geom", types=["Point", "Polygon"])
        .col_vals_le(pb.geo.area("geom"), 10)
        .col_vals_not_null("geom")
        .interrogate()
    )
    assert [info.all_passed for info in validation.validation_info] == [False, True, True, True]

    # (in the extract of a failing step and the preview of a passing one; a `Binary` column that
    # a step didn't read as geometries may not be WKB, and is shown as it is)
    for i in (1, 2, 3):
        html = validation.get_step_report(i=i).as_raw_html()
        assert html.count(">geometry<") == 1 and html.count(">Binary<") == 1
    assert ">geometry<" not in validation.get_step_report(i=4).as_raw_html()


def test_json_report_has_the_notes_and_the_briefs():
    validation = pb.Validate(pl.DataFrame(STORES)).col_vals_geo_in_region(
        POINT, region="CA", brief="Check: {auto}"
    )
    brief = "Check: Expect that each point (`lon`, `lat`) is inside CA."
    (before,) = json.loads(validation.get_json_report())
    assert before["brief"] == brief and before["notes"] is None
    (after,) = json.loads(validation.interrogate().get_json_report())
    assert after["brief"] == brief
    assert after["notes"] == {"geo_in_region": _note(validation, "geo_in_region")}


def test_yaml_of_a_table_from_a_file_names_the_file(tmp_path):
    path = tmp_path / "stores.csv"
    pl.DataFrame(STORES).write_csv(path)
    validation = pb.Validate(str(path)).col_vals_geo_valid(POINT).interrogate()
    yaml_str = validation.to_yaml()
    assert f"tbl: {path}" in yaml_str
    from_yaml = pb.yaml_interrogate(yaml_str)
    assert from_yaml.validation_info[0].n == validation.validation_info[0].n
    assert from_yaml.to_yaml() == yaml_str


def test_badges_of_geopandas_and_geopolars_tables(monkeypatch):
    from pointblank import _geo
    from pointblank._utils import _badge_tbl_type

    gpd = pytest.importorskip("geopandas")
    shapes = gpd.GeoDataFrame({"a": [1]}, geometry=[Point(0, 0)])
    assert _badge_tbl_type(shapes, "pandas") == "geopandas"
    assert _badge_tbl_type(pd.DataFrame({"a": [1]}), "pandas") == "pandas"
    assert "GeoPandas" in pb.preview(shapes).as_raw_html()
    report = pb.Validate(shapes).col_vals_geo_valid("geometry").interrogate()
    assert "GeoPandas" in report.get_tabular_report().as_raw_html()

    # (a Polars table is a GeoPolars one when a column has a GeoArrow extension type)
    tbl = pl.DataFrame({"geom": [b"\x01"]})
    assert _badge_tbl_type(tbl, "polars") == "polars"
    monkeypatch.setattr(
        _geo, "_polars_extension_name", lambda dtype: "geoarrow.wkb" if dtype == pl.Binary else None
    )
    assert _badge_tbl_type(tbl, "polars") == "geopolars"
    assert _badge_tbl_type(tbl.lazy(), "polars-lazy") == "geopolars-lazy"
    assert "GeoPolars" in pb.preview(tbl).as_raw_html()


def test_column_summary_of_a_geometry_column():
    gpd = pytest.importorskip("geopandas")
    shapes = gpd.GeoDataFrame({"a": [1, 2]}, geometry=[Point(0, 0), Point(1, 1)])
    html = pb.col_summary_tbl(shapes).as_raw_html()
    assert "GeoPandas" in html
    assert ">POINT 2</span>" in html and "UNSUPPORTED TYPE" not in html
    assert ">geometry<" in html


def test_yaml_after_set_tbl_names_the_new_table(tmp_path):
    path, other = tmp_path / "stores.csv", tmp_path / "other.csv"
    pl.DataFrame(STORES).write_csv(path)
    pl.DataFrame(STORES).write_csv(other)
    validation = pb.Validate(str(path)).col_vals_geo_valid(POINT)
    assert f"tbl: {other}" in validation.set_tbl(str(other)).to_yaml()
    # (a table that isn't from a file isn't named by the path of the old one)
    assert str(path) not in validation.set_tbl(pl.DataFrame(STORES)).to_yaml()


def test_yaml_doesnt_write_a_connection_string_with_a_password():
    validation = pb.Validate(pl.DataFrame(STORES), tbl_name="stores").col_vals_geo_valid(POINT)
    validation._data_source = "postgresql://user:secret@localhost:5432/db::stores"
    yaml_str = validation.to_yaml()
    assert "secret" not in yaml_str and "tbl: stores" in yaml_str
    validation._data_source = "postgresql://localhost:5432/db::stores"
    assert "tbl: postgresql://localhost:5432/db::stores" in validation.to_yaml()


def test_step_report_of_a_passing_step_shows_the_table_it_checked():
    tbl = pl.DataFrame(STORES).filter(pl.col("store").is_in(["toronto", "ottawa", "vancouver"]))

    # (a step with `pre=` shows the table that `pre=` made, with its columns highlighted)
    renamed = tbl.rename({"lon": "x", "lat": "y"})
    validation = (
        pb.Validate(renamed)
        .col_vals_geo_in_region(
            POINT, region="CA", pre=lambda df: df.rename({"x": "lon", "y": "lat"})
        )
        .interrogate()
    )
    assert validation.all_passed()
    html = validation.get_step_report(i=1).as_raw_html()
    assert ">lon<" in html and ">lat<" in html and ">x<" not in html
    assert "pb_is_good_" not in html and "pb_reason_" not in html

    # (a step of a segment shows the rows of the segment)
    validation = (
        pb.Validate(pl.DataFrame(STORES))
        .col_vals_geo_in_region(POINT, region="CA", segments=("store", "ottawa"))
        .interrogate()
    )
    assert validation.all_passed()
    html = validation.get_step_report(i=1).as_raw_html()
    assert "ottawa" in html and "toronto" not in html and "paris" not in html


def test_geography_columns_are_labeled_in_step_reports():
    ibis = pytest.importorskip("ibis")
    import ibis.expr.datatypes as dt

    from pointblank.validate import _ibis_geometry_labels

    class Table:
        def schema(self):
            return ibis.schema(
                {"g": dt.GeoSpatial(geotype="geography"), "h": dt.geometry, "x": "int64"}
            )

    Table.__module__ = "ibis.expr.types"
    assert _ibis_geometry_labels(Table()) == {"g": "geography", "h": "geometry"}
    assert _ibis_geometry_labels(pl.DataFrame({"x": [1]})) is None


def test_rows_distinct_step_report_labels_the_geometry_columns():
    tbl = _geometry_table("duckdb", "dupes", ["POINT (0 0)", "POINT (0 0)"], ids=False)
    validation = pb.Validate(tbl).rows_distinct().interrogate()

    # (the extract of a database table has its geometries as WKB, a `Binary` column)
    html = validation.get_step_report(i=1).as_raw_html()
    assert ">geometry<" in html
    assert "Binary" not in html


def test_column_summary_badges_of_database_tables():
    pytest.importorskip("ibis")
    html = pb.col_summary_tbl(_stores("duckdb")).as_raw_html()
    assert "DuckDB" in html
    tbl = _geometry_table("duckdb", "parcels", ["POINT (0 0)", "POINT (1 1)"])
    html = pb.col_summary_tbl(tbl).as_raw_html()
    assert "DuckDB" in html and "UNSUPPORTED TYPE" not in html


@pytest.mark.parametrize("kind", ["duckdb", "postgis", "postgis-geography"])
def test_column_summary_of_a_geometry_column_of_a_database_table(kind):
    pytest.importorskip("geopandas")
    tbl = _geometry_table(kind, f"parcels_{uuid.uuid4().hex[:8]}", PARCELS_WKT)
    scan = pb.DataScan(tbl)
    assert scan.profile.skipped_columns == {}
    stats = {s.name: s.val for s in scan.profile.column_profiles[1].statistics}
    assert stats["freqs"] == {"Point": 1, "Polygon": 3}
    # (the bowtie is invalid)
    assert stats["n_missing"] == 1 and stats["n_empty"] == 1 and stats["n_invalid"] == 1
    assert (stats["x_min"], stats["y_min"], stats["x_max"], stats["y_max"]) == (0, 0, 1, 1)
    html = scan.get_tabular_report().as_raw_html()
    assert ">POLYGON 3</span>" in html and "number of points" in html


def test_column_summary_of_a_pandas_column_of_shapely_geometries():
    tbl = pd.DataFrame({"a": [1, 2], "geom": [Point(0, 0), Point(1, 1)]})
    html = pb.col_summary_tbl(tbl).as_raw_html()
    assert ">POINT 2</span>" in html and "UNSUPPORTED TYPE" not in html


# ---------------------------------------------------------------------------
# `col_vals_geo_precision()`
# ---------------------------------------------------------------------------

# Points with 2 decimals, 4 decimals, multiples of 10, multiples of 100, a missing latitude, 1
# decimal, and coordinates whose decimals a float can't hold exactly
PRECISE = {
    "lon": [-79.38, -79.3832, -90.0, 100.0, -75.7, 0.1, 45.42],
    "lat": [43.65, 43.6532, 40.0, 0.0, None, 0.2, 0.3],
}

# A point with 2 decimals, a line with 3, a polygon on a grid of 10, a point with decimals only in
# its Z, a missing value, and an empty polygon
PRECISE_WKT = [
    "POINT (1.25 2.5)",
    "LINESTRING (0 0, 10.125 20)",
    "POLYGON ((10 10, 20 10, 20 20, 10 10))",
    "POINT Z (1 2 3.12345)",
    None,
    "POLYGON EMPTY",
]


@pytest.mark.parametrize("kind", BACKENDS)
def test_geo_precision_of_points(kind):
    validation = (
        pb.Validate(_table(kind, PRECISE))
        .col_vals_geo_precision(POINT, min_decimals=2)
        .col_vals_geo_precision(POINT, min_decimals=3, na_pass=True)
        .col_vals_geo_precision(POINT, min_decimals=0)
        .col_vals_geo_precision(POINT, min_decimals=-1)
        .interrogate()
    )
    assert not any(info.eval_error for info in validation.validation_info)
    assert _units(validation, 1) == (3, 4)
    assert _note(validation, "geo_precision", 1) == (
        "3 points have fewer than 2 decimals in every coordinate: 2 with 0 decimals and 1 with 1 "
        "decimal. 1 row had a missing value and failed."
    )
    # (with `na_pass=True`, the missing value passes)
    assert _units(validation, 2) == (2, 5)
    assert _units(validation, 3) == (4, 3)
    assert _note(validation, "geo_precision", 3) == (
        "2 points have every coordinate a multiple of 10. 1 row had a missing value and failed."
    )
    assert _units(validation, 4) == (5, 2)
    assert _note(validation, "geo_precision", 4) == (
        "1 point has every coordinate a multiple of 100. 1 row had a missing value and failed."
    )


@pytest.mark.parametrize("kind", SHAPE_KINDS)
def test_geo_precision_of_geometries(kind):
    format = _format(kind)
    validation = (
        pb.Validate(_shapes(kind, wkts=PRECISE_WKT))
        .col_vals_geo_precision("geom", min_decimals=2, format=format)
        .col_vals_geo_precision("geom", min_decimals=0, format=format, na_pass=True)
        .col_vals_geo_precision("geom", min_decimals=-1, format=format)
        .interrogate()
    )
    assert not any(info.eval_error for info in validation.validation_info)
    # (every vertex of the line counts, and the Z of the point doesn't)
    assert _units(validation, 1) == (2, 4)
    assert _note(validation, "geo_precision", 1) == (
        "2 geometries have fewer than 2 decimals in every coordinate (all have 0 decimals). 1 row "
        "had an empty geometry; like missing values, it failed. 1 row had a missing value and "
        "failed."
    )
    assert _units(validation, 2) == (5, 1)
    assert _note(validation, "geo_precision", 2).startswith(
        "1 geometry has every coordinate a multiple of 10. 1 row had an empty geometry; like "
        "missing values, it passed with `na_pass=True`."
    )
    assert _units(validation, 3) == (4, 2)
    assert _note(validation, "geo_precision", 3).startswith(
        "No geometry has every coordinate a multiple of 100."
    )


def test_geo_precision_reasons():
    tbl = pl.DataFrame({"geom": PRECISE_WKT + ["POINT (1"]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_precision("geom", min_decimals=2, format="wkt", na_pass=True)
        .col_vals_geo_precision("geom", min_decimals=0, format="wkt")
        .interrogate()
    )
    assert _units(validation, 1) == (5, 2)
    assert _units(validation, 2) == (3, 4)
    assert _note(validation, "geo_precision", 1) == (
        "2 geometries have fewer than 2 decimals in every coordinate (all have 0 decimals). 1 row "
        "had an empty geometry and 1 row had one that can't be decoded; like missing values, they "
        "passed with `na_pass=True`. 1 row had a missing value and passed with `na_pass=True`."
    )
    # (missing, empty, and undecodable rows keep their reasons when they pass)
    reasons = validation.get_data_extracts(1, frame=True)["pb_reason_"].to_list()
    assert reasons == ["decimals: 0", "decimals: 0"]
    reasons = validation.get_data_extracts(2, frame=True)["pb_reason_"].to_list()
    assert reasons == ["multiple of 10", "missing", "empty", "undecodable"]


def test_geo_precision_of_large_and_negative_coordinates():
    # (a coordinate too large for its decimals to be told is taken to be a whole number, and a
    # negative one is like a positive one)
    tbl = pl.DataFrame({"lon": [1e300, -0.125, 1234567.891, -1e-7], "lat": [0.0, -0.5, 0.0, 0.0]})
    validation = pb.Validate(tbl).col_vals_geo_precision(POINT, min_decimals=3).interrogate()
    assert _units(validation, 1) == (3, 1)
    reasons = validation.get_data_extracts(1, frame=True)["pb_reason_"].to_list()
    assert reasons == ["decimals: 0"]


def test_geo_precision_of_an_empty_table_and_all_missing():
    validation = (
        pb.Validate(
            pl.DataFrame({"lon": [], "lat": []}, schema={"lon": pl.Float64, "lat": pl.Float64})
        )
        .col_vals_geo_precision(POINT, min_decimals=2)
        .col_vals_geo_not_stacked(POINT)
        .interrogate()
    )
    # (like the other steps, which have no rows to check)
    assert [(info.n, info.eval_error) for info in validation.validation_info] == [(0, True)] * 2
    tbl = pl.DataFrame(
        {"lon": [None, None], "lat": [1.0, 2.0]}, schema={"lon": pl.Float64, "lat": pl.Float64}
    )
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_precision(POINT, min_decimals=2)
        .col_vals_geo_not_stacked(POINT, na_pass=True)
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2)] == [(0, 2), (2, 0)]
    assert _note(validation, "geo_precision", 1) == (
        "No point has fewer than 2 decimals in every coordinate. 2 rows had a missing value and "
        "failed."
    )
    assert _note(validation, "geo_not_stacked", 2) == (
        "No location has more than 1 row. 2 rows had a missing value and passed with "
        "`na_pass=True`."
    )


@pytest.mark.parametrize(
    "min_decimals",
    [2.5, True, "2", 16, -11],
)
def test_geo_precision_errors(min_decimals):
    with pytest.raises(ValueError, match="min_decimals="):
        pb.Validate(pl.DataFrame(PRECISE)).col_vals_geo_precision(POINT, min_decimals=min_decimals)


def test_geo_precision_reports():
    validation = (
        pb.Validate(pl.DataFrame(PRECISE))
        .col_vals_geo_precision(POINT, min_decimals=2, brief=True)
        .col_vals_geo_precision(
            "lon",
            min_decimals=0,
            pre=lambda _: pl.DataFrame({"lon": ["POINT (10 20)"]}),
            format="wkt",
        )
        .interrogate()
    )
    assert validation.validation_info[0].autobrief == (
        "Expect that each location in (`lon`, `lat`) has a coordinate with at least 2 decimals."
    )
    html = validation.get_tabular_report().as_raw_html()
    assert "DECIMALS ≥ 2" in html and "DECIMALS ≥ 0" in html
    html = validation.get_step_report(i=1).as_raw_html()
    assert "has a coordinate with ≥ 2 decimals" in html and "decimals: 0" in html
    html = validation.get_step_report(i=2).as_raw_html()
    assert "multiple of 10" in html


# ---------------------------------------------------------------------------
# `col_vals_geo_not_stacked()`
# ---------------------------------------------------------------------------

# Three rows at the fallback point of a geocoder for the US, two points in Toronto 1 m apart, Paris,
# a missing longitude, and (0, 0) twice (once as -0.0)
STACKED = {
    "lon": [-97.0, -97.0, -97.0, -79.3832, -79.38321, 2.35, None, 0.0, -0.0],
    "lat": [38.0, 38.0, 38.0, 43.6532, 43.65322, 48.86, 1.0, 0.0, 0.0],
    "seg": ["a", "a", "b", "a", "a", "b", "b", "a", "b"],
}

# A square three times (from another vertex, and the other way around), a point in 3D and in 2D,
# a point 0.0001 from them, a missing value, and an empty polygon
STACKED_WKT = [
    "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))",
    "POLYGON ((1 1, 0 1, 0 0, 1 0, 1 1))",
    "POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))",
    "POINT Z (2 3 4)",
    "POINT (2 3)",
    "POINT (2.0001 3)",
    None,
    "POLYGON EMPTY",
]


@pytest.mark.parametrize("kind", BACKENDS)
def test_geo_not_stacked_of_points(kind):
    validation = (
        pb.Validate(_table(kind, STACKED))
        .col_vals_geo_not_stacked(POINT)
        .col_vals_geo_not_stacked(POINT, max_rows=2, decimals=3)
        .col_vals_geo_not_stacked(POINT, max_rows=3, na_pass=True)
        .interrogate()
    )
    assert not any(info.eval_error for info in validation.validation_info)
    assert _units(validation, 1) == (3, 6)
    assert _note(validation, "geo_not_stacked", 1) == (
        "5 rows are at 2 locations that have more than 1 row each: 3 at (-97, 38) (in US) and 2 "
        "at (0, 0). 1 row had a missing value and failed."
    )
    # (the points in Toronto are one location to 3 decimals)
    assert _units(validation, 2) == (5, 4)
    assert _note(validation, "geo_not_stacked", 2) == (
        "3 rows are at one location, (-97, 38) (in US), which has more than 2 rows. 1 row had a "
        "missing value and failed."
    )
    assert _units(validation, 3) == (9, 0)
    assert _note(validation, "geo_not_stacked", 3) == (
        "No location has more than 3 rows. 1 row had a missing value and passed with "
        "`na_pass=True`."
    )


def test_geo_not_stacked_of_points_in_segments():
    validation = (
        pb.Validate(pl.DataFrame(STACKED))
        .col_vals_geo_not_stacked(POINT, segments="seg")
        .interrogate()
    )
    # (the rows are counted in each segment)
    assert [_units(validation, i) for i in (1, 2)] == [(3, 2), (3, 1)]


def test_geo_not_stacked_shows_the_most_stacked_locations():
    lon = [float(k) for k in range(8) for _ in range(k + 2)]
    validation = (
        pb.Validate(pl.DataFrame({"lon": lon, "lat": [0.5] * len(lon)}))
        .col_vals_geo_not_stacked(POINT)
        .interrogate()
    )
    # (only the 5 locations with the most rows are named; the points in the sea are in no country)
    assert _note(validation, "geo_not_stacked") == (
        f"{len(lon)} rows are at 8 locations that have more than 1 row each; the 5 with the "
        "most: 9 at (7, 0.5), 8 at (6, 0.5), 7 at (5, 0.5), 6 at (4, 0.5), and 5 at (3, 0.5)."
    )
    info = validation.validation_info[0]
    assert info.n_failed == len(lon)


@pytest.mark.parametrize("kind", SHAPE_KINDS)
def test_geo_not_stacked_of_geometries(kind):
    format = _format(kind)
    validation = (
        pb.Validate(_shapes(kind, wkts=STACKED_WKT))
        .col_vals_geo_not_stacked("geom", format=format)
        .col_vals_geo_not_stacked("geom", decimals=3, format=format, na_pass=True)
        .interrogate()
    )
    assert not any(info.eval_error for info in validation.validation_info)
    # (a polygon is the same whatever vertex its ring starts at and whichever way it goes, and a
    # point the same in 3D)
    assert _units(validation, 1) == (1, 7)
    assert _note(validation, "geo_not_stacked", 1).startswith(
        "5 rows are at 2 locations that have more than 1 row each: 3 at POLYGON ((0 0, "
    )
    assert "and 2 at (2, 3)." in _note(validation, "geo_not_stacked", 1)
    # (to 3 decimals, the point 0.0001 away is at the same location)
    assert _units(validation, 2) == (2, 6)
    assert _note(validation, "geo_not_stacked", 2).startswith("6 rows are at 2 locations")
    assert "3 at (2, 3)" in _note(validation, "geo_not_stacked", 2)


def test_geo_not_stacked_reasons():
    tbl = pl.DataFrame({"geom": STACKED_WKT + ["POINT (1"]})
    validation = (
        pb.Validate(tbl).col_vals_geo_not_stacked("geom", format="wkt", na_pass=True).interrogate()
    )
    assert _units(validation, 1) == (4, 5)
    assert _note(validation, "geo_not_stacked", 1).endswith(
        "1 row had an empty geometry and 1 row had one that can't be decoded; like missing values, "
        "they passed with `na_pass=True`. 1 row had a missing value and passed with "
        "`na_pass=True`."
    )
    reasons = validation.get_data_extracts(1, frame=True)["pb_reason_"].to_list()
    assert reasons == ["stacked: 3 rows"] * 3 + ["stacked: 2 rows"] * 2


def test_geo_not_stacked_of_a_projected_crs_has_no_countries():
    gpd = pytest.importorskip("geopandas")
    tbl = gpd.GeoDataFrame(geometry=[Point(-97, 38)] * 2, crs="EPSG:3857")
    validation = pb.Validate(tbl).col_vals_geo_not_stacked("geometry").interrogate()
    assert _note(validation, "geo_not_stacked") == (
        "2 rows are at one location, (-97, 38), which has more than 1 row."
    )


@pytest.mark.parametrize(
    "arguments",
    [
        {"max_rows": 0},
        {"max_rows": 1.5},
        {"max_rows": True},
        {"decimals": 1.5},
        {"decimals": 11},
        {"decimals": -11},
    ],
)
def test_geo_not_stacked_errors(arguments):
    with pytest.raises(ValueError, match=f"{next(iter(arguments))}="):
        pb.Validate(pl.DataFrame(STACKED)).col_vals_geo_not_stacked(POINT, **arguments)


def test_geo_not_stacked_reports():
    validation = (
        pb.Validate(pl.DataFrame(STACKED))
        .col_vals_geo_not_stacked(POINT, brief=True)
        .col_vals_geo_not_stacked(POINT, max_rows=2, decimals=3)
        .interrogate()
    )
    assert validation.validation_info[0].autobrief == (
        "Expect that no location in (`lon`, `lat`) has more than 1 rows."
    )
    html = validation.get_tabular_report().as_raw_html()
    assert "≤ 1 ROW" in html and "≤ 2 ROWS" in html and "DECIMALS 3" in html
    html = validation.get_step_report(i=1).as_raw_html()
    assert "has ≤ 1 rows at each location" in html and "stacked: 3 rows" in html


# Three points within 0.001 of each other near the fallback point for the US, the two points in
# Toronto, Paris, a missing longitude, and a line of three points 0.0006 apart (the ends are 0.0012
# apart, so they aren't near each other)
NEAR = {
    "lon": [-97.0004, -97.0006, -97.0001, -79.3832, -79.38321, 2.35, None, 10.0, 10.0006, 10.0012],
    "lat": [38.0002, 37.9998, 38.0, 43.6532, 43.65322, 48.86, 1.0, 0.5, 0.5, 0.5],
}

# Two unit squares 0.05 apart and one twice their size around one of them, two lines 0.01 apart
# (one drawn the other way), a point in 3D and one 0.05 from it, a point far away, a missing value
# and an empty polygon
NEAR_WKT = [
    "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))",
    "POLYGON ((0.05 0, 1.05 0, 1.05 1, 0.05 1, 0.05 0))",
    "POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))",
    "LINESTRING (5 5, 6 5)",
    "LINESTRING (6 5.01, 5 5.01)",
    "POINT Z (2 3 4)",
    "POINT (2.05 3)",
    "POINT (20 20)",
    None,
    "POLYGON EMPTY",
]


@pytest.mark.parametrize("kind", BACKENDS)
def test_geo_not_stacked_within_of_points(kind):
    validation = (
        pb.Validate(_table(kind, NEAR))
        .col_vals_geo_not_stacked(POINT, within=0.001)
        .col_vals_geo_not_stacked(POINT, max_rows=2, within=0.001)
        .col_vals_geo_not_stacked(POINT, max_rows=3, within=0.001, na_pass=True)
        .interrogate()
    )
    assert not any(info.eval_error for info in validation.validation_info)
    # (the middle point of the line has both ends near it, and each end only the middle one)
    assert _units(validation, 1) == (1, 9)
    assert _note(validation, "geo_not_stacked", 1) == (
        "8 rows have more than 1 row within 0.001 of their location (themselves included). The "
        "locations with the most rows near them (each farther than 0.001 from the others): 3 at "
        "(-97.0006, 37.9998) (in US), 3 at (10.0006, 0.5) (in GA), and 2 at (-79.38321, 43.65322) "
        "(in CA). 1 row had a missing value and failed."
    )
    assert _units(validation, 2) == (5, 5)
    assert _note(validation, "geo_not_stacked", 2).startswith(
        "4 rows have more than 2 rows within 0.001 of their location (themselves included). "
    )
    assert _units(validation, 3) == (10, 0)
    assert _note(validation, "geo_not_stacked", 3) == (
        "No location has more than 3 rows within 0.001 of it. 1 row had a missing value and "
        "passed with `na_pass=True`."
    )


def test_geo_not_stacked_within_reasons_and_order():
    validation = (
        pb.Validate(pl.DataFrame(NEAR)).col_vals_geo_not_stacked(POINT, within=0.001).interrogate()
    )
    reasons = validation.get_data_extracts(1, frame=True)["pb_reason_"].to_list()
    # (the rows keep their order)
    assert reasons == [
        *["stacked: 3 rows within 0.001"] * 3,
        *["stacked: 2 rows within 0.001"] * 2,
        "missing",
        "stacked: 2 rows within 0.001",
        "stacked: 3 rows within 0.001",
        "stacked: 2 rows within 0.001",
    ]


def test_geo_not_stacked_within_of_one_row():
    tbl = pl.DataFrame({"lon": [10.0, 10.0006, 10.0012], "lat": [0.5] * 3})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_not_stacked(POINT, max_rows=2, within=0.001)
        .col_vals_geo_not_stacked(POINT, within=1e-9)
        .interrogate()
    )
    assert _units(validation, 1) == (2, 1)
    assert _note(validation, "geo_not_stacked", 1) == (
        "1 row has more than 2 rows within 0.001 of its location (itself included). The location "
        "with the most rows near it: 3 at (10.0006, 0.5) (in GA)."
    )
    assert _note(validation, "geo_not_stacked", 2) == (
        "No point is within 1e-09 of another row's point."
    )


def test_geo_not_stacked_within_of_points_that_are_the_same():
    # (equal points are near each other, even at an infinite longitude, and far off ones are
    # counted too)
    tbl = pl.DataFrame({"lon": [float("inf"), float("inf"), 1e300, 1e300, 0.0], "lat": [0.0] * 5})
    validation = pb.Validate(tbl).col_vals_geo_not_stacked(POINT, within=1e-300).interrogate()
    assert not validation.validation_info[0].eval_error
    assert _units(validation, 1) == (1, 4)


def test_geo_not_stacked_within_shows_spread_out_locations():
    lon = [float(k) + j * 0.0001 for k in range(8) for j in range(k + 2)]
    validation = (
        pb.Validate(pl.DataFrame({"lon": lon, "lat": [0.5] * len(lon)}))
        .col_vals_geo_not_stacked(POINT, within=0.01)
        .interrogate()
    )
    # (only one point of each cluster is listed, for the 5 clusters with the most rows)
    assert _note(validation, "geo_not_stacked") == (
        f"{len(lon)} rows have more than 1 row within 0.01 of their location (themselves "
        "included). The 5 locations with the most rows near them (each farther than 0.01 from the "
        "others): 9 at (7, 0.5), 8 at (6, 0.5), 7 at (5, 0.5), 6 at (4, 0.5), and 5 at (3, 0.5)."
    )


def test_geo_not_stacked_within_fetches_more_locations(monkeypatch):
    import pointblank._geo_steps as geo_steps

    # (with 2 locations fetched at a time, the first fetch has only the first cluster)
    monkeypatch.setattr(geo_steps, "_FETCHED", 2)
    lon = [0.0, 0.0001, 0.0002, 0.0003, 0.0004, 1.0, 1.0001]
    validation = (
        pb.Validate(pl.DataFrame({"lon": lon, "lat": [0.5] * len(lon)}))
        .col_vals_geo_not_stacked(POINT, within=0.001)
        .interrogate()
    )
    assert _note(validation, "geo_not_stacked").endswith("5 at (0, 0.5) and 2 at (1, 0.5).")


@pytest.mark.parametrize("kind", SHAPE_KINDS)
def test_geo_not_stacked_within_of_geometries(kind):
    format = _format(kind)
    validation = (
        pb.Validate(_shapes(kind, wkts=NEAR_WKT))
        .col_vals_geo_not_stacked("geom", within=0.1, format=format)
        .col_vals_geo_not_stacked("geom", within=0.01, format=format, na_pass=True)
        .interrogate()
    )
    assert not any(info.eval_error for info in validation.validation_info)
    # (the big square covers a unit square, but isn't near it: its far corner is 1.4 away)
    assert _units(validation, 1) == (2, 8)
    note = _note(validation, "geo_not_stacked", 1)
    assert note.startswith(
        "6 rows have more than 1 row within 0.1 of their location (themselves included). The "
        "locations with the most rows near them (each farther than 0.1 from the others): 2 at "
    )
    for location in ("2 at (2, 3)", "2 at LINESTRING (", "2 at POLYGON ((0 0, "):
        assert location in note
    assert note.endswith(
        "1 row had an empty geometry; like missing values, it failed. 1 row had a missing value "
        "and failed."
    )
    assert _units(validation, 2) == (8, 2)
    assert _note(validation, "geo_not_stacked", 2).startswith(
        "2 rows have more than 1 row within 0.01 of their location (themselves included). The "
        "location with the most rows near it: 2 at LINESTRING ("
    )


def test_geo_not_stacked_within_reasons_of_geometries():
    tbl = pl.DataFrame({"geom": NEAR_WKT + ["POINT (1"]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_not_stacked("geom", within=0.1, format="wkt", na_pass=True)
        .interrogate()
    )
    assert _units(validation, 1) == (5, 6)
    reasons = validation.get_data_extracts(1, frame=True)["pb_reason_"].to_list()
    assert reasons == ["stacked: 2 rows within 0.1"] * 6


def test_geo_not_stacked_within_in_duckdb_without_shapely(monkeypatch):
    pytest.importorskip("ibis")
    tbl = _shapes("duckdb", wkts=NEAR_WKT)
    monkeypatch.setattr("pointblank._geo._shapely_or_none", lambda: None)
    validation = pb.Validate(tbl).col_vals_geo_not_stacked("geom", within=0.1).interrogate()
    assert not validation.validation_info[0].eval_error
    assert _units(validation, 1) == (2, 8)
    # (the point is listed by its coordinates, and the other geometries by their types)
    note = _note(validation, "geo_not_stacked", 1)
    assert "2 at (2, 3)" in note and "2 at a LineString" in note and "2 at a Polygon" in note


def test_near_keys_without_shapely(monkeypatch):
    import pointblank._geo as geo
    from pointblank._geo_pairs import _near_keys

    keys = [
        shapely.to_wkb(geometry, hex=True)
        for geometry in (
            Point(0, 0),
            Point(0.05, 0),
            Point(1, 0),
            box(0, 0, 1, 1),
            box(0.05, 0, 1.05, 1),
        )
    ]
    near = _near_keys(keys, 0.1)
    assert near(keys[0], keys[1]) and not near(keys[0], keys[2])
    assert near(keys[3], keys[4]) and not near(keys[0], keys[3])
    # (without shapely, only points are compared, and other geometries only to themselves)
    monkeypatch.setattr(geo, "_shapely_or_none", lambda: None)
    near = _near_keys(keys, 0.1)
    assert near(keys[0], keys[1]) and not near(keys[0], keys[2])
    assert near(keys[3], keys[3]) and not near(keys[3], keys[4])


@pytest.mark.parametrize(
    "arguments",
    [
        {"within": 0},
        {"within": -1},
        {"within": True},
        {"within": float("inf")},
        {"within": float("nan")},
        {"within": "0.1"},
        {"within": 0.1, "decimals": 3},
    ],
)
def test_geo_not_stacked_within_errors(arguments):
    with pytest.raises(ValueError, match="within="):
        pb.Validate(pl.DataFrame(NEAR)).col_vals_geo_not_stacked(POINT, **arguments)


def test_geo_not_stacked_within_reports():
    validation = (
        pb.Validate(pl.DataFrame(NEAR))
        .col_vals_geo_not_stacked(POINT, within=0.001, brief=True)
        .interrogate()
    )
    assert validation.validation_info[0].autobrief == (
        "Expect that no location in (`lon`, `lat`) has more than 1 rows within 0.001 of it."
    )
    html = validation.get_tabular_report().as_raw_html()
    assert "≤ 1 ROW" in html and "WITHIN 0.001" in html
    html = validation.get_step_report(i=1).as_raw_html()
    assert "has ≤ 1 rows within 0.001 of each location" in html
    assert "stacked: 3 rows within 0.001" in html


def test_stacked_location_labels_without_shapely():
    from pointblank._geo_steps import _key_location

    point = shapely.to_wkb(Point(-97, 38), hex=True)
    square = shapely.to_wkb(box(0, 0, 1, 1), hex=True)
    big_endian = shapely.to_wkb(Point(1.5, -0.0), hex=True, byte_order=0)
    assert _key_location(point, None) == ("(-97, 38)", (-97.0, 38.0))
    assert _key_location(big_endian, None) == ("(1.5, 0)", (1.5, -0.0))
    assert _key_location(square, None) == ("a Polygon", None)
    assert _key_location(point, shapely) == ("(-97, 38)", (-97.0, 38.0))
    assert _key_location(square, shapely)[0].startswith("POLYGON ((")


def test_countries_at():
    from pointblank._geo_region import countries_at

    assert countries_at([]) == []
    assert countries_at([(-97, 38), (-79.38, 43.65), (0, 0), (2.35, 48.86)]) == [
        "US",
        "CA",
        None,
        "FR",
    ]


# ---------------------------------------------------------------------------
# Serialization and translations of `col_vals_geo_precision()` and `col_vals_geo_not_stacked()`
# ---------------------------------------------------------------------------


def _precision_and_stacking():
    return (
        pb.Validate(pl.DataFrame(STACKED), tbl_name="stacked")
        .col_vals_geo_precision(POINT, min_decimals=2)
        .col_vals_geo_precision(POINT, min_decimals=-1, na_pass=True)
        .col_vals_geo_not_stacked(POINT)
        .col_vals_geo_not_stacked(POINT, max_rows=2, decimals=3, na_pass=True)
    )


def test_precision_and_stacking_round_trip(tmp_path):
    validation = _precision_and_stacking()
    tbl = pl.DataFrame(STACKED)

    code = validation.to_code()
    point = 'pb.geo.point(lon="lon", lat="lat")'
    assert f".col_vals_geo_precision(columns={point}, min_decimals=2)" in code
    assert f"columns={point}, min_decimals=-1, na_pass=True" in code
    assert f".col_vals_geo_not_stacked(columns={point})" in code
    assert f"columns={point}, max_rows=2, decimals=3, na_pass=True" in code
    namespace = {}
    exec(code.replace("your_data", "data"), {"pb": pb, "data": tbl}, namespace)
    from_code = namespace["validation"].interrogate()

    yaml_str = validation.to_yaml()
    assert "min_decimals: 2" in yaml_str and "max_rows: 2" in yaml_str
    from_yaml = pb.yaml_interrogate(yaml_str, set_tbl=tbl)

    interrogated = validation.interrogate()
    expected = [_units(interrogated, i) for i in range(1, 5)]
    assert expected == [(3, 6), (7, 2), (3, 6), (6, 3)]
    assert [_units(from_code, i) for i in range(1, 5)] == expected
    assert [_units(from_yaml, i) for i in range(1, 5)] == expected

    pb.write_results(interrogated, "stacked.json", path=tmp_path)
    restored = pb.read_results(tmp_path / "stacked.json")
    assert restored.get_json_report() == interrogated.get_json_report()
    assert restored.validation_info[3].values == {
        "max_rows": 2,
        "decimals": 3,
        "within": None,
        "format": None,
    }
    assert "DECIMALS 3" in restored.get_tabular_report().as_raw_html()


def test_stacking_within_round_trip(tmp_path):
    validation = (
        pb.Validate(pl.DataFrame(NEAR), tbl_name="near")
        .col_vals_geo_not_stacked(POINT, within=0.001)
        .col_vals_geo_not_stacked(POINT, max_rows=2, within=0.001, na_pass=True)
    )
    tbl = pl.DataFrame(NEAR)

    code = validation.to_code()
    point = 'pb.geo.point(lon="lon", lat="lat")'
    assert f".col_vals_geo_not_stacked(columns={point}, within=0.001)" in code
    assert f"columns={point}, max_rows=2, within=0.001, na_pass=True" in code
    namespace = {}
    exec(code.replace("your_data", "data"), {"pb": pb, "data": tbl}, namespace)
    from_code = namespace["validation"].interrogate()

    yaml_str = validation.to_yaml()
    assert "within: 0.001" in yaml_str and "decimals" not in yaml_str
    from_yaml = pb.yaml_interrogate(yaml_str, set_tbl=tbl)

    interrogated = validation.interrogate()
    expected = [_units(interrogated, i) for i in (1, 2)]
    assert expected == [(1, 9), (6, 4)]
    assert [_units(from_code, i) for i in (1, 2)] == expected
    assert [_units(from_yaml, i) for i in (1, 2)] == expected

    pb.write_results(interrogated, "near.json", path=tmp_path)
    restored = pb.read_results(tmp_path / "near.json")
    assert restored.get_json_report() == interrogated.get_json_report()
    assert restored.validation_info[0].values["within"] == 0.001
    assert "WITHIN 0.001" in restored.get_tabular_report().as_raw_html()


def test_precision_and_stacking_in_steps_collection():
    steps = (
        pb.Steps()
        .col_vals_geo_precision(POINT, min_decimals=2)
        .col_vals_geo_not_stacked(POINT, max_rows=2, decimals=3)
    )
    validation = pb.Validate(pl.DataFrame(STACKED)).add_steps(steps).interrogate()
    assert [_units(validation, i) for i in (1, 2)] == [(3, 6), (5, 4)]


def test_step_keys_of_precision_and_stacking():
    validation = (
        pb.Validate(pl.DataFrame(STACKED))
        .col_vals_geo_precision(POINT, min_decimals=2)
        .col_vals_geo_precision(POINT, min_decimals=3)
        .col_vals_geo_not_stacked(POINT)
        .col_vals_geo_not_stacked(POINT, max_rows=1, decimals=None)
        .col_vals_geo_not_stacked(POINT, max_rows=2)
        .col_vals_geo_not_stacked(POINT, decimals=3)
        .col_vals_geo_not_stacked(POINT, within=None)
        .col_vals_geo_not_stacked(POINT, within=0.001)
        .col_vals_geo_not_stacked(POINT, within=0.01)
    )
    keys = [_key(validation, i) for i in range(1, 10)]
    # (a step without `within=` keeps the key it had before there was a `within=`)
    assert keys[2] == keys[3] == keys[6]
    assert len({keys[0], keys[1], keys[2], keys[4], keys[5], keys[7], keys[8]}) == 7


def test_precision_and_stacking_in_other_languages():
    validation = (
        pb.Validate(pl.DataFrame(STACKED), lang="fr")
        .col_vals_geo_precision(POINT, min_decimals=2)
        .col_vals_geo_precision(POINT, min_decimals=0)
        .col_vals_geo_not_stacked(POINT)
        .col_vals_geo_not_stacked(POINT, max_rows=3, na_pass=True)
        .interrogate()
    )
    assert validation.validation_info[0].autobrief == (
        "On s'attend à ce que chaque emplacement de (`lon`, `lat`) ait une coordonnée avec au "
        "moins 2 décimales."
    )
    missing = "Lignes avec une valeur manquante : 1 (en échec)."
    assert _note(validation, "geo_precision", 1) == (
        "Lignes avec moins de `min_decimals=2` décimales dans chaque coordonnée : 5. Lignes en "
        f"échec selon leur nombre de décimales : `decimals: 0`: 5. {missing}"
    )
    assert _note(validation, "geo_precision", 2) == (
        f"Lignes dont chaque coordonnée est un multiple de 10 : 2. {missing}"
    )
    assert _note(validation, "geo_not_stacked", 3) == (
        "Lignes à des emplacements de plus de `max_rows=1` lignes : 5 (emplacements : 2). Les "
        "emplacements qui ont le plus de lignes : (-97, 38) (US): 3; (0, 0): 2. "
        f"{missing}"
    )
    assert _note(validation, "geo_not_stacked", 4) == (
        "Lignes à des emplacements de plus de `max_rows=3` lignes : 0 (emplacements : 0). Lignes "
        "avec une valeur manquante : 1 (réussies avec `na_pass=True`)."
    )
    html = validation.get_step_report(i=3).as_raw_html()
    assert "≤ 1 lignes à chaque emplacement" in html


def test_stacking_within_in_other_languages():
    validation = (
        pb.Validate(pl.DataFrame(NEAR), lang="fr")
        .col_vals_geo_not_stacked(POINT, within=0.001, brief=True)
        .col_vals_geo_not_stacked(POINT, max_rows=3, within=0.001, na_pass=True)
        .interrogate()
    )
    assert validation.validation_info[0].autobrief == (
        "On s'attend à ce qu'aucun emplacement de (`lon`, `lat`) n'ait plus de 1 lignes à 0.001 ou "
        "moins de lui."
    )
    assert _note(validation, "geo_not_stacked", 1) == (
        "Lignes ayant plus de `max_rows=1` lignes à 0.001 ou moins de leur emplacement (elles "
        "comprises) : 8. Les emplacements qui ont le plus de lignes proches (chacun à plus de 0.001 "
        "des autres) : (-97.0006, 37.9998) (US): 3; (10.0006, 0.5) (GA): 3; (-79.38321, 43.65322) "
        "(CA): 2. Lignes avec une valeur manquante : 1 (en échec)."
    )
    assert _note(validation, "geo_not_stacked", 2) == (
        "Lignes ayant plus de `max_rows=3` lignes à 0.001 ou moins de leur emplacement (elles "
        "comprises) : 0. Lignes avec une valeur manquante : 1 (réussies avec `na_pass=True`)."
    )


# ---------------------------------------------------------------------------
# `col_vals_geo_speed()`
# ---------------------------------------------------------------------------


def _tracks(stops):
    # The columns of tracks of `(van, seconds, lon, lat)` stops, with the times as datetimes (in
    # `time`) and as seconds (in `secs`)
    t0 = datetime.datetime(2024, 1, 1, 12)
    return {
        "van": [stop[0] for stop in stops],
        "time": [
            None if stop[1] is None else t0 + datetime.timedelta(seconds=stop[1]) for stop in stops
        ],
        "secs": [stop[1] for stop in stops],
        "lon": [stop[2] for stop in stops],
        "lat": [stop[3] for stop in stops],
    }


# Van `b` twice at one place at one time, then 1 m/s, then at that time 100 m away; van `a` at
# 67 km/h, a bad fix 1 degree east (and back: a spike), and 67 km/h again; a row with no van; and
# a missing longitude
TRACKS = _tracks(
    [
        ("b", 0, 10.0, 10.0),
        ("b", 0, 10.0, 10.0),
        ("b", 30, 10.001, 10.0),
        ("b", 30, 10.002, 10.0),
        ("a", 0, 0.0, 0.0),
        ("a", 60, 0.0, 0.01),
        ("a", 120, 1.0, 0.01),
        ("a", 180, 0.0, 0.02),
        ("a", 240, 0.0, 0.03),
        (None, 0, 5.0, 5.0),
        ("a", 300, None, 3.0),
    ]
)

TRACKS_NOTE = (
    "2 rows are faster than 150 km/h from the row before them on their track (the fastest at "
    "6,672 km/h). 1 row is at the same time as the row before it on its track, but in another "
    "place. 1 row fails right after a failing row on its track, as the row after a single bad "
    "point (a spike) does: check the row before first."
)


@pytest.mark.parametrize("kind", BACKENDS)
def test_geo_speed_of_points(kind):
    validation = (
        pb.Validate(_table(kind, TRACKS))
        .col_vals_geo_speed(POINT, max_speed=150, order_by="time", by="van")
        .col_vals_geo_speed(POINT, max_speed=150, order_by="secs", by="van", na_pass=True)
        .col_vals_geo_speed(POINT, max_speed=5000, order_by="time", by=["van"], units="mph")
        .interrogate()
    )
    assert not any(info.eval_error for info in validation.validation_info)
    assert _units(validation, 1) == (6, 5)
    assert _note(validation, "geo_speed", 1) == (
        f"{TRACKS_NOTE} 2 rows had a missing value and failed."
    )
    # (a missing van is a missing value too)
    assert _units(validation, 2) == (8, 3)
    assert _note(validation, "geo_speed", 2) == (
        f"{TRACKS_NOTE} 2 rows had a missing value and passed with `na_pass=True`."
    )
    # (the fastest, 4,146 mph, is slow enough)
    assert _units(validation, 3) == (8, 3)
    assert _note(validation, "geo_speed", 3) == (
        "1 row is at the same time as the row before it on its track, but in another place. 2 "
        "rows had a missing value and failed."
    )


@pytest.mark.parametrize("kind", ["polars", "pandas", "pyarrow", "duckdb", "sqlite"])
def test_geo_speed_with_missing_times(kind):
    data = _tracks([("a", 0, 0.0, 0.0), ("a", None, 1.0, 0.0), ("a", 60, 0.0, 0.01)])
    if kind == "sqlite":
        # (a table with a missing datetime, which `create_table()` can't make in SQLite)
        ibis = pytest.importorskip("ibis")
        con = ibis.sqlite.connect()
        con.raw_sql("CREATE TABLE t (van TEXT, time TIMESTAMP, secs REAL, lon REAL, lat REAL)")
        rows = [
            (van, None if time is None else time.isoformat(sep=" "), secs, lon, lat)
            for van, time, secs, lon, lat in zip(*data.values())
        ]
        con.con.executemany("INSERT INTO t VALUES (?, ?, ?, ?, ?)", rows)
        tbl = con.table("t")
    else:
        tbl = _table(kind, data)
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_speed(POINT, max_speed=150, order_by="time")
        .col_vals_geo_speed(POINT, max_speed=150, order_by="secs", na_pass=True)
        .interrogate()
    )
    # (the row with no time is left off the track, so the row after it follows the first)
    assert [_units(validation, i) for i in (1, 2)] == [(2, 1), (3, 0)]
    assert _note(validation, "geo_speed", 1) == (
        "No row is faster than 150 km/h from the row before it on its track. 1 row had a missing "
        "value and failed."
    )


def test_geo_speed_of_one_track():
    data = _tracks([("a", 0, 0.0, 0.0), ("b", 60, 1.0, 0.0), ("a", 120, 0.0, 0.01)])
    validation = (
        pb.Validate(pl.DataFrame(data))
        .col_vals_geo_speed(POINT, max_speed=150, order_by="time")
        .col_vals_geo_speed(POINT, max_speed=150, order_by="time", by="van")
        .interrogate()
    )
    # (without `by=`, the rows are one track; with it, each van has a track of its own)
    assert [_units(validation, i) for i in (1, 2)] == [(1, 2), (3, 0)]
    assert _note(validation, "geo_speed", 1) == (
        "2 rows are faster than 150 km/h from the row before them on their track (the fastest at "
        "6,672 km/h). 1 row fails right after a failing row on its track, as the row after a single "
        "bad point (a spike) does: check the row before first."
    )


def test_geo_speed_in_segments():
    validation = (
        pb.Validate(pl.DataFrame(TRACKS))
        .col_vals_geo_speed(POINT, max_speed=150, order_by="time", by="van", segments="van")
        .interrogate()
    )
    # (the rows of each van, with no row of a missing van)
    assert [_units(validation, i) for i in (1, 2)] == [(3, 3), (3, 1)]


# The points 1 s apart (by `id`): 11 m/s, a bad fix 1.1 km away (and back: a spike), a missing
# value, and an empty point
SPEED_WKT = [
    "POINT (0 0)",
    "POINT (0 0.0001)",
    "POINT (0.01 0.0001)",
    None,
    "POINT EMPTY",
    "POINT (0 0.0003)",
]


@pytest.mark.parametrize("kind", SHAPE_KINDS)
def test_geo_speed_of_geometries(kind):
    format = _format(kind)
    validation = (
        pb.Validate(_shapes(kind, wkts=SPEED_WKT))
        .col_vals_geo_speed("geom", max_speed=50, order_by="id", units="m/s", format=format)
        .col_vals_geo_speed(
            "geom", max_speed=2000, order_by="id", units="m/s", format=format, na_pass=True
        )
        .interrogate()
    )
    assert not any(info.eval_error for info in validation.validation_info)
    assert _units(validation, 1) == (2, 4)
    assert _note(validation, "geo_speed", 1) == (
        "2 rows are faster than 50 m/s from the row before them on their track (the fastest at "
        "1,112 m/s). 1 row fails right after a failing row on its track, as the row after a single "
        "bad point (a spike) does: check the row before first. 1 row had an empty geometry; like "
        "missing values, it failed. 1 row had a missing value and failed."
    )
    assert _units(validation, 2) == (6, 0)


def test_geo_speed_reasons_and_results_columns():
    tbl = pl.DataFrame({"id": range(8), "geom": SPEED_WKT + ["POINT (200 0)", "POINT (1"]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_speed("geom", max_speed=50, order_by="id", units="m/s", format="wkt")
        .interrogate()
    )
    assert _units(validation) == (2, 6)
    assert _note(validation, "geo_speed").endswith(
        "1 row had a point out of the range of longitude and latitude, so it failed and was left "
        "off its track. 1 row had an empty geometry and 1 row had one that can't be decoded; like "
        "missing values, they failed. 1 row had a missing value and failed."
    )
    extract = validation.get_data_extracts(1, frame=True)
    assert extract.columns == [
        "_row_num_",
        "id",
        "geom",
        "pb_prev_x_",
        "pb_prev_y_",
        "pb_distance_",
        "pb_time_",
        "pb_speed_",
        "pb_reason_",
    ]
    assert extract["pb_reason_"].to_list() == [
        "too fast",
        "missing",
        "empty",
        "too fast",
        "out of range",
        "undecodable",
    ]
    # (the row after the gap is measured from the last point on its track, 3 s before)
    fast = extract.filter(pl.col("id") == 5).row(0, named=True)
    assert (fast["pb_prev_x_"], fast["pb_prev_y_"], fast["pb_time_"]) == (0.01, 0.0001, 3.0)
    assert fast["pb_distance_"] == pytest.approx(1112, rel=1e-3)
    assert fast["pb_speed_"] == pytest.approx(1112 / 3, rel=1e-3)


def test_geo_speed_of_points_out_of_range():
    tbl = pl.DataFrame({"lon": [0.0, 200.0, 0.0001], "lat": [0.0, 0.0, 0.0], "t": [0, 1, 2]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_speed(POINT, max_speed=50, order_by="t", units="m/s")
        .interrogate()
    )
    # (the point after it follows the first, 11 m away in 2 s)
    assert _units(validation) == (2, 1)
    assert _note(validation, "geo_speed") == (
        "No row is faster than 50 m/s from the row before it on its track. 1 row had a point out "
        "of the range of longitude and latitude, so it failed and was left off its track."
    )


def test_geo_speed_of_a_projected_crs():
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("pyproj")
    # (in EPSG:2227, in US survey feet, 100 ft a second is 30.48 m/s)
    tbl = gpd.GeoDataFrame(
        {"t": [0, 1, 2]}, geometry=[Point(0, 0), Point(100, 0), Point(100, 0)], crs="EPSG:2227"
    )
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_speed("geometry", max_speed=30, order_by="t", units="m/s")
        .col_vals_geo_speed("geometry", max_speed=31, order_by="t", units="m/s")
        .col_vals_geo_speed("geometry", max_speed=100, order_by="t")
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2, 3)] == [(2, 1), (3, 0), (2, 1)]
    assert _note(validation, "geo_speed", 1) == (
        "1 row is faster than 30 m/s from the row before it on its track (at 30.5 m/s)."
    )
    assert _note(validation, "geo_speed", 3) == (
        "1 row is faster than 100 km/h from the row before it on its track (at 110 km/h)."
    )
    extract = validation.get_data_extracts(1, frame=True)
    assert extract["pb_distance_"].to_list() == [pytest.approx(30.48, rel=1e-5)]


def test_geo_speed_of_a_projected_crs_needs_pyproj(monkeypatch):
    gpd = pytest.importorskip("geopandas")
    _no_pyproj(monkeypatch)
    tbl = gpd.GeoDataFrame({"t": [0, 1]}, geometry=[Point(0, 0), Point(100, 0)], crs="EPSG:2227")
    validation = (
        pb.Validate(tbl).col_vals_geo_speed("geometry", max_speed=30, order_by="t").interrogate()
    )
    assert "needs pyproj for the unit of the CRS of 'geometry' (EPSG:2227)" in _note(
        validation, "eval_error"
    )


def test_geo_speed_of_geometries_that_arent_points():
    tbl = pl.DataFrame({"t": [0, 1], "geom": ["LINESTRING (0 0, 1 1)", "POINT (0 0)"]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_speed("geom", max_speed=30, order_by="t", format="wkt")
        .interrogate()
    )
    assert _note(validation, "eval_error") == (
        "col_vals_geo_speed() measures the speed between points, but 1 geometry of 'geom' isn't a "
        "point: give it `pb.geo.point()` of the longitude and latitude columns, or the centroids "
        "of the geometries (e.g., with `pre=`)."
    )


def test_geo_speed_of_an_empty_table_and_all_missing():
    schema = {"lon": pl.Float64, "lat": pl.Float64, "t": pl.Int64}
    validation = (
        pb.Validate(pl.DataFrame({"lon": [], "lat": [], "t": []}, schema=schema))
        .col_vals_geo_speed(POINT, max_speed=30, order_by="t")
        .interrogate()
    )
    # (like the other steps, which have no rows to check)
    assert (validation.validation_info[0].n, validation.validation_info[0].eval_error) == (0, True)
    tbl = pl.DataFrame({"lon": [None, None], "lat": [1.0, 2.0], "t": [0, 1]}, schema=schema)
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_speed(POINT, max_speed=30, order_by="t")
        .col_vals_geo_speed(POINT, max_speed=30, order_by="t", na_pass=True)
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2)] == [(0, 2), (2, 0)]
    assert _note(validation, "geo_speed", 1) == (
        "No row is faster than 30 km/h from the row before it on its track. 2 rows had a missing "
        "value and failed."
    )


@pytest.mark.parametrize(
    "arguments, text",
    [
        ({"order_by": "time"}, "The column 'time' of the col_vals_geo_speed() step isn't in"),
        ({"by": "van"}, "The column 'van' of the col_vals_geo_speed() step isn't in"),
        ({"order_by": "name"}, "(in `order_by=`) isn't a datetime or numeric column (it's String)"),
    ],
)
def test_geo_speed_columns_that_cant_be_used(arguments, text):
    tbl = pl.DataFrame({"lon": [0.0, 1.0], "lat": [0.0, 0.0], "t": [0, 1], "name": ["a", "b"]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_speed(POINT, max_speed=30, **({"order_by": "t"} | arguments))
        .interrogate()
    )
    assert text in _note(validation, "eval_error")


@pytest.mark.parametrize(
    "arguments",
    [
        {"max_speed": 0},
        {"max_speed": -1},
        {"max_speed": True},
        {"max_speed": float("inf")},
        {"max_speed": "150"},
        {"order_by": ""},
        {"order_by": ["time"]},
        {"by": 1},
        {"by": ["van", ""]},
        {"by": "time"},
        {"units": "kph"},
    ],
)
def test_geo_speed_errors(arguments):
    with pytest.raises(ValueError, match=f"{next(iter(arguments))}="):
        pb.Validate(pl.DataFrame(TRACKS)).col_vals_geo_speed(
            POINT, **({"max_speed": 150, "order_by": "time"} | arguments)
        )


def test_geo_speed_reports():
    validation = (
        pb.Validate(pl.DataFrame(TRACKS))
        .col_vals_geo_speed(POINT, max_speed=150, order_by="time", by="van", brief=True)
        .col_vals_geo_speed(POINT, max_speed=12.5, order_by="secs", units="kn")
        .interrogate()
    )
    assert validation.validation_info[0].autobrief == (
        "Expect that the points of (`lon`, `lat`) move no faster than 150 km/h along each track."
    )
    html = validation.get_tabular_report().as_raw_html()
    assert "≤ 150 km/h" in html and "BY time" in html and "PER van" in html
    assert "≤ 12.5 kn" in html and "BY secs" in html
    html = validation.get_step_report(i=1).as_raw_html()
    assert "moves at ≤ 150 km/h" in html and "too fast" in html and "same time" in html
    assert all(name in html for name in _geo_steps.SPEED_COLUMNS)


def test_result_columns_of_geo_speed():
    from pointblank._utils import _RESULT_COLUMNS
    from pointblank.validate import _TEXT_CHECK_RESULT_COLUMNS

    assert set(_geo_steps.SPEED_COLUMNS) <= set(_RESULT_COLUMNS)
    assert _TEXT_CHECK_RESULT_COLUMNS["col_vals_geo_speed"] == (
        *_geo_steps.SPEED_COLUMNS,
        "pb_reason_",
    )


def test_geo_speed_in_pyspark():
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
    rows = list(zip(*(TRACKS[name] for name in ("van", "time", "secs", "lon", "lat"))))
    tbl = spark.createDataFrame(
        rows, "van string, time timestamp, secs int, lon double, lat double"
    )
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_speed(POINT, max_speed=150, order_by="time", by="van")
        .col_vals_geo_speed(POINT, max_speed=150, order_by="secs", by="van", na_pass=True)
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2)] == [(6, 5), (8, 3)]
    assert _note(validation, "geo_speed", 1).startswith(TRACKS_NOTE)


def _speeds():
    return (
        pb.Validate(pl.DataFrame(TRACKS), tbl_name="tracks")
        .col_vals_geo_speed(POINT, max_speed=150, order_by="time", by="van")
        .col_vals_geo_speed(
            POINT, max_speed=20, order_by="secs", by=["van"], units="kn", na_pass=True
        )
    )


def test_geo_speed_round_trip(tmp_path):
    validation = _speeds()
    tbl = pl.DataFrame(TRACKS)

    code = validation.to_code()
    point = 'pb.geo.point(lon="lon", lat="lat")'
    assert f'.col_vals_geo_speed(columns={point}, max_speed=150, order_by="time", by="van")' in code
    assert 'max_speed=20, order_by="secs", by="van", units="kn", na_pass=True' in code
    namespace = {}
    exec(code.replace("your_data", "data"), {"pb": pb, "data": tbl}, namespace)
    from_code = namespace["validation"].interrogate()

    yaml_str = validation.to_yaml()
    assert "max_speed: 150" in yaml_str and "order_by: secs" in yaml_str and "units: kn" in yaml_str
    from_yaml = pb.yaml_interrogate(yaml_str, set_tbl=tbl)

    interrogated = validation.interrogate()
    expected = [_units(interrogated, i) for i in (1, 2)]
    assert expected == [(6, 5), (6, 5)]
    assert [_units(from_code, i) for i in (1, 2)] == expected
    assert [_units(from_yaml, i) for i in (1, 2)] == expected

    pb.write_results(interrogated, "tracks.json", path=tmp_path)
    restored = pb.read_results(tmp_path / "tracks.json")
    assert restored.get_json_report() == interrogated.get_json_report()
    assert restored.validation_info[1].values == {
        "max_speed": 20,
        "order_by": "secs",
        "by": ["van"],
        "units": "kn",
        "format": None,
    }
    assert "PER van" in restored.get_tabular_report().as_raw_html()


def test_geo_speed_in_steps_collection_and_step_keys():
    steps = pb.Steps().col_vals_geo_speed(POINT, max_speed=150, order_by="time", by="van")
    validation = pb.Validate(pl.DataFrame(TRACKS)).add_steps(steps).interrogate()
    assert _units(validation) == (6, 5)
    validation = (
        pb.Validate(pl.DataFrame(TRACKS))
        .col_vals_geo_speed(POINT, max_speed=150, order_by="time")
        .col_vals_geo_speed(POINT, max_speed=150, order_by="time", by=None, units="km/h")
        .col_vals_geo_speed(POINT, max_speed=150, order_by="secs")
        .col_vals_geo_speed(POINT, max_speed=150, order_by="time", by="van")
        .col_vals_geo_speed(POINT, max_speed=150, order_by="time", units="mph")
        .col_vals_geo_speed(POINT, max_speed=100, order_by="time")
    )
    keys = [_key(validation, i) for i in range(1, 7)]
    assert keys[0] == keys[1]
    assert len({keys[0], *keys[2:]}) == 5


def test_geo_speed_in_other_languages():
    validation = (
        pb.Validate(pl.DataFrame(TRACKS), lang="fr")
        .col_vals_geo_speed(POINT, max_speed=150, order_by="time", by="van", brief=True)
        .col_vals_geo_speed(POINT, max_speed=150000, order_by="time", by="van", na_pass=True)
        .interrogate()
    )
    assert validation.validation_info[0].autobrief == (
        "On s'attend à ce que les points de (`lon`, `lat`) ne se déplacent pas plus vite que "
        "150 km/h le long de chaque trajet."
    )
    assert _note(validation, "geo_speed", 1) == (
        "Lignes plus rapides que 150 km/h depuis la ligne précédente de leur trajet : 2 (la plus "
        "rapide : 6 672 km/h). Lignes au même moment que la ligne précédente de leur trajet, "
        "à un autre endroit : 1. Lignes qui échouent juste après une ligne en échec de leur "
        "trajet, comme la ligne qui suit un seul point erroné (un pic) : 1. Lignes avec une "
        "valeur manquante : 2 (en échec)."
    )
    assert _note(validation, "geo_speed", 2) == (
        "Lignes au même moment que la ligne précédente de leur trajet, à un autre endroit : 1. "
        "Lignes avec une valeur manquante : 2 (réussies avec `na_pass=True`)."
    )
    html = validation.get_step_report(i=1).as_raw_html()
    assert "se déplace à ≤ 150 km/h" in html


# ---------------------------------------------------------------------------
# `col_vals_geo_not_overlapping()`
# ---------------------------------------------------------------------------

# Two rectangles that overlap by 0.5 and a third that touches the second, a rectangle inside
# another (by 0.25), a square twice, a missing value, an empty polygon, a line across the first
# rectangles, an invalid (bowtie) polygon and a rectangle that overlaps one of its triangles (by
# 0.75), and a multipolygon and a rectangle that overlaps both of its squares (by 1 in all)
OVERLAP_WKT = [
    "POLYGON ((0 0, 2 0, 2 1, 0 1, 0 0))",
    "POLYGON ((1.5 0, 3.5 0, 3.5 1, 1.5 1, 1.5 0))",
    "POLYGON ((3.5 0, 5 0, 5 1, 3.5 1, 3.5 0))",
    "POLYGON ((0 2, 2 2, 2 3, 0 3, 0 2))",
    "POLYGON ((0.5 2.25, 1 2.25, 1 2.75, 0.5 2.75, 0.5 2.25))",
    "POLYGON ((10 10, 11 10, 11 11, 10 11, 10 10))",
    "POLYGON ((10 10, 11 10, 11 11, 10 11, 10 10))",
    None,
    "POLYGON EMPTY",
    "LINESTRING (0 0, 5 1)",
    "POLYGON ((20 0, 22 2, 22 0, 20 2, 20 0))",
    "POLYGON ((21.5 0, 23 0, 23 2, 21.5 2, 21.5 0))",
    "MULTIPOLYGON (((30 0, 31 0, 31 1, 30 1, 30 0)), ((32 0, 33 0, 33 1, 32 1, 32 0)))",
    "POLYGON ((30.5 0, 32.5 0, 32.5 1, 30.5 1, 30.5 0))",
]

OVERLAP_REASONS = {
    0: "overlap: 1 row, largest 0.5",
    1: "overlap: 1 row, largest 0.5",
    3: "overlap: 1 row, largest 0.25",
    4: "overlap: 1 row, largest 0.25",
    5: "overlap: 1 row, largest 1",
    6: "overlap: 1 row, largest 1",
    7: "missing",
    8: "empty",
    9: "not a polygon",
    10: "overlap: 1 row, largest 0.75",
    11: "overlap: 1 row, largest 0.75",
    12: "overlap: 1 row, largest 1",
    13: "overlap: 1 row, largest 1",
}

OVERLAP_UNUSABLE = (
    "1 row had a geometry that isn't a polygon or a multipolygon; like missing values, it {0}. 1 "
    "row had an empty geometry; like missing values, it {0}. 1 row had a missing value and {0}."
)


def _overlap_note(validation, i=1):
    # (without the sentence on the area in degrees of a PostGIS geography)
    return _note(validation, "geo_not_overlapping", i).split(" The areas are in square")[0]


@pytest.mark.parametrize("kind", SHAPE_KINDS)
def test_geo_not_overlapping(kind):
    format = _format(kind)
    validation = (
        pb.Validate(_shapes(kind, wkts=OVERLAP_WKT))
        .col_vals_geo_not_overlapping("geom", format=format)
        .col_vals_geo_not_overlapping("geom", format=format, na_pass=True)
        .col_vals_geo_not_overlapping("geom", max_overlap=0.5, format=format)
        .col_vals_geo_not_overlapping("geom", max_overlap=1, format=format)
        .interrogate()
    )
    assert not any(info.eval_error for info in validation.validation_info)
    # (touching polygons pass, and the copies of a polygon, a polygon inside another, an invalid
    # polygon, and a multipolygon as a whole all overlap)
    assert [_units(validation, i) for i in range(1, 5)] == [(1, 13), (4, 10), (5, 9), (11, 3)]
    assert _failing_reasons(validation) == OVERLAP_REASONS
    largest = (
        "The largest overlaps of two different polygons: 1 at (30.75, 0.5) (in UG), 0.75 at "
        "(21.75, 1) (in CD)"
    )
    copies = "2 rows have the same polygon as another row, which they overlap in its whole area."
    assert _overlap_note(validation, 1) == (
        "10 rows have a polygon that overlaps that of another row (5 pairs of rows). "
        f"{largest}, 0.5 at (1.75, 0.5), and 0.25 at (0.75, 2.5). {copies} "
        + OVERLAP_UNUSABLE.format("failed")
    )
    assert _overlap_note(validation, 2).endswith(
        OVERLAP_UNUSABLE.format("passed with `na_pass=True`")
    )
    assert _overlap_note(validation, 3) == (
        "6 rows have a polygon that overlaps that of another row by an area of more than 0.5 (3 "
        f"pairs of rows). {largest.replace(', 0.75', ' and 0.75')}. {copies} "
        + OVERLAP_UNUSABLE.format("failed")
    )
    assert _overlap_note(validation, 4) == (
        "No polygon overlaps that of another row by an area of more than 1. "
        + OVERLAP_UNUSABLE.format("failed")
    )


def test_geo_not_overlapping_undecodable_values():
    tbl = pl.DataFrame({"id": [0, 1, 2], "geom": [OVERLAP_WKT[0], OVERLAP_WKT[1], "POINT (1"]})
    validation = pb.Validate(tbl).col_vals_geo_not_overlapping("geom", format="wkt").interrogate()
    assert _units(validation) == (0, 3)
    assert _note(validation, "geo_not_overlapping").endswith(
        "1 row had a geometry that can't be decoded; like missing values, it failed."
    )
    assert _failing_reasons(validation)[2] == "undecodable"


def test_geo_not_overlapping_of_copies():
    square = "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"
    tbl = pl.DataFrame({"geom": [square] * 3 + ["POLYGON ((0.5 0, 2 0, 2 1, 0.5 1, 0.5 0))"]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_not_overlapping("geom", format="wkt")
        .col_vals_geo_not_overlapping("geom", max_overlap=0.5, format="wkt")
        .interrogate()
    )
    # (each copy overlaps the 2 others and the rectangle, which overlaps the 3 copies)
    assert _units(validation, 1) == (0, 4)
    reasons = validation.get_data_extracts(1, frame=True)["pb_reason_"].to_list()
    assert reasons == ["overlap: 3 rows, largest 1"] * 3 + ["overlap: 3 rows, largest 0.5"]
    assert _note(validation, "geo_not_overlapping", 1) == (
        "4 rows have a polygon that overlaps that of another row (6 pairs of rows). The largest "
        "overlap of two different polygons: 0.5 at (0.75, 0.5). 3 rows have the same polygon as "
        "another row, which they overlap in its whole area."
    )
    # (an overlap of 0.5 is within the tolerance, but the copies overlap in their whole area)
    assert _units(validation, 2) == (1, 3)
    assert _note(validation, "geo_not_overlapping", 2) == (
        "3 rows have a polygon that overlaps that of another row by an area of more than 0.5 (3 "
        "pairs of rows). 3 rows have the same polygon as another row, which they overlap in its "
        "whole area."
    )


def test_geo_not_overlapping_of_points_and_lines_only():
    tbl = pl.DataFrame({"geom": ["POINT (0 0)", "POINT (0 0)", "LINESTRING (0 0, 1 1)"]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_not_overlapping("geom", format="wkt")
        .col_vals_geo_not_overlapping("geom", format="wkt", na_pass=True)
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2)] == [(0, 3), (3, 0)]
    assert _note(validation, "geo_not_overlapping", 1) == (
        "No polygon overlaps that of another row. 3 rows had a geometry that isn't a polygon or a "
        "multipolygon; like missing values, they failed."
    )


def test_geo_not_overlapping_in_segments():
    tbl = pl.DataFrame({"geom": OVERLAP_WKT[:2] * 2, "seg": ["a", "b", "b", "a"]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_not_overlapping("geom", format="wkt", segments="seg")
        .interrogate()
    )
    # (each segment has one of each polygon)
    assert [_units(validation, i) for i in (1, 2)] == [(0, 2), (0, 2)]
    tbl = pl.DataFrame({"geom": OVERLAP_WKT[:2], "seg": ["a", "b"]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_not_overlapping("geom", format="wkt", segments="seg")
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2)] == [(1, 0), (1, 0)]


def test_geo_not_overlapping_lists_the_largest_overlaps():
    # (8 pairs of squares, overlapping by 0.1 to 0.8)
    wkts = []
    for k in range(8):
        x = 10.0 * k
        wkts += [
            f"POLYGON (({x} 0, {x + 1} 0, {x + 1} 1, {x} 1, {x} 0))",
            f"POLYGON (({x + 0.9 - k / 10} 0, {x + 2} 0, {x + 2} 1, {x + 0.9 - k / 10} 1, "
            f"{x + 0.9 - k / 10} 0))",
        ]
    validation = (
        pb.Validate(pl.DataFrame({"geom": wkts}))
        .col_vals_geo_not_overlapping("geom", format="wkt")
        .interrogate()
    )
    note = _note(validation, "geo_not_overlapping")
    assert note.startswith(
        "16 rows have a polygon that overlaps that of another row (8 pairs of rows). The 5 "
        "largest overlaps of two different polygons: 0.8 at "
    )
    assert note.count(" at (") == 5 and "0.4 at" in note and "0.3 at" not in note


def test_geo_not_overlapping_in_a_crs():
    gpd = pytest.importorskip("geopandas")
    squares = [box(0, 0, 2, 2), box(1, 1, 3, 3)]
    validation = (
        pb.Validate(gpd.GeoDataFrame(geometry=squares, crs="EPSG:3857"))
        .col_vals_geo_not_overlapping("geometry")
        .interrogate()
    )
    # (in a projected CRS, the area is in its units, with no countries)
    assert _note(validation, "geo_not_overlapping") == (
        "2 rows have a polygon that overlaps that of another row (1 pair of rows). The largest "
        "overlap of two different polygons: 1 at (1.5, 1.5)."
    )
    validation = (
        pb.Validate(gpd.GeoDataFrame(geometry=squares, crs="EPSG:4326"))
        .col_vals_geo_not_overlapping("geometry")
        .interrogate()
    )
    assert _note(validation, "geo_not_overlapping").endswith(
        "The areas are in square degrees, since the CRS of `geometry` (EPSG:4326) is geographic: "
        "project the geometries first (e.g., with `to_crs()` in `pre=`) for areas in square "
        "metres."
    )


def test_geo_not_overlapping_of_a_large_table_in_duckdb():
    ibis = pytest.importorskip("ibis")
    from pointblank._geo_pairs import _sql_overlaps

    con = ibis.duckdb.connect()
    try:
        con.raw_sql("INSTALL spatial; LOAD spatial;")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"DuckDB's spatial extension isn't available ({e})")
    con.raw_sql(
        "CREATE TABLE t AS SELECT i AS id, ST_MakeEnvelope(i, 0, i + 1.5, 1) AS geom "
        "FROM range(10000) r(i)"
    )
    tbl = con.table("t")

    # The polygons are paired on their bounds in an `IE_JOIN`, not a nested loop
    results, _ = _sql_overlaps(tbl, "geom", "duckdb", 0)
    plan = "\n".join(row[1] for row in con.raw_sql(f"EXPLAIN {ibis.to_sql(results)}").fetchall())
    assert "IE_JOIN" in plan and "NESTED_LOOP" not in plan

    # (each rectangle overlaps the one before and after it by 0.5)
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_not_overlapping("geom")
        .col_vals_geo_not_overlapping("geom", max_overlap=0.5)
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2)] == [(0, 10000), (10000, 0)]
    assert _note(validation, "geo_not_overlapping", 1).startswith(
        "10,000 rows have a polygon that overlaps that of another row (9,999 pairs of rows). "
    )


def test_geo_not_overlapping_of_a_postgis_table_with_a_spatial_index():
    tbl = _geometry_table("postgis", "parcels", OVERLAP_WKT, srid=3857)
    name = tbl.get_name()
    con = _postgis()
    con.raw_sql(f"CREATE INDEX ON {name} USING GIST (geom)").close()
    validation = pb.Validate(con.table(name)).col_vals_geo_not_overlapping("geom").interrogate()
    assert _units(validation) == (1, 13)
    assert _failing_reasons(validation) == OVERLAP_REASONS
    # (in a projected CRS, with no countries)
    assert "1 at (30.75, 0.5), 0.75 at (21.75, 1)," in _note(validation, "geo_not_overlapping")


@pytest.mark.parametrize(
    "arguments",
    [
        {"max_overlap": -1},
        {"max_overlap": True},
        {"max_overlap": float("nan")},
        {"max_overlap": float("inf")},
        {"max_overlap": "1"},
        {"na_pass": None},
        {"format": "geojson"},
    ],
)
def test_geo_not_overlapping_errors(arguments):
    with pytest.raises(ValueError, match=f"{next(iter(arguments))}="):
        pb.Validate(pl.DataFrame({"geom": OVERLAP_WKT})).col_vals_geo_not_overlapping(
            "geom", **arguments
        )


def test_geo_not_overlapping_of_a_point_is_an_error():
    with pytest.raises(ValueError, match="not a `pb.geo.point\\(\\)`"):
        pb.Validate(pl.DataFrame(STORES)).col_vals_geo_not_overlapping(POINT)


def test_geo_not_overlapping_reports():
    validation = (
        pb.Validate(pl.DataFrame({"id": range(14), "geom": OVERLAP_WKT}))
        .col_vals_geo_not_overlapping("geom", format="wkt", brief=True)
        .col_vals_geo_not_overlapping("geom", max_overlap=0.5, format="wkt", brief=True)
        .interrogate()
    )
    assert [info.autobrief for info in validation.validation_info] == [
        "Expect that no polygon of `geom` overlaps that of another row by an area of more than 0.",
        "Expect that no polygon of `geom` overlaps that of another row by an area of more than "
        "0.5.",
    ]
    html = validation.get_tabular_report().as_raw_html()
    assert "NO OVERLAP" in html and "OVERLAP ≤ 0.5" in html
    html = validation.get_step_report(i=2).as_raw_html()
    assert "has no overlap of more than 0.5" in html and "overlap: 1 row, largest 0.75" in html
    assert validation.get_data_extracts(1, frame=True).columns == [
        "_row_num_",
        "id",
        "geom",
        "pb_reason_",
    ]


def _overlaps():
    return (
        pb.Validate(pl.DataFrame({"id": range(14), "geom": OVERLAP_WKT}), tbl_name="parcels")
        .col_vals_geo_not_overlapping("geom", format="wkt")
        .col_vals_geo_not_overlapping("geom", max_overlap=0.5, format="wkt", na_pass=True)
    )


def test_geo_not_overlapping_round_trip(tmp_path):
    validation = _overlaps()
    tbl = pl.DataFrame({"id": range(14), "geom": OVERLAP_WKT})

    code = validation.to_code()
    assert '.col_vals_geo_not_overlapping(columns="geom", format="wkt")' in code
    assert 'columns="geom", max_overlap=0.5, format="wkt", na_pass=True' in code
    namespace = {}
    exec(code.replace("your_data", "data"), {"pb": pb, "data": tbl}, namespace)
    from_code = namespace["validation"].interrogate()

    yaml_str = validation.to_yaml()
    assert "max_overlap: 0.5" in yaml_str and "format: wkt" in yaml_str
    from_yaml = pb.yaml_interrogate(yaml_str, set_tbl=tbl)

    interrogated = validation.interrogate()
    expected = [_units(interrogated, i) for i in (1, 2)]
    assert expected == [(1, 13), (8, 6)]
    assert [_units(from_code, i) for i in (1, 2)] == expected
    assert [_units(from_yaml, i) for i in (1, 2)] == expected

    pb.write_results(interrogated, "parcels.json", path=tmp_path)
    restored = pb.read_results(tmp_path / "parcels.json")
    assert restored.get_json_report() == interrogated.get_json_report()
    assert restored.validation_info[1].values == {"max_overlap": 0.5, "format": "wkt"}
    assert "OVERLAP ≤ 0.5" in restored.get_tabular_report().as_raw_html()


def test_geo_not_overlapping_in_steps_collection_and_step_keys():
    tbl = pl.DataFrame({"id": range(14), "geom": OVERLAP_WKT})
    steps = pb.Steps().col_vals_geo_not_overlapping("geom", max_overlap=0.5, format="wkt")
    validation = pb.Validate(tbl).add_steps(steps).interrogate()
    assert _units(validation) == (5, 9)
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_not_overlapping("geom", format="wkt")
        .col_vals_geo_not_overlapping("geom", max_overlap=0, format="wkt")
        .col_vals_geo_not_overlapping("geom", max_overlap=0.5, format="wkt")
        .col_vals_geo_not_overlapping("geom", format="wkt", na_pass=True)
    )
    keys = [_key(validation, i) for i in range(1, 5)]
    assert keys[0] == keys[1]
    assert len({keys[0], keys[2], keys[3]}) == 3


def test_geo_not_overlapping_in_other_languages():
    tbl = pl.DataFrame({"id": range(14), "geom": OVERLAP_WKT})
    validation = (
        pb.Validate(tbl, lang="fr")
        .col_vals_geo_not_overlapping("geom", format="wkt", brief=True)
        .col_vals_geo_not_overlapping("geom", max_overlap=1, format="wkt", na_pass=True)
        .interrogate()
    )
    assert validation.validation_info[0].autobrief == (
        "On s'attend à ce qu'aucun polygone de `geom` ne chevauche celui d'une autre ligne sur une "
        "surface de plus de 0."
    )
    unusable = (
        "Lignes avec une géométrie qui n'est ni un polygone ni un multipolygone : 1 ({0}). "
        "Lignes avec une géométrie vide : 1 ({0}). Lignes avec une valeur manquante : 1 ({0})."
    )
    assert _note(validation, "geo_not_overlapping", 1) == (
        "Lignes dont le polygone chevauche celui d'une autre ligne de plus de `max_overlap=0` : 10 "
        "(paires de lignes : 5). Les plus grands chevauchements de deux polygones différents : "
        "(30.75, 0.5) (UG): 1; (21.75, 1) (CD): 0.75; (1.75, 0.5): 0.5; (0.75, 2.5): 0.25. Lignes "
        "avec le même polygone qu'une autre ligne (qui se chevauchent sur toute leur surface) : 2. "
        + unusable.format("en échec")
    )
    assert _note(validation, "geo_not_overlapping", 2) == (
        "Aucun polygone ne chevauche celui d'une autre ligne de plus de `max_overlap=1`. "
        + unusable.format("réussies avec `na_pass=True`")
    )
    html = validation.get_step_report(i=1).as_raw_html()
    assert "n'a aucun chevauchement de plus de 0" in html


# ---------------------------------------------------------------------------
# `col_vals_geo_coverage()`
# ---------------------------------------------------------------------------

# A grid of four squares whose first runs 0.1 over the second, a square three times, an invalid
# (bowtie) polygon on its own, a line, an empty polygon, a missing value, a multipolygon with a
# polygon over each of its parts (poking 0.1 into it), and two rectangles that overlap by 0.05
COVERAGE_WKT = [
    "POLYGON ((0 0, 1.1 0, 1.1 1, 0 1, 0 0))",
    "POLYGON ((1 0, 2 0, 2 1, 1 1, 1 0))",
    "POLYGON ((0 1, 1 1, 1 2, 0 2, 0 1))",
    "POLYGON ((1 1, 2 1, 2 2, 1 2, 1 1))",
    "POLYGON ((5 5, 6 5, 6 6, 5 6, 5 5))",
    "POLYGON ((5 5, 6 5, 6 6, 5 6, 5 5))",
    "POLYGON ((5 5, 6 5, 6 6, 5 6, 5 5))",
    "POLYGON ((10 0, 11 1, 11 0, 10 1, 10 0))",
    "LINESTRING (0 0, 1 1)",
    "POLYGON EMPTY",
    None,
    "MULTIPOLYGON (((20 0, 23 0, 23 1, 20 1, 20 0)), ((30 0, 31 0, 31 1, 30 1, 30 0)))",
    "POLYGON ((20.5 1, 21 0.9, 21.5 1, 21.5 2, 20.5 2, 20.5 1))",
    "POLYGON ((30.2 1, 30.5 0.9, 30.8 1, 30.8 2, 30.2 2, 30.2 1))",
    "POLYGON ((-0.5 -3, 0.25 -3, 0.25 -2, -0.5 -2, -0.5 -3))",
    "POLYGON ((0.2 -3, 1 -3, 1 -2, 0.2 -2, 0.2 -3))",
]

COVERAGE_REASONS = {
    0: "coverage: invalid edges 3.2 long, from (0, 0)",
    1: "coverage: invalid edges 2 long, from (1, 1)",
    2: "coverage: invalid edges 1 long, from (0, 1)",
    4: "coverage: invalid edges 4 long, from (5, 5)",
    5: "coverage: invalid edges 4 long, from (5, 5)",
    6: "coverage: invalid edges 4 long, from (5, 5)",
    8: "not a polygon",
    9: "empty",
    10: "missing",
    11: "coverage: invalid edges 4 long, from (23, 1)",
    12: "coverage: invalid edges 3.02 long, from (20.5, 2)",
    13: "coverage: invalid edges 2.632 long, from (30.2, 2)",
    14: "coverage: invalid edges 2.5 long, from (-0.5, -3)",
    15: "coverage: invalid edges 2.6 long, from (1, -2)",
}

COVERAGE_NOTE = (
    "11 rows have a polygon whose edges aren't valid in a coverage of the column's polygons{0}. "
    "The 5 polygons (other than copies) with the longest invalid edges: 4 long from (23, 1) (in "
    "CD), 3.2 long from (0, 0), 3.02 long from (20.5, 2) (in CD), 2.632 long from (30.2, 2) (in "
    "CD), and 2.6 long from (1, -2). To make the polygons a valid coverage, clean them with "
    "shapely's `coverage_clean()` or DuckDB's `ST_CoverageClean()`. 3 rows have the same polygon "
    "as another row, so all of their edges are invalid. "
)

COVERAGE_UNUSABLE = OVERLAP_UNUSABLE

# Two squares and, beside them, one 0.01 narrower, which leaves a gap of 0.01 between it and the
# square to its right; the two others meet along a shared edge
NARROW_WKT = [
    "POLYGON ((0 0, 0.99 0, 0.99 1, 0 1, 0 0))",
    "POLYGON ((1 0, 2 0, 2 1, 1 1, 1 0))",
    "POLYGON ((0 1, 1 1, 1 2, 0 2, 0 1))",
    "POLYGON ((1 1, 2 1, 2 2, 1 2, 1 1))",
]


def _coverage_note(validation, i=1):
    # (without the sentence on the lengths in degrees of a PostGIS geography)
    return _note(validation, "geo_coverage", i).split(" The lengths are in degrees")[0]


@pytest.mark.parametrize("kind", SHAPE_KINDS)
def test_geo_coverage(kind):
    format = _format(kind)
    validation = (
        pb.Validate(_shapes(kind, wkts=COVERAGE_WKT))
        .col_vals_geo_coverage("geom", format=format)
        .col_vals_geo_coverage("geom", format=format, na_pass=True)
        .col_vals_geo_coverage("geom", gap_width=0.5, format=format)
        .interrogate()
    )
    assert not any(info.eval_error for info in validation.validation_info)
    # (the square that meets its neighbours with their vertices and the invalid polygon on its
    # own pass; the copies of a polygon, and a multipolygon as a whole, fail)
    assert [_units(validation, i) for i in range(1, 4)] == [(2, 14), (5, 11), (2, 14)]
    assert _failing_reasons(validation) == COVERAGE_REASONS
    assert _coverage_note(validation, 1) == (
        COVERAGE_NOTE.format("") + COVERAGE_UNUSABLE.format("failed")
    )
    assert _coverage_note(validation, 2) == (
        COVERAGE_NOTE.format("") + COVERAGE_UNUSABLE.format("passed with `na_pass=True`")
    )
    assert _coverage_note(validation, 3) == (
        COVERAGE_NOTE.format(" (with no gap narrower than 0.5)")
        + COVERAGE_UNUSABLE.format("failed")
    )


@pytest.mark.parametrize("kind", ["wkt", "duckdb", "postgis"])
def test_geo_coverage_of_a_gap(kind):
    tbl = _shapes(kind, wkts=NARROW_WKT)
    format = _format(kind)
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_coverage("geom", format=format)
        .col_vals_geo_coverage("geom", gap_width=0.005, format=format)
        .col_vals_geo_coverage("geom", gap_width=0.5, format=format)
        .col_vals_geo_coverage("geom", gap_width=1, format=format)
        .interrogate()
    )
    # (the narrow square fails, since it meets the square above it without its vertices, and
    # the square to the right of the gap fails only with a `gap_width` above the gap's width and
    # below the width of the polygons: from 1, the gap isn't found)
    assert [_units(validation, i) for i in range(1, 5)] == [(2, 2), (2, 2), (1, 3), (2, 2)]
    gap = "coverage: invalid edges 1 long, from (1, 1)"
    assert gap not in _failing_reasons(validation, 2).values()
    assert _failing_reasons(validation, 3) == {
        0: "coverage: invalid edges 1.99 long, from (0.99, 0)",
        1: gap,
        2: "coverage: invalid edges 1 long, from (0, 1)",
    }
    assert _note(validation, "geo_coverage", 1) == (
        "2 rows have a polygon whose edges aren't valid in a coverage of the column's polygons. "
        "The polygons with the longest invalid edges: 1.99 long from (0.99, 0) and 1 long from "
        "(0, 1). To make the polygons a valid coverage, clean them with shapely's "
        "`coverage_clean()` or DuckDB's `ST_CoverageClean()`."
    )
    assert _note(validation, "geo_coverage", 3).startswith(
        "3 rows have a polygon whose edges aren't valid in a coverage of the column's polygons "
        "(with no gap narrower than 0.5). The polygons with the longest invalid edges: 1.99 long "
        "from (0.99, 0), 1 long from (0, 1), and 1 long from (1, 1). "
    )


def test_geo_coverage_with_a_gap_width_wider_than_the_polygons():
    # (parcels of 100 by 50, with a gap of 0.2 between the two on the right)
    parcels = [
        "POLYGON ((1000 2000, 1100 2000, 1100 2050, 1000 2050, 1000 2000))",
        "POLYGON ((1100 2000, 1200 2000, 1200 2050, 1100 2050, 1100 2000))",
        "POLYGON ((1000 2050, 1100 2050, 1100 2100, 1000 2100, 1000 2050))",
        "POLYGON ((1100.2 2050, 1200 2050, 1200 2100, 1100.2 2100, 1100.2 2050))",
    ]
    tbl = pl.DataFrame({"id": range(4), "geom": parcels})
    validation = pb.Validate(tbl)
    for gap_width in (0, 0.5, 60, 100):
        validation = validation.col_vals_geo_coverage("geom", gap_width=gap_width, format="wkt")
    validation = validation.interrogate()
    assert [_units(validation, i) for i in range(1, 5)] == [(2, 2), (1, 3), (0, 4), (2, 2)]
    # (with a `gap_width` wider than the parcels, the space around them is taken for a gap, so
    # their outer edges fail; with one wider still, the gap isn't found)
    assert (
        _failing_reasons(validation, 3)[0] == "coverage: invalid edges 100 long, from (1000, 2000)"
    )
    assert _failing_reasons(validation, 4) == _failing_reasons(validation, 1)


def test_geo_coverage_undecodable_values():
    tbl = pl.DataFrame({"id": [0, 1, 2], "geom": [NARROW_WKT[1], NARROW_WKT[3], "POINT (1"]})
    validation = pb.Validate(tbl).col_vals_geo_coverage("geom", format="wkt").interrogate()
    assert _units(validation) == (2, 1)
    assert _note(validation, "geo_coverage") == (
        "The polygons form a valid coverage. 1 row had a geometry that can't be decoded; like "
        "missing values, it failed."
    )
    assert _failing_reasons(validation)[2] == "undecodable"


def test_geo_coverage_of_copies():
    square = "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"
    tbl = pl.DataFrame({"geom": [square] * 3 + ["POLYGON ((1 0, 2 0, 2 1, 1 1, 1 0))"]})
    validation = pb.Validate(tbl).col_vals_geo_coverage("geom", format="wkt").interrogate()
    # (the copies fail, and the square beside them, which meets them along an edge, passes)
    assert _units(validation) == (1, 3)
    reasons = validation.get_data_extracts(1, frame=True)["pb_reason_"].to_list()
    assert reasons == ["coverage: invalid edges 4 long, from (0, 0)"] * 3
    assert _note(validation, "geo_coverage") == (
        "3 rows have a polygon whose edges aren't valid in a coverage of the column's polygons. "
        "To make the polygons a valid coverage, clean them with shapely's `coverage_clean()` or "
        "DuckDB's `ST_CoverageClean()`. 3 rows have the same polygon as another row, so all of "
        "their edges are invalid."
    )


def test_geo_coverage_of_points_and_lines_only():
    tbl = pl.DataFrame({"geom": ["POINT (0 0)", "POINT (0 0)", "LINESTRING (0 0, 1 1)"]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_coverage("geom", format="wkt")
        .col_vals_geo_coverage("geom", format="wkt", na_pass=True)
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2)] == [(0, 3), (3, 0)]
    assert _note(validation, "geo_coverage", 1) == (
        "The polygons form a valid coverage. 3 rows had a geometry that isn't a polygon or a "
        "multipolygon; like missing values, they failed."
    )


def test_geo_coverage_in_segments():
    tbl = pl.DataFrame({"geom": COVERAGE_WKT[:2] * 2, "seg": ["a", "b", "b", "a"]})
    validation = (
        pb.Validate(tbl).col_vals_geo_coverage("geom", format="wkt", segments="seg").interrogate()
    )
    # (each segment has one of each polygon)
    assert [_units(validation, i) for i in (1, 2)] == [(0, 2), (0, 2)]
    tbl = pl.DataFrame({"geom": COVERAGE_WKT[:2], "seg": ["a", "b"]})
    validation = (
        pb.Validate(tbl).col_vals_geo_coverage("geom", format="wkt", segments="seg").interrogate()
    )
    assert [_units(validation, i) for i in (1, 2)] == [(1, 0), (1, 0)]


def test_geo_coverage_lists_the_longest_invalid_edges():
    # (8 pairs of squares, overlapping by 0.1 to 0.8)
    wkts = []
    for k in range(8):
        x = 10.0 * k
        wkts += [
            f"POLYGON (({x} 0, {x + 1} 0, {x + 1} 1, {x} 1, {x} 0))",
            f"POLYGON (({x + 0.9 - k / 10} 0, {x + 2} 0, {x + 2} 1, {x + 0.9 - k / 10} 1, "
            f"{x + 0.9 - k / 10} 0))",
        ]
    validation = (
        pb.Validate(pl.DataFrame({"geom": wkts}))
        .col_vals_geo_coverage("geom", format="wkt")
        .interrogate()
    )
    note = _note(validation, "geo_coverage")
    assert note.startswith(
        "16 rows have a polygon whose edges aren't valid in a coverage of the column's polygons. "
        "The 5 polygons with the longest invalid edges: 4.6 long from (72, 1), "
    )
    assert note.count(" long from (") == 5 and "3.8 long from" in note


def test_geo_coverage_in_a_crs():
    gpd = pytest.importorskip("geopandas")
    squares = [box(0, 0, 2, 2), box(1, 1, 3, 3)]
    validation = (
        pb.Validate(gpd.GeoDataFrame(geometry=squares, crs="EPSG:3857"))
        .col_vals_geo_coverage("geometry")
        .interrogate()
    )
    # (in a projected CRS, the length is in its units, with no countries)
    assert _note(validation, "geo_coverage") == (
        "2 rows have a polygon whose edges aren't valid in a coverage of the column's polygons. "
        "The polygons with the longest invalid edges: 4 long from (2, 0) and 4 long from (1, 3). "
        "To make the polygons a valid coverage, clean them with shapely's `coverage_clean()` or "
        "DuckDB's `ST_CoverageClean()`."
    )
    validation = (
        pb.Validate(gpd.GeoDataFrame(geometry=squares, crs="EPSG:4326"))
        .col_vals_geo_coverage("geometry")
        .interrogate()
    )
    assert _note(validation, "geo_coverage").endswith(
        "The lengths are in degrees, since the CRS of `geometry` (EPSG:4326) is geographic: "
        "project the geometries first (e.g., with `to_crs()` in `pre=`) for lengths in metres."
    )


@pytest.mark.parametrize("kind", ["wkt", "duckdb", "postgis"])
def test_geo_coverage_of_large_coordinates(kind):
    # (two squares of about 100 by 100 in a projected CRS, which overlap by 0.01)
    wkts = [
        "POLYGON ((100000.1 4000000.3, 100100 4000000.3, 100100 4000100, 100000.1 4000100, "
        "100000.1 4000000.3))",
        "POLYGON ((100099.99 4000000.3, 100200 4000000.3, 100200 4000100, 100099.99 4000100, "
        "100099.99 4000000.3))",
    ]
    if kind == "wkt":
        tbl = pl.DataFrame({"id": [0, 1], "geom": wkts})
    else:
        tbl = _geometry_table(kind, "big", wkts, srid=3857 if kind == "postgis" else None)
    validation = pb.Validate(tbl).col_vals_geo_coverage("geom", format=_format(kind)).interrogate()
    assert _failing_reasons(validation) == {
        0: "coverage: invalid edges 299.5 long, from (100000.1, 4000000.3)",
        1: "coverage: invalid edges 299.7 long, from (100200, 4000100)",
    }
    assert "299.7 long from (100200, 4000100) and 299.5 long from (100000.1, 4000000.3)." in (
        _note(validation, "geo_coverage")
    )


def _without_coverage_function(monkeypatch):
    # (the lookup path, as for DuckDB 1.2 and PostGIS before 3.4 (or with GEOS before 3.12))
    monkeypatch.setattr("pointblank._geo_pairs._sql_has_coverage", lambda native, backend: False)


@pytest.mark.parametrize("wkts", [COVERAGE_WKT, NARROW_WKT])
def test_geo_coverage_in_duckdb_without_its_coverage_function(wkts, monkeypatch):
    from pointblank._geo_pairs import _sql_has_coverage

    tbl = _shapes("duckdb", wkts=wkts)

    def results():
        validation = (
            pb.Validate(tbl)
            .col_vals_geo_coverage("geom")
            .col_vals_geo_coverage("geom", gap_width=0.5, na_pass=True)
            .interrogate()
        )
        return [
            (
                _units(validation, i),
                _failing_reasons(validation, i),
                _note(validation, "geo_coverage", i),
            )
            for i in (1, 2)
        ]

    # The polygons are checked in DuckDB (from 1.5) or, through a lookup, in shapely, with the
    # same results
    native = results()
    if not _sql_has_coverage(tbl, "duckdb"):  # pragma: no cover
        pytest.skip("DuckDB has no `ST_CoverageInvalidEdges()` before 1.5")
    _without_coverage_function(monkeypatch)
    assert results() == native


def test_geo_coverage_of_a_large_table_in_duckdb():
    ibis = pytest.importorskip("ibis")

    con = ibis.duckdb.connect()
    try:
        con.raw_sql("INSTALL spatial; LOAD spatial;")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"DuckDB's spatial extension isn't available ({e})")
    # (a row of squares that meet along their edges, and a row of rectangles that each overlap
    # the one before and after it by 0.5)
    con.raw_sql(
        "CREATE TABLE t AS SELECT i AS id, ST_MakeEnvelope(i, 0, i + 1, 1) AS geom "
        "FROM range(10000) r(i) UNION ALL SELECT 10000 + i, ST_MakeEnvelope(i, 5, i + 1.5, 6) "
        "FROM range(10000) r(i)"
    )
    validation = (
        pb.Validate(con.table("t"))
        .col_vals_geo_coverage("geom")
        .col_vals_geo_coverage("geom", segments=("id", [0]))
        .interrogate()
    )
    assert _units(validation, 1) == (10000, 10000)
    assert _note(validation, "geo_coverage", 1).startswith(
        "10,000 rows have a polygon whose edges aren't valid in a coverage of the column's "
        "polygons. "
    )
    # (each rectangle between two others has all of its edges invalid)
    assert _failing_reasons(validation)[10001] == "coverage: invalid edges 5 long, from (1, 5)"


def test_geo_coverage_of_a_postgis_table_with_a_spatial_index():
    tbl = _geometry_table("postgis", "parcels", COVERAGE_WKT, srid=3857)
    name = tbl.get_name()
    con = _postgis()
    con.raw_sql(f"CREATE INDEX ON {name} USING GIST (geom)").close()
    validation = pb.Validate(con.table(name)).col_vals_geo_coverage("geom").interrogate()
    assert _units(validation) == (2, 14)
    assert _failing_reasons(validation) == COVERAGE_REASONS
    # (in a projected CRS, with no countries)
    assert "4 long from (23, 1), 3.2 long from (0, 0)," in _note(validation, "geo_coverage")


@pytest.mark.parametrize(
    "arguments",
    [
        {"gap_width": -1},
        {"gap_width": True},
        {"gap_width": float("nan")},
        {"gap_width": float("inf")},
        {"gap_width": "1"},
        {"na_pass": None},
        {"format": "geojson"},
    ],
)
def test_geo_coverage_errors(arguments):
    with pytest.raises(ValueError, match=f"{next(iter(arguments))}="):
        pb.Validate(pl.DataFrame({"geom": COVERAGE_WKT})).col_vals_geo_coverage("geom", **arguments)


def test_geo_coverage_of_a_point_is_an_error():
    with pytest.raises(ValueError, match="not a `pb.geo.point\\(\\)`"):
        pb.Validate(pl.DataFrame(STORES)).col_vals_geo_coverage(POINT)


def test_geo_coverage_reports():
    validation = (
        pb.Validate(pl.DataFrame({"id": range(16), "geom": COVERAGE_WKT}))
        .col_vals_geo_coverage("geom", format="wkt", brief=True)
        .col_vals_geo_coverage("geom", gap_width=0.5, format="wkt", brief=True)
        .interrogate()
    )
    assert [info.autobrief for info in validation.validation_info] == [
        "Expect that the polygons of `geom` form a valid coverage, with no gap narrower than 0.",
        "Expect that the polygons of `geom` form a valid coverage, with no gap narrower than 0.5.",
    ]
    html = validation.get_tabular_report().as_raw_html()
    assert "COVERAGE" in html and "GAP 0.5" in html
    html = validation.get_step_report(i=2).as_raw_html()
    assert "is a valid coverage, with no gap < 0.5" in html
    assert "coverage: invalid edges 3.2 long, from (0, 0)" in html
    assert validation.get_data_extracts(1, frame=True).columns == [
        "_row_num_",
        "id",
        "geom",
        "pb_reason_",
    ]


def _coverages():
    return (
        pb.Validate(pl.DataFrame({"id": range(16), "geom": COVERAGE_WKT}), tbl_name="parcels")
        .col_vals_geo_coverage("geom", format="wkt")
        .col_vals_geo_coverage("geom", gap_width=0.5, format="wkt", na_pass=True)
    )


def test_geo_coverage_round_trip(tmp_path):
    validation = _coverages()
    tbl = pl.DataFrame({"id": range(16), "geom": COVERAGE_WKT})

    code = validation.to_code()
    assert '.col_vals_geo_coverage(columns="geom", format="wkt")' in code
    assert 'columns="geom", gap_width=0.5, format="wkt", na_pass=True' in code
    namespace = {}
    exec(code.replace("your_data", "data"), {"pb": pb, "data": tbl}, namespace)
    from_code = namespace["validation"].interrogate()

    yaml_str = validation.to_yaml()
    assert "gap_width: 0.5" in yaml_str and "format: wkt" in yaml_str
    from_yaml = pb.yaml_interrogate(yaml_str, set_tbl=tbl)

    interrogated = validation.interrogate()
    expected = [_units(interrogated, i) for i in (1, 2)]
    assert expected == [(2, 14), (5, 11)]
    assert [_units(from_code, i) for i in (1, 2)] == expected
    assert [_units(from_yaml, i) for i in (1, 2)] == expected

    pb.write_results(interrogated, "parcels.json", path=tmp_path)
    restored = pb.read_results(tmp_path / "parcels.json")
    assert restored.get_json_report() == interrogated.get_json_report()
    assert restored.validation_info[1].values == {"gap_width": 0.5, "format": "wkt"}
    assert "GAP 0.5" in restored.get_tabular_report().as_raw_html()


def test_geo_coverage_in_steps_collection_and_step_keys():
    tbl = pl.DataFrame({"id": range(4), "geom": NARROW_WKT})
    steps = pb.Steps().col_vals_geo_coverage("geom", gap_width=0.5, format="wkt")
    validation = pb.Validate(tbl).add_steps(steps).interrogate()
    assert _units(validation) == (1, 3)
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_coverage("geom", format="wkt")
        .col_vals_geo_coverage("geom", gap_width=0, format="wkt")
        .col_vals_geo_coverage("geom", gap_width=0.5, format="wkt")
        .col_vals_geo_coverage("geom", format="wkt", na_pass=True)
    )
    keys = [_key(validation, i) for i in range(1, 5)]
    assert keys[0] == keys[1]
    assert len({keys[0], keys[2], keys[3]}) == 3


def test_geo_coverage_in_other_languages():
    tbl = pl.DataFrame({"id": range(16), "geom": COVERAGE_WKT})
    validation = (
        pb.Validate(tbl, lang="fr")
        .col_vals_geo_coverage("geom", format="wkt", brief=True)
        .col_vals_geo_coverage("geom", gap_width=0.5, format="wkt", na_pass=True)
        .col_vals_geo_coverage("geom", gap_width=0.5, format="wkt", segments=("id", [3]))
        .interrogate()
    )
    assert validation.validation_info[0].autobrief == (
        "On s'attend à ce que les polygones de `geom` forment une couverture valide, sans "
        "interstice plus étroit que 0."
    )
    unusable = (
        "Lignes avec une géométrie qui n'est ni un polygone ni un multipolygone : 1 ({0}). "
        "Lignes avec une géométrie vide : 1 ({0}). Lignes avec une valeur manquante : 1 ({0})."
    )
    found = (
        "Lignes dont le polygone a des arêtes non valides dans la couverture (`gap_width={0}`) : "
        "11. Les polygones aux plus longues arêtes non valides : (23, 1) (CD): 4; (0, 0): 3.2; "
        "(20.5, 2) (CD): 3.02; (30.2, 2) (CD): 2.632; (1, -2): 2.6. Pour que les polygones "
        "forment une couverture valide, nettoyez-les avec `coverage_clean()` de shapely ou "
        "`ST_CoverageClean()` de DuckDB. Lignes avec le même polygone qu'une autre ligne (dont "
        "toutes les arêtes sont non valides) : 3. "
    )
    assert _note(validation, "geo_coverage", 1) == found.format(0) + unusable.format("en échec")
    assert _note(validation, "geo_coverage", 2) == (
        found.format(0.5) + unusable.format("réussies avec `na_pass=True`")
    )
    assert _note(validation, "geo_coverage", 3) == (
        "Les polygones forment une couverture valide (`gap_width=0.5`)."
    )
    html = validation.get_step_report(i=1).as_raw_html()
    assert "est une couverture valide, sans interstice < 0" in html


# ---------------------------------------------------------------------------
# `col_vals_geo_coverage(match_vertices=False)`
# ---------------------------------------------------------------------------

# (of `COVERAGE_WKT`: the overlaps more than a sliver, with no edges that are invalid only because
# their vertices don't match)
UNMATCHED_REASONS = {
    0: "coverage: overlap 0.1, from (1, 0)",
    1: "coverage: overlap 0.1, from (1, 0)",
    4: "coverage: overlap 1, from (5, 5)",
    5: "coverage: overlap 1, from (5, 5)",
    6: "coverage: overlap 1, from (5, 5)",
    8: "not a polygon",
    9: "empty",
    10: "missing",
    11: "coverage: overlap 0.05, from (20.5, 1)",
    12: "coverage: overlap 0.05, from (20.5, 1)",
    13: "coverage: overlap 0.03, from (30.2, 1)",
    14: "coverage: overlap 0.05, from (0.2, -3)",
    15: "coverage: overlap 0.05, from (0.2, -3)",
}

UNMATCHED_NOTE = (
    "10 rows have a polygon that overlaps that of another row{0}. The largest overlaps of two "
    "different polygons: 0.1 at (1, 0), 0.05 at (0.2, -3), 0.05 at (20.5, 1) (in CD), and 0.03 at "
    "(30.2, 1) (in CD). To make the polygons a valid coverage, clean them with shapely's "
    "`coverage_clean()` or DuckDB's `ST_CoverageClean()`. 3 rows have the same polygon as another "
    "row, which they overlap in its whole area. "
)


def _unmatched(tbl, *gap_widths, format=None, **arguments):
    validation = pb.Validate(tbl)
    for gap_width in gap_widths:
        validation = validation.col_vals_geo_coverage(
            "geom", gap_width=gap_width, match_vertices=False, format=format, **arguments
        )
    return validation.interrogate()


def _unmatched_note(validation, i=1):
    # (without the sentences on the lengths and the areas in degrees of a PostGIS geography)
    note = _note(validation, "geo_coverage", i)
    return note.split(" The lengths are in degrees")[0].split(" The areas are in square degrees")[0]


@pytest.mark.parametrize("kind", SHAPE_KINDS)
def test_geo_coverage_with_any_vertices(kind):
    format = _format(kind)
    tbl = _shapes(kind, wkts=COVERAGE_WKT)
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_coverage("geom", match_vertices=False, format=format)
        .col_vals_geo_coverage("geom", match_vertices=False, format=format, na_pass=True)
        .col_vals_geo_coverage("geom", gap_width=0.5, match_vertices=False, format=format)
        .interrogate()
    )
    assert not any(info.eval_error for info in validation.validation_info)
    # (the grid of four squares, whose vertices don't all match, fails only for the overlap of its
    # first square, and the invalid polygon on its own passes)
    assert [_units(validation, i) for i in range(1, 4)] == [(3, 13), (6, 10), (3, 13)]
    assert _failing_reasons(validation) == UNMATCHED_REASONS
    assert _failing_reasons(validation, 3) == UNMATCHED_REASONS
    assert _unmatched_note(validation, 1) == (
        UNMATCHED_NOTE.format("") + COVERAGE_UNUSABLE.format("failed")
    )
    assert _unmatched_note(validation, 2) == (
        UNMATCHED_NOTE.format("") + COVERAGE_UNUSABLE.format("passed with `na_pass=True`")
    )
    assert _unmatched_note(validation, 3) == (
        UNMATCHED_NOTE.format(" or runs along a gap narrower than 0.5")
        + COVERAGE_UNUSABLE.format("failed")
    )


def _grid_wkt(shrink=0.0, extra=False, jitter=0.0):
    # A grid of 3 by 3 squares whose middle one is shrunk by `shrink` (which leaves a gap around
    # it), and has, with `extra=True`, a vertex in the middle of each side that its neighbours
    # don't have (the one at the bottom `jitter` above it)
    squares = []
    for row in range(3):
        for column in range(3):
            if (row, column) != (1, 1):
                squares.append(box(column, row, column + 1, row + 1).wkt)
                continue
            x0, y0, x1, y1 = 1 + shrink, 1 + shrink, 2 - shrink, 2 - shrink
            if not extra:
                squares.append(box(x0, y0, x1, y1).wkt)
                continue
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            ring = [(x0, y0), (x, y0 + jitter), (x1, y0), (x1, y), (x1, y1), (x, y1), (x0, y1)]
            squares.append(Polygon([*ring, (x0, y)]).wkt)
    return squares


SHRUNK_GAP = "coverage: gap 0.005006 wide, from (1, 1)"

# The probe cases of `gap_width=0.05`: the failing rows, and their reasons (the middle square's
# four neighbours fail along its gap, and the squares at the corners, which touch the gap only at
# a point, pass)
UNMATCHED_CASES = {
    "grid": (_grid_wkt(), {}),
    "shrunk": (_grid_wkt(shrink=0.005), dict.fromkeys([1, 3, 4, 5, 7], SHRUNK_GAP)),
    "extra vertices": (_grid_wkt(extra=True), {}),
    "extra vertices, shrunk": (
        _grid_wkt(shrink=0.005, extra=True),
        dict.fromkeys([1, 3, 4, 5, 7], SHRUNK_GAP),
    ),
    "a vertex off by 1e-11": (_grid_wkt(extra=True, jitter=1e-11), {}),
    "two apart": (
        [box(0, 0, 1, 1).wkt, box(1.01, 0, 2, 1).wkt],
        dict.fromkeys([0, 1], "coverage: gap 0.01 wide, from (1, 0)"),
    ),
    "a wedge": (
        [box(0, 0, 1, 1).wkt, Polygon([(1, 0), (2, 0), (2, 1), (1.02, 1)]).wkt],
        dict.fromkeys([0, 1], "coverage: gap 0.009999 wide, from (1, 0)"),
    ),
    "a slit": (
        [box(0, 0, 1, 1).wkt, box(1.003, 0, 2, 1).wkt, box(0, 1.2, 2, 2.2).wkt],
        dict.fromkeys([0, 1], "coverage: gap 0.003 wide, from (1, 0)"),
    ),
    "at a corner": ([box(0, 0, 1, 1).wkt, box(1, 1, 2, 2).wkt], {}),
    "in a hole": (
        [
            Polygon(box(0, 0, 3, 3).exterior, [box(1, 1, 2, 2.5).exterior.coords]).wkt,
            box(1, 1, 2, 2).wkt,
        ],
        {},
    ),
    "an overlap": (
        [box(0, 0, 1, 1).wkt, box(0.9, 0, 2, 1).wkt],
        dict.fromkeys([0, 1], "coverage: overlap 0.1, from (0.9, 0)"),
    ),
    "a copy": (
        [box(0, 0, 1, 1).wkt, box(0, 0, 1, 1).wkt, box(1, 0, 2, 1).wkt],
        dict.fromkeys([0, 1], "coverage: overlap 1, from (0, 0)"),
    ),
    "noise": (
        [box(0, 0, 1, 1).wkt, Polygon([(1 + 1e-12, 0), (2, 0), (2, 1), (1 - 1e-12, 1)]).wkt],
        {},
    ),
}


@pytest.mark.parametrize("case", UNMATCHED_CASES)
@pytest.mark.parametrize("kind", ["wkt", "geopandas", "duckdb", "postgis"])
def test_geo_coverage_with_any_vertices_of_the_probe_cases(case, kind):
    wkts, reasons = UNMATCHED_CASES[case]
    validation = _unmatched(_shapes(kind, wkts=wkts), 0.05, format=_format(kind))
    assert _failing_reasons(validation) == reasons


def test_geo_coverage_with_any_vertices_and_a_wider_gap_width():
    # (a grid with a gap around its middle square, two squares 0.01 apart, a wedge that widens to
    # 0.02, and a slit of 0.003)
    wkts = _grid_wkt(shrink=0.005)
    for x, right in [
        (10, box(11.01, 0, 12, 1)),
        (20, Polygon([(21, 0), (22, 0), (22, 1), (21.02, 1)])),
        (30, box(31.003, 0, 32, 1)),
    ]:
        wkts += [box(x, 0, x + 1, 1).wkt, right.wkt]
    gap_widths = [0, 0.002, 0.004, 0.006, 0.008, 0.012, 0.03, 0.5, 3, 20]
    validation = _unmatched(
        pl.DataFrame({"id": range(15), "geom": wkts}), *gap_widths, format="wkt"
    )
    failing = [set(_failing_reasons(validation, i)) for i in range(1, len(gap_widths) + 1)]
    # (a row that fails with a `gap_width` fails with every wider one: the wedge is found from its
    # narrow end, and, with one of 20, the space between the polygons is taken for a gap)
    assert all(narrower <= wider for narrower, wider in zip(failing, failing[1:]))
    assert [len(rows) for rows in failing] == [0, 2, 4, 9, 9, 11, 11, 11, 11, 12]
    assert _failing_reasons(validation, 2) == dict.fromkeys(
        [11, 12], "coverage: gap 0.0009003 wide, from (21, 0.0001)"
    )
    assert _failing_reasons(validation, 7)[11] == "coverage: gap 0.009999 wide, from (21, 0.0001)"
    assert _failing_reasons(validation, 10)[2] == "coverage: gap 1 wide, from (3, 0)"


def test_geo_coverage_with_any_vertices_along_a_gap_but_not_at_a_corner():
    # (the parcels of the example, with the gap of 0.2 between the two at the top; the one at the
    # bottom left touches the gap only at its corner)
    parcels = [
        "POLYGON ((1000 2000, 1100 2000, 1100 2050, 1000 2050, 1000 2000))",
        "POLYGON ((1100 2000, 1200 2000, 1200 2050, 1100 2050, 1100 2000))",
        "POLYGON ((1000 2050, 1100 2050, 1100 2100, 1000 2100, 1000 2050))",
        "POLYGON ((1100.2 2050, 1200 2050, 1200 2100, 1100.2 2100, 1100.2 2050))",
    ]
    gap = "coverage: gap 0.2 wide, from (1100, 2050)"
    validation = _unmatched(pl.DataFrame({"id": range(4), "geom": parcels}), 0, 0.5, format="wkt")
    assert [_units(validation, i) for i in (1, 2)] == [(4, 0), (1, 3)]
    # (the one at the bottom right borders the end of the gap, along all of its width)
    assert _failing_reasons(validation, 2) == dict.fromkeys([1, 2, 3], gap)
    assert _note(validation, "geo_coverage", 1) == "No polygon overlaps that of another row."
    assert _note(validation, "geo_coverage", 2) == (
        "3 rows have a polygon that overlaps that of another row or runs along a gap narrower than "
        "0.5. The widest gap: 0.2 wide at (1100, 2050). To make the polygons a valid coverage, "
        "clean them with shapely's `coverage_clean()` or DuckDB's `ST_CoverageClean()`."
    )

    # With the bottom ones meeting at 1100.15, the one on the right borders 0.05 of the end of the
    # gap, which is less than half its width, and passes
    parcels[0] = "POLYGON ((1000 2000, 1100.15 2000, 1100.15 2050, 1000 2050, 1000 2000))"
    parcels[1] = "POLYGON ((1100.15 2000, 1200 2000, 1200 2050, 1100.15 2050, 1100.15 2000))"
    validation = _unmatched(pl.DataFrame({"id": range(4), "geom": parcels}), 0.5, format="wkt")
    assert _failing_reasons(validation) == dict.fromkeys([0, 2, 3], gap)

    # (a square that meets the end of a narrow gap along its edge fails, and one that touches it
    # at a corner passes)
    validation = _unmatched(pl.DataFrame({"id": range(4), "geom": NARROW_WKT}), 0.5, format="wkt")
    assert _failing_reasons(validation) == dict.fromkeys(
        [0, 1, 2], "coverage: gap 0.01 wide, from (0.99, 0)"
    )


def test_geo_coverage_with_any_vertices_lists_the_widest_gaps_and_the_largest_overlaps():
    # (8 pairs of squares, 0.01 to 0.08 apart, and 8 pairs, overlapping by 0.1 to 0.8)
    wkts = []
    for k in range(8):
        x = 10.0 * k
        wkts += [box(x, 0, x + 1, 1).wkt, box(x + 1 + (k + 1) / 100, 0, x + 2, 1).wkt]
        wkts += [box(x, 5, x + 1, 6).wkt, box(x + 0.9 - k / 10, 5, x + 2, 6).wkt]
    validation = _unmatched(pl.DataFrame({"id": range(32), "geom": wkts}), 0.5, format="wkt")
    assert _units(validation) == (0, 32)
    assert _note(validation, "geo_coverage") == (
        "32 rows have a polygon that overlaps that of another row or runs along a gap narrower "
        "than 0.5. The 5 widest gaps: 0.08 wide at (71, 0), 0.07 wide at (61, 0), 0.06 wide at "
        "(51, 0), 0.05 wide at (41, 0) (in SO), and 0.04 wide at (31, 0) (in UG). The 5 largest "
        "overlaps of two different polygons: 0.8 at (70.2, 5), 0.7 at (60.3, 5), 0.6 at "
        "(50.4, 5), 0.5 at (40.5, 5) (in ET), and 0.4 at (30.6, 5) (in SS). To make the polygons "
        "a valid coverage, clean them with shapely's `coverage_clean()` or DuckDB's "
        "`ST_CoverageClean()`."
    )


def test_geo_coverage_with_any_vertices_in_a_crs():
    gpd = pytest.importorskip("geopandas")
    overlapping = [box(0, 0, 2, 2), box(1, 1, 3, 3)]
    apart = [box(0, 0, 1, 1), box(1.01, 0, 2, 1)]

    def notes(squares, crs):
        validation = _unmatched(
            gpd.GeoDataFrame(geometry=squares, crs=crs).rename_geometry("geom"), 0, 0.5
        )
        return [_note(validation, "geo_coverage", i) for i in (1, 2)]

    fix = (
        " To make the polygons a valid coverage, clean them with shapely's `coverage_clean()` or "
        "DuckDB's `ST_CoverageClean()`."
    )
    # (in a projected CRS, with no countries)
    assert notes(overlapping, "EPSG:3857") == [
        "2 rows have a polygon that overlaps that of another row. The largest overlap of two "
        "different polygons: 1 at (1, 1)." + fix,
        "2 rows have a polygon that overlaps that of another row or runs along a gap narrower "
        "than 0.5. The largest overlap of two different polygons: 1 at (1, 1)." + fix,
    ]
    # (in a geographic one, the areas of the overlaps are in square degrees, and the width of the
    # gaps in degrees)
    lengths = (
        " The lengths are in degrees, since the CRS of `geom` (EPSG:4326) is geographic: project "
        "the geometries first (e.g., with `to_crs()` in `pre=`) for lengths in metres."
    )
    areas = (
        " The areas are in square degrees, since the CRS of `geom` (EPSG:4326) is geographic: "
        "project the geometries first (e.g., with `to_crs()` in `pre=`) for areas in square "
        "metres."
    )
    found = notes(overlapping, "EPSG:4326")
    assert found[0].endswith(fix + areas) and found[1].endswith(fix + lengths + areas)
    found = notes(apart, "EPSG:4326")
    assert found[0] == "No polygon overlaps that of another row."
    assert found[1] == (
        "2 rows have a polygon that overlaps that of another row or runs along a gap narrower "
        "than 0.5. The widest gap: 0.01 wide at (1, 0)." + fix + lengths
    )


def test_geo_coverage_with_any_vertices_of_a_large_table_in_duckdb():
    ibis = pytest.importorskip("ibis")
    from pointblank._geo_pairs import _sql_unmatched_coverage

    con = ibis.duckdb.connect()
    try:
        con.raw_sql("INSTALL spatial; LOAD spatial;")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"DuckDB's spatial extension isn't available ({e})")
    # (a row of rectangles 0.01 apart, and a row of them that each overlap the one before and
    # after it by 0.5)
    con.raw_sql(
        "CREATE TABLE t AS SELECT i AS id, ST_MakeEnvelope(i * 1.01, 0, i * 1.01 + 1, 1) AS geom "
        "FROM range(2000) r(i) UNION ALL SELECT 2000 + i, ST_MakeEnvelope(i, 5, i + 1.5, 6) "
        "FROM range(2000) r(i)"
    )
    tbl = con.table("t")

    # The polygons are paired on their bounds, and the gaps joined to the rows on theirs, in an
    # `IE_JOIN`, not a nested loop (the gaps are in a temporary table, whose size DuckDB knows)
    def temporary():
        return [name for name in con.list_tables() if name.startswith("pb_geo_")]

    for gap_width, joins in [(0, 1), (0.05, 2)]:
        results, listed = _sql_unmatched_coverage(tbl, "geom", "duckdb", gap_width)
        plan = "\n".join(
            row[1] for row in con.raw_sql(f"EXPLAIN {ibis.to_sql(results)}").fetchall()
        )
        assert plan.count("IE_JOIN") == joins and "NESTED_LOOP" not in plan
        assert len(temporary()) == (1 if gap_width else 0)
    del results, listed
    gc.collect()
    assert temporary() == []

    validation = _unmatched(tbl, 0, 0.05)
    assert [_units(validation, i) for i in (1, 2)] == [(2000, 2000), (0, 4000)]
    assert _failing_reasons(validation, 2)[1] == "coverage: gap 0.00996 wide, from (1, 0)"
    # (the extracts stop at 500 rows, which, with no gaps, are among the overlapping ones)
    assert _failing_reasons(validation, 1)[2001] == "coverage: overlap 0.5, from (1, 5)"
    assert _note(validation, "geo_coverage", 2).startswith(
        "4,000 rows have a polygon that overlaps that of another row or runs along a gap narrower "
        "than 0.05. The 5 widest gaps: 0.00996 wide at (1, 0), 0.00996 wide at (2.01, 0), "
    )
    del validation
    gc.collect()
    assert temporary() == []


def test_geo_coverage_with_any_vertices_of_a_postgis_table_with_a_spatial_index():
    tbl = _geometry_table("postgis", "parcels", COVERAGE_WKT, srid=3857)
    name = tbl.get_name()
    con = _postgis()
    con.raw_sql(f"CREATE INDEX ON {name} USING GIST (geom)").close()
    validation = _unmatched(con.table(name), 0, 0.5)
    assert [_units(validation, i) for i in (1, 2)] == [(3, 13), (3, 13)]
    assert _failing_reasons(validation, 2) == UNMATCHED_REASONS
    # (in a projected CRS, with no countries)
    assert "0.1 at (1, 0), 0.05 at (0.2, -3), 0.05 at (20.5, 1), and" in _note(
        validation, "geo_coverage"
    )


@pytest.mark.parametrize("value", [None, "yes", 1])
def test_geo_coverage_with_match_vertices_not_a_boolean(value):
    with pytest.raises(ValueError, match="match_vertices="):
        pb.Validate(pl.DataFrame({"geom": COVERAGE_WKT})).col_vals_geo_coverage(
            "geom", match_vertices=value
        )


def test_geo_coverage_with_any_vertices_reports():
    validation = _unmatched(
        pl.DataFrame({"id": range(16), "geom": COVERAGE_WKT}), 0, 0.5, format="wkt", brief=True
    )
    assert [info.autobrief for info in validation.validation_info] == [
        "Expect that the polygons of `geom` don't overlap, with no gap narrower than 0, whether "
        "or not their vertices match.",
        "Expect that the polygons of `geom` don't overlap, with no gap narrower than 0.5, whether "
        "or not their vertices match.",
    ]
    html = validation.get_tabular_report().as_raw_html()
    assert html.count("ANY VERTICES") == 2 and "GAP 0.5" in html
    html = validation.get_step_report(i=2).as_raw_html()
    assert "has no overlap and no gap < 0.5, whether or not vertices match" in html
    assert "coverage: overlap 0.1, from (1, 0)" in html


def test_geo_coverage_with_any_vertices_round_trip(tmp_path):
    tbl = pl.DataFrame({"id": range(16), "geom": COVERAGE_WKT})
    validation = (
        pb.Validate(tbl, tbl_name="parcels")
        .col_vals_geo_coverage("geom", match_vertices=False, format="wkt")
        .col_vals_geo_coverage("geom", gap_width=0.5, match_vertices=False, format="wkt")
        .col_vals_geo_coverage("geom", gap_width=0.5, match_vertices=True, format="wkt")
    )

    code = validation.to_code()
    assert 'columns="geom", match_vertices=False, format="wkt"' in code
    assert 'columns="geom", gap_width=0.5, match_vertices=False, format="wkt"' in code
    assert 'columns="geom", gap_width=0.5, format="wkt"' in code
    namespace = {}
    exec(code.replace("your_data", "data"), {"pb": pb, "data": tbl}, namespace)
    from_code = namespace["validation"].interrogate()

    yaml_str = validation.to_yaml()
    assert yaml_str.count("match_vertices: false") == 2
    from_yaml = pb.yaml_interrogate(yaml_str, set_tbl=tbl)

    interrogated = validation.interrogate()
    expected = [_units(interrogated, i) for i in (1, 2, 3)]
    assert expected == [(3, 13), (3, 13), (2, 14)]
    assert [_units(from_code, i) for i in (1, 2, 3)] == expected
    assert [_units(from_yaml, i) for i in (1, 2, 3)] == expected

    pb.write_results(interrogated, "parcels.json", path=tmp_path)
    restored = pb.read_results(tmp_path / "parcels.json")
    assert restored.get_json_report() == interrogated.get_json_report()
    assert restored.validation_info[1].values == {
        "gap_width": 0.5,
        "format": "wkt",
        "match_vertices": False,
    }
    assert "ANY VERTICES" in restored.get_tabular_report().as_raw_html()


def test_geo_coverage_with_any_vertices_in_steps_collection_and_step_keys():
    tbl = pl.DataFrame({"id": range(4), "geom": NARROW_WKT})
    steps = pb.Steps().col_vals_geo_coverage(
        "geom", gap_width=0.5, match_vertices=False, format="wkt"
    )
    validation = pb.Validate(tbl).add_steps(steps).interrogate()
    assert _units(validation) == (1, 3)
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_coverage("geom", format="wkt")
        .col_vals_geo_coverage("geom", match_vertices=True, format="wkt")
        .col_vals_geo_coverage("geom", match_vertices=False, format="wkt")
    )
    # (the default isn't stored, so the keys of the steps without it don't change)
    assert "match_vertices" not in validation.validation_info[1].values
    keys = [_key(validation, i) for i in range(1, 4)]
    assert keys[0] == keys[1] != keys[2]


def test_geo_coverage_with_any_vertices_in_other_languages():
    validation = (
        pb.Validate(pl.DataFrame({"id": range(16), "geom": COVERAGE_WKT}), lang="fr")
        .col_vals_geo_coverage("geom", match_vertices=False, format="wkt", brief=True)
        .col_vals_geo_coverage(
            "geom", gap_width=0.5, match_vertices=False, format="wkt", segments=("id", [3])
        )
        .interrogate()
    )
    assert validation.validation_info[0].autobrief == (
        "On s'attend à ce que les polygones de `geom` ne se chevauchent pas, sans interstice plus "
        "étroit que 0, que leurs sommets coïncident ou non."
    )
    assert _note(validation, "geo_coverage", 1) == (
        "Lignes dont le polygone chevauche un autre polygone ou longe un interstice "
        "(`gap_width=0`, `match_vertices=False`) : 10. Les plus grands chevauchements de deux "
        "polygones différents : (1, 0): 0.1; (0.2, -3): 0.05; (20.5, 1) (CD): 0.05; (30.2, 1) "
        "(CD): 0.03. Pour que les polygones forment une couverture valide, nettoyez-les avec "
        "`coverage_clean()` de shapely ou `ST_CoverageClean()` de DuckDB. Lignes avec le même "
        "polygone qu'une autre ligne (qui se chevauchent sur toute leur surface) : 3. Lignes avec "
        "une géométrie qui n'est ni un polygone ni un multipolygone : 1 (en échec). Lignes avec "
        "une géométrie vide : 1 (en échec). Lignes avec une valeur manquante : 1 (en échec)."
    )
    assert _note(validation, "geo_coverage", 2) == (
        "Aucun polygone ne chevauche un autre polygone ni ne longe un interstice "
        "(`gap_width=0.5`, `match_vertices=False`)."
    )
    html = validation.get_step_report(i=1).as_raw_html()
    assert "sans chevauchement ni interstice < 0, que les sommets coïncident ou non" in html
    validation = pb.Validate(pl.DataFrame({"id": range(4), "geom": NARROW_WKT}), lang="fr")
    validation = validation.col_vals_geo_coverage(
        "geom", gap_width=0.5, match_vertices=False, format="wkt"
    ).interrogate()
    assert "Les interstices les plus larges : (0.99, 0): 0.01. " in _note(
        validation, "geo_coverage"
    )


# ---------------------------------------------------------------------------
# `col_vals_geo_not_dangling()`
# ---------------------------------------------------------------------------

# A road with a line 0.3 short of it, one 0.2 short of it from below, a T-junction, a line that
# goes on from its end, and a dead end far from it; a multiline whose second part is 0.4 short of
# its first; a closed ring, a polygon, an empty line, and a missing value; a line twice, and a
# stub whose ends are 0.1 and 0.4 from it; and a road with a line that crosses it, 0.2 past it
DANGLE_WKT = [
    "LINESTRING (0 0, 10 0)",
    "LINESTRING (5 0.3, 5 5)",
    "LINESTRING (7 -0.2, 7 -5)",
    "LINESTRING (3 0, 3 -5)",
    "LINESTRING (10 0, 20 0)",
    "LINESTRING (30 0, 40 0)",
    "MULTILINESTRING ((50 0, 60 0), (55 0.4, 55 3))",
    "LINESTRING (70 0, 71 0, 71 1, 70 0)",
    "POLYGON ((0 1, 1 1, 1 2, 0 1))",
    "LINESTRING EMPTY",
    None,
    "LINESTRING (80 0, 90 0)",
    "LINESTRING (80 0, 90 0)",
    "LINESTRING (85 0.1, 85 0.4)",
    "LINESTRING (100 0, 110 0)",
    "LINESTRING (105 5, 105 -0.2)",
]

DANGLE_REASONS = {
    1: "dangle: end at (5, 0.3), 0.3 from a line",
    2: "dangle: end at (7, -0.2), 0.2 from a line",
    6: "dangle: end at (55, 0.4), 0.4 from a line",
    8: "not a line",
    9: "empty",
    10: "missing",
    13: "dangle: 2 ends, first at (85, 0.1), 0.1 from a line",
    15: "dangle: end at (105, -0.2), 0.2 from a line",
}

DANGLE_NOTE = (
    "{0} have a line with a dangling end: an end within {1} of a line that it doesn't touch ({2} "
    "in all). To fix a dangle, snap the end to the line that it's near, or extend or trim its "
    "line to meet it. "
)

DANGLE_UNUSABLE = (
    "1 row had a geometry that isn't a line or a multiline; like missing values, it {0}. 1 row "
    "had an empty geometry; like missing values, it {0}. 1 row had a missing value and {0}."
)


def _dangle_note(validation, i=1):
    # (without the sentence on the distances in degrees of a PostGIS geography)
    return _note(validation, "geo_not_dangling", i).split(" The distances are in degrees")[0]


@pytest.mark.parametrize("kind", SHAPE_KINDS)
def test_geo_not_dangling(kind):
    format = _format(kind)
    validation = (
        pb.Validate(_shapes(kind, wkts=DANGLE_WKT))
        .col_vals_geo_not_dangling("geom", tolerance=0.5, format=format)
        .col_vals_geo_not_dangling("geom", tolerance=0.5, format=format, na_pass=True)
        .col_vals_geo_not_dangling("geom", tolerance=0.25, format=format)
        .interrogate()
    )
    assert not any(info.eval_error for info in validation.validation_info)
    # (the T-junction, the line that goes on from the road's end, the dead end, the closed ring,
    # and the copies pass; the line that crosses the road dangles past it)
    assert [_units(validation, i) for i in range(1, 4)] == [(8, 8), (11, 5), (10, 6)]
    assert _failing_reasons(validation) == DANGLE_REASONS
    assert _dangle_note(validation, 1) == (
        DANGLE_NOTE.format("5 rows", 0.5, "6 dangling ends") + DANGLE_UNUSABLE.format("failed")
    )
    assert _dangle_note(validation, 2) == (
        DANGLE_NOTE.format("5 rows", 0.5, "6 dangling ends")
        + DANGLE_UNUSABLE.format("passed with `na_pass=True`")
    )
    # (with a smaller tolerance, the ends 0.3 and 0.4 from a line don't dangle)
    assert _failing_reasons(validation, 3) == {
        2: DANGLE_REASONS[2],
        8: "not a line",
        9: "empty",
        10: "missing",
        13: "dangle: end at (85, 0.1), 0.1 from a line",
        15: DANGLE_REASONS[15],
    }
    assert _dangle_note(validation, 3) == (
        DANGLE_NOTE.format("3 rows", 0.25, "3 dangling ends") + DANGLE_UNUSABLE.format("failed")
    )


# The ends of two lines 0.5 apart (at a junction that they miss), a multiline whose parts meet
# and one whose parts are 0.5 apart, and a closed ring (which has no ends) with a line 0.1 from it
JUNCTION_WKT = [
    "LINESTRING (0 0, 10 0)",
    "LINESTRING (10 0, 10 10)",
    "LINESTRING (10.5 10, 20 10)",
    "MULTILINESTRING ((30 0, 40 0), (35 0, 35 5))",
    "MULTILINESTRING ((50 0, 60 0), (55 0.5, 55 5))",
    "LINESTRING (70 0, 71 0, 71 1, 70 0)",
    "LINESTRING (70 -0.1, 71 -0.1)",
]


@pytest.mark.parametrize("kind", ["wkt", "duckdb", "postgis"])
def test_geo_not_dangling_of_ends_and_parts(kind):
    format = _format(kind)
    validation = (
        pb.Validate(_shapes(kind, wkts=JUNCTION_WKT))
        .col_vals_geo_not_dangling("geom", tolerance=1, format=format)
        .col_vals_geo_not_dangling("geom", tolerance=0.4, format=format)
        .interrogate()
    )
    assert _failing_reasons(validation, 1) == {
        1: "dangle: end at (10, 10), 0.5 from a line",
        2: "dangle: end at (10.5, 10), 0.5 from a line",
        4: "dangle: end at (55, 0.5), 0.5 from a line",
        6: "dangle: 2 ends, first at (70, -0.1), 0.1 from a line",
    }
    assert _dangle_note(validation, 1) == DANGLE_NOTE.format("4 rows", 1, "5 dangling ends")[:-1]
    assert _failing_reasons(validation, 2) == {
        6: "dangle: 2 ends, first at (70, -0.1), 0.1 from a line"
    }


def test_geo_not_dangling_undecodable_values():
    tbl = pl.DataFrame(
        {"id": [0, 1, 2], "geom": ["LINESTRING (0 0, 10 0)", "LINESTRING (3 0, 3 5)", "POINT (1"]}
    )
    validation = (
        pb.Validate(tbl).col_vals_geo_not_dangling("geom", tolerance=1, format="wkt").interrogate()
    )
    assert _units(validation) == (2, 1)
    assert _note(validation, "geo_not_dangling") == (
        "No line has an end within 1 of a line that it doesn't touch. 1 row had a geometry that "
        "can't be decoded; like missing values, it failed."
    )
    assert _failing_reasons(validation)[2] == "undecodable"


@pytest.mark.parametrize("kind", ["wkt", "duckdb", "postgis"])
def test_geo_not_dangling_of_copies(kind):
    # (a line of more than one row meets its copies, so the copies pass, and a line 0.5 from them
    # dangles)
    road = "LINESTRING (0 0, 10 0)"
    validation = (
        pb.Validate(_shapes(kind, wkts=[road] * 3))
        .col_vals_geo_not_dangling("geom", tolerance=1, format=_format(kind))
        .interrogate()
    )
    assert _units(validation) == (3, 0)
    assert _note(validation, "geo_not_dangling") == (
        "No line has an end within 1 of a line that it doesn't touch."
    )
    validation = (
        pb.Validate(_shapes(kind, wkts=[road] * 2 + ["LINESTRING (5 0.5, 5 5)"]))
        .col_vals_geo_not_dangling("geom", tolerance=1, format=_format(kind))
        .interrogate()
    )
    assert _failing_reasons(validation) == {2: "dangle: end at (5, 0.5), 0.5 from a line"}
    assert _note(validation, "geo_not_dangling") == (
        "1 row has a line with a dangling end: an end within 1 of a line that it doesn't touch (1 "
        "dangling end in all). To fix a dangle, snap the end to the line that it's near, or extend "
        "or trim its line to meet it."
    )


def test_geo_not_dangling_of_points_and_polygons_only():
    tbl = pl.DataFrame({"geom": ["POINT (0 0)", "POINT (0 1)", "POLYGON ((0 0, 1 0, 1 1, 0 0))"]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_not_dangling("geom", tolerance=1, format="wkt")
        .col_vals_geo_not_dangling("geom", tolerance=1, format="wkt", na_pass=True)
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2)] == [(0, 3), (3, 0)]
    assert _note(validation, "geo_not_dangling", 1) == (
        "No line has an end within 1 of a line that it doesn't touch. 3 rows had a geometry that "
        "isn't a line or a multiline; like missing values, they failed."
    )


def test_geo_not_dangling_in_segments():
    tbl = pl.DataFrame({"geom": DANGLE_WKT[:2] * 2, "seg": ["a", "b", "b", "a"]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_not_dangling("geom", tolerance=0.5, format="wkt", segments="seg")
        .interrogate()
    )
    # (each segment has the road and the line short of it)
    assert [_units(validation, i) for i in (1, 2)] == [(1, 1), (1, 1)]
    tbl = pl.DataFrame({"geom": DANGLE_WKT[:2], "seg": ["a", "b"]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_not_dangling("geom", tolerance=0.5, format="wkt", segments="seg")
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2)] == [(1, 0), (1, 0)]


def test_geo_not_dangling_in_a_crs():
    gpd = pytest.importorskip("geopandas")
    lines = [shapely.from_wkt(DANGLE_WKT[0]), shapely.from_wkt(DANGLE_WKT[1])]
    note = (
        "1 row has a line with a dangling end: an end within 0.5 of a line that it doesn't touch "
        "(1 dangling end in all). To fix a dangle, snap the end to the line that it's near, or "
        "extend or trim its line to meet it."
    )
    validation = (
        pb.Validate(gpd.GeoDataFrame(geometry=lines, crs="EPSG:3857"))
        .col_vals_geo_not_dangling("geometry", tolerance=0.5)
        .interrogate()
    )
    # (in a projected CRS, the distances are in its units)
    assert _note(validation, "geo_not_dangling") == note
    validation = (
        pb.Validate(gpd.GeoDataFrame(geometry=lines, crs="EPSG:4326"))
        .col_vals_geo_not_dangling("geometry", tolerance=0.5)
        .interrogate()
    )
    assert _note(validation, "geo_not_dangling") == (
        f"{note} The distances are in degrees, since the CRS of `geometry` (EPSG:4326) is "
        "geographic: project the geometries first (e.g., with `to_crs()` in `pre=`) for distances "
        "in metres."
    )


def test_geo_not_dangling_of_a_large_table_in_duckdb():
    ibis = pytest.importorskip("ibis")
    from pointblank._geo_pairs import _sql_dangles

    con = ibis.duckdb.connect()
    try:
        con.raw_sql("INSTALL spatial; LOAD spatial;")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"DuckDB's spatial extension isn't available ({e})")
    # (a row of lines that meet end to end, and a row of lines that each stop 0.1 short of the
    # next)
    con.raw_sql(
        "CREATE TABLE t AS SELECT i AS id, ST_MakeLine(ST_Point(i, 0), ST_Point(i + 1, 0)) AS geom "
        "FROM range(10000) r(i) UNION ALL SELECT 10000 + i, "
        "ST_MakeLine(ST_Point(i, 5), ST_Point(i + 0.9, 5)) FROM range(10000) r(i)"
    )
    tbl = con.table("t")

    # The ends are paired with the lines on their bounds in an `IE_JOIN`, not a nested loop
    results = _sql_dangles(tbl, "geom", "duckdb", 0.5)
    plan = "\n".join(row[1] for row in con.raw_sql(f"EXPLAIN {ibis.to_sql(results)}").fetchall())
    assert "IE_JOIN" in plan and "NESTED_LOOP" not in plan

    validation = (
        pb.Validate(tbl)
        .col_vals_geo_not_dangling("geom", tolerance=0.5)
        .col_vals_geo_not_dangling("geom", tolerance=0.05)
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2)] == [(10000, 10000), (20000, 0)]
    assert _note(validation, "geo_not_dangling", 1).startswith(
        "10,000 rows have a line with a dangling end: an end within 0.5 of a line that it doesn't "
        "touch (19,998 dangling ends in all). "
    )
    reasons = _failing_reasons(validation)
    assert reasons[10000] == "dangle: end at (0.9, 5), 0.1 from a line"
    assert reasons[10001] == "dangle: 2 ends, first at (1, 5), 0.1 from a line"


def test_geo_not_dangling_of_a_postgis_table_with_a_spatial_index():
    tbl = _geometry_table("postgis", "roads", DANGLE_WKT, srid=3857)
    name = tbl.get_name()
    con = _postgis()
    con.raw_sql(f"CREATE INDEX ON {name} USING GIST (geom)").close()
    validation = (
        pb.Validate(con.table(name)).col_vals_geo_not_dangling("geom", tolerance=0.5).interrogate()
    )
    assert _units(validation) == (8, 8)
    assert _failing_reasons(validation) == DANGLE_REASONS
    # (in a projected CRS, with no sentence on degrees)
    assert _note(validation, "geo_not_dangling") == (
        DANGLE_NOTE.format("5 rows", 0.5, "6 dangling ends") + DANGLE_UNUSABLE.format("failed")
    )


@pytest.mark.parametrize(
    "arguments",
    [
        {"tolerance": -1},
        {"tolerance": 0},
        {"tolerance": True},
        {"tolerance": float("nan")},
        {"tolerance": float("inf")},
        {"tolerance": "1"},
        {"tolerance": 1, "na_pass": None},
        {"tolerance": 1, "format": "geojson"},
    ],
)
def test_geo_not_dangling_errors(arguments):
    name = list(arguments)[-1]
    with pytest.raises(ValueError, match=f"{name}="):
        pb.Validate(pl.DataFrame({"geom": DANGLE_WKT})).col_vals_geo_not_dangling(
            "geom", **arguments
        )


def test_geo_not_dangling_of_a_point_is_an_error():
    with pytest.raises(ValueError, match="not a `pb.geo.point\\(\\)`"):
        pb.Validate(pl.DataFrame(STORES)).col_vals_geo_not_dangling(POINT, tolerance=1)


def test_geo_not_dangling_reports():
    validation = (
        pb.Validate(pl.DataFrame({"id": range(16), "geom": DANGLE_WKT}))
        .col_vals_geo_not_dangling("geom", tolerance=0.5, format="wkt", brief=True)
        .col_vals_geo_not_dangling("geom", tolerance=1, format="wkt", brief=True)
        .interrogate()
    )
    assert [info.autobrief for info in validation.validation_info] == [
        "Expect that no line of `geom` has an end within 0.5 of a line that it doesn't touch.",
        "Expect that no line of `geom` has an end within 1 of a line that it doesn't touch.",
    ]
    html = validation.get_tabular_report().as_raw_html()
    assert "NO DANGLES" in html and "WITHIN 0.5" in html and "WITHIN 1" in html
    html = validation.get_step_report(i=1).as_raw_html()
    assert "has no end within 0.5 of a line that it doesn't touch" in html
    assert "dangle: end at (5, 0.3), 0.3 from a line" in html
    assert validation.get_data_extracts(1, frame=True).columns == [
        "_row_num_",
        "id",
        "geom",
        "pb_reason_",
    ]


def _dangles():
    return (
        pb.Validate(pl.DataFrame({"id": range(16), "geom": DANGLE_WKT}), tbl_name="roads")
        .col_vals_geo_not_dangling("geom", tolerance=0.5, format="wkt")
        .col_vals_geo_not_dangling("geom", tolerance=0.25, format="wkt", na_pass=True)
    )


def test_geo_not_dangling_round_trip(tmp_path):
    validation = _dangles()
    tbl = pl.DataFrame({"id": range(16), "geom": DANGLE_WKT})

    code = validation.to_code()
    assert '.col_vals_geo_not_dangling(columns="geom", tolerance=0.5, format="wkt")' in code
    assert 'columns="geom", tolerance=0.25, format="wkt", na_pass=True' in code
    namespace = {}
    exec(code.replace("your_data", "data"), {"pb": pb, "data": tbl}, namespace)
    from_code = namespace["validation"].interrogate()

    yaml_str = validation.to_yaml()
    assert "tolerance: 0.25" in yaml_str and "format: wkt" in yaml_str
    from_yaml = pb.yaml_interrogate(yaml_str, set_tbl=tbl)

    interrogated = validation.interrogate()
    expected = [_units(interrogated, i) for i in (1, 2)]
    assert expected == [(8, 8), (13, 3)]
    assert [_units(from_code, i) for i in (1, 2)] == expected
    assert [_units(from_yaml, i) for i in (1, 2)] == expected

    pb.write_results(interrogated, "roads.json", path=tmp_path)
    restored = pb.read_results(tmp_path / "roads.json")
    assert restored.get_json_report() == interrogated.get_json_report()
    assert restored.validation_info[0].values == {"tolerance": 0.5, "format": "wkt"}
    assert "WITHIN 0.25" in restored.get_tabular_report().as_raw_html()


def test_geo_not_dangling_in_steps_collection_and_step_keys():
    tbl = pl.DataFrame({"id": range(7), "geom": JUNCTION_WKT})
    steps = pb.Steps().col_vals_geo_not_dangling("geom", tolerance=1, format="wkt")
    validation = pb.Validate(tbl).add_steps(steps).interrogate()
    assert _units(validation) == (3, 4)
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_not_dangling("geom", tolerance=1, format="wkt")
        .col_vals_geo_not_dangling("geom", tolerance=1, format="wkt")
        .col_vals_geo_not_dangling("geom", tolerance=0.5, format="wkt")
        .col_vals_geo_not_dangling("geom", tolerance=1, format="wkt", na_pass=True)
    )
    keys = [_key(validation, i) for i in range(1, 5)]
    assert keys[0] == keys[1]
    assert len({keys[0], keys[2], keys[3]}) == 3


def test_geo_not_dangling_in_other_languages():
    tbl = pl.DataFrame({"id": range(16), "geom": DANGLE_WKT})
    validation = (
        pb.Validate(tbl, lang="fr")
        .col_vals_geo_not_dangling("geom", tolerance=0.5, format="wkt", brief=True)
        .col_vals_geo_not_dangling("geom", tolerance=0.5, format="wkt", na_pass=True)
        .col_vals_geo_not_dangling("geom", tolerance=0.5, format="wkt", segments=("id", [3]))
        .interrogate()
    )
    assert validation.validation_info[0].autobrief == (
        "On s'attend à ce qu'aucune polyligne de `geom` n'ait d'extrémité à moins de 0.5 d'une "
        "polyligne qu'elle ne touche pas."
    )
    unusable = (
        "Lignes avec une géométrie qui n'est ni une polyligne ni une multipolyligne : 1 ({0}). "
        "Lignes avec une géométrie vide : 1 ({0}). Lignes avec une valeur manquante : 1 ({0})."
    )
    found = (
        "Lignes dont la polyligne a une extrémité pendante (`tolerance=0.5`) : 5. Extrémités "
        "pendantes : 6. Pour corriger une extrémité pendante, accrochez-la à la polyligne dont "
        "elle est proche, ou prolongez ou raccourcissez sa polyligne jusqu'à celle-ci. "
    )
    assert _note(validation, "geo_not_dangling", 1) == found + unusable.format("en échec")
    assert _note(validation, "geo_not_dangling", 2) == (
        found + unusable.format("réussies avec `na_pass=True`")
    )
    assert _note(validation, "geo_not_dangling", 3) == (
        "Aucune polyligne n'a d'extrémité pendante (`tolerance=0.5`)."
    )
    html = validation.get_step_report(i=1).as_raw_html()
    assert "n'a aucune extrémité à moins de 0.5 d'une polyligne qu'elle ne touche pas" in html


# ---------------------------------------------------------------------------
# `col_vals_geo_noded()`
# ---------------------------------------------------------------------------

# Two lines that cross at a vertex of neither, of both, and of one; a T-junction away from a vertex
# and at one; two lines that meet end to end; two that share a stretch; a multiline whose parts
# cross; a line twice; a closed ring; a polygon, an empty line, and a missing value
NODED_WKT = [
    "LINESTRING (0 0, 2 2)",
    "LINESTRING (0 2, 2 0)",
    "LINESTRING (10 0, 11 1, 12 2)",
    "LINESTRING (10 2, 11 1, 12 0)",
    "LINESTRING (20 0, 21 1, 22 2)",
    "LINESTRING (20 2, 22 0)",
    "LINESTRING (30 0, 32 0)",
    "LINESTRING (31 0, 31 1)",
    "LINESTRING (40 0, 41 0, 42 0)",
    "LINESTRING (41 0, 41 1)",
    "LINESTRING (50 0, 51 0)",
    "LINESTRING (51 0, 52 0)",
    "LINESTRING (60 0, 62 0)",
    "LINESTRING (61 0, 63 0)",
    "MULTILINESTRING ((70 0, 72 2), (70 2, 72 0))",
    "LINESTRING (80 0, 81 0)",
    "LINESTRING (80 0, 81 0)",
    "LINESTRING (90 0, 91 0, 91 1, 90 0)",
    "POLYGON ((0 10, 1 10, 1 11, 0 10))",
    "LINESTRING EMPTY",
    None,
]

NODED_REASONS = {
    0: "crossing: meets a line at (1, 1), not at a vertex",
    1: "crossing: meets a line at (1, 1), not at a vertex",
    5: "crossing: meets a line at (21, 1), not at a vertex",
    6: "crossing: meets a line at (31, 0), not at a vertex",
    12: "crossing: shares 1 of a line, from (61, 0)",
    13: "crossing: shares 1 of a line, from (61, 0)",
    14: "crossing: meets a line at (71, 1), not at a vertex",
    15: "crossing: shares 1 of a line, from (80, 0)",
    16: "crossing: shares 1 of a line, from (80, 0)",
    18: "not a line",
    19: "empty",
    20: "missing",
}

NODED_NOTE = (
    "{0} have a line that meets another line away from its {1} (4 rows share a stretch with "
    "another line). To fix a crossing, add a vertex to the lines where they meet, or split them "
    "there: shapely's `node()`, and `ST_Node()` in DuckDB (from 1.5) and PostGIS, split a set of "
    "lines wherever they meet. 2 rows have the same line as another row, so all of their length is "
    "shared. "
)


def _noded_note(validation, i=1):
    # (without the sentence on the lengths in degrees of a PostGIS geography)
    return _note(validation, "geo_noded", i).split(" The lengths are in degrees")[0]


@pytest.mark.parametrize("kind", SHAPE_KINDS)
def test_geo_noded(kind):
    format = _format(kind)
    validation = (
        pb.Validate(_shapes(kind, wkts=NODED_WKT))
        .col_vals_geo_noded("geom", format=format)
        .col_vals_geo_noded("geom", format=format, na_pass=True)
        .col_vals_geo_noded("geom", at="ends", format=format)
        .interrogate()
    )
    assert not any(info.eval_error for info in validation.validation_info)
    # (the crossing at a vertex of both, the T-junction at a vertex, the lines that meet end to end,
    # and the closed ring pass)
    assert [_units(validation, i) for i in range(1, 4)] == [(9, 12), (12, 9), (5, 16)]
    assert _failing_reasons(validation) == NODED_REASONS
    assert _noded_note(validation, 1) == (
        NODED_NOTE.format("9 rows", "vertices") + DANGLE_UNUSABLE.format("failed")
    )
    assert _noded_note(validation, 2) == (
        NODED_NOTE.format("9 rows", "vertices")
        + DANGLE_UNUSABLE.format("passed with `na_pass=True`")
    )
    # (with `at="ends"`, lines that meet at a vertex in the middle of one of them fail too)
    assert _failing_reasons(validation, 3) == {
        **{i: reason.replace("a vertex", "an end") for i, reason in NODED_REASONS.items()},
        2: "crossing: meets a line at (11, 1), not at an end",
        3: "crossing: meets a line at (11, 1), not at an end",
        4: "crossing: meets a line at (21, 1), not at an end",
        8: "crossing: meets a line at (41, 0), not at an end",
    }
    assert _noded_note(validation, 3) == (
        NODED_NOTE.format("13 rows", "ends") + DANGLE_UNUSABLE.format("failed")
    )


# Three lines that meet at one point, each at a vertex of its own, and a line that crosses them all
# there, at none of its vertices (but at a vertex of one of its parts)
STAR_WKT = [
    "LINESTRING (0 0, 1 1, 2 2)",
    "LINESTRING (0 2, 1 1, 2 0)",
    "LINESTRING (1 0, 1 1, 1 2)",
    "LINESTRING (0 1, 2 1)",
    "MULTILINESTRING ((10 0, 12 0), (11 -1, 11 1))",
]


@pytest.mark.parametrize("kind", ["wkt", "duckdb", "postgis"])
def test_geo_noded_of_points_and_parts(kind):
    format = _format(kind)
    validation = (
        pb.Validate(_shapes(kind, wkts=STAR_WKT))
        .col_vals_geo_noded("geom", format=format)
        .col_vals_geo_noded("geom", at="ends", format=format)
        .interrogate()
    )
    # (the line that crosses the other three is the only one to fail, at the one point; the parts
    # of a multiline that cross away from their vertices fail it)
    assert _failing_reasons(validation, 1) == {
        3: "crossing: meets a line at (1, 1), not at a vertex",
        4: "crossing: meets a line at (11, 0), not at a vertex",
    }
    assert _failing_reasons(validation, 2) == {
        0: "crossing: meets a line at (1, 1), not at an end",
        1: "crossing: meets a line at (1, 1), not at an end",
        2: "crossing: meets a line at (1, 1), not at an end",
        3: "crossing: meets a line at (1, 1), not at an end",
        4: "crossing: meets a line at (11, 0), not at an end",
    }
    assert _note(validation, "geo_noded", 1) == (
        "2 rows have a line that meets another line away from its vertices. To fix a crossing, add "
        "a vertex to the lines where they meet, or split them there: shapely's `node()`, and "
        "`ST_Node()` in DuckDB (from 1.5) and PostGIS, split a set of lines wherever they meet."
    )


def test_geo_noded_of_a_line_that_meets_others_at_more_than_one_point():
    tbl = pl.DataFrame(
        {
            "id": range(4),
            "geom": [
                "LINESTRING (0 0, 4 0)",
                "LINESTRING (1 -1, 1 1)",
                "LINESTRING (3 -1, 3 1)",
                "LINESTRING (2 -1, 2 0, 2 1)",
            ],
        }
    )
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_noded("geom", format="wkt")
        .col_vals_geo_noded("geom", at="ends", format="wkt")
        .interrogate()
    )
    # (the reason gives the first of the points, from the left, and how many there are)
    assert _failing_reasons(validation, 1) == {
        0: "crossing: meets lines at 3 points, first at (1, 0), none at a vertex",
        1: "crossing: meets a line at (1, 0), not at a vertex",
        2: "crossing: meets a line at (3, 0), not at a vertex",
    }
    assert _failing_reasons(validation, 2)[0] == (
        "crossing: meets lines at 3 points, first at (1, 0), none at an end"
    )


# A loop with no vertex where it crosses; a pass through its own vertex; a closed ring; a lollipop
# that ends at its own vertex, and one that ends in the middle of a segment; a line that doubles
# back; a repeated vertex; a multiline with a loop whose other part ends where the loop crosses;
# and a line that meets itself at its start and at 3 points away from its vertices
SELF_WKT = [
    "LINESTRING (0 0, 10 10, 10 0, 0 10)",
    "LINESTRING (20 0, 25 5, 30 0, 30 10, 25 5, 20 10)",
    "LINESTRING (40 0, 50 0, 50 10, 40 10, 40 0)",
    "LINESTRING (65 0, 65 5, 70 10, 60 10, 65 5)",
    "LINESTRING (85 0, 85 10, 90 10, 90 5, 85 5)",
    "LINESTRING (100 0, 110 0, 104 0)",
    "LINESTRING (120 0, 125 0, 125 0, 130 0)",
    "MULTILINESTRING ((140 0, 150 10, 150 0, 140 10), (140 -5, 145 5))",
    "LINESTRING (160 0, 170 10, 170 0, 160 10, 160 0, 170 5)",
]

SELF_REASONS = {
    0: "crossing: crosses itself at (5, 5)",
    4: "crossing: crosses itself at (85, 5)",
    5: "crossing: overlaps itself for 6, from (104, 0)",
    7: "crossing: meets a line at (145, 5), not at a vertex",
    8: "crossing: crosses itself at 3 points, first at (165, 5)",
}

SELF_NOTE = (
    "1 row has a line that meets another line away from its {1}. {0} have a line that meets "
    "itself away from its {1}. To fix a crossing, add a vertex to the lines where they meet, or "
    "split them there: shapely's `node()`, and `ST_Node()` in DuckDB (from 1.5) and PostGIS, "
    "split a set of lines wherever they meet."
)


@pytest.mark.parametrize("kind", SHAPE_KINDS)
def test_geo_noded_of_lines_that_meet_themselves(kind):
    format = _format(kind)
    validation = (
        pb.Validate(_shapes(kind, wkts=SELF_WKT))
        .col_vals_geo_noded("geom", format=format)
        .col_vals_geo_noded("geom", at="ends", format=format)
        .interrogate()
    )
    assert not any(info.eval_error for info in validation.validation_info)
    # (the pass through its own vertex, the ring, the lollipop that ends at its own vertex, and
    # the repeated vertex pass; a line that meets another line gives that first)
    assert [_units(validation, i) for i in (1, 2)] == [(4, 5), (2, 7)]
    assert _failing_reasons(validation) == SELF_REASONS
    assert _noded_note(validation, 1) == SELF_NOTE.format("5 rows", "vertices")
    # (with `at="ends"`, a line that meets itself anywhere but at its ends fails)
    assert _failing_reasons(validation, 2) == {
        **SELF_REASONS,
        1: "crossing: crosses itself at (25, 5)",
        3: "crossing: crosses itself at (65, 5)",
        7: "crossing: meets a line at (145, 5), not at an end",
        8: "crossing: crosses itself at 4 points, first at (160, 0)",
    }
    assert _noded_note(validation, 2) == SELF_NOTE.format("7 rows", "ends")
    info = validation.validation_info[0].val_info
    assert (info["n_crossing"], info["n_meeting"], info["n_self"]) == (5, 1, 5)


def test_geo_noded_of_lines_that_meet_only_themselves():
    tbl = pl.DataFrame({"id": [0, 1], "geom": [SELF_WKT[0], "LINESTRING (20 0, 30 0)"]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_noded("geom", format="wkt")
        .col_vals_geo_noded("geom", at="ends", format="wkt")
        .interrogate()
    )
    assert _note(validation, "geo_noded") == (
        "1 row has a line that meets itself away from its vertices. To fix a crossing, add a "
        "vertex to the lines where they meet, or split them there: shapely's `node()`, and "
        "`ST_Node()` in DuckDB (from 1.5) and PostGIS, split a set of lines wherever they meet."
    )
    validation = pb.Validate(tbl, lang="fr").col_vals_geo_noded("geom", format="wkt")
    validation = validation.col_vals_geo_noded("geom", at="ends", format="wkt").interrogate()
    fix = (
        "Pour corriger un croisement, ajoutez un sommet aux polylignes là où elles se rencontrent, "
        "ou coupez-les à cet endroit : `node()` de shapely, et `ST_Node()` dans DuckDB (à partir "
        "de 1.5) et PostGIS, coupent un ensemble de polylignes partout où elles se rencontrent."
    )
    assert [_note(validation, "geo_noded", i) for i in (1, 2)] == [
        f"Lignes dont la polyligne se rencontre elle-même ailleurs qu'en ses {where} : 1. {fix}"
        for where in ("sommets", "extrémités")
    ]


def test_geo_noded_of_many_lines_that_meet_themselves():
    # (random walks, nearly all of which cross themselves, against a check of every pair of
    # segments of each)
    import numpy as np

    from pointblank._geo_pairs import _self_meetings

    rng = np.random.default_rng(23)
    walks = shapely.linestrings(rng.normal(size=(200, 12, 2)).cumsum(axis=1))
    for at in ("vertices", "ends"):
        part, kind, length, x, y = _self_meetings(walks, at)
        for k, walk in enumerate(walks):
            xy = shapely.get_coordinates(walk)
            segments = [shapely.LineString(xy[s : s + 2]) for s in range(len(xy) - 1)]
            points, stretches = set(), []
            for s in range(len(segments)):
                for t in range(s + 1, len(segments)):
                    for piece in shapely.get_parts(segments[s].intersection(segments[t])):
                        if piece.geom_type == "LineString":
                            stretches.append(piece)
                        elif t > s + 1:
                            point = (piece.x, piece.y)
                            ends = [tuple(xy[v]) for v in (s, s + 1, t, t + 1)]
                            if at == "ends" or not (point in ends[:2] and point in ends[2:]):
                                points.add(point)
            own = part == k
            assert set(zip(x[own & (kind == 1)], y[own & (kind == 1)])) == points
            found = length[own & (kind == 0)]
            assert (found.max() if len(found) else 0.0) == pytest.approx(
                shapely.union_all(stretches).length if stretches else 0.0
            )


def test_geo_noded_undecodable_values():
    tbl = pl.DataFrame(
        {"id": [0, 1, 2], "geom": ["LINESTRING (0 0, 10 0)", "LINESTRING (3 0, 3 5)", "POINT (1"]}
    )
    validation = pb.Validate(tbl).col_vals_geo_noded("geom", format="wkt").interrogate()
    assert _units(validation) == (1, 2)
    assert _note(validation, "geo_noded") == (
        "1 row has a line that meets another line away from its vertices. To fix a crossing, add "
        "a vertex to the lines where they meet, or split them there: shapely's `node()`, and "
        "`ST_Node()` in DuckDB (from 1.5) and PostGIS, split a set of lines wherever they meet. 1 "
        "row had a geometry that can't be decoded; like missing values, it failed."
    )
    assert _failing_reasons(validation) == {
        0: "crossing: meets a line at (3, 0), not at a vertex",
        2: "undecodable",
    }


@pytest.mark.parametrize("kind", ["wkt", "duckdb", "postgis"])
def test_geo_noded_of_copies(kind):
    # (a line of more than one row shares all of its length with its copies, and a line that
    # meets them at their ends doesn't)
    road = "LINESTRING (0 0, 10 0)"
    validation = (
        pb.Validate(_shapes(kind, wkts=[road] * 3 + ["LINESTRING (10 0, 10 5)"]))
        .col_vals_geo_noded("geom", format=_format(kind))
        .interrogate()
    )
    assert _units(validation) == (1, 3)
    assert _failing_reasons(validation) == dict.fromkeys(
        range(3), "crossing: shares 10 of a line, from (0, 0)"
    )
    assert _note(validation, "geo_noded") == (
        "3 rows have a line that meets another line away from its vertices (3 rows share a "
        "stretch with another line). To fix a crossing, add a vertex to the lines where they "
        "meet, or split them there: shapely's `node()`, and `ST_Node()` in DuckDB (from 1.5) and "
        "PostGIS, split a set of lines wherever they meet. 3 rows have the same line as another "
        "row, so all of their length is shared."
    )


def test_geo_noded_of_points_and_polygons_only():
    tbl = pl.DataFrame({"geom": ["POINT (0 0)", "POINT (0 1)", "POLYGON ((0 0, 1 0, 1 1, 0 0))"]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_noded("geom", format="wkt")
        .col_vals_geo_noded("geom", format="wkt", na_pass=True)
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2)] == [(0, 3), (3, 0)]
    assert _note(validation, "geo_noded", 1) == (
        "Every line meets the other lines only at its vertices. 3 rows had a geometry that isn't a "
        "line or a multiline; like missing values, they failed."
    )


def test_geo_noded_in_segments():
    tbl = pl.DataFrame({"geom": NODED_WKT[:2] * 2, "seg": ["a", "b", "b", "a"]})
    validation = (
        pb.Validate(tbl).col_vals_geo_noded("geom", format="wkt", segments="seg").interrogate()
    )
    # (each segment has the two lines that cross)
    assert [_units(validation, i) for i in (1, 2)] == [(0, 2), (0, 2)]
    tbl = pl.DataFrame({"geom": NODED_WKT[:2], "seg": ["a", "b"]})
    validation = (
        pb.Validate(tbl).col_vals_geo_noded("geom", format="wkt", segments="seg").interrogate()
    )
    assert [_units(validation, i) for i in (1, 2)] == [(1, 0), (1, 0)]


def test_geo_noded_in_a_crs():
    gpd = pytest.importorskip("geopandas")
    crossing = [shapely.from_wkt(wkt) for wkt in NODED_WKT[:2]]
    stretch = [shapely.from_wkt(wkt) for wkt in NODED_WKT[12:14]]
    note = (
        "2 rows have a line that meets another line away from its vertices{0}. To fix a crossing, "
        "add a vertex to the lines where they meet, or split them there: shapely's `node()`, and "
        "`ST_Node()` in DuckDB (from 1.5) and PostGIS, split a set of lines wherever they meet."
    )
    shared = note.format(" (2 rows share a stretch with another line)")
    validation = (
        pb.Validate(gpd.GeoDataFrame(geometry=stretch, crs="EPSG:3857"))
        .col_vals_geo_noded("geometry")
        .interrogate()
    )
    # (in a projected CRS, the lengths are in its units)
    assert _note(validation, "geo_noded") == shared
    validation = (
        pb.Validate(gpd.GeoDataFrame(geometry=stretch, crs="EPSG:4326"))
        .col_vals_geo_noded("geometry")
        .interrogate()
    )
    assert _note(validation, "geo_noded") == (
        f"{shared} The lengths are in degrees, since the CRS of `geometry` (EPSG:4326) is "
        "geographic: project the geometries first (e.g., with `to_crs()` in `pre=`) for lengths in "
        "metres."
    )
    # (a crossing has no length, so there's no sentence on degrees)
    validation = (
        pb.Validate(gpd.GeoDataFrame(geometry=crossing, crs="EPSG:4326"))
        .col_vals_geo_noded("geometry")
        .interrogate()
    )
    assert _note(validation, "geo_noded") == note.format("")


def test_geo_noded_of_a_large_table_in_duckdb():
    ibis = pytest.importorskip("ibis")
    from pointblank._geo_pairs import _sql_crossings

    con = ibis.duckdb.connect()
    try:
        con.raw_sql("INSTALL spatial; LOAD spatial;")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"DuckDB's spatial extension isn't available ({e})")
    # (a row of lines that meet end to end, and a row of pairs of lines that cross in an X)
    con.raw_sql(
        "CREATE TABLE t AS SELECT i AS id, ST_MakeLine(ST_Point(i, 0), ST_Point(i + 1, 0)) AS geom "
        "FROM range(10000) r(i) UNION ALL SELECT 10000 + i, "
        "ST_MakeLine(ST_Point(i - i % 2, 10 + i % 2), ST_Point(i - i % 2 + 1, 11 - i % 2)) "
        "FROM range(10000) r(i)"
    )
    tbl = con.table("t")

    # The lines are paired with the lines on their bounds in an `IE_JOIN`, not a nested loop
    for at in ("vertices", "ends"):
        results = _sql_crossings(tbl, "geom", "duckdb", at)
        plan = "\n".join(
            row[1] for row in con.raw_sql(f"EXPLAIN {ibis.to_sql(results)}").fetchall()
        )
        assert "IE_JOIN" in plan and "NESTED_LOOP" not in plan

    validation = (
        pb.Validate(tbl)
        .col_vals_geo_noded("geom")
        .col_vals_geo_noded("geom", at="ends")
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2)] == [(10000, 10000), (10000, 10000)]
    assert _note(validation, "geo_noded", 1).startswith(
        "10,000 rows have a line that meets another line away from its vertices. "
    )
    reasons = _failing_reasons(validation)
    assert reasons[10000] == "crossing: meets a line at (0.5, 10.5), not at a vertex"
    assert reasons[10001] == "crossing: meets a line at (0.5, 10.5), not at a vertex"


def test_geo_noded_of_a_postgis_table_with_a_spatial_index():
    tbl = _geometry_table("postgis", "streets", NODED_WKT, srid=3857)
    name = tbl.get_name()
    con = _postgis()
    con.raw_sql(f"CREATE INDEX ON {name} USING GIST (geom)").close()
    validation = pb.Validate(con.table(name)).col_vals_geo_noded("geom").interrogate()
    assert _units(validation) == (9, 12)
    assert _failing_reasons(validation) == NODED_REASONS
    # (in a projected CRS, with no sentence on degrees)
    assert _note(validation, "geo_noded") == (
        NODED_NOTE.format("9 rows", "vertices") + DANGLE_UNUSABLE.format("failed")
    )


@pytest.mark.parametrize(
    "arguments",
    [
        {"at": "middle"},
        {"at": None},
        {"na_pass": None},
        {"format": "geojson"},
    ],
)
def test_geo_noded_errors(arguments):
    name = list(arguments)[-1]
    with pytest.raises(ValueError, match=f"{name}="):
        pb.Validate(pl.DataFrame({"geom": NODED_WKT})).col_vals_geo_noded("geom", **arguments)


def test_geo_noded_of_a_point_is_an_error():
    with pytest.raises(ValueError, match="not a `pb.geo.point\\(\\)`"):
        pb.Validate(pl.DataFrame(STORES)).col_vals_geo_noded(POINT)


def test_geo_noded_reports():
    validation = (
        pb.Validate(pl.DataFrame({"id": range(21), "geom": NODED_WKT}))
        .col_vals_geo_noded("geom", format="wkt", brief=True)
        .col_vals_geo_noded("geom", at="ends", format="wkt", brief=True)
        .interrogate()
    )
    assert [info.autobrief for info in validation.validation_info] == [
        "Expect that the lines of `geom` meet each other only at their vertices.",
        "Expect that the lines of `geom` meet each other only at their ends.",
    ]
    html = validation.get_tabular_report().as_raw_html()
    assert "NODED" in html and "ENDS" in html
    html = validation.get_step_report(i=1).as_raw_html()
    assert "meets the other lines only at its vertices" in html
    assert "crossing: meets a line at (1, 1), not at a vertex" in html
    html = validation.get_step_report(i=2).as_raw_html()
    assert "meets the other lines only at its ends" in html
    assert validation.get_data_extracts(1, frame=True).columns == [
        "_row_num_",
        "id",
        "geom",
        "pb_reason_",
    ]


def _noded():
    return (
        pb.Validate(pl.DataFrame({"id": range(21), "geom": NODED_WKT}), tbl_name="streets")
        .col_vals_geo_noded("geom", format="wkt")
        .col_vals_geo_noded("geom", at="ends", format="wkt", na_pass=True)
    )


def test_geo_noded_round_trip(tmp_path):
    validation = _noded()
    tbl = pl.DataFrame({"id": range(21), "geom": NODED_WKT})

    code = validation.to_code()
    assert '.col_vals_geo_noded(columns="geom", format="wkt")' in code
    assert 'columns="geom", at="ends", format="wkt", na_pass=True' in code
    namespace = {}
    exec(code.replace("your_data", "data"), {"pb": pb, "data": tbl}, namespace)
    from_code = namespace["validation"].interrogate()

    yaml_str = validation.to_yaml()
    assert "at: ends" in yaml_str and "format: wkt" in yaml_str
    from_yaml = pb.yaml_interrogate(yaml_str, set_tbl=tbl)

    interrogated = validation.interrogate()
    expected = [_units(interrogated, i) for i in (1, 2)]
    assert expected == [(9, 12), (8, 13)]
    assert [_units(from_code, i) for i in (1, 2)] == expected
    assert [_units(from_yaml, i) for i in (1, 2)] == expected

    pb.write_results(interrogated, "streets.json", path=tmp_path)
    restored = pb.read_results(tmp_path / "streets.json")
    assert restored.get_json_report() == interrogated.get_json_report()
    assert restored.validation_info[0].values == {"at": "vertices", "format": "wkt"}
    assert restored.validation_info[1].values == {"at": "ends", "format": "wkt"}
    assert "ENDS" in restored.get_tabular_report().as_raw_html()


def test_geo_noded_in_steps_collection_and_step_keys():
    tbl = pl.DataFrame({"id": range(5), "geom": STAR_WKT})
    steps = pb.Steps().col_vals_geo_noded("geom", at="ends", format="wkt")
    validation = pb.Validate(tbl).add_steps(steps).interrogate()
    assert _units(validation) == (0, 5)
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_noded("geom", format="wkt")
        .col_vals_geo_noded("geom", format="wkt")
        .col_vals_geo_noded("geom", at="ends", format="wkt")
        .col_vals_geo_noded("geom", format="wkt", na_pass=True)
    )
    keys = [_key(validation, i) for i in range(1, 5)]
    assert keys[0] == keys[1]
    assert len({keys[0], keys[2], keys[3]}) == 3


def test_geo_noded_in_other_languages():
    tbl = pl.DataFrame({"id": range(21), "geom": NODED_WKT})
    validation = (
        pb.Validate(tbl, lang="fr")
        .col_vals_geo_noded("geom", format="wkt", brief=True)
        .col_vals_geo_noded("geom", at="ends", format="wkt", na_pass=True, brief=True)
        .col_vals_geo_noded("geom", format="wkt", segments=("id", [10]))
        .interrogate()
    )
    assert [info.autobrief for info in validation.validation_info[:2]] == [
        "On s'attend à ce que les polylignes de `geom` ne se rencontrent qu'en leurs sommets.",
        "On s'attend à ce que les polylignes de `geom` ne se rencontrent qu'en leurs extrémités.",
    ]
    unusable = (
        "Lignes avec une géométrie qui n'est ni une polyligne ni une multipolyligne : 1 ({0}). "
        "Lignes avec une géométrie vide : 1 ({0}). Lignes avec une valeur manquante : 1 ({0})."
    )
    found = (
        "Lignes dont la polyligne rencontre une autre polyligne ailleurs qu'en ses {0} : {1}. "
        "Lignes dont la polyligne partage un tronçon avec une autre polyligne : 4. Pour corriger "
        "un croisement, ajoutez un sommet aux polylignes là où elles se rencontrent, ou coupez-les "
        "à cet endroit : `node()` de shapely, et `ST_Node()` dans DuckDB (à partir de 1.5) et "
        "PostGIS, coupent un ensemble de polylignes partout où elles se rencontrent. Lignes ayant "
        "la même polyligne qu'une autre ligne (qui partagent toute leur longueur) : 2. "
    )
    assert _note(validation, "geo_noded", 1) == (
        found.format("sommets", 9) + unusable.format("en échec")
    )
    assert _note(validation, "geo_noded", 2) == (
        found.format("extrémités", 13) + unusable.format("réussies avec `na_pass=True`")
    )
    assert _note(validation, "geo_noded", 3) == (
        "Chaque polyligne ne rencontre les autres qu'en ses sommets."
    )
    html = validation.get_step_report(i=2).as_raw_html()
    assert "geom ne rencontre les autres polylignes qu'en ses extrémités" in html


# ---------------------------------------------------------------------------
# `col_vals_geo_not_isolated()`
# ---------------------------------------------------------------------------

# Three points in London, Ontario, within 0.05 of each other; two in Paris 0.08 apart; one in Lagos;
# (0, 0) twice (once as -0.0); a missing longitude; and one in Sydney
ISOLATED = {
    "id": list(range(10)),
    "lon": [-81.2453, -81.2, -81.2453, 2.35, 2.43, 3.38, 0.0, -0.0, None, 151.21],
    "lat": [42.9849, 42.9849, 43.03, 48.86, 48.86, 6.52, 0.0, 0.0, 1.0, -33.87],
    "seg": ["a", "a", "b", "a", "a", "b", "a", "b", "a", "a"],
}

ISOLATED_NOTE_2 = (
    "6 rows have fewer than 2 other rows within 0.1 of their point. They're at (3.38, 6.52) (in NG, "
    "0 other rows near), (151.21, -33.87) (in AU, 0 other rows near), (0, 0) (1 other row near), "
    "(2.35, 48.86) (in FR, 1 other row near), and (2.43, 48.86) (in FR, 1 other row near). 1 row "
    "had a missing value and failed."
)


@pytest.mark.parametrize("kind", BACKENDS)
def test_geo_not_isolated_of_points(kind):
    validation = (
        pb.Validate(_table(kind, ISOLATED))
        .col_vals_geo_not_isolated(POINT, max_distance=0.1)
        .col_vals_geo_not_isolated(POINT, max_distance=0.1, min_rows=2)
        .col_vals_geo_not_isolated(POINT, max_distance=0.1, min_rows=3, na_pass=True)
        .interrogate()
    )
    assert not any(info.eval_error for info in validation.validation_info)
    # (the two rows at (0, 0) are each other's neighbours)
    assert _units(validation, 1) == (7, 3)
    assert _note(validation, "geo_not_isolated", 1) == (
        "2 rows have no other row within 0.1 of their point. They're at (3.38, 6.52) (in NG) and "
        "(151.21, -33.87) (in AU). 1 row had a missing value and failed."
    )
    assert _failing_reasons(validation, 1) == {
        5: "isolated: 0 rows within 0.1",
        8: "missing",
        9: "isolated: 0 rows within 0.1",
    }
    assert _units(validation, 2) == (3, 7)
    assert _note(validation, "geo_not_isolated", 2) == ISOLATED_NOTE_2
    assert _failing_reasons(validation, 2) == {
        **dict.fromkeys((3, 4, 6, 7), "isolated: 1 row within 0.1, needs 2"),
        5: "isolated: 0 rows within 0.1, needs 2",
        8: "missing",
        9: "isolated: 0 rows within 0.1, needs 2",
    }
    # (the rows at (0, 0) are one location)
    assert _units(validation, 3) == (1, 9)
    assert _note(validation, "geo_not_isolated", 3).startswith(
        "9 rows have fewer than 3 other rows within 0.1 of their point. They're at 8 locations; "
        "the 5 with the fewest rows near them: (3.38, 6.52) (in NG, 0 other rows near), "
    )
    assert _note(validation, "geo_not_isolated", 3).endswith(
        "1 row had a missing value and passed with `na_pass=True`."
    )


def test_geo_not_isolated_keeps_the_order_of_the_rows():
    validation = (
        pb.Validate(pl.DataFrame(ISOLATED))
        .col_vals_geo_not_isolated(POINT, max_distance=0.1, min_rows=3)
        .interrogate()
    )
    reasons = validation.get_data_extracts(1, frame=True)["pb_reason_"].to_list()
    assert reasons == [
        *["isolated: 2 rows within 0.1, needs 3"] * 3,
        *["isolated: 1 row within 0.1, needs 3"] * 2,
        "isolated: 0 rows within 0.1, needs 3",
        *["isolated: 1 row within 0.1, needs 3"] * 2,
        "missing",
        "isolated: 0 rows within 0.1, needs 3",
    ]


def test_geo_not_isolated_of_points_in_segments():
    validation = (
        pb.Validate(pl.DataFrame(ISOLATED))
        .col_vals_geo_not_isolated(POINT, max_distance=0.1, segments="seg")
        .interrogate()
    )
    # (the rows are compared within each segment: in "b", the rows in London and at (0, 0) are
    # alone)
    assert [_units(validation, i) for i in (1, 2)] == [(4, 3), (0, 3)]


def test_geo_not_isolated_matches_the_distances_of_every_pair():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(20)
    # (clusters and lone points, with coordinates to 2 decimals, so that many are on the edges of
    # the cells or exactly `max_distance` apart)
    centres = rng.uniform(-1, 1, size=(30, 2))
    sizes = rng.integers(1, 12, size=30)
    xy = np.concatenate([c + rng.normal(0, 0.04, size=(n, 2)) for c, n in zip(centres, sizes)])
    xy = np.round(xy, 2)
    dx = xy[:, None, 0] - xy[None, :, 0]
    dy = xy[:, None, 1] - xy[None, :, 1]
    tbl = pl.DataFrame({"id": range(len(xy)), "lon": xy[:, 0], "lat": xy[:, 1]})
    for max_distance in (0.03, 0.05, 0.1):
        others = (dx * dx + dy * dy <= max_distance * max_distance).sum(axis=1) - 1
        for min_rows in (1, 3, 8):
            expected = {i for i in range(len(xy)) if others[i] < min_rows}
            validation = (
                pb.Validate(tbl)
                .col_vals_geo_not_isolated(POINT, max_distance=max_distance, min_rows=min_rows)
                .interrogate()
            )
            assert set(_failing_reasons(validation)) == expected
            reasons = _failing_reasons(validation)
            for i in list(expected)[:20]:
                assert reasons[i].startswith(f"isolated: {others[i]} row")


@pytest.mark.parametrize("kind", ["pandas", "duckdb", "sqlite"])
def test_geo_not_isolated_matches_the_distances_of_every_pair_in_other_backends(kind):
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(21)
    xy = np.round(rng.uniform(0, 1, size=(600, 2)), 2)
    dx = xy[:, None, 0] - xy[None, :, 0]
    dy = xy[:, None, 1] - xy[None, :, 1]
    others = (dx * dx + dy * dy <= 0.04 * 0.04).sum(axis=1) - 1
    data = {"id": list(range(len(xy))), "lon": xy[:, 0].tolist(), "lat": xy[:, 1].tolist()}
    validation = (
        pb.Validate(_table(kind, data))
        .col_vals_geo_not_isolated(POINT, max_distance=0.04, min_rows=2)
        .interrogate()
    )
    assert _units(validation) == (int((others >= 2).sum()), int((others < 2).sum()))
    assert set(_failing_reasons(validation)) == {i for i in range(len(xy)) if others[i] < 2}


def test_geo_not_isolated_of_far_and_infinite_points():
    # (equal points are near each other, even infinite ones or ones beyond the grid, and others
    # beyond it aren't near each other)
    tbl = pl.DataFrame(
        {
            "id": range(7),
            "lon": [float("inf"), float("inf"), 1e300, 1e300, 2e300, 0.0, float("nan")],
            "lat": [0.0] * 7,
        }
    )
    validation = (
        pb.Validate(tbl).col_vals_geo_not_isolated(POINT, max_distance=1e-300).interrogate()
    )
    assert not validation.validation_info[0].eval_error
    assert _failing_reasons(validation) == {
        4: "isolated: 0 rows within 1e-300",
        5: "isolated: 0 rows within 1e-300",
        6: "missing",
    }


def test_geo_not_isolated_of_one_row_and_of_none():
    tbl = pl.DataFrame({"lon": [1.0, None], "lat": [0.5, 0.5]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_not_isolated(POINT, max_distance=0.1)
        .col_vals_geo_not_isolated(POINT, max_distance=0.1, na_pass=True, pre=lambda t: t[1:])
        .interrogate()
    )
    assert _units(validation, 1) == (0, 2)
    assert _note(validation, "geo_not_isolated", 1) == (
        "1 row has no other row within 0.1 of its point. It's at (1, 0.5). 1 row had a missing "
        "value and failed."
    )
    assert _units(validation, 2) == (1, 0)
    assert _note(validation, "geo_not_isolated", 2) == (
        "Every point has another row's point within 0.1 of it. 1 row had a missing value and "
        "passed with `na_pass=True`."
    )


def test_geo_not_isolated_of_one_location_and_many():
    validation = (
        pb.Validate(pl.DataFrame({"lon": [5.0, 5.0, 7.0], "lat": [9.0, 9.0, 9.0]}))
        .col_vals_geo_not_isolated(POINT, max_distance=0.1, min_rows=2)
        .interrogate()
    )
    assert _note(validation, "geo_not_isolated") == (
        "3 rows have fewer than 2 other rows within 0.1 of their point. They're at (7, 9) (in NG, "
        "0 other rows near) and (5, 9) (in NG, 1 other row near)."
    )
    lon = [float(k) for k in range(8)]
    validation = (
        pb.Validate(pl.DataFrame({"lon": lon, "lat": [0.5] * len(lon)}))
        .col_vals_geo_not_isolated(POINT, max_distance=0.1)
        .interrogate()
    )
    # (only the first 5 locations by x and y are named; the points in the sea are in no country)
    assert _note(validation, "geo_not_isolated") == (
        "8 rows have no other row within 0.1 of their point. They're at 8 locations; the first 5 "
        "by x and y: (0, 0.5), (1, 0.5), (2, 0.5), (3, 0.5), and (4, 0.5)."
    )
    validation = (
        pb.Validate(pl.DataFrame({"lon": [5.0, 5.0], "lat": [9.0, 9.0]}))
        .col_vals_geo_not_isolated(POINT, max_distance=0.1, min_rows=2)
        .interrogate()
    )
    assert _note(validation, "geo_not_isolated") == (
        "2 rows have fewer than 2 other rows within 0.1 of their point. They're at one location, "
        "(5, 9) (in NG, 1 other row near)."
    )


# Two points 0.05 apart, a point in 3D and one 0.05 from it, a point in the Atlantic, a line from
# the first point, an empty point, and a missing value
ISOLATED_WKT = [
    "POINT (0 0)",
    "POINT (0.05 0)",
    "POINT Z (10 10 1)",
    "POINT (10.05 10)",
    "POINT (-40 30)",
    "LINESTRING (0 0, 1 1)",
    "POINT EMPTY",
    None,
]

ISOLATED_UNUSABLE = (
    "1 row had an empty geometry; like missing values, it {0}. 1 row had a missing value and {0}."
)


@pytest.mark.parametrize("kind", SHAPE_KINDS)
def test_geo_not_isolated_of_geometries(kind):
    format = _format(kind)
    validation = (
        pb.Validate(_shapes(kind, wkts=ISOLATED_WKT))
        .col_vals_geo_not_isolated("geom", max_distance=0.1, format=format)
        .col_vals_geo_not_isolated("geom", max_distance=0.1, format=format, na_pass=True)
        .interrogate()
    )
    assert not any(info.eval_error for info in validation.validation_info)
    # (the line passes, since it starts at the first point)
    assert [_units(validation, i) for i in (1, 2)] == [(5, 3), (7, 1)]
    assert _failing_reasons(validation) == {
        4: "isolated: 0 rows within 0.1",
        6: "empty",
        7: "missing",
    }
    note = "1 row has no other row within 0.1 of its geometry. It's at (-40, 30). "
    assert _note(validation, "geo_not_isolated", 1) == note + ISOLATED_UNUSABLE.format("failed")
    assert _note(validation, "geo_not_isolated", 2) == (
        note + ISOLATED_UNUSABLE.format("passed with `na_pass=True`")
    )


def test_geo_not_isolated_undecodable_values():
    tbl = pl.DataFrame({"id": [0, 1, 2], "geom": ["POINT (0 0)", "POINT (0 0.01)", "POINT (1"]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_not_isolated("geom", max_distance=0.1, format="wkt")
        .interrogate()
    )
    assert _units(validation) == (2, 1)
    assert _failing_reasons(validation) == {2: "undecodable"}
    assert _note(validation, "geo_not_isolated") == (
        "Every point has another row's point within 0.1 of it. 1 row had a geometry that can't be "
        "decoded; like missing values, it failed."
    )


def test_geo_not_isolated_of_lines_and_polygons_only():
    # (the line runs along the polygon's edge, and the second line is 2 from both)
    tbl = pl.DataFrame(
        {
            "id": [0, 1, 2],
            "geom": [
                "LINESTRING (0 0, 1 1)",
                "POLYGON ((0 0, 1 0, 1 1, 0 0))",
                "LINESTRING (0 3, 3 3)",
            ],
        }
    )
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_not_isolated("geom", max_distance=0.1, format="wkt")
        .col_vals_geo_not_isolated("geom", max_distance=2, format="wkt")
        .col_vals_geo_not_isolated("geom", max_distance=0.1, min_rows=2, format="wkt")
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2, 3)] == [(2, 1), (3, 0), (0, 3)]
    assert _failing_reasons(validation) == {2: "isolated: 0 rows within 0.1"}
    assert _note(validation, "geo_not_isolated", 1) == (
        "1 row has no other row within 0.1 of its geometry. It's at LINESTRING (0 3, 3 3)."
    )
    assert _note(validation, "geo_not_isolated", 2) == (
        "Every geometry has another row's geometry within 2 of it."
    )
    assert _failing_reasons(validation, 3) == {
        0: "isolated: 1 row within 0.1, needs 2",
        1: "isolated: 1 row within 0.1, needs 2",
        2: "isolated: 0 rows within 0.1, needs 2",
    }


def test_geo_not_isolated_of_a_projected_crs_has_no_countries():
    gpd = pytest.importorskip("geopandas")
    tbl = gpd.GeoDataFrame(geometry=[Point(-97, 38), Point(0, 0), Point(50, 0)], crs="EPSG:3857")
    validation = (
        pb.Validate(tbl).col_vals_geo_not_isolated("geometry", max_distance=60).interrogate()
    )
    assert _note(validation, "geo_not_isolated") == (
        "1 row has no other row within 60 of its point. It's at (-97, 38)."
    )


# A square and a polygon 0.05 from it, a line of one point and a point 0.05 from it, two points
# as one multipoint, a line 2 above the square, and a polygon whose boundary crosses itself (two
# triangles, which meet the square and are 0.05 from the second polygon)
ISOLATED_SHAPES_WKT = [
    "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))",
    "POLYGON ((1.05 0, 2 0, 2 1, 1.05 1, 1.05 0))",
    "LINESTRING (5 5, 5 5)",
    "POINT (5 5.05)",
    "MULTIPOINT ((20 20), (30 30))",
    "LINESTRING (0 3, 3 3)",
    "POLYGON ((0 0, 1 1, 1 0, 0 1, 0 0))",
]


@pytest.mark.parametrize("kind", SHAPE_KINDS)
def test_geo_not_isolated_of_shapes(kind):
    # (a line of one point is near the point, once it's made valid)
    format = _format(kind)
    validation = (
        pb.Validate(_shapes(kind, wkts=ISOLATED_SHAPES_WKT))
        .col_vals_geo_not_isolated("geom", max_distance=0.1, format=format)
        .col_vals_geo_not_isolated("geom", max_distance=0.1, min_rows=2, format=format)
        .col_vals_geo_not_isolated("geom", max_distance=2, format=format)
        .interrogate()
    )
    assert not any(info.eval_error for info in validation.validation_info)
    assert _failing_reasons(validation) == {
        4: "isolated: 0 rows within 0.1",
        5: "isolated: 0 rows within 0.1",
    }
    assert _failing_reasons(validation, 2) == {
        2: "isolated: 1 row within 0.1, needs 2",
        3: "isolated: 1 row within 0.1, needs 2",
        4: "isolated: 0 rows within 0.1, needs 2",
        5: "isolated: 0 rows within 0.1, needs 2",
    }
    assert _failing_reasons(validation, 3) == {4: "isolated: 0 rows within 2"}
    assert _note(validation, "geo_not_isolated") == (
        "2 rows have no other row within 0.1 of their geometry. They're at LINESTRING (0 3, 3 3) "
        "and MULTIPOINT ((30 30), (20 20))."
    )


def test_geo_not_isolated_of_shapes_matches_the_distances_of_every_pair():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(22)
    # (small polygons, lines, and points, with coordinates to 2 decimals, and some copies; the
    # distances are off the grid of 0.01, since a distance on it rounds either way by the order of
    # a polygon's vertices)
    centres = np.round(rng.uniform(0, 3, size=(160, 2)), 2)
    shapes = []
    for k, (x, y) in enumerate(centres):
        if k % 3 == 0:
            shapes.append(shapely.box(x, y, x + 0.05, y + 0.03))
        elif k % 3 == 1:
            shapes.append(shapely.LineString([(x, y), (x + 0.04, y - 0.02)]))
        else:
            shapes.append(shapely.Point(x, y))
    shapes += shapes[:10]
    wkts = [shape.wkt for shape in shapes]
    distances = shapely.distance(np.array(shapes)[:, None], np.array(shapes)[None, :])
    for kind in ("wkt", "duckdb"):
        tbl = _shapes(kind, wkts=wkts)
        for max_distance in (0.025, 0.105):
            others = (distances <= max_distance).sum(axis=1) - 1
            for min_rows in (1, 3):
                expected = {i for i in range(len(wkts)) if others[i] < min_rows}
                validation = (
                    pb.Validate(tbl)
                    .col_vals_geo_not_isolated(
                        "geom", max_distance=max_distance, min_rows=min_rows, format=_format(kind)
                    )
                    .interrogate()
                )
                reasons = _failing_reasons(validation)
                assert set(reasons) == expected
                for i in expected:
                    assert reasons[i].startswith(f"isolated: {others[i]} row")
                assert _note(validation, "geo_not_isolated").startswith(f"{len(expected)} row")


@pytest.mark.parametrize("kind", ["wkt", "duckdb"])
def test_geo_not_isolated_of_shapes_lists_the_first_locations(kind):
    # (7 lines far apart, and one with a copy, listed by their lowest x and y)
    wkts = [f"LINESTRING ({10 * k} 0, {10 * k} 1)" for k in (6, 2, 5, 0, 4, 1, 3)]
    wkts += ["LINESTRING (30 0, 30 1)", "POINT (0 50)"]
    validation = (
        pb.Validate(_shapes(kind, wkts=wkts))
        .col_vals_geo_not_isolated("geom", max_distance=1, format=_format(kind))
        .interrogate()
    )
    assert _units(validation) == (2, 7)
    assert _note(validation, "geo_not_isolated") == (
        "7 rows have no other row within 1 of their geometry. They're at 7 locations; the first 5 "
        "by x and y: LINESTRING (0 0, 0 1), (0, 50), LINESTRING (10 0, 10 1), "
        "LINESTRING (20 0, 20 1), and LINESTRING (40 0, 40 1)."
    )


@pytest.mark.parametrize("tbl_type", ["polars", "duckdb", "geopandas"])
def test_geo_not_isolated_of_lisbon_parcels(tbl_type):
    # (parcel P046 has longitude and latitude in a CRS of meters, so it's 138 km from the others)
    validation = (
        pb.Validate(pb.load_dataset("lisbon_parcels", tbl_type=tbl_type))
        .col_vals_geo_not_isolated(
            "geometry", max_distance=1, format="wkt" if tbl_type == "polars" else None
        )
        .interrogate()
    )
    assert _units(validation) == (84, 1)
    extract = validation.get_data_extracts(1, frame=True)
    assert list(extract["parcel"]) == ["P046"]
    assert list(extract["pb_reason_"]) == ["isolated: 0 rows within 1"]


def test_geo_not_isolated_of_shapes_texts():
    tbl = pl.DataFrame({"id": range(len(ISOLATED_SHAPES_WKT)), "geom": ISOLATED_SHAPES_WKT})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_not_isolated("geom", max_distance=0.1, format="wkt", brief=True)
        .col_vals_geo_not_isolated("geom", max_distance=100, format="wkt")
        .interrogate()
    )
    assert validation.validation_info[0].autobrief == (
        "Expect that every geometry in `geom` has other rows within 0.1 of it (at least 1)."
    )
    assert _note(validation, "geo_not_isolated", 2) == (
        "Every geometry has another row's geometry within 100 of it."
    )
    html = validation.get_step_report(i=1).as_raw_html()
    assert "has ≥ 1 other rows within 0.1 of each geometry" in html

    validation = (
        pb.Validate(tbl, lang="fr")
        .col_vals_geo_not_isolated("geom", max_distance=0.1, format="wkt", brief=True)
        .col_vals_geo_not_isolated("geom", max_distance=100, format="wkt")
        .interrogate()
    )
    assert validation.validation_info[0].autobrief == (
        "On s'attend à ce que chaque géométrie de `geom` ait au moins 1 autres lignes à 0.1 ou "
        "moins d'elle."
    )
    assert _note(validation, "geo_not_isolated", 1) == (
        "Lignes ayant moins de `min_rows=1` autres lignes à 0.1 ou moins de leur géométrie : 2 "
        "(emplacements : 2). Les emplacements qui ont le moins d'autres lignes proches : "
        "LINESTRING (0 3, 3 3): 0; MULTIPOINT ((30 30), (20 20)): 0."
    )
    assert _note(validation, "geo_not_isolated", 2) == (
        "Chaque géométrie a au moins `min_rows=1` autres lignes à 100 ou moins d'elle."
    )
    html = validation.get_step_report(i=1).as_raw_html()
    assert "a ≥ 1 autres lignes à 0.1 ou moins de chaque géométrie" in html


@pytest.mark.parametrize(
    "arguments",
    [
        {"max_distance": 0},
        {"max_distance": -1},
        {"max_distance": True},
        {"max_distance": float("inf")},
        {"max_distance": float("nan")},
        {"max_distance": "0.1"},
        {"max_distance": 0.1, "min_rows": 0},
        {"max_distance": 0.1, "min_rows": 1.5},
        {"max_distance": 0.1, "min_rows": True},
        {"max_distance": 0.1, "na_pass": None},
        {"max_distance": 0.1, "format": "geojson"},
    ],
)
def test_geo_not_isolated_errors(arguments):
    name = list(arguments)[-1]
    with pytest.raises(ValueError, match=f"{name}="):
        pb.Validate(pl.DataFrame({"geom": ISOLATED_WKT})).col_vals_geo_not_isolated(
            "geom", **arguments
        )


def test_geo_not_isolated_of_a_point_with_a_format_is_an_error():
    with pytest.raises(ValueError, match="format="):
        pb.Validate(pl.DataFrame(ISOLATED)).col_vals_geo_not_isolated(
            POINT, max_distance=0.1, format="wkt"
        )


def test_geo_not_isolated_reports():
    validation = (
        pb.Validate(pl.DataFrame(ISOLATED))
        .col_vals_geo_not_isolated(POINT, max_distance=0.1, brief=True)
        .col_vals_geo_not_isolated(POINT, max_distance=0.5, min_rows=2, brief=True)
        .interrogate()
    )
    assert [info.autobrief for info in validation.validation_info] == [
        "Expect that every point in (`lon`, `lat`) has other rows within 0.1 of it (at least 1).",
        "Expect that every point in (`lon`, `lat`) has other rows within 0.5 of it (at least 2).",
    ]
    html = validation.get_tabular_report().as_raw_html()
    assert "WITHIN 0.1" in html and "WITHIN 0.5" in html and "≥ 2 ROWS" in html
    assert "≥ 1 ROWS" not in html
    html = validation.get_step_report(i=2).as_raw_html()
    assert "has ≥ 2 other rows within 0.5 of each point" in html
    assert "isolated: 1 row within 0.5, needs 2" in html
    assert validation.get_data_extracts(1, frame=True).columns == [
        "_row_num_",
        "id",
        "lon",
        "lat",
        "seg",
        "pb_reason_",
    ]


def test_geo_not_isolated_in_pyspark():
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
    rows = list(zip(*(ISOLATED[name] for name in ("id", "lon", "lat"))))
    tbl = spark.createDataFrame(rows, "id long, lon double, lat double")
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_not_isolated(POINT, max_distance=0.1)
        .col_vals_geo_not_isolated(POINT, max_distance=0.1, min_rows=2)
        .interrogate()
    )
    assert not any(info.eval_error for info in validation.validation_info)
    assert [_units(validation, i) for i in (1, 2)] == [(7, 3), (3, 7)]
    assert _note(validation, "geo_not_isolated", 2) == ISOLATED_NOTE_2


def _isolated():
    return (
        pb.Validate(pl.DataFrame(ISOLATED), tbl_name="customers")
        .col_vals_geo_not_isolated(POINT, max_distance=0.1)
        .col_vals_geo_not_isolated(POINT, max_distance=0.1, min_rows=2, na_pass=True)
    )


def test_geo_not_isolated_round_trip(tmp_path):
    validation = _isolated()
    tbl = pl.DataFrame(ISOLATED)

    code = validation.to_code()
    point = 'pb.geo.point(lon="lon", lat="lat")'
    assert f".col_vals_geo_not_isolated(columns={point}, max_distance=0.1)" in code
    assert "max_distance=0.1, min_rows=2, na_pass=True" in code
    namespace = {}
    exec(code.replace("your_data", "data"), {"pb": pb, "data": tbl}, namespace)
    from_code = namespace["validation"].interrogate()

    yaml_str = validation.to_yaml()
    assert "max_distance: 0.1" in yaml_str and "min_rows: 2" in yaml_str
    from_yaml = pb.yaml_interrogate(yaml_str, set_tbl=tbl)

    interrogated = validation.interrogate()
    expected = [_units(interrogated, i) for i in (1, 2)]
    assert expected == [(7, 3), (4, 6)]
    assert [_units(from_code, i) for i in (1, 2)] == expected
    assert [_units(from_yaml, i) for i in (1, 2)] == expected

    pb.write_results(interrogated, "customers.json", path=tmp_path)
    restored = pb.read_results(tmp_path / "customers.json")
    assert restored.get_json_report() == interrogated.get_json_report()
    assert restored.validation_info[1].values == {
        "max_distance": 0.1,
        "min_rows": 2,
        "format": None,
    }
    assert "≥ 2 ROWS" in restored.get_tabular_report().as_raw_html()


def test_geo_not_isolated_in_steps_collection_and_step_keys():
    steps = pb.Steps().col_vals_geo_not_isolated(POINT, max_distance=0.1, min_rows=2)
    validation = pb.Validate(pl.DataFrame(ISOLATED)).add_steps(steps).interrogate()
    assert _units(validation) == (3, 7)
    validation = (
        pb.Validate(pl.DataFrame(ISOLATED))
        .col_vals_geo_not_isolated(POINT, max_distance=0.1)
        .col_vals_geo_not_isolated(POINT, max_distance=0.1, min_rows=1)
        .col_vals_geo_not_isolated(POINT, max_distance=0.2)
        .col_vals_geo_not_isolated(POINT, max_distance=0.1, min_rows=2)
        .col_vals_geo_not_isolated(POINT, max_distance=0.1, na_pass=True)
    )
    keys = [_key(validation, i) for i in range(1, 6)]
    assert keys[0] == keys[1]
    assert len({keys[0], *keys[2:]}) == 4


def test_geo_not_isolated_in_other_languages():
    validation = (
        pb.Validate(pl.DataFrame(ISOLATED), lang="fr")
        .col_vals_geo_not_isolated(POINT, max_distance=0.1, brief=True)
        .col_vals_geo_not_isolated(POINT, max_distance=0.1, min_rows=2, na_pass=True)
        .col_vals_geo_not_isolated(POINT, max_distance=200)
        .interrogate()
    )
    assert validation.validation_info[0].autobrief == (
        "On s'attend à ce que chaque point de (`lon`, `lat`) ait au moins 1 autres lignes à 0.1 "
        "ou moins de lui."
    )
    assert _note(validation, "geo_not_isolated", 1) == (
        "Lignes ayant moins de `min_rows=1` autres lignes à 0.1 ou moins de leur point : 2 "
        "(emplacements : 2). Les emplacements qui ont le moins d'autres lignes proches : "
        "(3.38, 6.52) (NG): 0; (151.21, -33.87) (AU): 0. Lignes avec une valeur manquante : 1 "
        "(en échec)."
    )
    assert _note(validation, "geo_not_isolated", 2).endswith(
        "Lignes avec une valeur manquante : 1 (réussies avec `na_pass=True`)."
    )
    assert _note(validation, "geo_not_isolated", 3) == (
        "Chaque point a au moins `min_rows=1` autres lignes à 200 ou moins de lui. Lignes avec une "
        "valeur manquante : 1 (en échec)."
    )
    html = validation.get_step_report(i=2).as_raw_html()
    assert "a ≥ 2 autres lignes à 0.1 ou moins de chaque point" in html


# ---------------------------------------------------------------------------
# `col_vals_geo_in_region()` with a region in each row, and `region="land"`
# ---------------------------------------------------------------------------

# Paris, Berlin given as alpha-3 in lower case, Cayenne (in France's boundary), Paris given as
# Germany and as the US, Vancouver swapped, the Atlantic, an unknown code, a missing longitude,
# and a missing code
CUSTOMERS = {
    "id": list(range(10)),
    "lon": [2.35, 13.40, -52.33, 2.35, 2.35, 49.28, -30.0, 2.35, None, 2.35],
    "lat": [48.86, 52.52, 4.94, 48.86, 48.86, -123.12, 30.0, 48.86, 10.0, 48.86],
    "country": ["FR", "deu", "GF", "DE", "US", "CA", "FR", "XX", "FR", None],
}

CUSTOMERS_REASONS = {
    3: "outside",
    4: "outside",
    5: "outside: inside with lat/lon swapped",
    6: "outside",
    7: "region: no boundary for 'XX'",
    8: "missing",
    9: "missing",
}

CUSTOMERS_NOTE = (
    "1 of the 4 failing points is inside the region with latitude and longitude swapped. Of the "
    "points outside, 1 given DE is in FR, 1 given FR is in no country, and 1 given US is in FR. "
    "1 row has a country code with no bundled boundary, and failed: 'XX' (1). 2 rows had a "
    "missing value and failed."
)


@pytest.mark.parametrize("kind", BACKENDS)
def test_points_in_the_country_of_each_row(kind):
    validation = (
        pb.Validate(_table(kind, CUSTOMERS))
        .col_vals_geo_in_region(POINT, region=pb.col("country"))
        .interrogate()
    )
    assert _units(validation) == (3, 7)
    assert _failing_reasons(validation) == CUSTOMERS_REASONS
    info = validation.validation_info[0].val_info
    assert info["statuses"] == {"in": 3, "out": 3, "out_swapped": 1, "no_region": 1}
    assert info["by_row"] == "country" and info["no_region"] == [("'XX'", 1)]
    assert info["pairs"] == [("DE", "FR", 1), ("FR", None, 1), ("US", "FR", 1)]
    assert _note(validation, "geo_in_region") == CUSTOMERS_NOTE


def test_points_in_the_country_of_each_row_with_na_pass():
    validation = (
        pb.Validate(pl.DataFrame(CUSTOMERS))
        .col_vals_geo_in_region(POINT, region=pb.col("country"), na_pass=True)
        .interrogate()
    )
    # (the missing code and the missing point pass, while the unknown code still fails)
    assert _units(validation) == (5, 5)
    assert _note(validation, "geo_in_region").endswith(
        "2 rows had a missing value and passed with `na_pass=True`."
    )


def test_points_in_the_country_of_each_row_in_pyspark():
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
    rows = list(zip(*CUSTOMERS.values()))
    tbl = spark.createDataFrame(rows, "id long, lon double, lat double, country string")
    validation = (
        pb.Validate(tbl).col_vals_geo_in_region(POINT, region=pb.col("country")).interrogate()
    )
    assert _units(validation) == (3, 7)
    assert _note(validation, "geo_in_region") == CUSTOMERS_NOTE


# A triangle in Paris, a line in Berlin, a point in Cayenne, the triangle given as Germany, a line
# near Basel given as France (it's in Switzerland), a point in the Atlantic, a point with an
# unknown code, and a missing, an empty, and an undecodable geometry
KEYED_WKT = [
    "POLYGON ((2.3 48.8, 2.4 48.8, 2.4 48.9, 2.3 48.8))",
    "LINESTRING (13.3 52.5, 13.5 52.5)",
    "POINT (-52.33 4.94)",
    "POLYGON ((2.3 48.8, 2.4 48.8, 2.4 48.9, 2.3 48.8))",
    "LINESTRING (7.5 47.5, 7.7 47.6)",
    "POINT (-30 30)",
    "POINT (2.35 48.86)",
    None,
    "POINT EMPTY",
    "POINT (1",
]
KEYED_COUNTRIES = ["FR", "DE", "GF", "DE", "FR", "FR", "XX", "FR", "FR", "FR"]


@pytest.mark.parametrize("kind", GEOMETRY_KINDS)
def test_geometries_in_the_country_of_each_row(kind):
    wkts, countries = KEYED_WKT, KEYED_COUNTRIES
    if kind != "wkt":
        # (only text can hold a geometry that can't be decoded)
        wkts, countries = wkts[:-1], countries[:-1]
    tbl = _geometries(kind, wkts, crs=4326 if kind == "postgis" else None, keys=countries)
    format = "wkt" if kind == "wkt" else None
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_in_region("geom", region=pb.col("key"), format=format)
        .interrogate()
    )
    reasons = {3: "outside", 4: "outside", 5: "outside", 6: "region: no boundary for 'XX'"}
    reasons |= {7: "missing", 8: "empty"}
    if kind == "wkt":
        reasons[9] = "undecodable"
    assert _failing_reasons(validation) == reasons
    info = validation.validation_info[0].val_info
    assert info["pairs"] == [("DE", "FR", 1), ("FR", None, 1), ("FR", "CH", 1)]
    assert _note(validation, "geo_in_region").startswith(
        "3 geometries are outside the region of their rows. Of the geometries outside, 1 given DE "
        "is in FR, 1 given FR is in no country, and 1 given FR is in CH. 1 row has a country code "
        "with no bundled boundary, and failed: 'XX' (1). "
    )


def test_countries_of_each_row_in_duckdb_are_keyed_grid_cells():
    # A region in each row is checked in the database, with the cells of each row's country
    tbl = _geometries("duckdb", KEYED_WKT[:-1], keys=KEYED_COUNTRIES[:-1])
    from pointblank._geo_steps import _sql_row_grids

    region = parse_region(pb.col("key"))
    key_table, cells, margin_cells = _sql_row_grids(tbl, region)
    keys = key_table.to_pydict()
    # (the distinct codes, each with its region's number and steps; `XX` has none)
    assert sorted(keys["pb_geo_key_"]) == ["DE", "FR", "GF", "XX"]
    steps = dict(zip(keys["pb_geo_key_"], keys["pb_geo_rs_"]))
    assert steps["XX"] is None and steps["FR"] is not None
    # (`GF` is in France's boundary, so it's France's grid)
    numbers = dict(zip(keys["pb_geo_key_"], keys["pb_geo_rk_"]))
    assert numbers["GF"] == numbers["FR"] != numbers["DE"]
    assert set(cells.column("pb_rk_").to_pylist()) == {numbers["FR"], numbers["DE"]}
    assert margin_cells is not None


def test_country_of_each_row_given_in_many_ways():
    tbl = pl.DataFrame(
        {
            "lon": [2.35] * 6 + [-52.33, 96.83, 105.69, 15.6, -68.27, -171.85],
            "lat": [48.86] * 6 + [4.94, -12.17, -10.45, 78.2, 12.15, -9.2],
            "country": ["FR", "fr", " FRA ", "fra", "Fr", "FRANCE"]
            + ["GF", "CC", "CXR", "SJ", "BQ", "TK"],
        }
    )
    validation = (
        pb.Validate(tbl).col_vals_geo_in_region(POINT, region=pb.col("country")).interrogate()
    )
    # (a country's name isn't a code, and Tokelau has no boundary; the other territories are in
    # the boundaries of France, Australia, Norway, and the Netherlands)
    info = validation.validation_info[0].val_info
    assert info["no_region"] == [("'FRANCE'", 1), ("'TK'", 1)] and _units(validation) == (10, 2)


def test_country_of_each_row_of_a_column_of_numbers():
    # A code that isn't text has no boundary, and the reason gives it as it is
    tbl = pl.DataFrame({"lon": [2.35], "lat": [48.86], "country": [250]})
    validation = (
        pb.Validate(tbl).col_vals_geo_in_region(POINT, region=pb.col("country")).interrogate()
    )
    assert _units(validation) == (0, 1)
    reasons = validation.get_data_extracts(1, frame=True)["pb_reason_"].to_list()
    assert reasons == ["region: no boundary for '250'"]


def test_country_pairs_from_the_most_common_locations(monkeypatch):
    # The countries of the failing rows are found for the most common locations only
    monkeypatch.setattr(_geo_steps, "LOCATIONS_FETCHED", 2)
    tbl = pl.DataFrame(
        {
            "lon": [2.35, 2.35, 2.35, 13.40, 13.40, -3.70],
            "lat": [48.86, 48.86, 48.86, 52.52, 52.52, 40.42],
            "country": ["DE", "DE", "DE", "FR", "FR", "IT"],
        }
    )
    validation = (
        pb.Validate(tbl).col_vals_geo_in_region(POINT, region=pb.col("country")).interrogate()
    )
    info = validation.validation_info[0].val_info
    assert info["pairs"] == [("DE", "FR", 3), ("FR", "DE", 2)] and info["pairs_partial"] == 2
    assert _note(validation, "geo_in_region") == (
        "6 points are outside the region of their rows. Of the points outside, the most common: "
        "3 given DE are in FR and 2 given FR are in DE. The countries are those of the 2 most "
        "common locations of the points outside."
    )


def test_many_unknown_codes_of_each_row():
    codes = ["QA1", "QB", "QC", "QD", "QE", "QF", "QF", "QG"]
    tbl = pl.DataFrame({"lon": [2.35] * 8, "lat": [48.86] * 8, "country": codes})
    validation = (
        pb.Validate(tbl).col_vals_geo_in_region(POINT, region=pb.col("country")).interrogate()
    )
    info = validation.validation_info[0].val_info
    assert info["no_region"] == [("'QF'", 2), ("'QA1'", 1), ("'QB'", 1), ("'QC'", 1), ("'QD'", 1)]
    assert _note(validation, "geo_in_region") == (
        "No point is outside the region. 8 rows have a country code with no bundled boundary, and "
        "failed: the most common: 'QF' (2), 'QA1' (1), 'QB' (1), 'QC' (1), and 'QD' (1)."
    )


# Two squares of district `a` (which touch), a square of district `b`, a polygon that isn't
# valid (which is left out), and a missing key
DISTRICTS_WKT = [
    "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))",
    "POLYGON ((1 0, 2 0, 2 1, 1 1, 1 0))",
    "POLYGON ((5 5, 6 5, 6 6, 5 6, 5 5))",
    "POLYGON ((0 0, 1 1, 1 0, 0 1, 0 0))",
    "POLYGON ((8 8, 9 8, 9 9, 8 9, 8 8))",
]
DISTRICT_NAMES = ["a", "a", "b", "c", None]

# In `a`, in the other square of `a`, in `b`, given `b` but in `a`, an unknown key, a missing key,
# and a point given `c`, whose only polygon isn't valid
STORES_BY_DISTRICT = {
    "id": list(range(7)),
    "x": [0.5, 1.5, 5.5, 0.5, 9.0, 3.0, 0.5],
    "y": [0.5, 0.5, 5.5, 0.5, 9.0, 3.0, 0.5],
    "district": ["a", "a", "b", "b", "z", None, "c"],
}


def _districts(crs="EPSG:4326"):
    gpd = pytest.importorskip("geopandas")
    geometries = [shapely.from_wkt(wkt) for wkt in DISTRICTS_WKT]
    return gpd.GeoDataFrame({"name": DISTRICT_NAMES}, geometry=geometries, crs=crs)


@pytest.mark.parametrize("kind", BACKENDS)
def test_points_in_the_district_of_each_row(kind):
    point = pb.geo.point(lon="x", lat="y")
    validation = (
        pb.Validate(_table(kind, STORES_BY_DISTRICT))
        .col_vals_geo_in_region(
            point, region=pb.col("district"), ref_table=_districts(), ref_column="name"
        )
        .interrogate()
    )
    assert _units(validation) == (3, 4)
    assert _failing_reasons(validation) == {
        3: "outside",
        4: "region: no polygon for 'z'",
        5: "missing",
        6: "region: no polygon for 'c'",
    }
    info = validation.validation_info[0].val_info
    assert info["by_row"] == "table" and "pairs" not in info
    assert info["excluded"] == {"invalid": 1}
    assert _note(validation, "geo_in_region") == (
        "1 point is outside the region of its row. 2 rows have a key that isn't in "
        "`ref_table=`, and failed: 'c' (1) and 'z' (1). 1 row had a missing value and failed. "
        "The table in `ref_table=` had 1 invalid polygon, which was left out of the region."
    )


@pytest.mark.parametrize("kind", GEOMETRY_KINDS)
def test_geometries_in_the_district_of_each_row(kind):
    wkts = ["POLYGON ((0.5 0.2, 1.5 0.2, 1.5 0.8, 0.5 0.2))", "POINT (5.5 5.5)", "POINT (0.5 0.5)"]
    wkts += ["POINT (9 9)", None]
    keys = ["a", "b", "b", "z", "a"]
    tbl = _geometries(kind, wkts, crs=4326 if kind == "postgis" else None, keys=keys)
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_in_region(
            "geom",
            region=pb.col("key"),
            ref_table=_districts(),
            ref_column="name",
            format="wkt" if kind == "wkt" else None,
        )
        .interrogate()
    )
    # (the triangle across the two squares of `a` is in their union)
    assert _failing_reasons(validation) == {
        2: "outside",
        3: "region: no polygon for 'z'",
        4: "missing",
    }


@pytest.mark.parametrize("kind", ["wkb", "pyarrow", "duckdb"])
def test_district_of_each_row_from_tables_of_every_kind(kind):
    districts = _geometries(kind, DISTRICTS_WKT, keys=DISTRICT_NAMES)
    validation = (
        pb.Validate(pl.DataFrame(STORES_BY_DISTRICT))
        .col_vals_geo_in_region(
            pb.geo.point(lon="x", lat="y"),
            region=pb.col("district"),
            ref_table=districts,
            ref_column="key",
        )
        .interrogate()
    )
    assert _units(validation) == (3, 4)
    assert validation.validation_info[0].val_info["excluded"] == {"invalid": 1}


def test_district_of_each_row_with_keys_that_are_numbers():
    gpd = pytest.importorskip("geopandas")
    districts = gpd.GeoDataFrame({"code": [10, 20]}, geometry=[box(0, 0, 1, 1), box(5, 5, 6, 6)])
    tbl = pl.DataFrame(
        {"x": [0.5, 5.5, 0.5, 3.0], "y": [0.5, 5.5, 0.5, 3.0], "d": [10, 20, 20, 30]}
    )
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_in_region(
            pb.geo.point(lon="x", lat="y"),
            region=pb.col("d"),
            ref_table=districts,
            ref_column="code",
        )
        .interrogate()
    )
    assert _units(validation) == (2, 2)
    reasons = validation.get_data_extracts(1, frame=True)["pb_reason_"].to_list()
    assert reasons == ["outside", "region: no polygon for '30'"]


def test_district_of_each_row_in_another_crs():
    # A table of polygons in another CRS than the points' is an evaluation error
    tbl = pl.DataFrame(STORES_BY_DISTRICT)
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_in_region(
            pb.geo.point(lon="x", lat="y"),
            region=pb.col("district"),
            ref_table=_districts(crs="EPSG:3857"),
            ref_column="name",
        )
        .interrogate()
    )
    info = validation.validation_info[0]
    assert info.eval_error and info.n_passed is None


def test_district_of_each_row_without_shapely(monkeypatch):
    # Without shapely, the table's polygons are read when the step runs (and shapely is needed)
    from pointblank import _geo

    monkeypatch.setattr(_geo, "_shapely_or_none", lambda: None)
    region = parse_region(pb.col("district"), ref_table=_districts(), ref_column="name")
    assert region._unread[0] == "ref_table" and region._polygons is None
    monkeypatch.undo()
    assert region.row_region("a").geometry().covers(Point(1.5, 0.5))
    assert region.row_region("z") is None and region.n_polygons == 4


@pytest.mark.parametrize(
    "arguments, error, match",
    [
        ({"region": pb.col("d"), "ref_table": "zones"}, ValueError, "go together"),
        ({"region": pb.col("d"), "ref_column": "name"}, ValueError, "go together"),
        ({"region": "CA", "ref_column": "name"}, ValueError, "pb.col"),
        ({"region": pb.col("d"), "ref_table": [1, 2], "ref_column": "name"}, TypeError, "table"),
        ({"region": pb.col("d"), "ref_column": 1, "ref_table": None}, ValueError, "go together"),
        ({"region": pb.col(pb.starts_with("d"))}, TypeError, "one column"),
    ],
)
def test_region_of_each_row_errors(arguments, error, match):
    with pytest.raises(error, match=match):
        pb.Validate(pl.DataFrame(STORES_BY_DISTRICT)).col_vals_geo_in_region(
            pb.geo.point(lon="x", lat="y"), **arguments
        )


def test_region_of_each_row_errors_of_the_table():
    gpd = pytest.importorskip("geopandas")
    point = pb.geo.point(lon="x", lat="y")
    validation = pb.Validate(pl.DataFrame(STORES_BY_DISTRICT))
    with pytest.raises(ValueError, match="isn't a column of `ref_table=`"):
        validation.col_vals_geo_in_region(
            point, region=pb.col("district"), ref_table=_districts(), ref_column="district"
        )
    with pytest.raises(TypeError, match="`ref_column=` must be the name of a column"):
        validation.col_vals_geo_in_region(
            point, region=pb.col("district"), ref_table=_districts(), ref_column=1
        )
    lines = gpd.GeoDataFrame({"name": ["a"]}, geometry=[shapely.from_wkt("LINESTRING (0 0, 1 1)")])
    with pytest.raises(ValueError, match="in `ref_table=` must have one geometry column"):
        validation.col_vals_geo_in_region(
            point,
            region=pb.col("district"),
            ref_table=pl.DataFrame({"name": ["a"], "wkt": [DISTRICTS_WKT[0]]}),
            ref_column="name",
        )
    with pytest.raises(ValueError, match="has no valid polygons"):
        validation.col_vals_geo_in_region(
            point, region=pb.col("district"), ref_table=lines, ref_column="name"
        )


def test_alpha_3_codes_and_territories_in_one_region():
    assert parse_region("FRA").label == "FR" and parse_region(["can", "USA"]).label == "CA or US"
    assert parse_region("gf").label == "GF"
    assert parse_region("GF").geometry().covers(Point(-52.33, 4.94))
    # (French Guiana is checked against France's boundary, which has Paris too)
    assert parse_region("GF").geometry().covers(Point(2.35, 48.86))
    assert _geo_region.country_code(" deu ") == "DE"
    assert _geo_region.country_code("ATA") == "AQ" and _geo_region.country_code("XKX") == "XK"
    assert _geo_region.country_code("EU") is None and _geo_region.country_code(276) is None
    assert _geo_region.boundary_codes(("GF", "FR", "CC", "CX")) == ("FR", "AU")
    assert _geo_region.country_code("sjm") == "SJ" and _geo_region.country_code("TK") is None
    with pytest.raises(ValueError, match="alpha-2 or alpha-3"):
        parse_region("XXX")
    tbl = pl.DataFrame({"lon": [-52.33, 2.35], "lat": [4.94, 48.86]})
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_in_region(POINT, region="GF")
        .col_vals_geo_in_region(POINT, region="FRA")
        .interrogate()
    )
    assert [_units(validation, i) for i in (1, 2)] == [(2, 0), (2, 0)]


# Paris, the Pacific, Cape Town swapped, the Caspian Sea (whose latitude and longitude swapped are in
# Russia), Lake Victoria, and a point off the coast of Brittany (within the margin)
LAND = {
    "id": list(range(6)),
    "lon": [2.35, -150.0, -33.92, 50.5, 33.0, -4.80],
    "lat": [48.86, 20.0, 18.42, 42.0, -1.0, 48.40],
}


@pytest.mark.parametrize("kind", ["polars", "pandas", "duckdb", "sqlite"])
def test_points_on_land(kind):
    validation = (
        pb.Validate(_table(kind, LAND)).col_vals_geo_in_region(POINT, region="land").interrogate()
    )
    assert _failing_reasons(validation) == {
        1: "outside",
        2: "outside: inside with lat/lon swapped",
        3: "outside: inside with lat/lon swapped",
    }
    info = validation.validation_info[0].val_info
    assert info["statuses"]["in_margin"] == 1 and "by_row" not in info


def test_land_is_cached():
    _geo_region.countries_boundary.cache_clear()
    _geo_region.countries_grid.cache_clear()
    for region in ("land", " LAND ", "Land"):
        assert parse_region(region).label == "land"
        for kind in ("polars", "duckdb"):
            validation = pb.Validate(_table(kind, LAND)).col_vals_geo_in_region(
                POINT, region=region
            )
            assert _units(validation.interrogate()) == (3, 3)
    # (the union of every boundary is made once, and so are its grid and its margin's grid)
    assert _geo_region.countries_boundary.cache_info().misses == 1
    info = _geo_region.countries_grid.cache_info()
    assert info.misses == 2 and info.hits == 4


def test_geometries_on_land_in_duckdb():
    wkts = [
        "POINT (2.35 48.86)",
        "LINESTRING (-10 45, -5 45)",
        "POLYGON ((2 48, 3 48, 3 49, 2 48))",
    ]
    in_db = pb.Validate(_geometries("duckdb", wkts)).col_vals_geo_in_region("geom", region="land")
    in_memory = pb.Validate(_geometries("wkt", wkts)).col_vals_geo_in_region(
        "geom", region="land", format="wkt"
    )
    assert _units(in_db.interrogate()) == _units(in_memory.interrogate()) == (2, 1)


def test_regions_of_each_row_and_land_in_reports():
    tbl = pl.DataFrame(STORES_BY_DISTRICT)
    point = pb.geo.point(lon="x", lat="y")
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_in_region(point, region=pb.col("district"), brief=True)
        .col_vals_geo_in_region(
            point, region=pb.col("district"), ref_table=_districts(), ref_column="name"
        )
        .col_vals_geo_in_region(point, region="land")
        .interrogate()
    )
    html = validation.get_tabular_report().as_raw_html()
    assert "district (by row)" in html and "ref_table.name (by row)" in html and ">land<" in html
    html = validation.get_step_report(i=2).as_raw_html()
    assert "region: no polygon for &#x27;z&#x27;" in html


def test_regions_of_each_row_round_trip(tmp_path):
    tbl = pl.DataFrame(CUSTOMERS)
    validation = (
        pb.Validate(tbl, tbl_name="customers")
        .col_vals_geo_in_region(POINT, region=pb.col("country"))
        .col_vals_geo_in_region(POINT, region="land", na_pass=True)
    )
    code = validation.to_code()
    assert 'region=pb.col("country"))' in code and 'region="land", na_pass=True' in code
    namespace = {}
    exec(code.replace("your_data", "data"), {"pb": pb, "data": tbl}, namespace)
    from_code = namespace["validation"].interrogate()

    yaml_str = validation.to_yaml()
    assert "region: land" in yaml_str
    from_yaml = pb.yaml_interrogate(yaml_str, set_tbl=tbl)
    # (a column written directly, without a `python:` block)
    direct = pb.yaml_interrogate(
        "tbl: customers\nsteps:\n- col_vals_geo_in_region:\n"
        '    columns: pb.geo.point(lon="lon", lat="lat")\n    region: pb.col("country")\n',
        set_tbl=tbl,
    )

    interrogated = validation.interrogate()
    expected = [_units(interrogated, i) for i in (1, 2)]
    assert expected == [(3, 7), (8, 2)]
    assert [_units(from_code, i) for i in (1, 2)] == expected
    assert [_units(from_yaml, i) for i in (1, 2)] == expected
    assert _units(direct) == expected[0]

    pb.write_results(interrogated, "customers.json", path=tmp_path)
    restored = pb.read_results(tmp_path / "customers.json")
    assert restored.get_json_report() == interrogated.get_json_report()
    region = restored.validation_info[0].values["region"]
    assert region.kind == "by_row" and region.column == "country"
    html = restored.get_tabular_report().as_raw_html()
    assert "country (by row)" in html and ">land<" in html

    copy = pickle.loads(pickle.dumps(interrogated))
    assert copy.validation_info[0].values["region"].label_with("or") == "country (by row)"


def test_region_of_each_row_with_a_table_round_trip(tmp_path):
    tbl = pl.DataFrame(STORES_BY_DISTRICT)
    point = pb.geo.point(lon="x", lat="y")
    validation = pb.Validate(tbl).col_vals_geo_in_region(
        point, region=pb.col("district"), ref_table=_districts(), ref_column="name"
    )
    with pytest.warns(UserWarning, match="ref_table="):
        code = validation.to_code()
    assert 'region=pb.col("district"), ref_table=your_ref_table, ref_column="name"' in code
    namespace = {}
    exec(
        code.replace("your_data", "data"),
        {"pb": pb, "data": tbl, "your_ref_table": _districts()},
        namespace,
    )
    assert _units(namespace["validation"].interrogate()) == (3, 4)

    # (a pickled step keeps the table's polygons, and needs the table no more)
    copy = pickle.loads(pickle.dumps(validation))
    assert _units(copy.interrogate()) == (3, 4)

    pb.write_results(validation.interrogate(), "stores.json", path=tmp_path)
    region = pb.read_results(tmp_path / "stores.json").validation_info[0].values["region"]
    assert region.ref_column == "name" and region.label_with("or") == "ref_table.name (by row)"


def test_step_keys_of_regions_of_each_row():
    tbl = pl.DataFrame(STORES_BY_DISTRICT)
    point = pb.geo.point(lon="x", lat="y")
    districts = _districts()
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_in_region(point, region=pb.col("district"))
        .col_vals_geo_in_region(point, region=pb.col("district"))
        .col_vals_geo_in_region(point, region=pb.col("id"))
        .col_vals_geo_in_region(
            point, region=pb.col("district"), ref_table=districts, ref_column="name"
        )
        .col_vals_geo_in_region(point, region="land")
        .col_vals_geo_in_region(point, region="LAND")
        .col_vals_geo_in_region(point, region="FRA")
        .col_vals_geo_in_region(point, region="FR")
    )
    keys = [_key(validation, i) for i in range(1, 9)]
    assert keys[0] == keys[1] and keys[4] == keys[5] and keys[6] == keys[7]
    assert len({keys[0], keys[2], keys[3], keys[4], keys[6]}) == 5


def test_regions_of_each_row_in_other_languages():
    validation = (
        pb.Validate(pl.DataFrame(CUSTOMERS), lang="fr")
        .col_vals_geo_in_region(POINT, region=pb.col("country"))
        .col_vals_geo_in_region(
            pb.geo.point(lon="x", lat="y"),
            region=pb.col("district"),
            ref_table=_districts(),
            ref_column="name",
            pre=lambda _: pl.DataFrame(STORES_BY_DISTRICT),
        )
        .interrogate()
    )
    assert _note(validation, "geo_in_region", 1) == (
        "Points à l'extérieur de la région : 4. Parmi eux, points à l'intérieur de la région avec "
        "la latitude et la longitude interverties : 1. Lignes hors de leur région, par pays "
        "indiqué et pays trouvé : DE → FR: 1; FR → aucun pays: 1; US → FR: 1. Lignes dont le "
        "code de pays n'a pas de frontière intégrée : 1 ('XX': 1). Lignes avec une valeur "
        "manquante : 2 (en échec)."
    )
    assert _note(validation, "geo_in_region", 2) == (
        "Points à l'extérieur de la région : 1. Lignes dont la clé n'est pas dans `ref_table=` "
        ": 2 ('c': 1; 'z': 1). Lignes avec une valeur manquante : 1 (en échec). Polygones de la "
        "table de `ref_table=` exclus de la région : polygones non valides: 1."
    )
