from __future__ import annotations

import base64
import json
import os
import re

import pytest

import pointblank as pb
from pointblank import _geo
from pointblank._interrogation import StepEvaluationError

pl = pytest.importorskip("polars")
pa = pytest.importorskip("pyarrow")
pd = pytest.importorskip("pandas")
nw = pytest.importorskip("narwhals")
pq = pytest.importorskip("pyarrow.parquet")
shapely = pytest.importorskip("shapely")

from shapely.geometry import Point, Polygon, box  # noqa: E402

POLARS_2 = int(pl.__version__.split(".")[0]) >= 2

BOWTIE = Polygon([(0, 0), (1, 1), (1, 0), (0, 1), (0, 0)])
# A polygon with many points, whose WKT is abbreviated in tables
LONG = shapely.segmentize(box(-79.8, 43.55, -79.6, 43.75), 0.02)
GEOMETRIES = [Point(1, 2), BOWTIE, None, Polygon(), LONG]
WKB = [None if g is None else shapely.to_wkb(g) for g in GEOMETRIES]
WKT = [None if g is None else g.wkt for g in GEOMETRIES]
IDS = [1, 2, 3, 4, 5]


def _cells(html: str) -> list[str]:
    return [re.sub(r"<[^>]+>", "", cell) for cell in re.findall(r"<td[^>]*>(.*?)</td>", html, re.S)]


def _csv_downloads(html: str) -> list[str]:
    return [
        base64.b64decode(encoded).decode("utf-8")
        for encoded in re.findall(r'data:text/csv;base64,([^"]+)"', html)
    ]


def _valid_and_empty(geometries):
    # A check as a step would make it: valid, and empty
    return {
        "pb_valid_": shapely.is_valid(geometries.values) & ~geometries.undecodable,
        "pb_empty_": shapely.is_empty(geometries.values),
    }


ADDED = {"pb_valid_": "boolean", "pb_empty_": "boolean"}
# Point, bowtie, null, empty, long polygon
EXPECTED_VALID = [True, False, None, True, True]
EXPECTED_EMPTY = [False, False, None, True, False]


def _results(nw_tbl, names=("pb_valid_", "pb_empty_")):
    native = nw_tbl.to_native()
    if type(native).__module__.startswith("ibis"):
        # Ibis: in the order of the ids (without the geometry, which PyArrow gets only with
        # `geoarrow-types`)
        frame = nw.from_native(native.select("id", *names).order_by("id").to_pyarrow())
    else:
        frame = nw_tbl.lazy().collect() if isinstance(nw_tbl, nw.LazyFrame) else nw_tbl
        frame = frame.sort("id")
    # (pandas gives `pd.NA` for a missing boolean)
    return [[None if v is pd.NA else v for v in frame[name].to_list()] for name in names]


@pytest.fixture
def zones_file(tmp_path):
    gpd = pytest.importorskip("geopandas")
    path = tmp_path / "zones.parquet"
    gpd.GeoDataFrame({"id": IDS}, geometry=GEOMETRIES, crs="EPSG:4326").to_parquet(path)
    return path


def _memory_tables():
    gpd = pytest.importorskip("geopandas")
    return {
        "geopandas": gpd.GeoDataFrame({"id": IDS}, geometry=GEOMETRIES, crs="EPSG:4326"),
        "pandas-shapely": pd.DataFrame(
            {"id": IDS, "geometry": pd.Series(GEOMETRIES, dtype=object)}
        ),
        "pandas-wkb": pd.DataFrame({"id": IDS, "geometry": WKB}),
        "polars": pl.DataFrame({"id": IDS, "geometry": WKB}),
        "polars-lazy": pl.LazyFrame({"id": IDS, "geometry": WKB}),
        "pyarrow": pa.table({"id": IDS, "geometry": pa.array(WKB, pa.binary())}),
    }


# ---------------------------------------------------------------------------
# Detecting geometry columns
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, kind",
    [
        ("geopandas", _geo.GEOSERIES),
        ("pandas-shapely", _geo.GEOSERIES),
        ("pandas-wkb", _geo.WKB),
        ("polars", _geo.WKB),
        ("polars-lazy", _geo.WKB),
        ("pyarrow", _geo.WKB),
    ],
)
def test_geometry_kind(name, kind):
    assert _geo.geometry_kind(_memory_tables()[name], "geometry", step="s") == kind


def test_geometry_kind_of_text_needs_format():
    tbl = pl.DataFrame({"zone": WKT})
    with pytest.raises(StepEvaluationError, match=r"isn't a geometry column \(it's String\).*wkt"):
        _geo.geometry_kind(tbl, "zone", step="col_vals_geo_valid")
    assert _geo.geometry_kind(tbl, "zone", step="s", format="wkt") == _geo.WKT
    assert _geo.geometry_kind(pd.DataFrame({"zone": WKT}), "zone", step="s", format="wkt") == "wkt"


def test_geometry_kind_errors():
    tbl = pl.DataFrame({"id": IDS, "geometry": WKB})
    with pytest.raises(StepEvaluationError, match=r"'id' of the s\(\) step isn't a geometry"):
        _geo.geometry_kind(tbl, "id", step="s")
    with pytest.raises(StepEvaluationError, match="isn't text"):
        _geo.geometry_kind(tbl, "geometry", step="s", format="wkt")
    with pytest.raises(StepEvaluationError, match="isn't binary"):
        _geo.geometry_kind(_memory_tables()["geopandas"], "geometry", step="s", format="wkb")
    # A string column is WKT or nothing
    with pytest.raises(StepEvaluationError, match='use `format="wkt"`'):
        _geo.geometry_kind(pl.DataFrame({"zone": WKT}), "zone", step="s", format="wkb")


def test_geometry_kind_of_arrow_extension_field(zones_file):
    # Read without the extension type registered: the field has `ARROW:extension:name`
    assert _geo.geometry_kind(pq.read_table(zones_file), "geometry", step="s") == _geo.WKB
    field = pa.field("g", pa.string(), metadata={b"ARROW:extension:name": b"geoarrow.wkt"})
    tbl = pa.table({"g": pa.array(WKT)}, schema=pa.schema([field]))
    assert _geo.geometry_kind(tbl, "g", step="s") == _geo.WKT
    field = pa.field("g", pa.binary(), metadata={b"ARROW:extension:name": b"geoarrow.point"})
    tbl = pa.table({"g": pa.array(WKB, pa.binary())}, schema=pa.schema([field]))
    assert _geo.geometry_kind(tbl, "g", step="s") == _geo.GEOARROW


# ---------------------------------------------------------------------------
# Computing values from geometries in memory
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["geopandas", "pandas-shapely", "pandas-wkb", "polars", "polars-lazy", "pyarrow"]
)
def test_with_geo_values_in_memory(name):
    tbl = _memory_tables()[name]
    out = _geo.with_geo_values(tbl, "geometry", step="s", added=ADDED, compute=_valid_and_empty)
    assert _results(out) == [EXPECTED_VALID, EXPECTED_EMPTY]
    # The table keeps its type (a LazyFrame stays lazy)
    assert type(out.to_native()).__name__ == type(tbl).__name__


def test_with_geo_values_wkt():
    tbl = pl.DataFrame({"id": IDS, "zone": WKT})
    out = _geo.with_geo_values(
        tbl, "zone", step="s", added=ADDED, compute=_valid_and_empty, format="wkt"
    )
    assert _results(out) == [EXPECTED_VALID, EXPECTED_EMPTY]


def test_with_geo_values_undecodable():
    tbl = pl.DataFrame({"id": [1, 2, 3], "geometry": [WKB[0], b"\x01\x02\xff", None]})
    seen = {}

    def compute(geometries):
        seen["undecodable"] = geometries.undecodable.tolist()
        seen["missing"] = geometries.missing.tolist()
        return _valid_and_empty(geometries)

    out = _geo.with_geo_values(tbl, "geometry", step="s", added=ADDED, compute=compute)
    assert seen == {"undecodable": [False, True, False], "missing": [False, False, True]}
    # The undecodable value is invalid; the null is null whatever `compute` gives
    assert _results(out, ["pb_valid_"]) == [[True, False, None]]

    tbl = pl.DataFrame({"id": [1, 2], "zone": ["POINT (1 2)", "POINT (1"]})
    out = _geo.with_geo_values(
        tbl, "zone", step="s", added=ADDED, compute=_valid_and_empty, format="wkt"
    )
    assert _results(out, ["pb_valid_"]) == [[True, False]]


def test_with_geo_values_checks_columns():
    tbl = pl.DataFrame({"id": IDS, "geometry": WKB})
    with pytest.raises(StepEvaluationError, match="'zone' of the s\\(\\) step isn't in the table"):
        _geo.with_geo_values(tbl, "zone", step="s", added=ADDED, compute=_valid_and_empty)
    with pytest.raises(StepEvaluationError, match="has a column 'pb_valid_'"):
        _geo.with_geo_values(
            tbl.with_columns(pb_valid_=1),
            "geometry",
            step="s",
            added=ADDED,
            compute=_valid_and_empty,
        )


def test_with_geo_values_without_shapely(monkeypatch):
    monkeypatch.setattr(_geo, "_shapely_or_none", lambda: None)
    tbl = pl.DataFrame({"id": IDS, "geometry": WKB})
    with pytest.raises(StepEvaluationError, match=r'pip install "pointblank\[geo\]"'):
        _geo.with_geo_values(
            tbl, "geometry", step="col_vals_geo_valid", added=ADDED, compute=_valid_and_empty
        )


def test_geoarrow_native_without_geopolars(monkeypatch):
    field = pa.field("g", pa.binary(), metadata={b"ARROW:extension:name": b"geoarrow.point"})
    tbl = pa.table({"g": pa.array(WKB, pa.binary())}, schema=pa.schema([field]))
    with pytest.raises(StepEvaluationError, match="native GeoArrow type"):
        _geo.with_geo_values(tbl, "g", step="s", added=ADDED, compute=_valid_and_empty)


# ---------------------------------------------------------------------------
# Computing values in a database
# ---------------------------------------------------------------------------


@pytest.fixture
def duckdb_con():
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    try:
        con.raw_sql("INSTALL spatial; LOAD spatial;")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"DuckDB's spatial extension isn't available ({e})")
    rows = ", ".join(
        f"({i}, {'NULL' if wkt is None else f'ST_GeomFromText({wkt!r})'})"
        for i, wkt in zip(IDS, WKT)
    )
    con.raw_sql(f"CREATE TABLE zones AS SELECT * FROM (VALUES {rows}) AS t(id, geom)")
    return con


def test_with_geo_values_in_duckdb(duckdb_con):
    def compute_sql(geom, backend):
        is_empty = _geo.sql_function(backend, "is_empty", "boolean")
        return {"pb_valid_": geom.is_valid(), "pb_empty_": is_empty(geom)}

    def compute(geometries):  # pragma: no cover
        raise AssertionError("the geometries are checked in the database")

    tbl = duckdb_con.table("zones")
    assert _geo.geometry_kind(tbl, "geom", step="s") == _geo.SQL
    out = _geo.with_geo_values(
        tbl, "geom", step="s", added=ADDED, compute=compute, compute_sql=compute_sql
    )
    # DuckDB's `ST_IsValid` is true for an empty polygon, as shapely's is
    assert _results(out) == [EXPECTED_VALID, EXPECTED_EMPTY]


def test_with_geo_values_through_the_lookup(duckdb_con):
    # A WKB column of a database table: its distinct values are checked in Python
    ibis = pytest.importorskip("ibis")
    tbl = ibis.memtable(pa.table({"id": IDS + [6], "wkb": pa.array(WKB + [WKB[0]], pa.binary())}))
    tbl = duckdb_con.create_table("zones_wkb", tbl)
    out = _geo.with_geo_values(tbl, "wkb", step="s", added=ADDED, compute=_valid_and_empty)
    assert _results(out) == [EXPECTED_VALID + [True], EXPECTED_EMPTY + [False]]


def test_with_geo_values_through_the_lookup_in_sqlite(tmp_path):
    ibis = pytest.importorskip("ibis")
    con = ibis.sqlite.connect(str(tmp_path / "zones.db"))
    tbl = con.create_table("zones", pd.DataFrame({"id": IDS, "wkb": WKB}))
    assert _geo.geometry_kind(tbl, "wkb", step="s") == _geo.WKB
    out = _geo.with_geo_values(tbl, "wkb", step="s", added=ADDED, compute=_valid_and_empty)
    assert _results(out) == [EXPECTED_VALID, EXPECTED_EMPTY]


def test_with_geo_values_through_the_lookup_in_pyspark():
    if os.environ.get("SKIP_PYSPARK_TESTS", "").lower() in ("true", "1", "yes"):
        pytest.skip("PySpark tests disabled via SKIP_PYSPARK_TESTS environment variable")
    pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession

    try:
        spark = (
            SparkSession.builder.appName("PointblankGeoTests")
            .master("local[1]")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "2")
            .getOrCreate()
        )
    except Exception:  # pragma: no cover
        pytest.skip("PySpark can't start")

    rows = [(i, None if wkb is None else bytearray(wkb)) for i, wkb in zip(IDS, WKB)]
    tbl = spark.createDataFrame(rows, "id int, wkb binary")
    assert _geo.geometry_kind(tbl, "wkb", step="s") == _geo.WKB
    out = _geo.with_geo_values(tbl, "wkb", step="s", added=ADDED, compute=_valid_and_empty)
    collected = sorted(out.to_native().collect(), key=lambda row: row["id"])
    assert [row["pb_valid_"] for row in collected] == EXPECTED_VALID
    assert [row["pb_empty_"] for row in collected] == EXPECTED_EMPTY


# ---------------------------------------------------------------------------
# The CRS
# ---------------------------------------------------------------------------


def test_crs_label():
    pyproj = pytest.importorskip("pyproj")
    assert _geo.crs_label(None) is None
    assert _geo.crs_label("EPSG:4326") == "EPSG:4326"
    assert _geo.crs_label(pyproj.CRS("EPSG:3857")) == "EPSG:3857"
    projjson = pyproj.CRS("EPSG:4326").to_json_dict()
    assert _geo.crs_label(projjson) == "EPSG:4326"
    assert _geo.crs_label(json.dumps(projjson)) == "EPSG:4326"
    assert _geo.crs_label({"name": "A local CRS"}) == "A local CRS"
    assert _geo.crs_label(pyproj.CRS("EPSG:4326").to_wkt()) == "EPSG:4326"
    assert _geo.crs_label('ENGCRS["A local CRS", ' + "x" * 40 + "]") == "A local CRS"
    assert _geo.crs_label("{not json") is None


def test_column_crs(zones_file):
    gpd = pytest.importorskip("geopandas")
    assert _geo.crs_label(_geo.column_crs(gpd.read_parquet(zones_file), "geometry")) == "EPSG:4326"
    # PyArrow, with and without the `geo` metadata of the file
    table = pq.read_table(zones_file)
    assert _geo.crs_label(_geo.column_crs(table, "geometry")) == "EPSG:4326"
    assert _geo.column_crs(table.replace_schema_metadata(None), "geometry") is not None
    assert _geo.column_crs(pl.DataFrame({"geometry": WKB}), "geometry") is None
    assert _geo.column_crs(pd.DataFrame({"geometry": WKB}), "geometry") is None


def test_geoparquet_crs_rules():
    # A missing `crs` is OGC:CRS84, and a null one is unknown
    geo = {"columns": {"a": {"encoding": "WKB"}, "b": {"encoding": "WKB", "crs": None}}}
    assert _geo._geoparquet_columns({"geo": json.dumps(geo)}) == {"a": "OGC:CRS84", "b": None}
    assert _geo._geoparquet_columns({"geo": "not json"}) == {}
    assert _geo._geoparquet_columns(None) == {}


def test_column_crs_in_ibis(duckdb_con):
    assert _geo.column_crs(duckdb_con.table("zones"), "geom") is None


# ---------------------------------------------------------------------------
# GeoParquet paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lazy", [False, True])
def test_geoparquet_path(zones_file, lazy, capfd):
    from pointblank.validate import _process_parquet_input

    tbl = _process_parquet_input(str(zones_file), lazy=lazy)
    assert isinstance(tbl, pl.LazyFrame if lazy else pl.DataFrame)
    # No panic (Polars 1 reads it through PyArrow, without printing one to stderr)
    assert "panic" not in capfd.readouterr().err.lower()
    assert _geo.crs_label(_geo.column_crs(tbl, "geometry")) == "EPSG:4326"
    assert pb.Schema(tbl=tbl).columns[1] == ("geometry", "geometry[EPSG:4326]")


def test_geoparquet_paths_and_directory(zones_file, tmp_path):
    import shutil

    from pointblank.validate import _process_parquet_input

    other = tmp_path / "zones_2.parquet"
    shutil.copy(zones_file, other)
    tbl = _process_parquet_input([str(zones_file), str(other)])
    assert tbl.shape == (10, 2)
    assert _geo.crs_label(_geo.column_crs(tbl, "geometry")) == "EPSG:4326"

    directory = tmp_path / "dataset"
    directory.mkdir()
    shutil.copy(zones_file, directory / "part-0.parquet")
    tbl = _process_parquet_input(str(directory))
    assert tbl.shape == (5, 2)
    assert _geo.crs_label(_geo.column_crs(tbl, "geometry")) == "EPSG:4326"


def test_geoparquet_validation(zones_file):
    validation = (
        pb.Validate(data=str(zones_file))
        .col_vals_gt(columns="id", value=1)
        .col_schema_match(pb.Schema(columns=[("id", "Int64"), ("geometry", "geometry")]))
        .interrogate()
    )
    assert [step.all_passed for step in validation.validation_info] == [False, True]
    assert "POINT (1 2)" in _cells(validation.get_step_report(i=1).as_raw_html())


def test_parquet_without_geo_metadata(tmp_path):
    from pointblank.validate import _process_parquet_input

    path = tmp_path / "plain.parquet"
    pl.DataFrame({"id": IDS, "b": WKB}).write_parquet(path)
    tbl = _process_parquet_input(str(path))
    assert not _geo.parquet_needs_arrow([path])
    assert _geo.column_crs(tbl, "b") is None
    assert pb.Schema(tbl=tbl).columns[1] == ("b", "Binary")


def test_remembered_crs_is_dropped_with_the_table(zones_file):
    import gc

    from pointblank.validate import _process_parquet_input

    tbl = _process_parquet_input(str(zones_file))
    key = id(tbl)
    assert key in _geo._PARQUET_CRS
    del tbl
    gc.collect()
    assert key not in _geo._PARQUET_CRS


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


def test_schema_geometry_dtypes(duckdb_con):
    gpd = pytest.importorskip("geopandas")
    gdf = gpd.GeoDataFrame({"id": IDS}, geometry=GEOMETRIES, crs="EPSG:4326")
    assert dict(pb.Schema(tbl=gdf).columns)["geometry"] == "geometry[EPSG:4326]"
    assert (
        dict(pb.Schema(tbl=gdf.set_crs(None, allow_override=True)).columns)["geometry"]
        == "geometry"
    )
    assert dict(pb.Schema(tbl=duckdb_con.table("zones")).columns)["geom"] == "geometry"
    # A plain binary column isn't a geometry column
    assert dict(pb.Schema(tbl=pl.DataFrame({"b": WKB})).columns)["b"] == "Binary"


def test_schema_geometry_dtype_of_arrow(zones_file):
    table = pq.read_table(zones_file)
    assert dict(pb.Schema(tbl=table).columns)["geometry"] == "geometry[EPSG:4326]"


@pytest.mark.parametrize(
    "expected, target, matched",
    [
        ("geometry", "geometry", True),
        ("geometry", "geometry[EPSG:4326]", True),
        ("geometry", "geography", True),
        ("geospatial:geometry", "geometry", True),
        ("geography", "geography[EPSG:4326]", True),
        ("geography", "geometry", False),
        ("geometry[EPSG:4326]", "geometry[EPSG:4326]", None),
        ("geometry", "Binary", None),
        ("String", "geometry", None),
    ],
)
def test_geometry_dtype_matches(expected, target, matched):
    assert _geo.geometry_dtype_matches(expected, target) is matched


def test_col_schema_match_with_geometry(duckdb_con):
    gpd = pytest.importorskip("geopandas")
    gdf = gpd.GeoDataFrame({"id": IDS}, geometry=GEOMETRIES, crs="EPSG:4326")

    def passes(tbl, dtype, **kwargs):
        schema = pb.Schema(columns=[("id",), ("geometry", dtype)])
        validation = pb.Validate(data=tbl).col_schema_match(schema, **kwargs).interrogate()
        return validation.validation_info[0].all_passed

    # The same schema works on geopandas and DuckDB (Ibis's own name works, too)
    assert passes(gdf, "geometry")
    assert passes(gdf, "geometry[EPSG:4326]")
    assert not passes(gdf, "geometry[EPSG:3857]")
    assert passes(gdf, "geometry", full_match_dtypes=False)
    duckdb_tbl = duckdb_con.table("zones").rename(geometry="geom")
    assert passes(duckdb_tbl, "geometry")
    assert passes(duckdb_tbl, "geospatial:geometry")
    assert not passes(duckdb_tbl, "geography")


# ---------------------------------------------------------------------------
# Showing geometries
# ---------------------------------------------------------------------------


def test_count_points():
    assert _geo.count_points("POINT (1 2)") == 1
    assert _geo.count_points("POLYGON ((0 0, 1 1, 1 0, 0 1, 0 0))") == 5
    assert _geo.count_points("POINT Z (1 2 3)") == 1
    assert _geo.count_points("POLYGON EMPTY") == 0
    assert _geo.count_points(LONG.wkt) == shapely.get_num_coordinates(LONG)


def test_abbreviate_wkt():
    assert _geo.abbreviate_wkt("POINT (1 2)") == "POINT (1 2)"
    assert (
        _geo.abbreviate_wkt("POLYGON ((0 0, 1 1, 1 0, 0 1, 0 0))", limit=20)
        == "POLYGON ((0 0, 1 1, …)) [5 points]"
    )
    assert (
        _geo.abbreviate_wkt("MULTIPOLYGON (((0 0, 1 1, 0 0)), ((5 5, 6 6, 5 5)))", limit=40)
        == "MULTIPOLYGON (((0 0, 1 1, 0 0)), ((5 5, …))) [6 points]"
    )
    # The count can be given (e.g., from the database)
    assert _geo.abbreviate_wkt("LINESTRING (0 0, 1 1, 2 2", n_points=9, limit=20).endswith(
        "[9 points]"
    )
    # Cut within the first point
    assert (
        _geo.abbreviate_wkt("POINT (1.23456789 2.3456789)", limit=12) == "POINT (1.234…) [1 point]"
    )
    assert _geo.abbreviate_wkt(LONG.wkt, limit=None) == LONG.wkt
    text = _geo.abbreviate_wkt(LONG.wkt)
    assert len(text) < 80 and text.endswith(f"[{shapely.get_num_coordinates(LONG)} points]")


@pytest.mark.parametrize("name", ["geopandas", "pandas-shapely", "pandas-wkb", "polars", "pyarrow"])
def test_geometry_columns_as_text(name):
    tbl = _memory_tables()[name]
    out = _geo.geometry_columns_as_text(nw.from_native(tbl, eager_only=True))
    # (pandas 3 gives NaN for a missing string)
    text = [None if t != t else t for t in out["geometry"].to_list()]
    assert text[:4] == ["POINT (1 2)", "POLYGON ((0 0, 1 1, 1 0, 0 1, 0 0))", None, "POLYGON EMPTY"]
    assert text[4].startswith("POLYGON ((-79.6 43.55, ") and text[4].endswith("points]")
    assert out["id"].to_list() == IDS

    full = _geo.geometry_columns_as_text(nw.from_native(tbl, eager_only=True), limit=None)
    assert shapely.from_wkt(full["geometry"].to_list()[4]).equals(LONG)


def test_binary_columns_that_arent_wkb_stay_as_they_are():
    frame = nw.from_native(pl.DataFrame({"b": [b"\x01\x02\xff", None], "c": [None, None]}))
    assert _geo.geometry_columns_as_text(frame) is frame
    frame = nw.from_native(pl.DataFrame({"b": [None, None]}, schema={"b": pl.Binary}))
    assert _geo.geometry_columns_as_text(frame) is frame


def test_geometry_as_text_without_shapely(monkeypatch):
    monkeypatch.setattr(_geo, "_shapely_or_none", lambda: None)
    frame = nw.from_native(pl.DataFrame({"geometry": WKB}))
    assert _geo.geometry_columns_as_text(frame) is frame
    # A `geoarrow.wkt` column needs no decoding
    field = pa.field("g", pa.string(), metadata={b"ARROW:extension:name": b"geoarrow.wkt"})
    tbl = pa.table({"g": pa.array(WKT)}, schema=pa.schema([field]))
    text = _geo.geometry_columns_as_text(nw.from_native(tbl))["g"].to_list()
    assert text[0] == "POINT (1 2)" and text[4].endswith("points]")


@pytest.mark.parametrize("name", ["geopandas", "pandas-wkb", "polars", "polars-lazy", "pyarrow"])
def test_preview_and_reports_show_wkt(name):
    tbl = _memory_tables()[name]
    preview_cells = _cells(pb.preview(tbl).as_raw_html())
    assert "POINT (1 2)" in preview_cells
    assert any(cell.startswith("POLYGON ((-79.6 43.55, ") for cell in preview_cells)

    validation = pb.Validate(data=tbl).col_vals_gt(columns="id", value=3).interrogate()
    step_cells = _cells(validation.get_step_report(i=1).as_raw_html())
    assert "POINT (1 2)" in step_cells
    # The EXT CSV has the whole WKT
    (csv,) = _csv_downloads(validation.get_tabular_report().as_raw_html())
    assert "POINT (1 2)" in csv and "POLYGON EMPTY" not in csv


def test_ibis_preview_long_geometry(duckdb_con):
    cells = _cells(pb.preview(duckdb_con.table("zones")).as_raw_html())
    long = [cell for cell in cells if cell.startswith("POLYGON ((-79.6 43.55")]
    assert len(long) == 1
    assert long[0].endswith(f"[{shapely.get_num_coordinates(LONG)} points]")
    assert not any(cell.startswith("pb_n_points") for cell in cells)


# ---------------------------------------------------------------------------
# Polars 2 extension types
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not POLARS_2, reason="Polars before 2.0 can't read extension types")
@pytest.mark.parametrize("lazy", [False, True])
def test_polars_extension_type(zones_file, lazy):
    tbl = pl.scan_parquet(zones_file) if lazy else pl.read_parquet(zones_file)
    assert _geo.geometry_kind(tbl, "geometry", step="s") == _geo.WKB
    assert _geo.crs_label(_geo.column_crs(tbl, "geometry")) == "EPSG:4326"
    assert dict(pb.Schema(tbl=tbl).columns)["geometry"] == "geometry[EPSG:4326]"
    out = _geo.with_geo_values(tbl, "geometry", step="s", added=ADDED, compute=_valid_and_empty)
    assert _results(out) == [EXPECTED_VALID, EXPECTED_EMPTY]
    assert "POINT (1 2)" in _cells(pb.preview(tbl).as_raw_html())


@pytest.mark.skipif(not POLARS_2, reason="GeoPolars needs Polars 2")
def test_geopolars_native_type(zones_file):
    gp = pytest.importorskip("geopolars")
    # The polygons (and the null)
    tbl = pl.read_parquet(zones_file).filter(pl.col("id") != 1)
    native = tbl.select("id", gp.from_wkb(pl.col("geometry"), dtype=gp.PolygonXY()))
    assert _geo.geometry_kind(native, "geometry", step="s") == _geo.GEOARROW
    assert _geo.crs_label(_geo.column_crs(native, "geometry")) == "EPSG:4326"
    assert dict(pb.Schema(tbl=native).columns)["geometry"] == "geometry[EPSG:4326]"
    out = _geo.with_geo_values(native, "geometry", step="s", added=ADDED, compute=_valid_and_empty)
    assert _results(out) == [[False, None, True, True], [False, None, True, False]]
    text = _geo.geometry_columns_as_text(nw.from_native(native))["geometry"].to_list()
    assert text[:3] == ["POLYGON ((0 0, 1 1, 1 0, 0 1, 0 0))", None, "POLYGON EMPTY"]
