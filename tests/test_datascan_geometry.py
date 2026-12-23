from __future__ import annotations

import json
import os

import pytest

import pointblank as pb
from pointblank import _geo
from pointblank.datascan import DataScan
from pointblank.scan_profile import _GeometryProfile, _TypeMap

pl = pytest.importorskip("polars")
pd = pytest.importorskip("pandas")
shapely = pytest.importorskip("shapely")

# Two points, a missing value, a bowtie (an invalid polygon with 5 points) and an empty polygon
WKT = [
    "POINT (-79.383186 43.653225)",
    "POINT (-73.567256 45.501689)",
    None,
    "POLYGON ((0 0, 1 1, 1 0, 0 1, 0 0))",
    "POLYGON EMPTY",
]

# The statistics of the geometries of `WKT` (other than `n_missing`, `n_unique` and the CRS)
STATS = {
    "freqs": {"Point": 2, "Polygon": 2},
    "n_empty": 1,
    "n_invalid": 1,
    "x_min": -79.383186,
    "y_min": 0.0,
    "x_max": 1.0,
    "y_max": 45.501689,
    "min": 0,
    "max": 5,
    "median": 1.0,
}


def _wkb(wkts):
    return [None if wkt is None else shapely.to_wkb(shapely.from_wkt(wkt)) for wkt in wkts]


def _geopandas(wkts=WKT, crs="EPSG:4326"):
    gpd = pytest.importorskip("geopandas")
    geometries = [None if wkt is None else shapely.from_wkt(wkt) for wkt in wkts]
    return gpd.GeoDataFrame({"id": range(len(wkts))}, geometry=geometries, crs=crs)


def _geoarrow_wkb(wkts=WKT, crs="EPSG:4326"):
    # A PyArrow table with a `geoarrow.wkb` column (without the extension type registered, the
    # column is binary with the extension's name and metadata on its field)
    pa = pytest.importorskip("pyarrow")
    metadata = {"ARROW:extension:name": "geoarrow.wkb"}
    if crs is not None:
        metadata["ARROW:extension:metadata"] = json.dumps({"crs": crs})
    field = pa.field("geom", pa.binary(), metadata=metadata)
    return pa.table([pa.array(_wkb(wkts), pa.binary())], schema=pa.schema([field]))


def _profile(scan, column):
    return next(prof for prof in scan.profile.column_profiles if prof.colname == column)


def _stats(scan, column):
    return {stat.name: stat.val for stat in _profile(scan, column).statistics}


def _assert_geometry_stats(stats, n_missing=1, n_unique=5, crs="EPSG:4326"):
    assert stats["n_missing"] == n_missing and stats["n_unique"] == n_unique
    for name, expected in STATS.items():
        assert stats[name] == pytest.approx(expected), name
    # (the points: 1, 1, 5 and 0)
    assert stats["mean"] == pytest.approx(7 / 4)
    assert stats["crs"] == crs


def test_type_map_has_a_geometry_type():
    assert _TypeMap.from_dtype("geometry") is _TypeMap.GEOMETRY
    assert _TypeMap.from_dtype("PointXY") is _TypeMap.GEOMETRY
    assert _TypeMap.from_dtype("MultiPolygonXYZ") is _TypeMap.GEOMETRY
    assert _TypeMap.fetch_prof_map()[_TypeMap.GEOMETRY] is _GeometryProfile
    assert "<title>geometry</title>" in _TypeMap.fetch_icon(_TypeMap.GEOMETRY)
    # (a string that only starts like a geometry type isn't one)
    assert _TypeMap.from_dtype("Points") is not _TypeMap.GEOMETRY


def test_geometry_column_of_a_geopandas_table():
    scan = DataScan(_geopandas())
    assert scan.profile.skipped_columns == {}
    profile = _profile(scan, "geometry")
    assert isinstance(profile, _GeometryProfile) and profile.coltype == "geometry"
    _assert_geometry_stats(_stats(scan, "geometry"))
    assert profile.sample_data == [
        "POINT (-79.383186 43.653225)",
        "POINT (-73.567256 45.501689)",
        "POLYGON ((0 0, 1 1, 1 0, 0 1, 0 0))",
        "POLYGON EMPTY",
    ]

    # (the statistics are in `summary_data`, the counts of the types as a dictionary)
    summary = scan.summary_data
    row = summary[summary["colname"] == "geometry"].iloc[0]
    assert row["n_invalid"] == 1 and row["crs"] == "EPSG:4326"


@pytest.mark.parametrize("lazy", [False, True])
def test_binary_column_of_wkb_in_polars(lazy):
    tbl = pl.DataFrame({"geom": _wkb(WKT), "n": range(5)})
    scan = DataScan(tbl.lazy() if lazy else tbl)
    assert scan.profile.skipped_columns == {}
    assert [prof.colname for prof in scan.profile.column_profiles] == ["geom", "n"]
    assert _profile(scan, "geom").coltype == "geometry"
    _assert_geometry_stats(_stats(scan, "geom"), crs=None)


@pytest.mark.parametrize(
    "values",
    [
        [b"\x00", None],  # (not WKB)
        [shapely.to_wkb(shapely.Point(0, 0)), b"nope"],  # (WKB but for one value)
        [None, None],  # (no values to tell)
        [],
    ],
)
def test_binary_column_that_isnt_all_wkb_isnt_a_geometry_column(values):
    tbl = pl.DataFrame({"raw": pl.Series(values, dtype=pl.Binary), "n": range(len(values))})
    scan = DataScan(tbl)
    assert scan.profile.skipped_columns == {"raw": "Binary"}
    assert "UNSUPPORTED TYPE" in scan.get_tabular_report().as_raw_html()


def test_string_column_of_wkt_stays_a_string_column():
    scan = DataScan(pl.DataFrame({"geom": WKT}))
    assert _TypeMap.from_dtype(_profile(scan, "geom").coltype) is _TypeMap.STRING


@pytest.mark.parametrize("crs", ["EPSG:4326", None])
def test_geoarrow_wkb_column_in_pyarrow(crs):
    scan = DataScan(_geoarrow_wkb(crs=crs))
    assert scan.profile.skipped_columns == {}
    assert _profile(scan, "geom").coltype == "geometry"
    _assert_geometry_stats(_stats(scan, "geom"), crs=crs)


def test_pandas_column_of_shapely_geometries():
    geometries = [None if wkt is None else shapely.from_wkt(wkt) for wkt in WKT]
    scan = DataScan(pd.DataFrame({"geom": geometries}))
    assert scan.profile.skipped_columns == {}
    _assert_geometry_stats(_stats(scan, "geom"), crs=None)


def test_geometry_column_with_no_geometries():
    scan = DataScan(_geopandas([None, None], crs=None))
    stats = _stats(scan, "geometry")
    assert stats["n_missing"] == 2 and stats["freqs"] == {}
    assert stats["x_min"] is None and "mean" not in stats
    html = scan.get_tabular_report().as_raw_html()
    assert "number of points" not in html
    DataScan.from_json(scan.to_json()).get_tabular_report()


def test_report_row_of_a_geometry_column():
    tbl = _geopandas()
    tbl["flag"] = [True, False, True, False, True]
    html = DataScan(tbl).get_tabular_report().as_raw_html()
    assert "<title>geometry</title>" in html
    assert "UNSUPPORTED TYPE" not in html
    for badge in ("POINT 2", "POLYGON 2", "EMPTY 1", "INVALID 1", "EPSG:4326"):
        assert f">{badge}</span>" in html
    assert ">X -79.3832 … 1</span>" in html and ">Y 0 … 45.5017</span>" in html
    # (the bounds in full on hover)
    assert "x_min=-79.383186" in html
    assert "For geometry columns, the statistics describe the number of points" in html
    # (the counts of the geometry types aren't shown as `True` and `False` percentages, as those
    # of the Boolean column are)
    assert html.count(">T</span>") == 1


def test_report_without_empty_or_invalid_geometries():
    html = DataScan(pl.DataFrame({"geom": _wkb(WKT[:3])})).get_tabular_report().as_raw_html()
    assert ">POINT 2</span>" in html
    assert "EMPTY" not in html and "INVALID" not in html
    # (no CRS, so no CRS badge)
    assert "EPSG" not in html


def test_json_round_trip_of_a_geometry_column():
    scan = DataScan(_geopandas())
    data = json.loads(scan.to_json())
    assert data["metadata"]["skipped_columns"] == {}
    entry = next(col for col in data["columns"] if col["colname"] == "geometry")
    assert entry["coltype"] == "geometry"
    assert entry["statistics"]["freqs"] == {"Point": 2, "Polygon": 2}
    assert entry["statistics"]["crs"] == "EPSG:4326"

    restored = DataScan.from_json(scan.to_json())
    profile = _profile(restored, "geometry")
    assert isinstance(profile, _GeometryProfile)
    _assert_geometry_stats(_stats(restored, "geometry"))
    assert profile.sample_data == _profile(scan, "geometry").sample_data
    html = restored.get_tabular_report().as_raw_html()
    assert ">INVALID 1</span>" in html and "number of points" in html


def test_compare_scans_of_geometry_columns():
    baseline = DataScan(pl.DataFrame({"geom": _wkb(WKT)}))
    current = DataScan(pl.DataFrame({"geom": _wkb(["POINT (0 0)"] * 5)}))
    for base in (baseline, DataScan.from_json(baseline.to_json())):
        diff = current.compare(base)
        column = diff.column_diffs[0]
        assert column.status == "changed"
        assert column.stat_diffs["freqs"] == ({"Point": 2, "Polygon": 2}, {"Point": 5})
        assert column.stat_diffs["n_invalid"] == (1, 0)
        # (the drift is of the counts of the geometry types)
        assert column.drift_scores["psi"] > 0
        diff.get_tabular_report()


def test_geometry_columns_without_shapely(monkeypatch):
    monkeypatch.setattr(_geo, "_shapely_or_none", lambda: None)

    # A GeoPandas column, or one of a GeoArrow type, is a geometry column with no statistics but
    # the counts and the CRS
    for tbl, column, n_unique in [(_geopandas(), "geometry", 5), (_geoarrow_wkb(), "geom", 5)]:
        scan = DataScan(tbl)
        assert scan.profile.skipped_columns == {}
        assert _stats(scan, column) == {"n_missing": 1, "n_unique": n_unique, "crs": "EPSG:4326"}
        html = scan.get_tabular_report().as_raw_html()
        assert ">GEOMETRY</span>" in html and "<title>geometry</title>" in html
        assert "number of points" not in html
        restored = DataScan.from_json(scan.to_json())
        assert isinstance(_profile(restored, column), _GeometryProfile)
        restored.get_tabular_report()

    # (the samples are WKT, or WKB as hex)
    assert _profile(DataScan(_geopandas()), "geometry").sample_data[0] == WKT[0]
    assert _profile(DataScan(_geoarrow_wkb()), "geom").sample_data[0] == _wkb(WKT)[0].hex()

    # A plain binary column can't be told to be WKB
    scan = DataScan(pl.DataFrame({"geom": _wkb(WKT), "n": range(5)}))
    assert scan.profile.skipped_columns == {"geom": "Binary"}


def test_col_summary_tbl_of_a_geometry_column():
    html = pb.col_summary_tbl(pl.DataFrame({"geom": _wkb(WKT)})).as_raw_html()
    assert ">POLYGON 2</span>" in html and "UNSUPPORTED TYPE" not in html


def test_binary_column_of_wkb_in_pyspark():
    if os.environ.get("SKIP_PYSPARK_TESTS", "").lower() in ("true", "1", "yes"):
        pytest.skip("PySpark tests disabled via SKIP_PYSPARK_TESTS environment variable")
    pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession

    try:
        spark = (
            SparkSession.builder.appName("PointblankDataScanGeometryTests")
            .master("local[1]")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "2")
            .getOrCreate()
        )
    except Exception:  # pragma: no cover
        pytest.skip("PySpark can't start")
    rows = [(None if value is None else bytearray(value), b"\x00") for value in _wkb(WKT)]
    scan = DataScan(spark.createDataFrame(rows, "geom binary, raw binary"))
    assert scan.profile.skipped_columns == {"raw": "Binary"}
    _assert_geometry_stats(_stats(scan, "geom"), crs=None)
    scan.get_tabular_report()
