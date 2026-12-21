"""The loading of the bundled geo datasets: `load_dataset(tbl_type="geopandas")`, the WKT and
`GEOMETRY` columns of the other table types, the GeoParquet file of `get_data_path()`, and
`pb datasets`.

The tests add two small geo datasets to the registry, with their files in a temporary directory:
`test_zones` (polygons as WKT, in a projected CRS) and `test_points` (points made from `lon` and
`lat`).
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from unittest.mock import patch

import pytest

import pointblank as pb
import pointblank.validate as validate_module
from pointblank._constants import DATASETS

ZONES_CSV = """zone,opened,geometry
a,2024-01-05,"POLYGON ((630000.25 4833000.5, 630010.25 4833000.5, 630010.25 4833010.5, 630000.25 4833010.5, 630000.25 4833000.5))"
b,2024-02-01,"POLYGON ((630000 4833000, 630010 4833010, 630010 4833000, 630000 4833010, 630000 4833000))"
c,2024-03-01,
d,2024-04-01,POLYGON EMPTY
e,2024-05-01,"LINESTRING Z (630000 4833000 0, 630005 4833005 0)"
"""

POINTS_CSV = """station,lon,lat
toronto,-79.3832,43.6532
nowhere,-79.5,
oslo,10.7522,59.9139
"""

DATASET_INFO = {
    "test_zones": {
        "dims": "5 rows × 3 columns",
        "description": "Zones for testing",
        "date_columns": ["opened"],
        "geometry": "geometry",
        "crs": "EPSG:32617",
    },
    "test_points": {
        "dims": "3 rows × 3 columns",
        "description": "Points for testing",
        "date_columns": [],
        "geometry": ("lon", "lat"),
        "crs": "EPSG:4326",
    },
}

ZONE_A = "POLYGON ((630000.25 4833000.5, 630010.25 4833000.5, 630010.25 4833010.5, 630000.25 4833010.5, 630000.25 4833000.5))"


def _write_zips(directory, name: str, csv: str) -> None:
    with zipfile.ZipFile(directory / f"{name}.zip", "w") as zf:
        zf.writestr(f"{name}.csv", csv)

    # The DuckDB file has a `GEOMETRY` column for WKT (cast in the core of DuckDB 1.5 and later)
    import duckdb

    ddb = directory / f"{name}.ddb"
    con = duckdb.connect(str(ddb))
    try:
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM read_csv('{directory / name}.csv')")
        if name == "test_zones":
            con.execute(f"ALTER TABLE {name} ALTER geometry TYPE GEOMETRY")
    finally:
        con.close()
    with zipfile.ZipFile(directory / f"{name}-duckdb.zip", "w") as zf:
        zf.write(ddb, f"{name}.ddb")


@pytest.fixture
def geo_datasets(tmp_path, monkeypatch):
    """Add the test geo datasets to the registry, with their files in `tmp_path`."""
    for name, csv in [("test_zones", ZONES_CSV), ("test_points", POINTS_CSV)]:
        (tmp_path / f"{name}.csv").write_text(csv)
    duckdb = pytest.importorskip("duckdb")
    has_geometry = tuple(int(v) for v in duckdb.__version__.split(".")[:2]) >= (1, 5)
    for name, csv in [("test_zones", ZONES_CSV), ("test_points", POINTS_CSV)]:
        if has_geometry:
            _write_zips(tmp_path, name, csv)
        else:  # pragma: no cover
            with zipfile.ZipFile(tmp_path / f"{name}.zip", "w") as zf:
                zf.writestr(f"{name}.csv", csv)

    for name, info in DATASET_INFO.items():
        monkeypatch.setitem(DATASETS, name, info)

    bundled = validate_module._dataset_file

    def dataset_file(filename: str):
        if filename.startswith(tuple(DATASET_INFO)):
            return tmp_path / filename
        return bundled(filename)

    monkeypatch.setattr(validate_module, "_dataset_file", dataset_file)
    monkeypatch.setattr(validate_module, "_DATA_PATH_FILES", {})
    return tmp_path


# ---------------------------------------------------------------------------------------------
# tbl_type="geopandas"
# ---------------------------------------------------------------------------------------------


def test_load_geopandas_wkt(geo_datasets) -> None:
    gpd = pytest.importorskip("geopandas")
    import pandas as pd

    zones = pb.load_dataset("test_zones", tbl_type="geopandas")

    assert isinstance(zones, gpd.GeoDataFrame)
    assert zones.geometry.name == "geometry"
    assert list(zones.columns) == ["zone", "opened", "geometry"]
    assert zones.crs.to_epsg() == 32617
    assert pd.api.types.is_datetime64_any_dtype(zones["opened"])

    # The WKT is parsed exactly, with a missing value as a missing geometry
    assert zones.geometry.iloc[0].wkt == ZONE_A
    assert zones.geometry.iloc[2] is None
    assert zones.geometry.iloc[3].is_empty
    assert zones.geometry.iloc[4].has_z
    assert list(zones.geometry.is_valid) == [True, False, False, True, True]


def test_load_geopandas_points(geo_datasets) -> None:
    gpd = pytest.importorskip("geopandas")

    points = pb.load_dataset("test_points", tbl_type="geopandas")

    assert isinstance(points, gpd.GeoDataFrame)
    assert list(points.columns) == ["station", "lon", "lat", "geometry"]
    assert points.crs.to_epsg() == 4326

    # The points are made from `lon` and `lat`, and a point missing either is missing
    assert (points.geometry.iloc[0].x, points.geometry.iloc[0].y) == (-79.3832, 43.6532)
    assert points.geometry.iloc[1] is None
    assert points["lat"].isna().iloc[1]


def test_load_geopandas_checks_crs(geo_datasets) -> None:
    pytest.importorskip("geopandas")
    pytest.importorskip("pyproj")

    zones = pb.load_dataset("test_zones", tbl_type="geopandas")
    validation = (
        pb.Validate(data=zones)
        .col_geo_crs_match(columns="geometry", crs="EPSG:32617")
        .col_vals_geo_valid(columns="geometry")
        .interrogate()
    )

    assert validation.all_passed() is False
    assert validation.n_failed(i=1, scalar=True) == 0
    # The bowtie, the missing geometry and the empty one fail
    assert validation.n_failed(i=2, scalar=True) == 3


def test_load_geopandas_no_geometry() -> None:
    # No bundled dataset has geometries yet, so the message lists none
    with pytest.raises(ValueError, match="has no geometries") as error:
        pb.load_dataset("small_table", tbl_type="geopandas")
    assert "These datasets" not in str(error.value)


def test_load_geopandas_no_geometry_lists_geo_datasets(geo_datasets) -> None:
    with pytest.raises(ValueError, match="has no geometries") as error:
        pb.load_dataset("small_table", tbl_type="geopandas")
    assert "- `test_zones`\n- `test_points`" in str(error.value)


def test_load_geopandas_not_installed(geo_datasets) -> None:
    with patch(
        "pointblank.validate._is_lib_present", side_effect=lambda lib_name: lib_name != "geopandas"
    ):
        with pytest.raises(ImportError, match="GeoPandas library is not installed"):
            pb.load_dataset("test_zones", tbl_type="geopandas")


def test_load_dataset_invalid_tbl_type_lists_geopandas() -> None:
    with pytest.raises(ValueError, match="- `geopandas`"):
        pb.load_dataset("small_table", tbl_type="arrow")


def test_dataset_geometries_needs_shapely(geo_datasets) -> None:
    pytest.importorskip("geopandas")
    with patch("pointblank._geo._shapely_or_none", return_value=None):
        with pytest.raises(ImportError, match=r"pointblank\[geo\]"):
            pb.load_dataset("test_zones", tbl_type="geopandas")


# ---------------------------------------------------------------------------------------------
# Polars, pandas and DuckDB
# ---------------------------------------------------------------------------------------------


def test_load_polars_and_pandas_keep_wkt(geo_datasets) -> None:
    pytest.importorskip("polars")
    pytest.importorskip("pandas")

    zones_pl = pb.load_dataset("test_zones")
    assert zones_pl["geometry"].to_list()[0] == ZONE_A
    assert zones_pl["geometry"].null_count() == 1

    zones_pd = pb.load_dataset("test_zones", tbl_type="pandas")
    assert zones_pd["geometry"].iloc[0] == ZONE_A

    points_pl = pb.load_dataset("test_points")
    assert points_pl.columns == ["station", "lon", "lat"]


def test_load_duckdb_keeps_geometry_type(geo_datasets) -> None:
    pytest.importorskip("ibis")
    if not (geo_datasets / "test_zones-duckdb.zip").exists():  # pragma: no cover
        pytest.skip("Writing a GEOMETRY column needs DuckDB 1.5 or later")

    zones = pb.load_dataset("test_zones", tbl_type="duckdb")

    assert zones.schema()["geometry"].is_geospatial()
    assert zones.count().execute() == 5


def test_load_duckdb_copies_ordinary_datasets() -> None:
    pytest.importorskip("ibis")

    small_table = pb.load_dataset("small_table", tbl_type="duckdb")

    assert small_table.count().execute() == 13
    assert small_table.columns == ("date_time", "date", "a", "b", "c", "d", "e", "f")


# ---------------------------------------------------------------------------------------------
# get_data_path(file_type="parquet")
# ---------------------------------------------------------------------------------------------


def _geo_metadata(path) -> dict:
    import pyarrow.parquet as pq

    # (the file's key-value metadata, since Polars writes the `geo` metadata only there)
    return json.loads(pq.read_metadata(path).metadata[b"geo"])


@pytest.mark.parametrize("library", ["polars", "pandas"])
def test_get_data_path_writes_geoparquet(geo_datasets, library) -> None:
    pytest.importorskip("pyarrow")
    pyproj = pytest.importorskip("pyproj")
    gpd = pytest.importorskip("geopandas")
    import pandas as pd

    with patch(
        "pointblank.validate._is_lib_present",
        side_effect=lambda lib_name: library == "polars" or lib_name != "polars",
    ):
        path = pb.get_data_path("test_zones", file_type="parquet")

    geo = _geo_metadata(path)
    assert geo["version"] == "1.1.0"
    assert geo["primary_column"] == "geometry"
    column = geo["columns"]["geometry"]
    assert column["encoding"] == "WKB"
    assert column["geometry_types"] == ["LineString Z", "Polygon"]
    assert pyproj.CRS.from_json_dict(column["crs"]) == pyproj.CRS("EPSG:32617")
    # The file declares no orientation, since a zone may be wound either way
    assert "orientation" not in column

    # GeoPandas reads it as GeoParquet, with the geometries exactly as the WKT has them
    zones = gpd.read_parquet(path)
    assert zones.crs.to_epsg() == 32617
    assert list(zones.columns) == ["zone", "opened", "geometry"]
    assert zones.geometry.iloc[0].wkt == ZONE_A
    assert zones.geometry.iloc[2] is None
    assert zones.geometry.iloc[3].is_empty
    # The dates are dates (a `Date` from Polars, which pandas reads as `datetime.date` objects)
    assert not isinstance(zones["opened"].iloc[0], str)
    assert pd.Timestamp(zones["opened"].iloc[0]) == pd.Timestamp("2024-01-05")


def test_get_data_path_geoparquet_points(geo_datasets) -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("pyproj")
    gpd = pytest.importorskip("geopandas")

    path = pb.get_data_path("test_points", file_type="parquet")

    assert _geo_metadata(path)["columns"]["geometry"]["geometry_types"] == ["Point"]
    points = gpd.read_parquet(path)
    assert list(points.columns) == ["station", "lon", "lat", "geometry"]
    assert points.crs.to_epsg() == 4326
    assert (points.geometry.iloc[2].x, points.geometry.iloc[2].y) == (10.7522, 59.9139)
    assert points.geometry.iloc[1] is None


def test_get_data_path_geoparquet_validates(geo_datasets) -> None:
    pytest.importorskip("polars")
    pytest.importorskip("pyproj")
    pytest.importorskip("shapely")

    path = pb.get_data_path("test_zones", file_type="parquet")

    # `Validate` reads the geometries (as WKB) and their CRS from the file
    validation = (
        pb.Validate(data=path)
        .col_geo_crs_match(columns="geometry", crs="EPSG:32617")
        .col_vals_geo_valid(columns="geometry")
        .interrogate()
    )

    assert validation.n_failed(i=1, scalar=True) == 0
    assert validation.n_failed(i=2, scalar=True) == 3


def test_get_data_path_csv_keeps_wkt(geo_datasets) -> None:
    path = pb.get_data_path("test_zones", file_type="csv")

    with open(path) as f:
        assert f.read() == ZONES_CSV


def test_get_data_path_geoparquet_needs_pyproj(geo_datasets, monkeypatch) -> None:
    pytest.importorskip("shapely")
    monkeypatch.setitem(sys.modules, "pyproj", None)

    with pytest.raises(ImportError, match=r"pyproj: install it with `pip install"):
        pb.get_data_path("test_zones", file_type="parquet")

    # The failed file isn't kept
    assert not list(validate_module._DATA_PATH_FILES)


# ---------------------------------------------------------------------------------------------
# pb datasets
# ---------------------------------------------------------------------------------------------


def _datasets_output() -> str:
    from rich.console import Console

    from pointblank import cli

    console = Console(file=io.StringIO(), width=200)
    with patch.object(cli, "console", console):
        cli.datasets.callback()
    return console.file.getvalue()


def test_datasets_command_marks_geo_datasets(geo_datasets) -> None:
    output = _datasets_output()

    assert "Geometry" in output
    assert "WKT (geometry), EPSG:32617" in output
    assert "points (lon, lat), EPSG:4326" in output
    assert 'tbl_type="geopandas"' in output


def test_datasets_command_without_geo_datasets() -> None:
    output = _datasets_output()

    assert "small_table" in output
    assert "Geometry" not in output
    assert "geopandas" not in output
