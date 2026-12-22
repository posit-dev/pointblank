"""The loading of the bundled geo datasets: `load_dataset(tbl_type="geopandas")`, the WKT and
`GEOMETRY` columns of the other table types, the GeoParquet file of `get_data_path()`, and
`pb datasets`.

The tests add two small geo datasets to the registry, with their files in a temporary directory:
`test_zones` (polygons as WKT, in a projected CRS) and `test_points` (points made from `lon` and
`lat`).
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any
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

ROOT = Path(__file__).resolve().parents[1]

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


@pytest.fixture
def no_geo_datasets():
    """Take the datasets with geometries out of the registry, and put them back in order after."""
    registry = dict(DATASETS)
    for name, info in registry.items():
        if "geometry" in info:
            del DATASETS[name]
    yield
    DATASETS.clear()
    DATASETS.update(registry)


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
    # The message lists the bundled datasets with geometries
    with pytest.raises(ValueError, match="has no geometries") as error:
        pb.load_dataset("small_table", tbl_type="geopandas")
    assert str(error.value).endswith(
        "These datasets have geometries:\n- `depots`\n- `service_zones`\n- `toronto_roads`\n"
        "- `toronto_districts`\n- `weather_stations`\n- `pacific_tracks`\n- `lisbon_parcels`\n"
        "- `eu_shipments`\n- `china_rail_stations`\n- `china_rail_lines`\n- `australia_roads`\n"
        "- `german_wind_turbines`"
    )


def test_load_geopandas_no_geometry_without_geo_datasets(no_geo_datasets) -> None:
    # With no datasets with geometries, the message lists none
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


def test_datasets_command_bundled_geo_datasets() -> None:
    output = _datasets_output()

    assert "points (lon, lat), EPSG:4326" in output
    assert "WKT (geometry), EPSG:32617" in output
    assert "toronto_districts" in output


def test_datasets_command_without_geo_datasets(no_geo_datasets) -> None:
    output = _datasets_output()

    assert "small_table" in output
    assert "Geometry" not in output
    assert "geopandas" not in output


# ---------------------------------------------------------------------------------------------
# The bundled geo datasets
# ---------------------------------------------------------------------------------------------

GEO_DATASETS = [
    "depots",
    "service_zones",
    "toronto_roads",
    "toronto_districts",
    "weather_stations",
    "pacific_tracks",
    "lisbon_parcels",
    "eu_shipments",
    "china_rail_stations",
    "china_rail_lines",
    "australia_roads",
    "german_wind_turbines",
]

POINT = pb.geo.point(lon="lon", lat="lat")


def _generator() -> Any:
    spec = importlib.util.spec_from_file_location(
        "generate_geo_datasets", ROOT / "scripts" / "generate_geo_datasets.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _failing(validation, i: int, column: str) -> set:
    """The values in `column` of the rows that fail step `i`."""
    extract = validation.get_data_extracts(i=i, frame=True)
    values = set(extract[column]) if len(extract) else set()
    assert len(values) == validation.n_failed(i=i, scalar=True)
    return values


def _failing_list(validation, i: int, column: str) -> list:
    """The sorted values in `column` of the rows that fail step `i`, with any repeats."""
    extract = validation.get_data_extracts(i=i, frame=True)
    values = sorted(extract[column]) if len(extract) else []
    assert len(values) == validation.n_failed(i=i, scalar=True)
    return values


def _reasons(validation, i: int, column: str) -> dict:
    """The `pb_reason_` of each row that fails step `i`, by its value in `column`."""
    extract = validation.get_data_extracts(i=i, frame=True)
    return dict(zip(extract[column], extract["pb_reason_"])) if len(extract) else {}


def _geo_table(name: str, tbl_type: str) -> Any:
    if tbl_type == "duckdb":
        pytest.importorskip("ibis")
    else:
        pytest.importorskip("geopandas")
    return pb.load_dataset(name, tbl_type=tbl_type)


@pytest.mark.parametrize("name", GEO_DATASETS)
def test_bundled_geo_datasets_current(name) -> None:
    pytest.importorskip("shapely")
    pytest.importorskip("polars")

    # The CSV files are what `scripts/generate_geo_datasets.py` writes
    with zipfile.ZipFile(ROOT / "pointblank" / "data" / f"{name}.zip") as zf:
        bundled = zf.read(f"{name}.csv").decode("utf-8")
    assert bundled == _generator().csv_text(name)


@pytest.mark.parametrize("name", GEO_DATASETS)
def test_bundled_geo_datasets_load(name) -> None:
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("pyproj")

    info = DATASETS[name]
    table = pb.load_dataset(name, tbl_type="geopandas")

    assert isinstance(table, gpd.GeoDataFrame)
    assert table.crs == info["crs"]
    n_rows, n_columns = (
        int(n.replace(",", "")) for n in info["dims"].replace("rows ×", "").split()[:2]
    )
    # (a dataset of points gets a `geometry` column, made from `lon` and `lat`)
    assert table.shape == (n_rows, n_columns + isinstance(info["geometry"], tuple))
    assert not table.geometry.isna().any()


@pytest.mark.parametrize("tbl_type", ["polars", "duckdb"])
def test_depots_faults(tbl_type) -> None:
    pytest.importorskip("shapely")
    if tbl_type == "duckdb":
        pytest.importorskip("ibis")
    depots = pb.load_dataset("depots", tbl_type=tbl_type)
    zones = _geo_table("service_zones", "geopandas")

    validation = (
        pb.Validate(data=depots)
        .col_vals_geo_valid(columns=POINT)
        .col_vals_geo_in_region(columns=POINT, region="CA")
        .col_vals_geo_in_region(columns=POINT, region=zones)
        .col_vals_geo_in_region(
            columns=POINT, region=pb.col("zone"), ref_table=zones, ref_column="zone"
        )
        .col_vals_geo_not_isolated(columns=POINT, max_distance=2)
        .col_vals_geo_not_isolated(columns=POINT, max_distance=2, min_rows=3)
        .interrogate()
    )

    misplaced = {"Kingston", "Sherbrooke", "London", "North Bay", "Rouyn-Noranda"}
    # (the depots in the zones that aren't valid polygons: Kingston, Mauricie and Estrie)
    unzoned = {"Belleville", "Trois-Rivières", "Drummondville", "Granby"}

    # North Bay's latitude is past the pole, and Rouyn-Noranda is at (0, 0)
    assert _failing(validation, 1, "city") == {"North Bay", "Rouyn-Noranda"}
    # Burlington is in Vermont
    assert _failing(validation, 2, "city") == misplaced | {"Burlington"}
    assert _failing(validation, 3, "city") == misplaced | {"Burlington"} | unzoned
    # Gatineau was given the Montréal zone (and Abitibi has no zone)
    assert _failing(validation, 4, "city") == misplaced | {"Burlington", "Gatineau"} | unzoned
    assert _failing(validation, 5, "city") == misplaced
    assert _failing(validation, 6, "city") == misplaced | {"Windsor", "Saguenay"}


@pytest.mark.parametrize("tbl_type", ["geopandas", "duckdb"])
def test_service_zones_faults(tbl_type) -> None:
    pytest.importorskip("shapely")
    zones = _geo_table("service_zones", tbl_type)

    validation = (
        pb.Validate(data=zones)
        .col_vals_geo_valid(columns="geometry")
        .col_vals_geo_type(columns="geometry", types=["Polygon", "MultiPolygon"])
        .col_vals_ge(columns=pb.geo.n_points("geometry"), value=5)
        .col_vals_geo_valid(columns="geometry", orientation="ccw")
        .interrogate()
    )

    # Kingston crosses itself, and Mauricie is empty
    assert _failing(validation, 1, "zone") == {"Kingston", "Mauricie"}
    # Estrie is a collection with a stray line
    assert _failing(validation, 2, "zone") == {"Estrie", "Mauricie"}
    # Saguenay is a triangle
    assert _failing(validation, 3, "zone") == {"Mauricie", "Saguenay"}
    # The zones drawn around a city go clockwise (and the three that aren't valid polygons fail
    # too), while Southwest and Saguenay go counterclockwise
    all_zones = set(pb.load_dataset("service_zones")["zone"])
    assert _failing(validation, 4, "zone") == all_zones - {"Southwest", "Saguenay"}


@pytest.mark.parametrize("tbl_type", ["geopandas", "duckdb"])
def test_toronto_roads_faults(tbl_type) -> None:
    pytest.importorskip("shapely")
    roads = _geo_table("toronto_roads", tbl_type)

    def at_grade(table):
        # The roads that aren't on a bridge
        if tbl_type == "duckdb":
            return table.filter(table.layer == 0)
        return table[table["layer"] == 0]

    validation = (
        pb.Validate(data=roads)
        .col_vals_geo_not_dangling(columns="geometry", tolerance=1)
        .col_vals_geo_noded(columns="geometry")
        .col_vals_geo_noded(columns="geometry", pre=at_grade)
        .col_vals_geo_noded(columns="geometry", at="ends")
        .col_vals_geo_valid(columns="geometry")
        .interrogate()
    )

    # Yonge St stops short of King St, and Sherbourne St runs past King St E
    assert _failing(validation, 1, "road") == {"Yonge St", "Sherbourne St"}
    unnoded = {"Bay St", "Church St", "Queen St", "King St E"}
    # The Gardiner Expressway crosses Sherbourne St (and Sherbourne St's overshoot crosses King
    # St E) with no vertex
    assert _failing(validation, 2, "road") == unnoded | {"Gardiner Expy", "Sherbourne St"}
    assert _failing(validation, 3, "road") == unnoded
    assert _failing(validation, 4, "road") == unnoded | {
        "Gardiner Expy",
        "Sherbourne St",
        "King St",
        "Yonge St",
    }
    assert _failing(validation, 5, "road") == set()


@pytest.mark.parametrize("tbl_type", ["geopandas", "duckdb"])
def test_toronto_districts_faults(tbl_type) -> None:
    pytest.importorskip("shapely")
    districts = _geo_table("toronto_districts", tbl_type)

    validation = (
        pb.Validate(data=districts)
        .col_vals_geo_not_overlapping(columns="geometry")
        .col_vals_geo_not_overlapping(columns="geometry", max_overlap=1000)
        .col_vals_geo_not_stacked(columns="geometry")
        .col_vals_geo_coverage(columns="geometry")
        .col_vals_geo_coverage(columns="geometry", gap_width=1)
        .col_vals_geo_valid(columns="geometry")
        .interrogate()
    )

    # Centre runs into East, North-East into North (a sliver), and North-West is there twice
    overlapping = ["Centre", "East", "North", "North-East", "North-West", "North-West"]
    assert _failing_list(validation, 1, "district") == overlapping
    assert _failing_list(validation, 2, "district") == [
        "Centre",
        "East",
        "North-West",
        "North-West",
    ]
    assert _failing_list(validation, 3, "district") == ["North-West", "North-West"]
    assert _failing_list(validation, 4, "district") == overlapping
    # Waterfront stops 30 cm short of West
    assert _failing_list(validation, 5, "district") == sorted(overlapping + ["Waterfront", "West"])
    assert _failing_list(validation, 6, "district") == []


@pytest.mark.parametrize("tbl_type", ["polars", "duckdb"])
def test_weather_stations_faults(tbl_type) -> None:
    pytest.importorskip("shapely")
    if tbl_type == "duckdb":
        pytest.importorskip("ibis")
    stations = pb.load_dataset("weather_stations", tbl_type=tbl_type)

    validation = (
        pb.Validate(data=stations)
        .col_vals_geo_valid(columns=POINT)
        .col_vals_geo_in_region(columns=POINT, region=pb.col("country"))
        .col_vals_geo_in_region(columns=POINT, region="land")
        .col_vals_geo_precision(columns=POINT, min_decimals=2)
        .col_vals_geo_not_stacked(columns=POINT)
        .col_vals_geo_not_isolated(columns=POINT, max_distance=10)
        .interrogate()
    )

    # Accra is at (0, 0), and Alert's latitude is past the pole
    assert _reasons(validation, 1, "name") == {"Accra": "null_island", "Alert": "out_of_range"}
    # Atlanta has the code of the country of Georgia, and Kiruna has no code
    in_country = _reasons(validation, 2, "name")
    assert set(in_country) == {
        "Kiruna",
        "Aberdeen",
        "Ouagadougou",
        "Accra",
        "Hobart",
        "Atlanta",
        "Alert",
        "Lima",
    }
    assert in_country["Kiruna"] == "missing"
    assert in_country["Aberdeen"] == "region: no boundary for 'UK'"
    assert in_country["Ouagadougou"] == "outside: inside with lat/lon swapped"
    assert in_country["Lima"] == "outside: inside with a sign changed"
    # Hobart is at sea, and Lima's sign puts it in the Caribbean
    assert _failing(validation, 3, "name") == {"Accra", "Hobart", "Alert", "Lima"}
    # Windhoek was rounded to a decimal (and Accra's 0 has none)
    assert _reasons(validation, 4, "name") == {"Accra": "decimals: 0", "Windhoek": "decimals: 1"}
    # Darwin Airport has the coordinates of the Darwin station in town
    assert _failing(validation, 5, "name") == {"Darwin", "Darwin Airport"}
    # Rapa Nui is 3,700 km from the next station (and Alert is past the pole)
    assert _failing(validation, 6, "name") == {"Rapa Nui", "Alert"}


@pytest.mark.parametrize("tbl_type", ["polars", "duckdb"])
def test_pacific_tracks_faults(tbl_type) -> None:
    if tbl_type == "duckdb":
        pytest.importorskip("ibis")
    tracks = pb.load_dataset("pacific_tracks", tbl_type=tbl_type)

    validation = (
        pb.Validate(data=tracks)
        .col_vals_geo_valid(columns=POINT)
        .col_vals_geo_speed(columns=POINT, max_speed=60, order_by="time", by="vessel")
        .col_vals_geo_speed(columns=POINT, max_speed=60, order_by="time", segments="vessel")
        .interrogate()
    )

    # The Kaiyo Maru's first ping past the antimeridian has its longitude in [0, 360)
    assert _reasons(validation, 1, "lon") == {180.1302: "out_of_range"}
    # The Aroha's bad fix fails twice (the jump out and the jump back), as does the Kaiyo Maru's
    # late ping (which comes after the two pings logged after it), and the Coral Star has two
    # pings at the same time, 2 km apart
    speeds = _failing_list(validation, 2, "vessel")
    assert speeds == ["Aroha", "Aroha", "Coral Star", "Kaiyo Maru", "Kaiyo Maru", "Kaiyo Maru"]
    assert sorted(_reasons(validation, 2, "lon").values()) == [
        "out of range",
        "same time",
        "too fast",
        "too fast",
        "too fast",
        "too fast",
    ]
    # With a step for each ship, each ship's track fails as it did
    assert _failing_list(validation, 3, "vessel") == ["Aroha", "Aroha"]
    assert _failing_list(validation, 4, "vessel") == ["Coral Star"]
    assert _failing_list(validation, 5, "vessel") == ["Kaiyo Maru"] * 3


def test_pacific_tracks_lines_cross_the_antimeridian() -> None:
    pytest.importorskip("polars")
    gpd = pytest.importorskip("geopandas")
    shapely = pytest.importorskip("shapely")

    tracks = pb.load_dataset("pacific_tracks").sort("vessel", "time")

    def lines(wrap: bool):
        rows = []
        for (vessel,), pings in tracks.group_by("vessel", maintain_order=True):
            coords = pings.select("lon", "lat").rows()
            if wrap:
                coords = [((lon + 180) % 360 - 180, lat) for lon, lat in coords]
            rows.append({"vessel": vessel, "geometry": shapely.LineString(coords)})
        return gpd.GeoDataFrame(rows, crs="EPSG:4326")

    validation = (
        pb.Validate(data=lines(wrap=False))
        .col_vals_geo_valid(columns="geometry")
        .col_vals_geo_valid(columns="geometry", allow_antimeridian_jump=True)
        .interrogate()
    )

    # Each track jumps from 180 to -180, and the Kaiyo Maru's has a longitude past 180
    reasons = _reasons(validation, 1, "vessel")
    assert reasons["Aroha"].startswith("antimeridian: jump at (179.998")
    assert reasons["Coral Star"].startswith("antimeridian: jump at (179.967")
    assert reasons["Kaiyo Maru"] == "out_of_range"
    assert _reasons(validation, 2, "vessel") == {"Kaiyo Maru": "out_of_range"}

    # With that longitude put back in [-180, 180), the Kaiyo Maru's track jumps too
    wrapped = pb.Validate(data=lines(wrap=True)).col_vals_geo_valid(columns="geometry")
    reasons = _reasons(wrapped.interrogate(), 1, "vessel")
    assert len(reasons) == 3
    assert all(reason.startswith("antimeridian: jump at") for reason in reasons.values())


@pytest.mark.parametrize("tbl_type", ["geopandas", "duckdb"])
def test_lisbon_parcels_faults(tbl_type) -> None:
    pytest.importorskip("shapely")
    pytest.importorskip("pyproj")
    parcels = _geo_table("lisbon_parcels", tbl_type)

    validation = (
        pb.Validate(data=parcels)
        .col_vals_geo_valid(columns="geometry")
        .col_vals_geo_valid(columns="geometry", crs_area=True)
        .col_vals_ge(columns=pb.geo.inscribed_radius("geometry"), value=1)
        .col_vals_ge(columns=pb.geo.clearance("geometry"), value=0.5)
        .col_vals_geo_coverage(columns="geometry", match_vertices=False, gap_width=1)
        .col_vals_geo_coverage(columns="geometry", match_vertices=False)
        .col_vals_geo_not_overlapping(columns="geometry")
        .col_vals_geo_coverage(columns="geometry")
        .interrogate()
    )

    # P019 crosses itself, and P077's hole is outside its shell
    invalid = _reasons(validation, 1, "parcel")
    assert set(invalid) == {"P019", "P077"}
    assert invalid["P019"].startswith("invalid: self-intersection at")
    assert invalid["P077"].startswith("invalid: hole lies outside shell at")
    # P046 is in degrees, which a GeoDataFrame's CRS gives away (the DuckDB table has no CRS, so
    # the area of use isn't checked)
    in_degrees = {"P046"} if tbl_type == "geopandas" else set()
    assert _failing(validation, 2, "parcel") == {"P019", "P077"} | in_degrees
    # P030 is a sliver 40 cm wide (and P046, in degrees, is tiny)
    assert _failing(validation, 3, "parcel") == {"P030", "P046"}
    # P072 has a spike 3 m into the street
    assert _failing(validation, 4, "parcel") == {"P030", "P046", "P072"}
    # P003 stops 30 cm short of P004 to P006 (the back parcels of the next strips), and P061 runs
    # 1.5 m into P062 and P063
    gap = _reasons(validation, 5, "parcel")
    assert set(gap) == {"P003", "P004", "P005", "P006", "P061", "P062", "P063"}
    assert gap["P003"].startswith("coverage: gap 0.2972 wide")
    assert gap["P061"].startswith("coverage: overlap 31.5")
    assert _failing(validation, 6, "parcel") == {"P061", "P062", "P063"}
    assert _failing(validation, 7, "parcel") == {"P061", "P062", "P063"}
    # The parcels' vertices don't match across the strips, so with `match_vertices=True` all but
    # P046 (which is far from the others) fail
    assert validation.n_failed(i=8, scalar=True) == 84


@pytest.mark.parametrize("tbl_type", ["polars", "duckdb"])
def test_eu_shipments_faults(tbl_type) -> None:
    pytest.importorskip("shapely")
    if tbl_type == "duckdb":
        pytest.importorskip("ibis")
    shipments = pb.load_dataset("eu_shipments", tbl_type=tbl_type)

    validation = (
        pb.Validate(data=shipments)
        .col_vals_geo_valid(columns=POINT)
        .col_vals_geo_in_region(columns=POINT, region=pb.col("country"))
        .col_vals_geo_in_region(columns=POINT, region="land")
        .col_vals_geo_not_isolated(columns=POINT, max_distance=5)
        .interrogate()
    )

    assert _failing(validation, 1, "shipment") == set()
    # The codes in lower case and the alpha-3 codes pass
    in_country = _reasons(validation, 2, "shipment")
    assert in_country == {
        # Athens and Thessaloniki, with the EU's code for Greece
        "S0046": "region: no boundary for 'EL'",
        "S0096": "region: no boundary for 'EL'",
        "S0165": "region: no boundary for 'EL'",
        # Ghent, with no code
        "S0111": "missing",
        # Valencia, Córdoba, Bergen and Hamburg, geocoded to a namesake in another country
        "S0113": "outside",
        "S0213": "outside",
        "S0223": "outside",
        "S0254": "outside",
        # Porto, with the minus sign of its longitude lost
        "S0170": "outside: inside with a sign changed",
    }
    # Porto's sign puts it at sea
    assert _failing(validation, 3, "shipment") == {"S0170"}
    # Valencia, Córdoba and Hamburg are far from the other towns (Bergen, Norway, isn't)
    assert _failing(validation, 4, "shipment") == {"S0113", "S0213", "S0254"}


@pytest.mark.parametrize("name", GEO_DATASETS)
def test_bundled_geo_datasets_crs_known(name) -> None:
    pytest.importorskip("geopandas")
    pyproj = pytest.importorskip("pyproj")

    # Each dataset's CRS is one that pyproj knows, with an area of use, and that the CRS check
    # matches
    crs = DATASETS[name]["crs"]
    assert pyproj.CRS.from_user_input(crs).area_of_use is not None
    table = pb.load_dataset(name, tbl_type="geopandas")
    validation = pb.Validate(data=table).col_geo_crs_match(columns="geometry", crs=crs)
    assert validation.interrogate().all_passed()


@pytest.mark.parametrize("tbl_type", ["polars", "duckdb"])
def test_china_rail_stations_faults(tbl_type) -> None:
    pytest.importorskip("shapely")
    if tbl_type == "duckdb":
        pytest.importorskip("ibis")
    stations = pb.load_dataset("china_rail_stations", tbl_type=tbl_type)

    validation = (
        pb.Validate(data=stations)
        .col_vals_geo_valid(columns=POINT)
        .col_vals_geo_in_region(columns=POINT, region="CN")
        .col_vals_geo_in_region(columns=POINT, region="land")
        .col_vals_geo_precision(columns=POINT, min_decimals=3)
        .col_vals_geo_not_stacked(columns=POINT)
        .interrogate()
    )

    # Kunming South has its latitude and longitude swapped
    assert _reasons(validation, 1, "station") == {"Kunming South": "out_of_range"}
    # Harbin West lost the minus sign of its longitude, and Jinan West was geocoded to Jinan
    # County, in South Korea
    assert _reasons(validation, 2, "station") == {
        "Kunming South": "outside: inside with lat/lon swapped",
        "Harbin West": "outside: inside with a sign changed",
        "Jinan West": "outside",
    }
    # Harbin West's sign puts it at sea, off Oregon
    assert _failing(validation, 3, "station") == {"Kunming South", "Harbin West"}
    # Chengdu East is at the centre of Chengdu, to two decimals
    assert _reasons(validation, 4, "station") == {"Chengdu East": "decimals: 2"}
    # Beijing South is there twice, the second time as Beijingnan
    assert _failing(validation, 5, "station") == {"Beijing South", "Beijingnan"}


@pytest.mark.parametrize("tbl_type", ["geopandas", "duckdb"])
def test_china_rail_lines_faults(tbl_type) -> None:
    pytest.importorskip("shapely")
    lines = _geo_table("china_rail_lines", tbl_type)

    validation = (
        pb.Validate(data=lines)
        .col_vals_geo_valid(columns="geometry")
        .col_vals_geo_not_dangling(columns="geometry", tolerance=0.01)
        .col_vals_geo_noded(columns="geometry")
        .col_vals_geo_noded(columns="geometry", at="ends")
        .col_vals_geo_not_stacked(columns="geometry", within=0.001)
        .interrogate()
    )

    assert _failing_list(validation, 1, "section") == []
    # Xi'an North–Hanzhong starts 600 m short of Xi'an North, and Harbin West–Changchun West is
    # in WGS 84, 0.8 m from where it meets Changchun West–Siping East in CGCS2000
    dangles = _reasons(validation, 2, "section")
    assert set(dangles) == {
        "Xi'an North–Hanzhong",
        "Harbin West–Changchun West",
        "Changchun West–Siping East",
    }
    assert dangles["Changchun West–Siping East"].endswith("9.487e-06 from a line")
    # The two sections that run past Zhengzhou East cross with no vertex, and Changzhou North–Wuxi
    # East was loaded twice, so the two share a stretch
    crossing = ["Kaifeng North–Luoyang Longmen", "Xinxiang East–Xuchang East"]
    twice = ["Changzhou North–Wuxi East"] * 2
    assert _failing_list(validation, 3, "section") == sorted(crossing + twice)
    # Zaozhuang–Suzhou East runs through Xuzhou East, where Xuzhou–Lanzhou starts
    assert _failing_list(validation, 4, "section") == sorted(
        crossing + twice + ["Zaozhuang–Suzhou East"]
    )
    # The second copy has a vertex 30 m off
    assert _failing_list(validation, 5, "section") == twice


@pytest.mark.parametrize("tbl_type", ["geopandas", "duckdb"])
def test_australia_roads_faults(tbl_type) -> None:
    pytest.importorskip("shapely")
    roads = _geo_table("australia_roads", tbl_type)

    def at_grade(table):
        # The roads that aren't on a bridge
        if tbl_type == "duckdb":
            return table.filter(table.layer == 0)
        return table[table["layer"] == 0]

    validation = (
        pb.Validate(data=roads)
        .col_vals_geo_valid(columns="geometry")
        .col_vals_geo_type(columns="geometry", types="LineString", dims="xy")
        .col_vals_geo_not_dangling(columns="geometry", tolerance=10)
        .col_vals_geo_noded(columns="geometry")
        .col_vals_geo_noded(columns="geometry", pre=at_grade)
        .col_vals_geo_noded(columns="geometry", at="ends")
        .col_vals_geo_not_stacked(columns="geometry", within=1)
        .col_vals_gt(columns=pb.geo.length("geometry"), value=0)
        .interrogate()
    )

    # A road on School Rd at a junction has no length
    invalid = _reasons(validation, 1, "road")
    assert list(invalid) == ["School Rd"]
    assert invalid["School Rd"].startswith("invalid: too few points in geometry component")
    assert _failing_list(validation, 8, "road") == ["School Rd"]
    # Myrtle Creek Rd's coordinates have Z values
    assert _failing_list(validation, 2, "road") == ["Myrtle Creek Rd"] * 9
    # Bells Rd and Church Rd stop 4 m short of a junction, and Barkers Creek Rd and Granite Rd run
    # 3 m past one; four sections of School Rd are in GDA94, so its ends there, and the road
    # that ends where it should be, are 0.5 m to 1.5 m apart
    dangles = _reasons(validation, 3, "road")
    assert _failing_list(validation, 3, "road") == [
        "Barkers Creek Rd",
        "Bells Rd",
        "Church Rd",
        "Granite Rd",
        "School Rd",
        "School Rd",
        "Sedgwick Rd",
    ]
    assert dangles["Bells Rd"].endswith(", 4 from a line")
    assert dangles["Granite Rd"].endswith(", 3 from a line")
    # Two crossroads were each loaded as two roads that cross with no vertex, Mandurang Rd was
    # digitized twice (the copy zigzags across it), and the roads that cross the sections in
    # GDA94 do so with no vertex
    crossroads = ["Coliban Park Rd", "Quarry Rd", "Sedgwick Rd", "Station Rd"]
    twice = ["Mandurang Rd"] * 2
    gda94 = ["Mandurang Rd", "Ravenswood Rd", "Specimen Gully Rd"] + ["School Rd"] * 4
    bridge = ["Midland Hwy", "Mill Rd"]
    assert _failing_list(validation, 4, "road") == sorted(crossroads + twice + gda94 + bridge)
    # Without the Midland Hwy's bridge, Mill Rd is noded
    assert _failing_list(validation, 5, "road") == sorted(crossroads + twice + gda94)
    # Barkers Creek Rd and Granite Rd run past the end of the road they meet
    assert _failing_list(validation, 6, "road") == sorted(
        crossroads + twice + gda94 + bridge + ["Barkers Creek Rd", "Granite Rd"]
    )
    assert _failing_list(validation, 7, "road") == twice


@pytest.mark.parametrize("tbl_type", ["geopandas", "duckdb"])
def test_german_wind_turbines_faults(tbl_type) -> None:
    pytest.importorskip("shapely")
    pytest.importorskip("pyproj")
    turbines = _geo_table("german_wind_turbines", tbl_type)

    validation = (
        pb.Validate(data=turbines)
        .col_vals_geo_valid(columns="geometry")
        .col_vals_geo_valid(columns="geometry", crs_area=True)
        .col_vals_geo_not_stacked(columns="geometry")
        .col_vals_geo_not_stacked(columns="geometry", within=5)
        .col_vals_geo_not_isolated(columns="geometry", max_distance=20_000)
        .interrogate()
    )

    assert _failing(validation, 1, "turbine") == set()
    # WT0141 (in Emsland) has its easting and northing swapped, and WT0218 to WT0220 (near
    # Paderborn) are in Gauss–Krüger zone 3, which a GeoDataFrame's CRS gives away (the DuckDB
    # table has no CRS, so the area of use isn't checked)
    outside = {"WT0141", "WT0218", "WT0219", "WT0220"} if tbl_type == "geopandas" else set()
    assert _failing(validation, 2, "turbine") == outside
    # WT0095 is WT0094 registered twice, and WT0410 is 2 m from WT0409
    assert _failing(validation, 3, "turbine") == {"WT0094", "WT0095"}
    assert _failing(validation, 4, "turbine") == {"WT0094", "WT0095", "WT0409", "WT0410"}
    # WT0491 is 230 km north of its farm, past the exclusive economic zone (and the three turbines
    # in Gauss–Krüger coordinates are near each other)
    assert _failing(validation, 5, "turbine") == {"WT0141", "WT0491"}


def test_german_wind_turbines_gauss_kruger() -> None:
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("pyproj")

    # The turbines in Gauss–Krüger coordinates are in the area of use of zone 3 (EPSG:31467), and
    # are where the turbines near them are, once in UTM zone 32N
    turbines = pb.load_dataset("german_wind_turbines", tbl_type="geopandas")
    in_gk = turbines[turbines["turbine"].isin(["WT0218", "WT0219", "WT0220"])]
    in_gk = gpd.GeoDataFrame(in_gk, geometry="geometry", crs="EPSG:31467")
    validation = pb.Validate(data=in_gk).col_vals_geo_valid(columns="geometry", crs_area=True)
    assert validation.interrogate().all_passed()
    distances = in_gk.to_crs("EPSG:25832").distance(
        turbines.set_index("turbine").loc["WT0217"].geometry
    )
    assert distances.between(400, 1500).all()
