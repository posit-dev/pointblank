from __future__ import annotations

import re

import pytest

import pointblank as pb

pl = pytest.importorskip("polars")


def _cells(html: str) -> list[str]:
    return [re.sub(r"<[^>]+>", "", cell) for cell in re.findall(r"<td[^>]*>(.*?)</td>", html, re.S)]


# ---------------------------------------------------------------------------
# geopandas tables
# ---------------------------------------------------------------------------


@pytest.fixture
def places_gdf():
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Point, Polygon

    bowtie = Polygon([(0, 0), (1, 1), (1, 0), (0, 1), (0, 0)])
    return gpd.GeoDataFrame(
        {"id": [1, 2, 3, 4], "geometry": [Point(1, 2), bowtie, None, Point(0, 0)]},
        crs="EPSG:4326",
    )


def _assert_geodataframe(tbl, geometry="geometry"):
    gpd = pytest.importorskip("geopandas")

    assert isinstance(tbl, gpd.GeoDataFrame)
    assert tbl.geometry.name == geometry
    assert tbl.crs.to_epsg() == 4326


def test_geodataframe_rows_keep_class_and_crs(places_gdf):
    validation = (
        pb.Validate(data=places_gdf)
        .col_vals_gt(columns="id", value=2)
        .col_vals_not_null(columns="geometry")
        .interrogate()
    )

    extracts = validation.get_data_extracts()
    assert [len(extract) for extract in extracts.values()] == [2, 1]
    for extract in extracts.values():
        _assert_geodataframe(extract)

    _assert_geodataframe(validation.get_sundered_data(type="pass"))
    _assert_geodataframe(validation.get_sundered_data(type="fail"))
    _assert_geodataframe(validation.get_row_flags())


def test_geodataframe_rows_keep_active_geometry(places_gdf):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Point

    # The active geometry isn't the first geometry column
    site = gpd.GeoSeries([Point(5, 5)] * 4, crs="EPSG:4326")
    tbl = places_gdf.assign(site=site).set_geometry("site")

    validation = pb.Validate(data=tbl).col_vals_gt(columns="id", value=2).interrogate()

    _assert_geodataframe(validation.get_data_extracts(i=1, frame=True), geometry="site")
    _assert_geodataframe(validation.get_sundered_data(), geometry="site")


def test_geodataframe_reports(places_gdf):
    validation = pb.Validate(data=places_gdf).col_vals_gt(columns="id", value=2).interrogate()

    validation.get_tabular_report().as_raw_html()
    assert "POINT (1 2)" in _cells(validation.get_step_report(i=1).as_raw_html())
    assert "POINT (1 2)" in _cells(pb.preview(places_gdf).as_raw_html())


# ---------------------------------------------------------------------------
# DuckDB tables with `spatial`, through Ibis
# ---------------------------------------------------------------------------


@pytest.fixture
def places_duckdb():
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    try:
        con.raw_sql("INSTALL spatial; LOAD spatial;")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"DuckDB's spatial extension isn't available ({e})")
    con.raw_sql(
        """
        CREATE TABLE places AS SELECT * FROM (VALUES
            (1, ST_Point(1, 2)),
            (2, ST_GeomFromText('POLYGON ((0 0, 1 1, 1 0, 0 1, 0 0))')),
            (3, NULL),
            (4, ST_GeomFromText('POLYGON EMPTY'))
        ) AS t(id, geom)
        """
    )
    return con.table("places")


def test_duckdb_geometry_in_sql_condition(places_duckdb):
    validation = (
        pb.Validate(data=places_duckdb)
        .col_vals_sql("ST_IsValid(geom)")
        .col_vals_sql("ST_IsValid(geom)", na_pass=True)
        .col_vals_gt(columns="id", value=0, pre=pb.where("NOT ST_IsEmpty(geom)"))
        .interrogate()
    )

    # The bowtie is invalid, and the null fails unless `na_pass=True`
    assert [step.eval_error for step in validation.validation_info] == [None, None, None]
    assert [(step.n, step.n_passed) for step in validation.validation_info] == [
        (4, 2),
        (4, 3),
        (2, 2),
    ]


def test_duckdb_geometry_in_extracts_and_reports(places_duckdb):
    validation = (
        pb.Validate(data=places_duckdb)
        .col_vals_gt(columns="id", value=2)
        .col_vals_not_null(columns="geom")
        .interrogate()
    )

    # The geometries of the failing rows are given as WKB
    extracts = validation.get_data_extracts()
    assert [len(extract) for extract in extracts.values()] == [2, 1]
    assert extracts[1]["geom"].to_list()[0] == bytes.fromhex(
        "0101000000000000000000f03f0000000000000040"
    )
    assert not validation.validation_info[0].notes

    # The preview shows the geometries as WKT (written by the database)
    validation.get_tabular_report().as_raw_html()
    preview_cells = _cells(pb.preview(places_duckdb).as_raw_html())
    assert "POINT (1 2)" in preview_cells
    assert "POLYGON EMPTY" in preview_cells

    # And so does the step report, whose extract's WKB is decoded with shapely
    pytest.importorskip("shapely")
    assert "POINT (1 2)" in _cells(validation.get_step_report(i=1).as_raw_html())
