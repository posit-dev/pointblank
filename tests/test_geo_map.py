from __future__ import annotations

import os
import re

import pytest

import pointblank as pb
from pointblank import _geo, _geo_map
from pointblank._geo_map import step_map

pl = pytest.importorskip("polars")
np = pytest.importorskip("numpy")
shapely = pytest.importorskip("shapely")

point = pb.geo.point
DEPOTS = point(lon="lon", lat="lat")

# The labels of the far-off failing depots (outside Canada), and of the one in the view
DEPOTS_TEXTS = ["13: 10,045 km", "18, 36: 15,112–15,240 km", "22: 4,543 km", "40: 8,388 km", "8"]


def _texts(svg):
    return re.findall(r"<text[^>]*>([^<]*)</text>", svg)


def _svg(html):
    match = re.search(r"<svg .*?</svg>", html, flags=re.DOTALL)
    return match.group(0) if match else None


def _without_basemap(svg):
    # (the country boundaries depend on GEOS's clipping and simplification)
    return re.sub(r'<path d="[^"]*" fill="#F1F1F1"', '<path d="BASEMAP" fill="#F1F1F1"', svg)


def _map(tbl, column, step, i=1, **kwargs):
    validation = step(pb.Validate(tbl)).interrogate()
    extract = validation.get_data_extracts(i=i, frame=True)
    return step_map(tbl, column, extract, **{"shown": 10, **kwargs})


def _depots_map(tbl=None, **kwargs):
    tbl = pb.load_dataset(dataset="depots") if tbl is None else tbl
    return _map(
        tbl, DEPOTS, lambda v: v.col_vals_geo_in_region(columns=DEPOTS, region="CA"), **kwargs
    )


def _wkt_map(dataset, step, **kwargs):
    tbl = pb.load_dataset(dataset=dataset)
    return _map(tbl, "geometry", lambda v: step(v, "geometry"), **kwargs)


def _duckdb():
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    try:
        con.raw_sql("INSTALL spatial; LOAD spatial;")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"DuckDB's spatial extension isn't available ({e})")
    return con


def _postgis():
    # (a connection to the PostGIS database at `POINTBLANK_POSTGIS_URL`, set in CI)
    url = os.environ.get("POINTBLANK_POSTGIS_URL")
    if not url:
        pytest.skip("POINTBLANK_POSTGIS_URL isn't set")
    ibis = pytest.importorskip("ibis")
    con = ibis.connect(url)
    con.raw_sql("CREATE EXTENSION IF NOT EXISTS postgis").close()
    return con


def _extract(geometries, reasons=None):
    # An extract of failing rows (row numbers 1, 2, ...) of WKB geometries
    n = len(geometries)
    columns = {"_row_num_": list(range(1, n + 1)), "geometry": shapely.to_wkb(geometries)}
    if reasons is not None:
        columns["pb_reason_"] = reasons
    return pl.DataFrame(columns)


# ---------------------------------------------------------------------------------------------
# The view and its far-off markers
# ---------------------------------------------------------------------------------------------


def test_far_off_depots_are_markers_at_the_edge():
    svg = _depots_map()
    assert svg.startswith("<div style='padding-top: 10px;'><svg ") and svg.endswith("</svg></div>")
    assert _texts(svg) == DEPOTS_TEXTS
    # (one marker for each label of the far-off rows, and a country basemap but no scale bar)
    assert svg.count('d="M6 0L-4 -5L-4 5Z"') == 4
    assert 'fill="#F1F1F1"' in svg and 'stroke-width="2"' not in svg


def test_far_off_turbine_and_parcel():
    wind = _wkt_map(
        "german_wind_turbines",
        lambda v, c: v.col_vals_geo_not_isolated(columns=c, max_distance=20_000, format="wkt"),
    )
    assert "141: 7,098 km" in _texts(wind) and "491" in _texts(wind)
    assert "Other rows outside the map: 3" in _texts(wind)

    lisbon = _wkt_map(
        "lisbon_parcels",
        lambda v, c: v.col_vals_geo_not_isolated(columns=c, max_distance=1, format="wkt"),
    )
    assert "46: 138 km" in _texts(lisbon)
    # (projected coordinates, in metres: a scale bar and no basemap)
    assert "50 m" in _texts(lisbon) and 'fill="#F1F1F1"' not in lisbon


def test_tracks_across_the_antimeridian_are_shifted():
    svg = _map(
        pb.load_dataset(dataset="pacific_tracks"),
        point(lon="lon", lat="lat"),
        lambda v: v.col_vals_geo_speed(
            columns=point(lon="lon", lat="lat"), max_speed=60, order_by="time", by="vessel"
        ),
    )
    # (every failing row is in the view, which spans the Pacific rather than the world)
    assert "M6 0L" not in svg
    # (rows 1888 and 1889 are of the same vessel at the same time, and which of them fails depends
    # on how the backend orders them)
    texts = _texts(svg)
    assert texts[:3] == ["400, 401", "1380", "1603, 1606"] and texts[3] in ("1888", "1889")
    assert len(texts) == 4
    width = float(re.search(r'<svg [^>]*width="([\d.]+)"', svg).group(1))
    height = float(re.search(r'<svg [^>]*height="([\d.]+)"', svg).group(1))
    assert max(width / 600, height / 380) == 1
    assert 'fill="#F1F1F1"' in svg

    # (a view of a span shifted to [0, 360) has its basemap drawn from countries moved by 360°:
    # Hawaii, at 205°, is east of 180°, at about 300 px)
    projection = _geo_map._projection((150.0, -10.0, 210.0, 30.0), True)
    basemap = _geo_map._basemap(projection, np, shapely)
    xs = [float(x) for x in re.findall(r"[ML](-?[\d.]+) ", basemap)]
    assert min(xs) < 100 and max(xs) > 450


def test_view_without_a_crs_of_longitudes_and_latitudes():
    # (geometries without a CRS that look like longitudes and latitudes get a basemap)
    svg = _wkt_map("service_zones", lambda v, c: v.col_vals_geo_valid(columns=c, format="wkt"))
    assert 'fill="#F1F1F1"' in svg
    # (a self-intersection named by the reason is a cross)
    assert 'stroke="#111"' in svg
    assert _texts(svg) == ["Failing rows without a geometry: 1", "6"]


def test_view_of_one_point():
    tbl = pl.DataFrame({"lon": [10.0], "lat": [50.0]})
    svg = _map(tbl, DEPOTS, lambda v: v.col_vals_geo_in_region(columns=DEPOTS, region=(0, 0, 1, 1)))
    assert _texts(svg) == ["1"] and "M6 0L" not in svg


def test_framing_and_projection():
    spread = _geo_map._Spread.of(np.array([0.0, 1.0, 2.0, 3.0, 100.0]), np)
    # (Tukey's far-out fence, within the values)
    assert spread.fence() == (0.0, 9.0)
    assert _geo_map._Spread.of(np.array([1.0, 1.0, 1.0, 7.0]), np).fence() == (1.0, 7.0)
    # (no CRS: geographic if the quartiles are longitudes and latitudes)
    x = _geo_map._Spread.of(np.array([-170.0, 170.0, 175.0, 179.0, 500.0]), np)
    y = _geo_map._Spread.of(np.array([0.0, 1.0, 2.0, 3.0, 4.0]), np)
    assert _geo_map._framing(x, x, y, None).geographic
    assert not _geo_map._framing(x, x, y, False).geographic

    projection = _geo_map._projection((0.0, 0.0, 100.0, 1.0), False)
    # (a minimum aspect, padding, and the full width)
    assert projection.width == 600 and projection.height == pytest.approx(150, abs=1)
    assert projection.xmin == pytest.approx(-6) and projection.xmax == pytest.approx(106)
    # (a single point gets a view around it)
    projection = _geo_map._projection((5.0, 5.0, 5.0, 5.0), True)
    assert projection.xmin < 5 < projection.xmax and projection.ymin < 5 < projection.ymax


def test_distances_and_numbers():
    assert _geo_map._haversine_km(0, 0, 0, 1) == pytest.approx(111.2, abs=0.1)
    assert _geo_map._haversine_km(0, 95, 0, 90) == 0
    assert _geo_map._distances_text([12_345.0], "m", "en") == "12 km"
    assert _geo_map._distances_text([1.234, 5.0], "m", "en") == "1.2–5 m"
    assert _geo_map._distances_text([0.0123], "ft", "en") == "0.012 ft"
    assert _geo_map._distances_text([10_045.2], "km", "fr") == "10 045 km"
    assert _geo_map._rows_text([9, 4, 12, 30, 2]) == "2, 4, 9 +2"
    assert _geo_map._units(None) == "m"
    pytest.importorskip("pyproj")
    assert _geo_map._units("EPSG:2272") == "ftUS"
    assert _geo_map._units("EPSG:3763") == "m"


# ---------------------------------------------------------------------------------------------
# The limits of the size of the SVG
# ---------------------------------------------------------------------------------------------


def _size(svg):
    return len(svg.encode())


def test_many_parcels_are_sampled():
    # 10,000 parcels of 21 vertices on a grid, 1% of them failing
    rng = np.random.default_rng(1)
    centres = np.column_stack(
        [np.repeat(np.arange(100), 100) * 20.0, np.tile(np.arange(100), 100) * 20.0]
    )
    points = shapely.points(centres + rng.normal(0, 2, centres.shape))
    parcels = shapely.buffer(points, 8, quad_segs=5)
    tbl = pl.DataFrame({"geometry": shapely.to_wkb(parcels)})
    failing = np.sort(rng.choice(len(parcels), 100, replace=False))
    extract = pl.DataFrame({"_row_num_": failing + 1, "geometry": shapely.to_wkb(parcels[failing])})
    svg = step_map(tbl, "geometry", extract, shown=10)
    assert 0 < _size(svg) < 200_000
    # (with no CRS, coordinates in thousands are taken as projected: a scale bar)
    assert _texts(svg)[-1] == "200 m"
    # (5,000 of the other rows, at most, of 21 vertices each)
    context = re.search(r'<path d="([^"]*)" fill="#9A9A9A"', svg).group(1)
    assert context.count("M") <= _geo_map.MAX_CONTEXT


def test_long_lines_are_capped_in_vertices(monkeypatch):
    # 2,000 random walks of 200 vertices, 1% failing (with a cap on the vertices of the others)
    rng = np.random.default_rng(2)
    steps = rng.normal(0, 1, (2_000, 200, 2)).cumsum(axis=1) + rng.uniform(0, 1_000, (2_000, 1, 2))
    lines = shapely.linestrings(steps)
    tbl = pl.DataFrame({"geometry": shapely.to_wkb(lines)})
    failing = np.arange(0, 2_000, 100)
    extract = pl.DataFrame({"_row_num_": failing + 1, "geometry": shapely.to_wkb(lines[failing])})

    calls = []
    sample = _geo_map._sample

    def spy(shapes, np, shapely):
        out = sample(shapes, np, shapely)
        calls.append(int(shapely.get_num_coordinates(out.geoms).sum()))
        return out

    monkeypatch.setattr(_geo_map, "_sample", spy)
    svg = step_map(tbl, "geometry", extract, shown=10)
    assert 0 < _size(svg) < 200_000
    assert calls and calls[0] <= _geo_map.MAX_VERTICES


def test_many_points_are_dots_of_half_pixels():
    rng = np.random.default_rng(3)
    n = 300_000
    tbl = pl.DataFrame({"lon": rng.normal(10, 6, n), "lat": rng.normal(50, 4, n)})
    failing = np.sort(rng.choice(n, 300, replace=False))
    extract = tbl[failing].with_columns(_row_num_=pl.Series(failing + 1))
    svg = step_map(tbl, DEPOTS, extract, shown=10)
    assert 0 < _size(svg) < 200_000 and len(_texts(svg)) >= 3


def test_coordinates_are_to_a_tenth_of_a_pixel():
    svg = _wkt_map("lisbon_parcels", lambda v, c: v.col_vals_geo_valid(columns=c, format="wkt"))
    numbers = re.findall(r"-?\d+(?:\.\d+)?", " ".join(re.findall(r' d="([^"]*)"', svg)))
    assert numbers and all(len(n.partition(".")[2]) <= 1 for n in numbers)


# ---------------------------------------------------------------------------------------------
# The step report
# ---------------------------------------------------------------------------------------------


def _report(header=":default:", step=None, **kwargs):
    tbl = pb.load_dataset(dataset="depots")
    step = step or (lambda v: v.col_vals_geo_in_region(columns=DEPOTS, region="CA"))
    validation = step(pb.Validate(tbl, **kwargs)).interrogate()
    return validation.get_step_report(i=1, header=header).as_raw_html()


def test_step_report_has_the_map_by_default():
    html = _report()
    assert _texts(_svg(html)) == DEPOTS_TEXTS
    # (under the title and the details, above the table)
    assert html.index("<svg ") < html.index("<th ")


@pytest.mark.parametrize(
    ("header", "has_map"),
    [
        ("{title}{details}{map}", True),
        ("{map}", True),
        ("Custom {title} {map}", True),
        ("{title}{details}", False),
        ("{title}", False),
        (None, False),
    ],
)
def test_step_report_map_placeholder(header, has_map):
    html = _report(header=header)
    assert (_svg(html) is not None) is has_map


def test_step_report_map_in_another_language():
    html = _report(lang="fr", locale="fr")
    assert "13 : 10 045 km" not in html
    assert "13: 10 045 km" in _texts(_svg(html))

    zones = pb.load_dataset(dataset="service_zones")
    validation = pb.Validate(zones, lang="de").col_vals_geo_valid(columns="geometry", format="wkt")
    html = validation.interrogate().get_step_report(i=1).as_raw_html()
    assert "Fehlgeschlagene Zeilen ohne Geometrie: 1" in _texts(_svg(html))


def test_step_report_without_a_map():
    # A step that passes
    tbl = pl.DataFrame({"lon": [-79.4, -73.6], "lat": [43.7, 45.5]})
    validation = pb.Validate(tbl).col_vals_geo_in_region(columns=DEPOTS, region="CA").interrogate()
    assert _svg(validation.get_step_report(i=1).as_raw_html()) is None

    # Other steps take `{map}` in their headers too (with nothing for it)
    tbl = pl.DataFrame({"x": [1, 2, 3]})
    validation = pb.Validate(tbl).col_vals_gt(columns="x", value=1).rows_distinct()
    validation = validation.col_vals_gt(columns="x", value=0).interrogate()
    for i in (1, 2, 3):
        html = validation.get_step_report(i=i, header="{title}{map}").as_raw_html()
        assert _svg(html) is None


def test_map_failure_leaves_the_report_without_it(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("no map")

    monkeypatch.setattr(_geo_map, "_svg", broken)
    html = _report()
    assert _svg(html) is None and "<table" in html


def test_map_without_shapely(monkeypatch):
    tbl = pb.load_dataset(dataset="depots")
    validation = pb.Validate(tbl).col_vals_geo_in_region(columns=DEPOTS, region="CA").interrogate()
    extract = validation.get_data_extracts(i=1, frame=True)

    zones = pb.load_dataset(dataset="service_zones")
    zones_validation = pb.Validate(zones).col_vals_geo_valid(columns="geometry", format="wkt")
    zones_extract = zones_validation.interrogate().get_data_extracts(i=1, frame=True)

    monkeypatch.setattr(_geo, "_shapely_or_none", lambda: None)
    # (points are drawn without a basemap; geometries aren't)
    svg = step_map(tbl, DEPOTS, extract, shown=10)
    assert _texts(svg) == DEPOTS_TEXTS and 'fill="#F1F1F1"' not in svg
    assert step_map(zones, "geometry", zones_extract, shown=10) == ""


def test_map_without_failing_geometries():
    tbl = pl.DataFrame({"lon": [None, 1.0], "lat": [None, 2.0]})
    extract = pl.DataFrame({"_row_num_": [1], "lon": [None], "lat": [None]}).cast(
        {"lon": pl.Float64, "lat": pl.Float64}
    )
    assert step_map(tbl, DEPOTS, extract, shown=10) == ""
    assert step_map(tbl, DEPOTS, None, shown=10) == ""


def test_map_of_a_pandas_extract_with_missing_values():
    pd = pytest.importorskip("pandas")
    tbl = pd.DataFrame({"lon": [-79.4, None, 2.35, -73.6], "lat": [43.7, 45.0, 48.9, None]})
    validation = pb.Validate(tbl).col_vals_geo_in_region(columns=DEPOTS, region="CA").interrogate()
    extract = validation.get_data_extracts(i=1, frame=True)
    svg = step_map(tbl, DEPOTS, extract, shown=10)
    # (the rows without a longitude or a latitude are counted)
    assert _texts(svg) == ["Failing rows without a geometry: 2", "3"]


# ---------------------------------------------------------------------------------------------
# The other rows of tables in databases and lazy tables
# ---------------------------------------------------------------------------------------------


def _zones_map(tbl, fmt=None):
    validation = pb.Validate(tbl).col_vals_geo_valid(columns="geometry", format=fmt).interrogate()
    extract = validation.get_data_extracts(i=1, frame=True)
    svg = step_map(tbl, "geometry", extract, shown=10)
    # (the view, the caption, and the label of the one failing zone with a geometry: its row
    # number is of the database's order of the rows)
    texts = _texts(svg)
    assert len(texts) == 2 and re.fullmatch(r"\d+", texts[1])
    return re.search(r"<svg [^>]*>", svg).group(0), texts[0], svg.count('stroke="#111"')


def test_duckdb_geometry_column_context_in_the_database(monkeypatch):
    zones = pb.load_dataset(dataset="service_zones")
    con = _duckdb()
    con.create_table("zones_wkt", zones.to_pandas())
    con.raw_sql(
        "CREATE TABLE zones AS SELECT zone, ST_GeomFromText(geometry) AS geometry FROM zones_wkt"
    )

    def in_memory(*args, **kwargs):
        raise AssertionError("the context of a spatial column is found in the database")

    expected = _zones_map(zones, fmt="wkt")
    assert expected[1:] == ("Failing rows without a geometry: 1", 1)
    with monkeypatch.context() as m:
        m.setattr(_geo_map, "_context_in_memory", in_memory)
        assert _zones_map(con.table("zones")) == expected

    # (a column of WKT in DuckDB is read from its first rows)
    assert _zones_map(con.table("zones_wkt"), fmt="wkt") == expected


def test_duckdb_geometry_context_matches_in_memory():
    rng = np.random.default_rng(4)
    xy = np.column_stack([rng.normal(170, 8, 2_000), rng.normal(0, 5, 2_000)])
    xy[:, 0] = (xy[:, 0] + 180) % 360 - 180
    xy[:5] = [[2.0, 48.0], [-75.0, 45.0], [178.0, 1.0], [-179.0, -2.0], [175.0, 3.0]]
    lines = shapely.linestrings(np.stack([xy, xy + 0.01], axis=1))
    wkts = shapely.to_wkt(lines, rounding_precision=6)
    con = _duckdb()
    con.create_table("walks_wkt", pl.DataFrame({"id": range(len(wkts)), "wkt": wkts}).to_pandas())
    con.raw_sql("CREATE TABLE walks AS SELECT id, ST_GeomFromText(wkt) AS geometry FROM walks_wkt")
    extract = _extract(lines[:5])

    in_memory = pl.DataFrame({"geometry": shapely.to_wkb(lines)})
    expected = step_map(in_memory, "geometry", extract, shown=10)
    svg = step_map(con.table("walks"), "geometry", extract, shown=10)
    # (the same view, shifted across the antimeridian, and the same far-off rows)
    assert _texts(svg) == _texts(expected)
    assert re.search(r"<svg [^>]*>", svg).group(0) == re.search(r"<svg [^>]*>", expected).group(0)
    assert any(text.startswith("1: ") for text in _texts(svg))


@pytest.mark.parametrize("srid", [None, 4326])
def test_postgis_geometry_column(srid):
    con = _postgis()
    import uuid

    zones = pb.load_dataset(dataset="service_zones")
    name = f"map_zones_{uuid.uuid4().hex[:12]}"
    con.raw_sql(f"CREATE TABLE {name} (zone text, geometry geometry)").close()
    rows = ", ".join(
        f"({zone!r}, {'NULL' if wkt is None else repr(wkt)})"
        for zone, wkt in zip(zones["zone"], zones["geometry"])
    )
    geom = "ST_GeomFromText(wkt)" if srid is None else f"ST_GeomFromText(wkt, {srid})"
    con.raw_sql(
        f"INSERT INTO {name} SELECT zone, {geom} FROM (VALUES {rows}) AS t(zone, wkt)"
    ).close()
    assert _zones_map(con.table(name)) == _zones_map(zones, fmt="wkt")


def test_lazy_tables():
    depots = pb.load_dataset(dataset="depots")
    assert _texts(_depots_map(depots.lazy())) == DEPOTS_TEXTS

    ibis = pytest.importorskip("ibis")
    sqlite = ibis.sqlite.connect()
    tbl = sqlite.create_table("depots", depots.to_pandas())
    assert _texts(_depots_map(tbl)) == DEPOTS_TEXTS
    assert "13: 10 045 km" in _texts(_depots_map(tbl, lang="fr", locale="fr"))


def test_lazy_table_context_is_of_its_first_rows(monkeypatch):
    zones = pb.load_dataset(dataset="service_zones")
    con = _duckdb()
    con.create_table("zones", zones.to_pandas())
    monkeypatch.setattr(_geo_map, "LAZY_ROWS", 3)
    assert _zones_map(con.table("zones"), fmt="wkt")[1] == "Failing rows without a geometry: 1"


def test_map_of_a_pyspark_table():
    if os.environ.get("SKIP_PYSPARK_TESTS", "").lower() in ("true", "1", "yes"):
        pytest.skip("PySpark tests disabled via SKIP_PYSPARK_TESTS environment variable")
    pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession

    try:
        spark = (
            SparkSession.builder.appName("PointblankGeoMapTests")
            .master("local[1]")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "2")
            .getOrCreate()
        )
    except Exception:  # pragma: no cover
        pytest.skip("PySpark can't start")
    depots = pb.load_dataset(dataset="depots")
    tbl = spark.createDataFrame(depots.to_pandas())
    assert _texts(_depots_map(tbl)) == DEPOTS_TEXTS


# ---------------------------------------------------------------------------------------------
# Snapshots
# ---------------------------------------------------------------------------------------------


def test_snapshot_maps(snapshot):
    snapshot.assert_match(_without_basemap(_svg(_depots_map())), "depots.svg")
    snapshot.assert_match(
        _without_basemap(
            _svg(
                _wkt_map(
                    "service_zones", lambda v, c: v.col_vals_geo_valid(columns=c, format="wkt")
                )
            )
        ),
        "service_zones.svg",
    )
    snapshot.assert_match(
        _svg(
            _wkt_map(
                "lisbon_parcels",
                lambda v, c: v.col_vals_geo_not_isolated(columns=c, max_distance=1, format="wkt"),
            )
        ),
        "lisbon_parcels.svg",
    )


def test_snapshot_step_report(snapshot):
    html = re.sub(r"<style>.*?</style>", "", _report(), count=1, flags=re.DOTALL)
    snapshot.assert_match(_without_basemap(html), "depots_step_report.html")
