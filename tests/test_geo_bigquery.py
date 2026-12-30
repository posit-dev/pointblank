"""
The geospatial checks of a BigQuery `GEOGRAPHY` column. These compile the SQL of each check for
BigQuery (and parse it with sqlglot) with no connection: none of it has been run against BigQuery.
"""

from __future__ import annotations

import types

import pytest

import pointblank as pb
from pointblank import _geo, _geo_steps
from pointblank._constants_translations import NOTES_TEXT
from pointblank._geo_region import parse_region
from pointblank._interrogation import StepEvaluationError

ibis = pytest.importorskip("ibis")
sqlglot = pytest.importorskip("sqlglot")
shapely = pytest.importorskip("shapely")
pytest.importorskip("pyarrow")

import ibis.expr.datatypes as dt  # noqa: E402

GEOGRAPHY = dt.GeoSpatial(geotype="geography", srid=4326)


@pytest.fixture
def table():
    # An unbound table of a `GEOGRAPHY` column and a column of country codes
    return ibis.table({"g": GEOGRAPHY, "k": "string"}, name="t")


@pytest.fixture
def on_bigquery(monkeypatch):
    # (every Ibis table is taken to be a BigQuery one)
    monkeypatch.setattr(
        ibis, "get_backend", lambda expr=None: types.SimpleNamespace(name="bigquery")
    )


def _sql(expr):
    sql = ibis.to_sql(expr, dialect="bigquery")
    sqlglot.parse_one(sql, read="bigquery")
    return sql.lower()


def _valid_checks(**overrides):
    options = dict(
        allow_empty=False,
        allow_null_island=False,
        geographic=True,
        antimeridian="geographic",
        orientation="counterclockwise",
        declared=None,
        crs_box=None,
        crs_name="EPSG:4326",
    )
    return _geo_steps.ValidChecks(**{**options, **overrides})


def test_valid_reason_checks_only_empty_and_null_island(table):
    sql = _sql(table.mutate(r=_geo_steps._sql_valid_reason(table.g, "bigquery", _valid_checks())))

    assert "st_isempty" in sql
    assert "st_boundingbox" in sql
    assert "'null_island'" in sql
    assert "st_isvalid" not in sql

    checks = _valid_checks(allow_empty=True, allow_null_island=True)
    sql = _sql(table.mutate(r=_geo_steps._sql_valid_reason(table.g, "bigquery", checks)))
    assert "st_isempty" not in sql
    assert "cast(null as string) as `r`" in sql


def test_sql_function_bounds_are_fields_of_the_bounding_box(table):
    sql = _sql(
        table.mutate(
            **{
                name: _geo.sql_function("bigquery", name, "float64")(table.g)
                for name in ("x_min", "x_max", "y_min", "y_max")
            },
            e=_geo.sql_function("bigquery", "is_empty", "boolean")(table.g),
        )
    )

    for field in ("xmin", "xmax", "ymin", "ymax"):
        assert f"st_boundingbox(`t0`.`g`).{field}" in sql
    assert "st_isempty(`t0`.`g`)" in sql
    assert "st_xmin" not in sql


def test_type_and_dimensions(table):
    dims, z = _geo_steps._sql_geometry_dims(table.g, "bigquery")
    sql = _sql(
        table.mutate(type=_geo_steps._sql_geometry_type(table.g, "bigquery"), dims=dims, z=z)
    )

    assert "st_geometrytype" in sql
    assert "'st_point'" in sql
    assert "'st_multipolygon'" in sql
    # (a `GEOGRAPHY` has no Z or M)
    assert "'xy'" in sql
    assert "st_zmflag" not in sql
    assert "st_hasz" not in sql


def test_precision_reads_the_coordinates_from_wkt(table):
    sql = _sql(table.mutate(**_geo_steps._sql_geometry_decimals(table.g, "bigquery", 5)))

    assert "regexp_extract_all(st_astext(`t0`.`g`)" in sql
    assert ", 9)" in sql  # (rounded to 9 decimals)
    assert "st_dumppoints" not in sql


@pytest.mark.parametrize(
    "measure, geodesic, present, absent",
    [
        ("area", True, ["st_area("], ["st_isvalid"]),
        ("length", True, ["st_length(", "st_perimeter("], ["spheroid"]),
        ("n_points", False, ["st_numpoints("], []),
        ("x", False, ["st_x(", "'st_point'"], []),
    ],
)
def test_measures(table, measure, geodesic, present, absent):
    value, flag = _geo_steps._sql_measures(table.g, "bigquery", measure, geodesic=geodesic)
    sql = _sql(table.mutate(v=value, f=flag))

    for name in present:
        assert name in sql
    for name in absent:
        assert name not in sql


def _no_scale_check(monkeypatch):
    # (`_duckdb_has_scale()` asks the database, and isn't asked for BigQuery)
    def has_scale(native):
        raise AssertionError("_duckdb_has_scale() was called")

    monkeypatch.setattr(_geo_steps, "_duckdb_has_scale", has_scale)


@pytest.mark.parametrize(
    "region",
    ["CA", [-80, 43, -78.5, 44.5], "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))"],
)
def test_in_region_checks_geographies(table, monkeypatch, region):
    _no_scale_check(monkeypatch)
    sql = _sql(_geo_steps._sql_in_region(table, "g", parse_region(region), True, "bigquery"))

    assert "st_geogfromwkb(" in sql
    assert "st_coveredby(" in sql
    assert "st_numpoints(" in sql
    # (a point with its latitude clamped, for one whose longitude is out of [-90, 90])
    assert "st_geogpoint(" in sql
    assert "greatest(least(" in sql
    for name in ("st_geomfromwkb", "st_flipcoordinates", "st_scale", "st_point(", "st_npoints"):
        assert name not in sql


def test_in_region_cuts_the_edges_of_the_pieces(table, monkeypatch):
    _no_scale_check(monkeypatch)
    cut = []
    geography_cells = _geo_steps._geography_cells

    def recorded(cells):
        cut.append(cells.num_rows)
        return geography_cells(cells)

    monkeypatch.setattr(_geo_steps, "_geography_cells", recorded)
    region = parse_region([-80, 43, -78.5, 44.5])
    _sql(_geo_steps._sql_in_region(table, "g", region, False, "bigquery"))

    # (each grid's cells are cut once, though they're joined for each variant of a geometry)
    assert cut == [region.grid()["cells"].num_rows]


def test_in_region_locations_by_row(table, monkeypatch):
    _no_scale_check(monkeypatch)
    row_grids = _geo_steps._sql_row_grids

    def grids(native, region):
        # (the countries' grids, from a DuckDB table of the keys)
        return row_grids(ibis.memtable({"k": ["CA", "FR"]}), region)

    monkeypatch.setattr(_geo_steps, "_sql_row_grids", grids)
    region = parse_region(pb.col("k"))
    sql = _sql(_geo_steps._sql_in_region(table, "g", region, True, "bigquery"))

    assert "st_closestpoint(" in sql
    assert "st_centroid(" in sql
    assert "st_pointonsurface" not in sql


def _segment_lengths(wkbs):
    geoms = shapely.from_wkb(wkbs)
    lengths = []
    for geom in geoms:
        for part in getattr(geom, "geoms", [geom]):
            rings = [part.exterior, *part.interiors] if hasattr(part, "exterior") else [part]
            for ring in rings:
                coords = shapely.get_coordinates(ring)
                lengths.extend(
                    float(((b - a) ** 2).sum() ** 0.5) for a, b in zip(coords, coords[1:])
                )
    return lengths


def test_geography_cells_are_cut_into_short_edges():
    cells = parse_region("POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))").grid()["cells"]
    cut = _geo_steps._geography_cells(cells)

    assert cut.num_rows == cells.num_rows
    assert cut.column_names == cells.column_names
    for name in ("pb_piece_", "pb_edge_"):
        pieces = [wkb for wkb in cut.column(name).to_pylist() if wkb is not None]
        assert max(_segment_lengths(pieces)) <= _geo_steps._GEOGRAPHY_SEGMENT + 1e-9
        # (the same shapes, with more vertices)
        before = shapely.from_wkb([w for w in cells.column(name).to_pylist() if w is not None])
        assert shapely.hausdorff_distance(shapely.from_wkb(pieces), before).max() < 1e-9


@pytest.mark.parametrize("region", [[-180, -90, 180, 90], [-180, 0, 180, 90]])
def test_geography_cells_of_half_the_earth_raise(region):
    cells = parse_region(region).grid()["cells"]

    with pytest.raises(StepEvaluationError, match="about half the Earth or more"):
        _geo_steps._geography_cells(cells)


def test_geography_cells_of_less_than_half_the_earth():
    cells = parse_region([-100, 0, 100, 80]).grid()["cells"]

    assert _geo_steps._geography_cells(cells).num_rows == cells.num_rows


def _captured_lookup(monkeypatch):
    # (`_with_lookup_values()` collects the distinct values, so it's replaced with one that keeps
    # what it was given)
    calls = []

    def lookup(nw_tbl, column, kind, *args):
        calls.append((nw_tbl.to_native(), column, kind))
        return nw_tbl

    monkeypatch.setattr(_geo, "_with_lookup_values", lookup)
    return calls


def _with_values(table, **kwargs):
    return _geo.with_geo_values(
        table,
        "g",
        step="col_vals_geo_not_overlapping",
        added={"pb_x_": "boolean"},
        compute=lambda geometries: {"pb_x_": [True] * len(geometries.geoms)},
        **kwargs,
    )


def test_checks_across_rows_read_wkb(table, on_bigquery, monkeypatch):
    calls = _captured_lookup(monkeypatch)
    results = _with_values(table, counted=True)

    [(native, column, kind)] = calls
    assert (column, kind) == (_geo._WKB_COLUMN, _geo.WKB)
    assert "st_asbinary(`t0`.`g`)" in _sql(native)
    assert _geo._WKB_COLUMN not in results.collect_schema().names()


def test_checks_of_each_row_are_compiled_unless_looked_up(table, on_bigquery, monkeypatch):
    calls = _captured_lookup(monkeypatch)

    def compute_sql(expr, backend):
        assert backend == "bigquery"
        return {"pb_x_": _geo.sql_function(backend, "is_empty", "boolean")(expr)}

    results = _with_values(table, compute_sql=compute_sql)
    assert calls == []
    assert "st_isempty(`t0`.`g`) as `pb_x_`" in _sql(results.to_native())

    _with_values(table, compute_sql=compute_sql, sql_lookup=lambda native, backend: True)
    assert len(calls) == 1


class _Stop(Exception):
    pass


def test_not_stacked_reads_wkb(table, on_bigquery, monkeypatch):
    lookups = []

    def with_geo_values(*args, sql_lookup=None, **kwargs):
        lookups.append(sql_lookup)
        raise _Stop

    monkeypatch.setattr(_geo_steps, "with_geo_values", with_geo_values)
    with pytest.raises(_Stop):
        _geo_steps.interrogate_geo_not_stacked(table, "g", 1, None, None, False)

    [sql_lookup] = lookups
    assert sql_lookup(table, "bigquery")
    assert not sql_lookup(table, "duckdb")


@pytest.mark.parametrize(
    "measure, looked_up",
    [
        (pb.geo.area("g"), True),
        (pb.geo.length("g"), True),
        (pb.geo.area("g", geodesic=True), False),
        (pb.geo.length("g", geodesic=True), False),
        (pb.geo.n_points("g"), False),
        (pb.geo.inscribed_radius("g"), True),
        (pb.geo.clearance("g"), True),
    ],
)
def test_measures_looked_up(table, on_bigquery, monkeypatch, measure, looked_up):
    lookups = []

    def with_geo_values(*args, sql_lookup=None, **kwargs):
        lookups.append(sql_lookup)
        return types.SimpleNamespace(drop=lambda column: None)

    monkeypatch.setattr(_geo_steps, "with_geo_values", with_geo_values)
    monkeypatch.setattr(_geo_steps, "_value_counts", lambda results, column: {})
    _, info = _geo_steps.with_geo_measure(table, measure, "pb_m_")

    [sql_lookup] = lookups
    assert sql_lookup(table, "bigquery") is looked_up
    assert info["bigquery"] is True


def test_is_bigquery_geography(table, monkeypatch):
    backend = "duckdb"
    monkeypatch.setattr(ibis, "get_backend", lambda expr=None: types.SimpleNamespace(name=backend))
    assert not _geo.is_bigquery_geography(table, "g")

    backend = "bigquery"
    assert _geo.is_bigquery_geography(table, "g")
    assert not _geo.is_bigquery_geography(table, "k")
    assert not _geo.is_bigquery_geography(table, pb.geo.area("g"))
    pl = pytest.importorskip("polars")
    assert not _geo.is_bigquery_geography(pl.DataFrame({"g": [b""]}), "g")


def test_geometry_as_wkb(table, on_bigquery):
    from pointblank._utils import _ibis_geometry_as_wkb

    sql = _sql(_ibis_geometry_as_wkb(table))

    assert "st_asbinary(`t0`.`g`) as `g`" in sql
    assert "cast(`t0`.`g` as bytes)" not in sql


def test_notes_have_every_language():
    from pointblank.validate import _GEO_BIGQUERY_NOTES

    languages = list(NOTES_TEXT["geo_note_crs_area_unknown"])
    keys = {*_GEO_BIGQUERY_NOTES.values(), "bigquery_sphere"}
    for key in keys:
        assert list(NOTES_TEXT[f"geo_note_{key}"]) == languages


@pytest.mark.parametrize(
    "info, key",
    [
        ({"bigquery": False, "measure": "area", "geodesic": False}, None),
        ({"bigquery": True, "measure": "area", "geodesic": True}, "bigquery_sphere"),
        ({"bigquery": True, "measure": "length", "geodesic": False}, "bigquery_shapely"),
        ({"bigquery": True, "measure": "clearance", "geodesic": False}, "bigquery_shapely"),
        ({"bigquery": True, "measure": "n_points", "geodesic": False}, None),
    ],
)
def test_measure_note_key(info, key):
    from pointblank.validate import _geo_measure_bigquery_key

    assert _geo_measure_bigquery_key(info) == key


def test_note_text():
    from pointblank.validate import _create_geo_bigquery_note

    html, text = _create_geo_bigquery_note("bigquery_valid")
    assert text.startswith("A BigQuery `GEOGRAPHY` is always valid")
    assert "<code>GEOGRAPHY</code>" in html

    _, text = _create_geo_bigquery_note("bigquery_sphere", lang="fr")
    assert text.startswith("BigQuery mesure une géographie sur une sphère")
