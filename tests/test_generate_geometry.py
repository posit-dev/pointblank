import functools
import os
import uuid
from unittest import mock

import pytest

import pointblank as pb
from pointblank.field import GEO_TYPES, FloatField, GeoField, StringField, geo_field
from pointblank.generate import geometry as geo_gen

pl = pytest.importorskip("polars")
shapely = pytest.importorskip("shapely")


def _report(validation):
    # The (n_passed, n_failed) of each step of an interrogated validation
    return [(step.n_passed, step.n_failed) for step in validation.validation_info]


def _all_pass(validation):
    return all(step.all_passed for step in validation.validation_info)


def _geometries(values):
    return [
        None if v is None else shapely.from_wkb(v) if isinstance(v, bytes) else shapely.from_wkt(v)
        for v in values
    ]


def _no_shapely():
    return mock.patch("pointblank._geo._shapely_or_none", return_value=None)


# ---------------------------------------------------------------------------
# `geo_field()`
# ---------------------------------------------------------------------------


class TestGeoField:
    def test_defaults(self):
        field = geo_field()
        assert isinstance(field, GeoField)
        assert field.dtype == "String"
        assert field._types == ("Point",)
        assert field.extent == 0.01
        assert field._region is None
        assert field.vertex_range("LineString") == (2, 5)
        assert field.vertex_range("Polygon") == (4, 8)

    def test_wkb_is_binary(self):
        assert geo_field(format="wkb").dtype == "Binary"

    def test_types_any_case_and_once(self):
        field = geo_field(types=["point", "POLYGON", "Point", "multilinestring"])
        assert field._types == ("Point", "Polygon", "MultiLineString")

    def test_n_points(self):
        field = geo_field(types=["LineString", "Polygon"], n_points=(2, 6))
        assert field.vertex_range("LineString") == (2, 6)
        assert field.vertex_range("MultiPolygon") == (3, 6)
        assert geo_field(types="LineString", n_points=4).vertex_range("LineString") == (4, 4)

    def test_region_is_read(self):
        assert geo_field(region="ca")._region.kind == "country"
        assert geo_field(region=(0, 0, 1, 1))._region.kind == "bbox"
        assert geo_field(region="land")._region.kind == "land"
        assert geo_field(region="POLYGON ((0 0, 1 0, 1 1, 0 0))")._region.kind == "geometry"

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"types": "Circle"}, "Unknown geometry type 'Circle'"),
            ({"types": []}, "types must be a geometry type"),
            ({"types": ["Point", 1]}, "types must be a geometry type"),
            ({"format": "geojson"}, "format must be 'wkt' or 'wkb'"),
            ({"size": 0}, "size must be a number of degrees"),
            ({"size": 91}, "size must be a number of degrees"),
            ({"size": True}, "size must be a number of degrees"),
            ({"size": "1"}, "size must be a number of degrees"),
            ({"n_points": 1}, "n_points must be a number of vertices"),
            ({"n_points": (5, 3)}, "n_points must be a number of vertices"),
            ({"n_points": (2, 3, 4)}, "n_points must be a number of vertices"),
            ({"n_points": 2.5}, "n_points must be a number of vertices"),
            ({"types": "Polygon", "n_points": 2}, "A polygon has at least 3 vertices"),
            ({"types": "Polygon", "size": 0.0001}, "too small for coordinates with 6 decimals"),
            (
                {"types": "MultiLineString", "size": 0.0004},
                "too small for coordinates with 6 decimals",
            ),
            ({"region": "XX"}, "isn't the ISO 3166-1"),
            ({"null_probability": 2.0, "nullable": True}, "null_probability must be"),
        ],
    )
    def test_invalid(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            geo_field(**kwargs)

    def test_points_have_no_spacing_limit(self):
        # (points have no vertices to keep apart)
        geo_field(types=["Point", "MultiPoint"], size=1e-6)

    def test_region_of_a_table_is_rejected(self):
        with pytest.raises(TypeError, match="must be a country code"):
            geo_field(region=pb.col("country"))

    def test_exported(self):
        assert pb.geo_field is geo_field
        assert pb.GeoField is GeoField


# ---------------------------------------------------------------------------
# Generated geometries
# ---------------------------------------------------------------------------


class TestGenerateGeometry:
    def test_wkt_and_wkb_dtypes(self):
        schema = pb.Schema(a=geo_field(), b=geo_field(format="wkb"))
        df = pb.generate_dataset(schema, n=5, seed=23)
        assert df.schema["a"] == pl.String
        assert df.schema["b"] == pl.Binary
        assert all(v.startswith("POINT (") for v in df["a"])
        assert all(g.geom_type == "Point" for g in _geometries(df["b"].to_list()))

    def test_seeded(self):
        schema = pb.Schema(
            a=geo_field(types=list(GEO_TYPES)), b=geo_field(types="Polygon", region="JP")
        )
        first = pb.generate_dataset(schema, n=30, seed=7)
        assert first.equals(pb.generate_dataset(schema, n=30, seed=7))
        assert not first.equals(pb.generate_dataset(schema, n=30, seed=8))

    def test_six_decimals(self):
        df = pb.generate_dataset(pb.Schema(g=geo_field(types="Polygon")), n=50, seed=1)
        for wkt in df["g"]:
            for number in wkt.replace("(", " ").replace(")", " ").replace(",", " ").split()[1:]:
                assert len(number.partition(".")[2]) <= 6

    @pytest.mark.parametrize("geom_type", GEO_TYPES)
    @pytest.mark.parametrize(
        "size, n_points", [(None, None), (0.5, (3, 12)), (2, (2, 40)), (0.0009, (3, 8))]
    )
    def test_valid_and_simple(self, geom_type, size, n_points):
        schema = pb.Schema(g=geo_field(types=geom_type, size=size, n_points=n_points))
        df = pb.generate_dataset(schema, n=500, seed=3, country=["US", "JP", "NZ"])
        geometries = _geometries(df["g"].to_list())
        assert all(g.geom_type == geom_type for g in geometries)
        assert shapely.is_valid(geometries).all()
        assert shapely.is_simple(geometries).all()

    def test_vertices_and_parts(self):
        schema = pb.Schema(
            line=geo_field(types="LineString", n_points=(3, 6)),
            polygon=geo_field(types="Polygon", n_points=5),
            multi=geo_field(types="MultiPolygon"),
            points=geo_field(types="MultiPoint"),
        )
        df = pb.generate_dataset(schema, n=200, seed=5)
        lines = _geometries(df["line"].to_list())
        assert {int(shapely.get_num_coordinates(g)) for g in lines} <= {3, 4, 5, 6}
        polygons = _geometries(df["polygon"].to_list())
        assert {int(shapely.get_num_coordinates(g)) for g in polygons} == {6}
        multi = _geometries(df["multi"].to_list())
        assert {len(g.geoms) for g in multi} <= {2, 3, 4}
        points = _geometries(df["points"].to_list())
        assert {len(g.geoms) for g in points} <= {2, 3, 4}

    def test_size(self):
        df = pb.generate_dataset(pb.Schema(g=geo_field(types="Polygon", size=0.5)), n=200, seed=2)
        for g in _geometries(df["g"].to_list()):
            xmin, ymin, xmax, ymax = g.bounds
            assert max(xmax - xmin, ymax - ymin) <= 0.5
            assert max(xmax - xmin, ymax - ymin) > 0.1

    def test_mixed_types(self):
        types = ["Point", "LineString", "MultiPolygon"]
        df = pb.generate_dataset(pb.Schema(g=geo_field(types=types)), n=300, seed=4)
        assert {g.geom_type for g in _geometries(df["g"].to_list())} == set(types)

    def test_unique_and_nulls(self):
        schema = pb.Schema(
            g=geo_field(region=(0, 0, 0.001, 0.001), unique=True),
            h=geo_field(types="Polygon", nullable=True, null_probability=0.3, format="wkb"),
        )
        df = pb.generate_dataset(schema, n=500, seed=9)
        assert df["g"].n_unique() == 500
        assert 100 < df["h"].null_count() < 200
        assert df.schema["h"] == pl.Binary

    def test_only_nulls_keep_dtype(self):
        schema = pb.Schema(g=geo_field(format="wkb", nullable=True, null_probability=1.0))
        df = pb.generate_dataset(schema, n=3, seed=1)
        assert df.schema["g"] == pl.Binary
        assert df["g"].null_count() == 3

    def test_generator(self):
        schema = pb.Schema(g=geo_field(generator=lambda: "POLYGON ((0 0, 1 1, 1 0, 0 1, 0 0))"))
        df = pb.generate_dataset(schema, n=3, seed=1)
        validation = pb.Validate(data=df).col_vals_geo_valid(columns="g", format="wkt")
        assert _report(validation.interrogate()) == [(0, 3)]

    def test_pandas_and_dict_output(self):
        schema = pb.Schema(a=geo_field(), b=geo_field(format="wkb"))
        df = pb.generate_dataset(schema, n=4, seed=1, output="pandas")
        assert isinstance(df["b"][0], bytes)
        data = pb.generate_dataset(schema, n=4, seed=1, output="dict")
        assert data["a"][0].startswith("POINT (")


class TestGeometryRegions:
    @pytest.mark.parametrize("country", ["CA", "PT", "NZ", "JP", "CL", "NO"])
    def test_country(self, country):
        schema = pb.Schema(
            g=geo_field(types=list(GEO_TYPES), region=country, size=0.2),
            b=geo_field(types="Polygon", region=country, size=0.05, format="wkb"),
        )
        df = pb.generate_dataset(schema, n=200, seed=11)
        validation = (
            pb.Validate(data=df)
            .col_vals_geo_in_region(columns="g", region=country, format="wkt")
            .col_vals_geo_in_region(columns="b", region=country)
            .col_vals_geo_valid(columns="g", format="wkt")
            .interrogate()
        )
        assert _all_pass(validation)

    def test_several_countries_and_land(self):
        schema = pb.Schema(
            g=geo_field(types="Polygon", region=["BE", "NL", "LU"], size=0.05),
            h=geo_field(types=["Point", "LineString"], region="land"),
        )
        df = pb.generate_dataset(schema, n=300, seed=12)
        validation = (
            pb.Validate(data=df)
            .col_vals_geo_in_region(columns="g", region=["BE", "NL", "LU"], format="wkt")
            .col_vals_geo_in_region(columns="h", region="land", format="wkt")
            .interrogate()
        )
        assert _all_pass(validation)
        # (a region of several countries is drawn by their area, so each one gets some)
        regions = (
            pb.Validate(data=df)
            .col_vals_geo_in_region(columns="g", region="LU", format="wkt")
            .interrogate()
        )
        assert 0 < regions.validation_info[0].n_passed < 60

    def test_bbox(self):
        bbox = (-9.5, 38.6, -8.9, 38.9)
        schema = pb.Schema(g=geo_field(types=list(GEO_TYPES), region=bbox, size=0.05))
        df = pb.generate_dataset(schema, n=300, seed=13)
        for g in _geometries(df["g"].to_list()):
            xmin, ymin, xmax, ymax = g.bounds
            assert bbox[0] <= xmin and xmax <= bbox[2] and bbox[1] <= ymin and ymax <= bbox[3]
        validation = pb.Validate(data=df).col_vals_geo_in_region(
            columns="g", region=bbox, format="wkt"
        )
        assert _all_pass(validation.interrogate())

    def test_bbox_across_the_antimeridian(self):
        bbox = (170, -50, -170, -40)
        schema = pb.Schema(g=geo_field(types=["Point", "MultiLineString"], region=bbox, size=1))
        df = pb.generate_dataset(schema, n=300, seed=14)
        west = east = 0
        for g in _geometries(df["g"].to_list()):
            xmin, ymin, xmax, ymax = g.bounds
            assert -180 <= xmin and xmax <= 180 and -50 < ymin and ymax < -40
            # (each geometry is on one side of the antimeridian)
            assert xmin >= 170 or xmax <= -170
            west += xmax <= -170
            east += xmin >= 170
        assert west > 50 and east > 50
        validation = pb.Validate(data=df).col_vals_geo_in_region(
            columns="g", region=bbox, format="wkt"
        )
        assert _all_pass(validation.interrogate())

    def test_bbox_of_a_point(self):
        # (a point on the edge of a box is inside it)
        df = pb.generate_dataset(pb.Schema(g=geo_field(region=(5, 5, 5, 5))), n=2, seed=1)
        assert df["g"].to_list() == ["POINT (5 5)", "POINT (5 5)"]

    def test_polygon_region(self):
        region = "POLYGON ((0 0, 2 0, 2 2, 1 0.5, 0 2, 0 0))"
        schema = pb.Schema(
            g=geo_field(types=list(GEO_TYPES), region=region, size=0.2),
            h=geo_field(region=shapely.from_wkt(region)),
        )
        df = pb.generate_dataset(schema, n=300, seed=15)
        validation = (
            pb.Validate(data=df)
            .col_vals_geo_in_region(columns="g", region=region, format="wkt")
            .col_vals_geo_in_region(columns="h", region=region, format="wkt")
            .interrogate()
        )
        assert _all_pass(validation)

    def test_too_large_for_the_region(self):
        schema = pb.Schema(g=geo_field(types="Polygon", region=(0, 0, 1, 1), size=2))
        with pytest.raises(ValueError, match="couldn't place a Polygon of size=2.0"):
            pb.generate_dataset(schema, n=1, seed=1)
        schema = pb.Schema(g=geo_field(types="Polygon", region="LU", size=5))
        with pytest.raises(ValueError, match="inside region=LU"):
            pb.generate_dataset(schema, n=1, seed=1)


class TestRowLocation:
    def test_near_the_row_city(self):
        schema = pb.Schema(
            city=pb.string_field(preset="city"),
            lat=pb.float_field(preset="latitude"),
            lon=pb.float_field(preset="longitude"),
            g=geo_field(),
        )
        df = pb.generate_dataset(schema, n=200, seed=23, country="DE")
        # (the point and the coordinates are drawn in the bounds of the same city)
        for wkt, lat, lon in zip(df["g"], df["lat"], df["lon"]):
            point = shapely.from_wkt(wkt)
            assert abs(point.x - lon) < 1.5 and abs(point.y - lat) < 1.5
        validation = (
            pb.Validate(data=df)
            .col_vals_geo_in_region(columns="g", region="DE", format="wkt")
            .col_vals_geo_in_region(columns=pb.geo.point(lon="lon", lat="lat"), region="DE")
            .interrogate()
        )
        assert _all_pass(validation)

    def test_follows_the_city_without_a_city_column(self):
        df = pb.generate_dataset(pb.Schema(g=geo_field()), n=100, seed=2, country="NZ")
        validation = pb.Validate(data=df).col_vals_geo_in_region(
            columns="g", region=(165, -48, 179, -34), format="wkt"
        )
        assert _all_pass(validation.interrogate())

    def test_several_countries(self):
        schema = pb.Schema(country=pb.string_field(preset="country"), g=geo_field())
        df = pb.generate_dataset(schema, n=200, seed=3, country=["JP", "NZ"])
        nz = df.filter(pl.col("country") == "New Zealand")
        jp = df.filter(pl.col("country") == "Japan")
        assert len(nz) and len(jp)
        nz_region = (165, -48, 179, -34)
        validation = (
            pb.Validate(data=nz)
            .col_vals_geo_in_region(columns="g", region=nz_region, format="wkt")
            .interrogate()
        )
        assert _all_pass(validation)
        validation = (
            pb.Validate(data=jp)
            .col_vals_geo_in_region(columns="g", region=(122, 24, 146, 46), format="wkt")
            .interrogate()
        )
        assert _all_pass(validation)

    def test_unique_with_a_city(self):
        schema = pb.Schema(city=pb.string_field(preset="city"), g=geo_field(unique=True))
        df = pb.generate_dataset(schema, n=300, seed=4, country="CA")
        assert df["g"].n_unique() == 300


class TestFloatPresets:
    def test_latitude_and_longitude(self):
        schema = pb.Schema(
            lat=pb.float_field(preset="latitude"),
            lon=pb.float_field(preset="longitude", precision=2),
        )
        df = pb.generate_dataset(schema, n=50, seed=1, country="CA")
        assert df.schema["lat"] == pl.Float64
        assert df.schema["lon"] == pl.Float64
        assert all(41 < v < 84 for v in df["lat"])
        assert all(round(v, 2) == v for v in df["lon"])

    def test_float32(self):
        schema = pb.Schema(lat=pb.float_field(preset="latitude", dtype="Float32"))
        assert pb.generate_dataset(schema, n=3, seed=1).schema["lat"] == pl.Float32

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"preset": "altitude"}, "preset"),
            ({"preset": "latitude", "min_val": 0.0}, "can't be combined with min_val"),
            ({"preset": "longitude", "max_val": 1.0}, "can't be combined with max_val"),
            ({"preset": "latitude", "allowed": [1.0]}, "can't be combined with allowed"),
        ],
    )
    def test_invalid(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            pb.float_field(**kwargs)

    def test_generator_needs_a_locale(self):
        from pointblank.generate.generators import _generate_float

        with pytest.raises(ValueError, match="LocaleGenerator instance required"):
            _generate_float(pb.float_field(preset="latitude"), None, None)


class TestWithoutShapely:
    def test_wkt_needs_nothing(self):
        schema = pb.Schema(
            a=geo_field(types=list(GEO_TYPES)),
            b=geo_field(types="LineString", region=(0, 0, 1, 1), size=0.1),
        )
        with _no_shapely():
            df = pb.generate_dataset(schema, n=50, seed=1)
        assert shapely.is_valid(_geometries(df["a"].to_list())).all()
        assert df.equals(pb.generate_dataset(schema, n=50, seed=1))

    @pytest.mark.parametrize(
        "kwargs, reason",
        [
            ({"format": "wkb"}, 'format="wkb"'),
            ({"region": "CA"}, "a region= of countries or of a polygon"),
            ({"region": "POLYGON ((0 0, 1 0, 1 1, 0 0))"}, "a region= of countries"),
        ],
    )
    def test_needs_shapely(self, kwargs, reason):
        with _no_shapely():
            schema = pb.Schema(g=geo_field(**kwargs))
            with pytest.raises(ImportError, match=f"needs shapely 2.1.1 or later for {reason}"):
                pb.generate_dataset(schema, n=1, seed=1)


# ---------------------------------------------------------------------------
# `schema_from_tbl()` of geometry and coordinate columns
# ---------------------------------------------------------------------------


def _field(schema, name):
    return dict(schema.columns)[name]


class TestSchemaFromGeometry:
    def test_coordinates_stay_numbers(self):
        schema = pb.Schema(
            city=pb.string_field(preset="city"),
            lat=pb.float_field(preset="latitude"),
            lon=pb.float_field(preset="longitude"),
        )
        depots = pb.generate_dataset(schema, n=50, seed=23, country="CA")
        inferred = pb.schema_from_tbl(depots)
        assert isinstance(_field(inferred, "lat"), FloatField)
        assert _field(inferred, "lat").preset == "latitude"
        assert _field(inferred, "lon").preset == "longitude"
        regenerated = pb.generate_dataset(inferred, n=20, seed=1, country="CA")
        assert regenerated.schema["lat"] == pl.Float64
        validation = pb.Validate(data=regenerated).col_vals_geo_in_region(
            columns=pb.geo.point(lon="lon", lat="lat"), region="CA"
        )
        assert _all_pass(validation.interrogate())

    def test_polars_wkb(self):
        schema = pb.Schema(
            g=geo_field(
                types=["Polygon", "MultiLineString"],
                region=(-80, 43, -78, 45),
                size=0.2,
                n_points=(3, 7),
                format="wkb",
                nullable=True,
                null_probability=0.1,
            ),
            p=geo_field(format="wkb", region="PT"),
        )
        df = pb.generate_dataset(schema, n=300, seed=23)
        inferred = pb.schema_from_tbl(df)
        g = _field(inferred, "g")
        assert isinstance(g, GeoField)
        assert g.format == "wkb"
        assert g.types == ["Polygon", "MultiLineString"]
        assert g.nullable and 0.05 < g.null_probability < 0.2
        assert g.unique
        assert 0.1 <= g.size <= 0.2
        assert g.n_points[0] >= 2 and g.n_points[1] <= 7
        xmin, ymin, xmax, ymax = g.region
        assert -80 <= xmin < xmax <= -78 and 43 <= ymin < ymax <= 45
        p = _field(inferred, "p")
        assert p.types == "Point" and p.size is None and p.n_points is None

        regenerated = pb.generate_dataset(inferred, n=100, seed=1)
        assert regenerated.schema["g"] == pl.Binary
        validation = (
            pb.Validate(data=regenerated)
            .col_vals_geo_in_region(columns="g", region=g.region, na_pass=True)
            .col_vals_geo_valid(columns="g", na_pass=True)
            .col_vals_geo_type(columns="g", types=["Polygon", "MultiLineString"], na_pass=True)
            .interrogate()
        )
        assert _all_pass(validation)

    def test_small_box_is_padded(self):
        df = pl.DataFrame({"g": [shapely.to_wkb(shapely.Point(10, 50))] * 3})
        g = _field(pb.schema_from_tbl(df), "g")
        assert g.region == (9.99, 49.99, 10.01, 50.01)
        assert not g.unique
        assert len(pb.generate_dataset(pb.Schema(g=g), n=5, seed=1)) == 5

    def test_tiny_shapes_are_generated_larger(self):
        tiny = shapely.from_wkt("POLYGON ((0 0, 0.00001 0, 0.00001 0.00001, 0 0))")
        df = pl.DataFrame({"g": [shapely.to_wkb(tiny)] * 2})
        g = _field(pb.schema_from_tbl(df), "g")
        assert g.size is not None and g.size >= 3 * 2.5e-5
        pb.generate_dataset(pb.Schema(g=g), n=5, seed=1)

    def test_projected_coordinates(self):
        polygon = shapely.from_wkt(
            "POLYGON ((500000 4000000, 501000 4000000, 501000 4001000, 500000 4000000))"
        )
        df = pl.DataFrame({"g": [shapely.to_wkb(polygon)]})
        g = _field(pb.schema_from_tbl(df), "g")
        assert g.types == "Polygon" and g.region is None and g.size is None
        assert g.n_points == (3, 3)

    def test_other_binary_and_wkt_stay(self):
        df = pl.DataFrame({"blob": [b"abc", b"def"], "wkt": ["POINT (1 2)", "POINT (3 4)"]})
        inferred = pb.schema_from_tbl(df)
        assert not isinstance(_field(inferred, "blob"), GeoField)
        assert isinstance(_field(inferred, "wkt"), StringField)

    def test_without_shapely(self):
        df = pl.DataFrame({"g": [shapely.to_wkb(shapely.Point(10, 50))]})
        with _no_shapely():
            assert not isinstance(_field(pb.schema_from_tbl(df), "g"), GeoField)

    def test_pandas_shapely_objects_and_bytes(self):
        pd = pytest.importorskip("pandas")
        points = [shapely.Point(1, 2), None, shapely.Point(3, 4)]
        df = pd.DataFrame(
            {
                "objects": points,
                "wkb": [None if p is None else shapely.to_wkb(p) for p in points],
            }
        )
        inferred = pb.schema_from_tbl(df)
        for name in ("objects", "wkb"):
            field = _field(inferred, name)
            assert isinstance(field, GeoField) and field.types == "Point"
            assert field.nullable

    def test_geopandas(self):
        gpd = pytest.importorskip("geopandas")
        gdf = gpd.GeoDataFrame(
            {"id": [1, 2, 3]},
            geometry=gpd.GeoSeries.from_wkt(
                ["POINT (1 2)", "LINESTRING (0 0, 1 1, 2 1)", "POLYGON ((0 0, 1 0, 1 1, 0 0))"]
            ),
            crs=4326,
        )
        field = _field(pb.schema_from_tbl(gdf), "geometry")
        assert isinstance(field, GeoField)
        assert field.types == ["Point", "LineString", "Polygon"]
        assert field.n_points == (3, 3)
        df = pb.generate_dataset(pb.Schema(g=field), n=30, seed=1)
        assert {g.geom_type for g in _geometries(df["g"].to_list())} == {
            "Point",
            "LineString",
            "Polygon",
        }

    @pytest.mark.parametrize("kind", ["duckdb", "postgis"])
    def test_ibis_geometry(self, kind):
        table = _geometry_table(kind, ["POINT (10 50)", "POINT (11 51)", None])
        inferred = pb.schema_from_tbl(table)
        field = _field(inferred, "geom")
        assert isinstance(field, GeoField)
        assert field.types == "Point" and field.format == "wkb"
        assert field.region == (10.0, 50.0, 11.0, 51.0)
        assert field.nullable
        with _no_shapely():
            field = _field(pb.schema_from_tbl(table), "geom")
        assert isinstance(field, StringField)
        assert field.allowed == ["POINT (10 50)", "POINT (11 51)"]

    def test_pyspark_wkb(self):
        if os.environ.get("SKIP_PYSPARK_TESTS", "").lower() in ("true", "1", "yes"):
            pytest.skip("PySpark tests disabled via SKIP_PYSPARK_TESTS environment variable")
        pyspark_sql = pytest.importorskip("pyspark.sql")
        try:
            spark = (
                pyspark_sql.SparkSession.builder.master("local[1]")
                .config("spark.ui.enabled", "false")
                .getOrCreate()
            )
        except Exception as e:
            pytest.skip(f"PySpark session could not be created: {e}")
        wkb = bytearray(shapely.to_wkb(shapely.Point(1, 2)))
        sdf = spark.createDataFrame([(1, wkb), (2, None)], schema="id int, g binary")
        field = _field(pb.schema_from_tbl(sdf), "g")
        assert isinstance(field, GeoField)
        assert field.types == "Point" and field.nullable
        assert field.region == (0.99, 1.99, 1.01, 2.01)


@functools.cache
def _postgis_connection(url):
    import ibis

    con = ibis.connect(url)
    con.raw_sql("CREATE EXTENSION IF NOT EXISTS postgis").close()
    return con


def _geometry_table(kind, wkts):
    # A table with an `id` column and a `geom` column of geometries, in DuckDB or in the PostGIS
    # database at `POINTBLANK_POSTGIS_URL`
    ibis = pytest.importorskip("ibis")
    rows = ", ".join(
        f"({i}, {'NULL' if wkt is None else f'ST_GeomFromText({wkt!r})'})"
        for i, wkt in enumerate(wkts)
    )
    if kind == "duckdb":
        con = ibis.duckdb.connect()
        try:
            con.raw_sql("INSTALL spatial; LOAD spatial;")
        except Exception as e:  # pragma: no cover
            pytest.skip(f"DuckDB's spatial extension isn't available ({e})")
        con.raw_sql(f"CREATE TABLE t AS SELECT * FROM (VALUES {rows}) AS t(id, geom)")
        return con.table("t")
    url = os.environ.get("POINTBLANK_POSTGIS_URL")
    if not url:
        pytest.skip("POINTBLANK_POSTGIS_URL isn't set")
    con = _postgis_connection(url)
    name = f"geo_{uuid.uuid4().hex[:12]}"
    con.raw_sql(f"CREATE TABLE {name} (id integer, geom geometry)").close()
    con.raw_sql(f"INSERT INTO {name} (id, geom) VALUES {rows}").close()
    return con.table(name)


# ---------------------------------------------------------------------------
# The generator's helpers
# ---------------------------------------------------------------------------


class TestHelpers:
    def test_number_text(self):
        assert geo_gen._number_text(1.0) == "1"
        assert geo_gen._number_text(-0.5) == "-0.5"
        assert geo_gen._number_text(12.3456789) == "12.345679"
        assert geo_gen._number_text(geo_gen._round(-0.0000001)) == "0"

    def test_wrapped(self):
        assert geo_gen._wrapped([[[(181.0, 0.0), (182.0, 1.0)]]]) == [
            [[(-179.0, 0.0), (-178.0, 1.0)]]
        ]
        assert geo_gen._wrapped([[[(-181.0, 0.0)]]]) == [[[(179.0, 0.0)]]]
        assert geo_gen._wrapped([[[(179.0, 0.0), (181.0, 0.0)]]]) is None
        assert geo_gen._wrapped([[[(0.0, 90.0)]]]) is None
        parts = [[[(1.0, 2.0)]]]
        assert geo_gen._wrapped(parts) is parts

    def test_wkt(self):
        assert geo_gen._wkt("Point", [[[(1.0, 2.0)]]]) == "POINT (1 2)"
        assert geo_gen._wkt("MultiPoint", [[[(1.0, 2.0)]], [[(3.0, 4.0)]]]) == (
            "MULTIPOINT ((1 2), (3 4))"
        )
        ring = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.0)]
        assert geo_gen._wkt("MultiPolygon", [[ring], [ring]]) == (
            "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)), ((0 0, 1 0, 1 1, 0 0)))"
        )
