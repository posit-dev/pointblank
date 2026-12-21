"""Write the geo datasets of `load_dataset()` into `pointblank/data/`, from the code here.

Run from the repository root, after changing anything here:

    .venv/bin/python scripts/generate_geo_datasets.py

Each dataset is written as `<name>.zip` (a CSV file) and `<name>-duckdb.zip` (a DuckDB database
with a table of the same name). Points are two numeric columns, `lon` and `lat`; lines and polygons
are a `geometry` column of WKT text in the CSV, and a `GEOMETRY` column in the DuckDB table. The
CRS of each dataset is in `DATASETS` (in `pointblank/_constants.py`), since neither file holds it.

The places and the coordinates of cities are real; the polygons and lines are drawn here, so that
each fault is exactly where the docs say it is. The coordinates of a drawn geometry are rounded
before its WKT is written, and the WKT is written in full, so that the files have them exactly.
The zips have fixed times, so that the CSV zips are the same on every run.
`tests/test_geo_datasets.py` checks that the bundled CSV files are current, and that each planted
fault fails the step it's planted for.

This needs shapely and DuckDB 1.5 or later (whose core casts WKT to `GEOMETRY`).
"""

from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Callable

import duckdb
import polars as pl
import shapely

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "pointblank" / "data"

# The time of each file in the zips, so that a zip's bytes depend only on its contents
ZIP_TIME = (2026, 1, 1, 0, 0, 0)


def rounded(geometry: Any, decimals: int) -> Any:
    """The geometry with its coordinates rounded, and nothing else about it changed."""
    return shapely.transform(geometry, lambda coords: coords.round(decimals))


def wkt(geometry: Any) -> str:
    """The geometry's WKT, with its coordinates in full (shapely rounds them to 6 decimals)."""
    return shapely.to_wkt(geometry, rounding_precision=-1)


# ── Near Toronto ──────────────────────────────────────────────────────────────────────────

# The depots of a delivery company in Ontario and Québec, at the centres of their cities (to three
# decimals), and the zone that each one serves. Faults: Kingston and Sherbrooke have their
# latitude and longitude swapped, London has lost the minus sign of its longitude, Rouyn-Noranda
# is at (0, 0) (its location was missing), North Bay has a latitude of 91, Burlington was placed
# in Burlington, Vermont, Gatineau was given the Montréal zone (it's across the river from Ottawa),
# and Rouyn-Noranda's zone, Abitibi, isn't in `service_zones`.
DEPOTS = [
    ("D01", "Toronto", "Toronto", 43.653, -79.383),
    ("D02", "Mississauga", "Toronto", 43.589, -79.644),
    ("D03", "Brampton", "Toronto", 43.731, -79.762),
    ("D04", "Markham", "Toronto", 43.857, -79.337),
    ("D05", "Vaughan", "Toronto", 43.837, -79.508),
    ("D06", "Oshawa", "Central", 43.897, -78.866),
    ("D07", "Hamilton", "Hamilton-Niagara", 43.256, -79.869),
    ("D08", "Burlington", "Hamilton-Niagara", 44.476, -73.212),
    ("D09", "St. Catharines", "Hamilton-Niagara", 43.159, -79.247),
    ("D10", "Kitchener", "Waterloo", 43.452, -80.493),
    ("D11", "Waterloo", "Waterloo", 43.465, -80.522),
    ("D12", "Guelph", "Waterloo", 43.545, -80.248),
    ("D13", "London", "Southwest", 42.984, 81.246),
    ("D14", "Sarnia", "Southwest", 42.975, -82.404),
    ("D15", "Windsor", "Southwest", 42.317, -83.036),
    ("D16", "Barrie", "Central", 44.389, -79.690),
    ("D17", "Peterborough", "Central", 44.304, -78.320),
    ("D18", "Kingston", "Kingston", -76.486, 44.231),
    ("D19", "Belleville", "Kingston", 44.162, -77.383),
    ("D20", "Ottawa", "Ottawa", 45.421, -75.697),
    ("D21", "Oakville", "Toronto", 43.467, -79.687),
    ("D22", "North Bay", "Central", 91.309, -79.461),
    ("D23", "Cambridge", "Waterloo", 43.360, -80.312),
    ("D24", "Ajax", "Central", 43.851, -79.020),
    ("D25", "Montréal", "Montréal", 45.502, -73.567),
    ("D26", "Laval", "Montréal", 45.606, -73.712),
    ("D27", "Longueuil", "Montréal", 45.531, -73.518),
    ("D28", "Terrebonne", "Montréal", 45.700, -73.647),
    ("D29", "Saint-Jérôme", "Montréal", 45.780, -74.003),
    ("D30", "Saint-Jean-sur-Richelieu", "Montréal", 45.307, -73.262),
    ("D31", "Gatineau", "Montréal", 45.477, -75.701),
    ("D32", "Québec", "Québec", 46.813, -71.208),
    ("D33", "Lévis", "Québec", 46.803, -71.178),
    ("D34", "Trois-Rivières", "Mauricie", 46.343, -72.543),
    ("D35", "Drummondville", "Estrie", 45.884, -72.484),
    ("D36", "Sherbrooke", "Estrie", -71.893, 45.404),
    ("D37", "Granby", "Estrie", 45.400, -72.733),
    ("D38", "Saguenay", "Saguenay", 48.428, -71.068),
    ("D39", "Brossard", "Montréal", 45.458, -73.466),
    ("D40", "Rouyn-Noranda", "Abitibi", 0.0, 0.0),
]


def depots() -> pl.DataFrame:
    return pl.DataFrame(
        DEPOTS,
        schema={
            "depot": pl.String,
            "city": pl.String,
            "zone": pl.String,
            "lat": pl.Float64,
            "lon": pl.Float64,
        },
        orient="row",
    )


def area_around(lon: float, lat: float, radius: float) -> Any:
    """A polygon of 16 sides around a point (wound clockwise, as GEOS buffers are)."""
    return shapely.Point(lon, lat).buffer(radius, quad_segs=4)


def service_zones() -> pl.DataFrame:
    """The zones that the depots serve, in WGS 84.

    Most are drawn around a city, and go clockwise. Faults: the Kingston zone's outline crosses
    itself (a bow tie), the Mauricie zone is empty, the Estrie zone is a `GeometryCollection` of a
    polygon and a stray line, and the Saguenay zone was only roughed in as a triangle. Those three
    zones that aren't valid polygons (Kingston, Mauricie and Estrie) can't be used as a region, so
    the depots in them are outside every zone. The Southwest and Saguenay zones go
    counterclockwise, and the rest go clockwise.
    """
    zones = [
        ("Toronto", area_around(-79.45, 43.75, 0.6)),
        ("Hamilton-Niagara", area_around(-79.55, 43.2, 0.4)),
        ("Waterloo", area_around(-80.4, 43.5, 0.3)),
        (
            "Southwest",
            shapely.Polygon(
                [(-83.3, 42.1), (-81.0, 42.6), (-81.0, 43.2), (-82.6, 43.2), (-83.3, 42.5)]
            ),
        ),
        ("Central", area_around(-79.0, 44.35, 0.8)),
        (
            "Kingston",
            shapely.Polygon([(-77.6, 44.0), (-76.3, 44.4), (-76.3, 44.0), (-77.6, 44.4)]),
        ),
        ("Ottawa", area_around(-75.4, 45.3, 0.7)),
        ("Montréal", area_around(-73.6, 45.6, 0.5)),
        ("Mauricie", shapely.Polygon()),
        ("Québec", area_around(-71.2, 46.8, 0.3)),
        (
            "Estrie",
            shapely.GeometryCollection(
                [area_around(-72.3, 45.5, 0.6), shapely.LineString([(-72.3, 45.5), (-71.5, 45.3)])]
            ),
        ),
        ("Saguenay", shapely.Polygon([(-71.4, 48.2), (-70.7, 48.2), (-71.05, 48.7)])),
    ]
    return pl.DataFrame(
        {
            "zone": [zone for zone, _ in zones],
            "geometry": [wkt(rounded(geometry, 6)) for _, geometry in zones],
        }
    )


def toronto_roads() -> pl.DataFrame:
    """Roads of downtown Toronto, in UTM zone 17N (EPSG:32617), in metres.

    King St runs east to King St E, with Queen St to the north of it, and Bay St, Yonge St, Church
    St and Jarvis St run north from them; Sherbourne St runs south from King St E, under the
    Gardiner Expressway (`layer=1`, a bridge). Faults: Yonge St stops 30 cm short of King St (an
    undershoot), Sherbourne St runs 20 cm past King St E (an overshoot), Church St and Queen St
    cross with no vertex on either, Bay St crosses Queen St at one of Queen St's vertices but none
    of its own, and Jarvis St ends on King St E where King St E has no vertex (a T-junction that a
    route can't turn at). The Gardiner Expressway crosses Sherbourne St with no vertex, as a bridge
    does, so it's left out with `pre=`.
    """
    roads = [
        ("King St", 0, [(625_000, 4_832_000), (627_000, 4_832_000), (628_500, 4_832_000),
                        (630_000, 4_832_000)]),
        ("King St E", 0, [(630_000, 4_832_000), (632_500, 4_832_000), (633_000, 4_832_000)]),
        ("Queen St", 0, [(626_000, 4_833_000), (627_000, 4_833_000), (627_800, 4_833_000),
                         (630_000, 4_833_000)]),
        ("Bay St", 0, [(627_000, 4_832_000), (627_000, 4_834_000)]),
        ("Yonge St", 0, [(627_800, 4_832_000.3), (627_800, 4_833_000), (627_800, 4_834_000)]),
        ("Church St", 0, [(628_500, 4_832_000), (628_500, 4_834_000)]),
        ("Jarvis St", 0, [(631_500, 4_834_000), (631_500, 4_832_000)]),
        ("Sherbourne St", 0, [(632_500, 4_830_500), (632_500, 4_832_000),
                              (632_500, 4_832_000.2)]),
        ("Gardiner Expy", 1, [(625_000, 4_831_200), (633_000, 4_831_200)]),
    ]  # fmt: skip
    return pl.DataFrame(
        {
            "road": [road for road, _, _ in roads],
            "layer": [layer for _, layer, _ in roads],
            "geometry": [wkt(rounded(shapely.LineString(c), 2)) for _, _, c in roads],
        }
    )


def toronto_districts() -> pl.DataFrame:
    """The delivery districts that the routes are planned by, in UTM zone 17N (EPSG:32617).

    They should tile the city, with each street in one district. Faults: the Centre district was
    redrawn 200 m into the East district, the boundary between the North and North-East districts
    was digitized twice and is 2 cm off (North-East runs 2 cm into North), the North-West district
    was loaded twice, and the Waterfront district stops 30 cm short of the West district, which
    leaves a gap between them.
    """
    districts = [
        ("West", shapely.box(620_000, 4_830_000, 625_000, 4_835_000)),
        ("Centre", shapely.box(625_000, 4_830_000, 630_200, 4_835_000)),
        ("East", shapely.box(630_000, 4_830_000, 635_000, 4_835_000)),
        ("North-West", shapely.box(620_000, 4_835_000, 625_000, 4_840_000)),
        ("North", shapely.box(625_000, 4_835_000, 630_000, 4_840_000)),
        ("North-East", shapely.box(629_999.98, 4_835_000, 635_000, 4_840_000)),
        ("North-West", shapely.box(620_000, 4_835_000, 625_000, 4_840_000)),
        ("Waterfront", shapely.box(620_000, 4_827_000, 625_000, 4_829_999.7)),
    ]
    return pl.DataFrame(
        {
            "district": [district for district, _ in districts],
            "geometry": [wkt(rounded(geometry, 2)) for _, geometry in districts],
        }
    )


# ── All of them ───────────────────────────────────────────────────────────────────────────

# Each dataset's frame, and whether it has a `geometry` column of WKT (rather than `lon` and `lat`)
DATASETS: dict[str, tuple[Callable[[], pl.DataFrame], bool]] = {
    "depots": (depots, False),
    "service_zones": (service_zones, True),
    "toronto_roads": (toronto_roads, True),
    "toronto_districts": (toronto_districts, True),
}


def csv_text(name: str) -> str:
    """The dataset's CSV file."""
    make, _ = DATASETS[name]
    return make().write_csv()


def zipped(filename: str, content: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        info = zipfile.ZipInfo(filename, date_time=ZIP_TIME)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        zf.writestr(info, content)
    return buffer.getvalue()


def duckdb_file(name: str) -> bytes:
    """The dataset's DuckDB database, with its WKT as a `GEOMETRY` column."""
    make, has_wkt = DATASETS[name]
    frame = make()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{name}.ddb"
        con = duckdb.connect(str(path))
        try:
            con.register("frame", frame.to_arrow())
            con.execute(f'CREATE TABLE "{name}" AS SELECT * FROM frame')
            con.unregister("frame")
            if has_wkt:
                con.execute(f'ALTER TABLE "{name}" ALTER geometry TYPE GEOMETRY')
            con.execute("CHECKPOINT")
        finally:
            con.close()
        return path.read_bytes()


def main() -> None:
    for name in DATASETS:
        for filename, content in [
            (f"{name}.zip", zipped(f"{name}.csv", csv_text(name).encode("utf-8"))),
            (f"{name}-duckdb.zip", zipped(f"{name}.ddb", duckdb_file(name))),
        ]:
            path = OUT / filename
            path.write_bytes(content)
            print(f"wrote {path.relative_to(ROOT)} ({len(content) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
