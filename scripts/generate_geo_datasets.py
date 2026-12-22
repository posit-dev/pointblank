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
import math
import tempfile
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import duckdb
import numpy as np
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


# ── Further Afield ────────────────────────────────────────────────────────────────────────

# Weather stations on every continent and on islands, at their towns (to three decimals), with
# their elevations (approximate). Faults: Ouagadougou has its latitude and longitude swapped (which
# puts it in Gabon), Lima has lost the minus sign of its latitude (which puts it in the Caribbean),
# Atlanta was given `GE` (Georgia, the US state, rather than the country), Aberdeen was given `UK`
# (which isn't an ISO code) for `GB`, Kiruna has no code, Accra is at (0, 0), Alert has a latitude
# of 92.501 (for 82.501), Hobart's longitude is 149.327 (for 147.327), which puts it at sea, Darwin
# Airport was given the coordinates of the Darwin station in town, Windhoek's coordinates were
# rounded to a decimal, and Rapa Nui (Easter Island) is 3,700 km from the next station.
STATIONS = [
    # Europe
    ("Reykjavík", "IS", 52, 64.147, -21.943),
    ("Akureyri", "IS", 23, 65.683, -18.091),
    ("Longyearbyen", "SJ", 28, 78.223, 15.647),
    ("Ny-Ålesund", "SJ", 8, 78.925, 11.922),
    ("Tromsø", "NO", 10, 69.649, 18.956),
    ("Bodø", "NO", 13, 67.280, 14.405),
    ("Trondheim", "NO", 127, 63.430, 10.395),
    ("Bergen", "NO", 12, 60.391, 5.322),
    ("Oslo", "NO", 94, 59.913, 10.752),
    ("Kiruna", None, 452, 67.856, 20.225),
    ("Stockholm", "SE", 44, 59.329, 18.069),
    ("Helsinki", "FI", 51, 60.170, 24.938),
    ("Copenhagen", "DK", 9, 55.676, 12.568),
    ("Aberdeen", "UK", 65, 57.149, -2.094),
    ("Edinburgh", "GB", 47, 55.953, -3.189),
    ("Belfast", "GB", 63, 54.597, -5.930),
    ("Dublin", "IE", 20, 53.349, -6.260),
    ("London", "GB", 35, 51.507, -0.128),
    ("Amsterdam", "NL", -2, 52.370, 4.895),
    ("Brussels", "BE", 76, 50.850, 4.352),
    ("Paris", "FR", 35, 48.857, 2.352),
    ("Bordeaux", "FR", 47, 44.838, -0.579),
    ("Lyon", "FR", 200, 45.764, 4.836),
    ("Marseille", "FR", 12, 43.297, 5.370),
    ("Hamburg", "DE", 16, 53.551, 9.994),
    ("Berlin", "DE", 34, 52.520, 13.405),
    ("Frankfurt", "DE", 112, 50.110, 8.682),
    ("Munich", "DE", 520, 48.135, 11.582),
    ("Zürich", "CH", 408, 47.377, 8.541),
    ("Vienna", "AT", 190, 48.208, 16.373),
    ("Prague", "CZ", 235, 50.075, 14.438),
    ("Warsaw", "PL", 100, 52.230, 21.012),
    ("Budapest", "HU", 102, 47.498, 19.040),
    ("Bucharest", "RO", 70, 44.427, 26.103),
    ("Sofia", "BG", 550, 42.698, 23.322),
    ("Athens", "GR", 70, 37.984, 23.728),
    ("Rome", "IT", 21, 41.903, 12.496),
    ("Milan", "IT", 120, 45.464, 9.190),
    ("Madrid", "ES", 667, 40.417, -3.704),
    ("Barcelona", "ES", 12, 41.385, 2.173),
    ("Seville", "ES", 7, 37.389, -5.984),
    ("Lisbon", "PT", 50, 38.722, -9.139),
    ("Porto", "PT", 104, 41.150, -8.611),
    ("Funchal", "PT", 58, 32.650, -16.909),
    ("Las Palmas", "ES", 8, 28.124, -15.430),
    ("Ponta Delgada", "PT", 20, 37.741, -25.668),
    ("Horta", "PT", 40, 38.536, -28.626),
    ("Kyiv", "UA", 179, 50.450, 30.524),
    ("Vilnius", "LT", 112, 54.687, 25.280),
    ("Riga", "LV", 6, 56.950, 24.105),
    ("Tallinn", "EE", 9, 59.437, 24.754),
    ("St Petersburg", "RU", 3, 59.939, 30.316),
    ("Moscow", "RU", 156, 55.756, 37.617),
    ("Murmansk", "RU", 51, 68.970, 33.075),
    ("Istanbul", "TR", 39, 41.008, 28.978),
    ("Ankara", "TR", 938, 39.933, 32.860),
    # Africa
    ("Cairo", "EG", 23, 30.044, 31.236),
    ("Aswan", "EG", 194, 24.089, 32.899),
    ("Tripoli", "LY", 81, 32.887, 13.191),
    ("Tunis", "TN", 4, 36.806, 10.181),
    ("Algiers", "DZ", 25, 36.754, 3.059),
    ("Tamanrasset", "DZ", 1320, 22.785, 5.523),
    ("Casablanca", "MA", 50, 33.573, -7.590),
    ("Marrakesh", "MA", 466, 31.629, -7.981),
    ("Dakar", "SN", 22, 14.716, -17.467),
    ("Praia", "CV", 27, 14.933, -23.513),
    ("Bamako", "ML", 350, 12.639, -8.003),
    ("Ouagadougou", "BF", 305, -1.520, 12.371),
    ("Niamey", "NE", 207, 13.512, 2.113),
    ("Agadez", "NE", 520, 16.974, 7.991),
    ("Accra", "GH", 61, 0.0, 0.0),
    ("Abidjan", "CI", 18, 5.360, -4.008),
    ("Lagos", "NG", 41, 6.524, 3.379),
    ("Kano", "NG", 488, 12.002, 8.592),
    ("N'Djamena", "TD", 298, 12.134, 15.056),
    ("Khartoum", "SD", 381, 15.501, 32.560),
    ("Addis Ababa", "ET", 2355, 9.025, 38.747),
    ("Djibouti", "DJ", 14, 11.589, 43.145),
    ("Mogadishu", "SO", 9, 2.046, 45.318),
    ("Nairobi", "KE", 1795, -1.286, 36.817),
    ("Mombasa", "KE", 50, -4.043, 39.668),
    ("Kampala", "UG", 1190, 0.347, 32.583),
    ("Kigali", "RW", 1567, -1.944, 30.062),
    ("Dar es Salaam", "TZ", 45, -6.792, 39.208),
    ("Libreville", "GA", 13, 0.416, 9.467),
    ("Douala", "CM", 13, 4.051, 9.768),
    ("Kinshasa", "CD", 240, -4.441, 15.266),
    ("Luanda", "AO", 74, -8.839, 13.289),
    ("Lubumbashi", "CD", 1208, -11.661, 27.479),
    ("Lusaka", "ZM", 1279, -15.387, 28.323),
    ("Harare", "ZW", 1490, -17.825, 31.034),
    ("Maputo", "MZ", 47, -25.966, 32.573),
    ("Windhoek", "NA", 1655, -22.6, 17.1),
    ("Gaborone", "BW", 1010, -24.653, 25.906),
    ("Johannesburg", "ZA", 1753, -26.204, 28.047),
    ("Durban", "ZA", 8, -29.858, 31.022),
    ("Gqeberha", "ZA", 60, -33.961, 25.615),
    ("Cape Town", "ZA", 25, -33.925, 18.424),
    ("Antananarivo", "MG", 1280, -18.879, 47.508),
    ("Toamasina", "MG", 6, -18.149, 49.402),
    ("Port Louis", "MU", 5, -20.161, 57.499),
    # Asia
    ("Riyadh", "SA", 612, 24.713, 46.675),
    ("Jeddah", "SA", 12, 21.486, 39.193),
    ("Muscat", "OM", 15, 23.588, 58.383),
    ("Dubai", "AE", 5, 25.205, 55.271),
    ("Doha", "QA", 10, 25.286, 51.531),
    ("Baghdad", "IQ", 34, 33.315, 44.366),
    ("Tehran", "IR", 1189, 35.689, 51.389),
    ("Mashhad", "IR", 995, 36.297, 59.606),
    ("Kabul", "AF", 1791, 34.555, 69.207),
    ("Karachi", "PK", 10, 24.861, 67.010),
    ("Lahore", "PK", 217, 31.549, 74.344),
    ("Tashkent", "UZ", 455, 41.299, 69.240),
    ("Almaty", "KZ", 800, 43.238, 76.946),
    ("Astana", "KZ", 347, 51.169, 71.449),
    ("Omsk", "RU", 87, 54.989, 73.369),
    ("Novosibirsk", "RU", 150, 55.008, 82.936),
    ("Delhi", "IN", 216, 28.614, 77.209),
    ("Mumbai", "IN", 14, 19.076, 72.878),
    ("Bengaluru", "IN", 920, 12.972, 77.594),
    ("Chennai", "IN", 7, 13.083, 80.271),
    ("Kolkata", "IN", 9, 22.573, 88.364),
    ("Colombo", "LK", 5, 6.927, 79.861),
    ("Malé", "MV", 2, 4.175, 73.509),
    ("Kathmandu", "NP", 1400, 27.717, 85.324),
    ("Lhasa", "CN", 3656, 29.652, 91.172),
    ("Dhaka", "BD", 4, 23.811, 90.413),
    ("Yangon", "MM", 23, 16.840, 96.173),
    ("Bangkok", "TH", 2, 13.756, 100.502),
    ("Hanoi", "VN", 15, 21.028, 105.854),
    ("Ho Chi Minh City", "VN", 19, 10.823, 106.630),
    ("Kuala Lumpur", "MY", 56, 3.139, 101.687),
    ("Singapore", "SG", 15, 1.352, 103.820),
    ("Jakarta", "ID", 8, -6.209, 106.846),
    ("Surabaya", "ID", 5, -7.257, 112.752),
    ("Makassar", "ID", 10, -5.148, 119.433),
    ("Jayapura", "ID", 300, -2.533, 140.718),
    ("Manila", "PH", 13, 14.600, 120.984),
    ("Davao", "PH", 22, 7.191, 125.455),
    ("Hong Kong", "HK", 32, 22.319, 114.169),
    ("Taipei", "TW", 9, 25.033, 121.565),
    ("Kunming", "CN", 1892, 25.039, 102.718),
    ("Chengdu", "CN", 500, 30.573, 104.066),
    ("Guangzhou", "CN", 21, 23.129, 113.264),
    ("Shanghai", "CN", 4, 31.230, 121.474),
    ("Beijing", "CN", 44, 39.904, 116.407),
    ("Tianjin", "CN", 5, 39.084, 117.201),
    ("Harbin", "CN", 150, 45.803, 126.535),
    ("Ulaanbaatar", "MN", 1350, 47.886, 106.906),
    ("Irkutsk", "RU", 440, 52.287, 104.305),
    ("Seoul", "KR", 38, 37.567, 126.978),
    ("Busan", "KR", 10, 35.180, 129.076),
    ("Naha", "JP", 7, 26.212, 127.681),
    ("Osaka", "JP", 12, 34.694, 135.502),
    ("Tokyo", "JP", 40, 35.676, 139.650),
    ("Sapporo", "JP", 29, 43.062, 141.354),
    ("Vladivostok", "RU", 8, 43.116, 131.882),
    ("Khabarovsk", "RU", 72, 48.480, 135.072),
    ("Yakutsk", "RU", 100, 62.035, 129.676),
    ("Tiksi", "RU", 8, 71.637, 128.867),
    ("Magadan", "RU", 118, 59.568, 150.808),
    ("Okhotsk", "RU", 6, 59.361, 143.243),
    ("Petropavlovsk-Kamchatsky", "RU", 30, 53.024, 158.643),
    ("Klyuchi", "RU", 30, 56.318, 160.848),
    ("Anadyr", "RU", 62, 64.734, 177.515),
    ("Pevek", "RU", 8, 69.700, 170.313),
    # Oceania
    ("Darwin", "AU", 30, -12.463, 130.842),
    ("Darwin Airport", "AU", 30, -12.463, 130.842),
    ("Tennant Creek", "AU", 376, -19.646, 134.191),
    ("Alice Springs", "AU", 545, -23.698, 133.881),
    ("Broome", "AU", 15, -17.962, 122.236),
    ("Port Hedland", "AU", 6, -20.311, 118.606),
    ("Geraldton", "AU", 33, -28.774, 114.615),
    ("Perth", "AU", 31, -31.951, 115.861),
    ("Adelaide", "AU", 50, -34.928, 138.600),
    ("Melbourne", "AU", 31, -37.814, 144.963),
    ("Launceston", "AU", 166, -41.437, 147.139),
    ("Hobart", "AU", 51, -42.882, 149.327),
    ("Canberra", "AU", 578, -35.282, 149.129),
    ("Sydney", "AU", 3, -33.869, 151.209),
    ("Brisbane", "AU", 27, -27.470, 153.026),
    ("Cairns", "AU", 5, -16.919, 145.778),
    ("Port Moresby", "PG", 35, -9.443, 147.180),
    ("Port Vila", "VU", 10, -17.734, 168.322),
    ("Nouméa", "NC", 10, -22.276, 166.458),
    ("Nadi", "FJ", 18, -17.803, 177.417),
    ("Suva", "FJ", 6, -18.141, 178.441),
    ("Nukuʻalofa", "TO", 3, -21.139, -175.204),
    ("Apia", "WS", 2, -13.833, -171.761),
    ("Pago Pago", "AS", 5, -14.276, -170.702),
    ("Papeete", "PF", 2, -17.535, -149.569),
    ("Bora Bora", "PF", 5, -16.501, -151.741),
    ("Auckland", "NZ", 26, -36.849, 174.763),
    ("Wellington", "NZ", 14, -41.287, 174.776),
    ("Christchurch", "NZ", 6, -43.532, 172.637),
    ("Dunedin", "NZ", 30, -45.879, 170.503),
    ("Līhuʻe", "US", 63, 21.979, -159.371),
    ("Honolulu", "US", 6, 21.307, -157.858),
    ("Kahului", "US", 4, 20.889, -156.473),
    ("Hilo", "US", 11, 19.724, -155.087),
    ("Rapa Nui", "CL", 69, -27.154, -109.433),
    # North America
    ("Utqiaġvik", "US", 3, 71.291, -156.789),
    ("Deadhorse", "US", 20, 70.205, -148.512),
    ("Fairbanks", "US", 136, 64.838, -147.716),
    ("Anchorage", "US", 31, 61.218, -149.900),
    ("Nome", "US", 7, 64.501, -165.406),
    ("Bethel", "US", 31, 60.792, -161.756),
    ("Juneau", "US", 17, 58.302, -134.420),
    ("Whitehorse", "CA", 670, 60.721, -135.057),
    ("Inuvik", "CA", 15, 68.360, -133.723),
    ("Yellowknife", "CA", 206, 62.454, -114.372),
    ("Edmonton", "CA", 645, 53.546, -113.494),
    ("Vancouver", "CA", 70, 49.283, -123.121),
    ("Seattle", "US", 53, 47.606, -122.332),
    ("San Francisco", "US", 16, 37.775, -122.419),
    ("Los Angeles", "US", 89, 34.052, -118.244),
    ("Phoenix", "US", 331, 33.448, -112.074),
    ("Salt Lake City", "US", 1288, 40.761, -111.891),
    ("Denver", "US", 1609, 39.739, -104.990),
    ("Winnipeg", "CA", 239, 49.895, -97.138),
    ("Churchill", "CA", 29, 58.768, -94.165),
    ("Minneapolis", "US", 264, 44.978, -93.265),
    ("Chicago", "US", 181, 41.878, -87.630),
    ("Dallas", "US", 131, 32.777, -96.797),
    ("Houston", "US", 15, 29.760, -95.369),
    ("New Orleans", "US", 2, 29.951, -90.072),
    ("Atlanta", "GE", 320, 33.749, -84.388),
    ("Miami", "US", 2, 25.762, -80.192),
    ("Washington", "US", 22, 38.907, -77.037),
    ("New York", "US", 10, 40.713, -74.006),
    ("Boston", "US", 43, 42.360, -71.059),
    ("Toronto", "CA", 76, 43.653, -79.383),
    ("Montréal", "CA", 36, 45.502, -73.567),
    ("Halifax", "CA", 145, 44.649, -63.575),
    ("Gander", "CA", 151, 48.955, -54.609),
    ("St. John's", "CA", 140, 47.562, -52.713),
    ("Kuujjuaq", "CA", 39, 58.107, -68.399),
    ("Iqaluit", "CA", 34, 63.749, -68.517),
    ("Alert", "CA", 30, 92.501, -62.348),
    ("Qaanaaq", "GL", 16, 77.467, -69.230),
    ("Pituffik", "GL", 77, 76.531, -68.703),
    ("Ilulissat", "GL", 29, 69.221, -51.098),
    ("Kangerlussuaq", "GL", 50, 67.009, -50.689),
    ("Nuuk", "GL", 70, 64.181, -51.694),
    ("Monterrey", "MX", 540, 25.686, -100.316),
    ("Guadalajara", "MX", 1566, 20.677, -103.347),
    ("Mexico City", "MX", 2240, 19.433, -99.133),
    ("Mérida", "MX", 10, 20.967, -89.592),
    ("Havana", "CU", 59, 23.113, -82.366),
    ("Kingston", "JM", 9, 17.971, -76.792),
    ("Santo Domingo", "DO", 14, 18.486, -69.931),
    ("San Juan", "PR", 8, 18.466, -66.106),
    ("Guatemala City", "GT", 1500, 14.634, -90.507),
    ("San José", "CR", 1170, 9.928, -84.091),
    ("Panama City", "PA", 2, 8.982, -79.520),
    # South America
    ("Caracas", "VE", 900, 10.481, -66.904),
    ("Bogotá", "CO", 2640, 4.711, -74.072),
    ("Medellín", "CO", 1495, 6.244, -75.581),
    ("Quito", "EC", 2850, -0.180, -78.468),
    ("Guayaquil", "EC", 4, -2.170, -79.922),
    ("Lima", "PE", 154, 12.046, -77.043),
    ("Cusco", "PE", 3399, -13.532, -71.967),
    ("La Paz", "BO", 3640, -16.490, -68.119),
    ("Santa Cruz", "BO", 416, -17.784, -63.181),
    ("Asunción", "PY", 43, -25.264, -57.576),
    ("Manaus", "BR", 92, -3.119, -60.022),
    ("Porto Velho", "BR", 85, -8.761, -63.904),
    ("Belém", "BR", 10, -1.456, -48.490),
    ("São Luís", "BR", 24, -2.530, -44.303),
    ("Fortaleza", "BR", 21, -3.732, -38.527),
    ("Recife", "BR", 4, -8.048, -34.877),
    ("Salvador", "BR", 8, -12.977, -38.501),
    ("Brasília", "BR", 1172, -15.794, -47.882),
    ("Rio de Janeiro", "BR", 5, -22.907, -43.173),
    ("São Paulo", "BR", 760, -23.551, -46.633),
    ("Porto Alegre", "BR", 10, -30.035, -51.218),
    ("Montevideo", "UY", 43, -34.901, -56.165),
    ("Buenos Aires", "AR", 25, -34.604, -58.382),
    ("Córdoba", "AR", 390, -31.420, -64.189),
    ("Mendoza", "AR", 746, -32.890, -68.846),
    ("Antofagasta", "CL", 40, -23.651, -70.398),
    ("Santiago", "CL", 570, -33.449, -70.669),
    ("Puerto Montt", "CL", 10, -41.469, -72.942),
    ("Bariloche", "AR", 893, -41.134, -71.310),
    ("Comodoro Rivadavia", "AR", 61, -45.864, -67.497),
    ("Río Gallegos", "AR", 20, -51.623, -69.216),
    ("Punta Arenas", "CL", 34, -53.164, -70.917),
    ("Ushuaia", "AR", 23, -54.801, -68.303),
    ("Stanley", "FK", 10, -51.692, -57.858),
    ("Mount Pleasant", "FK", 74, -51.823, -58.447),
    # Antarctica
    ("Bellingshausen", "AQ", 15, -62.200, -58.962),
    ("Esperanza", "AQ", 25, -63.397, -56.998),
    ("Palmer", "AQ", 8, -64.774, -64.053),
    ("Rothera", "AQ", 16, -67.568, -68.124),
    ("Progress", "AQ", 15, -69.379, 76.388),
    ("Zhongshan", "AQ", 18, -69.373, 76.372),
    ("McMurdo", "AQ", 10, -77.846, 166.676),
    ("Scott Base", "AQ", 20, -77.849, 166.768),
]


def weather_stations() -> pl.DataFrame:
    return pl.DataFrame(
        [(f"WS{i:03d}", *station) for i, station in enumerate(STATIONS, start=1)],
        schema={
            "station": pl.String,
            "name": pl.String,
            "country": pl.String,
            "elevation_m": pl.Int64,
            "lat": pl.Float64,
            "lon": pl.Float64,
        },
        orient="row",
    )


# The Earth's mean radius, in km
EARTH_RADIUS = 6371.0


def unit_vector(lat: float, lon: float) -> np.ndarray:
    la, lo = math.radians(lat), math.radians(lon)
    return np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])


def great_circle_point(p: tuple, q: tuple, fraction: float) -> tuple[float, float]:
    """The point a fraction of the way from `p` to `q` (each a latitude and a longitude)."""
    u, v = unit_vector(*p), unit_vector(*q)
    angle = math.acos(max(-1.0, min(1.0, float(u @ v))))
    w = (math.sin((1 - fraction) * angle) * u + math.sin(fraction * angle) * v) / math.sin(angle)
    return math.degrees(math.asin(w[2])), math.degrees(math.atan2(w[1], w[0]))


def great_circle_km(p: tuple, q: tuple) -> float:
    return EARTH_RADIUS * math.acos(max(-1.0, min(1.0, float(unit_vector(*p) @ unit_vector(*q)))))


# The voyages of three ships across the Pacific: the ports (and the waypoints between them) that
# each one calls at, its speed in knots, and when it leaves. The ports are real, and the routes
# are great circles between them, with a ping every 20 minutes and a stay of 10 hours in each port
# between the first and the last.
VOYAGES = {
    "Aroha": (
        [
            ("Auckland", -36.843, 174.767),
            ("Suva", -18.135, 178.425),
            ("Honolulu", 21.307, -157.866),
            (None, 48.495, -124.733),  # the entrance to the Strait of Juan de Fuca
            ("Vancouver", 49.290, -123.111),
        ],
        18,
        datetime(2026, 3, 2, 6, 0),
    ),
    "Kaiyo Maru": (
        [("Yokohama", 35.447, 139.648), ("Long Beach", 33.754, -118.216)],
        21,
        datetime(2026, 3, 3, 18, 0),
    ),
    "Coral Star": (
        [
            ("Sydney", -33.858, 151.211),
            ("Nouméa", -22.273, 166.440),
            ("Suva", -18.135, 178.425),
            ("Apia", -13.828, -171.763),
        ],
        16,
        datetime(2026, 3, 4, 0, 0),
    ),
}

PING_MINUTES = 20
PORT_HOURS = 10


def voyage_pings(stops: list, knots: float, start: datetime) -> list[tuple[datetime, float, float]]:
    """The time and the place of each ping of a voyage, with longitudes in [-180, 180)."""
    step = knots * 1.852 * PING_MINUTES / 60
    pings = []
    time = start
    legs: list[list[tuple]] = [[stops[0]]]
    for stop in stops[1:]:
        legs[-1].append(stop)
        if stop[0] is not None and stop is not stops[-1]:
            legs.append([stop])
    for n, leg in enumerate(legs):
        points = [(lat, lon) for _, lat, lon in leg]
        lengths = [great_circle_km(p, q) for p, q in zip(points, points[1:])]
        travelled = 0.0
        while travelled < sum(lengths):
            i, along = 0, travelled
            while along > lengths[i]:
                along -= lengths[i]
                i += 1
            pings.append((time, *great_circle_point(points[i], points[i + 1], along / lengths[i])))
            time += timedelta(minutes=PING_MINUTES)
            travelled += step
        # In port (and at the end of the voyage), the pings are at the port
        stay = PORT_HOURS * 60 // PING_MINUTES if n < len(legs) - 1 else 1
        for _ in range(stay):
            pings.append((time, *points[-1]))
            time += timedelta(minutes=PING_MINUTES)
    return [(t, round(lat, 4), round((lon + 180) % 360 - 180, 4)) for t, lat, lon in pings]


def pacific_tracks() -> pl.DataFrame:
    """The pings of three ships crossing the Pacific, in WGS 84 (times in UTC).

    Each ship crosses the antimeridian, where its longitude goes from 180 to -180. Faults: the
    Aroha has a bad fix (its 400th ping, between Suva and Honolulu, is 0.5° north of its track),
    the Kaiyo Maru has a ping time-stamped 50 minutes late (its 500th) and a ping with its
    longitude in [0, 360) rather than [-180, 180) (its first past the antimeridian), and the Coral
    Star has two pings at the time of its 100th, 2 km apart (as from two receivers).
    """
    rows = []
    for vessel, (stops, knots, start) in VOYAGES.items():
        pings = voyage_pings(stops, knots, start)
        if vessel == "Aroha":
            time, lat, lon = pings[399]
            pings[399] = (time, lat + 0.5, lon)
        elif vessel == "Kaiyo Maru":
            time, lat, lon = pings[499]
            pings[499] = (time + timedelta(minutes=50), lat, lon)
            k = next(k for k, (_, _, lon) in enumerate(pings) if lon < 0)
            time, lat, lon = pings[k]
            pings[k] = (time, lat, round(lon + 360, 4))
        elif vessel == "Coral Star":
            time, lat, lon = pings[99]
            pings.insert(100, (time, round(lat + 0.018, 4), lon))
        rows += [(vessel, *ping) for ping in pings]
    return pl.DataFrame(
        rows,
        schema={
            "vessel": pl.String,
            "time": pl.Datetime("us"),
            "lat": pl.Float64,
            "lon": pl.Float64,
        },
        orient="row",
    )


# The origin of the blocks of `lisbon_parcels()`, in the Portuguese TM06 (EPSG:3763), in Campo de
# Ourique, and the size of the blocks and of the streets between them
LISBON_ORIGIN = (-89_800, -105_150)
BLOCK_WIDTH, BLOCK_DEPTH, STREET = 80, 48, 14

# Longitude and latitude near `LISBON_ORIGIN`, from TM06 (a fit of pyproj's transformation,
# good to a centimetre across the blocks), for the parcel given in degrees
LISBON_ORIGIN_DEGREES = (-9.16562474, 38.71656569)
DEGREES_PER_METRE = ((1.14962238e-05, -1.29596058e-07), (1.01473375e-07, 9.00672405e-06))


def in_degrees(geometry: Any) -> Any:
    (a, b), (c, d) = DEGREES_PER_METRE
    lon0, lat0 = LISBON_ORIGIN_DEGREES
    dx = shapely.get_coordinates(geometry) - LISBON_ORIGIN
    lonlat = np.column_stack(
        [lon0 + a * dx[:, 0] + b * dx[:, 1], lat0 + c * dx[:, 0] + d * dx[:, 1]]
    )
    return shapely.set_coordinates(geometry, lonlat)


# The widths of the parcels along each block, in turn
PARCEL_WIDTHS = [12, 9, 15, 11, 8, 14, 10, 13, 7, 16]


def block_strips(n: int) -> list[tuple[float, float, float]]:
    """The strips of the `n`th block: their left and right sides (from the block's left side),
    and the depth at which each is split into a front and a back parcel."""
    cuts = [0.0]
    k = n * 3
    while BLOCK_WIDTH - cuts[-1] > 6 + PARCEL_WIDTHS[k % len(PARCEL_WIDTHS)]:
        cuts.append(cuts[-1] + PARCEL_WIDTHS[k % len(PARCEL_WIDTHS)])
        k += 1
    cuts.append(float(BLOCK_WIDTH))
    return [(a, b, 20 + (n * 5 + i * 7) % 9) for i, (a, b) in enumerate(zip(cuts, cuts[1:]))]


def lisbon_parcels() -> pl.DataFrame:
    """Parcels of six blocks of Lisbon, in the Portuguese TM06 (EPSG:3763), in metres.

    The blocks are in a grid, three along and two deep, the four on the west in the parish of
    Campo de Ourique and the two on the east in Estrela. Each block is cut into strips, and each
    strip into a front parcel (on the block's south side, on the street) and a back one, at a
    depth that differs from strip to strip, so the parcels' vertices don't match across the strips
    (they were digitized apart). Faults: P003 stops 30 cm short of its neighbours on the east (a
    gap), P061 runs 1.5 m into its neighbours on the east (an overlap), P030 is a sliver 40 cm
    wide left between two strips, P072 has a spike 3 m into the street, P019 has two vertices of
    its front in the wrong order, so that it crosses itself (a bowtie), P077 has a hole (a light
    well) digitized 3 m beyond its back, outside its shell, and P046 is in longitude and latitude
    (in degrees).
    """
    x0, y0 = LISBON_ORIGIN
    parcels: list[tuple[str, Any]] = []
    for n in range(6):
        column, row = n % 3, n // 3
        parish = "Campo de Ourique" if column < 2 else "Estrela"
        bx, by = x0 + column * (BLOCK_WIDTH + STREET), y0 + row * (BLOCK_DEPTH + STREET)
        top = by + BLOCK_DEPTH
        for i, (a, b, depth) in enumerate(block_strips(n)):
            left, right, cut = bx + a, bx + b, by + depth
            front = [(left, by), (right, by), (right, cut), (left, cut)]
            back = [(left, cut), (right, cut), (right, top), (left, top)]
            holes = []
            if n == 0 and i == 1:  # a gap of 30 cm
                front = [(left, by), (right - 0.3, by), (right - 0.3, cut), (left, cut)]
            elif n == 4 and i == 1:  # an overlap of 1.5 m
                back = [(left, cut), (right + 1.5, cut), (right + 1.5, top), (left, top)]
            elif n == 2 and i == 0:  # a sliver of 40 cm
                front = [(left, by), (right - 0.4, by), (right - 0.4, cut), (left, cut)]
                back = [(left, cut), (right - 0.4, cut), (right - 0.4, top), (left, top)]
            elif n == 5 and i == 0:  # a spike, 3 m into the street
                mid = (left + right) / 2
                front = [(left, by), (mid - 0.1, by), (mid, by - 3), (mid + 0.1, by)] + front[1:]
            elif n == 1 and i == 2:  # a bowtie, two vertices of the front in the wrong order
                mid = (left + right) / 2
                front = [(left, by), (mid, by), (mid + 1, by - 1), (mid, by - 1), (mid + 1, by)]
                front += [(right, by), (right, cut), (left, cut)]
            elif n == 5 and i == 2:  # a hole outside its shell, 3 m beyond the back
                holes = [[(left + 2, top + 3), (left + 2, top + 5), (left + 4, top + 5),
                          (left + 4, top + 3)]]  # fmt: skip
            if n == 3 and i == 1:  # in degrees, to 7 decimals (about a centimetre)
                parcels.append((parish, rounded(in_degrees(shapely.Polygon(front)), 7)))
            else:
                parcels.append((parish, rounded(shapely.Polygon(front), 2)))
            if n == 2 and i == 0:
                parcels.append((parish, rounded(shapely.box(right - 0.4, by, right, top), 2)))
            parcels.append((parish, rounded(shapely.Polygon(back, holes), 2)))
    return pl.DataFrame(
        {
            "parcel": [f"P{i:03d}" for i in range(1, len(parcels) + 1)],
            "parish": [parish for parish, _ in parcels],
            "geometry": [wkt(geometry) for _, geometry in parcels],
        }
    )


# Shipments to towns across the EU, the UK and Norway, at the centres of the towns (to three
# decimals), with the country of each address. Each town gets two or three shipments.
TOWNS = [
    ("Lisbon", "PT", 38.722, -9.139),
    ("Porto", "PT", 41.150, -8.611),
    ("Braga", "PT", 41.545, -8.427),
    ("Coimbra", "PT", 40.203, -8.410),
    ("Faro", "PT", 37.019, -7.930),
    ("Madrid", "ES", 40.417, -3.704),
    ("Barcelona", "ES", 41.385, 2.173),
    ("Valencia", "ES", 39.470, -0.376),
    ("Seville", "ES", 37.389, -5.984),
    ("Córdoba", "ES", 37.888, -4.779),
    ("Bilbao", "ES", 43.263, -2.935),
    ("Zaragoza", "ES", 41.649, -0.889),
    ("Málaga", "ES", 36.721, -4.421),
    ("A Coruña", "ES", 43.362, -8.411),
    ("Paris", "FR", 48.857, 2.352),
    ("Lyon", "FR", 45.764, 4.836),
    ("Marseille", "FR", 43.297, 5.370),
    ("Bordeaux", "FR", 44.838, -0.579),
    ("Toulouse", "FR", 43.605, 1.444),
    ("Nantes", "FR", 47.218, -1.554),
    ("Lille", "FR", 50.629, 3.057),
    ("Strasbourg", "FR", 48.573, 7.752),
    ("Rennes", "FR", 48.117, -1.678),
    ("Nice", "FR", 43.710, 7.262),
    ("Brussels", "BE", 50.850, 4.352),
    ("Antwerp", "BE", 51.219, 4.402),
    ("Ghent", "BE", 51.054, 3.717),
    ("Liège", "BE", 50.633, 5.567),
    ("Amsterdam", "NL", 52.370, 4.895),
    ("Rotterdam", "NL", 51.924, 4.478),
    ("Utrecht", "NL", 52.091, 5.122),
    ("Eindhoven", "NL", 51.441, 5.470),
    ("Groningen", "NL", 53.219, 6.567),
    ("Bergen", "NL", 52.669, 4.702),
    ("Luxembourg", "LU", 49.611, 6.130),
    ("Berlin", "DE", 52.520, 13.405),
    ("Hamburg", "DE", 53.551, 9.994),
    ("Munich", "DE", 48.135, 11.582),
    ("Cologne", "DE", 50.938, 6.960),
    ("Frankfurt", "DE", 50.110, 8.682),
    ("Stuttgart", "DE", 48.776, 9.183),
    ("Düsseldorf", "DE", 51.228, 6.773),
    ("Leipzig", "DE", 51.340, 12.375),
    ("Dresden", "DE", 51.050, 13.738),
    ("Hanover", "DE", 52.376, 9.732),
    ("Nuremberg", "DE", 49.452, 11.077),
    ("Bremen", "DE", 53.079, 8.802),
    ("Vienna", "AT", 48.208, 16.373),
    ("Graz", "AT", 47.071, 15.440),
    ("Salzburg", "AT", 47.810, 13.055),
    ("Innsbruck", "AT", 47.269, 11.404),
    ("Rome", "IT", 41.903, 12.496),
    ("Milan", "IT", 45.464, 9.190),
    ("Naples", "IT", 40.852, 14.268),
    ("Turin", "IT", 45.070, 7.687),
    ("Florence", "IT", 43.770, 11.256),
    ("Bologna", "IT", 44.495, 11.343),
    ("Venice", "IT", 45.441, 12.316),
    ("Palermo", "IT", 38.116, 13.361),
    ("Bari", "IT", 41.117, 16.872),
    ("Genoa", "IT", 44.405, 8.946),
    ("Valletta", "MT", 35.899, 14.514),
    ("Ljubljana", "SI", 46.057, 14.506),
    ("Zagreb", "HR", 45.815, 15.982),
    ("Split", "HR", 43.508, 16.440),
    ("Budapest", "HU", 47.498, 19.040),
    ("Debrecen", "HU", 47.532, 21.627),
    ("Bratislava", "SK", 48.149, 17.107),
    ("Košice", "SK", 48.717, 21.261),
    ("Prague", "CZ", 50.075, 14.438),
    ("Brno", "CZ", 49.195, 16.608),
    ("Warsaw", "PL", 52.230, 21.012),
    ("Kraków", "PL", 50.065, 19.945),
    ("Gdańsk", "PL", 54.352, 18.647),
    ("Wrocław", "PL", 51.108, 17.039),
    ("Poznań", "PL", 52.406, 16.925),
    ("Łódź", "PL", 51.759, 19.456),
    ("Copenhagen", "DK", 55.676, 12.568),
    ("Aarhus", "DK", 56.163, 10.204),
    ("Stockholm", "SE", 59.329, 18.069),
    ("Gothenburg", "SE", 57.709, 11.975),
    ("Malmö", "SE", 55.605, 13.004),
    ("Uppsala", "SE", 59.859, 17.639),
    ("Helsinki", "FI", 60.170, 24.938),
    ("Tampere", "FI", 61.498, 23.761),
    ("Turku", "FI", 60.452, 22.267),
    ("Tallinn", "EE", 59.437, 24.754),
    ("Riga", "LV", 56.950, 24.105),
    ("Vilnius", "LT", 54.687, 25.280),
    ("Kaunas", "LT", 54.899, 23.903),
    ("Dublin", "IE", 53.349, -6.260),
    ("Cork", "IE", 51.898, -8.471),
    ("Galway", "IE", 53.271, -9.057),
    ("London", "GB", 51.507, -0.128),
    ("Manchester", "GB", 53.481, -2.242),
    ("Birmingham", "GB", 52.486, -1.890),
    ("Glasgow", "GB", 55.864, -4.252),
    ("Edinburgh", "GB", 55.953, -3.189),
    ("Leeds", "GB", 53.801, -1.549),
    ("Bristol", "GB", 51.455, -2.588),
    ("Cardiff", "GB", 51.481, -3.179),
    ("Belfast", "GB", 54.597, -5.930),
    ("Newcastle", "GB", 54.978, -1.618),
    ("Oslo", "NO", 59.913, 10.752),
    ("Bergen", "NO", 60.391, 5.322),
    ("Trondheim", "NO", 63.430, 10.395),
    ("Stavanger", "NO", 58.970, 5.733),
    ("Tromsø", "NO", 69.649, 18.956),
    ("Athens", "GR", 37.984, 23.728),
    ("Thessaloniki", "GR", 40.640, 22.944),
    ("Patras", "GR", 38.246, 21.735),
    ("Nicosia", "CY", 35.186, 33.382),
    ("Sofia", "BG", 42.698, 23.322),
    ("Plovdiv", "BG", 42.135, 24.745),
    ("Varna", "BG", 43.214, 27.915),
    ("Bucharest", "RO", 44.427, 26.103),
    ("Cluj-Napoca", "RO", 46.771, 23.624),
    ("Timișoara", "RO", 45.749, 21.209),
    ("Iași", "RO", 47.159, 27.601),
]

N_SHIPMENTS = 300

# The faults of `eu_shipments()`: for the `n`th shipment (from 0) to a town (and its country), the
# values that it has instead
SHIPMENT_FAULTS: dict[tuple[str, str, int], dict[str, Any]] = {
    # Towns matched to a namesake in another country
    ("Bergen", "NL", 1): {"lat": 60.391, "lon": 5.322},  # Bergen, Norway
    ("Valencia", "ES", 0): {"lat": 10.162, "lon": -68.008},  # Valencia, Venezuela
    ("Córdoba", "ES", 1): {"lat": -31.420, "lon": -64.189},  # Córdoba, Argentina
    ("Hamburg", "DE", 2): {"lat": 42.716, "lon": -78.829},  # Hamburg, New York
    # Codes in lower case, and alpha-3 codes, which pass
    ("Lyon", "FR", 0): {"country": "fr"},
    ("Munich", "DE", 1): {"country": "de"},
    ("Rome", "IT", 0): {"country": "ITA"},
    ("Warsaw", "PL", 1): {"country": "POL"},
    # The EU's code for Greece, which isn't ISO's, and a missing code
    ("Athens", "GR", 0): {"country": "EL"},
    ("Athens", "GR", 1): {"country": "EL"},
    ("Thessaloniki", "GR", 0): {"country": "EL"},
    ("Ghent", "BE", 0): {"country": None},
    # The minus sign of a longitude west of Greenwich, lost
    ("Porto", "PT", 1): {"lon": 8.611},
}


def eu_shipments() -> pl.DataFrame:
    """Shipments to towns across the EU, the UK and Norway, in WGS 84.

    The `n`th shipment goes to town `50 * n` (modulo the number of towns), so each town gets two
    or three, spread through the table. Faults: one shipment to each of Bergen (in the
    Netherlands), Valencia, Córdoba and Hamburg was geocoded to a town of the same name in another
    country (Norway, Venezuela, Argentina and the US), three shipments to Greece have the EU's code
    for it, `EL`, rather than ISO's, `GR`, a shipment to Ghent has no code, and a shipment to Porto
    has lost the minus sign of its longitude (which puts it at sea, north of Sardinia). Two codes
    are in lower case, and two are alpha-3 codes, which pass.
    """
    rows = []
    seen: dict[tuple[str, str], int] = {}
    for n in range(N_SHIPMENTS):
        town, country, lat, lon = TOWNS[(50 * n) % len(TOWNS)]
        k = seen.get((town, country), 0)
        seen[(town, country)] = k + 1
        values = {"city": town, "country": country, "lat": lat, "lon": lon}
        values |= SHIPMENT_FAULTS.get((town, country, k), {})
        rows.append((f"S{n + 1:04d}", *values.values()))
    return pl.DataFrame(
        rows,
        schema={
            "shipment": pl.String,
            "city": pl.String,
            "country": pl.String,
            "lat": pl.Float64,
            "lon": pl.Float64,
        },
        orient="row",
    )


# ── China, Australia and Germany ──────────────────────────────────────────────────────────

# Stations of China's high-speed network, at their places (approximate, to three decimals), with
# the year that a high-speed line first reached each one (approximate too)
CN_STATIONS = [
    ("Beijing South", "Beijing", "Beijing", 2008, 39.865, 116.379),
    ("Langfang", "Langfang", "Hebei", 2011, 39.512, 116.694),
    ("Tianjin South", "Tianjin", "Tianjin", 2011, 39.057, 117.062),
    ("Cangzhou West", "Cangzhou", "Hebei", 2011, 38.287, 116.784),
    ("Dezhou East", "Dezhou", "Shandong", 2011, 37.446, 116.374),
    ("Jinan West", "Jinan", "Shandong", 2011, 36.668, 116.893),
    ("Tai'an", "Tai'an", "Shandong", 2011, 36.168, 117.047),
    ("Qufu East", "Qufu", "Shandong", 2011, 35.581, 117.033),
    ("Tengzhou East", "Tengzhou", "Shandong", 2011, 35.087, 117.218),
    ("Zaozhuang", "Zaozhuang", "Shandong", 2011, 34.869, 117.553),
    ("Xuzhou East", "Xuzhou", "Jiangsu", 2011, 34.288, 117.278),
    ("Suzhou East", "Suzhou", "Anhui", 2011, 33.629, 117.044),
    ("Bengbu South", "Bengbu", "Anhui", 2011, 32.871, 117.395),
    ("Chuzhou", "Chuzhou", "Anhui", 2011, 32.276, 118.316),
    ("Nanjing South", "Nanjing", "Jiangsu", 2011, 31.969, 118.797),
    ("Zhenjiang South", "Zhenjiang", "Jiangsu", 2011, 32.152, 119.427),
    ("Changzhou North", "Changzhou", "Jiangsu", 2011, 31.851, 119.977),
    ("Wuxi East", "Wuxi", "Jiangsu", 2011, 31.587, 120.443),
    ("Suzhou North", "Suzhou", "Jiangsu", 2011, 31.425, 120.637),
    ("Kunshan South", "Kunshan", "Jiangsu", 2010, 31.374, 120.952),
    ("Shanghai Hongqiao", "Shanghai", "Shanghai", 2010, 31.194, 121.321),
    ("Beijing West", "Beijing", "Beijing", 2012, 39.895, 116.322),
    ("Zhuozhou East", "Zhuozhou", "Hebei", 2012, 39.483, 115.976),
    ("Baoding East", "Baoding", "Hebei", 2012, 38.861, 115.567),
    ("Dingzhou East", "Dingzhou", "Hebei", 2012, 38.513, 115.065),
    ("Shijiazhuang", "Shijiazhuang", "Hebei", 2012, 38.012, 114.483),
    ("Xingtai East", "Xingtai", "Hebei", 2012, 37.071, 114.565),
    ("Handan East", "Handan", "Hebei", 2012, 36.604, 114.546),
    ("Anyang East", "Anyang", "Henan", 2012, 36.096, 114.445),
    ("Xinxiang East", "Xinxiang", "Henan", 2012, 35.287, 113.935),
    ("Zhengzhou East", "Zhengzhou", "Henan", 2012, 34.758, 113.778),
    ("Xuchang East", "Xuchang", "Henan", 2012, 34.034, 113.886),
    ("Zhumadian West", "Zhumadian", "Henan", 2012, 32.982, 113.979),
    ("Xinyang East", "Xinyang", "Henan", 2012, 32.131, 114.138),
    ("Wuhan", "Wuhan", "Hubei", 2009, 30.607, 114.424),
    ("Yueyang East", "Yueyang", "Hunan", 2009, 29.354, 113.181),
    ("Changsha South", "Changsha", "Hunan", 2009, 28.147, 113.064),
    ("Zhuzhou West", "Zhuzhou", "Hunan", 2009, 27.838, 113.077),
    ("Hengyang East", "Hengyang", "Hunan", 2009, 26.891, 112.677),
    ("Chenzhou West", "Chenzhou", "Hunan", 2009, 25.769, 113.001),
    ("Shaoguan", "Shaoguan", "Guangdong", 2009, 24.832, 113.598),
    ("Qingyuan", "Qingyuan", "Guangdong", 2009, 23.736, 113.093),
    ("Guangzhou South", "Guangzhou", "Guangdong", 2009, 22.989, 113.269),
    ("Humen", "Dongguan", "Guangdong", 2011, 22.857, 113.678),
    ("Shenzhen North", "Shenzhen", "Guangdong", 2011, 22.611, 114.029),
    ("Jiaxing South", "Jiaxing", "Zhejiang", 2010, 30.716, 120.795),
    ("Hangzhou East", "Hangzhou", "Zhejiang", 2010, 30.291, 120.213),
    ("Yiwu", "Yiwu", "Zhejiang", 2014, 29.379, 120.039),
    ("Jinhua", "Jinhua", "Zhejiang", 2014, 29.108, 119.637),
    ("Quzhou", "Quzhou", "Zhejiang", 2014, 28.966, 118.882),
    ("Shangrao", "Shangrao", "Jiangxi", 2014, 28.486, 117.983),
    ("Nanchang West", "Nanchang", "Jiangxi", 2014, 28.616, 115.818),
    ("Xinyu North", "Xinyu", "Jiangxi", 2014, 27.875, 114.973),
    ("Pingxiang North", "Pingxiang", "Jiangxi", 2014, 27.682, 113.874),
    ("Loudi South", "Loudi", "Hunan", 2016, 27.669, 112.003),
    ("Shaoyang North", "Shaoyang", "Hunan", 2016, 27.287, 111.452),
    ("Huaihua South", "Huaihua", "Hunan", 2016, 27.484, 109.943),
    ("Kaili South", "Kaili", "Guizhou", 2016, 26.553, 107.951),
    ("Guiyang North", "Guiyang", "Guizhou", 2015, 26.618, 106.678),
    ("Anshun West", "Anshun", "Guizhou", 2016, 26.249, 105.912),
    ("Qujing North", "Qujing", "Yunnan", 2016, 25.541, 103.776),
    ("Kunming South", "Kunming", "Yunnan", 2016, 24.885, 102.857),
    ("Shangqiu", "Shangqiu", "Henan", 2016, 34.419, 115.674),
    ("Kaifeng North", "Kaifeng", "Henan", 2016, 34.836, 114.312),
    ("Luoyang Longmen", "Luoyang", "Henan", 2010, 34.592, 112.468),
    ("Sanmenxia South", "Sanmenxia", "Henan", 2010, 34.714, 111.208),
    ("Weinan North", "Weinan", "Shaanxi", 2010, 34.519, 109.505),
    ("Xi'an North", "Xi'an", "Shaanxi", 2010, 34.377, 108.939),
    ("Baoji South", "Baoji", "Shaanxi", 2013, 34.341, 107.153),
    ("Tianshui South", "Tianshui", "Gansu", 2017, 34.531, 105.812),
    ("Dingxi North", "Dingxi", "Gansu", 2017, 35.622, 104.623),
    ("Lanzhou West", "Lanzhou", "Gansu", 2014, 36.068, 103.758),
    ("Xining", "Xining", "Qinghai", 2014, 36.638, 101.785),
    ("Zhangye West", "Zhangye", "Gansu", 2014, 38.931, 100.441),
    ("Jiuquan South", "Jiuquan", "Gansu", 2014, 39.701, 98.508),
    ("Jiayuguan South", "Jiayuguan", "Gansu", 2014, 39.751, 98.281),
    ("Hami", "Hami", "Xinjiang", 2014, 42.818, 93.513),
    ("Turpan North", "Turpan", "Xinjiang", 2014, 42.959, 89.276),
    ("Ürümqi", "Ürümqi", "Xinjiang", 2014, 43.858, 87.541),
    ("Harbin West", "Harbin", "Heilongjiang", 2012, 45.715, 126.591),
    ("Changchun West", "Changchun", "Jilin", 2012, 43.817, 125.229),
    ("Siping East", "Siping", "Jilin", 2012, 43.165, 124.411),
    ("Tieling West", "Tieling", "Liaoning", 2012, 42.284, 123.777),
    ("Shenyang North", "Shenyang", "Liaoning", 2012, 41.821, 123.437),
    ("Anshan West", "Anshan", "Liaoning", 2012, 41.104, 122.957),
    ("Yingkou East", "Yingkou", "Liaoning", 2012, 40.669, 122.287),
    ("Dalian North", "Dalian", "Liaoning", 2012, 38.993, 121.596),
    ("Beijing Chaoyang", "Beijing", "Beijing", 2021, 39.946, 116.493),
    ("Chengde South", "Chengde", "Hebei", 2021, 40.872, 117.879),
    ("Chaoyang", "Chaoyang", "Liaoning", 2018, 41.536, 120.431),
    ("Fuxin", "Fuxin", "Liaoning", 2018, 42.022, 121.712),
    ("Shaoxing North", "Shaoxing", "Zhejiang", 2013, 30.087, 120.546),
    ("Ningbo", "Ningbo", "Zhejiang", 2009, 29.862, 121.541),
    ("Taizhou", "Taizhou", "Zhejiang", 2009, 28.661, 121.421),
    ("Wenzhou South", "Wenzhou", "Zhejiang", 2009, 27.974, 120.597),
    ("Fuzhou South", "Fuzhou", "Fujian", 2009, 25.983, 119.381),
    ("Putian", "Putian", "Fujian", 2010, 25.437, 119.024),
    ("Quanzhou", "Quanzhou", "Fujian", 2010, 24.909, 118.592),
    ("Xiamen North", "Xiamen", "Fujian", 2010, 24.638, 118.074),
    ("Chaoshan", "Jieyang", "Guangdong", 2013, 23.541, 116.554),
    ("Shanwei", "Shanwei", "Guangdong", 2013, 22.837, 115.341),
    ("Huizhou South", "Huizhou", "Guangdong", 2013, 22.719, 114.461),
    ("Qingdao North", "Qingdao", "Shandong", 2014, 36.171, 120.375),
    ("Weifang", "Weifang", "Shandong", 2008, 36.703, 119.122),
    ("Zibo", "Zibo", "Shandong", 2008, 36.788, 118.064),
    ("Hengshui North", "Hengshui", "Hebei", 2017, 37.787, 115.693),
    ("Yangquan North", "Yangquan", "Shanxi", 2009, 37.884, 113.581),
    ("Taiyuan South", "Taiyuan", "Shanxi", 2014, 37.794, 112.597),
    ("Chengdu East", "Chengdu", "Sichuan", 2015, 30.631, 104.141),
    ("Neijiang North", "Neijiang", "Sichuan", 2015, 29.616, 105.059),
    ("Yongchuan East", "Chongqing", "Chongqing", 2015, 29.393, 105.917),
    ("Chongqing West", "Chongqing", "Chongqing", 2018, 29.497, 106.428),
    ("Zunyi", "Zunyi", "Guizhou", 2018, 27.701, 106.935),
    ("Hanzhong", "Hanzhong", "Shaanxi", 2017, 33.083, 107.054),
    ("Guangyuan", "Guangyuan", "Sichuan", 2017, 32.441, 105.825),
    ("Mianyang", "Mianyang", "Sichuan", 2014, 31.488, 104.723),
    ("Deyang", "Deyang", "Sichuan", 2014, 31.135, 104.393),
    ("Baise", "Baise", "Guangxi", 2016, 23.913, 106.633),
    ("Nanning East", "Nanning", "Guangxi", 2014, 22.839, 108.414),
    ("Wuzhou South", "Wuzhou", "Guangxi", 2014, 23.428, 111.273),
    ("Zhaoqing East", "Zhaoqing", "Guangdong", 2014, 23.136, 112.538),
    ("Hefei South", "Hefei", "Anhui", 2008, 31.794, 117.293),
    ("Lu'an", "Lu'an", "Anhui", 2009, 31.792, 116.567),
    ("Hong'an West", "Hong'an", "Hubei", 2009, 31.389, 114.608),
]

# The faults of `china_rail_stations()`: for a station, the values that it has instead
CN_STATION_FAULTS: dict[str, dict[str, Any]] = {
    # Latitude and longitude swapped
    "Kunming South": {"lat": 102.857, "lon": 24.885},
    # A minus sign on the longitude (which puts it in the Pacific, off Oregon)
    "Harbin West": {"lon": -126.591},
    # At the centre of Chengdu (to two decimals), rather than at the station
    "Chengdu East": {"lat": 30.66, "lon": 104.07},
    # Geocoded by its city to Jinan County, in South Korea
    "Jinan West": {"lat": 35.792, "lon": 127.425},
}


def china_rail_stations() -> pl.DataFrame:
    """Stations of China's high-speed network, in WGS 84.

    Faults: Kunming South has its latitude and longitude swapped, Harbin West's longitude has a
    minus sign (which puts it at sea, off Oregon), Chengdu East is at the centre of the city (to
    two decimals) rather than at its station, Jinan West was geocoded by its city to Jinan County,
    in South Korea, and Beijing South is there twice, the second time as Beijingnan (its name in
    pinyin).
    """
    rows = []
    for station, city, province, opened, lat, lon in CN_STATIONS:
        values = {"lat": lat, "lon": lon} | CN_STATION_FAULTS.get(station, {})
        rows.append((station, city, province, opened, values["lat"], values["lon"]))
        if station == "Beijing South":
            rows.append(("Beijingnan", city, province, opened, lat, lon))
    return pl.DataFrame(
        rows,
        schema={
            "station": pl.String,
            "city": pl.String,
            "province": pl.String,
            "opened": pl.Int64,
            "lat": pl.Float64,
            "lon": pl.Float64,
        },
        orient="row",
    )


# The lines of `china_rail_lines()`: the stations along each one, and the design speed of its
# sections (in km/h), or of the sections from a station on
CN_LINES: list[tuple[str, list[str], dict[str, int]]] = [
    (
        "Beijing–Shanghai",
        ["Beijing South", "Langfang", "Tianjin South", "Cangzhou West", "Dezhou East",
         "Jinan West", "Tai'an", "Qufu East", "Tengzhou East", "Zaozhuang", "Xuzhou East",
         "Suzhou East", "Bengbu South", "Chuzhou", "Nanjing South", "Zhenjiang South",
         "Changzhou North", "Wuxi East", "Suzhou North", "Kunshan South", "Shanghai Hongqiao"],
        {"Beijing South": 350},
    ),
    (
        "Beijing–Guangzhou",
        ["Beijing West", "Zhuozhou East", "Baoding East", "Dingzhou East", "Shijiazhuang",
         "Xingtai East", "Handan East", "Anyang East", "Xinxiang East", "Zhengzhou East",
         "Xuchang East", "Zhumadian West", "Xinyang East", "Wuhan", "Yueyang East",
         "Changsha South", "Zhuzhou West", "Hengyang East", "Chenzhou West", "Shaoguan",
         "Qingyuan", "Guangzhou South", "Humen", "Shenzhen North"],
        {"Beijing West": 350},
    ),
    (
        "Shanghai–Kunming",
        ["Shanghai Hongqiao", "Jiaxing South", "Hangzhou East", "Yiwu", "Jinhua", "Quzhou",
         "Shangrao", "Nanchang West", "Xinyu North", "Pingxiang North", "Changsha South",
         "Loudi South", "Shaoyang North", "Huaihua South", "Kaili South", "Guiyang North",
         "Anshun West", "Qujing North", "Kunming South"],
        {"Shanghai Hongqiao": 350},
    ),
    (
        "Xuzhou–Lanzhou",
        ["Xuzhou East", "Shangqiu", "Kaifeng North", "Zhengzhou East", "Luoyang Longmen",
         "Sanmenxia South", "Weinan North", "Xi'an North", "Baoji South", "Tianshui South",
         "Dingxi North", "Lanzhou West"],
        {"Xuzhou East": 350, "Xi'an North": 250},
    ),
    (
        "Lanzhou–Ürümqi",
        ["Lanzhou West", "Xining", "Zhangye West", "Jiuquan South", "Jiayuguan South", "Hami",
         "Turpan North", "Ürümqi"],
        {"Lanzhou West": 250},
    ),
    (
        "Harbin–Dalian",
        ["Harbin West", "Changchun West", "Siping East", "Tieling West", "Shenyang North",
         "Anshan West", "Yingkou East", "Dalian North"],
        {"Harbin West": 350},
    ),
    (
        "Beijing–Shenyang",
        ["Beijing Chaoyang", "Chengde South", "Chaoyang", "Fuxin", "Shenyang North"],
        {"Beijing Chaoyang": 350},
    ),
    (
        "Hangzhou–Shenzhen",
        ["Hangzhou East", "Shaoxing North", "Ningbo", "Taizhou", "Wenzhou South",
         "Fuzhou South", "Putian", "Quanzhou", "Xiamen North", "Chaoshan", "Shanwei",
         "Huizhou South", "Shenzhen North"],
        {"Hangzhou East": 350, "Ningbo": 250},
    ),
    (
        "Qingdao–Taiyuan",
        ["Qingdao North", "Weifang", "Zibo", "Jinan West", "Hengshui North", "Shijiazhuang",
         "Yangquan North", "Taiyuan South"],
        {"Qingdao North": 250, "Jinan West": 350, "Shijiazhuang": 250},
    ),
    (
        "Chengdu–Guiyang",
        ["Chengdu East", "Neijiang North", "Yongchuan East", "Chongqing West", "Zunyi",
         "Guiyang North"],
        {"Chengdu East": 350, "Chongqing West": 250},
    ),
    (
        "Xi'an–Chengdu",
        ["Xi'an North", "Hanzhong", "Guangyuan", "Mianyang", "Deyang", "Chengdu East"],
        {"Xi'an North": 250},
    ),
    (
        "Kunming–Guangzhou",
        ["Kunming South", "Baise", "Nanning East", "Wuzhou South", "Zhaoqing East",
         "Guangzhou South"],
        {"Kunming South": 250},
    ),
    (
        "Nanjing–Wuhan",
        ["Nanjing South", "Hefei South", "Lu'an", "Hong'an West", "Wuhan"],
        {"Nanjing South": 250},
    ),
]  # fmt: skip

# The stations that the faults of `china_rail_lines()` don't split a line at, and whether the
# section keeps the station as a vertex: two lines run past Zhengzhou East, so they cross with no
# junction, and one runs through Xuzhou East, where another line starts
CN_STATIONS_PASSED = {
    ("Beijing–Guangzhou", "Zhengzhou East"): False,
    ("Xuzhou–Lanzhou", "Zhengzhou East"): False,
    ("Beijing–Shanghai", "Xuzhou East"): True,
}

# How far the section that ends short of its station stops from it (as a fraction of its length)
CN_SHORT_SECTION = ("Xi'an North", "Hanzhong")
CN_SHORT_BY = 0.0025

# The section loaded twice, and the section in WGS 84 (with how far WGS 84 has moved from
# CGCS2000 there, in degrees of longitude and latitude: about 0.7 m east and 0.3 m south)
CN_TWICE = ("Changzhou North", "Wuxi East")
CN_WGS84 = ("Harbin West", "Changchun West")
CN_WGS84_SHIFT = (0.000009, -0.000003)


def section_line(a: tuple[float, float], b: tuple[float, float], k: int, via: list) -> Any:
    """The `k`th section, drawn from station `a` to station `b` (each a longitude and a
    latitude), through the stations of `via`: a gentle curve, bowed to one side and then the
    other."""
    points = [a, *via, b]
    coords = [a]
    bows = [(1 / 3, 0.04 * math.sin(1.3 * k + 0.5)), (2 / 3, 0.04 * math.sin(1.3 * k + 2.1))]
    for p, q in zip(points, points[1:]):
        dx, dy = q[0] - p[0], q[1] - p[1]
        for t, bow in bows:
            coords.append((p[0] + t * dx - bow * dy, p[1] + t * dy + bow * dx))
        coords.append(q)
    return shapely.LineString(coords)


def china_rail_lines() -> pl.DataFrame:
    """Sections of China's high-speed lines between their stations, in CGCS2000 (EPSG:4490).

    Each section is drawn from a station to the next, in a gentle curve through 2 vertices, which
    are rounded to 4 decimals (about 10 m). The lines meet at their stations. Faults: the section
    from Xi'an North to Hanzhong starts 600 m short of Xi'an North (a dangle), the sections of the
    Beijing–Guangzhou and Xuzhou–Lanzhou lines that pass Zhengzhou East both run past it, so they
    cross with no vertex, the section from Zaozhuang to Suzhou East runs through Xuzhou East (a
    vertex, where the Xuzhou–Lanzhou line starts), but isn't split there, the section from
    Changzhou North to Wuxi East was loaded twice, the second time with a vertex 30 m off, and
    the section from Harbin West to Changchun West is in WGS 84, which is about 0.8 m from
    CGCS2000 there (WGS 84 follows the plate's motion, and CGCS2000 is fixed at 2000), so it
    misses the next section by that much.
    """
    where = {station: (lon, lat) for station, _, _, _, lat, lon in CN_STATIONS}
    rows = []
    for line, stations, speeds in CN_LINES:
        speed = 0
        # The stations that each section starts at, and the stations that it keeps as vertices
        ends, via = [stations[0]], {}
        for station in stations[1:]:
            if (line, station) not in CN_STATIONS_PASSED:
                ends.append(station)
            elif CN_STATIONS_PASSED[line, station]:
                via.setdefault(ends[-1], []).append(where[station])
        for a, b in zip(ends, ends[1:]):
            speed = speeds.get(a, speed)
            geometry = section_line(where[a], where[b], len(rows), via.get(a, []))
            if (a, b) == CN_SHORT_SECTION:
                start = geometry.interpolate(CN_SHORT_BY, normalized=True)
                geometry = shapely.LineString([start.coords[0], *geometry.coords[1:]])
            geometry = rounded(geometry, 4)
            if (a, b) == CN_WGS84:
                geometry = rounded(shapely.transform(geometry, lambda c: c + CN_WGS84_SHIFT), 6)
            rows.append((line, f"{a}–{b}", speed, geometry))
            if (a, b) == CN_TWICE:
                coords = shapely.get_coordinates(geometry)
                coords[1] += (0.0003, 0.0)
                rows.append((line, f"{a}–{b}", speed, rounded(shapely.LineString(coords), 4)))
    return pl.DataFrame(
        {
            "line": [line for line, _, _, _ in rows],
            "section": [section for _, section, _, _ in rows],
            "design_speed_kmh": [speed for _, _, speed, _ in rows],
            "geometry": [wkt(geometry) for _, _, _, geometry in rows],
        }
    )


# The rural roads of `australia_roads()`, in a grid between Castlemaine and Bendigo, in Victoria:
# the roads running east and west (from the south), and the roads running north and south (from
# the west), with the main roads among them
AU_EAST_WEST = [
    "Faraday Rd", "Sutton Grange Rd", "Picnic Point Rd", "Coliban Park Rd", "Harcourt North Rd",
    "Barkers Creek Rd", "Bells Rd", "Ravenswood Rd", "Specimen Gully Rd", "Sedgwick Rd",
    "Mandurang Rd", "Axe Creek Rd", "Eppalock Rd",
]  # fmt: skip
AU_NORTH_SOUTH = [
    "Boundary Rd", "Golden Point Rd", "Shepherds Flat Rd", "Pollard Rd", "Station Rd",
    "School Rd", "Church Rd", "Mill Rd", "Granite Rd", "Orchard Rd", "Reservoir Rd", "Eagles Rd",
    "Quarry Rd", "Bridge Rd", "Myrtle Creek Rd", "Old Calder Rd", "Back Creek Rd",
]  # fmt: skip
AU_MAIN_ROADS = {"Harcourt North Rd", "Sedgwick Rd", "Pollard Rd", "Reservoir Rd"}
AU_TRACKS = [
    "Dog Rocks Track", "Leanganook Track", "Sugarloaf Track", "Cobbler Track", "Oak Forest Track",
    "Langs Track", "Kalimna Track", "Big Hill Track", "Spring Gully Track", "Diamond Hill Track",
    "Wattle Track", "Ironbark Track", "Box Track", "Quartz Track", "Stringybark Track",
]  # fmt: skip

# The grid's south-west corner and spacing (in metres, in MGA zone 55)
AU_ORIGIN = (240_000, 5_897_000)
AU_SPACING = 1600

# The highways: from where to where, how far each swings to one side, and its number of vertices
AU_HIGHWAYS = {
    "Calder Hwy": ((255_400, 258_600), (5_895_800, 5_917_400), 700, 54),
    "Midland Hwy": ((238_600, 266_800), (5_900_500, 5_913_500), -900, 70),
}

# The faults of `australia_roads()`, by the junctions (`i`, `j`) and the grid's edges (from a
# junction, to the east or the north) that they're at: the T-junctions whose road stops short of
# the junction, and that runs past it (in metres); the crossroads loaded as two roads; the
# highway's bridge (over an edge, and half its length); the edge digitized twice (the second time
# zigzagging to either side of the first, in metres); the junction with a road of no length; the
# road with Z values; and the edges of a road in GDA94, with the shift from GDA94 to GDA2020 there
# (east and north, in metres)
AU_UNDERSHOOTS = {(6, 3): 4.0, (13, 6): 4.0}
AU_OVERSHOOTS = {(3, 5): 3.0, (8, 7): 3.0}
AU_CROSSROADS = [(4, 9), (12, 3)]
AU_BRIDGE = ("Midland Hwy", ("north", 7, 5))
AU_BRIDGE_HALF = 60
AU_TWICE = (("east", 2, 10), 0.8)
AU_NO_LENGTH = (5, 3)
AU_WITH_Z = "Myrtle Creek Rd"
AU_GDA94 = [("north", 5, j) for j in range(7, 11)]
AU_GDA94_SHIFT = (0.51, 1.48)

# The junctions that tracks start from
AU_TRACK_JUNCTIONS = [
    (1, 10), (2, 6), (3, 11), (4, 1), (4, 8), (5, 1), (6, 7), (8, 2), (9, 10), (11, 2), (12, 5),
    (13, 7), (15, 3),
]  # fmt: skip


def au_junction(i: int, j: int) -> tuple[float, float]:
    """The junction of the `i`th road running north and south with the `j`th running east and
    west (each a little off the grid)."""
    x0, y0 = AU_ORIGIN
    dx, dy = ((i * 7 + j * 13) % 9 - 4) * 6, ((i * 11 + j * 5) % 9 - 4) * 6
    return (x0 + AU_SPACING * i + dx, y0 + AU_SPACING * j + dy)


def au_missing(i: int, j: int, north: bool) -> bool:
    """Whether the grid's edge from junction (`i`, `j`), to the east or the north, isn't a road
    (which leaves a T-junction at each end)."""
    return (i * i * 3 + j * j * 2 + i * j + north * 5) % 7 == 2


def au_highway(x: tuple[float, float], y: tuple[float, float], swing: float, n: int) -> Any:
    """A highway, drawn from (`x[0]`, `y[0]`) to (`x[1]`, `y[1]`) through `n` vertices, swinging
    `swing` metres to one side."""
    coords = []
    for k in range(n + 1):
        t = k / n
        along = (x[0] + t * (x[1] - x[0]), y[0] + t * (y[1] - y[0]))
        length = math.hypot(x[1] - x[0], y[1] - y[0])
        side = swing * math.sin(math.pi * t * 1.5) / length
        coords.append((along[0] - side * (y[1] - y[0]), along[1] + side * (x[1] - x[0])))
    return rounded(shapely.LineString(coords), 2)


def au_stem(i: int, j: int) -> tuple[tuple, bool]:
    """The edge that ends at the T-junction (`i`, `j`), and whether it starts there."""
    stems = [
        (au_missing(i, j, False), ("east", i - 1, j), False),
        (au_missing(i - 1, j, False), ("east", i, j), True),
        (au_missing(i, j, True), ("north", i, j - 1), False),
        (au_missing(i, j - 1, True), ("north", i, j), True),
    ]
    [(key, starts)] = [(key, starts) for missing, key, starts in stems if missing]
    return key, starts


def split_at(line: Any, points: list[tuple[float, float]]) -> list[Any]:
    """The pieces of `line` between the `points` (each on it, near enough), with each point the
    end of the pieces on either side of it."""
    coords = [tuple(c) for c in shapely.get_coordinates(line)]
    along = [line.project(shapely.Point(c)) for c in coords]
    pieces, piece, k = [], [coords[0]], 1
    for d, point in sorted((line.project(shapely.Point(p)), p) for p in points):
        while k < len(coords) and along[k] < d:
            piece.append(coords[k])
            k += 1
        if k < len(coords) and coords[k] == point:
            k += 1
        pieces.append([*piece, point])
        piece = [point]
    pieces.append(piece + coords[k:])
    return [shapely.LineString(piece) for piece in pieces]


def australia_roads() -> pl.DataFrame:
    """Rural roads between Castlemaine and Bendigo, in Victoria, in GDA2020 / MGA zone 55
    (EPSG:7855).

    The roads are drawn: a grid of local and main roads, 1.6 km apart, with an edge missing here
    and there, two highways that curve across it, and tracks that end in the bush. Each row is a
    road from one junction to the next, so the network is noded. Faults: two roads stop 4 m short
    of a junction (undershoots) and two run 3 m past one (overshoots), two crossroads were each
    loaded as two roads that cross with no vertex, the highway's bridge over a road (`layer` 1)
    crosses it with no vertex, a road was digitized twice (the second time 0.8 m to either side
    of the first), a road at a junction has no length, a road's coordinates have Z values (of 0),
    and four sections of a road are in GDA94, 1.57 m from where they should be (the shift from
    GDA94 to GDA2020 there).
    """
    # The grid's edges, each with its road and the key of its fault (if any)
    edges: dict[tuple, Any] = {}
    for j, road in enumerate(AU_EAST_WEST):
        for i in range(len(AU_NORTH_SOUTH) - 1):
            if not au_missing(i, j, False):
                edges["east", i, j] = (road, au_junction(i, j), au_junction(i + 1, j))
    for i, road in enumerate(AU_NORTH_SOUTH):
        for j in range(len(AU_EAST_WEST) - 1):
            if not au_missing(i, j, True):
                edges["north", i, j] = (road, au_junction(i, j), au_junction(i, j + 1))
    lines = {key: shapely.LineString(ends) for key, (_, *ends) in edges.items()}

    # The crossroads loaded as two roads, each from the junction before it to the one after
    for i, j in AU_CROSSROADS:
        for key, before in [
            (("east", i, j), ("east", i - 1, j)),
            (("north", i, j), ("north", i, j - 1)),
        ]:
            road, start, _ = edges.pop(before)
            lines.pop(before)
            _, _, end = edges[key]
            lines[key] = shapely.LineString([start, end])

    # The highways, split where they cross the grid and each other (and the grid's roads split
    # there too), except at the bridge, where the highway is split either side of the road
    highways = {road: au_highway(*shape) for road, shape in AU_HIGHWAYS.items()}
    cuts: dict[Any, list] = {key: [] for key in [*lines, *highways]}
    bridge = None
    for road, highway in highways.items():
        for key, line in [*lines.items(), *highways.items()]:
            if key == road or not highway.intersects(line):
                continue
            for point in shapely.get_parts(highway.intersection(line)):
                point = tuple(np.round(shapely.get_coordinates(point)[0], 2))
                if (road, key) == AU_BRIDGE:
                    along = highway.project(shapely.Point(point))
                    for d in (along - AU_BRIDGE_HALF, along + AU_BRIDGE_HALF):
                        end = shapely.get_coordinates(highway.interpolate(d))[0]
                        cuts[road].append(tuple(np.round(end, 2)))
                    bridge = cuts[road][-2:]
                    continue
                cuts[road].append(point)
                if key not in highways:
                    cuts[key].append(point)

    rows = []
    for key, line in [*lines.items(), *highways.items()]:
        if key in highways:
            road, kind = key, "highway"
        else:
            road = edges[key][0]
            kind = "main road" if road in AU_MAIN_ROADS else "local road"
        pieces = split_at(line, cuts[key])
        for piece in pieces:
            ends = [tuple(c) for c in shapely.get_coordinates(piece)[[0, -1]]]
            layer = 1 if key in highways and bridge is not None and ends == bridge else 0
            rows.append([road, kind, layer, piece, key if len(pieces) == 1 else None])

    # The tracks, from a junction into the bush to its north-east
    tracks = iter(AU_TRACKS)
    for i, j in AU_TRACK_JUNCTIONS:
        x, y = au_junction(i, j)
        track = shapely.LineString([(x, y), (x + 260, y + 170), (x + 540, y + 240)])
        rows.append([next(tracks), "track", 0, track, None])

    # The faults on the grid's edges (each of which is a single row)
    row_of = {row[4]: row for row in rows if row[4] is not None}
    for (i, j), metres in [*AU_UNDERSHOOTS.items(), *AU_OVERSHOOTS.items()]:
        key, starts = au_stem(i, j)
        # The edge's coordinates, to the junction
        coords = shapely.get_coordinates(row_of[key][3])
        coords = coords[::-1] if starts else coords
        towards = (coords[-1] - coords[-2]) / np.hypot(*(coords[-1] - coords[-2]))
        if (i, j) in AU_UNDERSHOOTS:
            coords[-1] -= metres * towards
        else:
            coords = np.vstack([coords, coords[-1] + metres * towards])
        coords = coords[::-1] if starts else coords
        row_of[key][3] = rounded(shapely.LineString(coords), 2)
    for key in AU_GDA94:
        row_of[key][3] = rounded(shapely.transform(row_of[key][3], lambda c: c - AU_GDA94_SHIFT), 2)
    for row in rows:
        if row[0] == AU_WITH_Z:
            row[3] = shapely.force_3d(row[3])
    key, zigzag = AU_TWICE
    road, kind, layer, line, _ = row_of[key]
    (x0, y0), (x1, y1) = shapely.get_coordinates(line)
    across = np.array([y0 - y1, x1 - x0]) / math.hypot(x1 - x0, y1 - y0)
    coords = [np.array([x0 + k / 8 * (x1 - x0), y0 + k / 8 * (y1 - y0)]) for k in range(9)]
    coords = [
        c + (zigzag if k % 2 else -zigzag) * across * (0 < k < 8) for k, c in enumerate(coords)
    ]
    rows.insert(
        rows.index(row_of[key]) + 1,
        [road, kind, layer, rounded(shapely.LineString(coords), 2), None],
    )
    i, j = AU_NO_LENGTH
    after = row_of["north", i, j]
    rows.insert(
        rows.index(after) + 1,
        [after[0], after[1], 0, shapely.LineString([au_junction(i, j)] * 2), None],
    )

    return pl.DataFrame(
        {
            "road": [road for road, _, _, _, _ in rows],
            "class": [kind for _, kind, _, _, _ in rows],
            "layer": [layer for _, _, layer, _, _ in rows],
            "geometry": [wkt(geometry) for _, _, _, geometry, _ in rows],
        }
    )


# The wind farms of `german_wind_turbines()`, at their places in ETRS89 / UTM zone 32N (in
# metres, rounded to 10 m), with the number of turbines in each, the farm's turn from east (in
# degrees), and its turbines' hub height (in metres) and date of commissioning. They're all
# between 6°E and 12°E, the area of UTM zone 32 (the east of Germany is in zone 33).
DE_FARMS = [
    ("Bredstedt", "Schleswig-Holstein", 498_060, 6_052_510, 24, 10, 100, "2014-11-20"),
    ("Dithmarschen", "Schleswig-Holstein", 501_310, 5_992_420, 28, -25, 92, "2003-06-12"),
    ("Fehmarn", "Schleswig-Holstein", 639_330, 6_037_940, 18, 35, 120, "2016-09-01"),
    ("Schleswig", "Schleswig-Holstein", 545_110, 6_061_630, 16, -5, 108, "2012-04-17"),
    ("Aurich", "Lower Saxony", 399_110, 5_925_630, 26, 20, 135, "2019-12-03"),
    ("Wittmund", "Lower Saxony", 420_550, 5_937_460, 14, -40, 85, "2001-10-25"),
    ("Emsland", "Lower Saxony", 379_800, 5_843_720, 20, 5, 138, "2017-07-14"),
    ("Cuxhaven", "Lower Saxony", 481_540, 5_955_740, 18, 60, 98, "2008-03-28"),
    ("Stade", "Lower Saxony", 516_560, 5_933_490, 12, -15, 111, "2013-08-09"),
    ("Uelzen", "Lower Saxony", 607_500, 5_867_910, 10, 45, 149, "2021-05-20"),
    ("Diepholz", "Lower Saxony", 459_360, 5_827_940, 14, -30, 125, "2015-02-26"),
    ("Helmstedt", "Lower Saxony", 633_120, 5_790_640, 12, 15, 105, "2010-11-11"),
    ("Paderborn", "North Rhine-Westphalia", 479_220, 5_716_590, 30, -10, 164, "2022-10-06"),
    ("Brilon", "North Rhine-Westphalia", 468_700, 5_694_400, 16, 25, 135, "2018-06-21"),
    ("Coesfeld", "North Rhine-Westphalia", 372_800, 5_754_870, 10, -45, 99, "2006-09-14"),
    ("Kleve", "North Rhine-Westphalia", 313_420, 5_731_120, 8, 0, 85, "2002-12-19"),
    ("Prüm", "Rhineland-Palatinate", 318_100, 5_566_200, 14, 30, 140, "2016-03-10"),
    ("Hunsrück", "Rhineland-Palatinate", 381_630, 5_534_380, 22, -20, 141, "2014-07-24"),
    ("Westerwald", "Rhineland-Palatinate", 422_190, 5_608_150, 12, 50, 128, "2011-05-05"),
    ("Rheinhessen", "Rhineland-Palatinate", 431_610, 5_514_600, 16, -35, 100, "2009-10-29"),
    ("Vogelsberg", "Hesse", 514_170, 5_599_800, 18, 15, 149, "2020-08-27"),
    ("Merzig", "Saarland", 336_990, 5_482_140, 8, -50, 138, "2018-11-15"),
    ("Ostalb", "Baden-Württemberg", 584_370, 5_411_420, 10, 40, 160, "2023-04-13"),
    ("Alb", "Baden-Württemberg", 533_310, 5_360_860, 9, -15, 159, "2021-09-30"),
    ("Grabfeld", "Bavaria", 592_680, 5_567_240, 11, 20, 141, "2015-06-18"),
    ("Stendal", "Saxony-Anhalt", 679_260, 5_836_630, 20, -25, 120, "2012-12-06"),
    ("Wanzleben", "Saxony-Anhalt", 661_140, 5_769_210, 16, 55, 105, "2007-04-26"),
    ("Halberstadt", "Saxony-Anhalt", 641_100, 5_749_680, 14, -5, 95, "2005-11-03"),
    ("Sömmerda", "Thuringia", 646_870, 5_668_600, 12, 30, 128, "2017-02-23"),
    ("Meerwind", "North Sea EEZ", 414_310, 6_028_830, 16, -8, 90, "2014-07-03"),
    ("Amrumbank", "North Sea EEZ", 425_560, 6_041_990, 14, 12, 90, "2015-10-15"),
    ("Borkum", "North Sea EEZ", 339_610, 5_991_860, 12, 0, 105, "2018-12-13"),
]

# The spacing of a farm's turbines, along a row and between its rows, on land and at sea
DE_SPACING = {False: (450, 600), True: (800, 900)}

# The faults of `german_wind_turbines()`: the turbine registered twice (by its farm and its place
# in it), the turbine with a second record 2 m away (and how far, east and north), the turbines in
# Gauss–Krüger zone 3 (EPSG:31467, projected from their places here with pyproj), the turbine
# with its easting and northing swapped, and the turbine past the exclusive economic zone (with
# its farm, at 56.55°N 6.95°E, in Danish waters)
DE_TWICE = ("Aurich", 7)
DE_NEARLY_TWICE = (("Stendal", 11), (1.6, 1.2))
DE_GAUSS_KRUGER = {
    ("Paderborn", 4): (3_479_525.5, 5_717_379.0),
    ("Paderborn", 5): (3_479_968.8, 5_717_300.8),
    ("Paderborn", 6): (3_480_412.1, 5_717_222.7),
}
DE_SWAPPED = ("Emsland", 13)
DE_PAST_EEZ = ("Amrumbank", (373_980, 6_269_180))


def farm_layout(n: int, turn: float, offshore: bool) -> list[tuple[float, float]]:
    """The places of a farm's `n` turbines, from its centre: in rows, each row half a space along
    from the last, with the rows turned `turn` degrees from east."""
    along, between = DE_SPACING[offshore]
    per_row = max(2, round(math.sqrt(n) * 1.3))
    places = [
        ((k % per_row) * along + (k // per_row % 2) * along / 2, (k // per_row) * between)
        for k in range(n)
    ]
    x0, y0 = np.mean(places, axis=0)
    cos, sin = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    return [((x - x0) * cos - (y - y0) * sin, (x - x0) * sin + (y - y0) * cos) for x, y in places]


def german_wind_turbines() -> pl.DataFrame:
    """Wind turbines in Germany, in ETRS89 / UTM zone 32N (EPSG:25832), as points in a
    `geometry` column.

    The farms are at real places (on land, and in the North Sea's exclusive economic zone), and
    their turbines are drawn, in rows. Faults: a turbine near Aurich was registered twice, a
    turbine near Stendal has a second record 2 m from the first, three turbines near Paderborn
    have their coordinates in Gauss–Krüger zone 3 (EPSG:31467), whose eastings start with
    3,000,000, a turbine in Emsland has its easting and northing swapped, and a turbine of an
    offshore farm is 230 km to the north, past the exclusive economic zone.
    """
    rows = []
    for farm, state, x, y, n, turn, hub, commissioned in DE_FARMS:
        when = datetime.strptime(commissioned, "%Y-%m-%d").date()
        for k, (dx, dy) in enumerate(farm_layout(n, turn, state == "North Sea EEZ")):
            place = (round(x + dx, 1), round(y + dy, 1))
            place = DE_GAUSS_KRUGER.get((farm, k), place)
            if (farm, k) == DE_SWAPPED:
                place = place[::-1]
            rows.append((state, hub, when, place))
            if (farm, k) == DE_TWICE:
                rows.append((state, hub, when, place))
            if (farm, k) == DE_NEARLY_TWICE[0]:
                (ex, ny) = DE_NEARLY_TWICE[1]
                rows.append((state, hub, when, (round(place[0] + ex, 1), round(place[1] + ny, 1))))
            if (farm, k) == (DE_PAST_EEZ[0], n - 1):
                rows.append((state, hub, when, DE_PAST_EEZ[1]))
    return pl.DataFrame(
        {
            "turbine": [f"WT{k:04d}" for k in range(1, len(rows) + 1)],
            "state": [state for state, _, _, _ in rows],
            "hub_height_m": [hub for _, hub, _, _ in rows],
            "commissioned": [when for _, _, when, _ in rows],
            "geometry": [wkt(shapely.Point(place)) for _, _, _, place in rows],
        },
        schema_overrides={"hub_height_m": pl.Int64, "commissioned": pl.Date},
    )


# ── All of them ───────────────────────────────────────────────────────────────────────────

# Each dataset's frame, and whether it has a `geometry` column of WKT (rather than `lon` and `lat`)
DATASETS: dict[str, tuple[Callable[[], pl.DataFrame], bool]] = {
    "depots": (depots, False),
    "service_zones": (service_zones, True),
    "toronto_roads": (toronto_roads, True),
    "toronto_districts": (toronto_districts, True),
    "weather_stations": (weather_stations, False),
    "pacific_tracks": (pacific_tracks, False),
    "lisbon_parcels": (lisbon_parcels, True),
    "eu_shipments": (eu_shipments, False),
    "china_rail_stations": (china_rail_stations, False),
    "china_rail_lines": (china_rail_lines, True),
    "australia_roads": (australia_roads, True),
    "german_wind_turbines": (german_wind_turbines, True),
}


def csv_text(name: str) -> str:
    """The dataset's CSV file."""
    make, _ = DATASETS[name]
    return make().write_csv(datetime_format="%Y-%m-%d %H:%M:%S")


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
