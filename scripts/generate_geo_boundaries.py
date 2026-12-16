#!/usr/bin/env python3
"""Generate the bundled country boundaries from Natural Earth.

Usage
-----
    # Natural Earth 1:10m Admin 0 - Countries, downloaded from the NACIS CDN:
    python scripts/generate_geo_boundaries.py

    # From a zip (or an unzipped `.shp`) that was already downloaded:
    python scripts/generate_geo_boundaries.py --file ne_10m_admin_0_countries.zip

The script needs geopandas (with pyogrio) and shapely 2. Natural Earth is in the public domain.

Which countries
---------------
Countries are keyed by their ISO 3166-1 alpha-2 code, from Natural Earth's `ISO_A2_EH` column.
Where that is `-99`, a few units are given the code of the country they belong to (Somaliland is
Somalia, Northern Cyprus and the Cyprus buffer zone are Cyprus, and the Guantanamo Bay base is
Cuba), and the rest (indeterminate areas such as Bir Tawil) are left out. The units of a code are
joined into one (multi)polygon.

Simplification
--------------
Each boundary is simplified to 0.01 degrees (about 1 km) with its topology kept, and its
coordinates are snapped to 1e-5 degrees. `col_vals_geo_in_region()` buffers a boundary by 0.05
degrees when it loads it, so points on the coast or on a border pass despite the simplification.

Output
------
Writes `pointblank/data/geo/country_boundaries.xz`: an xz stream holding a JSON header line and
then little-endian int32 arrays that are the parts of shapely's ragged array for the multipolygons
(see `shapely.to_ragged_array()`), in the order of the header's `codes`:

    {"format": 1, "source": "...", "codes": ["AD", "AE", ...], "scale": 100000,
     "counts": {"coords": n, "rings": r, "polygons": p}}
    coords            2n values: x and y in units of 1/scale degree, each the difference from
                      the coordinate before it (the first is from 0)
    ring offsets      r + 1 values: the first coordinate of each ring
    polygon offsets   p + 1 values: the first ring of each polygon
    country offsets   len(codes) + 1 values: the first polygon of each country
"""

from __future__ import annotations

import argparse
import io
import json
import lzma
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

URL = "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries.zip"
OUTPUT = (
    Path(__file__).resolve().parent.parent / "pointblank" / "data" / "geo" / "country_boundaries.xz"
)

# Natural Earth units without an ISO code of their own, and the country they belong to
BELONGS_TO = {"SOL": "SO", "CYN": "CY", "CNM": "CY", "USG": "CU"}

SIMPLIFY = 0.01
PRECISION = 1e-5
SCALE = 100_000


def read_countries(path: Path):
    import geopandas as gpd

    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            version = next(
                (
                    archive.read(name).decode().strip()
                    for name in archive.namelist()
                    if name.endswith("VERSION.txt")
                ),
                None,
            )
        frame = gpd.read_file(f"zip://{path}")
    else:
        version_file = next(path.parent.glob("*VERSION.txt"), None)
        version = version_file.read_text().strip() if version_file else None
        frame = gpd.read_file(path)
    return frame, version


def boundaries(frame) -> dict:
    import shapely

    code = frame["ISO_A2_EH"].where(
        frame["ISO_A2_EH"] != "-99", frame["ADM0_A3"].map(BELONGS_TO).fillna("-99")
    )
    frame = frame.assign(code=code)
    frame = frame[frame["code"] != "-99"]
    result = {}
    for country, units in sorted(frame.groupby("code")):
        geometry = shapely.union_all(units.geometry.values)
        geometry = shapely.simplify(geometry, SIMPLIFY, preserve_topology=True)
        geometry = shapely.set_precision(geometry, PRECISION)
        polygons = [part for part in shapely.get_parts(geometry) if part.geom_type == "Polygon"]
        result[country] = shapely.MultiPolygon(polygons)
    return result


def encode(countries: dict, source: str) -> bytes:
    import shapely

    kind, coords, (ring_offsets, polygon_offsets, country_offsets) = shapely.to_ragged_array(
        list(countries.values())
    )
    assert kind == shapely.GeometryType.MULTIPOLYGON
    quantized = np.round(coords * SCALE).astype(np.int64)
    deltas = np.diff(quantized.reshape(-1), prepend=0).astype("<i4")
    header = {
        "format": 1,
        "source": source,
        "codes": list(countries),
        "scale": SCALE,
        "counts": {
            "coords": len(coords),
            "rings": len(ring_offsets) - 1,
            "polygons": len(polygon_offsets) - 1,
        },
    }
    payload = io.BytesIO()
    payload.write(json.dumps(header).encode() + b"\n")
    for array in (deltas, ring_offsets, polygon_offsets, country_offsets):
        payload.write(np.asarray(array).astype("<i4").tobytes())
    return lzma.compress(payload.getvalue(), preset=9 | lzma.PRESET_EXTREME)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--file", type=Path, help="A downloaded Natural Earth zip or .shp")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as tmp:
        path = args.file
        if path is None:
            path = Path(tmp) / "ne_10m_admin_0_countries.zip"
            print(f"Downloading {URL}", file=sys.stderr)
            urllib.request.urlretrieve(URL, path)
        frame, version = read_countries(path)

    source = "Natural Earth 1:10m Admin 0 - Countries" + (f" {version}" if version else "")
    countries = boundaries(frame)
    data = encode(countries, source)

    # the bundle has to decode to the boundaries it was made from
    from pointblank._geo_region import decode_boundaries

    decoded = decode_boundaries(data)
    assert list(decoded) == list(countries)
    assert all(decoded[code].equals_exact(countries[code], 0) for code in countries)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(data)
    print(f"Wrote {len(countries)} countries ({len(data) / 1e6:.2f} MB) to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
