"""Draw three figures of each dataset of `load_dataset()`, in `assets/dataset-figures/`.

Run from the repository root, after changing anything here or in a dataset:

    .venv/bin/python scripts/dataset_figures.py

- `{slug}.emblem.svg`: a badge for the dataset, in colors and a typeface of its own (one file for
  both themes). The Datasets page links each to the dataset's section.
- `{slug}.portrait.{theme}.svg`: the data itself, in ink with one accent: what the rows hold. The
  `load_dataset()` docstring and the Datasets page show them.
- `{slug}.faults.{theme}.svg`: the same data in gray, with what a validation finds in it in the
  accent, captioned with its steps. The Datasets page shows them, and so do the guide pages that run
  those steps.

The slug is the dataset's name with `-` for `_`. The figures are drawn from the data, and the faults
are the failing rows of validations that run when the script does; `tests/test_dataset_figures.py`
checks that the files are current, and that every dataset has its three. An image can't load fonts,
so the emblems name a typeface and the system ones like it.
"""

from __future__ import annotations

import datetime
import functools
import math
import random
import re
from html import escape
from pathlib import Path
from typing import Any, Callable

import narwhals as nw
import polars as pl
import pyproj
import shapely
import shapely.ops

import pointblank as pb
from pointblank._geo_region import _boundaries

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "dataset-figures"

SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"

# The emblems' typefaces, each with the system typefaces like it
FONTS = {
    "Futura": "Futura, 'Century Gothic', 'Trebuchet MS', sans-serif",
    "Didot": "Didot, 'Bodoni 72', 'Bodoni MT', Georgia, serif",
    "American Typewriter": "'American Typewriter', 'Courier New', serif",
    "Avenir Next": "'Avenir Next', Avenir, 'Segoe UI', sans-serif",
    "Gill Sans": "'Gill Sans', 'Gill Sans MT', Calibri, sans-serif",
    # (Futura for the Latin letters, and a typeface of the system for the Chinese ones)
    "Futura and PingFang": "Futura, 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', "
    "'Noto Sans CJK SC', 'Century Gothic', sans-serif",
    "Mono": MONO,
}

# GitHub's colors for the panel and the text, with an orange accent for what a check finds (and
# how strongly the districts' patches show)
THEMES = {
    "light": {
        "paper": "#ffffff",
        "ink": "#1f2328",
        "muted": "#59636e",
        "gray": "#8b949e",
        "faint": "#d0d7de",
        "accent": "#c2410c",
        "tint": "#f6e4dd",
        "blue": "#2563eb",
        "land": "#eef1f4",
        "landline": "#c9d1d9",
        "zone": "rgba(31,35,40,.05)",
        "patch": "1",
    },
    "dark": {
        "paper": "#0d1117",
        "ink": "#e6edf3",
        "muted": "#9198a1",
        "gray": "#7d8590",
        "faint": "#30363d",
        "accent": "#fb923c",
        "tint": "#3b2417",
        "blue": "#60a5fa",
        "land": "#161b22",
        "landline": "#30363d",
        "zone": "rgba(230,237,243,.05)",
        "patch": ".55",
    },
}

# A card's size (it's drawn at twice this, for the lightbox)
W, H = 360, 240

# The validations' failing rows, all of them
EXTRACT_LIMIT = 1_000_000


def css(t: dict[str, str]) -> str:
    return f"""
text {{ font-family: {SANS}; }}
.frame {{ fill: {t["paper"]}; stroke: {t["faint"]}; }}
.rule {{ stroke: {t["faint"]}; }}
.mono {{ font-family: {MONO}; fill: {t["ink"]}; }}
.dims {{ font-size: 8.5px; fill: {t["muted"]}; }}
.lab {{ font-size: 9.5px; fill: {t["ink"]}; }}
.lab.tiny {{ font-size: 7.5px; }}
.lab.bold {{ font-weight: 650; }}
.lab.dim {{ fill: {t["muted"]}; }}
.lab.acc {{ fill: {t["accent"]}; }}
.lab.blu {{ fill: {t["blue"]}; }}
.lab.bg {{ paint-order: stroke; stroke: {t["paper"]}; stroke-width: 3px; }}
.lab.on {{ fill: {t["paper"]}; }}
.cell {{ font-family: {MONO}; font-size: 8px; fill: {t["ink"]}; }}
.cell.dim {{ fill: {t["gray"]}; }}
.cell.acc {{ fill: {t["accent"]}; font-weight: 700; }}
.tint {{ fill: {t["tint"]}; }}
.grid {{ stroke: {t["faint"]}; stroke-width: .6; fill: none; }}
.dot {{ fill: {t["ink"]}; fill-opacity: .85; }}
.dot.dim {{ fill: {t["gray"]}; fill-opacity: .5; }}
.dot.acc {{ fill: {t["accent"]}; fill-opacity: 1; }}
.ring {{ fill: none; stroke: {t["accent"]}; stroke-width: 1.4; }}
.lead {{ stroke: {t["accent"]}; stroke-width: .9; fill: none; }}
.lead.dash {{ stroke-dasharray: 3 3; }}
.line {{ fill: none; stroke-width: 1.6; stroke-linejoin: round; stroke-linecap: round; }}
.line.thin {{ stroke-width: 1; }}
.line.ink {{ stroke: {t["ink"]}; }}
.line.acc {{ stroke: {t["accent"]}; }}
.line.dim {{ stroke: {t["gray"]}; stroke-opacity: .6; }}
.bar {{ stroke: {t["faint"]}; stroke-width: 1.1; }}
.bar.ink {{ stroke: {t["gray"]}; }}
.bar.acc {{ stroke: {t["accent"]}; stroke-width: 1.6; }}
.tick {{ stroke: {t["gray"]}; stroke-width: .35; }}
.tick.acc {{ stroke: {t["accent"]}; }}
.strip {{ fill: {t["land"]}; }}
.fill.ink {{ fill: {t["ink"]}; }}
.fill.acc {{ fill: {t["accent"]}; }}
.fill.blu {{ fill: {t["blue"]}; }}
.heat {{ fill: {t["accent"]}; }}
.heat.none {{ fill: {t["faint"]}; }}
.lead.thick {{ stroke-width: 1.6; }}
.land {{ fill: {t["land"]}; stroke: {t["landline"]}; stroke-width: .5; }}
.zone {{ fill: {t["zone"]}; stroke: {t["ink"]}; stroke-width: .7; }}
.zone.dim {{ stroke: {t["gray"]}; }}
.zone.acc {{ fill: {t["tint"]}; stroke: {t["accent"]}; stroke-width: 1.1; fill-opacity: .85; }}
.road {{ fill: none; stroke: {t["ink"]}; stroke-width: 1.3; stroke-linecap: round; }}
.road.dim {{ stroke: {t["gray"]}; }}
.road.hw {{ stroke-width: 2.6; }}
.casing {{ fill: none; stroke: {t["paper"]}; stroke-width: 6; }}
.patch {{ stroke: {t["paper"]}; stroke-width: 1.2; fill-opacity: {t["patch"]}; }}
.c1 {{ fill: #c7d2fe; }} .c2 {{ fill: #fde68a; }} .c3 {{ fill: #bbf7d0; }} .c4 {{ fill: #fecaca; }}
.c5 {{ fill: #e9d5ff; }} .c6 {{ fill: #bae6fd; }} .c7 {{ fill: #fed7aa; }}
"""


def n(v: float) -> str:
    """A coordinate, to a tenth."""
    return f"{v:.1f}".rstrip("0").rstrip(".")


def slug(name: str) -> str:
    return name.replace("_", "-")


def label(x: float, y: float, s: str, anchor: str = "start", cls: str = "lab") -> str:
    a = f' text-anchor="{anchor}"' if anchor != "start" else ""
    return f'<text x="{n(x)}" y="{n(y)}" class="{cls}"{a}>{escape(s)}</text>'


def card(t: dict[str, str], title: str, body: str, caption: str, dims: str) -> str:
    """A portrait or a fault card: the figure, then a rule, the caption (code) and a line on it."""
    size = min(9.8, (W - 24) / (0.6 * len(caption)))
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{2 * W}" height="{2 * H}" '
        f'viewBox="0 0 {W} {H}" role="img" aria-label="{escape(title)}">\n'
        f"<title>{escape(title)}</title>\n<style>{css(t)}</style>\n"
        f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="6" class="frame"/>\n'
        f"{body}\n"
        f'<line x1="12" y1="{H - 34}" x2="{W - 12}" y2="{H - 34}" class="rule"/>\n'
        f'<text x="12" y="{H - 20}" class="mono" font-size="{size:.1f}">{escape(caption)}</text>\n'
        f'<text x="12" y="{H - 8}" class="dims">{escape(dims)}</text>\n</svg>\n'
    )


def emblem(
    title: str,
    sub: str,
    bg: str,
    fg: str,
    art: str,
    *,
    font: str,
    size: float,
    alt: str,
    band: float = 0.82,
    band_fill: str | None = None,
) -> str:
    """A round badge: the art, clipped to a disc, under a band with the name and a line on it."""
    band_fill = band_fill or bg
    size = min(size, 178 / (0.6 * len(title)))
    sub_size = min(9.5, 150 / (0.78 * len(sub)))
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="240" height="240" viewBox="0 0 240 240" '
        f'role="img" aria-label="{escape(alt)}">\n<title>{escape(alt)}</title>\n'
        '<defs><clipPath id="disc"><circle cx="120" cy="120" r="112"/></clipPath></defs>\n'
        f'<circle cx="120" cy="120" r="116" fill="{bg}"/>\n'
        f'<g clip-path="url(#disc)">{art}\n'
        f'<rect x="0" y="144" width="240" height="54" fill="{band_fill}" opacity="{band}"/></g>\n'
        f'<circle cx="120" cy="120" r="112" fill="none" stroke="{fg}" stroke-width="2"/>\n'
        f'<circle cx="120" cy="120" r="116" fill="none" stroke="{fg}" stroke-width="0.8" '
        'opacity="0.6"/>\n'
        f'<text x="120" y="168" text-anchor="middle" font-family="{FONTS[font]}" '
        f'font-size="{size:.1f}" font-weight="700" fill="{fg}" style="paint-order:stroke" '
        f'stroke="{band_fill}" stroke-width="5" stroke-linejoin="round">{escape(title)}</text>\n'
        f'<text x="120" y="190" text-anchor="middle" font-family="{FONTS["Avenir Next"]}" '
        f'font-size="{sub_size:.1f}" letter-spacing="1.6" fill="{fg}" style="paint-order:stroke" '
        f'stroke="{band_fill}" stroke-width="4">{escape(sub.upper())}</text>\n</svg>\n'
    )


# ── The data and its faults ───────────────────────────────────────────────────────────────


@functools.cache
def dataset(name: str) -> pl.DataFrame:
    return pb.load_dataset(dataset=name)


@functools.cache
def geo_dataset(name: str) -> Any:
    """The dataset as a GeoDataFrame, with its geometries (and its CRS)."""
    return pb.load_dataset(dataset=name, tbl_type="geopandas")


def failing_reasons(validation: pb.Validate) -> list[dict[int, str]]:
    """The failing rows of each step (0-based), from the step's extract, with the reason each one
    fails (the geo steps give one, the others an empty string)."""
    rows = []
    for info in validation.validation_info:
        extract = validation.get_data_extracts(i=info.i, frame=True)
        found: dict[int, str] = {}
        if extract is not None:
            frame = nw.from_native(extract)
            numbers = [r - 1 for r in frame["_row_num_"]]
            why = frame["pb_reason_"] if "pb_reason_" in frame.columns else [""] * len(numbers)
            found = dict(zip(numbers, why, strict=True))
        assert len(found) == info.n_failed, info.assertion_type
        rows.append(found)
    return rows


def failing(validation: pb.Validate) -> list[set[int]]:
    """The failing rows of each step (0-based), from the step's extract."""
    return [set(found) for found in failing_reasons(validation)]


@functools.cache
def small_table_faults() -> dict[str, set[int]]:
    v = (
        pb.Validate(data=dataset("small_table"))
        .col_vals_not_null(columns="c")
        .rows_distinct()
        .col_vals_not_outlier(columns="d")
        .interrogate(extract_limit=EXTRACT_LIMIT)
    )
    null_c, alike, outlier_d = failing(v)
    return {"c": null_c, "*": alike, "d": outlier_d}


@functools.cache
def game_revenue_faults() -> set[int]:
    v = (
        pb.Validate(data=dataset("game_revenue"))
        .col_vals_gt(columns="item_revenue", value=0.10)
        .interrogate(extract_limit=EXTRACT_LIMIT)
    )
    return failing(v)[0]


@functools.cache
def nycflights_faults() -> set[int]:
    v = (
        pb.Validate(data=dataset("nycflights"))
        .col_vals_not_null(columns="dep_time")
        .interrogate(extract_limit=EXTRACT_LIMIT)
    )
    return failing(v)[0]


# The columns of `global_sales` with missing values (the date's parts are missing with it)
SALES_MISSING = ["product_id", "customer_id", "city", "timestamp"]


@functools.cache
def global_sales_faults() -> dict[str, set[int]]:
    v = (
        pb.Validate(data=dataset("global_sales"))
        .col_vals_not_null(columns=SALES_MISSING)
        .interrogate(extract_limit=EXTRACT_LIMIT)
    )
    return dict(zip(SALES_MISSING, failing(v), strict=True))


RUNS = ["run_1", "run_2", "run_3", "run_4"]


@functools.cache
def training_runs_faults() -> dict[str, set[int]]:
    """The failing rows of `run_4` (0-based, within the run), against the other three."""
    runs = dataset("training_runs")
    reference = [runs.filter(pl.col("run") == run) for run in RUNS[:3]]
    v = (
        pb.Validate(data=runs.filter(pl.col("run") == "run_4"))
        .col_vals_within_runs(columns="loss", runs=reference, keys="step")
        .col_vals_not_outlier(columns="grad_norm", window=20, k=10)
        .interrogate(extract_limit=EXTRACT_LIMIT)
    )
    loss, grad_norm = failing(v)
    return {"loss": loss, "grad_norm": grad_norm}


def is_missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def plural(k: int, word: str) -> str:
    return f"{k:,} {word}" + ("" if k == 1 else "s")


# ── small_table ───────────────────────────────────────────────────────────────────────────

TYPES = {
    pl.Datetime: "datetime",
    pl.Date: "date",
    pl.Int64: "int",
    pl.Float64: "float",
    pl.String: "str",
    pl.Boolean: "bool",
}


def small_table_emblem() -> str:
    df = dataset("small_table")
    art = []
    colors = [
        "#f4d35e",
        "#ee964b",
        "#f95738",
        "#faf0ca",
        "#f4d35e",
        "#ee964b",
        "#faf0ca",
        "#f95738",
    ]
    for i in range(8):
        for j in range(7):
            x, y = 48 + i * 18, 40 + j * 14
            if (i, j) in [(4, 3), (4, 6)]:  # the missing values of `c`
                art.append(
                    f'<rect x="{x}" y="{y}" width="16" height="12" rx="2" fill="none" '
                    'stroke="#faf0ca" stroke-width="1" stroke-dasharray="2 2"/>'
                )
            else:
                fill = colors[i] if j else "#faf0ca"
                art.append(f'<rect x="{x}" y="{y}" width="16" height="12" rx="2" fill="{fill}"/>')
    return emblem(
        "small_table",
        f"{df.height} rows · {df.width} columns",
        "#0d3b66",
        "#faf0ca",
        "".join(art),
        font="Mono",
        size=22,
        alt="The small_table emblem: a grid of colored cells with two of them empty.",
    )


def table_grid(df: pl.DataFrame, faults: dict[tuple[int, str], bool] | None = None) -> str:
    """The table, a row of text for each row; the faults' cells tinted."""
    faults = faults or {}
    weights = {
        "date_time": 11,
        "date": 5.5,
        "a": 2,
        "b": 9.5,
        "c": 2.5,
        "d": 7.5,
        "e": 5.5,
        "f": 4.5,
    }
    xs = [14.0]
    for c in df.columns:
        xs.append(xs[-1] + (W - 28) * weights[c] / sum(weights.values()))
    y0, rh = 22, 13.0
    out = [label(xs[j] + 2, y0 - 6, c, cls="lab bold") for j, c in enumerate(df.columns)]
    for i in range(df.height):
        for j, c in enumerate(df.columns):
            v = df[c][i]
            if v is None:
                s = "∅"
            elif c == "date_time":
                s = str(v)[5:16]
            elif c == "date":
                s = str(v)[5:]
            else:
                s = str(v)[:11]
            fault = faults.get((i, c)) or faults.get((i, "*"))
            if fault:
                out.append(
                    f'<rect x="{n(xs[j])}" y="{n(y0 + i * rh)}" width="{n(xs[j + 1] - xs[j] - 1)}" '
                    f'height="{n(rh - 1.5)}" rx="2" class="tint"/>'
                )
            cls = "cell acc" if fault else ("cell dim" if faults else "cell")
            out.append(
                f'<text x="{n(xs[j] + 2)}" y="{n(y0 + i * rh + 9.3)}" class="{cls}">{escape(s)}</text>'
            )
    return "".join(out)


def small_table_portrait(t: dict[str, str]) -> str:
    df = dataset("small_table")
    types = ", ".join(TYPES[type(dtype)] for dtype in df.schema.values())
    dims = f"{df.height} rows · {df.width} columns: {types}"
    title = (
        f"small_table, all {df.height} rows of its {df.width} columns ({', '.join(df.columns)}), "
        "as a table."
    )
    return card(t, title, table_grid(df), 'pb.load_dataset("small_table")', dims)


def small_table_faults_card(t: dict[str, str]) -> str:
    df = dataset("small_table")
    found = small_table_faults()
    faults = {(i, c): True for c, rows in found.items() for i in rows}
    [d] = found["d"]
    null_c = " and ".join(str(i + 1) for i in sorted(found["c"]))
    alike = " and ".join(str(i + 1) for i in sorted(found["*"]))
    dims = (
        f"c is missing in rows {null_c} · rows {alike} are alike · d of {df['d'][d]} in row {d + 1}"
    )
    title = (
        f"small_table, with what a validation finds: c is missing in rows {null_c} "
        f"(col_vals_not_null), rows {alike} are the same (rows_distinct), and the d of "
        f"{df['d'][d]} in row {d + 1} is an outlier (col_vals_not_outlier)."
    )
    caption = 'col_vals_not_null("c") · rows_distinct() · col_vals_not_outlier("d")'
    return card(t, title, table_grid(df, faults), caption, dims)


# ── game_revenue ──────────────────────────────────────────────────────────────────────────


def game_revenue_emblem() -> str:
    art = [
        '<circle cx="120" cy="92" r="46" fill="#ffd166" stroke="#b8860b" stroke-width="4"/>'
        '<circle cx="120" cy="92" r="36" fill="none" stroke="#b8860b" stroke-width="2" '
        'stroke-dasharray="3 3"/>'
        f'<text x="120" y="108" text-anchor="middle" font-family="{FONTS["American Typewriter"]}" '
        'font-size="44" font-weight="700" fill="#7a5200">$</text>'
    ]
    rng = random.Random(2)
    for _ in range(26):
        x, y = rng.uniform(20, 220), rng.uniform(20, 220)
        if (x - 120) ** 2 + (y - 92) ** 2 < 60**2:
            continue
        art.append(
            f'<rect x="{x:.0f}" y="{y:.0f}" width="5" height="5" fill="#ffd166" opacity="0.5" '
            f'transform="rotate(45 {x:.0f} {y:.0f})"/>'
        )
    return emblem(
        "game revenue",
        "players · sessions · items",
        "#3c096c",
        "#ffd166",
        "".join(art),
        font="American Typewriter",
        size=25,
        alt="The game_revenue emblem: a gold coin with a dollar sign, among scattered gems.",
    )


def game_revenue_plot(t: dict[str, str], faults: set[int] | None) -> tuple[str, dict[str, Any]]:
    """Each purchase at its time (across) and its player (down), sized by its revenue."""
    df = dataset("game_revenue").with_row_index("row")
    first = df.group_by("player_id").agg(pl.col("time").min()).sort("time", "player_id")
    rank = {p: k for k, p in enumerate(first["player_id"])}
    t0, t1 = df["time"].min(), df["time"].max()
    span = (t1 - t0).total_seconds()
    days = (t1.date() - t0.date()).days + 1
    out = []
    for d in range(0, days, 7):
        x = 40 + 300 * d / days
        out.append(f'<line x1="{n(x)}" y1="14" x2="{n(x)}" y2="196" class="grid"/>')
        out.append(
            label(
                x,
                206,
                (t0.date() + datetime.timedelta(days=d)).strftime("%b %-d"),
                "middle",
                "lab dim",
            )
        )
    out.append(label(34, 20, "player", "end", "lab dim"))
    for r in df.sort("time", "row").iter_rows(named=True):
        x = 40 + 300 * (r["time"] - t0).total_seconds() / span
        y = 16 + 178 * rank[r["player_id"]] / len(rank)
        radius = 0.8 + 1.1 * math.sqrt(r["item_revenue"]) / 3
        if faults is None:
            cls = "dot acc" if r["item_type"] == "iap" else "dot"
        else:
            cls = "dot acc" if r["row"] in faults else "dot dim"
        out.append(f'<circle cx="{n(x)}" cy="{n(y)}" r="{n(radius)}" class="{cls}"/>')
    facts = {"rows": df.height, "players": len(rank), "days": days, "cols": df.width - 1}
    return "".join(out), facts


def game_revenue_portrait(t: dict[str, str]) -> str:
    body, f = game_revenue_plot(t, None)
    body += label(W - 14, 24, "● iap", "end", "lab acc") + label(W - 14, 36, "● ad", "end", "lab")
    dims = (
        f"{f['rows']:,} purchases · {f['players']} players · {f['days']} days · {f['cols']} columns"
    )
    title = (
        f"game_revenue: its {f['rows']:,} purchases by {f['players']} players over {f['days']} "
        "days, each a dot at its time (across) and its player (down), sized by its revenue, "
        "with in-app purchases in the accent color and ad views in ink."
    )
    return card(t, title, body, 'pb.load_dataset("game_revenue")', dims)


def game_revenue_faults_card(t: dict[str, str]) -> str:
    faults = game_revenue_faults()
    df = dataset("game_revenue")
    kinds = set(df[sorted(faults)]["item_type"])
    body, f = game_revenue_plot(t, faults)
    body += label(W - 14, 24, f"{len(faults)} of 10 cents or less", "end", "lab acc bg")
    every = f", every one an {next(iter(kinds))}" if len(kinds) == 1 else ""
    dims = f"{len(faults)} purchases of {f['rows']:,} fail{every} view"
    title = (
        f"game_revenue, with the {len(faults)} purchases that col_vals_gt(item_revenue, 0.10) "
        f"fails in the accent color{every} view, among the others in gray."
    )
    return card(t, title, body, 'col_vals_gt("item_revenue", value=0.10)', dims)


# ── nycflights ────────────────────────────────────────────────────────────────────────────


def nycflights_emblem() -> str:
    art = ['<rect x="0" y="0" width="240" height="240" fill="#0b1d3a"/>']
    rng = random.Random(7)
    for _ in range(40):
        art.append(
            f'<circle cx="{rng.uniform(10, 230):.0f}" cy="{rng.uniform(10, 110):.0f}" '
            f'r="{rng.uniform(0.4, 1.3):.1f}" fill="#fff" opacity="0.8"/>'
        )
    x = 0
    while x < 240:
        w, h = rng.choice([10, 12, 14, 18]), rng.choice([30, 40, 50, 60, 72, 90])
        if 104 < x < 120:
            h = 118
        art.append(f'<rect x="{x}" y="{200 - h}" width="{w}" height="{h + 40}" fill="#13294b"/>')
        for wy in range(200 - h + 6, 200, 9):
            if rng.random() < 0.35:
                art.append(f'<rect x="{x + 3}" y="{wy}" width="2" height="3" fill="#ffd166"/>')
        x += w + 1
    art.append(
        '<path d="M 20,120 C 80,110 140,70 200,46" stroke="#fff" stroke-width="1.5" fill="none" '
        'stroke-dasharray="1 5" stroke-linecap="round"/>'
        '<g transform="translate(200,46) rotate(-28)"><path d="M -14,0 L 12,0 L 16,-2 L 12,-3 '
        "L -14,-2 Z M -2,-1 L 4,-12 L 8,-12 L 4,-1 Z M -2,0 L 4,10 L 8,10 L 4,0 Z M -13,-1 "
        'L -12,-7 L -9,-7 L -8,-1 Z" fill="#fff"/></g>'
    )
    origins = " · ".join(sorted(dataset("nycflights")["origin"].unique()))
    year = dataset("nycflights")["year"][0]
    return emblem(
        "nycflights",
        f"{origins} · {year}",
        "#0b1d3a",
        "#ffffff",
        "".join(art),
        font="Futura",
        size=28,
        alt="The nycflights emblem: a plane climbing over a city skyline at night.",
    )


def nycflights_portrait(t: dict[str, str]) -> str:
    df = dataset("nycflights")
    cx, cy = 116, 104
    out = [f'<circle cx="{cx}" cy="{cy}" r="22" class="grid"/>']
    counts = {(o, h): k for o, h, k in df.group_by("origin", "hour").len().iter_rows()}
    by_hour = {h: sum(k for (_, hh), k in counts.items() if hh == h) for h in range(24)}
    most = max(by_hour.values())
    colors = {"EWR": "ink", "JFK": "acc", "LGA": "blu"}

    def wedge(r0: float, r1: float, h: int) -> str:
        a0, a1 = math.radians(h * 15 - 90 + 1), math.radians(h * 15 + 14 - 90)
        return (
            f"M {n(cx + r0 * math.cos(a0))},{n(cy + r0 * math.sin(a0))} "
            f"L {n(cx + r1 * math.cos(a0))},{n(cy + r1 * math.sin(a0))} "
            f"A {n(r1)},{n(r1)} 0 0 1 {n(cx + r1 * math.cos(a1))},{n(cy + r1 * math.sin(a1))} "
            f"L {n(cx + r0 * math.cos(a1))},{n(cy + r0 * math.sin(a1))} "
            f"A {n(r0)},{n(r0)} 0 0 0 {n(cx + r0 * math.cos(a0))},{n(cy + r0 * math.sin(a0))} Z"
        )

    for h in range(24):
        r = 24.0
        for origin, color in colors.items():
            k = counts.get((origin, h), 0)
            if k:
                r1 = r + 54 * k / most
                out.append(f'<path d="{wedge(r, r1, h)}" class="fill {color}"/>')
                r = r1
    for h, s in [(0, "midnight"), (6, "6 am"), (12, "noon"), (18, "6 pm")]:
        a = math.radians(h * 15 - 90)
        out.append(label(cx + 88 * math.cos(a), cy + 88 * math.sin(a) + 3, s, "middle", "lab dim"))
    out.append(label(236, 70, "flights by the hour", cls="lab bold"))
    out.append(label(236, 81, "they're due to leave", cls="lab bold"))
    for k, (origin, color) in enumerate(colors.items()):
        y = 94 + k * 14
        out.append(f'<rect x="236" y="{y}" width="8" height="8" class="fill {color}"/>')
        out.append(label(248, y + 7, origin))
    year = df["year"][0]
    dims = f"{df.height:,} flights · {df.width} columns · out of EWR, JFK and LGA in {year}"
    title = (
        f"nycflights: its {df.height:,} flights out of New York City in {year}, as a clock of "
        "the hour each was due to leave, stacked by airport (EWR, JFK and LGA)."
    )
    return card(t, title, "".join(out), 'pb.load_dataset("nycflights")', dims)


def nycflights_faults_card(t: dict[str, str]) -> str:
    df = dataset("nycflights")
    faults = nycflights_faults()
    missing = df[sorted(faults)]
    by_day = {(m, d): k for m, d, k in missing.group_by("month", "day").len().iter_rows()}
    most = max(by_day.values())
    year = df["year"][0]
    out = []
    for month in range(1, 13):
        out.append(label(30, 22 + month * 14.5, "JFMAMJJASOND"[month - 1], "end", "lab dim"))
        for day in range(1, 32):
            try:
                datetime.date(year, month, day)
            except ValueError:
                continue
            k = by_day.get((month, day), 0)
            x, y = 36 + (day - 1) * 9.6, 13 + month * 14.5
            if k:
                opacity = 0.12 + 0.88 * (k / most) ** 0.6
                style = f' fill-opacity="{opacity:.2f}"'
                cls = "heat"
            else:
                style, cls = "", "heat none"
            out.append(
                f'<rect x="{n(x)}" y="{n(y)}" width="8.4" height="12.5" rx="1.5" class="{cls}"{style}/>'
            )
    (month, day), k = max(by_day.items(), key=lambda item: item[1])
    worst = datetime.date(year, month, day).strftime("%b %-d")
    x, y = 36 + (day - 1) * 9.6 + 4.2, 13 + month * 14.5 + 6.2
    out.append(f'<circle cx="{n(x)}" cy="{n(y)}" r="7" class="ring"/>')
    dims = (
        f"{len(faults):,} flights with no dep_time (cancelled), {k} of them on {worst} (a blizzard)"
    )
    title = (
        f"nycflights: a calendar of {year}, each day shaded by its flights with no departure time, "
        f"the {len(faults):,} that col_vals_not_null(dep_time) fails. The darkest day is {worst}, "
        f"with {k}, the day of a blizzard."
    )
    return card(t, title, "".join(out), 'col_vals_not_null("dep_time")', dims)


# ── global_sales ──────────────────────────────────────────────────────────────────────────


def global_sales_emblem() -> str:
    art = ['<circle cx="120" cy="112" r="64" fill="#e9f5f2" stroke="#1b4332" stroke-width="2.5"/>']
    for dx in (-40, -16, 16, 40):
        art.append(
            f'<ellipse cx="120" cy="112" rx="{abs(dx)}" ry="64" fill="none" stroke="#1b4332" '
            'stroke-width="0.8"/>'
        )
    for dy in (-40, -16, 16, 40):
        rx = math.sqrt(64**2 - dy**2)
        art.append(
            f'<line x1="{120 - rx:.0f}" y1="{112 + dy}" x2="{120 + rx:.0f}" y2="{112 + dy}" '
            'stroke="#1b4332" stroke-width="0.8"/>'
        )
    for a, b, color in [
        ((70, 92), (172, 84), "#e63946"),
        ((80, 140), (166, 120), "#f4a261"),
        ((96, 70), (150, 150), "#2a9d8f"),
    ]:
        mx, my = (a[0] + b[0]) / 2, min(a[1], b[1]) - 44
        art.append(
            f'<path d="M {a[0]},{a[1]} Q {n(mx)},{my} {b[0]},{b[1]}" stroke="{color}" '
            'stroke-width="3.5" fill="none" stroke-linecap="round"/>'
            f'<circle cx="{a[0]}" cy="{a[1]}" r="4" fill="{color}"/>'
            f'<circle cx="{b[0]}" cy="{b[1]}" r="4" fill="{color}"/>'
        )
    df = dataset("global_sales")
    regions = df["region"].n_unique()
    words = {3: "three", 4: "four", 5: "five"}
    return emblem(
        "global sales",
        f"{words.get(regions, regions)} regions · {df.height:,} orders",
        "#fefae0",
        "#1b4332",
        "".join(art),
        font="Didot",
        size=30,
        alt="The global_sales emblem: a globe with three trade routes arcing over it.",
    )


REGION_COLORS = {"North America": "ink", "Europe": "acc", "Asia Pacific": "blu"}


def global_sales_portrait(t: dict[str, str]) -> str:
    df = dataset("global_sales")
    by_country = (
        df.drop_nulls(["region", "country", "revenue"])
        .group_by("region", "country")
        .agg(pl.col("revenue").sum())
        .sort("revenue", "country", descending=[True, False])
    )
    regions = (
        by_country.group_by("region")
        .agg(pl.col("revenue").sum())
        .sort("revenue", "region", descending=[True, False])
    )
    total = regions["revenue"].sum()
    out, x, width, height, y0 = [], 14.0, W - 28, 176, 18
    for r in regions.iter_rows(named=True):
        w = width * r["revenue"] / total
        y = float(y0)
        for c in by_country.filter(pl.col("region") == r["region"]).iter_rows(named=True):
            h = height * c["revenue"] / r["revenue"]
            out.append(
                f'<rect x="{n(x + 1)}" y="{n(y + 1)}" width="{n(w - 2)}" height="{n(h - 2)}" '
                f'rx="2" class="fill {REGION_COLORS[r["region"]]}"/>'
            )
            out.append(label(x + 6, y + 13, c["country"], cls="lab on"))
            out.append(label(x + 6, y + 24, f"{c['revenue'] / 1e6:.1f}M", cls="lab tiny on"))
            y += h
        out.append(label(x + w / 2, y0 - 5, r["region"], "middle", "lab bold"))
        x += w
    dims = f"{df.height:,} orders · {df.width} columns · revenue by region and country"
    title = (
        f"global_sales: the revenue of its {df.height:,} orders, as a treemap by region ("
        + ", ".join(regions["region"])
        + ") and country."
    )
    return card(t, title, "".join(out), 'pb.load_dataset("global_sales")', dims)


def global_sales_faults_card(t: dict[str, str]) -> str:
    df = dataset("global_sales")
    faults = global_sales_faults()
    parts = ["quarter", "month", "year"]
    # The date's parts are missing in the same rows as the date
    for part in parts:
        assert (
            set(df.with_row_index("row").filter(pl.col(part).is_null())["row"])
            == faults["timestamp"]
        )
    out = []
    x0, x1, pitch = 96, W - 54, 44
    for k, column in enumerate(SALES_MISSING):
        y = 22 + k * pitch
        rows = faults[column]
        out.append(label(x0 - 8, y + 16, column, "end", "lab bold"))
        if column == "timestamp":
            out.append(label(x0 - 8, y + 27, "+ " + ", ".join(parts), "end", "lab tiny dim"))
        out.append(f'<rect x="{x0}" y="{y}" width="{x1 - x0}" height="28" rx="2" class="strip"/>')
        for i in sorted(rows):
            x = x0 + (x1 - x0) * (i + 0.5) / df.height
            out.append(
                f'<line x1="{n(x)}" y1="{y + 2}" x2="{n(x)}" y2="{y + 26}" class="tick acc"/>'
            )
        out.append(label(x1 + 6, y + 18, f"{len(rows)}", cls="lab acc"))
    out.append(label(x0, 200, "row 1", cls="lab tiny dim"))
    out.append(label(x1, 200, f"row {df.height:,}", "end", "lab tiny dim"))
    total = len(set().union(*faults.values()))
    dims = f"{total:,} of {df.height:,} orders miss one of these, all through the table"
    title = (
        "global_sales: its rows from first to last, with a tick at each missing value that "
        "col_vals_not_null() finds: "
        + ", ".join(f"{len(faults[c])} in {c}" for c in SALES_MISSING)
        + " (whose quarter, month and year are missing with it), spread all through the table."
    )
    caption = "col_vals_not_null(" + str(SALES_MISSING).replace("'", '"') + ")"
    return card(t, title, "".join(out), caption, dims)


# ── training_runs ─────────────────────────────────────────────────────────────────────────


def training_runs_emblem() -> str:
    art = []
    colors = ["#80ffdb", "#64dfdf", "#48bfe3", "#ff6b6b"]
    for gx in range(30, 230, 24):
        art.append(
            f'<line x1="{gx}" y1="20" x2="{gx}" y2="150" stroke="#80ffdb" stroke-width="0.3" '
            'opacity="0.4"/>'
        )
    for k, color in enumerate(colors):
        points = []
        for i in range(60):
            x = 24 + i * 3.3
            y = 40 + 80 * (1 - math.exp(-i / (10 + k * 2))) + k * 6
            if k == 3 and i == 33:
                y -= 46
            if k == 3 and i > 42:
                y -= (i - 42) * 1.9
            points.append(f"{n(x)},{n(y)}")
        art.append(
            f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" '
            f'stroke-width="{2.6 if k == 3 else 1.8}" stroke-linejoin="round"/>'
        )
    return emblem(
        "training_runs",
        "four runs · one goes wrong",
        "#0a0f1f",
        "#80ffdb",
        "".join(art),
        font="Mono",
        size=21,
        alt="The training_runs emblem: four curves on a dark grid, three alike and one in red that "
        "spikes and veers off.",
    )


def polyline(points: list[tuple[float, float]], cls: str) -> str:
    return f'<polyline points="{" ".join(f"{n(x)},{n(y)}" for x, y in points)}" class="{cls}"/>'


def segments(steps: list[int], values: list[Any]) -> list[list[tuple[int, float]]]:
    """The runs of values that aren't missing."""
    out: list[list[tuple[int, float]]] = [[]]
    for step, v in zip(steps, values, strict=True):
        if is_missing(v):
            out.append([])
        else:
            out[-1].append((step, v))
    return [s for s in out if s]


def training_runs_portrait(t: dict[str, str]) -> str:
    df = dataset("training_runs")
    lo_step, hi_step = df["step"].min(), df["step"].max()

    def X(s: float) -> float:
        return 52 + 290 * (s - lo_step) / (hi_step - lo_step)

    out = []
    cap = 6.0  # the bars are cut off at a gradient norm of 6
    for k, run in enumerate(RUNS):
        r = df.filter(pl.col("run") == run)
        y0, height = 18 + k * 46, 38
        steps = r["step"].to_list()
        for step, g in zip(steps, r["grad_norm"], strict=True):
            h = min(g, cap) / cap * height
            cls = "bar acc" if g > cap else "bar"
            out.append(
                f'<line x1="{n(X(step))}" y1="{n(y0 + height)}" x2="{n(X(step))}" '
                f'y2="{n(y0 + height - h)}" class="{cls}"/>'
            )
        loss = r["loss"].to_list()
        known = [v for v in loss if not is_missing(v)]
        lo, hi = min(known), max(known)
        for seg in segments(steps, loss):
            points = [(X(s), y0 + height * (1 - (v - lo) / (hi - lo))) for s, v in seg]
            out.append(polyline(points, f"line thin {'acc' if run == 'run_4' else 'ink'}"))
        out.append(
            label(46, y0 + height / 2 + 3, run, "end", "lab acc" if run == "run_4" else "lab")
        )
    out.append(label(342, 14, "loss (line) over grad_norm (bars)", "end", "lab dim"))
    each = df.height // len(RUNS)
    dims = f"{df.height} rows · {df.width} columns · {each} steps for each of {len(RUNS)} runs"
    title = (
        f"training_runs: the loss and the gradient norm of its {len(RUNS)} runs, step by step, one "
        "lane each. run_4, in the accent color, has a gradient norm spike."
    )
    return card(t, title, "".join(out), 'pb.load_dataset("training_runs")', dims)


def training_runs_faults_card(t: dict[str, str]) -> str:
    df = dataset("training_runs")
    faults = training_runs_faults()
    runs = {run: df.filter(pl.col("run") == run) for run in RUNS}
    r4 = runs["run_4"]
    steps = r4["step"].to_list()
    lo_step, hi_step = steps[0], steps[-1]

    def X(s: float) -> float:
        return 40 + 300 * (s - lo_step) / (hi_step - lo_step)

    out = []
    # The loss, as a share of the mean of the other runs' at the step
    mean = [sum(runs[run]["loss"][i] for run in RUNS[:3]) / 3 for i in range(len(steps))]
    shares = {run: [v / m for v, m in zip(runs[run]["loss"], mean, strict=True)] for run in RUNS}
    lo, hi = 0.97, max(v for v in shares["run_4"] if not is_missing(v)) + 0.01

    def Y(v: float) -> float:
        return 92 - 62 * (v - lo) / (hi - lo)

    nan_at = [steps[i] for i in sorted(faults["loss"]) if is_missing(r4["loss"][i])]
    drifting = [steps[i] for i in sorted(faults["loss"]) if not is_missing(r4["loss"][i])]
    if drifting:
        out.append(
            f'<rect x="{n(X(drifting[0]))}" y="22" width="{n(X(hi_step) - X(drifting[0]))}" '
            'height="76" class="tint"/>'
        )
        out.append(label(X(hi_step) - 3, 94, f"outside from {drifting[0]}", "end", "lab acc"))
    for run in RUNS[:3]:
        out.append(
            polyline(
                [(X(s), Y(v)) for s, v in zip(steps, shares[run], strict=True)], "line thin dim"
            )
        )
    for seg in segments(steps, shares["run_4"]):
        out.append(polyline([(X(s), Y(v)) for s, v in seg], "line thin ink"))
    for i in sorted(faults["loss"]):
        if not is_missing(shares["run_4"][i]):
            out.append(
                f'<circle cx="{n(X(steps[i]))}" cy="{n(Y(shares["run_4"][i]))}" r="1.3" class="dot acc"/>'
            )
    for step in nan_at:
        out.append(f'<line x1="{n(X(step))}" y1="26" x2="{n(X(step))}" y2="96" class="lead dash"/>')
        out.append(label(X(step) - 4, 92, f"NaN at {step}", "end", "lab acc"))
    out.append(label(34, 34, "loss", "end", "lab dim"))
    out.append(label(34, 44, "÷ mean", "end", "lab tiny dim"))

    # The gradient norm
    grad = r4["grad_norm"].to_list()
    most = max(grad)
    for i, (step, g) in enumerate(zip(steps, grad, strict=True)):
        cls = "bar acc" if i in faults["grad_norm"] else "bar ink"
        out.append(
            f'<line x1="{n(X(step))}" y1="150" x2="{n(X(step))}" y2="{n(150 - 40 * g / most)}" '
            f'class="{cls}"/>'
        )
    for i in sorted(faults["grad_norm"]):
        out.append(
            label(X(steps[i]) - 5, 116, f"grad_norm {grad[i]:g} at {steps[i]}", "end", "lab acc")
        )
    out.append(label(34, 128, "grad", "end", "lab dim"))

    # The throughput, with the other runs'
    tps = {run: runs[run]["tokens_per_sec"].to_list() for run in RUNS}
    t_lo = min(min(v) for v in tps.values())
    t_hi = max(max(v) for v in tps.values())

    def Yt(v: float) -> float:
        return 194 - 30 * (v - t_lo) / (t_hi - t_lo)

    for run in RUNS:
        cls = "line thin ink" if run == "run_4" else "line thin dim"
        out.append(polyline([(X(s), Yt(v)) for s, v in zip(steps, tps[run], strict=True)], cls))
    others = sum(sum(tps[run]) for run in RUNS[:3]) / (3 * len(steps))
    own = sum(tps["run_4"]) / len(steps)
    out.append(label(34, 182, "tok/s", "end", "lab dim"))
    speed = f"{own / 1000:.1f}k tok/s, the others {others / 1000:.1f}k"
    out.append(label(X(hi_step) - 2, 160, speed, "end", "lab acc bg"))

    dims = (
        f"run_4: a loss outside the runs at {plural(len(faults['loss']), 'step')}, "
        f"{plural(len(faults['grad_norm']), 'spike')} in grad_norm, and slower"
    )
    title = (
        "training_runs, run_4 against the other three: its loss as a share of their mean, which "
        f"col_vals_within_runs() fails at {len(faults['loss'])} steps (a NaN at "
        f"{', '.join(map(str, nan_at))} and a drift from {drifting[0] if drifting else '-'}); its "
        "gradient norm, which col_vals_not_outlier() fails at "
        + ", ".join(str(steps[i]) for i in sorted(faults["grad_norm"]))
        + f"; and its throughput, {speed}."
    )
    caption = 'col_vals_within_runs("loss", …) · col_vals_not_outlier("grad_norm", …)'
    return card(t, title, "".join(out), caption, dims)


# ── Maps ──────────────────────────────────────────────────────────────────────────────────

Bounds = tuple[float, float, float, float]
Project = Callable[[float, float], tuple[float, float]]

# The map's box in a card: x, y, width, height
MAP_BOX = (12, 12, W - 24, H - 50)

WORDS = {3: "three", 4: "four", 5: "five", 8: "eight", 9: "nine", 12: "twelve"}


def fitter(bounds: Bounds, box: Bounds = MAP_BOX, lonlat: bool = True) -> Project:
    """A projection of the bounds into the box, centered, with north up. For longitude and
    latitude, longitude is scaled by the cosine of the middle latitude, so the map isn't stretched
    across."""
    minx, miny, maxx, maxy = bounds
    x0, y0, w, h = box
    k = math.cos(math.radians((miny + maxy) / 2)) if lonlat else 1.0
    s = min(w / ((maxx - minx) * k), h / (maxy - miny))
    ox, oy = x0 + (w - (maxx - minx) * k * s) / 2, y0 + (h - (maxy - miny) * s) / 2
    return lambda x, y: (ox + (x - minx) * k * s, oy + (maxy - y) * s)


def path(geometry: Any, f: Project) -> str:
    """The SVG path of a geometry's lines and rings (its points are left out)."""
    out = []

    def ring(coords: Any, close: bool) -> None:
        points: list[str] = []
        for x, y, *_ in coords:
            a, b = f(x, y)
            point = f"{n(a)},{n(b)}"
            if not points or point != points[-1]:
                points.append(point)
        if points:
            out.append("M" + " L".join(points) + (" Z" if close else ""))

    def walk(g: Any) -> None:
        if g.geom_type == "Polygon":
            ring(g.exterior.coords, True)
            for interior in g.interiors:
                ring(interior.coords, True)
        elif g.geom_type in ("LineString", "LinearRing"):
            ring(g.coords, False)
        elif hasattr(g, "geoms"):
            for part in g.geoms:
                walk(part)

    if geometry is not None and not geometry.is_empty:
        walk(geometry)
    return " ".join(out)


def on_map(bounds: Bounds, x: float, y: float) -> bool:
    minx, miny, maxx, maxy = bounds
    return minx <= x <= maxx and miny <= y <= maxy


def land(codes: list[str], bounds: Bounds, f: Project, tolerance: float = 0.03) -> str:
    """The countries, simplified (by `tolerance`, in degrees) and cut to the bounds."""
    out = []
    for code in codes:
        outline = shapely.clip_by_rect(_boundaries()[code].simplify(tolerance), *bounds)
        out.append(f'<path d="{path(outline, f)}" class="land"/>')
    return "".join(out)


def flag(x: float, y: float, s: str, dx: float, dy: float, cls: str = "lab acc bg") -> str:
    """A ring in the accent, with a leader to a label (to the left of it if `dx` is negative)."""
    anchor = "end" if dx < 0 else "start"
    return (
        f'<circle cx="{n(x)}" cy="{n(y)}" r="4.5" class="ring"/>'
        f'<line x1="{n(x + 3 * math.copysign(1, dx))}" y1="{n(y + 3 * math.copysign(1, dy))}" '
        f'x2="{n(x + dx)}" y2="{n(y + dy)}" class="lead"/>'
        + label(x + dx + math.copysign(2, dx), y + dy + (3 if dy > 0 else 0), s, anchor, cls)
    )


def cross(x: float, y: float) -> str:
    return (
        f'<path d="M {n(x - 4)},{n(y - 4)} L {n(x + 4)},{n(y + 4)} M {n(x - 4)},{n(y + 4)} '
        f'L {n(x + 4)},{n(y - 4)}" class="lead thick"/>'
    )


def length(metres: float) -> str:
    """A length, in metres (to a decimal, under 10 m) or (under a metre) centimetres."""
    if metres >= 10:
        return f"{metres:,.0f} m"
    if metres >= 1:
        return f"{metres:.1f}".removesuffix(".0") + " m"
    return f"{metres * 100:.0f} cm"


def where(reason: str) -> tuple[float, float]:
    """The place that a step's reason names: "... at (x, y) ..."."""
    match = re.search(r"\((-?[\d.]+), (-?[\d.]+)\)", reason)
    assert match, reason
    return float(match[1]), float(match[2])


def listing(names: list[str]) -> str:
    """The names, with commas and a final "and"."""
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


@functools.cache
def all_land() -> Any:
    """The land of all the countries, as one outline with no borders between them (each one a
    little bigger, so that no seams are left where the simplified borders don't meet)."""
    return shapely.union_all(
        [g.simplify(0.1).buffer(0.05, quad_segs=2) for g in _boundaries().values()]
    )


def land_outline(bounds: Bounds, tolerance: float, min_area: float) -> Any:
    """The land in the bounds, simplified (by `tolerance`, in degrees), with the islands smaller
    than `min_area` (in square degrees) left out, so that a map of a large area stays small."""
    minx, miny, maxx, maxy = bounds
    parts = []
    # (a map past 180° has the land west of -180 moved east, as longitudes in [0, 360))
    for shift in (0, 360):
        if maxx - shift <= -180 or minx - shift >= 180:
            continue
        clipped = shapely.clip_by_rect(all_land(), minx - shift, miny, maxx - shift, maxy)
        moved = shapely.transform(clipped.simplify(tolerance), lambda c: c + (shift, 0.0))
        parts += [g for g in shapely.get_parts(moved) if g.area >= min_area]
    return shapely.multipolygons(parts)


# ── depots ────────────────────────────────────────────────────────────────────────────────

# Ontario and Québec, where the depots and their zones are (longitude and latitude), as wide as
# the map's box is
NEAR_TORONTO = (-86.2, 41.7, -67.0, 49.3)

POINT = pb.geo.point(lon="lon", lat="lat")

# The cities that the portrait names
CITIES = ["Toronto", "Ottawa", "Montréal", "Québec"]


@functools.cache
def depots_faults() -> tuple[dict[int, str], dict[int, str]]:
    """The depots outside Canada, and the ones outside their own zone, with the reasons."""
    v = (
        pb.Validate(data=dataset("depots"))
        .col_vals_geo_in_region(columns=POINT, region="CA")
        .col_vals_geo_in_region(
            columns=POINT,
            region=pb.col("zone"),
            ref_table=geo_dataset("service_zones"),
            ref_column="zone",
        )
        .interrogate(extract_limit=EXTRACT_LIMIT)
    )
    abroad, unzoned = failing_reasons(v)
    return abroad, unzoned


def depots_emblem() -> str:
    art = (
        '<path d="M 0,150 C 40,120 70,160 110,128 S 170,108 240,126 L 240,240 L 0,240 Z" '
        'fill="#7f1d1d" opacity="0.5"/>'
        '<path d="M 20,150 C 60,128 90,150 120,118 S 180,92 222,104" stroke="#fff" '
        'stroke-width="2" fill="none" stroke-dasharray="6 5"/>'
        + "".join(
            f'<circle cx="{x}" cy="{y}" r="5" fill="#fff"/>'
            for x, y in [(20, 150), (120, 118), (222, 104)]
        )
        + '<g transform="translate(120,72)"><path d="M 0,34 C -4,22 -22,8 -22,-8 A 22,22 0 0 1 '
        '22,-8 C 22,8 4,22 0,34 Z" fill="#fff"/><rect x="-11" y="-17" width="22" height="16" '
        'fill="#b91c1c"/><path d="M -13,-17 L 0,-25 L 13,-17 Z" fill="#b91c1c"/></g>'
    )
    return emblem(
        "depots",
        "Ontario · Québec",
        "#b91c1c",
        "#ffffff",
        art,
        font="Futura",
        size=34,
        alt="The depots emblem: a map pin with a depot in it, over a dashed route between three "
        "stops.",
    )


def depots_map(f: Project, usable_only: bool) -> str:
    """The land and the service zones (only the ones that are valid polygons, if `usable_only`)."""
    out = [land(["CA", "US"], NEAR_TORONTO, f)]
    for g in geo_dataset("service_zones").geometry:
        usable = g.is_valid and g.geom_type == "Polygon"
        if not g.is_empty and (usable or not usable_only):
            out.append(f'<path d="{path(g, f)}" class="zone{" dim" if usable_only else ""}"/>')
    return "".join(out)


def depots_portrait(t: dict[str, str]) -> str:
    df = dataset("depots")
    f = fitter(NEAR_TORONTO)
    out = [depots_map(f, usable_only=False)]
    shown = 0
    for r in df.iter_rows(named=True):
        if on_map(NEAR_TORONTO, r["lon"], r["lat"]):
            x, y = f(r["lon"], r["lat"])
            out.append(f'<circle cx="{n(x)}" cy="{n(y)}" r="2.4" class="dot"/>')
            shown += 1
            if r["city"] in CITIES:
                out.append(label(x + 4, y - 4, r["city"], cls="lab tiny bg"))
    zones = geo_dataset("service_zones")
    dims = f"{df.height} rows · {', '.join(df.columns)} · EPSG:4326"
    title = (
        f"depots: {shown} of its {df.height} depots on a map of Ontario and Québec, over the "
        f"{len(zones)} service zones that they're in (the other {df.height - shown} are off the "
        "map)."
    )
    return card(t, title, "".join(out), 'pb.load_dataset("depots")', dims)


def depots_faults_card(t: dict[str, str]) -> str:
    df = dataset("depots")
    abroad, unzoned = depots_faults()
    f = fitter(NEAR_TORONTO)
    out = [depots_map(f, usable_only=True)]
    off, off_cities = [], []
    for i, r in enumerate(df.iter_rows(named=True)):
        if not on_map(NEAR_TORONTO, r["lon"], r["lat"]):
            if i in abroad or i in unzoned:
                # (the reason says how a point would be inside, e.g. with lat/lon swapped)
                reason = abroad.get(i) or unzoned[i]
                at = f"({r['lat']:g}, {r['lon']:g})"
                why = reason.split("inside with ")[1] if "inside with " in reason else at
                off.append(f"{r['city']}: {why}")
                off_cities.append(r["city"])
            continue
        x, y = f(r["lon"], r["lat"])
        if i in abroad:
            out.append(f'<circle cx="{n(x)}" cy="{n(y)}" r="2.6" class="dot acc"/>')
            out.append(label(x + 4, y - 4, r["city"], cls="lab acc bg"))
        else:
            out.append(f'<circle cx="{n(x)}" cy="{n(y)}" r="2.4" class="dot dim"/>')
            if i in unzoned:
                out.append(f'<circle cx="{n(x)}" cy="{n(y)}" r="4.5" class="ring"/>')
    # (northern Ontario, at the top left, has no depots or zones)
    out.append(label(14, 24, "● outside Canada", cls="lab acc bg"))
    out.append(label(14, 36, "○ outside its own zone", cls="lab acc bg"))
    out.append(label(14, 54, "off the map:", cls="lab bold acc bg"))
    for k, line in enumerate(off):
        out.append(label(14, 54 + 10 * (k + 1), line, cls="lab tiny acc bg"))

    own = sorted(set(unzoned) - set(abroad))
    on = [df["city"][i] for i in sorted(abroad) if on_map(NEAR_TORONTO, df["lon"][i], df["lat"][i])]
    dims = (
        f"{len(abroad)} depots outside Canada, {len(off)} of them off the map · {len(own)} more "
        "outside their own zones"
    )
    title = (
        f"depots, with what a validation finds: the {len(abroad)} depots outside Canada "
        f'(col_vals_geo_in_region(region="CA")), {listing(on)} on the map and '
        f"{listing(off_cities)} off it; and the {len(own)} more outside their own zones "
        '(region=pb.col("zone")), ringed: '
        + listing([df["city"][i] for i in own])
        + ". The zones that aren't valid polygons aren't drawn, since they can't be used."
    )
    caption = 'col_vals_geo_in_region(…, region="CA") · …(region=pb.col("zone"), …)'
    return card(t, title, "".join(out), caption, dims)


# ── service_zones ─────────────────────────────────────────────────────────────────────────


@functools.cache
def service_zones_faults() -> tuple[dict[int, str], dict[int, str], dict[int, str]]:
    v = (
        pb.Validate(data=geo_dataset("service_zones"))
        .col_vals_geo_valid(columns="geometry")
        .col_vals_geo_type(columns="geometry", types=["Polygon", "MultiPolygon"])
        .col_vals_ge(columns=pb.geo.n_points("geometry"), value=5)
        .interrogate(extract_limit=EXTRACT_LIMIT)
    )
    valid, kind, points = failing_reasons(v)
    return valid, kind, points


def service_zones_emblem() -> str:
    art = "".join(
        f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{color}" opacity="0.55" stroke="#073b4c" '
        'stroke-width="1.5"/>'
        for cx, cy, r, color in [
            (86, 86, 50, "#06d6a0"),
            (150, 80, 44, "#118ab2"),
            (118, 128, 46, "#ffd166"),
            (170, 132, 30, "#ef476f"),
        ]
    ) + (
        '<path d="M 40,52 L 70,40 L 60,70 Z" fill="none" stroke="#073b4c" stroke-width="1.5" '
        'stroke-dasharray="3 3"/>'
    )
    zones = geo_dataset("service_zones")
    return emblem(
        "service zones",
        f"{WORDS.get(len(zones), len(zones))} polygons",
        "#f1faee",
        "#073b4c",
        art,
        font="Gill Sans",
        size=30,
        alt="The service_zones emblem: four overlapping colored circles, and a dashed triangle.",
    )


def anchor_point(g: Any) -> Any:
    """Where a geometry's label goes (inside it, if it's a valid polygon)."""
    return g.representative_point() if g.is_valid else g.envelope.centroid


# The zones whose names go beside them rather than in them (the zones around Toronto are close
# together, and so are the Montréal and Estrie zones)
ZONE_SIDES = {
    "Central": "above",
    "Waterloo": "left",
    "Hamilton-Niagara": "below",
    "Estrie": "below",
    "Saguenay": "left",
}


def zone_label(zone: str, g: Any, s: str, f: Project, cls: str) -> str:
    minx, miny, maxx, maxy = g.bounds
    side = ZONE_SIDES.get(zone)
    if side == "above":
        x, y = f((minx + maxx) / 2, maxy)
        return label(x, y - 3, s, "middle", cls)
    if side == "below":
        x, y = f((minx + maxx) / 2, miny)
        return label(x, y + 9, s, "middle", cls)
    if side == "left":
        x, y = f(minx, (miny + maxy) / 2)
        return label(x - 3, y + 3, s, "end", cls)
    x, y = f(*anchor_point(g).coords[0])
    return label(x, y + 3, s, "middle", cls)


def service_zones_portrait(t: dict[str, str]) -> str:
    zones = geo_dataset("service_zones")
    f = fitter(NEAR_TORONTO)
    out = [land(["CA", "US"], NEAR_TORONTO, f)]
    labels = []
    for zone, g in zip(zones["zone"], zones.geometry, strict=True):
        if g.is_empty:
            continue
        out.append(f'<path d="{path(g, f)}" class="zone"/>')
        labels.append(zone_label(zone, g, zone, f, "lab tiny bg"))
    empty = int(zones.geometry.is_empty.sum())
    dims = f"{len(zones)} rows · zone, geometry · EPSG:4326"
    title = (
        f"service_zones: its {len(zones)} zones on a map of Ontario and Québec, each with its name"
        + (f" ({plural(empty, 'zone')} empty, with nothing to draw)" if empty else "")
        + "."
    )
    return card(t, title, "".join(out + labels), 'pb.load_dataset("service_zones")', dims)


def service_zones_faults_card(t: dict[str, str]) -> str:
    zones = geo_dataset("service_zones")
    valid, kind, points = service_zones_faults()
    f = fitter(NEAR_TORONTO)
    out = [land(["CA", "US"], NEAR_TORONTO, f)]
    labels, empty, found = [], [], []
    for i, (zone, g) in enumerate(zip(zones["zone"], zones.geometry, strict=True)):
        if i in valid:
            why = "crosses itself" if "self-intersection" in valid[i] else valid[i]
        elif i in kind:
            why = f"a {g.geom_type}"
        elif i in points:
            why = f"{shapely.get_num_coordinates(g)} points"
        else:
            why = None
        if why:
            found.append(f"{zone} ({why})")
        if g.is_empty:
            empty.append(f"{zone}: {why}")
            continue
        out.append(f'<path d="{path(g, f)}" class="zone {"acc" if why else "dim"}"/>')
        if why:
            labels.append(zone_label(zone, g, f"{zone}: {why}", f, "lab tiny acc bg"))
    for k, line in enumerate(empty):
        labels.append(label(14, 24 + 12 * k, line, cls="lab acc bg"))
    dims = f"{len(found)} of {len(zones)} zones aren't polygons that can be used as a region"
    title = (
        "service_zones, with what a validation finds, in the accent color: "
        + listing(found)
        + "; that is, zones that aren't valid (col_vals_geo_valid), aren't polygons "
        "(col_vals_geo_type) or have too few points to be more than a triangle (col_vals_ge of "
        "n_points)."
    )
    caption = "col_vals_geo_valid() · col_vals_geo_type(…) · col_vals_ge(n_points(…), 5)"
    return card(t, title, "".join(out + labels), caption, dims)


# ── toronto_roads ─────────────────────────────────────────────────────────────────────────


def at_grade(table: Any) -> Any:
    """The roads that aren't on a bridge."""
    return table[table["layer"] == 0]


@functools.cache
def toronto_roads_faults() -> tuple[dict[int, str], dict[int, str]]:
    v = (
        pb.Validate(data=geo_dataset("toronto_roads"))
        .col_vals_geo_not_dangling(columns="geometry", tolerance=1)
        .col_vals_geo_noded(columns="geometry", pre=at_grade)
        .interrogate(extract_limit=EXTRACT_LIMIT)
    )
    dangling, unnoded = failing_reasons(v)
    return dangling, unnoded


def toronto_roads_emblem() -> str:
    art = ['<rect width="240" height="240" fill="#2b2d42"/>']
    for i in range(-2, 12):
        x = i * 24
        art.append(
            f'<line x1="{x}" y1="0" x2="{x + 30}" y2="240" stroke="#8d99ae" '
            f'stroke-width="{3 if i % 4 == 0 else 1.2}"/>'
        )
    for j in range(12):
        y = j * 22
        art.append(
            f'<line x1="0" y1="{y}" x2="240" y2="{y - 12}" stroke="#8d99ae" '
            f'stroke-width="{3 if j % 4 == 1 else 1.2}"/>'
        )
    art.append(
        '<line x1="0" y1="196" x2="240" y2="150" stroke="#ffd60a" stroke-width="4"/>'
        '<g fill="#edf2f4"><rect x="117" y="20" width="6" height="120"/>'
        '<rect x="119" y="2" width="2" height="20"/><ellipse cx="120" cy="60" rx="11" ry="5"/>'
        '<rect x="113" y="56" width="14" height="8" rx="2"/>'
        '<path d="M 110,140 L 116,90 L 124,90 L 130,140 Z"/></g>'
    )
    return emblem(
        "toronto roads",
        "lines that should meet",
        "#2b2d42",
        "#ffd60a",
        "".join(art),
        font="Futura",
        size=28,
        alt="The toronto_roads emblem: a street grid at night, an expressway in yellow, and the CN "
        "Tower.",
    )


def roads_projection() -> Project:
    minx, miny, maxx, maxy = (float(v) for v in geo_dataset("toronto_roads").total_bounds)
    # (with room at the top for the names of the roads that run north)
    pad, top = 400, 1100
    return fitter((minx - pad, miny - pad, maxx + pad, maxy + top), lonlat=False)


def vertical_label(x: float, y: float, s: str, cls: str) -> str:
    """A label that reads up from the point, centered on it across."""
    return (
        f'<text transform="translate({n(x + 2.5)},{n(y)}) rotate(-90)" class="{cls}">'
        f"{escape(s)}</text>"
    )


def roads_drawn(f: Project, dim: bool) -> tuple[list[str], list[str]]:
    """The roads (a bridge over the others, on a casing), and their names. A road that runs
    across is named at its west end; one that runs north and south is named past its end that
    meets no other road, so that its name is in the clear."""
    roads = geo_dataset("toronto_roads")
    lines, names = [], []
    for i, (road, layer, g) in enumerate(
        zip(roads["road"], roads["layer"], roads.geometry, strict=True)
    ):
        cls = "road dim" if dim else "road"
        if layer:
            lines.append(f'<path d="{path(g, f)}" class="casing"/>')
            cls += " hw"
        lines.append(f'<path d="{path(g, f)}" class="{cls}"/>')
        minx, miny, maxx, maxy = g.bounds
        name_cls = "lab tiny dim bg" if dim else "lab tiny bg"
        if maxx - minx > maxy - miny:
            x, y = f(minx, maxy)
            names.append(label(x + 4, y + (10 if layer else -3), road, cls=name_cls))
            continue
        others = shapely.union_all([h for j, h in enumerate(roads.geometry) if j != i])
        if shapely.Point(minx, maxy).distance(others) > 10:
            x, y = f(minx, maxy)
            names.append(vertical_label(x, y - 4, road, name_cls))
        else:
            x, y = f(minx, miny)
            names.append(label(x, y + 9, road, "middle", name_cls))
    return lines, names


def toronto_roads_portrait(t: dict[str, str]) -> str:
    roads = geo_dataset("toronto_roads")
    lines, names = roads_drawn(roads_projection(), dim=False)
    bridges = list(roads.loc[roads["layer"] > 0, "road"])
    dims = f"{len(roads)} rows · road, layer, geometry · EPSG:32617"
    title = (
        f"toronto_roads: its {len(roads)} roads of downtown Toronto, each with its name, with "
        f"{listing(bridges)} on a bridge over the others (layer 1)."
    )
    return card(t, title, "".join(lines + names), 'pb.load_dataset("toronto_roads")', dims)


def toronto_roads_faults_card(t: dict[str, str]) -> str:
    roads = geo_dataset("toronto_roads")
    dangling, unnoded = toronto_roads_faults()
    f = roads_projection()
    lines, names = roads_drawn(f, dim=True)
    out = lines + names
    ends, found = [], []
    for i, reason in sorted(dangling.items()):
        road, g = roads["road"][i], roads.geometry[i]
        end = shapely.Point(where(reason))
        others = shapely.union_all([h for j, h in enumerate(roads.geometry) if j != i])
        gap = end.distance(others)
        # An end that crosses another line before it stops runs past it; one that doesn't, short
        past = g.intersection(end.buffer(2 * gap)).intersects(others)
        ends.append(f"{road}, {length(gap)} {'past' if past else 'short'}")
        found.append(f"{road} ({length(gap)} {'past' if past else 'short'})")
        x, y = f(end.x, end.y)
        # (below the end and to the left of it, if there's room for the label there)
        dx = -10 if x - 12 - 5 * len(ends[-1]) > 8 else 10
        out.append(flag(x, y, ends[-1], dx, 14))
    crossings = sorted({where(reason) for reason in unnoded.values()})
    for p in crossings:
        out.append(cross(*f(*p)))
    # (below the expressway, at the bottom left, is clear)
    out.append(label(14, H - 54, "○ ends that miss", cls="lab acc bg"))
    out.append(label(14, H - 42, "× crossings with no vertex", cls="lab acc bg"))
    failed = [roads["road"][i] for i in sorted(unnoded)]
    dims = (
        f"{plural(len(ends), 'end')} that miss · {plural(len(crossings), 'crossing')} with no "
        f"vertex, on {plural(len(failed), 'road')}"
    )
    title = (
        "toronto_roads, with what a validation finds: the ends that stop short of a road or run "
        f"past it (col_vals_geo_not_dangling(tolerance=1)), {listing(found)}; and the "
        f"{plural(len(crossings), 'crossing')} with no vertex on one of the roads "
        f"(col_vals_geo_noded, with the bridge left out by pre=), on {listing(failed)}."
    )
    caption = "col_vals_geo_not_dangling(tolerance=1) · col_vals_geo_noded(pre=…)"
    return card(t, title, "".join(out), caption, dims)


# ── toronto_districts ─────────────────────────────────────────────────────────────────────


# The width under which a space between districts is a gap (in metres)
GAP_WIDTH = 1


@functools.cache
def toronto_districts_faults() -> tuple[set[int], set[int]]:
    v = (
        pb.Validate(data=geo_dataset("toronto_districts"))
        .col_vals_geo_not_overlapping(columns="geometry")
        .col_vals_geo_coverage(columns="geometry", gap_width=GAP_WIDTH)
        .interrogate(extract_limit=EXTRACT_LIMIT)
    )
    overlapping, coverage = failing(v)
    return overlapping, coverage


def toronto_districts_emblem() -> str:
    rng = random.Random(4)
    palette = ["#e07a5f", "#3d405b", "#81b29a", "#f2cc8f", "#f4f1de", "#b5838d"]
    seeds = shapely.MultiPoint([(rng.uniform(0, 240), rng.uniform(0, 240)) for _ in range(16)])
    cells = shapely.voronoi_polygons(seeds, extend_to=shapely.box(-20, -20, 260, 260), ordered=True)
    art = []
    for k, cell in enumerate(cells.geoms):
        cell = shapely.normalize(shapely.clip_by_rect(cell, 0, 0, 240, 240).buffer(-2))
        art.append(
            f'<path d="{path(cell, lambda x, y: (x, y))}" fill="{palette[k % len(palette)]}" '
            'stroke="#3d405b" stroke-width="1"/>'
        )
    art.append(
        '<path d="M 96,80 L 150,74 L 154,118 L 100,124 Z" fill="none" stroke="#fff" '
        'stroke-width="2" stroke-dasharray="4 3"/>'
    )
    return emblem(
        "districts",
        "Toronto · a patchwork",
        "#3d405b",
        "#f4f1de",
        "".join(art),
        font="Gill Sans",
        size=32,
        alt="The toronto_districts emblem: a patchwork of colored cells, with a dashed outline "
        "across some of them.",
    )


def districts_projection() -> Project:
    minx, miny, maxx, maxy = (float(v) for v in geo_dataset("toronto_districts").total_bounds)
    pad = 300
    return fitter((minx - pad, miny - pad, maxx + pad, maxy + pad), lonlat=False)


def toronto_districts_portrait(t: dict[str, str]) -> str:
    districts = geo_dataset("toronto_districts")
    f = districts_projection()
    colors = {name: f"c{k % 7 + 1}" for k, name in enumerate(dict.fromkeys(districts["district"]))}
    out, labels = [], []
    for name, g in zip(districts["district"], districts.geometry, strict=True):
        out.append(f'<path d="{path(g, f)}" class="patch {colors[name]}"/>')
        x, y = f(*anchor_point(g).coords[0])
        labels.append(label(x, y + 3, name, "middle", "lab tiny"))
    labels = list(dict.fromkeys(labels))  # (a district that's there twice is named once)
    dims = f"{len(districts)} rows · district, geometry · EPSG:32617"
    title = (
        f"toronto_districts: its {len(districts)} delivery districts of Toronto, each a patch of "
        "color with its name."
    )
    return card(t, title, "".join(out + labels), 'pb.load_dataset("toronto_districts")', dims)


def toronto_districts_faults_card(t: dict[str, str]) -> str:
    districts = geo_dataset("toronto_districts")
    overlapping, coverage = toronto_districts_faults()
    names, geoms = list(districts["district"]), list(districts.geometry)
    f = districts_projection()
    out, marks, found = [], [], []
    for name, g in zip(names, geoms, strict=True):
        out.append(f'<path d="{path(g, f)}" class="zone dim"/>')
    for name in dict.fromkeys(names):
        if names.count(name) > 1:
            continue  # (it's named in the accent, below)
        g = geoms[names.index(name)]
        x, y = f(*anchor_point(g).coords[0])
        out.append(label(x, y + 3, name, "middle", "lab tiny dim"))
    # The overlaps: a district that's there twice, a strip, or a sliver too thin to see
    per_metre = f(1, 0)[0] - f(0, 0)[0]
    rows = sorted(overlapping)
    for a, i in enumerate(rows):
        for j in rows[a + 1 :]:
            overlap = geoms[i].intersection(geoms[j])
            if overlap.area == 0:
                continue
            out.append(f'<path d="{path(overlap, f)}" class="zone acc"/>')
            minx, miny, maxx, maxy = overlap.bounds
            width = overlap.area / max(maxx - minx, maxy - miny)
            x, y = f(*overlap.centroid.coords[0])
            if geoms[i].equals(geoms[j]):
                found.append(f"{names[i]} is there twice")
                marks.append(label(x, y + 3, f"{names[i]}, twice", "middle", "lab acc bg"))
            else:
                found.append(f"{names[i]} and {names[j]} overlap by {length(width)}")
                # (a sliver too thin to see is ringed)
                up = width * per_metre < 1
                marks.append(flag(x, y, f"{length(width)} overlap", 12, -14 if up else 14))
    # The gaps: the spaces narrower than the gap width between the districts (what closing their
    # union by half the gap width fills in)
    union = shapely.union_all(geoms)
    half = GAP_WIDTH / 2
    closed = union.buffer(half, join_style="mitre").buffer(-half, join_style="mitre")
    for space in shapely.get_parts(closed.difference(union)):
        if space.area < 1e-6:
            continue
        minx, miny, maxx, maxy = space.bounds
        gap = space.area / max(maxx - minx, maxy - miny)
        # (the districts that it runs along, not the ones that it only touches at a corner)
        sides = [
            names[i]
            for i in sorted(coverage)
            if geoms[i].boundary.intersection(space.boundary).length > 0
        ]
        x, y = f(*space.centroid.coords[0])
        found.append(f"a {length(gap)} gap between {listing(sides)}")
        marks.append(flag(x, y, f"a {length(gap)} gap", 12, -14))
    dims = (
        f"{len(overlapping)} rows overlap · {len(coverage - overlapping)} more on either side of "
        "a gap"
    )
    title = (
        "toronto_districts, with what a validation finds: the districts that overlap "
        "(col_vals_geo_not_overlapping) and that don't tile with no gaps "
        f"(col_vals_geo_coverage(gap_width={GAP_WIDTH})): " + listing(found) + "."
    )
    caption = f"col_vals_geo_not_overlapping() · col_vals_geo_coverage(gap_width={GAP_WIDTH})"
    return card(t, title, "".join(out + marks), caption, dims)


# ── weather_stations ──────────────────────────────────────────────────────────────────────

# The world, from the stations in the Antarctic to the north of Greenland (longitude and latitude)
WORLD = (-180.0, -80.0, 180.0, 85.0)

# The island stations that the portrait names, with where their names go (the leader's end)
ISLAND_STATIONS = {
    "Longyearbyen": (5, -4),
    "Reykjavík": (-5, -4),
    "Honolulu": (5, -4),
    "Suva": (-5, 6),
    "Stanley": (5, 6),
    "Rapa Nui": (5, 6),
    "McMurdo": (-5, -4),
}

# Where the fault card puts the labels of the stations outside their countries (from each one,
# the leader's end), so that the ones close together don't run into each other
STATION_FLAGS = {
    "Atlanta": (-12, -16),
    "Lima": (-12, 14),
    "Accra": (-12, 14),
    "Ouagadougou": (12, 16),
    "Aberdeen": (-12, -12),
    "Kiruna": (12, -12),
    "Hobart": (-12, 14),
}


@functools.cache
def weather_stations_faults() -> dict[int, str]:
    """The stations outside their countries, with the reasons."""
    v = (
        pb.Validate(data=dataset("weather_stations"))
        .col_vals_geo_in_region(columns=POINT, region=pb.col("country"))
        .interrogate(extract_limit=EXTRACT_LIMIT)
    )
    return failing_reasons(v)[0]


def outside_country(reason: str, country: str | None, lon: float, lat: float) -> str:
    """Why a point is outside its country, from the reason that `col_vals_geo_in_region()` gives
    (and, for a point that's just outside, where it is)."""
    if "inside with " in reason:
        return reason.split("inside with ")[1]
    if reason == "missing":
        return "no country code"
    if reason.startswith("region: no boundary"):
        return f"{country} isn't a code"
    if abs(lat) > 90:
        return f"lat {lat:g}, past the pole"
    if (lon, lat) == (0, 0):
        return "at (0, 0)"
    point = shapely.Point(lon, lat)
    for code, outline in _boundaries().items():
        if outline.contains(point):
            return f"in {code}, not {country}"
    return "at sea"


def orthographic(lon: float, lat: float) -> tuple[float, float, bool]:
    """A point on the emblem's globe (centered on the Atlantic), and whether it's on the near side."""
    lon0, lat0 = math.radians(-40), math.radians(20)
    lam, phi = math.radians(lon) - lon0, math.radians(lat)
    near = math.sin(lat0) * math.sin(phi) + math.cos(lat0) * math.cos(phi) * math.cos(lam) > 0
    x = math.cos(phi) * math.sin(lam)
    y = math.cos(lat0) * math.sin(phi) - math.sin(lat0) * math.cos(phi) * math.cos(lam)
    return 120 + 70 * x, 104 - 70 * y, near


def weather_stations_emblem() -> str:
    art = ['<circle cx="120" cy="104" r="70" fill="#caf0f8" stroke="#03045e" stroke-width="2"/>']
    for part in (p for p in shapely.get_parts(all_land().simplify(1.2)) if p.area >= 2):
        # (a coast that runs past the horizon is cut where it does)
        points = [orthographic(lon, lat) for lon, lat in part.exterior.coords]
        near = [(x, y) for x, y, v in points if v]
        if len(near) > 2:
            d = "M" + " L".join(f"{n(x)},{n(y)}" for x, y in near) + " Z"
            art.append(f'<path d="{d}" fill="#90e0ef" stroke="#0077b6" stroke-width="0.4"/>')
    for r in dataset("weather_stations").iter_rows(named=True):
        x, y, near = orthographic(r["lon"], r["lat"])
        if near:
            art.append(f'<circle cx="{n(x)}" cy="{n(y)}" r="1.8" fill="#03045e"/>')
    art.append(
        '<g transform="translate(196,46)" stroke="#03045e" stroke-width="2" fill="none">'
        '<line x1="0" y1="0" x2="0" y2="30"/><path d="M 0,0 L 22,-4 M 0,0 L -18,-14 M 0,0 L -4,20"/>'
        '<circle cx="22" cy="-4" r="4" fill="#03045e"/><circle cx="-18" cy="-14" r="4" '
        'fill="#03045e"/><circle cx="-4" cy="20" r="4" fill="#03045e"/></g>'
    )
    return emblem(
        "weather stations",
        "every continent",
        "#e0fbfc",
        "#03045e",
        "".join(art),
        font="Avenir Next",
        size=24,
        alt="The weather_stations emblem: a globe with the stations on it, and a cup anemometer.",
    )


def world_map(f: Project) -> str:
    return f'<path d="{path(land_outline(WORLD, 0.6, 1.0), f)}" class="land"/>'


def weather_stations_portrait(t: dict[str, str]) -> str:
    df = dataset("weather_stations")
    f = fitter(WORLD, lonlat=False)
    out, labels, off = [world_map(f)], [], []
    for r in df.iter_rows(named=True):
        if not on_map(WORLD, r["lon"], r["lat"]):
            off.append(f"{r['name']} (at lat {r['lat']:g})")
            continue
        x, y = f(r["lon"], r["lat"])
        out.append(f'<circle cx="{n(x)}" cy="{n(y)}" r="1.6" class="dot"/>')
        if r["name"] in ISLAND_STATIONS:
            dx, dy = ISLAND_STATIONS[r["name"]]
            anchor = "end" if dx < 0 else "start"
            labels.append(label(x + dx, y + dy, r["name"], anchor, "lab tiny bg"))
    dims = f"{df.height} rows · {', '.join(df.columns)} · EPSG:4326"
    title = (
        f"weather_stations: {df.height - len(off)} of its {df.height} weather stations on a map "
        f"of the world, with some of the ones on islands named: {listing(list(ISLAND_STATIONS))}; "
        f"{listing(off)} is off the map."
    )
    return card(t, title, "".join(out + labels), 'pb.load_dataset("weather_stations")', dims)


def weather_stations_faults_card(t: dict[str, str]) -> str:
    df = dataset("weather_stations")
    outside = weather_stations_faults()
    f = fitter(WORLD, lonlat=False)
    out, marks, found, off = [world_map(f)], [], [], []
    for i, r in enumerate(df.iter_rows(named=True)):
        if not on_map(WORLD, r["lon"], r["lat"]):
            if i in outside:
                why = outside_country(outside[i], r["country"], r["lon"], r["lat"])
                off.append(f"{r['name']}: {why}")
                found.append(f"{r['name']} ({why}, off the map)")
            continue
        x, y = f(r["lon"], r["lat"])
        out.append(f'<circle cx="{n(x)}" cy="{n(y)}" r="1.6" class="dot dim"/>')
        if i in outside:
            why = outside_country(outside[i], r["country"], r["lon"], r["lat"])
            found.append(f"{r['name']} ({why})")
            dx, dy = STATION_FLAGS.get(r["name"], (12, -12))
            marks.append(flag(x, y, f"{r['name']}: {why}", dx, dy, "lab tiny acc bg"))
    for k, line in enumerate(off):
        marks.append(label(14, 24 + 10 * k, f"off the map: {line}", cls="lab tiny acc bg"))
    dims = (
        f"{len(outside)} of {df.height} stations outside their countries, {len(off)} of them off "
        "the map"
    )
    title = (
        "weather_stations, with what a validation finds: the stations that aren't in the country "
        '(region=pb.col("country")) that their code names, in the accent color: '
        + listing(found)
        + "."
    )
    caption = 'col_vals_geo_in_region(point, region=pb.col("country"))'
    return card(t, title, "".join(out + marks), caption, dims)


# ── pacific_tracks ────────────────────────────────────────────────────────────────────────

# The Pacific, with longitudes in [0, 360) so that 180° is in the middle
PACIFIC = (84.0, -50.0, 280.0, 62.0)

# The fastest that a ship can go (in km/h, about 32 knots)
MAX_SPEED = 60

# The tracks' colors, in turn, with their labels' classes
TRACK_COLORS = [("ink", ""), ("accent", "acc"), ("blue", "blu")]

# Where the portrait names each ship: a fraction of the way along its track, and the label's
# offset from there
VESSEL_LABELS = {"Aroha": (0.62, 5, 10), "Kaiyo Maru": (0.3, 0, -6), "Coral Star": (0.3, 4, 12)}

# Where the fault card puts the label of each fault (from the ping, the leader's end)
TRACK_FLAGS = {
    ("Aroha", "too fast"): (-12, 14),
    ("Coral Star", "same time"): (12, 14),
    ("Kaiyo Maru", "out of range"): (-12, -10),
    ("Kaiyo Maru", "too fast"): (12, 14),
}


@functools.cache
def pacific_tracks_faults() -> pl.DataFrame:
    """The pings too fast from the ping before them (with `pb_reason_`, `pb_speed_` and the
    others of the results), in the order of their ships and their times."""
    v = (
        pb.Validate(data=dataset("pacific_tracks"))
        .col_vals_geo_speed(columns=POINT, max_speed=MAX_SPEED, order_by="time", by="vessel")
        .interrogate(extract_limit=EXTRACT_LIMIT)
    )
    extract = v.get_data_extracts(i=1, frame=True)
    assert len(extract) == v.n_failed(i=1, scalar=True)
    return extract.sort("vessel", "time")


def pacific_projection() -> Project:
    f = fitter(PACIFIC, lonlat=False)
    return lambda lon, lat: f(lon % 360, lat)


def pacific_map(f: Project) -> str:
    """The land, and the antimeridian."""
    x, _ = f(180, 0)
    return (
        f'<path d="{path(land_outline(PACIFIC, 0.25, 0.05), f)}" class="land"/>'
        f'<line x1="{n(x)}" y1="12" x2="{n(x)}" y2="{H - 38}" class="lead dash"/>'
        + label(x + 3, 22, "180°", cls="lab tiny acc")
    )


def tracks(f: Project) -> dict[str, list[tuple[float, float]]]:
    """Each ship's track, as points of the card."""
    df = dataset("pacific_tracks").sort("vessel", "time", maintain_order=True)
    out: dict[str, list[tuple[float, float]]] = {}
    for vessel in dict.fromkeys(dataset("pacific_tracks")["vessel"]):
        pings = df.filter(pl.col("vessel") == vessel)
        out[vessel] = [f(lon, lat) for lon, lat in pings.select("lon", "lat").iter_rows()]
    return out


def pacific_tracks_emblem() -> str:
    art = [
        f'<path d="M 0,{40 + k * 20} q 15,-6 30,0 t 30,0 t 30,0 t 30,0 t 30,0 t 30,0 t 30,0 '
        't 30,0" fill="none" stroke="#48cae4" stroke-width="0.8" opacity="0.45"/>'
        for k in range(9)
    ]
    art.append(
        '<line x1="120" y1="0" x2="120" y2="240" stroke="#ffb703" stroke-width="1.6" '
        'stroke-dasharray="7 5"/><text x="126" y="40" font-family="'
        + FONTS["Mono"].replace("'", "&apos;")
        + '" font-size="9" fill="#ffb703">180°</text>'
        '<path d="M 30,150 C 80,140 100,90 140,80 S 200,64 220,40" fill="none" stroke="#fff" '
        'stroke-width="2.2" stroke-dasharray="1 5" stroke-linecap="round"/>'
        '<g transform="translate(146,78) rotate(-24)"><path d="M -16,0 L 14,0 L 18,-6 L -16,-6 Z" '
        'fill="#fff"/><rect x="-8" y="-12" width="10" height="6" fill="#ffb703"/></g>'
    )
    return emblem(
        "pacific tracks",
        "across the antimeridian",
        "#023e8a",
        "#ffffff",
        "".join(art),
        font="Futura",
        size=28,
        alt="The pacific_tracks emblem: a ship on a dotted track over the waves, crossing a "
        "dashed line at 180°.",
    )


def pacific_tracks_portrait(t: dict[str, str]) -> str:
    df = dataset("pacific_tracks")
    f = pacific_projection()
    out, labels = [pacific_map(f)], []
    for k, (vessel, points) in enumerate(tracks(f).items()):
        d = " ".join(f"{n(x)},{n(y)}" for x, y in points)
        color, cls = TRACK_COLORS[k]
        out.append(f'<polyline points="{d}" class="line" stroke="{t[color]}"/>')
        at, dx, dy = VESSEL_LABELS.get(vessel, (0.5, 5, 10))
        x, y = points[int(at * (len(points) - 1))]
        labels.append(label(x + dx, y + dy, vessel, cls=f"lab tiny bold bg {cls}"))
    vessels = list(dict.fromkeys(df["vessel"]))
    dims = f"{df.height:,} rows · {', '.join(df.columns)} · EPSG:4326"
    title = (
        f"pacific_tracks: the tracks of its {WORDS.get(len(vessels), len(vessels))} ships across the Pacific, "
        f"{listing(vessels)}, from their {df.height:,} pings, each one crossing the antimeridian "
        "(180°)."
    )
    return card(t, title, "".join(out + labels), 'pb.load_dataset("pacific_tracks")', dims)


def pacific_tracks_faults_card(t: dict[str, str]) -> str:
    faults = pacific_tracks_faults()
    f = pacific_projection()
    out, marks, found = [pacific_map(f)], [], []
    for points in tracks(f).values():
        d = " ".join(f"{n(x)},{n(y)}" for x, y in points)
        out.append(f'<polyline points="{d}" class="line dim"/>')
    # Each run of failing pings of a ship (an hour apart or less) is one fault: a bad fix or a
    # late ping fails twice, as the ship jumps away and back
    runs: list[list[dict[str, Any]]] = []
    for r in faults.iter_rows(named=True):
        last = runs[-1][-1] if runs else None
        near = last and last["vessel"] == r["vessel"] and r["time"] - last["time"] <= HOUR
        if near and r["pb_reason_"] == last["pb_reason_"]:
            runs[-1].append(r)
        else:
            runs.append([r])
    for run in runs:
        r, reason = run[0], run[0]["pb_reason_"]
        if reason == "same time":
            why = f"two pings at {r['time']:%H:%M}, {r['pb_distance_']:.0f} km apart"
            found.append(f"{r['vessel']} ({why})")
        elif reason == "out of range":
            why = f"lon {r['lon']}"
            found.append(f"{r['vessel']} (a longitude of {r['lon']}, out of range)")
        else:
            speed = max(p["pb_speed_"] for p in run)
            why = f"{speed:,.0f} km/h"
            found.append(f"{r['vessel']} ({plural(len(run), 'ping')} at up to {why})")
        x, y = f(r["lon"], r["lat"])
        dx, dy = TRACK_FLAGS.get((r["vessel"], reason), (12, 14))
        marks.append(flag(x, y, f"{r['vessel']}: {why}", dx, dy, "lab tiny acc bg"))
    dims = f"{plural(len(faults), 'ping')} fail · {plural(len(runs), 'fault')}"
    title = (
        "pacific_tracks, with what a validation finds: the pings that are faster than "
        f"{MAX_SPEED} km/h from the ping before them on their ship's track "
        f'(col_vals_geo_speed(by="vessel")), one fault after another: ' + listing(found) + "."
    )
    caption = f'col_vals_geo_speed(point, max_speed={MAX_SPEED}, order_by="time", by="vessel")'
    return card(t, title, "".join(out + marks), caption, dims)


HOUR = datetime.timedelta(hours=1)


# ── lisbon_parcels ────────────────────────────────────────────────────────────────────────

# The parishes' classes
PARISH_COLORS = ["c1", "c3"]

# The width under which a space between parcels is a gap (in metres)
PARCEL_GAP_WIDTH = 1

# Where the fault card puts the labels that would be on a block or another label (from each
# fault, the leader's end); the others go above the blocks on the north and below the ones on the
# south
PARCEL_FLAGS = {"P030": (12, 33), "P072": (-14, 2)}


@functools.cache
def lisbon_parcels_faults() -> tuple[dict[int, str], set[int], set[int], dict[int, str]]:
    """The parcels that aren't valid (or are out of the CRS's area of use), that are too thin or
    have a spike, and that don't tile with no gaps, with the reasons."""
    v = (
        pb.Validate(data=geo_dataset("lisbon_parcels"))
        .col_vals_geo_valid(columns="geometry", crs_area=True)
        .col_vals_ge(columns=pb.geo.inscribed_radius("geometry"), value=1)
        .col_vals_ge(columns=pb.geo.clearance("geometry"), value=0.5)
        .col_vals_geo_coverage(columns="geometry", match_vertices=False, gap_width=PARCEL_GAP_WIDTH)
        .interrogate(extract_limit=EXTRACT_LIMIT)
    )
    valid, thin, spiky, coverage = failing_reasons(v)
    return valid, set(thin), set(spiky), coverage


def in_lisbon(g: Any) -> bool:
    """Whether a parcel is in metres (one in degrees is near (0, 0), off the map)."""
    return abs(g.centroid.x) > 180


def lisbon_bounds() -> Bounds:
    """The bounds of the parcels in metres (some aren't valid, so they can't be joined)."""
    parcels = geo_dataset("lisbon_parcels")
    return tuple(shapely.total_bounds([g for g in parcels.geometry if in_lisbon(g)]))


def lisbon_projection() -> Project:
    minx, miny, maxx, maxy = lisbon_bounds()
    # (with room above and below for the labels)
    return fitter((minx - 8, miny - 30, maxx + 8, maxy + 30), lonlat=False)


def lisbon_parcels_emblem() -> str:
    art = []
    for i in range(6):
        for j in range(6):
            x, y = i * 40, j * 40
            art.append(
                f'<rect x="{x}" y="{y}" width="40" height="40" fill="#f8f9fa" stroke="#1d4e89" '
                f'stroke-width="1"/><path d="M {x + 20},{y + 4} Q {x + 36},{y + 20} {x + 20},'
                f'{y + 36} Q {x + 4},{y + 20} {x + 20},{y + 4} Z" fill="#1d4e89"/>'
                f'<circle cx="{x + 20}" cy="{y + 20}" r="5" fill="#f8f9fa"/>'
                f'<path d="M {x},{y} l 7,0 l -7,7 Z M {x + 40},{y} l -7,0 l 7,7 Z M {x},{y + 40} '
                f'l 7,0 l -7,-7 Z M {x + 40},{y + 40} l -7,0 l 7,-7 Z" fill="#f4a261"/>'
            )
    return emblem(
        "Lisboa",
        "parcels · EPSG:3763",
        "#1d4e89",
        "#1d4e89",
        "".join(art),
        font="Didot",
        size=40,
        alt="The lisbon_parcels emblem: blue and white azulejo tiles, under the name Lisboa.",
        band=0.94,
        band_fill="#f8f9fa",
    )


def lisbon_parcels_portrait(t: dict[str, str]) -> str:
    parcels = geo_dataset("lisbon_parcels")
    f = lisbon_projection()
    parishes = list(dict.fromkeys(parcels["parish"]))
    out, labels, off = [], [], []
    for name, parish, g in zip(parcels["parcel"], parcels["parish"], parcels.geometry, strict=True):
        if not in_lisbon(g):
            off.append(name)
            continue
        color = PARISH_COLORS[parishes.index(parish) % len(PARISH_COLORS)]
        out.append(f'<path d="{path(g, f)}" class="patch {color}"/>')
    for parish in parishes:
        drawn = [
            g for p, g in zip(parcels["parish"], parcels.geometry) if p == parish and in_lisbon(g)
        ]
        minx, _, maxx, maxy = shapely.total_bounds(drawn)
        x, y = f((minx + maxx) / 2, maxy)
        labels.append(label(x, y - 6, parish, "middle", "lab bg"))
    counts = [f"{parish} ({(parcels['parish'] == parish).sum()})" for parish in parishes]
    dims = f"{len(parcels)} rows · parcel, parish, geometry · EPSG:3763"
    title = (
        f"lisbon_parcels: {len(parcels) - len(off)} of its {len(parcels)} land parcels, in six "
        f"blocks of Lisbon, colored by parish: {listing(counts)}; {listing(off)}, in degrees, is "
        "off the map, which leaves a hole in its block."
    )
    return card(t, title, "".join(out + labels), 'pb.load_dataset("lisbon_parcels")', dims)


def lisbon_parcels_faults_card(t: dict[str, str]) -> str:
    parcels = geo_dataset("lisbon_parcels")
    valid, thin, spiky, coverage = lisbon_parcels_faults()
    names, geoms = list(parcels["parcel"]), list(parcels.geometry)
    f = lisbon_projection()
    _, miny, _, maxy = lisbon_bounds()
    _, middle = f(0, (miny + maxy) / 2)
    out, marks, found, off = [], [], [], []

    def mark(at: tuple[float, float], s: str, name: str = "") -> None:
        x, y = f(*at)
        dx, dy = PARCEL_FLAGS.get(name, (12 if x < W * 0.6 else -12, -16 if y < middle else 16))
        marks.append(flag(x, y, s, dx, dy, "lab tiny acc bg"))

    for i, (name, g) in enumerate(zip(names, geoms, strict=True)):
        if not in_lisbon(g):
            off.append(f"{name}: in degrees, off the map")
            found.append(f"{name} (in degrees, off the map)")
            continue
        faulty = i in valid or i in thin or i in spiky
        out.append(f'<path d="{path(g, f)}" class="zone {"acc" if faulty else "dim"}"/>')
        if i in valid:
            reason = valid[i]
            why = (
                "crosses itself"
                if "self-intersection" in reason
                else ("a hole outside it" if "outside shell" in reason else reason)
            )
            at = where(reason)
        elif i in thin:
            minx, miny, maxx, maxy = g.bounds
            why = f"a {length(g.area / max(maxx - minx, maxy - miny))} sliver"
            at = g.centroid.coords[0]
        elif i in spiky:
            why = "a spike"
            # (the spike's tip: the vertex farthest from the rest of the parcel)
            core = g.buffer(-0.5).buffer(0.5)
            at = max(g.exterior.coords, key=lambda c: shapely.Point(c).distance(core))
        else:
            continue
        found.append(f"{name} ({why})")
        mark(at, why, name)
    # The gap and the overlap, each once (the parcels on either side of it fail alike)
    gaps = sorted(i for i, r in coverage.items() if r.startswith("coverage: gap"))
    if gaps:
        reason = coverage[gaps[0]]
        gap = length(float(reason.split()[2]))
        found.append(f"a {gap} gap between {listing([names[i] for i in gaps])}")
        mark(where(reason), f"a {gap} gap")
    overlaps = sorted(i for i, r in coverage.items() if r.startswith("coverage: overlap"))
    if overlaps:
        shared = shapely.union_all(
            [geoms[i].intersection(geoms[j]) for i in overlaps for j in overlaps if i < j]
        )
        # (the parcels that only touch share a line, not an area)
        shared = shapely.multipolygons([g for g in shapely.get_parts(shared) if g.area > 0])
        minx, miny, maxx, maxy = shared.bounds
        width = length(shared.area / max(maxx - minx, maxy - miny))
        found.append(f"a {width} overlap between {listing([names[i] for i in overlaps])}")
        mark(shared.centroid.coords[0], f"a {width} overlap")
    for k, line in enumerate(off):
        marks.append(label(14, 24 + 10 * k, line, cls="lab tiny acc bg"))
    faulty = set(valid) | thin | spiky
    dims = (
        f"{len(faulty)} malformed parcels · {len(set(coverage) - faulty)} more on either side of "
        "a gap or an overlap"
    )
    title = (
        "lisbon_parcels, with what a validation finds: the parcels that aren't valid or are out "
        "of the CRS's area of use (col_vals_geo_valid(crs_area=True)), that are too thin "
        "(inscribed_radius) or have a spike (clearance), and the gaps and overlaps between them "
        f"(col_vals_geo_coverage(match_vertices=False, gap_width={PARCEL_GAP_WIDTH})): "
        + listing(found)
        + "."
    )
    caption = "col_vals_geo_valid(crs_area=True) · …_coverage(match_vertices=False, …)"
    return card(t, title, "".join(out + marks), caption, dims)


# ── eu_shipments ──────────────────────────────────────────────────────────────────────────

# Europe, from Iceland to Cyprus and the north of Norway (longitude and latitude)
EUROPE = (-25.0, 34.0, 45.0, 71.0)

# Where the fault card puts the labels of the shipments outside their countries (from each one,
# the leader's end)
SHIPMENT_FLAGS = {
    "Bergen": (-12, -12),
    "Ghent": (-12, -12),
    "Porto": (-12, 14),
    "Athens": (12, 12),
    "Thessaloniki": (12, -12),
}


@functools.cache
def eu_shipments_faults() -> dict[int, str]:
    """The shipments outside their countries, with the reasons."""
    v = (
        pb.Validate(data=dataset("eu_shipments"))
        .col_vals_geo_in_region(columns=POINT, region=pb.col("country"))
        .interrogate(extract_limit=EXTRACT_LIMIT)
    )
    return failing_reasons(v)[0]


@functools.cache
def codes_in(bounds: Bounds) -> list[str]:
    """The countries on a map of the bounds (longitude and latitude)."""
    area = shapely.box(*bounds)
    return [code for code, g in sorted(_boundaries().items()) if g.intersects(area)]


def europe_codes() -> list[str]:
    """The countries on the map of Europe."""
    return codes_in(EUROPE)


def eu_shipments_emblem() -> str:
    art = [
        '<rect x="56" y="44" width="128" height="96" rx="3" fill="#c9a46c" stroke="#7a5a2b" '
        'stroke-width="2"/><rect x="112" y="44" width="16" height="96" fill="#a7804a"/>'
        '<rect x="56" y="84" width="128" height="14" fill="#a7804a"/>'
    ]
    for x, y, color in [(66, 52, "#003399"), (150, 104, "#c1121f"), (148, 52, "#2a9d8f")]:
        art.append(
            f'<rect x="{x}" y="{y}" width="26" height="30" fill="#fff" stroke="#fff" '
            f'stroke-width="3" stroke-dasharray="2 1.5"/><rect x="{x + 3}" y="{y + 3}" '
            f'width="20" height="24" fill="{color}"/>'
        )
    for k in range(12):
        a = k * math.pi / 6
        art.append(
            f'<circle cx="{n(79 + 8 * math.cos(a))}" cy="{n(67 + 8 * math.sin(a))}" r="1.1" '
            'fill="#ffcc00"/>'
        )
    return emblem(
        "eu shipments",
        "namesakes across Europe",
        "#fdf0d5",
        "#003399",
        "".join(art),
        font="Gill Sans",
        size=28,
        alt="The eu_shipments emblem: a parcel with stamps on it, one with the ring of stars of "
        "the EU's flag.",
    )


def eu_shipments_portrait(t: dict[str, str]) -> str:
    df = dataset("eu_shipments")
    f = fitter(EUROPE)
    out = [land(europe_codes(), EUROPE, f, tolerance=0.1)]
    towns = set()
    shown = 0
    for r in df.iter_rows(named=True):
        if on_map(EUROPE, r["lon"], r["lat"]):
            shown += 1
            if (r["lon"], r["lat"]) not in towns:
                towns.add((r["lon"], r["lat"]))
                x, y = f(r["lon"], r["lat"])
                out.append(f'<circle cx="{n(x)}" cy="{n(y)}" r="1.8" class="dot"/>')
    dims = f"{df.height} rows · {', '.join(df.columns)} · EPSG:4326"
    title = (
        f"eu_shipments: {shown} of its {df.height} shipments on a map of Europe, at the "
        f"{len(towns)} places that they go to (the other {df.height - shown} are off the map)."
    )
    return card(t, title, "".join(out), 'pb.load_dataset("eu_shipments")', dims)


def eu_shipments_faults_card(t: dict[str, str]) -> str:
    df = dataset("eu_shipments")
    outside = eu_shipments_faults()
    f = fitter(EUROPE)
    out, marks, found, off = [land(europe_codes(), EUROPE, f, tolerance=0.1)], [], [], []
    flagged: dict[str, int] = {}
    for i, r in enumerate(df.iter_rows(named=True)):
        on = on_map(EUROPE, r["lon"], r["lat"])
        if on and i not in outside:
            x, y = f(r["lon"], r["lat"])
            out.append(f'<circle cx="{n(x)}" cy="{n(y)}" r="1.8" class="dot dim"/>')
        if i not in outside:
            continue
        why = f"{r['city']}: {outside_country(outside[i], r['country'], r['lon'], r['lat'])}"
        if not on:
            off.append(why)
            found.append(why.replace(": ", " (", 1) + ", off the map)")
            continue
        # (a town with two faulty shipments is flagged once)
        flagged[why] = flagged.get(why, 0) + 1
        if flagged[why] == 1:
            x, y = f(r["lon"], r["lat"])
            dx, dy = SHIPMENT_FLAGS.get(r["city"], (12, -12))
            marks.append(flag(x, y, why, dx, dy, "lab tiny acc bg"))
    found = [
        why.replace(": ", " (", 1) + (f", {k} shipments)" if k > 1 else ")")
        for why, k in flagged.items()
    ] + found
    marks.append(label(14, H - 120, "off the map:", cls="lab tiny bold acc bg"))
    for k, line in enumerate(off):
        marks.append(label(14, H - 110 + 10 * k, line, cls="lab tiny acc bg"))
    dims = (
        f"{len(outside)} of {df.height} shipments outside their countries, {len(off)} of them off "
        "the map"
    )
    title = (
        "eu_shipments, with what a validation finds: the shipments that aren't in the country "
        '(region=pb.col("country")) of their address, in the accent color: '
        + listing(found)
        + ". The codes in lower case and the alpha-3 codes pass."
    )
    caption = 'col_vals_geo_in_region(point, region=pb.col("country"))'
    return card(t, title, "".join(out + marks), caption, dims)


# ── China, Australia and Germany ──────────────────────────────────────────────────────────

# The ellipsoid of WGS 84, CGCS2000 and GDA2020 (as near as matters here), for distances in metres
GEOD = pyproj.Geod(ellps="GRS80")


def metres(a: Any, b: Any) -> float:
    """The distance between two points of longitude and latitude, in metres."""
    return GEOD.inv(a.x, a.y, b.x, b.y)[2]


def key(x: float, y: float, mark: str, s: str) -> str:
    """A line of a legend: its mark (drawn about the origin, 12 wide), and what it means."""
    return f'<g transform="translate({n(x)},{n(y - 2.5)})">{mark}</g>' + label(
        x + 16, y, s, cls="lab tiny bg"
    )


def dot_mark(cls: str) -> str:
    return f'<circle cx="6" cy="0" r="1.8" class="{cls}"/>'


def line_mark(cls: str, dashes: str = "") -> str:
    dash = f' stroke-dasharray="{dashes}"' if dashes else ""
    return f'<path d="M 0,0 L 12,0" class="{cls}"{dash}/>'


# ── china_rail_stations ───────────────────────────────────────────────────────────────────

# China, from Ürümqi to Harbin, with Korea (longitude and latitude)
CHINA = (84.0, 20.5, 131.0, 47.0)

# The cities that the portrait names
CHINA_CITIES = [
    "Beijing", "Shanghai", "Guangzhou", "Wuhan", "Chengdu", "Xi'an", "Lanzhou", "Ürümqi",
    "Shenyang", "Guiyang",
]  # fmt: skip

# The year by which the first stations were on the network
FIRST_YEAR = 2010

# Where the fault card puts the labels of the stations (from each one, the leader's end)
STATION_FAULT_FLAGS = {
    "Beijing South": (-12, -12),
    "Jinan West": (-12, 14),
    "Chengdu East": (-12, 14),
}


@functools.cache
def china_rail_stations_faults() -> tuple[dict[int, str], dict[int, str], dict[int, str]]:
    """The stations outside China, the ones to too few decimals, and the ones at the place of
    another, with the reasons."""
    v = (
        pb.Validate(data=dataset("china_rail_stations"))
        .col_vals_geo_in_region(columns=POINT, region="CN")
        .col_vals_geo_precision(columns=POINT, min_decimals=3)
        .col_vals_geo_not_stacked(columns=POINT)
        .interrogate(extract_limit=EXTRACT_LIMIT)
    )
    outside, coarse, stacked = failing_reasons(v)
    return outside, coarse, stacked


def china_map(f: Project) -> str:
    """The countries around China, and China outlined."""
    china = shapely.clip_by_rect(_boundaries()["CN"].simplify(0.1), *CHINA)
    others = [code for code in codes_in(CHINA) if code != "CN"]
    return land(others, CHINA, f, tolerance=0.1) + f'<path d="{path(china, f)}" class="zone"/>'


def china_emblem(lines: bool) -> str:
    """The emblem of the stations or of the lines: the network, on China."""
    f = fitter((73.0, 18.0, 135.0, 54.0), box=(18, 22, 204, 150))
    china = _boundaries()["CN"]
    art = [
        f'<path d="{path(china.simplify(0.25), f)}" fill="#9d0208" stroke="#ffba08" '
        'stroke-width="1.2"/>'
    ]
    sections = geo_dataset("china_rail_lines")
    for fast in (False, True):
        d = " ".join(
            path(g, f)
            for g, speed in zip(sections.geometry, sections["design_speed_kmh"], strict=True)
            if (speed >= FAST) == fast
        )
        width = (2.2 if fast else 1.3) if lines else 0.8
        art.append(
            f'<path d="{d}" fill="none" stroke="#fff" stroke-width="{width}" '
            f'stroke-linejoin="round" opacity="{1 if lines else 0.6}"/>'
        )
    stations = dataset("china_rail_stations").unique(subset=["lon", "lat"], maintain_order=True)
    for lon, lat in stations.select("lon", "lat").iter_rows():
        if not china.contains(shapely.Point(lon, lat)):
            continue
        x, y = f(lon, lat)
        art.append(
            f'<circle cx="{n(x)}" cy="{n(y)}" r="1.6" fill="#ffba08"/>'
            if lines
            else f'<circle cx="{n(x)}" cy="{n(y)}" r="3.4" fill="#fff" stroke="#9d0208" '
            'stroke-width="1.2"/>'
        )
    what = "lines" if lines else "stations"
    return emblem(
        f"高铁 {what}",
        "CGCS2000 · EPSG:4490" if lines else "the high-speed network",
        "#d00000",
        "#ffffff",
        "".join(art),
        font="Futura and PingFang",
        size=24,
        alt=f"The china_rail_{what} emblem: China in dark red, with the high-speed lines on it in "
        + ("white and the stations in yellow" if lines else "faint white and the stations as rings")
        + ", under 高铁 (gāotiě, high-speed rail).",
    )


def china_rail_stations_emblem() -> str:
    return china_emblem(lines=False)


def china_rail_stations_portrait(t: dict[str, str]) -> str:
    df = dataset("china_rail_stations")
    f = fitter(CHINA)
    out, labels, off, named = [china_map(f)], [], [], []
    for r in df.iter_rows(named=True):
        if not on_map(CHINA, r["lon"], r["lat"]):
            off.append(r["station"])
            continue
        x, y = f(r["lon"], r["lat"])
        cls = "dot acc" if r["opened"] <= FIRST_YEAR else "dot"
        out.append(f'<circle cx="{n(x)}" cy="{n(y)}" r="1.8" class="{cls}"/>')
        if r["city"] in CHINA_CITIES and r["city"] not in named:
            named.append(r["city"])
            labels.append(label(x + 4, y - 3, r["city"], cls="lab tiny bg"))
    first = int((df["opened"] <= FIRST_YEAR).sum())
    labels.append(key(W - 90, H - 62, dot_mark("dot acc"), f"opened by {FIRST_YEAR}"))
    labels.append(key(W - 90, H - 52, dot_mark("dot"), "later"))
    dims = f"{df.height} rows · {', '.join(df.columns)} · EPSG:4326"
    title = (
        f"china_rail_stations: {df.height - len(off)} of its {df.height} stations of China's "
        f"high-speed rail network, with the {first} that were on it by {FIRST_YEAR} in the accent "
        f"color, and some of the cities named ({listing(named)}); {listing(off)} are off the map."
    )
    return card(t, title, "".join(out + labels), 'pb.load_dataset("china_rail_stations")', dims)


def china_rail_stations_faults_card(t: dict[str, str]) -> str:
    df = dataset("china_rail_stations")
    outside, coarse, stacked = china_rail_stations_faults()
    f = fitter(CHINA)
    out, marks, found, off = [china_map(f)], [], [], []
    places = list(zip(df["lon"], df["lat"], strict=True))
    for i, r in enumerate(df.iter_rows(named=True)):
        on = on_map(CHINA, r["lon"], r["lat"])
        if i in outside:
            why = outside_country(outside[i], "CN", r["lon"], r["lat"])
        elif i in coarse:
            why = f"to {coarse[i].removeprefix('decimals: ')} decimals"
        elif i in stacked:
            # (the stations at one place are flagged once, at the first of them)
            alike = [j for j in sorted(stacked) if places[j] == places[i]]
            if alike[0] != i:
                continue
            why = f"stacked with {listing([df['station'][j] for j in alike[1:]])}"
        else:
            if on:
                x, y = f(r["lon"], r["lat"])
                out.append(f'<circle cx="{n(x)}" cy="{n(y)}" r="1.8" class="dot dim"/>')
            continue
        if not on:
            off.append(f"{r['station']}: {why}")
            found.append(f"{r['station']} ({why}, off the map)")
            continue
        found.append(f"{r['station']} ({why})")
        x, y = f(r["lon"], r["lat"])
        dx, dy = STATION_FAULT_FLAGS.get(r["station"], (12, -12))
        marks.append(flag(x, y, f"{r['station']}: {why}", dx, dy, "lab tiny acc bg"))
    for k, line in enumerate(off):
        marks.append(label(14, 24 + 10 * k, f"off the map: {line}", cls="lab tiny acc bg"))
    dims = (
        f"{plural(len(outside), 'station')} outside China, {len(off)} off the map · "
        f"{len(coarse)} rounded · {len(stacked)} at one place"
    )
    title = (
        "china_rail_stations, with what a validation finds: the stations outside China "
        '(col_vals_geo_in_region(region="CN")), the ones to fewer than three decimals '
        "(col_vals_geo_precision(min_decimals=3)), and the ones at the place of another "
        "(col_vals_geo_not_stacked()): " + listing(found) + "."
    )
    caption = 'col_vals_geo_in_region(point, region="CN") · …_precision(…) · …_not_stacked()'
    return card(t, title, "".join(out + marks), caption, dims)


# ── china_rail_lines ──────────────────────────────────────────────────────────────────────

# The design speed of the fastest lines (in km/h)
FAST = 350

# Where the fault card puts the labels of the faults, by the station that each one is at (from
# the fault, the leader's end)
LINE_FAULT_FLAGS = {
    "Xi'an North": (-12, 14),
    "Zhengzhou East": (-12, -14),
    "Xuzhou East": (-12, -34),
    "Wuxi East": (-12, 16),
    "Changchun West": (-12, -12),
}


@functools.cache
def china_rail_lines_faults() -> tuple[dict[int, str], dict[int, str]]:
    """The sections with an end that misses the others, and the ones that meet another anywhere
    but at their ends, with the reasons."""
    v = (
        pb.Validate(data=geo_dataset("china_rail_lines"))
        .col_vals_geo_not_dangling(columns="geometry", tolerance=0.01)
        .col_vals_geo_noded(columns="geometry", at="ends")
        .interrogate(extract_limit=EXTRACT_LIMIT)
    )
    dangling, unnoded = failing_reasons(v)
    return dangling, unnoded


def nearest_station(x: float, y: float) -> str:
    """The station nearest to a place (longitude and latitude)."""
    rows = dataset("china_rail_stations").iter_rows(named=True)
    return min(rows, key=lambda r: (r["lon"] - x) ** 2 + (r["lat"] - y) ** 2)["station"]


def sections_drawn(f: Project, dim: bool) -> list[str]:
    """The sections, the fast ones in the accent (in one path for each kind)."""
    sections = geo_dataset("china_rail_lines")
    out = []
    for fast in (False, True):
        d = " ".join(
            path(g, f)
            for g, speed in zip(sections.geometry, sections["design_speed_kmh"], strict=True)
            if (speed >= FAST) == fast
        )
        cls = "line thin dim" if dim else ("line acc" if fast else "line thin ink")
        out.append(f'<path d="{d}" class="{cls}"/>')
    return out


def china_rail_lines_emblem() -> str:
    return china_emblem(lines=True)


def china_rail_lines_portrait(t: dict[str, str]) -> str:
    sections = geo_dataset("china_rail_lines")
    f = fitter(CHINA)
    out = [china_map(f), *sections_drawn(f, dim=False)]
    ends = dict.fromkeys(
        (round(x, 3), round(y, 3))
        for g in sections.geometry
        for x, y in (g.coords[0], g.coords[-1])
    )
    for x, y in (f(*end) for end in ends):
        out.append(f'<circle cx="{n(x)}" cy="{n(y)}" r="1.2" class="dot"/>')
    speeds = sorted(set(sections["design_speed_kmh"]), reverse=True)
    out.append(key(W - 90, H - 62, line_mark("line acc"), f"{FAST} km/h"))
    slower = ", ".join(str(s) for s in speeds if s < FAST)
    out.append(key(W - 90, H - 52, line_mark("line thin ink"), f"{slower} km/h"))
    lines = list(dict.fromkeys(sections["line"]))
    fast = int((sections["design_speed_kmh"] >= FAST).sum())
    dims = f"{len(sections)} rows · {', '.join(sections.columns)} · EPSG:4490"
    title = (
        f"china_rail_lines: its {len(sections)} sections of {len(lines)} high-speed lines in "
        f"China ({listing(lines)}), from station to station, with the {fast} sections designed "
        f"for {FAST} km/h in the accent color."
    )
    return card(t, title, "".join(out), 'pb.load_dataset("china_rail_lines")', dims)


def china_rail_lines_faults_card(t: dict[str, str]) -> str:
    sections = geo_dataset("china_rail_lines")
    dangling, unnoded = china_rail_lines_faults()
    geoms, names = list(sections.geometry), list(sections["section"])
    f = fitter(CHINA)
    out = [china_map(f), *sections_drawn(f, dim=True)]
    # Each fault is at a station, and flagged once there (with what it is, and what it's called)
    faults: dict[str, tuple[tuple[float, float], str, str]] = {}
    for i, reason in sorted(dangling.items()):
        end = shapely.Point(where(reason))
        others = shapely.union_all([g for j, g in enumerate(geoms) if j != i])
        gap = length(metres(end, shapely.ops.nearest_points(end, others)[1]))
        station = nearest_station(end.x, end.y)
        if station in faults:
            faults[station] = (faults[station][0], f"two ends {gap} apart", station)
            continue
        # An end that crosses another line before it stops runs past it; one that doesn't, short
        past = geoms[i].intersection(end.buffer(2 * end.distance(others))).intersects(others)
        faults[station] = ((end.x, end.y), f"an end {gap} {'past' if past else 'short'}", station)
    meeting: dict[tuple[float, float], list[int]] = {}
    for i, reason in sorted(unnoded.items()):
        meeting.setdefault(where(reason), []).append(i)
    for at, rows in meeting.items():
        station = nearest_station(*at)
        if all("shares" in unnoded[i] for i in rows) and len({names[i] for i in rows}) == 1:
            faults[station] = (at, "twice", names[rows[0]])
            continue
        if len(rows) > 1:
            why = "two lines cross, with no vertex"
        else:
            why = f"{names[rows[0]]} runs through"
        faults[station] = (at, why, station)
    marks, found = [], []
    for station, (at, why, what) in faults.items():
        x, y = f(*at)
        dx, dy = LINE_FAULT_FLAGS.get(station, (12, -12))
        marks.append(flag(x, y, f"{what}: {why}", dx, dy, "lab tiny acc bg"))
        found.append(f"{what}, {why}" if what != station else f"at {station}, {why}")
    dims = (
        f"{plural(len(dangling), 'section')} with an end that misses · "
        f"{plural(len(unnoded), 'section')} that meet others not at an end"
    )
    title = (
        "china_rail_lines, with what a validation finds: the sections with an end that misses "
        "the others (col_vals_geo_not_dangling(tolerance=0.01), in degrees), and the ones that "
        'meet another anywhere but at their ends (col_vals_geo_noded(at="ends")): '
        + listing(found)
        + "."
    )
    caption = 'col_vals_geo_not_dangling(tolerance=0.01) · col_vals_geo_noded(at="ends")'
    return card(t, title, "".join(out + marks), caption, dims)


# ── australia_roads ───────────────────────────────────────────────────────────────────────

# How each class of road is drawn: its class in the card, and its dashes
ROAD_STYLES = {
    "local road": ("line thin ink", ""),
    "track": ("line thin ink", "1.5 1.5"),
    "main road": ("line ink", ""),
    "highway": ("line acc", ""),
}

# Where the portrait puts the names of the highways and the main roads, along the longest stretch
# of each (the others are at its middle)
ROAD_NAMES_AT = {"Calder Hwy": 0.9, "Midland Hwy": 0.12}

# Where the fault card puts the labels of the faults, by road and by what each one is (from the
# fault, the leader's end)
ROAD_FAULT_FLAGS = {
    ("Barkers Creek Rd", "end"): (-10, 10),
    ("Bells Rd", "end"): (10, -12),
    ("Church Rd", "end"): (10, 14),
    ("Granite Rd", "end"): (10, 12),
    ("School Rd", "end"): (10, -8),
    ("School Rd", "no length"): (-10, 14),
    ("Sedgwick Rd", "end"): (10, -6),
    ("Mandurang Rd", "twice"): (-8, 14),
    ("Myrtle Creek Rd", "Z"): (10, -10),
}


@functools.cache
def australia_roads_faults() -> tuple[dict[int, str], dict[int, str], dict[int, str], set[int]]:
    """The roads with an end that misses the others, the ones that cross another with no vertex
    (with the bridge left out), the ones that aren't valid, with the reasons, and the ones with Z
    values."""
    v = (
        pb.Validate(data=geo_dataset("australia_roads"))
        .col_vals_geo_not_dangling(columns="geometry", tolerance=10)
        .col_vals_geo_noded(columns="geometry", pre=at_grade)
        .col_vals_geo_valid(columns="geometry")
        .col_vals_geo_type(columns="geometry", types="LineString", dims="xy")
        .interrogate(extract_limit=EXTRACT_LIMIT)
    )
    dangling, unnoded, invalid, three_d = failing_reasons(v)
    return dangling, unnoded, invalid, set(three_d)


def australia_projection() -> Project:
    minx, miny, maxx, maxy = (float(v) for v in geo_dataset("australia_roads").total_bounds)
    pad = 600
    return fitter((minx - pad, miny - pad, maxx + pad, maxy + pad), lonlat=False)


def australia_roads_drawn(f: Project, dim: bool) -> list[str]:
    """The roads, in one path for each class, and a bridge over the others, on a casing."""
    roads = geo_dataset("australia_roads")
    out = []
    for kind, (cls, dashes) in ROAD_STYLES.items():
        d = " ".join(
            path(g, f)
            for c, layer, g in zip(roads["class"], roads["layer"], roads.geometry, strict=True)
            if c == kind and not layer
        )
        if dim:
            cls = "line thin dim" if "thin" in cls else "line dim"
        dash = f' stroke-dasharray="{dashes}"' if dashes else ""
        out.append(f'<path d="{d}" class="{cls}"{dash}/>')
    bridges = roads[roads["layer"] > 0]
    for c, g in zip(bridges["class"], bridges.geometry, strict=True):
        cls = "line dim" if dim else ROAD_STYLES[c][0]
        out.append(f'<path d="{path(g, f)}" class="casing"/><path d="{path(g, f)}" class="{cls}"/>')
    return out


def australia_roads_emblem() -> str:
    f = fitter((112.0, -44.0, 154.0, -10.0), box=(22, 26, 196, 150))
    outline = path(_boundaries()["AU"].simplify(0.25), f)
    art = (
        f'<path d="{outline}" fill="#e76f51" stroke="#264653" stroke-width="1.2"/>'
        '<path d="M -10,150 C 50,128 84,150 128,116 S 196,80 250,88" fill="none" '
        'stroke="#3d405b" stroke-width="10" stroke-linecap="round"/>'
        '<path d="M -10,150 C 50,128 84,150 128,116 S 196,80 250,88" fill="none" '
        'stroke="#fefae0" stroke-width="1.4" stroke-dasharray="6 5"/>'
        '<g transform="translate(170,58)"><rect x="-1.5" y="12" width="3" height="34" '
        'fill="#264653"/><path d="M 0,-21 L 21,0 L 0,21 L -21,0 Z" fill="#ffd60a" '
        'stroke="#264653" stroke-width="2.2" stroke-linejoin="round"/>'
        '<path d="M 0,-11 V 11 M -11,0 H 11" stroke="#264653" stroke-width="3.4"/></g>'
    )
    return emblem(
        "australia roads",
        "Victoria · GDA2020",
        "#f4a261",
        "#264653",
        art,
        font="Futura",
        size=26,
        alt="The australia_roads emblem: Australia in red earth, a road across it, and a yellow "
        "sign of a crossroads ahead.",
    )


def australia_roads_portrait(t: dict[str, str]) -> str:
    roads = geo_dataset("australia_roads")
    f = australia_projection()
    out, labels = australia_roads_drawn(f, dim=False), []
    named = [r for r, c in zip(roads["road"], roads["class"]) if c in ("highway", "main road")]
    for road in dict.fromkeys(named):
        merged = shapely.line_merge(shapely.union_all(list(roads.geometry[roads["road"] == road])))
        longest = max(shapely.get_parts(merged), key=lambda g: g.length)
        x, y = f(*longest.interpolate(ROAD_NAMES_AT.get(road, 0.5), normalized=True).coords[0])
        labels.append(label(x + 3, y - 3, road, cls="lab tiny bg"))
    for k, (kind, (cls, dashes)) in enumerate(reversed(ROAD_STYLES.items())):
        labels.append(key(14, 24 + 10 * k, line_mark(cls, dashes), kind))
    bridges = list(roads.loc[roads["layer"] > 0, "road"])
    counts = [f"{(roads['class'] == kind).sum()} {kind}s" for kind in reversed(ROAD_STYLES)]
    dims = f"{len(roads)} rows · {', '.join(roads.columns)} · EPSG:7855"
    title = (
        f"australia_roads: its {len(roads)} rural roads in Victoria, each from one junction to "
        f"the next ({listing(counts)}), with the highways and the main roads named, and "
        f"{listing(bridges)} on a bridge over another road (layer 1)."
    )
    return card(t, title, "".join(out + labels), 'pb.load_dataset("australia_roads")', dims)


def australia_roads_faults_card(t: dict[str, str]) -> str:
    roads = geo_dataset("australia_roads")
    dangling, unnoded, invalid, three_d = australia_roads_faults()
    names, geoms = list(roads["road"]), list(roads.geometry)
    f = australia_projection()
    out = australia_roads_drawn(f, dim=True)
    faulty = sorted(set(dangling) | set(unnoded) | set(invalid) | three_d)
    out.append(f'<path d="{" ".join(path(geoms[i], f) for i in faulty)}" class="line thin acc"/>')
    marks, found = [], []

    def mark(road: str, kind: str, at: tuple[float, float], why: str) -> None:
        x, y = f(*at)
        # (below the fault and to the left of it, if there's room for the label there)
        default = (-10 if x - 12 - 4 * len(why) > 8 else 10, 14)
        dx, dy = ROAD_FAULT_FLAGS.get((road, kind), default)
        marks.append(flag(x, y, why, dx, dy, "lab tiny acc bg"))
        found.append(f"{road} ({why})")

    # The ends that miss, labelled once for each road
    ends: dict[str, list[tuple[Any, float, bool]]] = {}
    for i, reason in sorted(dangling.items()):
        end = shapely.Point(where(reason))
        others = shapely.union_all([g for j, g in enumerate(geoms) if j != i])
        gap = end.distance(others)
        past = geoms[i].intersection(end.buffer(2 * gap)).intersects(others)
        ends.setdefault(names[i], []).append((end, gap, past))
    for road, misses in ends.items():
        if len(misses) == 1:
            end, gap, past = misses[0]
            why = f"{length(gap)} {'past' if past else 'short'}"
        else:
            gaps = sorted(gap for _, gap, _ in misses)
            why = f"{len(misses)} ends {length(gaps[0])} to {length(gaps[-1])} off"
        mark(road, "end", misses[0][0].coords[0], why)
        for end, _, _ in misses[1:]:
            x, y = f(end.x, end.y)
            marks.append(f'<circle cx="{n(x)}" cy="{n(y)}" r="4.5" class="ring"/>')
    # The crossings with no vertex, each once; a road that was digitized twice crosses its copy
    crossings = sorted({where(reason) for reason in unnoded.values()})
    for p in crossings:
        marks.append(cross(*f(*p)))
    for i in sorted(unnoded):
        twins = [j for j in sorted(unnoded) if j > i and names[j] == names[i]]
        for j in twins:
            meets = shapely.get_parts(geoms[i].intersection(geoms[j]))
            if len(meets) > 2:
                mark(names[i], "twice", meets[0].coords[0], "digitized twice")
    for i in sorted(invalid):
        why = "no length" if geoms[i].length == 0 else invalid[i]
        mark(names[i], why, geoms[i].coords[0], why)
    for road in dict.fromkeys(names[i] for i in sorted(three_d)):
        merged = shapely.line_merge(
            shapely.union_all([geoms[i] for i in three_d if names[i] == road])
        )
        # (most of the way along, as the road's middle is at an end of another that misses)
        middle = shapely.get_parts(merged)[0].interpolate(0.8, normalized=True)
        mark(road, "Z", (middle.x, middle.y), "Z values")
    marks.append(label(14, 24, "○ ends that miss", cls="lab tiny acc bg"))
    marks.append(label(14, 34, "× crossings with no vertex", cls="lab tiny acc bg"))
    n_ends = sum(len(misses) for misses in ends.values())
    dims = (
        f"{plural(n_ends, 'end')} that miss · {plural(len(crossings), 'crossing')} with no vertex "
        f"· {len(invalid)} not valid · Z on {plural(len(three_d), 'section')}"
    )
    title = (
        "australia_roads, with what a validation finds: the roads with an end that misses the "
        "others (col_vals_geo_not_dangling(tolerance=10)), the crossings with no vertex "
        "(col_vals_geo_noded, with the bridge left out by pre=), the roads that aren't valid "
        '(col_vals_geo_valid()) and the ones with Z values (col_vals_geo_type(dims="xy")): '
        + listing(found)
        + f"; {plural(len(crossings), 'crossing')} with no vertex in all, on "
        f"{plural(len(unnoded), 'road')}."
    )
    caption = "col_vals_geo_not_dangling(tolerance=10) · …_noded(pre=…) · …_valid() · …_type(…)"
    return card(t, title, "".join(out + marks), caption, dims)


# ── german_wind_turbines ──────────────────────────────────────────────────────────────────

# The dataset's CRS, ETRS89 / UTM zone 32N
UTM_32N = "EPSG:25832"

# Germany, the countries around it and the North Sea (longitude and latitude), to be cut in UTM
# zone 32N to the map's box
NEAR_GERMANY = (-6.0, 44.0, 27.0, 58.0)

# The turbines out at sea
OFFSHORE = "North Sea EEZ"

# The distance within which two turbines are at one place, and the one past which a turbine is
# alone (in metres)
STACKED_WITHIN = 5
ALONE = 20_000

# Where the fault card puts the labels of the turbines (from each one, the leader's end)
TURBINE_FLAGS = {"WT0094": (12, 34), "WT0409": (12, -12), "WT0491": (12, 10)}


@functools.cache
def german_wind_turbines_faults() -> tuple[dict[int, str], dict[int, str], dict[int, str]]:
    """The turbines out of the CRS's area of use, the ones at the place of another, and the ones
    far from all the others, with the reasons."""
    v = (
        pb.Validate(data=geo_dataset("german_wind_turbines"))
        .col_vals_geo_valid(columns="geometry", crs_area=True)
        .col_vals_geo_not_stacked(columns="geometry", within=STACKED_WITHIN)
        .col_vals_geo_not_isolated(columns="geometry", max_distance=ALONE)
        .interrogate(extract_limit=EXTRACT_LIMIT)
    )
    outside, stacked, alone = failing_reasons(v)
    return outside, stacked, alone


def in_zone(g: Any) -> bool:
    """Whether a turbine is in UTM zone 32N's range of coordinates (the others are far off)."""
    return 0 < g.x < 1_000_000 and 5_000_000 < g.y < 7_000_000


def to_utm(g: Any) -> Any:
    transformer = pyproj.Transformer.from_crs("EPSG:4326", UTM_32N, always_xy=True)
    return shapely.transform(g, transformer.transform, interleaved=False)


@functools.cache
def germany_bounds() -> Bounds:
    """The map's bounds in UTM zone 32N: Germany and its turbines, as wide as the map's box."""
    turbines = [g for g in geo_dataset("german_wind_turbines").geometry if in_zone(g)]
    minx, miny, maxx, maxy = shapely.total_bounds([to_utm(_boundaries()["DE"]), *turbines])
    pad = 20_000
    _, _, w, h = MAP_BOX
    wider = ((maxy - miny + 2 * pad) * w / h - (maxx - minx)) / 2
    return minx - wider, miny - pad, maxx + wider, maxy + pad


@functools.cache
def germany_map() -> tuple[str, str]:
    """The paths of the countries around Germany and of Germany, in UTM zone 32N."""
    f = fitter(germany_bounds(), lonlat=False)
    paths = {}
    for code in codes_in(NEAR_GERMANY):
        outline = shapely.clip_by_rect(_boundaries()[code].simplify(0.05), *NEAR_GERMANY)
        paths[code] = path(shapely.clip_by_rect(to_utm(outline), *germany_bounds()), f)
    germany = paths.pop("DE")
    return " ".join(paths.values()), germany


def germany_drawn() -> list[str]:
    others, germany = germany_map()
    return [f'<path d="{others}" class="land"/>', f'<path d="{germany}" class="zone"/>']


def misread(x: float, y: float) -> str:
    """What a turbine out of UTM zone 32N's area of use is, if it's in Germany when read another
    way."""
    germany = _boundaries()["DE"]
    for crs, (a, b), why in [
        ("EPSG:31467", (x, y), "in Gauss–Krüger zone 3"),
        (UTM_32N, (y, x), "easting and northing swapped"),
    ]:
        lon, lat = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(a, b)
        if germany.contains(shapely.Point(lon, lat)):
            return why
    return "out of the area of use"


def turbine(x: float, y: float, s: float, color: str, turn: float) -> str:
    """A wind turbine for the emblem: a tower, a hub and three blades, turned by `turn`."""
    blades = "".join(
        f'<path d="M 0,0 L {n(-1.2 * s)},{n(-0.2 * s)} L 0,{n(-7 * s)} L {n(1.2 * s)},'
        f'{n(-0.2 * s)} Z" transform="rotate({turn + a})" fill="{color}"/>'
        for a in (0, 120, 240)
    )
    return (
        f'<g transform="translate({n(x)},{n(y)})"><path d="M {n(-0.6 * s)},{n(10 * s)} L -0.3,0 '
        f'L 0.3,0 L {n(0.6 * s)},{n(10 * s)} Z" fill="{color}"/>{blades}'
        f'<circle r="{n(0.8 * s)}" fill="{color}"/></g>'
    )


def german_wind_turbines_emblem() -> str:
    f = fitter((5.5, 47.2, 15.2, 55.1), box=(40, 22, 160, 150))
    outline = path(_boundaries()["DE"].simplify(0.06), f)
    art = [f'<path d="{outline}" fill="#d8f3dc" stroke="#1b4332" stroke-width="1.2"/>']
    for lon, lat, turn in [
        (9.4, 54.0, 0), (8.0, 53.0, 25), (13.2, 52.5, 50), (11.4, 51.6, 10), (10.6, 52.7, 70),
        (8.0, 50.4, 30),
    ]:  # fmt: skip
        x, y = f(lon, lat)
        art.append(turbine(x, y - 12, 1.7, "#1b4332", turn))
    return emblem(
        "windkraft",
        "turbines · EPSG:25832",
        "#ffffff",
        "#1b4332",
        "".join(art),
        font="Futura",
        size=30,
        alt="The german_wind_turbines emblem: Germany in pale green, with wind turbines on it.",
    )


def german_wind_turbines_portrait(t: dict[str, str]) -> str:
    turbines = geo_dataset("german_wind_turbines")
    f = fitter(germany_bounds(), lonlat=False)
    out, off = germany_drawn(), []
    for name, state, g in zip(turbines["turbine"], turbines["state"], turbines.geometry):
        if not in_zone(g):
            off.append(name)
            continue
        x, y = f(g.x, g.y)
        cls = "dot acc" if state == OFFSHORE else "dot"
        out.append(f'<circle cx="{n(x)}" cy="{n(y)}" r="1.3" class="{cls}"/>')
    out.append(key(14, 24, dot_mark("dot"), "on land"))
    out.append(key(14, 34, dot_mark("dot acc"), f"in the {OFFSHORE}"))
    at_sea = int((turbines["state"] == OFFSHORE).sum())
    dims = f"{len(turbines)} rows · {', '.join(turbines.columns)} · EPSG:25832"
    title = (
        f"german_wind_turbines: {len(turbines) - len(off)} of its {len(turbines)} wind turbines "
        f"on a map in UTM zone 32N (the dataset's CRS), with the {at_sea} in the {OFFSHORE} in the "
        f"accent color; {listing(off)} are off the map."
    )
    return card(t, title, "".join(out), 'pb.load_dataset("german_wind_turbines")', dims)


def german_wind_turbines_faults_card(t: dict[str, str]) -> str:
    turbines = geo_dataset("german_wind_turbines")
    outside, stacked, alone = german_wind_turbines_faults()
    names, geoms = list(turbines["turbine"]), list(turbines.geometry)
    f = fitter(germany_bounds(), lonlat=False)
    out, marks, found = germany_drawn(), [], []
    faulty = set(outside) | set(stacked) | set(alone)
    for i, g in enumerate(geoms):
        if in_zone(g) and i not in faulty:
            x, y = f(g.x, g.y)
            out.append(f'<circle cx="{n(x)}" cy="{n(y)}" r="1.3" class="dot dim"/>')

    def mark(i: int, s: str) -> None:
        x, y = f(geoms[i].x, geoms[i].y)
        dx, dy = TURBINE_FLAGS.get(names[i], (12, -12))
        marks.append(flag(x, y, s, dx, dy, "lab tiny acc bg"))

    # The ones off the map, by what they are
    off: dict[str, list[str]] = {}
    for i in sorted(outside):
        off.setdefault(misread(geoms[i].x, geoms[i].y), []).append(names[i])
    for why, which in off.items():
        found.append(f"{listing(which)} ({why}, off the map)")
    # The ones at one place, in pairs
    paired: set[int] = set()
    for i in sorted(stacked):
        if i in paired:
            continue
        j = min((j for j in stacked if j != i), key=lambda j: geoms[i].distance(geoms[j]))
        paired |= {i, j}
        apart = geoms[i].distance(geoms[j])
        why = "at one place" if apart == 0 else f"{length(apart)} apart"
        mark(i, f"{names[i]} and {names[j]}: {why}")
        found.append(f"{names[i]} and {names[j]} ({why})")
    for i in sorted(alone):
        if in_zone(geoms[i]):
            why = f"none within {ALONE // 1000} km"
            mark(i, f"{names[i]}: {why}")
            found.append(f"{names[i]} ({why})")
    # (listed at the bottom left, over France)
    top = MAP_BOX[1] + MAP_BOX[3] - 6 - 10 * len(off)
    marks.append(label(14, top, "off the map:", cls="lab tiny bold acc bg"))
    for k, (why, which) in enumerate(off.items()):
        marks.append(
            label(14, top + 10 * (k + 1), f"{listing(which)}: {why}", cls="lab tiny acc bg")
        )
    dims = (
        f"{plural(len(outside), 'turbine')} out of the CRS's area of use · {len(stacked)} at one "
        f"place · {len(alone)} alone"
    )
    title = (
        "german_wind_turbines, with what a validation finds: the turbines out of the area of use "
        "of their CRS (col_vals_geo_valid(crs_area=True)), the ones at the place of another "
        f"(col_vals_geo_not_stacked(within={STACKED_WITHIN})), and the ones far from all the "
        f"others (col_vals_geo_not_isolated(max_distance={ALONE})): " + listing(found) + "."
    )
    caption = (
        f"col_vals_geo_valid(crs_area=True) · …_not_stacked(within={STACKED_WITHIN}) · "
        "…_not_isolated(…)"
    )
    return card(t, title, "".join(out + marks), caption, dims)


# ── All of them ───────────────────────────────────────────────────────────────────────────

FIGURES: dict[str, tuple[Callable[[], str], Callable[..., str], Callable[..., str]]] = {
    "small_table": (small_table_emblem, small_table_portrait, small_table_faults_card),
    "game_revenue": (game_revenue_emblem, game_revenue_portrait, game_revenue_faults_card),
    "nycflights": (nycflights_emblem, nycflights_portrait, nycflights_faults_card),
    "global_sales": (global_sales_emblem, global_sales_portrait, global_sales_faults_card),
    "training_runs": (training_runs_emblem, training_runs_portrait, training_runs_faults_card),
    "depots": (depots_emblem, depots_portrait, depots_faults_card),
    "service_zones": (service_zones_emblem, service_zones_portrait, service_zones_faults_card),
    "toronto_roads": (toronto_roads_emblem, toronto_roads_portrait, toronto_roads_faults_card),
    "toronto_districts": (
        toronto_districts_emblem,
        toronto_districts_portrait,
        toronto_districts_faults_card,
    ),
    "weather_stations": (
        weather_stations_emblem,
        weather_stations_portrait,
        weather_stations_faults_card,
    ),
    "pacific_tracks": (pacific_tracks_emblem, pacific_tracks_portrait, pacific_tracks_faults_card),
    "lisbon_parcels": (lisbon_parcels_emblem, lisbon_parcels_portrait, lisbon_parcels_faults_card),
    "eu_shipments": (eu_shipments_emblem, eu_shipments_portrait, eu_shipments_faults_card),
    "china_rail_stations": (
        china_rail_stations_emblem,
        china_rail_stations_portrait,
        china_rail_stations_faults_card,
    ),
    "china_rail_lines": (
        china_rail_lines_emblem,
        china_rail_lines_portrait,
        china_rail_lines_faults_card,
    ),
    "australia_roads": (
        australia_roads_emblem,
        australia_roads_portrait,
        australia_roads_faults_card,
    ),
    "german_wind_turbines": (
        german_wind_turbines_emblem,
        german_wind_turbines_portrait,
        german_wind_turbines_faults_card,
    ),
}


def figures() -> dict[str, str]:
    """Each file's name and contents."""
    out = {}
    for name, (draw_emblem, draw_portrait, draw_faults) in FIGURES.items():
        out[f"{slug(name)}.emblem.svg"] = draw_emblem()
        for theme, t in THEMES.items():
            out[f"{slug(name)}.portrait.{theme}.svg"] = draw_portrait(t)
            out[f"{slug(name)}.faults.{theme}.svg"] = draw_faults(t)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, content in figures().items():
        path = OUT / name
        path.write_text(content, encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
