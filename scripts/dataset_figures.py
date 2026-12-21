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
from html import escape
from pathlib import Path
from typing import Any, Callable

import narwhals as nw
import polars as pl

import pointblank as pb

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
    "Mono": MONO,
}

# GitHub's colors for the panel and the text, with an orange accent for what a check finds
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


def failing(validation: pb.Validate) -> list[set[int]]:
    """The failing rows of each step (0-based), from the step's extract."""
    rows = []
    for info in validation.validation_info:
        extract = validation.get_data_extracts(i=info.i, frame=True)
        found = set() if extract is None else {r - 1 for r in nw.from_native(extract)["_row_num_"]}
        assert len(found) == info.n_failed, info.assertion_type
        rows.append(found)
    return rows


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


# ── All of them ───────────────────────────────────────────────────────────────────────────

FIGURES: dict[str, tuple[Callable[[], str], Callable[..., str], Callable[..., str]]] = {
    "small_table": (small_table_emblem, small_table_portrait, small_table_faults_card),
    "game_revenue": (game_revenue_emblem, game_revenue_portrait, game_revenue_faults_card),
    "nycflights": (nycflights_emblem, nycflights_portrait, nycflights_faults_card),
    "global_sales": (global_sales_emblem, global_sales_portrait, global_sales_faults_card),
    "training_runs": (training_runs_emblem, training_runs_portrait, training_runs_faults_card),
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
