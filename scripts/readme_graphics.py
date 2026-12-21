"""Draw the README's figures: a light and a dark SVG of each, in `assets/readme/`.

Run from the repository root, after changing anything here or anything the figures show:

    .venv/bin/python scripts/readme_graphics.py

- `hero`: the wordmark over a grid of test units being checked, with the tagline and what
  Pointblank has
- `interrogate`: a validation plan running over `small_table`, step by step, and the report it
  gives (the README's Quick Start)
- `catalog`: every validation method, by the kind of check it does
- `backends`: one plan running on DataFrames, files and databases, and what comes out of it
- `compare`: two tables lined up by key, as `pb.compare()` sees them

With `--report`, it also draws `report.png`, the Quick Start's validation report, and a
`report.{language}.png` in the language of each translated README (`translations/`). These need
nokap (`pip install nokap`) for its headless browser.

The numbers are Pointblank's, computed when the script runs, and `tests/test_readme.py` checks
that the files are current. A README can't run scripts, but an SVG shown as an image plays the
CSS animations in its own `<style>`, so that's all these use, with system fonts (an image can't
load any). Every animation ends on the still picture, which is all that shows with reduced
motion.
"""

from __future__ import annotations

import functools
import re
import sys
from html import escape
from pathlib import Path
from typing import Any

import narwhals as nw
import numpy as np
import polars as pl
import yaml

import pointblank as pb
from pointblank._compare_report import STATUS_COLORS
from pointblank._constants import REPORTING_LANGUAGES, SEVERITY_LEVEL_COLORS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "readme"

SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"

GREEN = SEVERITY_LEVEL_COLORS["green"]
SEVERITY = {k: SEVERITY_LEVEL_COLORS[k] for k in ("warning", "error", "critical")}

# The logo's colors, with GitHub's for the panel and the text around them
THEMES = {
    "light": {
        "name": "light",
        "wordmark": "#3C0000",
        "red": "#E20000",
        "ink": "#1f2328",
        "panel": "#ffffff",
        "surface": "#f6f8fa",
        "border": "#d0d7de",
        "muted": "#59636e",
        "faint": "#8c959f",
        "grid": "#eaeef2",
        "fn": "#8250df",
        "str": "#0a3069",
        "num": "#0550ae",
        "tint": ".10",
    },
    "dark": {
        "name": "dark",
        "wordmark": "#EDE6E3",
        "red": "#FF3B30",
        "ink": "#e6edf3",
        "panel": "#0d1117",
        "surface": "#161b22",
        "border": "#30363d",
        "muted": "#9198a1",
        "faint": "#6e7681",
        "grid": "#21262d",
        "fn": "#d2a8ff",
        "str": "#a5d6ff",
        "num": "#79c0ff",
        "tint": ".16",
    },
}


def css(t: dict[str, str]) -> str:
    """The animations, timed by `--t` (when) and `--d` (for how long).

    `flash` shows something for `--d`, then hides it, and `blip` flares it up once; both are
    hidden when nothing animates. `flow` sends a pulse along a path, over and over, and `blink`
    is the logo's: now and then a dot turns gray, then yellow, then red again.
    """
    return f"""
text {{ font-family: {SANS}; }}
.mono {{ font-family: {MONO}; }}
.draw {{ stroke-dasharray: 1;
        animation: draw var(--d, .8s) var(--t, 0s) cubic-bezier(.6,0,.3,1) both; }}
@keyframes draw {{ from {{ stroke-dashoffset: 1; }} to {{ stroke-dashoffset: 0; }} }}
.fade {{ animation: fade .6s var(--t, 0s) ease-out both; }}
@keyframes fade {{ from {{ opacity: 0; }} }}
.rise {{ animation: rise .7s cubic-bezier(.2,.8,.2,1) var(--t, 0s) both; }}
@keyframes rise {{ from {{ opacity: 0; transform: translateY(8px); }} }}
.pop {{ transform-box: fill-box; transform-origin: center;
       animation: pop .5s cubic-bezier(.3,1.6,.5,1) var(--t, 0s) both; }}
@keyframes pop {{ from {{ transform: scale(0); }} }}
.ping {{ opacity: 0; transform-box: fill-box; transform-origin: center;
        animation: ping var(--d) ease-out var(--t) infinite; }}
@keyframes ping {{ 0% {{ opacity: .9; transform: scale(1); }}
                  14%, 100% {{ opacity: 0; transform: scale(3.2); }} }}
.glow {{ opacity: 0; animation: glow var(--d) ease-in-out var(--t) infinite; }}
@keyframes glow {{ 0%, 100% {{ opacity: 0; }} 6% {{ opacity: 1; }} 16% {{ opacity: 0; }} }}
.flash {{ opacity: 0; animation: flash var(--d) linear var(--t) forwards; }}
@keyframes flash {{ 0%, 99% {{ opacity: 1; }} 100% {{ opacity: 0; }} }}
.blip {{ opacity: 0; animation: blip var(--d, .5s) ease-out var(--t) forwards; }}
@keyframes blip {{ 25% {{ opacity: 1; }} 100% {{ opacity: 0; }} }}
.sweep {{ opacity: 0; animation: sweep var(--d) linear var(--t) forwards; }}
@keyframes sweep {{ 0%, 94% {{ opacity: 1; }}
                   100% {{ opacity: 0; transform: translate(var(--dx, 0px), var(--dy, 0px)); }} }}
.flow {{ stroke-dasharray: .06 2; stroke-dashoffset: .1;
        animation: flow var(--d) linear var(--t) infinite; }}
@keyframes flow {{ 0% {{ stroke-dashoffset: .1; }} 55%, 100% {{ stroke-dashoffset: -1.1; }} }}
.pulse {{ transform-box: fill-box; transform-origin: center;
         animation: pulse var(--d) ease-in-out var(--t) infinite; }}
@keyframes pulse {{ 0%, 45%, 100% {{ transform: scale(1); }} 20% {{ transform: scale(1.45); }} }}
.blink {{ animation: blink 20s linear var(--t) infinite; }}
@keyframes blink {{ 0%, 60%, 75%, 100% {{ fill: {t["red"]}; }}
                   65% {{ fill: #888888; }} 70% {{ fill: #FFCC00; }} }}
@media (prefers-reduced-motion: reduce) {{
  * {{ animation: none !important; }}
  .flow, .sweep {{ display: none; }}
}}
"""


def at(start: float, duration: float | None = None, **more: str) -> str:
    """A `style` attribute setting when (and for how long) an animation runs."""
    d = f";--d:{duration:.2f}s" if duration is not None else ""
    extra = "".join(f";--{k}:{v}" for k, v in more.items())
    return f' style="--t:{start:.2f}s{d}{extra}"'


def n(v: float) -> str:
    """A coordinate, to a tenth."""
    return f"{v:.1f}".rstrip("0").rstrip(".")


def svg(t: dict[str, str], width: int, height: int, title: str, defs: str, body: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">\n'
        f"<title>{escape(title)}</title>\n<style>{css(t)}</style>\n<defs>{defs}</defs>\n"
        f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="14" '
        f'fill="{t["panel"]}" stroke="{t["border"]}"/>\n' + "\n".join(body) + "\n</svg>\n"
    )


def text(
    x: float,
    y: float,
    s: str,
    *,
    size: float = 12,
    fill: str,
    anchor: str = "start",
    weight: int = 400,
    cls: str = "",
    style: str = "",
    extra: str = "",
) -> str:
    c = f' class="{cls}"' if cls else ""
    a = f' text-anchor="{anchor}"' if anchor != "start" else ""
    w = f' font-weight="{weight}"' if weight != 400 else ""
    return (
        f'<text{c} x="{n(x)}" y="{n(y)}" font-size="{size}"{w}{a} fill="{fill}"{extra}{style}>'
        f"{s}</text>"
    )


def rect(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: str,
    rx: float = 0,
    stroke: str = "",
    cls: str = "",
    style: str = "",
    extra: str = "",
) -> str:
    c = f' class="{cls}"' if cls else ""
    r = f' rx="{n(rx)}"' if rx else ""
    s = f' stroke="{stroke}"' if stroke else ""
    return (
        f'<rect{c} x="{n(x)}" y="{n(y)}" width="{n(w)}" height="{n(h)}"{r} fill="{fill}"{s}'
        f"{extra}{style}/>"
    )


def caps(x: float, y: float, s: str, t: dict[str, str], **kw: Any) -> str:
    """A small heading in capitals."""
    return text(
        x, y, s.upper(), size=11, weight=700, fill=t["muted"], extra=' letter-spacing=".08em"', **kw
    )


def code(x: float, y: float, line: str, t: dict[str, str], size: float = 11.5) -> str:
    """A line of Python, with its calls, strings and numbers colored."""
    parts = []
    # The split's odd items are the matches: a string, a number or the name of a call
    for i, token in enumerate(re.split(r'(r?"[^"]*"|\b\d+\b|[A-Za-z_]+(?=\())', line)):
        if not token:
            continue
        if i % 2 == 0:
            kind = "ink"
        elif token.startswith(('"', 'r"')):
            kind = "str"
        else:
            kind = "num" if token.isdigit() else "fn"
        parts.append(f'<tspan fill="{t[kind]}">{escape(token)}</tspan>')
    return (
        f'<text class="mono" x="{n(x)}" y="{n(y)}" font-size="{size}" xml:space="preserve">'
        + "".join(parts)
        + "</text>"
    )


def curve(x1: float, y1: float, x2: float, y2: float) -> str:
    """A horizontal S-curve from one point to another."""
    mx = (x1 + x2) / 2
    return f"M{n(x1)},{n(y1)} C{n(mx)},{n(y1)} {n(mx)},{n(y2)} {n(x2)},{n(y2)}"


# ── The data ──────────────────────────────────────────────────────────────────────────────

# The README's Quick Start: small_table, a step for each kind of thing that can go wrong, and
# thresholds of 1, 3 and 5 failing test units for 'warning', 'error' and 'critical'
THRESHOLDS = (1, 3, 5)
PLAN = [
    "(",
    "    pb.Validate(small_table, thresholds=(1, 3, 5))",
    '    .col_vals_gt("d", 100)',
    '    .col_vals_le("c", 5)',
    '    .col_vals_regex("b", r"^\\d-[a-z]{3}-\\d{3}$")',
    '    .col_vals_ge("a", 3)',
    '    .col_vals_not_null("c")',
    '    .col_vals_in_set("f", ["low", "mid", "high"])',
    "    .rows_distinct()",
    "    .interrogate()",
    ")",
]

# The translated READMEs (`translations/README.{suffix}.md`), and the language of their reports
TRANSLATIONS = {
    "fr": "fr",
    "de": "de",
    "it": "it",
    "es": "es",
    "pt-BR": "pt",
    "nl": "nl",
    "zh-CN": "zh-Hans",
    "ja": "ja",
    "ko": "ko",
    "hi": "hi",
    "ar": "ar",
}


def plan(lang: str | None = None) -> list[str]:
    """The Quick Start's code, with its report in `lang` (as in the translated READMEs)."""
    if lang is None:
        return PLAN
    return [line.replace("(1, 3, 5))", f'(1, 3, 5), lang="{lang}")') for line in PLAN]


@functools.cache
def quick_start() -> dict[str, Any]:
    """The Quick Start's validation, each step's failing rows, and the table it ran on."""
    small_table = pb.load_dataset("small_table")
    validation = eval("\n".join(PLAN), {"pb": pb, "small_table": small_table})
    steps = []
    for info in validation.validation_info:
        extract = validation.get_data_extracts(i=info.i, frame=True)
        failing = set() if extract is None else set(nw.from_native(extract)["_row_num_"])
        level = next((k for k in ("critical", "error", "warning") if getattr(info, k)), None)
        steps.append(
            {
                "method": info.assertion_type,
                "column": info.column if isinstance(info.column, str) else None,
                "n": info.n,
                "passed": info.n_passed,
                "failed": info.n_failed,
                "exceeded": {k: bool(getattr(info, k)) for k in ("warning", "error", "critical")},
                "level": level,
                "failing": {r - 1 for r in failing},  # 0-based rows
            }
        )
        assert len(steps[-1]["failing"]) == info.n_failed, info.assertion_type
    data = nw.from_native(small_table)
    return {
        "validation": validation,
        "steps": steps,
        "cols": {name: data[name].to_list() for name in data.columns},
        "rows": len(data),
    }


@functools.cache
def orders() -> dict[str, Any]:
    """The orders from the Comparing Tables guide, and their comparison."""
    source = pl.DataFrame(
        {
            "order_id": [1001, 1002, 1003, 1004, 1005],
            "customer": ["Ana", "Ben", "Cho", "Dev", "Eli"],
            "amount": [25.00, 40.50, 12.75, 99.99, 5.00],
            "status": ["shipped", "shipped", "pending", "shipped", "cancelled"],
        }
    )
    target = pl.DataFrame(
        {
            "order_id": [1001, 1002, 1004, 1005, 1006],
            "customer": ["Ana", "Ben", "Dev", "Eli", "Fay"],
            "amount": [25.00, 45.50, 99.99, 5.00, 18.25],
            "status": ["shipped", "shipped", "shipped", "cancelled", "pending"],
        }
    )
    comparison = pb.compare(source, target, keys="order_id")
    status: dict[int, str] = {}
    for kind in ("changed", "missing", "extra"):
        for key in comparison.rows(kind)["order_id"].to_list():
            status[key] = kind
    keys = sorted(set(source["order_id"]) | set(target["order_id"]))
    for key in keys:
        status.setdefault(key, "match")
    changed = {}
    for row in comparison.rows("changed").iter_rows(named=True):
        for col in ("customer", "amount", "status"):
            if row[f"{col}_source"] != row[f"{col}_target"]:
                changed[(row["order_id"], col)] = (row[f"{col}_source"], row[f"{col}_target"])
    n_compared = comparison.n_match + comparison.n_changed
    n_values = n_compared * len(comparison.compared_columns)
    return {
        "source": source,
        "target": target,
        "comparison": comparison,
        "keys": keys,
        "status": status,
        "changed": changed,
        "n_values": n_values,
    }


# Every validation method, by the kind of check it does (`tests/test_readme.py` checks that
# these are all the methods in the reference, and that each appears once)
CATALOG = {
    "Comparisons": [
        "col_vals_gt",
        "col_vals_lt",
        "col_vals_ge",
        "col_vals_le",
        "col_vals_eq",
        "col_vals_ne",
        "col_vals_between",
        "col_vals_outside",
    ],
    "Sets and patterns": [
        "col_vals_in_set",
        "col_vals_not_in_set",
        "col_vals_regex",
        "col_vals_str_len",
        "col_vals_within_spec",
        "col_vals_in_table",
    ],
    "Missing values": [
        "col_vals_null",
        "col_vals_not_null",
        "col_vals_blank",
        "col_vals_not_blank",
        "col_pct_null",
        "col_pct_missing",
        "col_missing_coded",
        "col_missing_only_coded",
        "col_missing_consistent",
    ],
    "Trends and outliers": [
        "col_vals_increasing",
        "col_vals_decreasing",
        "col_vals_not_outlier",
        "col_vals_within_runs",
    ],
    "Rows and tables": [
        "rows_distinct",
        "rows_complete",
        "col_exists",
        "col_schema_match",
        "col_count_match",
        "row_count_match",
        "data_freshness",
        "tbl_match",
        "tbl_reconcile",
    ],
    "Custom and AI": ["col_vals_expr", "col_vals_sql", "conjointly", "specially", "prompt"],
    "Aggregates": [
        f"col_{stat}_{op}" for stat in ("sum", "avg", "sd") for op in ("gt", "lt", "ge", "le", "eq")
    ],
    "Text and ML": [
        "col_vals_scored",
        "rows_near_distinct",
        "rows_not_contaminated",
        "col_vals_chat_format",
        "col_vals_text_quality",
        "col_vals_in_language",
        "col_vals_token_len",
        "col_vals_no_pii",
    ],
    "Geospatial": [
        "col_vals_geo_valid",
        "col_vals_geo_in_region",
        "col_vals_geo_type",
        "col_geo_crs_match",
        "col_vals_geo_precision",
        "col_vals_geo_not_stacked",
        "col_vals_geo_speed",
        "col_vals_geo_not_overlapping",
        "col_vals_geo_coverage",
        "col_vals_geo_not_dangling",
        "col_vals_geo_noded",
        "col_vals_geo_not_isolated",
    ],
}

# Each kind's color, in each theme
KIND_COLORS = {
    "Comparisons": ("#3C6E9A", "#6CA0D6"),
    "Sets and patterns": ("#4E9A6B", "#6CC28F"),
    "Missing values": ("#C57B3C", "#E39C5E"),
    "Trends and outliers": ("#3F9C9C", "#5CC4C4"),
    "Rows and tables": ("#8E6FB5", "#B394DD"),
    "Custom and AI": ("#B84A7A", "#E07AA6"),
    "Aggregates": ("#6A6A80", "#A3A3B8"),
    "Text and ML": ("#A07A00", "#D9B23A"),
    "Geospatial": ("#5B7F2E", "#8DB55A"),
}

# The reference sections that list validation methods
STEP_SECTIONS = {"Validation Steps", "Geospatial", "Aggregation Steps"}


def validation_methods() -> list[str]:
    """The validation methods in the API reference."""
    config = yaml.safe_load((ROOT / "great-docs.yml").read_text())
    return [
        item.removeprefix("Validate.")
        for section in config["reference"]["sections"]
        if section["title"] in STEP_SECTIONS
        for item in section["contents"]
        if isinstance(item, str) and item.startswith("Validate.")
    ]


# The backends, by the extra that installs each
BACKENDS = {
    "pl": ("Polars", "DataFrame"),
    "pd": ("Pandas", "DataFrame"),
    "pyspark": ("PySpark", "DataFrame"),
    "duckdb": ("DuckDB", "Database"),
    "postgres": ("PostgreSQL", "Database"),
    "mysql": ("MySQL", "Database"),
    "sqlite": ("SQLite", "Database"),
    "mssql": ("SQL Server", "Database"),
    "snowflake": ("Snowflake", "Database"),
    "bigquery": ("BigQuery", "Database"),
    "databricks": ("Databricks", "Database"),
}


def backends() -> dict[str, tuple[str, str]]:
    """The backends that have an extra in `pyproject.toml`."""
    pyproject = (ROOT / "pyproject.toml").read_text()
    section = pyproject.split("[project.optional-dependencies]")[1].split("\n[")[0]
    extras = set(re.findall(r"^([\w-]+) = \[", section, re.MULTILINE))
    return {extra: value for extra, value in BACKENDS.items() if extra in extras}


def countries() -> int:
    """The countries that test data can come from."""
    data = ROOT / "pointblank" / "countries" / "data"
    return sum(1 for path in data.iterdir() if path.is_dir() and not path.name.startswith("_"))


def counts() -> dict[str, int]:
    """The hero's numbers."""
    return {
        "validation methods": len(validation_methods()),
        "data backends": len(backends()),
        "report languages": len(REPORTING_LANGUAGES),
        "countries of test data": countries(),
    }


def logo() -> dict[str, Any]:
    """The wordmark's letters, and its dots (`(cx, cy, r, shadow r)`), from the logo."""
    source = (ROOT / "assets" / "pointblank_logo.light.svg").read_text()
    group = re.search(r'<g id="Pointblank" transform="translate\(([\d.]+), ([\d.]+)\)"', source)
    assert group
    letters = re.findall(r'<path d="([^"]+)" id="\w"', source)
    shadows = re.findall(
        r'<circle id="shadow-\d+"[^>]*cx="([\d.]+)" cy="([\d.]+)" r="([\d.]+)"', source
    )
    dots = re.findall(
        r'<circle id="Oval[\w-]*"[^>]*cx="([\d.]+)" cy="([\d.]+)" r="([\d.]+)"', source
    )
    assert len(letters) == 10 and len(dots) == len(shadows) == 10
    return {
        "offset": (float(group[1]), float(group[2])),
        "letters": letters,
        "dots": [
            (float(x), float(y), float(r), float(s[2]))
            for (x, y, r), s in zip(dots, shadows, strict=True)
        ],
        "width": 2481,
        "height": 441,
    }


# ── The hero ──────────────────────────────────────────────────────────────────────────────


def hero(t: dict[str, str]) -> str:
    W, H, cx = 960, 340, 480
    pitch, dot, scan_start, scan_time = 16, 3.4, 0.15, 2.6
    mid = pitch / 2
    rng = np.random.default_rng(626)
    mark = logo()

    def scan_at(x: float) -> float:
        """When the scan reaches x."""
        return scan_start + scan_time * (x + 40) / (W + 40)

    defs = (
        f'<pattern id="cells" width="{pitch}" height="{pitch}" patternUnits="userSpaceOnUse">'
        f'<circle cx="{mid}" cy="{mid}" r="{dot}" fill="{t["grid"]}"/></pattern>'
        f'<pattern id="passed" width="{pitch}" height="{pitch}" patternUnits="userSpaceOnUse">'
        f'<circle cx="{mid}" cy="{mid}" r="{dot}" fill="{GREEN}" '
        f'fill-opacity="{".38" if t["name"] == "light" else ".42"}"/></pattern>'
        f'<radialGradient id="hush" gradientUnits="userSpaceOnUse" cx="{cx}" cy="172" r="430" '
        f'gradientTransform="translate({cx} 172) scale(1 .44) translate(-{cx} -172)">'
        '<stop offset=".5" stop-color="#fff" stop-opacity=".12"/>'
        '<stop offset=".95" stop-color="#fff"/></radialGradient>'
        f'<mask id="quiet"><rect width="{W}" height="{H}" fill="url(#hush)"/></mask>'
        f'<clipPath id="panel"><rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="13"/>'
        "</clipPath>"
        f'<linearGradient id="beam" x1="0" x2="1" y1="0" y2="0">'
        f'<stop offset="0" stop-color="{t["red"]}" stop-opacity="0"/>'
        f'<stop offset="1" stop-color="{t["red"]}" stop-opacity=".22"/></linearGradient>'
    )

    # The test units, checked column by column as the scan goes by; a few of them fail
    cells = [f'<rect width="{W}" height="{H}" fill="url(#cells)"/>']
    for col in range(W // pitch):
        x = col * pitch
        cells.append(
            f'<rect class="fade" x="{x}" y="0" width="{pitch}" height="{H}" fill="url(#passed)"'
            f"{at(scan_at(x + mid))}/>"
        )
    failing = []
    while len(failing) < 34:
        col, row = int(rng.integers(0, W // pitch)), int(rng.integers(0, H // pitch))
        if (col, row) not in failing:
            failing.append((col, row))
    for col, row in failing:
        x, y = col * pitch + mid, row * pitch + mid
        cells.append(
            f'<circle class="pop" cx="{n(x)}" cy="{n(y)}" r="{dot + 0.6}" fill="{t["red"]}"'
            f"{at(scan_at(x))}/>"
        )
    # Now and then a failing unit away from the words lights up
    lit = [(c, r) for c, r in failing if abs(c * pitch - cx) > 300 or r * pitch < 20]
    for col, row in lit[:10]:
        x, y = col * pitch + mid, row * pitch + mid
        cells.append(
            f'<circle class="ping" cx="{n(x)}" cy="{n(y)}" r="{dot + 0.6}" fill="none" '
            f'stroke="{t["red"]}" stroke-width="1.5"'
            f"{at(scan_time + 1 + rng.uniform(0, 8), rng.uniform(7, 12))}/>"
        )
    cells.append(
        f'<g class="sweep"{at(scan_start, scan_time, dx=f"{W + 40}px")}>'
        f'<rect x="-40" y="0" width="40" height="{H}" fill="url(#beam)"/>'
        f'<rect x="-1.5" y="0" width="1.5" height="{H}" fill="{t["red"]}" fill-opacity=".6"/></g>'
    )
    body = [f'<g clip-path="url(#panel)"><g mask="url(#quiet)">{"".join(cells)}</g></g>']

    # The wordmark, its dots landing as the scan passes them
    width = 600
    scale = width / mark["width"]
    x0, y0 = cx - width / 2, 30
    ox, oy = mark["offset"]
    letters = "".join(
        f'<path class="rise" d="{d}"{at(0.25 + 0.07 * i)}/>' for i, d in enumerate(mark["letters"])
    )
    shadows, dots = [], []
    for i, (dx, dy, r, sr) in enumerate(mark["dots"]):
        land = scan_at(x0 + dx * scale)
        shadows.append(
            f'<g class="fade"{at(land + 0.2)}><circle class="pulse" cx="{dx}" cy="{dy}" r="{sr}" '
            f'fill="{t["red"]}" fill-opacity=".15"{at(land + 0.4, 3.2 + 0.35 * (i % 4))}/></g>'
        )
        dots.append(
            f'<g class="pop"{at(land)}><circle class="blink" cx="{dx}" cy="{dy}" r="{r}" '
            f'fill="{t["red"]}"{at(4 + 2 * i)}/></g>'
        )
    body.append(
        f'<g transform="translate({n(x0)} {n(y0)}) scale({scale:.5f})">'
        + "".join(shadows)
        + f'<g transform="translate({ox} {oy})" fill="{t["wordmark"]}">{letters}</g>'
        + "".join(dots)
        + "</g>"
    )

    body.append(
        text(
            cx,
            184,
            "Data validation for Python, with reports everyone can read",
            size=19,
            weight=500,
            fill=t["muted"],
            anchor="middle",
            cls="rise",
            style=at(1.6),
        )
    )
    for i, (label, value) in enumerate(counts().items()):
        x = cx + (i - 1.5) * 190
        body.append(
            f'<g class="rise"{at(1.85 + 0.09 * i)}>'
            + text(x, 234, str(value), size=26, weight=700, fill=t["red"], anchor="middle")
            + text(x, 256, label, size=13, fill=t["muted"], anchor="middle")
            + "</g>"
        )
    body.append(
        f'<g class="rise"{at(2.3)}>'
        + rect(cx - 116, 280, 232, 34, rx=8, fill=t["surface"], stroke=t["border"])
        + f'<text class="mono" x="{cx}" y="302" font-size="14" text-anchor="middle" '
        f'fill="{t["ink"]}"><tspan fill="{t["faint"]}">$</tspan> pip install pointblank</text></g>'
    )
    title = (
        "The Pointblank wordmark over a grid of test units, checked column by column as a scan "
        "goes by, with a few failing in red. Below it: 'Data validation for Python, with "
        "reports everyone can read', then "
        + ", ".join(f"{v} {k}" for k, v in counts().items())
        + ", then pip install pointblank."
    )
    return svg(t, W, H, title, defs, body)


# ── A plan, the data, and the report ───────────────────────────────────────────────────────


def interrogate(t: dict[str, str]) -> str:
    W, H = 960, 400
    qs = quick_start()
    steps, cols, n_rows = qs["steps"], qs["cols"], qs["rows"]
    start, step_time = 1.25, 1.05
    body = []

    body.append(f'<g class="rise"{at(0.05)}>{caps(24, 36, "The plan", t)}</g>')
    body.append(
        f'<g class="rise"{at(0.1)}>{caps(380, 36, "The data", t)}'
        + text(452, 36, f"small_table, {n_rows} rows", size=11.5, fill=t["faint"])
        + "</g>"
    )
    body.append(f'<g class="rise"{at(0.15)}>{caps(640, 36, "The report", t)}</g>')

    # The plan, each step lit up while it runs
    line_y = lambda k: 76 + 22 * k  # noqa: E731
    body.append(rect(20, 52, 340, 264, rx=10, fill=t["surface"], stroke=t["border"]))
    for k, line in enumerate(PLAN):
        body.append(
            f'<g class="rise"{at(0.15 + 0.04 * k)}>{code(32, line_y(k), line, t, 10.5)}</g>'
        )

    def light(k: int, s: float, d: float) -> str:
        y = line_y(k) - 15
        return (
            f'<g class="flash"{at(s, d)}>'
            + rect(21, y, 338, 21, fill=t["red"], extra=' fill-opacity=".08"')
            + rect(21, y, 3, 21, fill=t["red"])
            + "</g>"
        )

    body.append(light(PLAN.index("    .interrogate()"), start - 0.55, 0.5))

    # The table
    columns = {  # name: (left x, width, align)
        "a": (380, 18, "end"),
        "b": (412, 72, "start"),
        "c": (492, 26, "end"),
        "d": (526, 58, "end"),
        "f": (592, 32, "start"),
    }
    row_y = lambda r: 102 + 16.6 * r  # noqa: E731
    table_top, table_bottom = 64, row_y(n_rows - 1) + 6

    def cell_x(name: str) -> float:
        left, width, align = columns[name]
        return left + width if align == "end" else left

    header = "".join(
        text(cell_x(name), 76, name, size=11, weight=700, fill=t["muted"], anchor=align, cls="mono")
        for name, (_, _, align) in columns.items()
    )
    under = len(body)  # where the failing marks go, behind the values
    body.append(
        f'<g class="fade"{at(0.25)}>{header}'
        f'<line x1="380" y1="84" x2="622" y2="84" stroke="{t["border"]}"/></g>'
    )

    def fmt(name: str, value: Any) -> str:
        if value is None:
            return "null"
        return f"{value:.2f}" if name == "d" else str(value)

    for r in range(n_rows):
        cells = "".join(
            text(
                cell_x(name),
                row_y(r),
                fmt(name, cols[name][r]),
                size=11,
                fill=t["faint"] if cols[name][r] is None else t["ink"],
                anchor=align,
                cls="mono",
                extra=' font-style="italic"' if cols[name][r] is None else "",
            )
            for name, (_, _, align) in columns.items()
        )
        body.append(f'<g class="rise"{at(0.3 + 0.03 * r)}>{cells}</g>')

    # The steps, running one after another over their column (or the whole row)
    marks, scans = [], []
    for i, step in enumerate(steps):
        s = start + step_time * i
        body.append(
            light(PLAN.index(next(p for p in PLAN if f".{step['method']}(" in p)), s, step_time)
        )
        if step["column"]:
            left, width, _ = columns[step["column"]]
            left, width = left - 4, width + 8
        else:
            left, width = 376, 250
        scans.append(
            f'<g class="flash"{at(s, step_time)}>'
            + rect(
                left,
                table_top,
                width,
                table_bottom - table_top,
                rx=4,
                fill=t["red"],
                extra=' fill-opacity=".05"',
            )
            + "</g>"
        )
        scans.append(
            f'<g class="sweep"{at(s, 0.06 * n_rows, dy=f"{n(row_y(n_rows - 1) - row_y(0))}px")}>'
            + rect(left, row_y(0) + 3.5, width, 1.5, fill=t["red"], extra=' fill-opacity=".7"')
            + "</g>"
        )
        for r in range(n_rows):
            y = row_y(r) - 12
            when = s + 0.06 * r
            if r not in step["failing"]:
                scans.append(
                    rect(
                        left + 1,
                        y,
                        width - 2,
                        16,
                        rx=3,
                        fill=GREEN,
                        cls="blip",
                        style=at(when, 0.5),
                        extra=' fill-opacity=".22"',
                    )
                )
            elif step["column"]:
                marks.append(
                    rect(
                        left + 1,
                        y,
                        width - 2,
                        16,
                        rx=3,
                        fill=t["red"],
                        cls="fade",
                        style=at(when),
                        extra=f' fill-opacity="{t["tint"]}"',
                    )
                )
        if not step["column"]:
            failing = sorted(step["failing"])
            # Rows with the same values: one outline around each run of them
            runs: list[list[int]] = []
            for r in failing:
                if runs and r == runs[-1][-1] + 1:
                    runs[-1].append(r)
                else:
                    runs.append([r])
            for run in runs:
                y = row_y(run[0]) - 12.5
                marks.append(
                    rect(
                        left + 1,
                        y,
                        width - 2,
                        16.6 * len(run) + 0.4,
                        rx=4,
                        fill="none",
                        stroke=t["red"],
                        cls="fade",
                        style=at(s + 0.06 * run[-1]),
                        extra=' stroke-width="1.5" stroke-dasharray="4 3"',
                    )
                )
    body[under:under] = marks
    body.extend(scans)

    # The report
    rx0, report_w = 640, 300
    head = [
        ("#", 655, "middle"),
        ("STEP", 668, "start"),
        ("PASS", 842, "end"),
        ("FAIL", 876, "end"),
        ("W", 896, "middle"),
        ("E", 913, "middle"),
        ("C", 930, "middle"),
    ]
    body.append(
        f'<g class="fade"{at(0.5)}>'
        + "".join(
            text(x, 76, label, size=10.5, weight=700, fill=t["muted"], anchor=a)
            for label, x, a in head
        )
        + f'<line x1="{rx0}" y1="84" x2="{rx0 + report_w}" y2="84" stroke="{t["border"]}"/></g>'
    )
    for i, step in enumerate(steps):
        s = start + step_time * i + 0.75
        y = 106 + 29 * i
        color = SEVERITY[step["level"]] if step["level"] else GREEN
        label = step["method"]
        parts = [
            rect(rx0, y - 17, report_w, 25, rx=4, fill=t["surface"]),
            rect(rx0, y - 17, 4, 25, fill=color),
            text(655, y, str(i + 1), size=11, fill=t["muted"], anchor="middle"),
            text(668, y, label, size=11, fill=t["ink"], cls="mono"),
        ]
        if step["column"]:
            parts.append(
                text(
                    668 + 6.7 * len(label) + 6,
                    y,
                    step["column"],
                    size=11,
                    fill=t["faint"],
                    cls="mono",
                )
            )
        parts += [
            text(842, y, str(step["passed"]), size=11.5, fill=t["ink"], anchor="end"),
            text(
                876,
                y,
                str(step["failed"]),
                size=11.5,
                weight=700 if step["failed"] else 400,
                fill=t["ink"] if step["failed"] else t["faint"],
                anchor="end",
            ),
        ]
        rings = ""
        for (level, hue), x in zip(SEVERITY.items(), (896, 913, 930), strict=True):
            rings += (
                f'<circle cx="{x}" cy="{y - 4}" r="4.5" fill="none" stroke="{hue}" '
                'stroke-width="1.5"/>'
            )
            if step["exceeded"][level]:
                rings += (
                    f'<circle class="pop" cx="{x}" cy="{y - 4}" r="4.5" fill="{hue}"'
                    f"{at(s + 0.2 + 0.1 * list(SEVERITY).index(level))}/>"
                )
        body.append(f'<g class="rise"{at(s)}>{"".join(parts)}{rings}</g>')

    # The tally
    tally = {
        "passed": sum(1 for s in steps if s["failed"] == 0),
        "warning": sum(1 for s in steps if s["level"] == "warning"),
        "error": sum(1 for s in steps if s["level"] == "error"),
        "critical": sum(1 for s in steps if s["level"] == "critical"),
    }
    plural = {"passed": "passed", "warning": "warnings", "error": "errors", "critical": "critical"}
    done = start + step_time * len(steps) + 0.2
    for j, (kind, count) in enumerate(tally.items()):
        x, y = rx0 + 4 + 128 * (j % 2), 333 + 21 * (j // 2)
        word = f"{count} {kind if count == 1 else plural[kind]}"
        hue = GREEN if kind == "passed" else SEVERITY[kind]
        body.append(
            f'<g class="rise"{at(done + 0.08 * j)}>'
            f'<circle cx="{n(x + 5)}" cy="{y - 4.5}" r="5" fill="{hue}"/>'
            + text(x + 15, y, word, size=12.5, fill=t["ink"])
            + "</g>"
        )
    body.append(
        f'<g class="rise"{at(done + 0.4)}>'
        + code(rx0 + 4, 380, "get_step_report(i=2)", t, 11)
        + text(rx0 + 148, 380, "shows a step's failing rows", size=11.5, fill=t["muted"])
        + "</g>"
    )
    # The legend
    body.append(
        f'<g class="rise"{at(done)}>'
        + rect(380, 322, 18, 13, rx=3, fill=t["red"], extra=f' fill-opacity="{t["tint"]}"')
        + text(404, 333, "a failing test unit", size=11.5, fill=t["muted"])
        + rect(
            380,
            343,
            18,
            13,
            rx=3,
            fill="none",
            stroke=t["red"],
            extra=' stroke-width="1.5" stroke-dasharray="4 3"',
        )
        + text(404, 354, "rows that aren't distinct", size=11.5, fill=t["muted"])
        + "</g>"
    )
    body.append(
        f'<g class="rise"{at(done)}>'
        + text(
            24,
            337,
            "Every value checked is a test unit. Here, 1, 3 and 5",
            size=11.5,
            fill=t["muted"],
        )
        + text(
            24,
            355,
            "failing units set off a warning, an error and a critical.",
            size=11.5,
            fill=t["muted"],
        )
        + "</g>"
    )

    described = "; ".join(
        f"{s['method']}{' on ' + s['column'] if s['column'] else ''}: "
        f"{s['passed']} passing, {s['failed']} failing" + (f" ({s['level']})" if s["level"] else "")
        for s in steps
    )
    title = (
        f"A validation plan of {len(steps)} steps running over small_table's {n_rows} rows, "
        "one step at a time: the step's line in the code lights up, a scan runs down its column, "
        "and failing values turn red. The report fills in beside it. " + described + "."
    )
    return svg(t, W, H, title, "", body)


# ── Every validation method ────────────────────────────────────────────────────────────────


def catalog(t: dict[str, str]) -> str:
    W = 960
    columns = [
        ["Comparisons", "Sets and patterns"],
        ["Missing values", "Trends and outliers"],
        ["Rows and tables", "Custom and AI"],
        ["Aggregates"],
        ["Text and ML", "Geospatial"],
    ]
    assert sorted(k for c in columns for k in c) == sorted(CATALOG)
    tile_w, gap, pitch, head = 174, 10, 23, 30
    top = 66
    dark = t["name"] == "dark"
    body = [
        f'<g class="rise"{at(0.05)}>'
        + text(24, 40, str(len(validation_methods())), size=26, weight=700, fill=t["red"])
        + text(
            66,
            40,
            "validation methods, for every kind of check",
            size=15,
            weight=500,
            fill=t["muted"],
        )
        + "</g>"
    ]
    rng = np.random.default_rng(68)
    bottom, order, tiles = 0.0, 0, []
    for c, kinds in enumerate(columns):
        x = 24 + c * (tile_w + gap)
        y = top
        for kind in kinds:
            hue = KIND_COLORS[kind][dark]
            s = 0.2 + 0.32 * order
            order += 1
            methods = CATALOG[kind]
            body.append(
                f'<g class="rise"{at(s)}><circle cx="{x + 5}" cy="{y + 12}" r="4.5" fill="{hue}"/>'
                + text(x + 16, y + 16.5, kind, size=12.5, weight=700, fill=t["ink"])
                + text(
                    x + tile_w, y + 16.5, str(len(methods)), size=12, fill=t["faint"], anchor="end"
                )
                + "</g>"
            )
            y += head
            for j, method in enumerate(methods):
                tiles.append((x, y, hue))
                body.append(
                    f'<g class="pop"{at(s + 0.1 + 0.035 * j)}>'
                    + rect(
                        x,
                        y,
                        tile_w,
                        pitch - 4,
                        rx=4,
                        fill=hue,
                        stroke=hue,
                        extra=f' fill-opacity="{t["tint"]}" stroke-opacity=".45"',
                    )
                    # (a name longer than 24 characters is set smaller, to fit in its tile)
                    + text(
                        x + 8,
                        y + 13.5,
                        method,
                        size=min(11, round(11 * 24 / len(method), 1)),
                        fill=t["ink"],
                        cls="mono",
                    )
                    + "</g>"
                )
                y += pitch
            y += 12
        bottom = max(bottom, y)
    # Now and then a check lights up
    for k in rng.choice(len(tiles), size=14, replace=False):
        x, y, hue = tiles[k]
        body.append(
            rect(
                x - 1,
                y - 1,
                tile_w + 2,
                pitch - 2,
                rx=5,
                fill="none",
                stroke=hue,
                cls="glow",
                style=at(3.5 + rng.uniform(0, 9), rng.uniform(8, 13)),
                extra=' stroke-width="2"',
            )
        )
    H = int(bottom) + 10
    title = (
        f"All {len(validation_methods())} validation methods, by kind: "
        + "; ".join(f"{kind} ({len(m)}): {', '.join(m)}" for kind, m in CATALOG.items())
        + "."
    )
    return svg(t, W, H, title, "", body)


# ── One plan, everywhere ───────────────────────────────────────────────────────────────────

OUTPUTS = [
    ("Validation report", "get_tabular_report()"),
    ("A report for each step", "get_step_report()"),
    ("The failing rows", "get_data_extracts()"),
    ("Passing and failing data", "get_sundered_data()"),
    ("Scores by quality dimension", "get_scorecard()"),
    ("Results as JSON", "get_json_report()"),
    ("A data card", "to_data_card()"),
    ("Alerts on Slack or OTel", "Actions(), FinalActions()"),
    ("A pass or fail for CI", "assert_passing()"),
]


def hub(t: dict[str, str]) -> str:
    W, H = 960, 404
    dark = t["name"] == "dark"
    inputs = [(name, kind) for name, kind in backends().values()]
    inputs[3:3] = [("CSV files", "File"), ("Parquet files", "File")]
    kind_hue = {
        "DataFrame": KIND_COLORS["Comparisons"][dark],
        "File": KIND_COLORS["Aggregates"][dark],
        "Database": KIND_COLORS["Rows and tables"][dark],
    }
    body = []

    body.append(f'<g class="rise"{at(0.05)}>{caps(24, 34, "Your data", t)}</g>')
    body.append(f'<g class="rise"{at(0.05)}>{caps(390, 34, "One plan", t)}</g>')
    body.append(f'<g class="rise"{at(0.05)}>{caps(700, 34, "What you get", t)}</g>')
    legend_x = 120
    for kind, hue in kind_hue.items():
        body.append(
            f'<g class="fade"{at(0.2)}><circle cx="{legend_x}" cy="30" r="3.5" fill="{hue}"/>'
            + text(legend_x + 7, 34, kind.lower() + "s", size=11, fill=t["faint"])
            + "</g>"
        )
        legend_x += 14 + 6.2 * len(kind) + 14

    # The plan
    card_x, card_y, card_w, card_h = 392, 112, 180, 192
    steps = quick_start()["steps"]
    card = [
        rect(card_x, card_y, card_w, card_h, rx=10, fill=t["surface"], stroke=t["border"]),
        code(card_x + 14, card_y + 26, "pb.Validate(data)", t, 12),
    ]
    for i, step in enumerate(steps):
        y = card_y + 50 + 19 * i
        hue = SEVERITY[step["level"]] if step["level"] else GREEN
        card.append(code(card_x + 22, y, f".{step['method']}()", t, 10.5))
        card.append(f'<circle cx="{card_x + card_w - 16}" cy="{y - 3.5}" r="4" fill="{hue}"/>')
    body.append(f'<g class="rise"{at(0.2)}>{"".join(card)}</g>')
    body.append(
        text(
            card_x + card_w / 2,
            card_y + card_h + 24,
            "checks run where the data lives",
            size=11.5,
            fill=t["muted"],
            anchor="middle",
            cls="rise",
            style=at(0.3),
        )
    )
    body.append(
        text(
            card_x + card_w / 2,
            card_y + card_h + 41,
            "through Narwhals and Ibis",
            size=11.5,
            fill=t["faint"],
            anchor="middle",
            cls="rise",
            style=at(0.3),
        )
    )

    # Your data, going in
    chip_w, chip_h, pitch = 132, 22, 26.5
    first = (H - pitch * (len(inputs) - 1)) / 2 + 8
    for i, (name, kind) in enumerate(inputs):
        y = first + pitch * i
        s = 0.3 + 0.06 * i
        body.append(
            f'<g class="rise"{at(s)}>'
            + rect(24, y - chip_h / 2, chip_w, chip_h, rx=6, fill=t["surface"], stroke=t["border"])
            + f'<circle cx="37" cy="{n(y)}" r="3.5" fill="{kind_hue[kind]}"/>'
            + text(47, y + 4.3, name, size=12.5, fill=t["ink"])
            + "</g>"
        )
        entry = card_y + 24 + (card_h - 48) * i / (len(inputs) - 1)
        path = curve(24 + chip_w, y, card_x, entry)
        body.append(
            f'<path class="draw" pathLength="1" d="{path}" fill="none" stroke="{t["border"]}" '
            f'stroke-width="1.3"{at(s + 0.2, 0.7)}/>'
        )
        body.append(
            f'<path class="flow" pathLength="1" d="{path}" fill="none" stroke="{kind_hue[kind]}" '
            f'stroke-width="2.4" stroke-linecap="round"{at(1.5 + 0.37 * i, 4.8)}/>'
        )

    # What comes out
    out_x, out_w, out_h, out_pitch = 700, 236, 31, 37
    out_first = (H - out_pitch * (len(OUTPUTS) - 1)) / 2 + 8
    for j, (label, call) in enumerate(OUTPUTS):
        y = out_first + out_pitch * j
        s = 1.2 + 0.08 * j
        exit_y = card_y + 24 + (card_h - 48) * j / (len(OUTPUTS) - 1)
        path = curve(card_x + card_w, exit_y, out_x, y)
        body.append(
            f'<path class="draw" pathLength="1" d="{path}" fill="none" stroke="{t["border"]}" '
            f'stroke-width="1.3"{at(s - 0.3, 0.6)}/>'
        )
        body.append(
            f'<path class="flow" pathLength="1" d="{path}" fill="none" stroke="{t["red"]}" '
            f'stroke-width="2.4" stroke-linecap="round"{at(2.4 + 0.53 * j, 4.8)}/>'
        )
        body.append(
            f'<g class="rise"{at(s)}>'
            + rect(out_x, y - out_h / 2, out_w, out_h, rx=7, fill=t["surface"], stroke=t["border"])
            + text(out_x + 12, y - 2, label, size=12, weight=600, fill=t["ink"])
            + text(out_x + 12, y + 11.5, escape(call), size=10.5, fill=t["muted"], cls="mono")
            + "</g>"
        )

    title = (
        "One validation plan, pb.Validate(data), with data going into it from "
        + ", ".join(name for name, _ in inputs)
        + ". The checks run where the data lives, through Narwhals and Ibis. Coming out of it: "
        + "; ".join(f"{label} ({call})" for label, call in OUTPUTS)
        + "."
    )
    return svg(t, W, H, title, "", body)


# ── Comparing tables ───────────────────────────────────────────────────────────────────────


def compare(t: dict[str, str]) -> str:
    W, H = 960, 312
    d = orders()
    keys, status, changed, comparison = d["keys"], d["status"], d["changed"], d["comparison"]
    tables = {"source": d["source"], "target": d["target"]}
    names = ("order_id", "customer", "amount", "status")
    widths = {"order_id": 64, "customer": 70, "amount": 56, "status": 74}
    lefts = {"source": 24, "target": 424}
    row_y = lambda k: 112 + 27 * k  # noqa: E731
    label = {"match": "match", "changed": "changed", "missing": "missing", "extra": "extra"}
    body = [
        f'<g class="rise"{at(0.05)}>'
        + code(24, 36, 'pb.compare(source, target, keys="order_id")', t, 13)
        + "</g>",
        text(
            936,
            36,
            "or Validate.tbl_match(), or pb compare in a shell",
            size=12,
            fill=t["faint"],
            anchor="end",
            cls="rise",
            style=at(0.1),
        ),
    ]

    def x_of(side: str, name: str) -> tuple[float, str]:
        x = lefts[side]
        for col in names:
            if col == name:
                return (x + widths[col], "end") if col == "amount" else (x, "start")
            x += widths[col] + 10
        raise KeyError(name)

    for side, table in tables.items():
        left = lefts[side]
        width = sum(widths.values()) + 30
        rows = {row["order_id"]: row for row in table.iter_rows(named=True)}
        head = caps(left, 66, side, t)
        for col in names:
            x, anchor = x_of(side, col)
            head += text(
                x, 88, col, size=11, weight=700, fill=t["muted"], anchor=anchor, cls="mono"
            )
        body.append(
            f'<g class="fade"{at(0.2)}>{head}'
            f'<line x1="{left}" y1="96" x2="{left + width}" y2="96" stroke="{t["border"]}"/></g>'
        )
        for k, key in enumerate(keys):
            y = row_y(k)
            s = 0.35 + 0.05 * k + (0.15 if side == "target" else 0)
            if key not in rows:
                body.append(
                    rect(
                        left - 4,
                        y - 14,
                        width + 8,
                        20,
                        rx=4,
                        fill="none",
                        stroke=t["faint"],
                        cls="fade",
                        style=at(1.0 + 0.32 * k),
                        extra=' stroke-dasharray="3 3"',
                    )
                )
                continue
            cells = []
            for col in names:
                value = rows[key][col]
                x, anchor = x_of(side, col)
                shown = f"{value:.2f}" if col == "amount" else str(value)
                if (key, col) in changed:
                    tint_x = x - widths[col] - 4 if anchor == "end" else x - 4
                    cells.append(
                        rect(
                            tint_x,
                            y - 14,
                            widths[col] + 8,
                            20,
                            rx=4,
                            fill=STATUS_COLORS["changed"],
                            cls="fade",
                            style=at(1.0 + 0.32 * k + 0.15),
                            extra=f' fill-opacity="{float(t["tint"]) + 0.12:.2f}"',
                        )
                    )
                cells.append(
                    text(
                        x,
                        y,
                        escape(shown),
                        size=11.5,
                        fill=t["ink"],
                        anchor=anchor,
                        cls="mono",
                        weight=700 if (key, col) in changed else 400,
                    )
                )
            body.append(f'<g class="rise"{at(s)}>{"".join(cells)}</g>')

    # The alignment
    gutter_left = lefts["source"] + sum(widths.values()) + 34
    gutter_right = lefts["target"] - 4
    mid = (gutter_left + gutter_right) / 2
    for k, key in enumerate(keys):
        y = row_y(k) - 4
        kind = status[key]
        hue = STATUS_COLORS[kind]
        s = 1.0 + 0.32 * k
        x1 = gutter_left if kind != "extra" else mid + 30
        x2 = gutter_right if kind != "missing" else mid - 30
        body.append(
            f'<line class="draw" pathLength="1" x1="{n(x1)}" y1="{y}" x2="{n(x2)}" y2="{y}" '
            f'stroke="{hue}" stroke-width="1.5"{at(s, 0.3)}/>'
        )
        w = 6.6 * len(label[kind]) + 14
        body.append(
            f'<g class="pop"{at(s + 0.15)}>'
            + rect(mid - w / 2, y - 9, w, 18, rx=9, fill=hue)
            + text(mid, y + 4, label[kind], size=11, weight=700, fill="#ffffff", anchor="middle")
            + "</g>"
        )

    # The verdict
    card_x, card_w = 780, 156
    counts = {k: v for k, v in comparison.status_counts.items() if v}
    total = sum(counts.values())
    done = 1.0 + 0.32 * len(keys) + 0.2
    card = [
        rect(card_x, 54, card_w, 240, rx=10, fill=t["surface"], stroke=t["border"]),
        text(
            card_x + 14,
            82,
            "DIFFERENT" if not comparison else "IDENTICAL",
            size=16,
            weight=800,
            fill=STATUS_COLORS["missing"] if not comparison else GREEN,
            extra=' letter-spacing=".06em"',
        ),
        text(
            card_x + 14,
            102,
            f"{comparison.n_failed} of {comparison.n} rows fail",
            size=12,
            fill=t["muted"],
        ),
    ]
    x = card_x + 14
    for kind, count in counts.items():
        w = (card_w - 28) * count / total
        card.append(rect(x, 116, w - 2, 10, rx=2, fill=STATUS_COLORS[kind]))
        x += w
    for j, (kind, count) in enumerate(counts.items()):
        y = 150 + 21 * j
        card.append(
            f'<circle cx="{card_x + 19}" cy="{y - 4}" r="4.5" fill="{STATUS_COLORS[kind]}"/>'
        )
        card.append(text(card_x + 30, y, kind, size=12.5, fill=t["ink"]))
        card.append(
            text(
                card_x + card_w - 14,
                y,
                str(count),
                size=12.5,
                weight=700,
                fill=t["ink"],
                anchor="end",
            )
        )
    n_diff = len(changed)
    card.append(
        text(
            card_x + 14,
            252,
            f"{n_diff} of the {d['n_values']} compared",
            size=11.5,
            fill=t["muted"],
        )
    )
    card.append(
        text(
            card_x + 14,
            268,
            f"values differ{'s' if n_diff == 1 else ''}",
            size=11.5,
            fill=t["muted"],
        )
    )
    body.append(f'<g class="rise"{at(done)}>{"".join(card)}</g>')
    [(old, new)] = changed.values()
    body.append(
        text(
            lefts["target"],
            284,
            f"amount for order 1002: {old:.2f} → {new:.2f} (+{new - old:g})",
            size=11.5,
            fill=t["muted"],
            cls="rise",
            style=at(done + 0.2),
        )
    )

    title = (
        'pb.compare(source, target, keys="order_id") lining up two tables of orders by key. '
        + "; ".join(f"order {key}: {status[key]}" for key in keys)
        + f". Order 1002's amount changed from {old:.2f} to {new:.2f}. The verdict: different, "
        f"{comparison.n_failed} of {comparison.n} rows fail, with "
        + ", ".join(f"{v} {k}" for k, v in counts.items())
        + "."
    )
    return svg(t, W, H, title, "", body)


FIGURES = {
    "hero": hero,
    "interrogate": interrogate,
    "catalog": catalog,
    "backends": hub,
    "compare": compare,
}


def figures() -> dict[str, str]:
    """Each file's name and contents."""
    return {
        f"{name}.{theme}.svg": draw(t)
        for name, draw in FIGURES.items()
        for theme, t in THEMES.items()
    }


def report() -> None:
    """Draws the Quick Start's validation reports with nokap (a headless browser)."""
    import nokap

    pb.config(report_incl_footer_timings=False)
    small_table = pb.load_dataset("small_table")
    for suffix, lang in {"": None, **{f".{s}": lang for s, lang in TRANSLATIONS.items()}}.items():
        validation = eval("\n".join(plan(lang)), {"pb": pb, "small_table": small_table})
        html = validation.get_tabular_report().as_raw_html()
        page = (
            '<!doctype html><html><body style="margin:0;background:#ffffff">'
            f'<div id="report" style="display:inline-block;padding:4px 24px 20px">{html}</div>'
            "</body></html>"
        )
        path = Path(nokap.from_html(page, OUT / f"report{suffix}.png", selector="#report", zoom=2))
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, content in figures().items():
        path = OUT / name
        path.write_text(content, encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.1f} KB)")
    if "--report" in sys.argv:
        report()


if __name__ == "__main__":
    main()
