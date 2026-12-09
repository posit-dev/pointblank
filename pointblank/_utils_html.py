from __future__ import annotations

import html as htmlmod
import re
from html.parser import HTMLParser
from typing import TYPE_CHECKING, Any

from great_tables import html

from pointblank._constants import RTL_LANGUAGES, TABLE_TYPE_STYLES
from pointblank._utils import _format_to_integer_value

if TYPE_CHECKING:
    from pointblank.steps import Steps


def _fmt_frac(vec) -> list[str | None]:
    res: list[str | None] = []
    for x in vec:
        if x is None:
            res.append(x)
            continue

        if x == 0:
            res.append("0")
            continue

        if x < 0.01:
            res.append("<.01")
            continue

        try:
            intx: int = int(x)
        except ValueError:  # generic object, ie. NaN
            res.append(str(x))
            continue

        if intx == x:  # can remove trailing 0s w/o loss
            res.append(str(intx))
            continue

        res.append(str(round(x, 2)))

    return res


def _fmt_raw_html(gt_tbl: Any, columns: Any = None) -> Any:
    """
    Render pre-built HTML in body cells without escaping.

    Great Tables v1.0.0 escapes the content of unformatted cells, so columns holding HTML that
    Pointblank generates must be marked for passthrough with `fmt_passthrough(escape=False)`.
    Earlier versions of Great Tables lack that method and never escaped cells, so there the table
    is returned unchanged. Because the last-applied formatter wins, call this before any other
    `fmt_*()` method that targets the same columns.
    """
    if hasattr(gt_tbl, "fmt_passthrough"):
        return gt_tbl.fmt_passthrough(columns=columns, escape=False)
    return gt_tbl


# The pages with a dark theme (those that Great Tables v1.3.0 knows of): their styles for inline
# code (a dark chip, with light text or none) reach into a table
_DARK_HOSTS = (
    'body[data-jp-theme-light="false"]',
    "body.vscode-dark",
    "body.vscode-high-contrast:not(.vscode-high-contrast-light)",
    "body.quarto-dark",
    '[data-bs-theme="dark"]',
    'body.dark-theme[data-theme="dark"]',
)


def _light_mode(gt_tbl: Any) -> Any:
    """
    Keep a table light when it's shown on a dark page.

    From Great Tables v1.3.0, a table turns dark on a dark page (a dark Quarto site, notebook or
    editor theme), but Pointblank's tables set colors for a light table: text, badges and cell
    fills that would be unreadable (or out of place) on a dark one. Earlier versions of Great
    Tables lack `opt_theme()` and their tables are always light. With any version, the inline code
    of a table with an ID (as in briefs and notes) is given the colors it has on a light page, as
    a dark page's would be dark text on a dark chip.
    """
    if hasattr(gt_tbl, "opt_theme"):
        gt_tbl = gt_tbl.opt_theme(mode="light")
    table_id = gt_tbl._options.table_id.value
    if table_id:
        selectors = ", ".join(f"{host} #{table_id} code" for host in _DARK_HOSTS)
        gt_tbl = gt_tbl.opt_css(f"{selectors} {{ color: inherit; background-color: #F0F0F0; }}")
    return gt_tbl


def _page_in_language(page: str, lang: str) -> str:
    """
    Give an HTML page made by Great Tables the language of the report on it.

    Great Tables marks a page as English (`<html lang="en">`), or (in later versions) gives it the
    language of the table's locale, but screen readers and translation tools go by that, so it's
    set to the report's language (with the direction, for a right-to-left language, which Great
    Tables doesn't set).
    """
    direction = ' dir="rtl"' if lang in RTL_LANGUAGES else ""
    return re.sub(r'<html lang="[^"]*"', f'<html lang="{lang}"{direction}', page, count=1)


# The tags and attributes that `_safe_html()` keeps: those of the formatting in briefs and notes,
# and of the tables in some notes (like that of `col_schema_match()`)
_SAFE_TAGS = frozenset(
    "a b blockquote br caption code col colgroup del details div em h1 h2 h3 h4 h5 h6 hr i li ol p "
    "pre s small span strong style sub summary sup table tbody td tfoot th thead tr u ul".split()
)
_SAFE_ATTRS = frozenset(
    "align class colspan headers href id rowspan scope style title "
    "data-quarto-bootstrap data-quarto-disable-processing".split()
)
_SAFE_HREF = re.compile(r"^(https?://|mailto:|#)", re.IGNORECASE)
# CSS that could load a URL (or run code, in old browsers); the only URLs allowed are those of the
# fonts that the tables of Great Tables import
_UNSAFE_CSS = re.compile(r"url|expression|import|\\|javascript|behavior|binding|<", re.IGNORECASE)
_FONT_IMPORT = re.compile(r"@import url\('https://fonts\.googleapis\.com/css2\?[\w=+&:;,@.-]*'\);")
# A start tag in a plain form (with quoted attribute values), that every HTML parser reads the same
_PLAIN_TAG = re.compile(
    r"""<[a-z0-9]+(\s+[a-z-]+=("[^"<>]*"|'[^'<>]*'))*\s*/?>""",
    re.IGNORECASE,
)


def _safe_css(css: str) -> bool:
    return _UNSAFE_CSS.search(_FONT_IMPORT.sub("", css)) is None


class _SafeHtmlParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.parts: list[str] = []
        self.in_style = False

    def _safe_attr(self, tag: str, name: str, value: str | None) -> bool:
        if name not in _SAFE_ATTRS or value is None:
            return False
        if name == "href":
            return tag == "a" and _SAFE_HREF.match(value.strip()) is not None
        if name == "style":
            return _safe_css(value)
        return True

    def _start(self, tag: str, attrs: list[tuple[str, str | None]], end: str) -> None:
        raw = self.get_starttag_text() or ""
        if tag not in _SAFE_TAGS:
            self.parts.append(htmlmod.escape(raw, quote=False))
            return
        self.in_style = tag == "style" and not end
        safe = [(name, value) for name, value in attrs if self._safe_attr(tag, name, value)]
        if len(safe) == len(attrs) and _PLAIN_TAG.fullmatch(raw):
            # Keep the tag as it was written, so that the HTML of Pointblank's own text is unchanged
            self.parts.append(raw)
        else:
            attr_text = "".join(f' {name}="{htmlmod.escape(value or "")}"' for name, value in safe)
            self.parts.append(f"<{tag}{attr_text}{end}>")

    def handle_starttag(self, tag, attrs):
        self._start(tag, attrs, "")

    def handle_startendtag(self, tag, attrs):
        self._start(tag, attrs, " /")

    def handle_endtag(self, tag):
        if tag in _SAFE_TAGS:
            self.in_style = self.in_style and tag != "style"
            self.parts.append(f"</{tag}>")
        else:
            self.parts.append(htmlmod.escape(f"</{tag}>", quote=False))

    def handle_data(self, data):
        if self.in_style:
            # The CSS of a `<style>` element is kept only if it can't load a URL (and has no `<`,
            # so that it can't end the element where a browser would and this parser wouldn't)
            if _safe_css(data):
                self.parts.append(data)
            return
        # A `<` that isn't a tag is escaped, and so is the Markdown of a link (a note is read as
        # Markdown after this), since its URL isn't checked
        data = data.replace("<", "&lt;").replace("](", "]&#40;").replace("]:", "]&#58;")
        self.parts.append(data)

    def handle_entityref(self, name):
        self.parts.append(f"&{name};")

    def handle_charref(self, name):
        self.parts.append(f"&#{name};")

    # Comments, declarations and processing instructions are left out
    def handle_comment(self, data):
        pass

    def handle_decl(self, decl):
        pass

    def unknown_decl(self, data):
        pass

    def handle_pi(self, data):
        pass


def _safe_html(text: str) -> str:
    """
    HTML (or Markdown with HTML in it) with only the tags and attributes of text formatting kept.

    The text of a run that's read from a results file may come from any source, so the HTML in its
    briefs and notes can't be put in a report as it is: a script, an event handler or a link to a
    `javascript:` URL would run when the report is opened. Every other tag (and attribute) is
    escaped (or left out), so that it's shown as text, while the HTML that formats text (as in the
    notes that Pointblank writes) is kept as it was written.
    """
    parser = _SafeHtmlParser()
    parser.feed(text)
    parser.close()
    # A `<style>` element that isn't closed would take in the rest of the report
    return "".join(parser.parts) + ("</style>" if parser.in_style else "")


def _make_sublabel(major: str, minor: str) -> Any:
    return html(
        f'{major!s}<span style="font-size: 0.75em; vertical-align: sub; position: relative; line-height: 0.5em;">{minor!s}</span>'
    )


def _create_table_type_html(
    tbl_type: str | None, tbl_name: str | None, font_size: str = "10px"
) -> str:
    if tbl_type is None:
        return ""

    style = TABLE_TYPE_STYLES.get(tbl_type)

    if style is None:
        return ""

    if tbl_name is None:
        return (
            f"<span style='background-color: {style['background']}; color: {style['text']}; padding: 0.5em 0.5em; "
            f"position: inherit; text-transform: uppercase; margin: 5px 10px 5px 0px; border: solid 1px {style['background']}; "
            f"font-weight: bold; padding: 2px 10px 2px 10px; font-size: {font_size};'>{style['label']}</span>"
        )

    return (
        f"<span style='background-color: {style['background']}; color: {style['text']}; padding: 0.5em 0.5em; "
        f"position: inherit; text-transform: uppercase; margin: 5px 0px 5px 0px; border: solid 1px {style['background']}; "
        f"font-weight: bold; padding: 2px 15px 2px 15px; font-size: {font_size};'>{style['label']}</span>"
        f"<span style='background-color: none; color: #222222; padding: 0.5em 0.5em; "
        f"position: inherit; margin: 5px 10px 5px -4px; border: solid 1px {style['background']}; "
        f"font-weight: bold; padding: 2px 15px 2px 15px; font-size: {font_size};'>{tbl_name}</span>"
    )


def _create_table_dims_html(columns: int, rows: int, font_size: str = "10px") -> str:
    rows_fmt = _format_to_integer_value(int(rows))
    columns_fmt = _format_to_integer_value(int(columns))

    return (
        f"<span style='background-color: #eecbff; color: #333333; padding: 0.5em 0.5em; "
        f"position: inherit; text-transform: uppercase; margin: 5px 0px 5px 5px; "
        f"font-weight: bold; border: solid 1px #eecbff; padding: 2px 15px 2px 15px; "
        f"font-size: {font_size};'>Rows</span>"
        f"<span style='background-color: none; color: #333333; padding: 0.5em 0.5em; "
        f"position: inherit; margin: 5px 0px 5px -4px; font-weight: bold; "
        f"border: solid 1px #eecbff; padding: 2px 15px 2px 15px; font-size: {font_size};'>"
        f"{rows_fmt}</span>"
        f"<span style='background-color: #BDE7B4; color: #333333; padding: 0.5em 0.5em; "
        f"position: inherit; text-transform: uppercase; margin: 5px 0px 5px 3px; "
        f"font-weight: bold; border: solid 1px #BDE7B4; padding: 2px 15px 2px 15px; "
        f"font-size: {font_size};'>Columns</span>"
        f"<span style='background-color: none; color: #333333; padding: 0.5em 0.5em; "
        f"position: inherit; margin: 5px 0px 5px -4px; font-weight: bold; "
        f"border: solid 1px #BDE7B4; padding: 2px 15px 2px 15px; font-size: {font_size};'>"
        f"{columns_fmt}</span>"
    )


def _create_steps_html(steps_obj: Steps) -> str:
    import html as html_module

    n = len(steps_obj)
    header = (
        f"<div style='font-family: system-ui, -apple-system, sans-serif; max-width: 600px; "
        f"color: #333; background-color: #ffffff; color-scheme: light;'>"
        f"<div style='padding: 8px 12px; background-color: #f8f8f8; border: 1px solid #e0e0e0; "
        f"border-radius: 4px 4px 0 0; font-weight: 600; font-size: 13px; color: #333;'>"
        f"Steps &mdash; {n} step{'s' if n != 1 else ''}"
        f"</div>"
    )

    if n == 0:
        body = (
            "<div style='padding: 16px 12px; border: 1px solid #e0e0e0; border-top: none; "
            "border-radius: 0 0 4px 4px; color: #888; font-size: 12px; font-style: italic;'>"
            "No steps defined."
            "</div>"
        )
        return header + body + "</div>"

    rows = []
    for i, step in enumerate(steps_obj._steps, start=1):
        kwargs_parts = []
        for k, v in step.kwargs.items():
            if steps_obj._is_default(k, v, step.method):
                continue
            v_repr = html_module.escape(repr(v))
            kwargs_parts.append(
                f"<span style='color: #666;'>{html_module.escape(k)}</span>="
                f"<span style='color: #0550ae;'>{v_repr}</span>"
            )
        kwargs_str = ", ".join(kwargs_parts)

        bg = "#ffffff" if i % 2 == 1 else "#fafafa"
        radius = "0 0 4px 4px" if i == n else "0"
        rows.append(
            f"<div style='padding: 6px 12px; border: 1px solid #e0e0e0; border-top: none; "
            f"background-color: {bg}; font-size: 12px; border-radius: {radius};'>"
            f"<span style='color: #888; margin-right: 8px;'>{i}.</span>"
            f"<span style='font-weight: 600; color: #1a7f37;'>"
            f"{html_module.escape(step.method)}</span>"
            f"(<span style='font-size: 11px;'>{kwargs_str}</span>)"
            f"</div>"
        )

    return header + "".join(rows) + "</div>"
