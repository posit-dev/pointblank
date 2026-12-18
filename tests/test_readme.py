"""The README's examples run, give the outputs it shows, and agree with its figures.

The figures come from `scripts/readme_graphics.py`, which redraws them (and, with `--report`, the
Quick Start's report).
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import re
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
GRAPHICS = ROOT / "assets" / "readme"
# Absolute URLs, since PyPI shows the README without the repository's files
RAW = "https://raw.githubusercontent.com/posit-dev/pointblank/main/"
DOCS = "https://posit-dev.github.io/pointblank/"

# Blocks that need what a test doesn't have: files, a Spark session, or an LLM
NOT_RUN = ("spark.table(", "DraftValidation(", "web_corpus.parquet")


def _graphics() -> Any:
    spec = importlib.util.spec_from_file_location(
        "readme_graphics", ROOT / "scripts" / "readme_graphics.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _blocks() -> list[tuple[str, str | None]]:
    """The README's Python blocks, each with the `text` block that shows its output, if any."""
    blocks = re.findall(
        r"^```python\n(.*?)^```\n(?:\n```text\n(.*?)^```$)?",
        README.read_text(encoding="utf-8"),
        re.DOTALL | re.MULTILINE,
    )
    return [(code, output or None) for code, output in blocks]


def _run(code: str, namespace: dict[str, Any]) -> str:
    """Runs a block, and returns what it prints and the value of its last line, if any."""
    tree = ast.parse(code)
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(tree, str(README), "exec"), namespace)
        value = (
            None
            if last is None
            else eval(compile(ast.Expression(last.value), str(README), "eval"), namespace)
        )
    return out.getvalue() + ("" if value is None else str(value))


@pytest.fixture(scope="module")
def outputs() -> list[tuple[str, str, str | None]]:
    """Runs the README's Python blocks in order, and returns what each one shows."""
    pytest.importorskip("polars")
    namespace: dict[str, Any] = {}
    return [
        (code, _run(code, namespace), expected)
        for code, expected in _blocks()
        if not any(marker in code for marker in NOT_RUN)
    ]


def test_readme_blocks_parse() -> None:
    # The blocks that can't run here are still valid Python
    blocks = _blocks()
    assert len(blocks) >= 8
    for code, _ in blocks:
        ast.parse(code)
    skipped = [code for code, _ in blocks if any(marker in code for marker in NOT_RUN)]
    assert len(skipped) == len(NOT_RUN)


def test_readme_outputs(outputs: list[tuple[str, str, str | None]]) -> None:
    # Each `text` block is what the Python block before it shows, and the other blocks run
    shown = 0
    for code, output, expected in outputs:
        if expected is not None:
            assert output.rstrip("\n") == expected.rstrip("\n"), code
            shown += 1
    assert shown == 3


def test_readme_quick_start() -> None:
    # The Quick Start is the validation in the figures and the report
    graphics = _graphics()
    text = README.read_text(encoding="utf-8")
    assert "validation = " + "\n".join(graphics.PLAN) in text
    namespace: dict[str, Any] = {}
    _run(_blocks()[0][0], namespace)
    validation = namespace["validation"]
    figures = graphics.quick_start()["validation"]
    for a, b in zip(validation.validation_info, figures.validation_info, strict=True):
        assert (a.assertion_type, a.n_failed, a.critical) == (
            b.assertion_type,
            b.n_failed,
            b.critical,
        )
    assert not validation.all_passed()


def test_readme_yaml() -> None:
    # The YAML config is the Quick Start's plan
    import pointblank as pb

    text = README.read_text(encoding="utf-8")
    config = re.search(r"^```yaml\n(.*?)^```$", text, re.DOTALL | re.MULTILINE)
    assert config is not None
    from_yaml = pb.yaml_interrogate(config.group(1))
    quick_start = _graphics().quick_start()["validation"]
    for a, b in zip(from_yaml.validation_info, quick_start.validation_info, strict=True):
        assert (a.assertion_type, a.column, a.n_failed) == (b.assertion_type, b.column, b.n_failed)
        assert (a.warning, a.error, a.critical) == (b.warning, b.error, b.critical)


def test_readme_numbers() -> None:
    # The numbers the README quotes are Pointblank's
    from pointblank.field import AVAILABLE_PRESETS

    counts = _graphics().counts()
    text = README.read_text(encoding="utf-8")
    assert f"Pointblank has {counts['validation methods']} validation methods" in text
    assert f"Reports come in {counts['report languages']} languages" in text
    assert f"test data for {counts['countries of test data']} countries" in text
    assert f"any of {counts['countries of test data']} countries" in text
    assert f"Its {len(AVAILABLE_PRESETS)} presets" in text
    # The hero's description
    assert (
        f"then {counts['validation methods']} validation methods, "
        f"{counts['data backends']} data backends, {counts['report languages']} report languages "
        f"and {counts['countries of test data']} countries of test data"
    ) in text
    assert f"All {counts['validation methods']} validation methods" in text


def test_readme_catalog() -> None:
    # The catalog figure has each validation method once
    graphics = _graphics()
    methods = [method for group in graphics.CATALOG.values() for method in group]
    assert sorted(methods) == sorted(set(methods))
    assert set(methods) == set(graphics.validation_methods())


def test_readme_graphics_shown() -> None:
    # Each figure is shown in both themes, and each file the README shows exists
    text = README.read_text(encoding="utf-8")
    names = {path.name for path in GRAPHICS.glob("*.svg")}
    assert names
    shown = set(re.findall(rf"{re.escape(RAW)}assets/readme/([\w.]+\.svg)", text))
    assert shown == names
    for name in {name.split(".")[0] for name in names}:
        assert (
            f'srcset="{RAW}assets/readme/{name}.dark.svg"' in text
            and f'src="{RAW}assets/readme/{name}.light.svg"' in text
        ), name
    assert f'src="{RAW}assets/readme/report.png"' in text
    assert (GRAPHICS / "report.png").is_file()


def test_readme_graphics_current() -> None:
    # The figures show Pointblank as it is; `scripts/readme_graphics.py` redraws them
    figures: dict[str, str] = _graphics().figures()
    assert set(figures) == {path.name for path in GRAPHICS.glob("*.svg")}
    for name, content in figures.items():
        assert (GRAPHICS / name).read_text(encoding="utf-8") == content, name


def _code(text: str) -> list[str]:
    """A README's code and outputs, without the comments (which a translation translates)."""
    blocks = re.findall(r"^```\w+\n(.*?)^```$", text, re.DOTALL | re.MULTILINE)
    return [
        "\n".join(
            re.sub(r"\s+#.*$", "", line)
            for line in block.splitlines()
            if not line.lstrip().startswith("#")
        )
        for block in blocks
    ]


def _urls(text: str) -> set[str]:
    return set(re.findall(r"https://[^\s)\"'<>]+", text))


@pytest.mark.parametrize("suffix", list(_graphics().TRANSLATIONS))
def test_readme_translations(suffix: str) -> None:
    # Each translation has the README's code, figures and links, and a report in its language
    graphics = _graphics()
    lang = graphics.TRANSLATIONS[suffix]
    text = README.read_text(encoding="utf-8")
    assert f'href="translations/README.{suffix}.md"' in text
    translation = (ROOT / "translations" / f"README.{suffix}.md").read_text(encoding="utf-8")
    assert "validation = " + "\n".join(graphics.plan(lang)) in translation
    english = text.replace("\n".join(graphics.PLAN), "\n".join(graphics.plan(lang)))
    assert _code(translation) == _code(english)
    report = f"{RAW}assets/readme/report.{suffix}.png"
    assert report in translation
    assert (GRAPHICS / f"report.{suffix}.png").is_file()
    assert _urls(translation.replace(report, f"{RAW}assets/readme/report.png")) == _urls(text)
    assert 'href="../README.md"' in translation
    for other in set(graphics.TRANSLATIONS) - {suffix}:
        assert f'href="README.{other}.md"' in translation, other


def test_readme_doc_links() -> None:
    # Each User Guide link goes to a page that exists
    pages = {
        (re.sub(r"^\d+-", "", page.parent.name), re.sub(r"^\d+-", "", page.stem))
        for page in (ROOT / "user_guide").glob("*/*.qmd")
    }
    text = README.read_text(encoding="utf-8")
    links = re.findall(rf"{re.escape(DOCS)}user-guide/([\w-]+)/([\w-]*)(?:\.html)?", text)
    assert len(links) >= 30
    for section, page in links:
        assert (section, page or "index") in pages, f"{section}/{page}"
