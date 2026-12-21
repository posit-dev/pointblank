"""The datasets' figures are current, every dataset has them, and the docs show ones that exist.

The figures come from `scripts/dataset_figures.py`, which redraws them.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from typing import Any

from pointblank._constants import DATASET_NAMES

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "assets" / "dataset-figures"


def _figures() -> Any:
    spec = importlib.util.spec_from_file_location(
        "dataset_figures", ROOT / "scripts" / "dataset_figures.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dataset_figures_current() -> None:
    # The figures show the datasets as they are; `scripts/dataset_figures.py` redraws them
    figures: dict[str, str] = _figures().figures()
    assert set(figures) == {path.name for path in FIGURES.glob("*.svg")}
    for name, content in figures.items():
        assert (FIGURES / name).read_text(encoding="utf-8") == content, name


def test_every_dataset_has_figures() -> None:
    assert tuple(_figures().FIGURES) == DATASET_NAMES


def test_docs_show_figures_that_exist() -> None:
    sources = [*(ROOT / "user_guide").rglob("*.qmd"), ROOT / "pointblank" / "validate.py"]
    shown = {
        name
        for path in sources
        for name in re.findall(r"dataset-figures/([\w.-]+\.svg)", path.read_text(encoding="utf-8"))
    }
    assert shown
    assert not shown - {path.name for path in FIGURES.glob("*.svg")}
