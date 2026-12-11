from __future__ import annotations

import polars as pl
import pytest
from click.testing import CliRunner

from pointblank.cli import missing, preview, scan


@pytest.fixture
def runner():
    return CliRunner()


def test_rich_tables_show_markup_in_names_and_values_as_text(runner, tmp_path):
    # Square brackets in column names and values are shown as they are, not read as Rich markup
    path = tmp_path / "markup.parquet"
    pl.DataFrame({"[red]x[/red]": [1, None], "s": ["[bold]v[/bold]", "w"]}).write_parquet(path)

    result = runner.invoke(preview, [str(path)])
    assert result.exit_code == 0
    assert "[red]x[/red]" in result.output
    assert "[bold]v[/bold]" in result.output

    for command in (scan, missing):
        result = runner.invoke(command, [str(path)])
        assert result.exit_code == 0
        assert "[red]x[/red]" in result.output


def test_scan_command_with_infinite_and_nan_values(runner, tmp_path):
    path = tmp_path / "non_finite.parquet"
    df = pl.DataFrame({"f": [1.5, float("inf"), float("nan"), None]}, nan_to_null=False)
    df.write_parquet(path)

    result = runner.invoke(scan, [str(path)])

    assert result.exit_code == 0
    assert "Error displaying table" not in result.output
    assert "inf" in result.output
