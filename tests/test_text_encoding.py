"""Tests that text files are read as UTF-8, whatever the default encoding of the system is."""

import importlib
import json
import logging

import pytest
from click.testing import CliRunner

import pointblank as pb
from pointblank.cli import cli

CITIES = ["São Paulo", "Kraków"]


@pytest.fixture(autouse=True)
def cp1252_by_default(monkeypatch):
    """Read text files as CP1252 when no encoding is given, as Python does on much of Windows."""
    real_open = open

    def cp1252_open(file, mode="r", buffering=-1, encoding=None, *args, **kwargs):
        if encoding is None and "b" not in mode:
            encoding = "cp1252"
        return real_open(file, mode, buffering, encoding, *args, **kwargs)

    monkeypatch.setattr("builtins.open", cp1252_open)
    # (this gives the default of `Path.open()` and `Path.read_text()`)
    monkeypatch.setattr("io.text_encoding", lambda encoding, stacklevel=2: encoding or "cp1252")


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_contract_from_yaml(tmp_path):
    path = _write(
        tmp_path / "cities.yaml",
        "contract:\n"
        "  name: cities\n"
        "  steps:\n"
        "  - col_vals_in_set: {columns: city, set: [São Paulo, Kraków]}\n",
    )

    assert pb.Contract.from_yaml(path).steps[0].kwargs["set"] == CITIES


def test_pipeline_from_yaml(tmp_path):
    path = _write(
        tmp_path / "pipeline.yaml",
        "source:\n"
        "  name: cities\n"
        "  steps:\n"
        "  - col_vals_in_set: {columns: city, set: [São Paulo, Kraków]}\n",
    )

    assert pb.Pipeline.from_yaml(path).source.steps[0].kwargs["set"] == CITIES


@pytest.mark.parametrize(
    "format, name, document",
    [
        (
            "json_schema",
            "cities.schema.json",
            {"$schema": "", "type": "object", "properties": {"city": {"enum": CITIES}}},
        ),
        (
            "frictionless",
            "cities.resource.json",
            {"fields": [{"name": "city", "type": "string", "constraints": {"enum": CITIES}}]},
        ),
        (
            "dbt",
            "schema.yml",
            {
                "models": [
                    {
                        "name": "cities",
                        "columns": [
                            {
                                "name": "city",
                                "data_tests": [{"accepted_values": {"values": CITIES}}],
                            }
                        ],
                    }
                ]
            },
        ),
        (
            "odcs",
            "cities.odcs.yaml",
            {
                "kind": "DataContract",
                "schema": [
                    {
                        "name": "cities",
                        "properties": [
                            {
                                "name": "city",
                                "quality": [{"rule": "validValues", "validValues": CITIES}],
                            }
                        ],
                    }
                ],
            },
        ),
    ],
)
def test_import_contract(tmp_path, format, name, document):
    # (JSON is also YAML)
    path = _write(tmp_path / name, json.dumps(document, ensure_ascii=False))

    imported = pb.import_contract(path, format=format)

    assert imported.constraints[0].kwargs["set"] == [*CITIES, None]


def test_import_metadata(tmp_path):
    path = _write(
        tmp_path / "cities.json",
        json.dumps({"fields": [{"name": "city", "title": "Município"}]}, ensure_ascii=False),
    )

    imported = pb.import_metadata(path, format="frictionless")

    assert imported.variables[0].label == "Município"


def test_yaml_to_python(tmp_path):
    path = _write(
        tmp_path / "cities.yaml",
        "tbl:\n"
        """  python: pb.load_dataset("small_table").filter(pl.col("f") != "São Paulo")\n"""
        "steps:\n"
        "- rows_distinct\n",
    )

    assert "São Paulo" in pb.yaml_to_python(path)


def test_cli_run(tmp_path):
    path = _write(
        tmp_path / "check.py",
        'validation = pb.Validate(pb.load_dataset("small_table"), label="São Paulo")\n'
        'validation = validation.col_exists("a").interrogate()\n'
        'assert validation.label == "S\\u00e3o Paulo"\n',
    )

    result = CliRunner().invoke(cli, ["run", path])

    assert result.exit_code == 0, result.output


def test_assistant_docs(monkeypatch):
    # (`pb.assistant` is the function; it reads the documentation before checking the provider)
    module = importlib.import_module("pointblank.assistant")
    monkeypatch.setattr(module, "_check_ai_package", lambda *args: None)

    with pytest.raises(ValueError, match="Unsupported provider"):
        pb.assistant(model="invalid:model")


def test_mcp_log_file(tmp_path, monkeypatch):
    pytest.importorskip("fastmcp", reason="fastmcp package not installed", exc_type=ImportError)
    from pointblank.mcp import _config

    log_path = tmp_path / "mcp_server.log"
    monkeypatch.setattr(_config, "_get_log_path", lambda: log_path)

    existing = list(logging.getLogger("pointblank.mcp").handlers)
    logger = _config.configure_logging()
    try:
        logger.info("Loaded São Paulo")
    finally:
        for handler in [h for h in logger.handlers if h not in existing]:
            logger.removeHandler(handler)
            handler.close()

    assert "Loaded São Paulo" in log_path.read_text(encoding="utf-8")
