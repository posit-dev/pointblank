import importlib
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path
from types import ModuleType

import pytest
import yaml
from click.testing import CliRunner

import pointblank as pb
import pointblank.hydra as pb_hydra
from pointblank import hydra_compose, hydra_interrogate, hydra_validate, yaml_interrogate
from pointblank.cli import compose, run
from pointblank.yaml import YAMLValidationError
from tests.hydra_helpers import lerna_unusable_reason

BACKENDS = [name for name in ("hydra", "lerna") if importlib.util.find_spec(name)]

if not BACKENDS:
    pytest.skip("neither hydra-core nor lerna is installed", allow_module_level=True)


@pytest.fixture(params=BACKENDS, autouse=True)
def backend(request, monkeypatch):
    # hydra is used whenever it's importable, so only lerna has to be asked for
    if request.param == "lerna":
        if reason := lerna_unusable_reason():
            pytest.skip(reason)
        monkeypatch.setenv("POINTBLANK_CONFIG_BACKEND", "lerna")
    else:
        monkeypatch.delenv("POINTBLANK_CONFIG_BACKEND", raising=False)
    pb_hydra._backend.cache_clear()
    yield request.param
    pb_hydra._backend.cache_clear()


FILES = {
    "orders.yaml": """
        defaults:
          - override /pointblank/tbl: small
          - override /pointblank/thresholds: strict
          - override /pointblank/checks:
              - ids
              - acme/dates
          - _self_

        vars:
          id_column: a

        label: Composed
        steps:
          - col_exists:
              columns: [a, b]
        """,
    "pointblank/tbl/small.yaml": """
        # @package _global_
        tbl: small_table
        tbl_name: Small
        """,
    "pointblank/checks/ids.yaml": """
        # @package checks.ids
        steps:
          - col_vals_not_null:
              columns: ${vars.id_column}
          - rows_distinct
        """,
    "pointblank/checks/acme/dates.yaml": """
        # @package checks.acme_dates
        steps:
          - col_vals_gt:
              columns: date
              value: 2016-01-01
          - col_vals_regex:
              columns: b
              pattern: "^\\\\d-[a-z]{3}-\\\\d{3}$"
              brief: "Step {step}: {auto}"
        """,
    "pointblank/checks/positive.yaml": """
        # @package checks.positive
        steps:
          - col_vals_expr:
              expr:
                python: |
                  pl.col("a") > 0
        """,
    "pointblank/checks/broken.yaml": """
        # @package checks.broken
        col_vals_not_null:
          columns: a
        """,
    "pointblank/missing_specs/survey.yaml": """
        # @package missing_specs.survey
        reasons:
          -99: not_asked
        """,
    "pointblank/missing_specs/lab.yaml": """
        # @package missing_specs.lab
        reasons:
          -1: below_detection
        """,
    "pointblank/ablation/drop_each.yaml": """
        # @package ablation
        repeats: 2
        strategies:
          - drop_each
        """,
    "pointblank/ablation/drop_all.yaml": """
        # @package ablation
        repeats: 2
        strategies:
          - drop_all
        """,
    "pointblank/ablation/imported.yaml": """
        # @package ablation
        evaluate: tests.test_hydra:_evaluate
        strategies:
          - drop_each
        """,
    "pointblank/ablation/partial.yaml": """
        # @package ablation
        evaluate:
          _target_: tests.test_hydra._evaluate_scaled
          _partial_: true
          scale: 2
        strategies:
          - drop_each
        """,
    "pointblank/ablation/with_holdout.yaml": """
        # @package ablation
        strategies:
          - drop_each
        holdout:
          _target_: polars.DataFrame
          data:
            c: [1, null]
            d: [1, 9000]
        """,
}

# What `orders.yaml` composes to, written as a config with no composition in it
PLAIN_ORDERS = """
tbl: small_table
tbl_name: Small
thresholds:
  warning: 0.01
  error: 0.05
  critical: 0.1
label: Composed
steps:
  - col_vals_not_null:
      columns: a
  - rows_distinct
  - col_vals_gt:
      columns: date
      value: "2016-01-01"
  - col_vals_regex:
      columns: b
      pattern: "^\\\\d-[a-z]{3}-\\\\d{3}$"
      brief: "Step {step}: {auto}"
  - col_exists:
      columns: [a, b]
"""


def write_tree(root):
    for name, content in FILES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(content))
    return root


@pytest.fixture
def config_dir(tmp_path):
    return write_tree(tmp_path / "config")


def step_methods(config):
    return [step if isinstance(step, str) else next(iter(step)) for step in config["steps"]]


def test_backend_selection(backend):
    assert pb_hydra._backend().__name__ == backend


# lerna 2.2 went from warning when `version_base=` is left out to warning when it's given
@pytest.mark.parametrize(
    ("name", "version", "expected"),
    [
        ("hydra", "1.3.0", True),
        ("lerna", "2.0.4", True),
        ("lerna", "2.1.1", True),
        ("lerna", "2.2.0", False),
        ("lerna", "2.10.0", False),
    ],
)
def test_version_base_is_given_to_the_versions_that_want_it(name, version, expected):
    module = ModuleType(name)
    module.__version__ = version

    assert pb_hydra._takes_version_base(module) is expected


def test_no_backend_installed(monkeypatch, config_dir):
    def import_module(name):
        raise ModuleNotFoundError(f"No module named '{name}'", name=name)

    monkeypatch.setattr(pb_hydra, "import_module", import_module)
    pb_hydra._backend.cache_clear()

    with pytest.raises(ImportError, match=r"pointblank\[hydra\]"):
        hydra_compose(config_dir / "orders.yaml")


def test_compose_gives_a_plain_config(config_dir):
    config = hydra_compose(config_dir / "orders.yaml")

    assert config == {
        "tbl": "small_table",
        "tbl_name": "Small",
        "thresholds": {"warning": 0.01, "error": 0.05, "critical": 0.1},
        "label": "Composed",
        "steps": [
            {"col_vals_not_null": {"columns": "a"}},
            "rows_distinct",
            {"col_vals_gt": {"columns": "date", "value": "2016-01-01"}},
            {
                "col_vals_regex": {
                    "columns": "b",
                    "pattern": r"^\d-[a-z]{3}-\d{3}$",
                    "brief": "Step {step}: {auto}",
                }
            },
            {"col_exists": {"columns": ["a", "b"]}},
        ],
    }


def test_composed_validation_matches_plain_yaml(config_dir):
    composed = hydra_interrogate(config_dir / "orders.yaml")
    plain = yaml_interrogate(PLAIN_ORDERS)

    assert composed.to_yaml() == plain.to_yaml()
    assert [step.n_passed for step in composed.validation_info] == [
        step.n_passed for step in plain.validation_info
    ]


def test_collections_follow_selection_order(config_dir):
    config = hydra_compose(
        config_dir / "orders.yaml", overrides=["pointblank/checks=[acme/dates,ids]"]
    )

    assert step_methods(config) == [
        "col_vals_gt",
        "col_vals_regex",
        "col_vals_not_null",
        "rows_distinct",
        "col_exists",
    ]


def test_overrides_win_over_the_file(config_dir):
    config = hydra_compose(
        config_dir / "orders.yaml",
        overrides=[
            "pointblank/thresholds=lenient",
            "pointblank/tbl=game_revenue",
            "thresholds.warning=0.2",
            "vars.id_column=c",
        ],
    )

    assert config["tbl"] == "game_revenue"
    assert config["thresholds"] == {"warning": 0.2, "error": 0.25, "critical": 0.35}
    assert config["steps"][0] == {"col_vals_not_null": {"columns": "c"}}


def test_unknown_option_lists_the_available_ones(config_dir):
    with pytest.raises(YAMLValidationError, match=r"(?s)nope.*lenient.*strict"):
        hydra_compose(config_dir / "orders.yaml", overrides=["pointblank/thresholds=nope"])


def test_compose_without_a_file(config_dir):
    config = hydra_compose(
        overrides=[
            "pointblank/tbl=small_table",
            "pointblank/checks=[ids]",
            "+vars.id_column=a",
        ],
        config_dir=config_dir,
    )

    assert config == {
        "tbl": "small_table",
        "steps": [{"col_vals_not_null": {"columns": "a"}}, "rows_distinct"],
    }


def test_nothing_selected_is_not_a_valid_config():
    with pytest.raises(YAMLValidationError, match="tbl"):
        hydra_compose()


def test_config_dir_adds_groups_for_a_file_elsewhere(config_dir, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "orders.yaml").write_text((config_dir / "orders.yaml").read_text())

    with pytest.raises(YAMLValidationError, match="pointblank/"):
        hydra_compose(elsewhere / "orders.yaml")

    assert hydra_compose(elsewhere / "orders.yaml", config_dir=config_dir) == hydra_compose(
        config_dir / "orders.yaml"
    )


@pytest.mark.parametrize("dirname", ["pointblank", "my proj.v2", "checks"])
def test_file_in_an_awkwardly_named_directory(tmp_path, dirname):
    root = write_tree(tmp_path / dirname)

    assert step_methods(hydra_compose(root / "orders.yaml"))[-1] == "col_exists"


def test_file_with_an_awkward_name(config_dir):
    awkward = config_dir / "my orders.v2.yaml"
    awkward.write_text((config_dir / "orders.yaml").read_text())

    assert hydra_compose(awkward) == hydra_compose(config_dir / "orders.yaml")


def test_compose_inside_another_composition(config_dir, backend, tmp_path):
    """An application that's itself configured with Hydra can compose while its config is active."""
    framework = importlib.import_module(backend)
    global_hydra = importlib.import_module(f"{backend}.core.global_hydra").GlobalHydra
    kwargs = {"version_base": None} if backend == "hydra" else {}
    (tmp_path / "app.yaml").write_text("name: app\n")

    with framework.initialize_config_dir(config_dir=str(tmp_path), **kwargs):
        assert step_methods(hydra_compose(config_dir / "orders.yaml"))[-1] == "col_exists"

        with pytest.raises(YAMLValidationError):
            hydra_compose(config_dir / "orders.yaml", overrides=["pointblank/tbl=nope"])

        # The application's config is still the one that's active
        assert framework.compose("app").name == "app"

    assert not global_hydra.instance().is_initialized()


def test_missing_specs_merge_by_name(config_dir, backend):
    overrides = ["pointblank/missing_specs=[survey,lab]"]

    if backend == "lerna":
        # lerna 2.2.2 drops mapping keys that aren't strings from the files of options, so an
        # option with them is refused rather than composed without them
        with pytest.raises(
            YAMLValidationError, match=r"missing_specs/survey.*isn't a string \(-99\)"
        ):
            hydra_compose(config_dir / "orders.yaml", overrides=overrides)
        return

    config = hydra_compose(config_dir / "orders.yaml", overrides=overrides)

    assert config["missing_specs"] == {
        "survey": {"reasons": {-99: "not_asked"}},
        "lab": {"reasons": {-1: "below_detection"}},
    }


def test_non_string_keys_in_the_config_file_are_kept(tmp_path):
    config = tmp_path / "survey.yaml"
    config.write_text(
        textwrap.dedent(
            """
            defaults:
              - override /pointblank/tbl: small_table
              - _self_

            missing_specs:
              survey:
                reasons:
                  -99: not_asked
            steps:
              - rows_distinct
            """
        )
    )

    assert hydra_compose(config)["missing_specs"] == {"survey": {"reasons": {-99: "not_asked"}}}


def test_non_string_keys_in_an_installed_package(tmp_path, backend):
    if backend != "lerna":
        pytest.skip("only lerna reads the entry points of packages")

    site = tmp_path / "site"
    option = site / "acme_codes/conf/pointblank/missing_specs/acme/codes.yaml"
    option.parent.mkdir(parents=True)
    for package in ("acme_codes", "acme_codes/conf"):
        (site / package / "__init__.py").write_text("")
    option.write_text("# @package missing_specs.codes\nreasons:\n  -99: not_asked\n")
    dist_info = site / "acme_codes-0.1.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text("Metadata-Version: 2.1\nName: acme-codes\nVersion: 0.1.0\n")
    (dist_info / "entry_points.txt").write_text(
        "[hydra.lernaplugins]\nacme-codes = pkg:acme_codes.conf\n"
    )

    config = tmp_path / "project/survey.yaml"
    config.parent.mkdir()
    config.write_text(
        "defaults:\n"
        "  - override /pointblank/tbl: small_table\n"
        "  - override /pointblank/missing_specs:\n"
        "      - acme/codes\n"
        "  - _self_\n"
        "steps:\n"
        "  - rows_distinct\n"
    )

    composed = compose_in_new_process(config, backend, pythonpath=[str(site)])

    assert composed.returncode != 0
    assert "missing_specs/acme/codes" in composed.stderr
    assert "isn't a string (-99)" in composed.stderr


@pytest.mark.parametrize(
    "override",
    [
        "pointblank/threshold=strict",
        "+pointblank/threshold=strict",
        "~pointblank/threshold",
    ],
)
def test_misspelled_group_in_an_override(config_dir, override):
    with pytest.raises(
        YAMLValidationError,
        match=r"`pointblank/threshold` isn't one of .* Did you mean `pointblank/thresholds`\?",
    ):
        hydra_compose(config_dir / "orders.yaml", overrides=[override])


@pytest.mark.parametrize("options", ["\n      - ids", " ids"], ids=["list", "string"])
def test_misspelled_group_in_the_defaults_list(tmp_path, options):
    config = tmp_path / "orders.yaml"
    config.write_text(
        "defaults:\n"
        f"  - override /pointblank/chekcs:{options}\n"
        "  - _self_\n"
        "tbl: small_table\n"
        "steps:\n"
        "  - rows_distinct\n"
    )

    with pytest.raises(YAMLValidationError, match=r"Did you mean `pointblank/checks`\?"):
        hydra_compose(config)


def test_composing_a_file_again_does_not_warn(tmp_path):
    config = tmp_path / "orders.yaml"
    config.write_text("tbl: small_table\nsteps:\n  - rows_distinct\n")
    hydra_compose(config)
    config.write_text("tbl: small_table\nsteps:\n  - col_exists:\n      columns: a\n")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        composed = hydra_compose(config)

    # The file is read again, with what it has now
    assert composed["steps"] == [{"col_exists": {"columns": "a"}}]


def test_unknown_group_without_a_close_match(config_dir):
    with pytest.raises(YAMLValidationError, match=r"(?s)`pointblank/zzz` isn't one of(?!.*mean)"):
        hydra_compose(config_dir / "orders.yaml", overrides=["pointblank/zzz=x"])


# Without a file or a `config_dir=`, only the built-in options are on the search path, and
# these groups have none
@pytest.mark.parametrize(
    "override, option",
    [
        ("pointblank/actions=notify", "notify"),
        ("pointblank/checks=[ids]", "ids"),
        ("+pointblank/checks=[ids,dates]", "ids,dates"),
        ("pointblank/missing_specs=[survey]", "survey"),
    ],
)
def test_option_of_a_group_without_options(override, option):
    with pytest.raises(
        YAMLValidationError,
        match=rf"No option of `pointblank/\w+` named {option} was found.*`config_dir=`",
    ):
        hydra_compose(overrides=["pointblank/tbl=small_table", override])


def test_steps_of_a_collection_that_is_not_found():
    with pytest.raises(YAMLValidationError, match="No option of `pointblank/checks` named ids"):
        pb.hydra_steps("ids")


def test_config_dir_must_exist(config_dir, tmp_path):
    with pytest.raises(YAMLValidationError, match=r"config directory '.*absent' doesn't exist"):
        hydra_compose(config_dir / "orders.yaml", config_dir=tmp_path / "absent")


@pytest.mark.parametrize(
    "tbl",
    [
        "small_table",
        "game_revenue",
        "nycflights",
        "global_sales",
        "training_runs",
        "depots",
        "service_zones",
        "toronto_roads",
        "toronto_districts",
        "weather_stations",
        "pacific_tracks",
        "lisbon_parcels",
        "eu_shipments",
        "china_rail_stations",
        "china_rail_lines",
        "australia_roads",
        "german_wind_turbines",
    ],
)
def test_built_in_tables(tbl):
    config = hydra_compose(overrides=[f"pointblank/tbl={tbl}", "+steps=[rows_distinct]"])

    assert config == {"tbl": tbl, "steps": ["rows_distinct"]}


@pytest.mark.parametrize(
    "preset, thresholds",
    [
        ("strict", {"warning": 0.01, "error": 0.05, "critical": 0.1}),
        ("standard", {"warning": 0.05, "error": 0.1, "critical": 0.15}),
        ("lenient", {"warning": 0.1, "error": 0.25, "critical": 0.35}),
    ],
)
def test_built_in_thresholds(preset, thresholds):
    config = hydra_compose(
        overrides=[
            "pointblank/tbl=small_table",
            f"pointblank/thresholds={preset}",
            "+steps=[rows_distinct]",
        ]
    )

    assert config["thresholds"] == thresholds


def test_built_in_options_run_from_anywhere(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    validation = hydra_interrogate(
        overrides=[
            "pointblank/tbl=small_table",
            "pointblank/thresholds=strict",
            "+steps=[rows_distinct]",
        ]
    )

    assert validation.validation_info[0].critical


def test_option_named_like_a_built_in_one(config_dir):
    clash = config_dir / "pointblank/thresholds/strict.yaml"
    clash.parent.mkdir()
    clash.write_text("# @package thresholds\nwarning: 0.5\n")

    with pytest.raises(YAMLValidationError, match="strict.yaml.*built into Pointblank"):
        hydra_compose(config_dir / "orders.yaml")

    with pytest.raises(YAMLValidationError, match="strict.yaml.*built into Pointblank"):
        hydra_compose(overrides=["pointblank/tbl=small_table"], config_dir=config_dir)


def test_collections_with_the_same_key(config_dir):
    (config_dir / "pointblank/checks/acme/ids.yaml").write_text(
        (config_dir / "pointblank/checks/ids.yaml").read_text()
    )

    with pytest.raises(
        YAMLValidationError,
        match=r"pointblank/checks/ids.*pointblank/checks/acme/ids.*checks\.ids",
    ):
        hydra_compose(config_dir / "orders.yaml", overrides=["pointblank/checks=[ids,acme/ids]"])


def test_collection_without_a_package_header(config_dir):
    (config_dir / "pointblank/checks/bare.yaml").write_text("steps:\n  - rows_distinct\n")

    with pytest.raises(YAMLValidationError, match=r"pointblank/checks/bare.*@package checks\."):
        hydra_compose(config_dir / "orders.yaml", overrides=["pointblank/checks=[bare]"])


EXAMPLE_PACKAGE = Path(__file__).parent / "example_checks_package"

CUSTOMERS_CONFIG = """
defaults:
  - override /pointblank/thresholds: example/no_failures
  - override /pointblank/checks:
      - example/ids
      - example/emails
  - _self_

vars:
  id_column: customer_id
  email_column: email

tbl: customers.csv
"""


def compose_in_new_process(config, backend, pythonpath):
    """Compose in a process of its own, since entry points are only read once per process."""
    code = "import json, sys, pointblank; print(json.dumps(pointblank.hydra_compose(sys.argv[1])))"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([*pythonpath, *sys.path])}
    env.pop("POINTBLANK_CONFIG_BACKEND", None)
    if backend == "lerna":
        env["POINTBLANK_CONFIG_BACKEND"] = "lerna"
    return subprocess.run(
        [sys.executable, "-c", code, str(config)], env=env, capture_output=True, text=True
    )


@pytest.mark.skipif("lerna" not in BACKENDS, reason="lerna reads the entry points of packages")
def test_checks_from_an_installed_package(tmp_path, backend):
    tomllib = pytest.importorskip("tomllib")

    # What installing the example package adds to an environment: the package itself and its
    # metadata, which has the entry point
    project = tomllib.loads((EXAMPLE_PACKAGE / "pyproject.toml").read_text())["project"]
    dist_info = tmp_path / "site/pointblank_example_checks-0.1.0.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {project['name']}\nVersion: {project['version']}\n"
    )
    entry_points = project["entry-points"]["hydra.lernaplugins"]
    (dist_info / "entry_points.txt").write_text(
        "[hydra.lernaplugins]\n" + "".join(f"{k} = {v}\n" for k, v in entry_points.items())
    )

    config = tmp_path / "project/customers.yaml"
    config.parent.mkdir()
    config.write_text(CUSTOMERS_CONFIG)

    installed = compose_in_new_process(
        config, backend, pythonpath=[str(EXAMPLE_PACKAGE), str(dist_info.parent)]
    )

    assert installed.returncode == 0, installed.stderr
    assert json.loads(installed.stdout) == {
        "tbl": "customers.csv",
        "thresholds": {"critical": 1},
        "steps": [
            {"col_vals_not_null": {"columns": "customer_id"}},
            {"rows_distinct": {"columns_subset": "customer_id"}},
            {"col_vals_not_null": {"columns": "email"}},
            {"col_vals_within_spec": {"columns": "email", "spec": "email"}},
        ],
    }

    not_installed = compose_in_new_process(config, backend, pythonpath=[])

    assert not_installed.returncode != 0
    assert "example/" in not_installed.stderr


def test_collection_without_a_steps_list(config_dir):
    with pytest.raises(YAMLValidationError, match="broken"):
        hydra_compose(config_dir / "orders.yaml", overrides=["pointblank/checks=[broken]"])


def test_steps_that_are_not_a_list(config_dir):
    # (rather than being joined as a list of the method names, without their arguments)
    steps = "steps:\n  col_vals_gt:\n    columns: a\n    value: 0\n"
    validation = config_dir / "mapping.yaml"
    validation.write_text(
        "defaults:\n  - override /pointblank/checks: [ids]\n  - _self_\n"
        f"vars:\n  id_column: a\ntbl: small_table\n{steps}"
    )
    contract = config_dir / "mapping_contract.yaml"
    contract.write_text(f"defaults:\n  - _self_\nname: orders\n{steps}")
    pipeline = config_dir / "mapping_pipeline.yaml"
    pipeline.write_text(
        "defaults:\n  - _self_\nsource:\n  name: raw\n"
        f"{textwrap.indent(steps, '  ')}target:\n  name: clean\n"
    )

    with pytest.raises(YAMLValidationError, match="'steps' must be a list"):
        hydra_compose(validation)
    with pytest.raises(TypeError, match="'steps' must be a list"):
        pb.Contract.from_yaml(contract)
    with pytest.raises(TypeError, match="'steps' must be a list"):
        pb.Pipeline.from_yaml(pipeline)


def test_python_code_needs_allow_python(config_dir):
    overrides = ["pointblank/checks=[positive]"]

    with pytest.raises(YAMLValidationError, match="allow_python=True"):
        hydra_interrogate(config_dir / "orders.yaml", overrides=overrides)

    validation = hydra_interrogate(
        config_dir / "orders.yaml", overrides=overrides, allow_python=True
    )
    assert [step.assertion_type for step in validation.validation_info] == [
        "col_vals_expr",
        "col_exists",
        "col_exists",
    ]


def test_set_tbl_replaces_the_composed_table(config_dir):
    import polars as pl

    tbl = pl.DataFrame({"a": [1, 2, None], "b": ["x", "y", "z"]})
    validation = hydra_interrogate(
        config_dir / "orders.yaml", overrides=["pointblank/checks=[ids]"], set_tbl=tbl
    )

    assert validation.validation_info[0].n_failed == 1


def test_validate_builds_without_interrogating(config_dir):
    import polars as pl

    tbl = pl.DataFrame({"a": [1, 2, None], "b": ["x", "y", "z"]})
    validation = hydra_validate(
        config_dir / "orders.yaml", overrides=["pointblank/checks=[ids]"], set_tbl=tbl
    )

    assert validation.time_start is None
    assert [step.assertion_type for step in validation.validation_info] == [
        "col_vals_not_null",
        "rows_distinct",
        "col_exists",
        "col_exists",
    ]

    # The plan can be extended before it's run
    validation = validation.col_vals_in_set(columns="b", set=["x", "y"]).interrogate()
    assert [step.n_failed for step in validation.validation_info] == [1, 0, 0, 0, 1]


def test_file_must_exist(config_dir):
    with pytest.raises(YAMLValidationError, match="absent.yaml"):
        hydra_compose(config_dir / "absent.yaml")


TARGETS = """
defaults:
  - override /pointblank/thresholds: strict
  - override /pointblank/checks:
      - example/size
  - _self_

vars:
  min_rows: 3

tbl:
  _target_: polars.DataFrame
  data:
    a: [1, 2, null, 4]
steps:
  - col_vals_not_null:
      columns: a
  - row_count_match:
      count: 2
      pre:
        _target_: polars.DataFrame.head
        _partial_: true
        n: 2
"""


@pytest.fixture
def targets_file(config_dir, monkeypatch):
    """A config whose table, a preprocessing function, and a check from a package are targets."""
    monkeypatch.syspath_prepend(str(EXAMPLE_PACKAGE))
    path = config_dir / "targets.yaml"
    path.write_text(TARGETS)
    return path


EXAMPLE_CONF = EXAMPLE_PACKAGE / "pointblank_example_checks" / "conf"


def test_targets_need_allow_python(targets_file):
    with pytest.raises(
        YAMLValidationError, match=r"_target_.*polars\.DataFrame.*allow_python=True"
    ):
        hydra_interrogate(targets_file, config_dir=EXAMPLE_CONF)

    validation = hydra_interrogate(targets_file, config_dir=EXAMPLE_CONF, allow_python=True)

    assert [
        (step.assertion_type, step.n_failed, step.all_passed) for step in validation.validation_info
    ] == [("specially", 0, True), ("col_vals_not_null", 1, False), ("row_count_match", 0, True)]


def test_compose_leaves_targets_as_data(targets_file):
    config = hydra_compose(targets_file, config_dir=EXAMPLE_CONF)

    assert config["tbl"] == {"_target_": "polars.DataFrame", "data": {"a": [1, 2, None, 4]}}
    assert config["steps"][0] == {
        "specially": {"expr": {"_target_": "pointblank_example_checks.checks.min_rows", "n": 3}}
    }


def test_a_target_is_not_run_without_allow_python(config_dir, tmp_path):
    marker = tmp_path / "ran"
    path = config_dir / "writes_a_file.yaml"
    path.write_text(
        "defaults:\n"
        "  - override /pointblank/tbl: small_table\n"
        "  - _self_\n"
        "steps:\n"
        "  - rows_distinct:\n"
        "      pre:\n"
        "        _target_: pathlib.Path.write_text\n"
        f"        self: {{_target_: pathlib.Path, _args_: ['{marker.as_posix()}']}}\n"
        "        data: ran\n"
    )

    with pytest.raises(YAMLValidationError, match="_target_"):
        hydra_interrogate(path)
    with pytest.raises(YAMLValidationError, match="_target_"):
        hydra_interrogate(path, set_tbl=pb.load_dataset("small_table"))

    assert not marker.exists()


def test_target_that_cannot_be_instantiated(targets_file):
    with pytest.raises(YAMLValidationError, match="no_such_module"):
        hydra_interrogate(
            targets_file,
            config_dir=EXAMPLE_CONF,
            overrides=["tbl._target_=no_such_module.load"],
            allow_python=True,
        )


def test_set_tbl_leaves_the_table_target_alone(targets_file):
    import polars as pl

    validation = hydra_interrogate(
        targets_file,
        config_dir=EXAMPLE_CONF,
        overrides=["tbl._target_=no_such_module.load"],
        set_tbl=pl.DataFrame({"a": [1, 2, 3]}),
        allow_python=True,
    )

    assert validation.validation_info[1].n_failed == 0


def test_plain_yaml_does_not_take_targets():
    config = """
    tbl:
      _target_: polars.DataFrame
      data:
        a: [1, 2]
    steps:
      - rows_distinct
    """

    with pytest.raises(YAMLValidationError, match="_target_.*composed"):
        yaml_interrogate(config)


def test_steps_from_a_collection_with_a_target(targets_file):
    with pytest.raises(YAMLValidationError, match="_target_.*allow_python=True"):
        pb.hydra_steps("example/size", vars={"min_rows": 3}, config_dir=EXAMPLE_CONF)

    steps = pb.hydra_steps(
        "example/size", vars={"min_rows": 3}, config_dir=EXAMPLE_CONF, allow_python=True
    )

    check = steps._steps[0].kwargs["expr"]

    assert check(pb.load_dataset("small_table")) is True


def test_contract_with_a_target(config_dir):
    path = config_dir / "head_contract.yaml"
    path.write_text(
        "defaults:\n"
        "  - _self_\n"
        "name: head\n"
        "steps:\n"
        "  - col_vals_gt:\n"
        "      columns: d\n"
        "      value: 0\n"
        "      pre:\n"
        "        _target_: polars.DataFrame.head\n"
        "        _partial_: true\n"
        "        n: 2\n"
    )

    with pytest.raises(YAMLValidationError, match="_target_.*allow_python=True"):
        pb.Contract.from_yaml(path)

    contract = pb.Contract.from_yaml(path, allow_python=True)
    validation = contract.validate(pb.load_dataset("small_table"))

    assert validation.validation_info[0].n == 2


def test_targets_do_not_warn_about_an_execution_whitelist(targets_file):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        hydra_interrogate(targets_file, config_dir=EXAMPLE_CONF, allow_python=True)

    assert not [w for w in caught if "_execution_whitelist_" in str(w.message)]


def test_execution_whitelist_of_the_application_applies(targets_file, backend):
    utils = importlib.import_module(f"{backend}.utils")
    if not hasattr(utils, "execution_whitelist"):
        pytest.skip(f"{backend} has no execution whitelist")

    with utils.execution_whitelist(["polars.*"]):
        with pytest.raises(YAMLValidationError, match="min_rows.*whitelist"):
            hydra_interrogate(targets_file, config_dir=EXAMPLE_CONF, allow_python=True)

    with utils.execution_whitelist(["polars.*", "pointblank_example_checks.*"]):
        validation = hydra_interrogate(targets_file, config_dir=EXAMPLE_CONF, allow_python=True)
        assert len(validation.validation_info) == 3


def test_run_instantiates_targets(runner, targets_file):
    args = [str(targets_file), "--config-dir", str(EXAMPLE_CONF)]

    result = runner.invoke(run, args)

    assert result.exit_code == 1, result.output
    assert "--allow-python" in result.output

    args.append("--allow-python")
    result = runner.invoke(run, [*args, "--fail-on", "critical"])

    # 1 of the 4 values of `a` is null, which is 'critical' with the strict thresholds
    assert result.exit_code == 1, result.output
    assert "critical" in result.output

    result = runner.invoke(
        run, [*args, "tbl._target_=no_such_module.load", "--data", "small_table"]
    )

    assert result.exit_code == 0, result.output
    assert "no_such_module" not in result.output


COMPOSED_CONTRACT = """
defaults:
  - override /pointblank/thresholds: strict
  - override /pointblank/checks:
      - ids
  - _self_

vars:
  id_column: order_id

name: orders
version: "1.0.0"
owner: Data Engineering
steps:
  - col_vals_gt:
      columns: amount
      value: 0
"""

PLAIN_CONTRACT = """
name: orders
version: "1.0.0"
owner: Data Engineering
thresholds:
  warning: 0.01
  error: 0.05
  critical: 0.1
steps:
  - col_vals_not_null:
      columns: order_id
  - rows_distinct:
  - col_vals_gt:
      columns: amount
      value: 0
"""


@pytest.fixture
def contract_file(config_dir):
    path = config_dir / "orders_contract.yaml"
    path.write_text(COMPOSED_CONTRACT)
    return path


def test_contract_from_a_composed_file(contract_file, tmp_path):
    plain = tmp_path / "plain_contract.yaml"
    plain.write_text(PLAIN_CONTRACT)

    assert pb.Contract.from_yaml(contract_file) == pb.Contract.from_yaml(plain)


def test_contract_overrides(contract_file):
    contract = pb.Contract.from_yaml(
        contract_file, overrides=["pointblank/thresholds=lenient", "vars.id_column=id"]
    )

    assert contract.thresholds == pb.Thresholds(warning=0.1, error=0.25, critical=0.35)
    assert contract.steps[0] == pb.Step("col_vals_not_null", columns="id")


def test_contract_config_dir(contract_file, config_dir, tmp_path):
    elsewhere = tmp_path / "elsewhere.yaml"
    elsewhere.write_text(COMPOSED_CONTRACT)

    assert pb.Contract.from_yaml(elsewhere, config_dir=config_dir) == pb.Contract.from_yaml(
        contract_file
    )


@pytest.mark.parametrize("extra", [{"overrides": ["version=2"]}, {"config_dir": "."}])
def test_contract_overrides_need_a_composed_file(tmp_path, extra):
    plain = tmp_path / "plain_contract.yaml"
    plain.write_text(PLAIN_CONTRACT)

    with pytest.raises(ValueError, match="defaults"):
        pb.Contract.from_yaml(plain, **extra)


def test_composed_contract_has_its_fields_at_the_top_level(config_dir):
    path = config_dir / "wrapped_contract.yaml"
    path.write_text("defaults:\n  - _self_\ncontract:\n  name: orders\n")

    with pytest.raises(ValueError, match="top level"):
        pb.Contract.from_yaml(path)


COMPOSED_PIPELINE = """
defaults:
  - override /pointblank/thresholds: strict
  - override /pointblank/checks:
      - ids
      - acme/dates
  - _self_

vars:
  id_column: shipment_id

pipeline:
  label: Shipments
source:
  name: raw_shipments
  checks: [ids]
target:
  name: shipments
  checks: [acme_dates, ids]
  steps:
    - col_vals_between:
        columns: weight_kg
        left: 0
        right: 1000
"""

PLAIN_PIPELINE = """
pipeline:
  label: Shipments
  thresholds:
    warning: 0.01
    error: 0.05
    critical: 0.1
source:
  name: raw_shipments
  steps:
    - col_vals_not_null:
        columns: shipment_id
    - rows_distinct:
target:
  name: shipments
  steps:
    - col_vals_gt:
        columns: date
        value: "2016-01-01"
    - col_vals_regex:
        columns: b
        pattern: "^\\\\d-[a-z]{3}-\\\\d{3}$"
        brief: "Step {step}: {auto}"
    - col_vals_not_null:
        columns: shipment_id
    - rows_distinct:
    - col_vals_between:
        columns: weight_kg
        left: 0
        right: 1000
"""


@pytest.fixture
def pipeline_file(config_dir):
    path = config_dir / "shipments_pipeline.yaml"
    path.write_text(COMPOSED_PIPELINE)
    return path


def test_pipeline_from_a_composed_file(pipeline_file, tmp_path):
    plain = tmp_path / "plain_pipeline.yaml"
    plain.write_text(PLAIN_PIPELINE)

    composed = pb.Pipeline.from_yaml(pipeline_file)

    assert composed.to_dict() == pb.Pipeline.from_yaml(plain).to_dict()
    assert composed.source.direction == "source"
    assert composed.target.direction == "target"


def test_pipeline_overrides(pipeline_file):
    pipeline = pb.Pipeline.from_yaml(
        pipeline_file, overrides=["pointblank/thresholds=lenient", "pipeline.label=Other"]
    )

    assert pipeline.label == "Other"
    assert pipeline.thresholds == pb.Thresholds(warning=0.1, error=0.25, critical=0.35)


def test_pipeline_with_a_target(pipeline_file):
    pipeline_file.write_text(
        COMPOSED_PIPELINE
        + "        pre:\n"
        + "          _target_: polars.DataFrame.head\n"
        + "          _partial_: true\n"
        + "          n: 2\n"
    )

    with pytest.raises(YAMLValidationError, match="_target_.*allow_python=True"):
        pb.Pipeline.from_yaml(pipeline_file)

    pipeline = pb.Pipeline.from_yaml(pipeline_file, allow_python=True)

    assert callable(pipeline.target.steps[-1].kwargs["pre"])


def test_pipeline_thresholds_in_the_file_win(pipeline_file):
    pipeline_file.write_text(
        COMPOSED_PIPELINE.replace(
            "  label: Shipments", "  label: Shipments\n  thresholds: {warning: 5}"
        )
    )

    assert pb.Pipeline.from_yaml(pipeline_file).thresholds == pb.Thresholds(warning=5)


def test_pipeline_config_dir(pipeline_file, config_dir, tmp_path):
    elsewhere = tmp_path / "elsewhere.yaml"
    elsewhere.write_text(COMPOSED_PIPELINE)

    assert (
        pb.Pipeline.from_yaml(elsewhere, config_dir=config_dir).to_dict()
        == pb.Pipeline.from_yaml(pipeline_file).to_dict()
    )


def test_pipeline_collection_that_is_not_selected(pipeline_file):
    pipeline_file.write_text(COMPOSED_PIPELINE.replace("checks: [ids]", "checks: [nope]"))

    with pytest.raises(YAMLValidationError, match=r"(?s)source.*nope.*acme_dates.*ids"):
        pb.Pipeline.from_yaml(pipeline_file)


def test_pipeline_collection_that_is_not_used(pipeline_file):
    pipeline_file.write_text(
        COMPOSED_PIPELINE.replace("checks: [acme_dates, ids]", "checks: [ids]")
    )

    with pytest.raises(YAMLValidationError, match="acme_dates"):
        pb.Pipeline.from_yaml(pipeline_file)


@pytest.mark.parametrize("extra", [{"overrides": ["pipeline.label=Other"]}, {"config_dir": "."}])
def test_pipeline_overrides_need_a_composed_file(tmp_path, extra):
    plain = tmp_path / "plain_pipeline.yaml"
    plain.write_text(PLAIN_PIPELINE)

    with pytest.raises(ValueError, match="defaults"):
        pb.Pipeline.from_yaml(plain, **extra)


def test_steps_from_a_collection(config_dir):
    steps = pb.hydra_steps("ids", vars={"id_column": "a"}, config_dir=config_dir)

    assert isinstance(steps, pb.Steps)
    assert steps._steps == [pb.Step("col_vals_not_null", columns="a"), pb.Step("rows_distinct")]

    added = pb.Validate(pb.load_dataset("small_table")).add_steps(steps).interrogate()
    composed = hydra_interrogate(
        overrides=["pointblank/tbl=small_table", "pointblank/checks=[ids]", "+vars.id_column=a"],
        config_dir=config_dir,
    )

    assert [
        (step.assertion_type, step.column, step.n_failed) for step in added.validation_info
    ] == [(step.assertion_type, step.column, step.n_failed) for step in composed.validation_info]


def test_steps_from_a_collection_in_a_subdirectory(config_dir):
    steps = pb.hydra_steps("acme/dates", config_dir=config_dir)

    assert [step.method for step in steps._steps] == ["col_vals_gt", "col_vals_regex"]


def test_steps_need_their_variables(config_dir):
    with pytest.raises(YAMLValidationError, match="id_column"):
        pb.hydra_steps("ids", config_dir=config_dir)


def test_steps_from_an_unknown_collection(config_dir):
    with pytest.raises(YAMLValidationError, match="nope"):
        pb.hydra_steps("nope", config_dir=config_dir)


RAG_CHECKS = """
# @package checks.rag
steps:
  - rag.corpus_checks:
      text: ${vars.text_column}
      chunk_id: a
      min_tokens: 2
"""


@pytest.fixture
def rag_checks(config_dir):
    (config_dir / "pointblank/checks/rag.yaml").write_text(RAG_CHECKS)
    return config_dir


def test_collection_with_a_step_bundle(rag_checks):
    overrides = ["pointblank/tbl=small_table", "pointblank/checks=[rag]", "+vars.text_column=b"]

    # The dotted key of the bundle is kept by the composition
    composed = hydra_compose(overrides=overrides, config_dir=rag_checks)
    assert composed["steps"] == [
        {"rag.corpus_checks": {"text": "b", "chunk_id": "a", "min_tokens": 2}}
    ]

    validation = hydra_interrogate(overrides=overrides, config_dir=rag_checks)
    expected = (
        pb.Validate(pb.load_dataset("small_table"))
        .add_steps(pb.rag.corpus_checks("b", chunk_id="a", min_tokens=2))
        .interrogate()
    )

    assert [
        (step.assertion_type, step.brief, step.n_failed) for step in validation.validation_info
    ] == [(step.assertion_type, step.brief, step.n_failed) for step in expected.validation_info]


def test_steps_from_a_collection_with_a_step_bundle(rag_checks):
    steps = pb.hydra_steps("rag", vars={"text_column": "b"}, config_dir=rag_checks)

    assert steps._steps == pb.rag.corpus_checks("b", chunk_id="a", min_tokens=2)._steps

    (rag_checks / "pointblank/checks/rag.yaml").write_text(
        RAG_CHECKS + "      updated_at: date_time\n"
    )
    with pytest.raises(YAMLValidationError, match=r"`rag.corpus_checks` couldn't be made.*max_age"):
        pb.hydra_steps("rag", vars={"text_column": "b"}, config_dir=rag_checks)


def test_contract_and_pipeline_with_a_step_bundle(rag_checks, contract_file, pipeline_file):
    contract_file.write_text(COMPOSED_CONTRACT.replace("- ids", "- ids\n      - rag"))
    with pytest.raises(ValueError, match="`rag.corpus_checks` step bundle.*validation configs"):
        pb.Contract.from_yaml(contract_file, overrides=["+vars.text_column=b"])

    pipeline_file.write_text(
        COMPOSED_PIPELINE.replace("- ids", "- ids\n      - rag", 1)
        .replace("checks: [ids]", "checks: [ids, rag]")
        .replace("shipment_id", "shipment_id\n  text_column: b", 1)
    )
    with pytest.raises(ValueError, match="`rag.corpus_checks` step bundle.*validation configs"):
        pb.Pipeline.from_yaml(pipeline_file)


ABLATION = """
defaults:
  - override /pointblank/tbl: small_table
  - override /pointblank/ablation: drop_each
  - _self_

steps:
  - col_vals_lt:
      columns: d
      value: 5000
  - col_vals_not_null:
      columns: c
"""


def _evaluate(train, *, seed):
    return float(len(train))


def _evaluate_scaled(train, *, seed, scale):
    return float(len(train)) * scale


@pytest.fixture
def ablation_file(config_dir):
    path = config_dir / "ablation.yaml"
    path.write_text(ABLATION)
    return path


def test_ablation_from_a_selected_option(ablation_file):
    ablation = pb.hydra_ablation(ablation_file, evaluate=_evaluate)
    plain = pb.yaml_ablation(yaml.safe_dump(hydra_compose(ablation_file)), evaluate=_evaluate)

    assert isinstance(ablation, pb.Ablation)
    assert ablation.repeats == plain.repeats == 2
    assert ablation._specs == plain._specs
    assert [step.n_failed for step in ablation.validation.validation_info] == [1, 2]


def test_ablation_overrides(ablation_file):
    drop_each = pb.hydra_ablation(ablation_file, evaluate=_evaluate)
    drop_all = pb.hydra_ablation(
        ablation_file,
        overrides=["pointblank/ablation=drop_all", "ablation.repeats=3"],
        evaluate=_evaluate,
    )

    assert drop_all.repeats == 3
    assert len(drop_each._specs) == 2
    assert len(drop_all._specs) == 1


def test_ablation_needs_an_ablation_block(ablation_file):
    with pytest.raises(YAMLValidationError, match="no `ablation:` block.*pointblank/ablation"):
        pb.hydra_ablation(ablation_file, overrides=["~pointblank/ablation"], evaluate=_evaluate)


def test_ablation_evaluate_needs_allow_python(ablation_file):
    from tests.test_hydra import _evaluate as evaluate

    overrides = ["pointblank/ablation=imported"]

    with pytest.raises(YAMLValidationError, match=r"hydra_ablation\(\.\.\., allow_python=True\)"):
        pb.hydra_ablation(ablation_file, overrides=overrides)

    assert pb.hydra_ablation(ablation_file, overrides=overrides, allow_python=True).evaluate is (
        evaluate
    )
    # ... unless `evaluate=` is given instead
    assert pb.hydra_ablation(ablation_file, overrides=overrides, evaluate=len).evaluate is len


def test_ablation_evaluate_from_a_target(ablation_file):
    overrides = ["pointblank/ablation=partial"]

    with pytest.raises(YAMLValidationError, match="_target_.*allow_python=True"):
        pb.hydra_ablation(ablation_file, overrides=overrides)

    ablation = pb.hydra_ablation(ablation_file, overrides=overrides, allow_python=True)

    assert ablation.evaluate(ablation.validation.data, seed=1) == 26.0


def test_ablation_evaluate_given_leaves_the_target_alone(ablation_file):
    overrides = ["pointblank/ablation=partial"]

    assert pb.hydra_ablation(ablation_file, overrides=overrides, evaluate=len).evaluate is len

    ablation = pb.hydra_ablation(
        ablation_file,
        overrides=[*overrides, "ablation.evaluate._target_=no_such_module.evaluate"],
        evaluate=len,
        allow_python=True,
    )

    assert ablation.evaluate is len


def test_plain_yaml_ablation_does_not_take_targets(ablation_file):
    plain = yaml.safe_dump(hydra_compose(ablation_file, overrides=["pointblank/ablation=partial"]))

    for allow_python in (False, True):
        with pytest.raises(YAMLValidationError, match="_target_.*composed"):
            pb.yaml_ablation(plain, allow_python=allow_python)
    with pytest.raises(YAMLValidationError, match="_target_.*composed"):
        pb.yaml_to_python(plain)


def test_ablation_holdout_from_a_target(ablation_file):
    overrides = ["pointblank/ablation=with_holdout"]

    with pytest.raises(YAMLValidationError, match="_target_.*allow_python=True"):
        pb.hydra_ablation(ablation_file, overrides=overrides, evaluate=_evaluate)

    ablation = pb.hydra_ablation(
        ablation_file, overrides=overrides, evaluate=_evaluate, allow_python=True
    )

    assert ablation.holdout_validation is not None
    assert [step.n_failed for step in ablation.holdout_validation.validation_info] == [1, 1]


def test_ablation_set_tbl_and_holdout_leave_their_targets_alone(ablation_file):
    import polars as pl

    table = pl.DataFrame({"c": [1, 2, 3], "d": [1, 2, 3]})
    ablation = pb.hydra_ablation(
        ablation_file,
        overrides=[
            "pointblank/ablation=with_holdout",
            "+tbl._target_=no_such_module.load",
            "ablation.holdout._target_=no_such_module.load",
        ],
        evaluate=_evaluate,
        set_tbl=table,
        holdout=table,
        allow_python=True,
    )

    assert [step.n_failed for step in ablation.validation.validation_info] == [0, 0]
    assert ablation.holdout_validation is not None
    assert ablation.holdout_validation.data is table


@pytest.mark.parametrize(
    "function", [yaml_interrogate, pb.yaml_ablation, pb.validate_yaml, pb.yaml_to_python]
)
def test_plain_yaml_functions_point_to_composition(ablation_file, function):
    with pytest.raises(YAMLValidationError, match=r"`defaults:` list.*hydra_interrogate\(\)"):
        function(ablation_file)


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def clean_csv(config_dir):
    """A table that passes every step of `orders.yaml`, selectable as `pointblank/tbl=clean`."""
    path = config_dir / "clean.csv"
    path.write_text("a,b,date\n1,1-abc-123,2020-01-01\n2,2-def-456,2020-01-02\n")
    (config_dir / "pointblank/tbl/clean.yaml").write_text(f"# @package _global_\ntbl: {path}\n")
    return path


# `rows_distinct` fails for 2 of the 13 rows of `small_table`, which is 'critical' with the
# strict thresholds of `orders.yaml` and only a 'warning' with the lenient ones
FAIL_ON_CRITICAL = ["--fail-on", "critical"]


def test_run_composes_a_file_with_defaults(runner, config_dir):
    result = runner.invoke(run, [str(config_dir / "orders.yaml"), *FAIL_ON_CRITICAL])

    assert result.exit_code == 1, result.output
    assert "critical" in result.output


def test_run_with_a_step_bundle(runner, rag_checks):
    (rag_checks / "rag.yaml").write_text(
        "defaults:\n  - override /pointblank/checks: [rag]\n  - _self_\n"
        "vars:\n  text_column: b\ntbl: small_table\n"
    )

    # The step of the bundle that checks for duplicate chunk ids fails for 9 of the 13 rows
    result = runner.invoke(run, [str(rag_checks / "rag.yaml"), "--fail-on", "any"])
    assert result.exit_code == 1, result.output
    assert "rows_d" in result.output


def test_run_with_a_group_override(runner, config_dir):
    result = runner.invoke(
        run, [str(config_dir / "orders.yaml"), "pointblank/thresholds=lenient", *FAIL_ON_CRITICAL]
    )

    assert result.exit_code == 0, result.output


def test_run_with_a_value_override(runner, config_dir):
    result = runner.invoke(
        run, [str(config_dir / "orders.yaml"), "thresholds.critical=0.5", *FAIL_ON_CRITICAL]
    )

    assert result.exit_code == 0, result.output


def test_run_with_the_table_swapped(runner, config_dir, clean_csv):
    result = runner.invoke(
        run, [str(config_dir / "orders.yaml"), "pointblank/tbl=clean", *FAIL_ON_CRITICAL]
    )

    assert result.exit_code == 0, result.output


def test_run_data_option_replaces_the_composed_table(runner, config_dir, clean_csv):
    result = runner.invoke(
        run, [str(config_dir / "orders.yaml"), "--data", str(clean_csv), *FAIL_ON_CRITICAL]
    )

    assert result.exit_code == 0, result.output


def test_run_without_a_file(runner, config_dir):
    args = ["pointblank/tbl=small_table", "pointblank/checks=[ids]", "+vars.id_column=a"]

    result = runner.invoke(run, [*args, "--config-dir", str(config_dir), "--fail-on", "any"])

    assert result.exit_code == 1, result.output
    assert "Found 1 validation object" in result.output

    result = runner.invoke(run, args)

    assert result.exit_code == 1
    assert "pointblank/" in " ".join(result.output.split())


def test_run_unknown_option_lists_the_available_ones(runner, config_dir):
    result = runner.invoke(run, [str(config_dir / "orders.yaml"), "pointblank/thresholds=nope"])

    assert result.exit_code == 1
    assert "lenient" in result.output and "strict" in result.output


def test_run_python_code_needs_allow_python(runner, config_dir):
    args = [str(config_dir / "orders.yaml"), "pointblank/checks=[positive]"]

    result = runner.invoke(run, args)

    assert result.exit_code == 1
    assert "allow-python" in " ".join(result.output.split())

    result = runner.invoke(run, [*args, "--allow-python"])

    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("extra", [["thresholds.warning=0.2"], ["--config-dir", "."]])
def test_run_overrides_need_a_composed_config(runner, tmp_path, extra):
    plain = tmp_path / "plain.yaml"
    plain.write_text(PLAIN_ORDERS)

    result = runner.invoke(run, [str(plain), *extra])

    assert result.exit_code == 1
    assert "defaults" in result.output


def test_run_plain_yaml_is_not_composed(runner, tmp_path, monkeypatch):
    plain = tmp_path / "plain.yaml"
    plain.write_text(PLAIN_ORDERS)
    monkeypatch.setattr(pb_hydra, "hydra_compose", None)

    result = runner.invoke(run, [str(plain), *FAIL_ON_CRITICAL])

    assert result.exit_code == 1, result.output
    assert "critical" in result.output


def test_run_file_that_does_not_exist(runner):
    result = runner.invoke(run, ["absent.yaml"])

    assert result.exit_code == 2
    assert "does not exist" in result.output


@pytest.mark.parametrize("command", [run, compose])
@pytest.mark.parametrize("name", ["x=1.yaml", "split=a.YML", "check=b.py"])
def test_missing_file_with_an_equals_sign_in_its_name(runner, command, name):
    # It's taken as a file, not as a Hydra override
    result = runner.invoke(command, [name])

    assert result.exit_code == 2, result.output
    assert "does not exist" in result.output


def test_compose_prints_a_plain_config(runner, config_dir):
    result = runner.invoke(compose, [str(config_dir / "orders.yaml"), "thresholds.warning=0.02"])

    assert result.exit_code == 0, result.output
    assert yaml.safe_load(result.output) == hydra_compose(
        config_dir / "orders.yaml", overrides=["thresholds.warning=0.02"]
    )


def test_compose_output_runs_without_composition(runner, config_dir, tmp_path):
    result = runner.invoke(compose, [str(config_dir / "orders.yaml")])
    flat = tmp_path / "flat.yaml"
    flat.write_text(result.output)

    assert (
        yaml_interrogate(flat).to_yaml() == hydra_interrogate(config_dir / "orders.yaml").to_yaml()
    )

    result = runner.invoke(run, [str(flat), *FAIL_ON_CRITICAL])

    assert result.exit_code == 1, result.output
    assert "critical" in result.output


def test_compose_command_without_a_file(runner, config_dir):
    result = runner.invoke(
        compose,
        ["pointblank/tbl=small_table", "pointblank/checks=[ids]", "+vars.id_column=a"]
        + ["--config-dir", str(config_dir)],
    )

    assert result.exit_code == 0, result.output
    assert yaml.safe_load(result.output)["steps"] == [
        {"col_vals_not_null": {"columns": "a"}},
        "rows_distinct",
    ]


def test_compose_warns_about_targets(ablation_file):
    # Before click 8.2, stderr is only captured on its own with `mix_stderr=False` (which was
    # removed in 8.2, where it always is)
    try:
        runner = CliRunner(mix_stderr=False)
    except TypeError:
        runner = CliRunner()

    result = runner.invoke(compose, [str(ablation_file)])

    assert result.exit_code == 0, result.output
    assert "Warning" not in result.stderr

    result = runner.invoke(compose, [str(ablation_file), "pointblank/ablation=partial"])

    assert result.exit_code == 0, result.output
    assert yaml.safe_load(result.stdout)["ablation"]["evaluate"]["_target_"] == (
        "tests.test_hydra._evaluate_scaled"
    )
    assert "Warning: the composed config has a '_target_'" in result.stderr


def test_compose_without_arguments_shows_the_usage(runner):
    result = runner.invoke(compose, [])

    # (the exit code of the usage that every command shows when it's given nothing to work on)
    assert result.exit_code == 1, result.output
    assert "pb compose composed_config.yaml" in result.output
    assert "pointblank/checks=[ids]" in result.output


def test_compose_reports_errors(runner, config_dir):
    result = runner.invoke(compose, [str(config_dir / "orders.yaml"), "pointblank/tbl=nope"])

    assert result.exit_code == 1
    assert "small_table" in result.output


def test_importing_pointblank_does_not_import_a_backend():
    code = (
        "import sys, pointblank; "
        "assert not {'hydra', 'lerna', 'omegaconf', 'ccflow'} & set(sys.modules), sorted(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_exported():
    assert "hydra_compose" in pb.__all__
    assert "hydra_interrogate" in pb.__all__
    assert "hydra_ablation" in pb.__all__
    assert "hydra_steps" in pb.__all__
